import os
import sys
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# Film metadata
FILMS = {
    "fightclub": {
        "name": "Fight Club",
        "poster_url": "https://image.tmdb.org/t/p/w500/pB8BM7pdSp6B6Ih7QZ4DrQ3PmJK.jpg",
        "year": 1999,
        "description": "Un employé de bureau insomniaque et un fabricant de savon devenu vendeur forment un club de combat souterrain qui évolue en quelque chose de bien plus grand."
    },
    "interstellar": {
        "name": "Interstellar",
        "poster_url": "https://image.tmdb.org/t/p/w500/gEU2QniE6E77NI6lCU6MxlNBvIx.jpg",
        "year": 2014,
        "description": "Les aventures d'un groupe d'explorateurs qui utilisent un trou de ver récemment découvert pour dépasser les limitations des voyages spatiaux."
    }
}

# Initialize session state
if "selected_film" not in st.session_state:
    st.session_state.selected_film = None
if "selected_review_id" not in st.session_state:
    st.session_state.selected_review_id = None
if "reviews_data" not in st.session_state:
    st.session_state.reviews_data = {}
if "embeddings_2d" not in st.session_state:
    st.session_state.embeddings_2d = {}


def get_sentiment_emoji(sentiment: str) -> str:
    """Return emoji for sentiment."""
    if sentiment == "positive":
        return "😊"
    elif sentiment == "negative":
        return "😞"
    return "😐"


def get_sentiment_color(sentiment: str) -> str:
    """Return color for sentiment."""
    if sentiment == "positive":
        return "#28a745"
    elif sentiment == "negative":
        return "#dc3545"
    return "#6c757d"


def render_stars(rating: Optional[float]) -> str:
    """Render rating as stars."""
    if rating is None or pd.isna(rating):
        return "N/A"
    rating = float(rating)
    full_stars = int(rating)
    has_half = (rating - full_stars) >= 0.5
    stars = "⭐" * full_stars
    if has_half:
        stars += "½"
    return f"{stars} ({rating:.1f}/10)"


@st.cache_data(ttl=300)
def fetch_reviews(film_slug: str, limit: int = 100) -> Optional[Dict]:
    """Fetch reviews for a film from API."""
    try:
        response = requests.get(f"{API_BASE_URL}/reviews/{film_slug}", params={"limit": limit}, timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"Error fetching reviews: {e}")
        return None


@st.cache_data(ttl=300)
def fetch_recommendations_from_review(review_id: int, top_k: int = 3) -> Optional[Dict]:
    """Fetch recommendations based on review ID."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/recommend-from-review/{review_id}",
            params={"top_k": top_k, "threshold": 0.35},
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"Error fetching recommendations: {e}")
        return None


@st.cache_data(ttl=300)
def fetch_recommendations_from_text(query: str, film: str, top_k: int = 3) -> Optional[Dict]:
    """Fetch recommendations based on text query."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/recommend",
            json={"query": query, "film": film, "top_k": top_k, "threshold": 0.35},
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"Error fetching recommendations: {e}")
        return None


@st.cache_data
def load_embeddings_2d(film_slug: str, reviews_df: pd.DataFrame) -> Optional[np.ndarray]:
    """Load or compute 2D embeddings for visualization."""
    # Try to load from file first
    embeddings_2d_path = Path(f"output/embeddings_2d_{film_slug}.npy")
    if embeddings_2d_path.exists():
        coords = np.load(embeddings_2d_path)
        if len(coords) == len(reviews_df):
            return coords
    
    # Compute t-SNE if not available
    try:
        import matching_semantique as matching
        
        embeddings_path = Path(f"output/preprocessed/{film_slug}_embeddings.npy")
        if not embeddings_path.exists():
            return None
        
        embeddings = np.load(embeddings_path).astype("float32")
        if len(embeddings) != len(reviews_df):
            return None
        
        with st.spinner("Calcul de la carte sémantique (cela peut prendre un moment)..."):
            perplexity = min(30, max(5, len(embeddings) // 4))
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=500)
            coords = tsne.fit_transform(embeddings)
        return coords
    except Exception as e:
        st.warning(f"Impossible de calculer la carte sémantique: {e}")
        return None


def create_semantic_map(
    coords: np.ndarray,
    reviews_df: pd.DataFrame,
    selected_review_id: Optional[int] = None,
    recommended_ids: Optional[List[int]] = None
) -> go.Figure:
    """Create interactive semantic map with Plotly."""
    fig = go.Figure()
    
    # Default points
    default_mask = pd.Series([True] * len(reviews_df))
    if selected_review_id is not None:
        default_mask = reviews_df["id"] != selected_review_id
    if recommended_ids:
        default_mask = default_mask & ~reviews_df["id"].isin(recommended_ids)
    
    if default_mask.any():
        fig.add_trace(go.Scatter(
            x=coords[default_mask.values, 0],
            y=coords[default_mask.values, 1],
            mode='markers',
            marker=dict(size=6, color='lightgray', opacity=0.5),
            name='Reviews',
            text=reviews_df[default_mask]["review_title"].tolist(),
            hovertemplate='<b>%{text}</b><extra></extra>'
        ))
    
    # Highlight selected review
    if selected_review_id is not None:
        selected_mask = reviews_df["id"] == selected_review_id
        if selected_mask.any():
            idx = reviews_df[selected_mask].index[0]
            fig.add_trace(go.Scatter(
                x=[coords[idx, 0]],
                y=[coords[idx, 1]],
                mode='markers',
                marker=dict(size=15, color='red', symbol='star'),
                name='Selected Review',
                text=[reviews_df[selected_mask]["review_title"].iloc[0]],
                hovertemplate='<b>%{text}</b> (Selected)<extra></extra>'
            ))
    
    # Highlight recommendations
    if recommended_ids:
        rec_mask = reviews_df["id"].isin(recommended_ids)
        if rec_mask.any():
            rec_indices = reviews_df[rec_mask].index
            fig.add_trace(go.Scatter(
                x=coords[rec_indices, 0],
                y=coords[rec_indices, 1],
                mode='markers',
                marker=dict(size=12, color='blue', symbol='diamond'),
                name='Recommendations',
                text=reviews_df[rec_mask]["review_title"].tolist(),
                hovertemplate='<b>%{text}</b> (Recommended)<extra></extra>'
            ))
    
    fig.update_layout(
        title="Semantic Map (t-SNE)",
        xaxis_title="Dimension 1",
        yaxis_title="Dimension 2",
        height=400,
        showlegend=True,
        hovermode='closest'
    )
    return fig


def render_review_card(review: Dict, show_full: bool = False, is_recommendation: bool = False):
    """Render a review card."""
    review_id = review.get("id", 0)
    title = review.get("review_title", "Sans titre")
    content = review.get("review_content", "")
    rating = review.get("rating")
    username = review.get("username", "Inconnu")
    
    # Extract scores if available (for recommendations)
    score_total = review.get("score_total")
    score_cos = review.get("score_cos")
    score_sentiment = review.get("score_sentiment")
    score_rating = review.get("score_rating")
    
    # Analyze sentiment (simple heuristic for display)
    content_lower = content.lower()
    positive_words = ["aimé", "adoré", "excellent", "génial", "merveilleux", "superbe", "parfait"]
    negative_words = ["déçu", "nul", "mauvais", "ennuyé", "détesté", "horrible", "décevant"]
    
    pos_count = sum(1 for word in positive_words if word in content_lower)
    neg_count = sum(1 for word in negative_words if word in content_lower)
    
    if pos_count > neg_count:
        sentiment = "positive"
    elif neg_count > pos_count:
        sentiment = "negative"
    else:
        sentiment = "neutral"
    
    with st.container():
        st.markdown(f"### {title}")
        
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.markdown(f"**Auteur:** {username}")
        with col2:
            st.markdown(f"**Note:** {render_stars(rating)}")
        with col3:
            emoji = get_sentiment_emoji(sentiment)
            color = get_sentiment_color(sentiment)
            st.markdown(f"**Sentiment:** <span style='color:{color}'>{emoji} {sentiment}</span>", unsafe_allow_html=True)
        
        # Show scores for recommendations
        if is_recommendation and score_total is not None:
            with st.expander("📊 Scores de similarité"):
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Score Total", f"{score_total:.3f}")
                col2.metric("Cosine", f"{score_cos:.3f}")
                col3.metric("Sentiment", f"{score_sentiment:.3f}")
                if score_rating is not None:
                    col4.metric("Rating", f"{score_rating:.3f}")
        
        # Content
        show_full_key = f"show_full_{review_id}"
        if show_full or st.session_state.get(show_full_key, False):
            st.markdown("**Avis complet:**")
            st.markdown(content)
            if not show_full:
                if st.button("Masquer", key=f"hide_{review_id}"):
                    st.session_state[show_full_key] = False
                    st.rerun()
        else:
            excerpt = content[:200] + "..." if len(content) > 200 else content
            st.markdown(excerpt)
            if st.button("Voir tout l'avis", key=f"full_{review_id}"):
                st.session_state[show_full_key] = True
                st.rerun()
        
        st.divider()


def main():
    st.set_page_config(
        page_title="SensCritique Recommendations",
        page_icon="🎬",
        layout="wide"
    )
    
    st.title("🎬 SensCritique - Système de Recommandation de Critiques")
    st.markdown("Découvrez des critiques similaires basées sur l'analyse sémantique")
    
    # Check API connection
    try:
        health_response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if health_response.status_code != 200:
            st.error("⚠️ API non disponible. Assurez-vous que l'API FastAPI est démarrée.")
            st.stop()
    except Exception:
        st.error(f"⚠️ Impossible de se connecter à l'API à {API_BASE_URL}")
        st.info("💡 Démarrez l'API avec: `python api.py` ou `uvicorn api:app --reload`")
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Carte Sémantique")
        st.markdown("Visualisation des critiques dans l'espace sémantique")
        
        # Custom query section
        st.header("🔍 Recherche Personnalisée")
        custom_query = st.text_area(
            "Écrivez votre propre critique ou description:",
            height=100,
            placeholder="Ex: Je n'ai pas aimé ce film, trop violent..."
        )
        custom_film = st.selectbox("Film:", list(FILMS.keys()), format_func=lambda x: FILMS[x]["name"])
        
        if st.button("🔎 Obtenir des recommandations"):
            if custom_query.strip():
                with st.spinner("Recherche de critiques similaires..."):
                    recommendations = fetch_recommendations_from_text(custom_query, custom_film, top_k=3)
                    if recommendations:
                        st.session_state.custom_recommendations = recommendations
                        st.session_state.show_custom_results = True
                    else:
                        st.error("Aucune recommandation trouvée.")
            else:
                st.warning("Veuillez entrer une critique ou description.")
        
        # Semantic map in sidebar (only when a film is selected)
        if st.session_state.selected_film:
            film_slug = st.session_state.selected_film
            reviews_data = st.session_state.reviews_data.get(film_slug)
            
            if reviews_data:
                reviews_df = pd.DataFrame(reviews_data["reviews"])
                coords = load_embeddings_2d(film_slug, reviews_df)
                
                if coords is not None and len(coords) == len(reviews_df):
                    recommended_ids = None
                    recs_data = None
                    custom_rec_ids = None
                    
                    # Check for custom search recommendations
                    if st.session_state.get("show_custom_results", False) and "custom_recommendations" in st.session_state:
                        custom_recs = st.session_state.custom_recommendations
                        if custom_recs.get("film") == film_slug:
                            custom_rec_ids = [r["id"] for r in custom_recs.get("recommendations", [])]
                    
                    # Check for selected review recommendations
                    if st.session_state.selected_review_id:
                        cache_key = f"recs_{st.session_state.selected_review_id}"
                        if cache_key not in st.session_state:
                            with st.spinner("Chargement des recommandations..."):
                                recs_data = fetch_recommendations_from_review(st.session_state.selected_review_id, top_k=3)
                                if recs_data:
                                    st.session_state[cache_key] = recs_data
                        else:
                            recs_data = st.session_state[cache_key]
                        
                        if recs_data:
                            recommended_ids = [r["id"] for r in recs_data["recommendations"]]
                    
                    # Combine both recommendation sets
                    all_recommended_ids = set()
                    if recommended_ids:
                        all_recommended_ids.update(recommended_ids)
                    if custom_rec_ids:
                        all_recommended_ids.update(custom_rec_ids)
                    all_recommended_ids = list(all_recommended_ids) if all_recommended_ids else None
                    
                    fig = create_semantic_map(
                        coords,
                        reviews_df,
                        st.session_state.selected_review_id,
                        all_recommended_ids
                    )
                    st.plotly_chart(fig)
                    
                    # Show scoring details if review is selected or custom search
                    show_scoring = False
                    scoring_data = None
                    
                    if st.session_state.selected_review_id and recs_data:
                        show_scoring = True
                        scoring_data = recs_data
                    elif st.session_state.get("show_custom_results", False) and "custom_recommendations" in st.session_state:
                        custom_recs = st.session_state.custom_recommendations
                        if custom_recs.get("film") == film_slug:
                            show_scoring = True
                            scoring_data = custom_recs
                    
                    if show_scoring and scoring_data:
                        st.markdown("### 📊 Détails du Scoring")
                        query_text = scoring_data.get('query', '')[:100]
                        if len(scoring_data.get('query', '')) > 100:
                            query_text += "..."
                        st.markdown(f"**Requête:** {query_text}")
                        st.markdown(f"**Sentiment:** {get_sentiment_emoji(scoring_data['query_sentiment'])} {scoring_data['query_sentiment']}")
                        
                        st.markdown("**Pourquoi ces recommandations?**")
                        st.info("""
                        Les recommandations sont basées sur:
                        - **Similarité sémantique (50%)**: Mesure la proximité du sens entre les critiques
                        - **Sentiment (25%)**: Favorise les critiques avec le même sentiment
                        - **Rating (25%)**: Favorise les critiques avec des notes similaires
                        """)
                else:
                    st.info("Carte sémantique non disponible. Les embeddings 2D doivent être générés.")
    
    # Main content - Film selection
    st.header("🎞️ Films Disponibles")
    st.markdown("Sélectionnez un film pour voir ses critiques")
    
    # Film grid
    film_cols = st.columns(len(FILMS))
    for idx, (slug, film_info) in enumerate(FILMS.items()):
        with film_cols[idx]:
            try:
                st.image(film_info["poster_url"])
            except:
                st.image("https://via.placeholder.com/300x450?text=" + film_info["name"])
            
            st.markdown(f"**{film_info['name']}** ({film_info['year']})")
            st.caption(film_info["description"])
            
            if st.button(f"Voir les critiques", key=f"film_btn_{slug}"):
                st.session_state.selected_film = slug
                st.session_state.selected_review_id = None
                st.session_state.reviews_data[slug] = None
                st.rerun()
    
    # Show custom recommendations if available
    if st.session_state.get("show_custom_results", False) and "custom_recommendations" in st.session_state:
        st.header("✨ Recommandations pour votre recherche")
        recs = st.session_state.custom_recommendations
        st.info(f"**Sentiment détecté:** {get_sentiment_emoji(recs['query_sentiment'])} {recs['query_sentiment']}")
        
        for rec in recs["recommendations"]:
            render_review_card(rec, show_full=False, is_recommendation=True)
        
        if st.button("Nouvelle recherche"):
            st.session_state.show_custom_results = False
            st.session_state.custom_recommendations = None
            st.rerun()
    
    # Show reviews for selected film
    if st.session_state.selected_film:
        film_slug = st.session_state.selected_film
        film_info = FILMS[film_slug]
        
        st.header(f"📝 Critiques - {film_info['name']}")
        
        # Fetch reviews
        if film_slug not in st.session_state.reviews_data or st.session_state.reviews_data[film_slug] is None:
            with st.spinner("Chargement des critiques..."):
                reviews_data = fetch_reviews(film_slug, limit=1000)
                if reviews_data:
                    st.session_state.reviews_data[film_slug] = reviews_data
                else:
                    st.error("Impossible de charger les critiques.")
                    st.stop()
        
        reviews_data = st.session_state.reviews_data[film_slug]
        all_reviews = reviews_data["reviews"]
        
        # Determine how many reviews to show
        show_all_key = f"show_all_{film_slug}"
        show_all = st.session_state.get(show_all_key, False)
        reviews_to_show = all_reviews if show_all else all_reviews[:10]
        
        st.info(f"📊 {reviews_data['total']} critiques disponibles")
        if not show_all and len(all_reviews) > 10:
            if st.button("Voir tout", key=f"show_all_btn_{film_slug}"):
                st.session_state[show_all_key] = True
                st.rerun()
        
        # Convert to DataFrame for easier manipulation
        reviews_df = pd.DataFrame(all_reviews)
        
        # Load embeddings for semantic map
        coords = load_embeddings_2d(film_slug, reviews_df)
        
        # Main layout: reviews only (semantic map is in sidebar)
        with st.container():
            st.markdown("**Cliquez sur une critique pour voir les recommandations similaires**")
            
            # Separate selected review from others
            selected_review = None
            other_reviews = []
            
            for review in reviews_to_show:
                review_id = review.get("id")
                if st.session_state.selected_review_id == review_id:
                    selected_review = review
                else:
                    other_reviews.append(review)
            
            # Display selected review first if exists
            if selected_review:
                st.markdown("### 📌 Critique sélectionnée")
                selected_review_id = selected_review.get("id")
                title = selected_review.get("review_title", "Sans titre")
                
                if st.button(f"❌ Désépingler", key=f"deselect_{selected_review_id}"):
                    st.session_state.selected_review_id = None
                    st.rerun()
                
                render_review_card(selected_review, show_full=True)
                
                # Load and display recommendations for selected review
                cache_key = f"recs_{selected_review_id}"
                recs_data = None
                
                if cache_key not in st.session_state:
                    with st.spinner("Chargement des recommandations..."):
                        recs_data = fetch_recommendations_from_review(selected_review_id, top_k=3)
                        if recs_data:
                            st.session_state[cache_key] = recs_data
                else:
                    recs_data = st.session_state[cache_key]
                
                if recs_data:
                    st.markdown("### ✨ Recommandations similaires")
                    for rec in recs_data["recommendations"]:
                        render_review_card(rec, show_full=False, is_recommendation=True)
                
                st.divider()
                st.markdown("### 📝 Autres critiques")
            
            # Display other reviews
            for review in other_reviews:
                review_id = review.get("id")
                title = review.get("review_title", "Sans titre")
                
                # Selection button
                button_label = f"📌 Épingler: {title}"
                
                if st.button(button_label, key=f"select_{review_id}"):
                    st.session_state.selected_review_id = review_id
                    st.rerun()
                
                render_review_card(review, show_full=False)
        


if __name__ == "__main__":
    main()

