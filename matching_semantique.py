import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from transformers import pipeline

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
SENTIMENT_MODEL_NAME = "tblard/tf-allocine"
PREPROCESSED_DIR = Path("output/preprocessed")

DATA_FILES = {
    "fightclub": PREPROCESSED_DIR / "fightclub_prepared.csv",
    "interstellar": PREPROCESSED_DIR / "interstellar_prepared.csv",
}
EMBEDDING_FILES = {
    "fightclub": PREPROCESSED_DIR / "fightclub_embeddings.npy",
    "interstellar": PREPROCESSED_DIR / "interstellar_embeddings.npy",
}

# Scoring weights
COSINE_WEIGHT = 0.5
SENTIMENT_WEIGHT = 0.25
RATING_WEIGHT = 0.25

os.environ.setdefault("OMP_NUM_THREADS", "8")


def _normalize_film_slug(film: str) -> str:
    """Normalize film name to slug format."""
    if not isinstance(film, str):
        return ""
    film = film.lower().replace(" ", "")
    if film in DATA_FILES:
        return film
    for slug in DATA_FILES:
        if slug in film:
            return slug
    return film


@lru_cache(maxsize=1)
def _load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name)


@lru_cache(maxsize=1)
def _load_sentiment_model(model_name: str = SENTIMENT_MODEL_NAME):
    return pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)


@lru_cache(maxsize=None)
def _load_dataframe(film_slug: str) -> pd.DataFrame:
    """Load preprocessed dataframe for a film."""
    if film_slug not in DATA_FILES:
        raise ValueError(f"Unknown film: '{film_slug}' (expected: {list(DATA_FILES.keys())})")
    path = DATA_FILES[film_slug]
    if not path.exists():
        raise FileNotFoundError(f"Preprocessed file not found: {path}. Run pretraitement_critiques.py first.")
    df = pd.read_csv(path, encoding="utf-8")
    df["review_title"] = df.get("review_title", "Sans titre").fillna("Sans titre")
    df["film_slug"] = film_slug
    return df.reset_index(drop=True)


@lru_cache(maxsize=None)
def _load_embeddings(film_slug: str) -> np.ndarray:
    """Load preprocessed embeddings for a film."""
    if film_slug not in EMBEDDING_FILES:
        raise ValueError(f"Unknown embeddings for '{film_slug}'.")
    path = EMBEDDING_FILES[film_slug]
    if not path.exists():
        raise FileNotFoundError(f"Embeddings not found: {path}. Run pretraitement_critiques.py first.")
    return np.load(path).astype("float32")


def _analyze_sentiment(text: str) -> str:
    """Analyze sentiment of text and return 'positive', 'negative', or 'neutral'."""
    if not text.strip():
        return "neutral"
    try:
        model = _load_sentiment_model()
        result = model(text[:512])[0]
        label = str(result.get("label", "")).lower()
        score = result.get("score", 0.0)
        if score < 0.6:
            return "neutral"
        if "pos" in label or "positive" in label or label == "pos":
            return "positive"
        if "neg" in label or "negative" in label or label == "neg":
            return "negative"
        return "neutral"
    except Exception:
        return "neutral"


def _get_sentiment_score(query_sentiment: str, candidate_sentiment: str) -> float:
    """Calculate sentiment similarity score between query and candidate."""
    if query_sentiment == candidate_sentiment:
        return 1.0
    if query_sentiment == "neutral" or candidate_sentiment == "neutral":
        return 0.6
    return 0.1


def _get_rating_score(query_sentiment: str, rating: float) -> float:
    """Calculate rating-based score aligned with query sentiment."""
    if pd.isna(rating) or rating is None:
        return 0.5
    
    rating = float(rating)
    
    if query_sentiment == "negative":
        if rating <= 3:
            return 1.0
        if rating <= 5:
            return 0.8
        if rating <= 6:
            return 0.4
        return 0.1
    elif query_sentiment == "positive":
        if rating >= 9:
            return 1.0
        if rating >= 7:
            return 0.8
        if rating >= 5:
            return 0.4
        return 0.1
    return 0.5


def encode_text(text: str, model_name: str = MODEL_NAME) -> np.ndarray:
    """Encode text into embedding vector."""
    if not text.strip():
        raise ValueError("Text to encode is empty.")
    vector = _load_model(model_name).encode([text], show_progress_bar=False, normalize_embeddings=False)
    return vector[0].astype("float32")


def find_similar_reviews(
    text: str,
    film: str,
    top_k: int = 5,
    threshold: float = 0.35,
    output_columns: Optional[Iterable[str]] = None
) -> pd.DataFrame:
    """Find similar reviews based on text query."""
    film_slug = _normalize_film_slug(film)
    df = _load_dataframe(film_slug)
    embeddings = _load_embeddings(film_slug)
    
    query_sentiment = _analyze_sentiment(text)
    
    # Normalize embeddings and encode query
    embeddings_norm = normalize(embeddings, norm="l2")
    query_embedding = normalize(encode_text(text).reshape(1, -1), norm="l2")[0]
    
    # Calculate cosine similarity
    cosine_scores = embeddings_norm @ query_embedding
    df = df.copy()
    df["score_cos"] = cosine_scores
    
    # Get initial candidates
    candidates = df[df["score_cos"] >= threshold]
    if candidates.empty:
        candidates = df.nlargest(max(top_k * 5, top_k), "score_cos")
    else:
        candidates = candidates.nlargest(max(top_k * 5, top_k), "score_cos")
    
    # Filter by rating based on query sentiment
    rating_col = candidates["rating"].fillna(5.0)
    if query_sentiment == "negative":
        candidates = candidates[rating_col < 7.0]
    elif query_sentiment == "positive":
        candidates = candidates[rating_col > 4.0]
    
    # Relax filter if too few candidates
    if len(candidates) < top_k:
        candidates = df.nlargest(max(top_k * 5, top_k), "score_cos")
        rating_col = candidates["rating"].fillna(5.0)
        if query_sentiment == "negative":
            candidates = candidates[rating_col <= 6.0]
        elif query_sentiment == "positive":
            candidates = candidates[rating_col >= 5.0]
    
    # Calculate sentiment and rating scores
    candidate_sentiments = candidates["review_content_clean"].apply(_analyze_sentiment)
    candidates["score_sentiment"] = candidate_sentiments.apply(
        lambda s: _get_sentiment_score(query_sentiment, s)
    )
    candidates["score_rating"] = candidates["rating"].apply(
        lambda r: _get_rating_score(query_sentiment, r)
    )
    
    # Calculate final score
    cos_scores_norm = (candidates["score_cos"] + 1.0) / 2.0
    candidates["score_total"] = (
        COSINE_WEIGHT * cos_scores_norm +
        SENTIMENT_WEIGHT * candidates["score_sentiment"] +
        RATING_WEIGHT * candidates["score_rating"]
    )
    
    # Sort and return top-k
    recommendations = candidates.nlargest(top_k, "score_total")
    
    if output_columns is None:
        output_columns = [
            "id", "film_slug", "score_total", "score_cos",
            "score_sentiment", "score_rating", "rating",
            "review_title", "review_content", "username"
        ]
    columns = [c for c in output_columns if c in recommendations.columns]
    return recommendations[columns].reset_index(drop=True)


def match_from_review_id(
    review_id: int,
    top_k: int = 5,
    threshold: float = 0.35
) -> pd.DataFrame:
    """Find similar reviews based on an existing review ID."""
    for slug in DATA_FILES:
        df = _load_dataframe(slug)
        if review_id in df["id"].values:
            reference_review = df.loc[df["id"] == review_id].iloc[0]
            text = str(reference_review["review_content_clean"])
            
            recommendations = find_similar_reviews(
                text=text,
                film=slug,
                top_k=top_k + 1,
                threshold=threshold,
            )
            return recommendations[recommendations["id"] != review_id].head(top_k).reset_index(drop=True)
    
    raise ValueError(f"Review with id={review_id} not found in available databases.")


def example_usage():
    """Example usage of the recommendation system."""
    queries = [
        ("fightclub", "je n'ai pas aimé le film, je trouve que c'est un peu trop violent et que le ton est un peu subversif."),
        ("interstellar", "j'adore les aspects scientifiques et la poésie spatiale d'interstellar")
    ]
    for film, query in queries:
        print(f"Recommandations pour '{film}' :\n")
        try:
            recommendations = find_similar_reviews(
                text=query,
                film=film,
                top_k=5,
                threshold=0.35,
            )
        except (FileNotFoundError, ValueError) as err:
            print(err)
            continue

        for _, row in recommendations.iterrows():
            title = row.get("review_title", "Sans titre")
            author = row.get("username", "Inconnu")
            score = row.get("score_total", 0.0)
            content = row.get("review_content", "").strip()
            excerpt = (content[:220] + "...") if len(content) > 220 else content
            print(f"- ({score:.3f}) {title} — {author}\n  {excerpt}\n")
        print("=" * 60)


if __name__ == "__main__":
    example_usage()
