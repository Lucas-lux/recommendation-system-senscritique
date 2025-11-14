import os
from pathlib import Path
from typing import Dict, List

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.io import to_html
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

os.environ.setdefault('OMP_NUM_THREADS', '8')

STOP_WORDS = {
    'le', 'la', 'les', 'un', 'une', 'des', 'de', 'du', 'et', 'ou', 'mais', 'ce', 'cet', 'cette', 'ces', 'se', 'ne',
    'pas', 'pour', 'avec', 'sans', 'sur', 'dans', 'par', 'est', 'sont', 'était', 'étaient', 'être', 'avoir', 'a', 'ont',
    'avait', 'son', 'sa', 'ses', 'leur', 'leurs', 'lui', 'elle', 'ils', 'elles', 'nous', 'vous', 'je', 'tu', 'il', 'on',
    'que', 'qui', 'quoi', 'où', 'quand', 'comment', 'pourquoi', 'comme', 'très', 'plus', 'moins', 'tout', 'tous',
    'toute', 'toutes', 'aussi', 'bien', 'même', 'si', 'déjà', 'encore', 'toujours', 'jamais', 'souvent', 'peu',
    'beaucoup', 'trop', 'assez', 'en', 'au', 'aux', 'qu', 'd', 's', 'l', 'm', 'n', 't', 'y', 'film', 'films', 'cinema',
    'cinéma'
}

PREPROCESSED_DIR = Path('output/preprocessed')
PREPARED_ALL_PATH = PREPROCESSED_DIR / 'all_prepared.csv'
EMBEDDINGS_ALL_PATH = PREPROCESSED_DIR / 'all_embeddings.npy'
FILM_SLUGS = ['fightclub', 'interstellar']
FILM_PREPARED_PATHS = {slug: PREPROCESSED_DIR / f'{slug}_prepared.csv' for slug in FILM_SLUGS}
FILM_EMBEDDINGS_PATHS = {slug: PREPROCESSED_DIR / f'{slug}_embeddings.npy' for slug in FILM_SLUGS}


def load_preprocessed_data() -> pd.DataFrame:
    if not PREPARED_ALL_PATH.exists():
        raise FileNotFoundError(
            "Preprocessed file not found. Run pretraitement_critiques.py first to generate the data."
        )
    return pd.read_csv(PREPARED_ALL_PATH, encoding='utf-8')


def load_preprocessed_embeddings() -> np.ndarray:
    if not EMBEDDINGS_ALL_PATH.exists():
        raise FileNotFoundError(
            "Preprocessed embeddings not found. Run pretraitement_critiques.py first to generate them."
        )
    return np.load(EMBEDDINGS_ALL_PATH)


def build_graph(embeddings: np.ndarray, threshold: float = 0.7) -> tuple[nx.Graph, np.ndarray]:
    print('Building similarity graph...')
    similarities = cosine_similarity(embeddings)
    np.fill_diagonal(similarities, 0)
    i, j = np.where(np.triu(similarities >= threshold, 1))
    edges = ((int(a), int(b), float(similarities[a, b])) for a, b in zip(i, j))
    graph = nx.Graph()
    graph.add_nodes_from(range(len(embeddings)))
    graph.add_weighted_edges_from(edges)
    print(f'   Graph: {graph.number_of_nodes()} nodes / {graph.number_of_edges()} edges')
    return graph, similarities


def find_optimal_k(embeddings: np.ndarray, max_k: int = 15) -> int:
    limit = max(2, min(max_k, len(embeddings) // 20 or 2))
    best_k, best_score = 2, -1.0
    print('Finding optimal number of clusters...')
    for k in range(2, limit + 1):
        labels = KMeans(k, random_state=42, n_init=10, max_iter=300).fit_predict(embeddings)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(embeddings, labels)
        print(f'   {k} clusters: silhouette score = {score:.3f}')
        if score > best_score:
            best_k, best_score = k, score
    print(f'   Best number of clusters: {best_k} (score: {best_score:.3f})')
    return best_k


def cluster_reviews(embeddings: np.ndarray) -> np.ndarray:
    embeddings_norm = normalize(embeddings)
    labels = KMeans(find_optimal_k(embeddings_norm), random_state=42, n_init=10, max_iter=300).fit_predict(embeddings_norm)
    uniques, counts = np.unique(labels, return_counts=True)
    for k, c in zip(uniques, counts):
        print(f'   Cluster {k}: {c} reviews')
    return labels


def vectorize_texts(texts: List[str]) -> tuple[np.ndarray, np.ndarray]:
    vectorizer = TfidfVectorizer(max_features=500, stop_words=list(STOP_WORDS), ngram_range=(1, 2), min_df=2)
    matrix = vectorizer.fit_transform(texts)
    return matrix, vectorizer.get_feature_names_out()


def extract_keywords_per_review(tfidf: np.ndarray, features: np.ndarray, top_n: int = 5) -> List[str]:
    indices = np.argsort(tfidf.toarray(), axis=1)[:, -top_n:]
    return [', '.join(features[row[row > -1]][::-1]) or 'N/A' for row in indices]


def extract_keywords_per_cluster(tfidf: np.ndarray, features: np.ndarray, labels: np.ndarray, top_n: int = 5) -> dict:
    results = {}
    global_mean = tfidf.mean(axis=0).A1
    for cluster in np.unique(labels):
        mask = labels == cluster
        if mask.sum() < 3:
            results[cluster] = 'N/A'
            continue
        cluster_mean = tfidf[mask].mean(axis=0).A1
        others_mean = tfidf[~mask].mean(axis=0).A1 if (~mask).any() else global_mean
        diff = cluster_mean - others_mean
        words = [features[i] for i in diff.argsort()[::-1] if diff[i] > 0][:top_n]
        results[cluster] = ', '.join(words) or 'N/A'
    return results


def name_clusters(keywords: dict, top_n: int = 3) -> dict:
    return {k: ' / '.join(words.split(', ')[:top_n]) if words != 'N/A' else f'Cluster {k}' for k, words in keywords.items()}


def create_hover_text(row: pd.Series, with_cluster: bool) -> str:
    blocks = [f"<b>Keywords:</b> {row['keywords']}"]
    if with_cluster:
        blocks += [f"<b>Cluster:</b> {row['cluster_name']}", f"<b>Themes:</b> {row['cluster_keywords']}"]
    if 'rating' in row:
        blocks.append(f"<b>Rating:</b> {row['rating']}")
    if pd.notna(row.get('review_title')):
        blocks.append(f"<b>Title:</b> {row['review_title']}")
    return '<br>'.join(blocks)


def visualize_semantic_map(embeddings: np.ndarray, df: pd.DataFrame, labels: np.ndarray | None, tfidf: np.ndarray,
                           features: np.ndarray, output_dir: str = 'output', output_name: str = 'carte_semantique_interactive.html',
                           title_override: str | None = None, save_html: bool = True) -> tuple[np.ndarray, go.Figure]:
    Path(output_dir).mkdir(exist_ok=True)
    print('Dimensionality reduction with t-SNE...')
    coords = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000).fit_transform(embeddings)
    df_plot = df.copy()
    df_plot[['x', 'y']] = coords
    df_plot['keywords'] = extract_keywords_per_review(tfidf, features)

    if labels is not None:
        df_plot['cluster'] = labels
        themes = extract_keywords_per_cluster(tfidf, features, labels)
        df_plot['cluster_keywords'] = df_plot['cluster'].map(themes)
        df_plot['cluster_name'] = df_plot['cluster'].map(name_clusters(themes))

    df_plot['hover_text'] = df_plot.apply(lambda row: create_hover_text(row, labels is not None), axis=1)

    if labels is not None:
        palette = px.colors.qualitative.Set3 + px.colors.qualitative.Pastel + px.colors.qualitative.Dark2 + px.colors.qualitative.Light24
        fig = go.Figure()
        for idx, cluster in enumerate(sorted(df_plot['cluster'].unique())):
            subset = df_plot[df_plot['cluster'] == cluster]
            fig.add_trace(go.Scatter(
                x=subset['x'], y=subset['y'], mode='markers', name=subset['cluster_name'].iloc[0],
                marker=dict(size=8, color=palette[idx % len(palette)], opacity=0.7, line=dict(width=1, color='white')),
                text=subset['hover_text'], hovertemplate='%{text}<extra></extra>'
            ))
        title = title_override or 'Interactive semantic map'
    else:
        fig = px.scatter(
            df_plot, x='x', y='y', color=df_plot.get('rating', pd.Series(['Neutral']*len(df_plot))),
            color_continuous_scale='Viridis', title='Interactive semantic map'
        )
        fig.update_traces(marker=dict(size=8, opacity=0.7, line=dict(width=1, color='white')), text=df_plot['hover_text'],
                          hovertemplate='%{text}<extra></extra>')
        title = fig.layout.title.text

    fig.update_layout(title=title, width=1400, height=900, font=dict(size=12), title_font_size=18)
    if save_html:
        output_path = Path(output_dir, output_name)
        fig.write_html(output_path)
        print(f'Interactive semantic map saved in {output_path}')
    return coords, fig


def generate_maps_by_film(film_data: Dict[str, pd.DataFrame],
                          film_embeddings: Dict[str, np.ndarray],
                          base_output: str = 'output') -> Dict[str, tuple[np.ndarray, go.Figure]]:
    results = {}
    for film_slug, film_df in film_data.items():
        if film_slug not in film_embeddings:
            print(f"Missing embeddings for '{film_slug}', map skipped.")
            continue
        film_embeddings_array = film_embeddings[film_slug]

        print(f"\n--- Map for film '{film_slug or 'unknown'}' ({len(film_df)} reviews) ---")
        labels_film = cluster_reviews(film_embeddings_array)
        tfidf_film, features_film = vectorize_texts(film_df['review_content_clean'].tolist())
        coords_film, fig_film = visualize_semantic_map(
            film_embeddings_array,
            film_df,
            labels_film,
            tfidf_film,
            features_film,
            output_dir=base_output,
            output_name=f'carte_semantique_interactive_{film_slug or "unknown"}.html',
            title_override=f'Interactive semantic map - {film_slug or "Film"}',
            save_html=False
        )
        np.save(Path(base_output) / f'embeddings_2d_{film_slug or "unknown"}.npy', coords_film)
        film_df.assign(cluster=labels_film).to_csv(
            Path(base_output) / f'reviews_{film_slug or "unknown"}_clusters.csv',
            index=False,
            encoding='utf-8'
        )
        results[film_slug or 'unknown'] = (coords_film, fig_film)
    return results


def assemble_maps(figures: List[tuple[str, go.Figure]], output_path: Path):
    output_path.parent.mkdir(exist_ok=True)
    sections = []
    include_js = 'cdn'
    for title, fig in figures:
        html_fragment = to_html(fig, include_plotlyjs=include_js, full_html=False)
        sections.append(f'<section style="margin-bottom:48px">\n<h2>{title}</h2>\n{html_fragment}\n</section>')
        include_js = False
    page = f"""
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<title>Semantic maps of reviews</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 20px; background: #f8f9fb; }}
h1 {{ text-align: center; margin-bottom: 32px; }}
section {{ background: #fff; padding: 16px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }}
section + section {{ margin-top: 32px; }}
</style>
</head>
<body>
<h1>Semantic maps of reviews</h1>
{''.join(sections)}
</body>
</html>
"""
    output_path.write_text(page, encoding='utf-8')
    print(f'Consolidated page created: {output_path}')


def main():
    print('=== Semantic analysis of reviews ===\n')
    df = load_preprocessed_data()
    if 'film_slug' not in df.columns:
        raise KeyError("Column 'film_slug' is missing from preprocessed data.")
    print(f'   {len(df)} reviews loaded\n')

    embeddings = load_preprocessed_embeddings()
    print(f'   Embeddings loaded: shape {embeddings.shape}\n')

    graph, _ = build_graph(embeddings)
    print()

    labels = cluster_reviews(embeddings)
    print()

    tfidf, features = vectorize_texts(df['review_content_clean'].tolist())
    coords, fig_global = visualize_semantic_map(embeddings, df, labels, tfidf, features,
                                                 output_name='carte_semantique_interactive.html',
                                                 title_override='Interactive semantic map - All films',
                                                 save_html=False)

    figures = [('All films', fig_global)]

    film_data = {}
    film_embeddings = {}
    for slug, csv_path in FILM_PREPARED_PATHS.items():
        if csv_path.exists():
            film_data[slug] = pd.read_csv(csv_path, encoding='utf-8')
        else:
            print(f"Missing preprocessed data for '{slug}' ({csv_path}).")
    for slug, emb_path in FILM_EMBEDDINGS_PATHS.items():
        if emb_path.exists():
            film_embeddings[slug] = np.load(emb_path)
        else:
            print(f"Missing preprocessed embeddings for '{slug}' ({emb_path}).")

    film_maps = generate_maps_by_film(film_data, film_embeddings)
    for film_slug, (_, figure) in film_maps.items():
        title = f'Semantic map - {film_slug or "Film"}'
        figures.append((title, figure))

    assemble_maps(figures, Path('output/cartes_semantiques.html'))

    Path('output').mkdir(exist_ok=True)
    np.save('output/embeddings.npy', embeddings)
    np.save('output/embeddings_2d.npy', coords)
    np.save('output/clusters.npy', labels)
    df.assign(cluster=labels).to_csv('output/reviews_with_clusters.csv', index=False, encoding='utf-8')
    nx.write_graphml(graph, 'output/graphe_semantique.graphml')
    print('=== Analysis completed ===')


if __name__ == '__main__':
    main()
