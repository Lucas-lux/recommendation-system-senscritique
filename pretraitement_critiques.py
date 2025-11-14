import os
import re
import unicodedata
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output/preprocessed")
DATA_FILES: Dict[str, Path] = {
    "fightclub": DATA_DIR / "fightclub_critiques.csv",
    "interstellar": DATA_DIR / "interstellar_critique.csv",
}

os.environ.setdefault("OMP_NUM_THREADS", "8")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if ord(ch) < 128)
    text = re.sub(r"[^\w\s.,!?;:()\"'\-]", " ", text)
    return " ".join(text.split()).strip()


def load_csv(path: Path, slug: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    df = df.copy()
    df["review_title"] = df.get("review_title", "").fillna("Sans titre")
    df["review_content_clean"] = df.get("review_content", "").map(clean_text)
    df = df[df["review_content_clean"].str.len() > 50].reset_index(drop=True)
    df["film_slug"] = slug
    return df


def save_data(df: pd.DataFrame, embeddings: np.ndarray, slug: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / f"{slug}_prepared.csv", index=False, encoding="utf-8")
    np.save(OUTPUT_DIR / f"{slug}_embeddings.npy", embeddings)


def main():
    print("=== Preprocessing reviews ===\n")
    model = SentenceTransformer(MODEL_NAME)
    dfs = []
    embeddings_list = []

    for slug, path in DATA_FILES.items():
        print(f"Processing file '{path.name}' for '{slug}'")
        df = load_csv(path, slug)
        print(f"   {len(df)} reviews retained after cleaning")
        embeddings = model.encode(df["review_content_clean"].tolist(), batch_size=32, show_progress_bar=True)
        embeddings = embeddings.astype("float32")
        save_data(df, embeddings, slug)
        dfs.append(df)
        embeddings_list.append(embeddings)

    if not dfs:
        raise RuntimeError("No reviews were preprocessed.")

    df_all = pd.concat(dfs, ignore_index=True)
    embeddings_all = np.vstack(embeddings_list)
    df_all.to_csv(OUTPUT_DIR / "all_prepared.csv", index=False, encoding="utf-8")
    np.save(OUTPUT_DIR / "all_embeddings.npy", embeddings_all.astype("float32"))
    print("\nPreprocessing completed. Files saved in 'output/preprocessed/'.")


if __name__ == "__main__":
    main()
