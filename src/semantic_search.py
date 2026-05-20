from pathlib import Path
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "all-MiniLM-L6-v2"
DATA_PATH = Path("data/sample_documents.csv")
EMBEDDINGS_DIR = Path("embeddings")
EMBEDDINGS_PATH = EMBEDDINGS_DIR / "document_embeddings.npy"
METADATA_PATH = EMBEDDINGS_DIR / "document_metadata.csv"
KEYWORD_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "with",
}


def keyword_terms(query):
    """Return useful exact-match words for the keyword baseline."""
    words = re.findall(r"\w+", query.lower())
    return {word for word in words if len(word) >= 2 and word not in KEYWORD_STOP_WORDS}


def load_documents(csv_path=DATA_PATH):
    """Load a CSV file and prepare a text column for semantic search."""
    df = pd.read_csv(csv_path)

    if "text" not in df.columns:
        raise ValueError("The dataset must contain a 'text' column.")

    if "title" not in df.columns:
        df["title"] = [f"Document {number}" for number in range(1, len(df) + 1)]

    if "category" not in df.columns:
        df["category"] = "General"

    df = df.fillna("")
    df["search_text"] = df["title"].astype(str) + ". " + df["text"].astype(str)
    return df


def load_model(model_name=MODEL_NAME):
    """Load the pretrained sentence-transformer model."""
    return SentenceTransformer(model_name)


def create_embeddings(model, texts):
    """Convert sentences/documents into numeric vectors."""
    return model.encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def save_index(df, embeddings):
    """Store embeddings and document metadata locally."""
    EMBEDDINGS_DIR.mkdir(exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    df.drop(columns=["search_text"], errors="ignore").to_csv(METADATA_PATH, index=False)


def index_is_ready(expected_rows):
    """Check whether a saved embedding index already exists."""
    if not EMBEDDINGS_PATH.exists() or not METADATA_PATH.exists():
        return False

    try:
        saved_metadata = pd.read_csv(METADATA_PATH)
        saved_embeddings = np.load(EMBEDDINGS_PATH)
    except Exception:
        return False

    return len(saved_metadata) == expected_rows and len(saved_embeddings) == expected_rows


def build_or_load_index(csv_path=DATA_PATH, model_name=MODEL_NAME, force_rebuild=False):
    """Load documents, load or create embeddings, and return everything needed for search."""
    df = load_documents(csv_path)
    model = load_model(model_name)

    if index_is_ready(len(df)) and not force_rebuild:
        embeddings = np.load(EMBEDDINGS_PATH)
        metadata = pd.read_csv(METADATA_PATH).fillna("")
        metadata["search_text"] = metadata["title"].astype(str) + ". " + metadata["text"].astype(str)
        return metadata, embeddings, model

    embeddings = create_embeddings(model, df["search_text"])
    save_index(df, embeddings)
    return df, embeddings, model


def semantic_search(query, df, embeddings, model, top_k=5):
    """Rank documents by meaning using cosine similarity."""
    query_embedding = create_embeddings(model, [query])
    scores = cosine_similarity(query_embedding, embeddings)[0]
    best_indexes = np.argsort(scores)[::-1][:top_k]

    result_columns = ["title", "category", "text"]
    if "id" in df.columns:
        result_columns.insert(0, "id")
    if "source_file" in df.columns:
        result_columns.append("source_file")

    results = df.iloc[best_indexes][result_columns].copy()
    results["score"] = scores[best_indexes]
    return results.reset_index(drop=True)


def keyword_score(query, text):
    """Simple keyword baseline used only for classroom comparison."""
    query_words = keyword_terms(query)
    text_words = re.findall(r"\w+", text.lower())

    if not query_words:
        return 0

    return sum(1 for word in text_words if word in query_words)


def keyword_search(query, df, top_k=5):
    """Rank documents by exact word overlap."""
    result_columns = ["title", "category", "text"]
    if "id" in df.columns:
        result_columns.insert(0, "id")
    if "source_file" in df.columns:
        result_columns.append("source_file")

    results = df[result_columns].copy()
    results["keyword_matches"] = results["text"].apply(lambda text: keyword_score(query, text))
    results = results[results["keyword_matches"] > 0]
    results = results.sort_values("keyword_matches", ascending=False)
    return results.head(top_k).reset_index(drop=True)
