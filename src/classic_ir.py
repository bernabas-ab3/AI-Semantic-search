import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


RELEVANCE_PATH = Path("data/relevance_judgments.csv")


def preprocess_text(text):
    """Tokenize, lowercase, remove punctuation, and remove stop words."""
    text = str(text).lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return [token for token in tokens if token not in ENGLISH_STOP_WORDS and len(token) > 1]


def document_label(row, fallback_number):
    """Use the dataset id when available, otherwise use the row number."""
    if "id" in row and str(row["id"]).strip():
        return str(row["id"])
    return str(fallback_number)


def build_inverted_index(df):
    """Create a term-to-document-list inverted index."""
    inverted_index = {}

    for position, (_, row) in enumerate(df.iterrows(), start=1):
        doc_id = document_label(row, position)
        searchable_text = f"{row.get('title', '')} {row.get('text', '')}"
        unique_terms = set(preprocess_text(searchable_text))

        for term in unique_terms:
            inverted_index.setdefault(term, set()).add(doc_id)

    return {term: sorted(doc_ids, key=lambda value: int(value) if value.isdigit() else value) for term, doc_ids in sorted(inverted_index.items())}


def inverted_index_preview(inverted_index, limit=12):
    """Return a small readable preview of the inverted index."""
    return [
        {"term": term, "document_ids": ", ".join(doc_ids)}
        for term, doc_ids in list(inverted_index.items())[:limit]
    ]


def boolean_retrieval(query, inverted_index):
    """Return documents that contain every important query term."""
    query_terms = preprocess_text(query)

    if not query_terms:
        return []

    matching_sets = [set(inverted_index.get(term, [])) for term in query_terms]

    if not matching_sets:
        return []

    return sorted(set.intersection(*matching_sets), key=lambda value: int(value) if value.isdigit() else value)


def vector_space_search(query, df, top_k=5):
    """Rank documents with a classic TF-IDF Vector Space Model."""
    texts = (df["title"].astype(str) + " " + df["text"].astype(str)).tolist()

    vectorizer = TfidfVectorizer(
        tokenizer=preprocess_text,
        token_pattern=None,
        lowercase=False,
    )
    document_matrix = vectorizer.fit_transform(texts)
    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(query_vector, document_matrix)[0]
    best_indexes = np.argsort(scores)[::-1][:top_k]

    columns = ["title", "category", "text"]
    if "id" in df.columns:
        columns.insert(0, "id")
    if "source_file" in df.columns:
        columns.append("source_file")

    results = df.iloc[best_indexes][columns].copy()
    results["tfidf_score"] = scores[best_indexes]
    results = results[results["tfidf_score"] > 0]
    return results.reset_index(drop=True)


def load_relevance_judgments(path=RELEVANCE_PATH):
    """Load demo queries and relevant document ids for evaluation."""
    judgments = pd.read_csv(path)
    judgments["relevant_ids"] = judgments["relevant_ids"].apply(
        lambda value: {item.strip() for item in str(value).split("|") if item.strip()}
    )
    return judgments


def calculate_metrics(retrieved_ids, relevant_ids):
    """Calculate Precision, Recall, and F-measure."""
    retrieved_ids = set(str(item) for item in retrieved_ids)
    relevant_ids = set(str(item) for item in relevant_ids)

    true_positives = len(retrieved_ids.intersection(relevant_ids))
    precision = true_positives / len(retrieved_ids) if retrieved_ids else 0
    recall = true_positives / len(relevant_ids) if relevant_ids else 0
    f_measure = (2 * precision * recall / (precision + recall)) if precision + recall else 0

    return precision, recall, f_measure


def evaluate_vector_space_model(df, top_k=5, path=RELEVANCE_PATH):
    """Evaluate the TF-IDF Vector Space Model with prepared relevance judgments."""
    judgments = load_relevance_judgments(path)
    rows = []

    for _, judgment in judgments.iterrows():
        results = vector_space_search(judgment["query"], df, top_k=top_k)

        if "id" in results.columns:
            retrieved_ids = results["id"].astype(str).tolist()
        else:
            retrieved_ids = [str(index + 1) for index in results.index]

        precision, recall, f_measure = calculate_metrics(retrieved_ids, judgment["relevant_ids"])
        rows.append(
            {
                "query": judgment["query"],
                "retrieved_ids": ", ".join(retrieved_ids) if retrieved_ids else "None",
                "relevant_ids": ", ".join(sorted(judgment["relevant_ids"], key=int)),
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f_measure": round(f_measure, 3),
            }
        )

    return pd.DataFrame(rows)
