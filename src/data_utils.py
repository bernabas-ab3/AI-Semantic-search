from io import BytesIO

import pandas as pd


def read_uploaded_documents(file_name, file_bytes):
    """Turn a small uploaded CSV or TXT file into a document DataFrame."""
    lower_name = file_name.lower()

    if lower_name.endswith(".csv"):
        df = pd.read_csv(BytesIO(file_bytes))
        if "text" not in df.columns:
            raise ValueError("CSV uploads need a column named 'text'.")

        if "title" not in df.columns:
            df["title"] = [f"Uploaded Document {i}" for i in range(1, len(df) + 1)]

        if "category" not in df.columns:
            df["category"] = "Uploaded"

        df = df[["title", "category", "text"]].fillna("")
        df["search_text"] = df["title"].astype(str) + ". " + df["text"].astype(str)
        return df

    if lower_name.endswith(".txt"):
        content = file_bytes.decode("utf-8", errors="ignore")
        paragraphs = [part.strip() for part in content.split("\n\n") if part.strip()]

        if not paragraphs:
            paragraphs = [line.strip() for line in content.splitlines() if line.strip()]

        return pd.DataFrame(
            {
                "title": [f"Text Block {i}" for i in range(1, len(paragraphs) + 1)],
                "category": "Uploaded TXT",
                "text": paragraphs,
                "search_text": paragraphs,
            }
        )

    raise ValueError("Please upload a CSV or TXT file.")
