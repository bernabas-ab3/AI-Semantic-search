# AI-Driven Semantic Search

A lightweight Information Storage and Retrieval (ISR) mini project built with Python, Streamlit, sentence embeddings, and cosine similarity.

The app lets a user type a natural language query and returns documents that are semantically related to the query, even when the exact words are different.

## Project Features

- Loads a small CSV document collection
- Uses `all-MiniLM-L6-v2` from `sentence-transformers`
- Converts documents into embeddings
- Stores embeddings locally in the `embeddings/` folder
- Accepts user search queries
- Ranks documents using cosine similarity
- Shows top matching documents with similarity scores
- Includes a polished Streamlit interface
- Provides optional multi-file CSV/TXT upload
- Includes a simple keyword baseline for classroom comparison
- Includes classic ISR preprocessing
- Builds an inverted index
- Demonstrates a TF-IDF Vector Space Model
- Evaluates retrieval using Precision, Recall, and F-measure
- Keeps a small search history in the sidebar
- Allows the user to change the number of results

## Folder Structure

```text
AI-Semantic-Search/
├── app.py
├── build_index.py
├── requirements.txt
├── README.md
├── data/
│   ├── relevance_judgments.csv
│   └── sample_documents.csv
├── embeddings/
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── classic_ir.py
    ├── data_utils.py
    └── semantic_search.py
```

## Installation

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Build the local embedding index

```powershell
python build_index.py
```

This creates:

```text
embeddings/document_embeddings.npy
embeddings/document_metadata.csv
```

### 5. Run the Streamlit app

```powershell
streamlit run app.py
```

Streamlit will show a local URL, usually:

```text
http://localhost:8501
```

## How Semantic Search Works

Traditional search often depends on exact keyword matching. If a user searches for:

```text
doctors for remote villages
```

a keyword search may only rank documents highly if they contain words like `doctors`, `remote`, or `villages`.

Semantic search works differently:

1. Each document is converted into an embedding, which is a numeric vector that represents meaning.
2. The user's query is converted into another embedding.
3. Cosine similarity compares the query vector with every document vector.
4. The documents with the highest similarity scores are returned first.

Because of this, the system can match:

```text
doctors for remote villages
```

with a document about:

```text
telemedicine for rural patients
```

even if the exact words are not the same.

## Keyword Search vs Semantic Search

| Keyword Search | Semantic Search |
| --- | --- |
| Matches exact words | Matches meaning |
| Simple and fast | More intelligent |
| Can miss related ideas | Finds related concepts |
| Example: `car` may not match `vehicle` | Example: `car` can match `vehicle` |
| Best for exact names or codes | Best for natural language questions |

