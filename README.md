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
├── docs/
│   └── presentation_report.md
├── embeddings/
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── classic_ir.py
    ├── data_utils.py
    └── semantic_search.py
```

## Installation

### 1. Open the project folder

```powershell
cd "c:\Users\Abrham\OneDrive\Desktop\UV class\ISR lab project"
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Build the local embedding index

```powershell
python build_index.py
```

This creates:

```text
embeddings/document_embeddings.npy
embeddings/document_metadata.csv
```

### 6. Run the Streamlit app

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

## Teacher Requirement Checklist

| Teacher Requirement | How This Project Satisfies It |
| --- | --- |
| Create a group of 5-6 students | Add the group member names on the presentation cover page |
| Select one title related to search engine, digital library, recommendation system, or multimedia retrieval | Title: AI-Driven Semantic Search |
| Create 5-10 documents or texts | The sample dataset contains 32 documents, which is more than the required minimum |
| Create user query | Users type queries in the Streamlit search bar; demo queries are also provided |
| Preprocess the documents | `src/classic_ir.py` tokenizes, lowercases, removes punctuation, and removes stop words |
| Create inverted index | `build_inverted_index()` creates a term-to-document inverted index |
| Use IR models | The app uses a classic TF-IDF Vector Space Model and AI embedding vector search |
| Creating ranking | Results are ranked by cosine similarity |
| Evaluate the model | `data/relevance_judgments.csv` is used to calculate Precision, Recall, and F-measure |

## Classic ISR Components

The teacher checklist is shown inside the app in the section:

```text
Teacher ISR checklist: preprocessing, inverted index, IR model, ranking, evaluation
```

This section demonstrates:

- Preprocessed query/document tokens
- Inverted index preview
- Boolean retrieval ids
- TF-IDF Vector Space Model ranking
- Precision, Recall, and F-measure evaluation

The classic ISR logic is in:

```text
src/classic_ir.py
```

The evaluation queries and relevant document ids are in:

```text
data/relevance_judgments.csv
```

## Demo Queries

Try these in the app:

- `medical help for remote villages`
- `students learning with technology`
- `protecting money from fraud`
- `clean energy for hospitals`
- `finding products by meaning`
- `detecting attacks in computer networks`

## Custom Dataset Format

You can upload one or more CSV files with this format:

```csv
title,category,text
Example Title,Example Category,This is the document text that will be searched.
```

Only the `text` column is required. If `title` or `category` is missing, the app creates simple default values.

You can also upload one or more `.txt` files. The app treats each paragraph as a separate document and combines all uploaded files into one temporary search collection.

## Main Files

- `app.py` - Streamlit user interface
- `src/semantic_search.py` - document loading, embeddings, cosine similarity, ranking
- `src/classic_ir.py` - preprocessing, inverted index, TF-IDF ranking, evaluation
- `src/data_utils.py` - CSV/TXT upload helper
- `build_index.py` - rebuilds local embeddings
- `data/sample_documents.csv` - sample dataset
- `data/relevance_judgments.csv` - demo relevance judgments for metrics
- `docs/presentation_report.md` - short report for presentation

## Notes for Presentation

During the demo, search with phrases that do not exactly appear in the dataset. This makes the semantic search advantage easier to see.

Good example:

```text
doctor advice without travelling
```

The app should find documents about telemedicine or remote healthcare because their meaning is similar.

## Limitations

- The sample dataset is small.
- The app uses a pretrained model instead of training a new model.
- Uploading very large files may be slow on a normal laptop.
- Highlighting is based on exact words only, while ranking is semantic.

## Future Improvements

- Add PDF upload
- Add voice search
- Add larger datasets
- Add filters by category
- Add charts showing score distribution
