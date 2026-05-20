# Start Here: AI Semantic Search Project

This folder contains the full ISR semantic search project, but it does **not** include the large Python virtual environment/library folder.

Each group member should install the libraries on their own laptop.

## 1. Open Terminal in This Folder

Open PowerShell or VS Code terminal inside this folder:

```powershell
cd "path\to\SEND_TO_GROUP_AI_Semantic_Search"
```

## 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

## 3. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Install Required Libraries

```powershell
pip install -r requirements.txt
```

This installs:

- Streamlit
- sentence-transformers
- scikit-learn
- pandas
- NumPy

## 5. Build or Refresh the Embedding Index

```powershell
python build_index.py
```

This creates or refreshes the local files in the `embeddings` folder.

The first run may take longer because the AI model `all-MiniLM-L6-v2` may download from Hugging Face.

## 6. Run the App

```powershell
streamlit run app.py
```

Then open this link in a browser:

```text
http://localhost:8501
```

## 7. If Streamlit Keeps Running

That is normal. Streamlit keeps running so the web app stays open.

To stop it, press:

```text
Ctrl + C
```

in the terminal where Streamlit is running.

## 8. What to Demo

Try these search queries:

```text
doctor advice without travelling
```

```text
clean electricity for rural hospitals
```

```text
help students learn difficult topics
```

```text
detect suspicious online payments
```

## 9. Teacher Checklist Section

Inside the app, open:

```text
Teacher ISR checklist: preprocessing, inverted index, IR model, ranking, evaluation
```

This section shows:

- Preprocessed query/document tokens
- Inverted index table
- Boolean retrieval result ids
- TF-IDF Vector Space Model ranking
- Precision, Recall, and F-measure

## 10. Important Files

- `app.py` - Streamlit web interface
- `src/semantic_search.py` - semantic search logic
- `src/classic_ir.py` - teacher-required ISR logic: preprocessing, inverted index, TF-IDF, evaluation
- `src/data_utils.py` - uploaded CSV/TXT document handling
- `data/sample_documents.csv` - sample dataset
- `data/relevance_judgments.csv` - relevant document ids used for evaluation metrics
- `docs/group_project_guide.pdf` - explanation for group members
- `docs/presentation_report.md` - presentation report
- `requirements.txt` - libraries to install

## 11. Simple Explanation

The app converts documents and user queries into embeddings, which are number vectors that represent meaning.

Then it uses cosine similarity to find which document vectors are closest to the query vector.

That is why it can find relevant documents even when the exact query words are different.
