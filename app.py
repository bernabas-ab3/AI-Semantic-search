import html
import re

import pandas as pd
import streamlit as st

from src.classic_ir import (
    boolean_retrieval,
    build_inverted_index,
    evaluate_vector_space_model,
    inverted_index_preview,
    preprocess_text,
    vector_space_search,
)
from src.data_utils import read_uploaded_documents
from src.semantic_search import (
    KEYWORD_STOP_WORDS,
    MODEL_NAME,
    build_or_load_index,
    create_embeddings,
    keyword_search,
    semantic_search,
)


st.set_page_config(
    page_title="AI Semantic Search | ISR Mini Project",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


if "color_theme" not in st.session_state:
    st.session_state.color_theme = "Light"


THEME_CSS = {
    "Light": """
<style>
    :root {
        --app-background:
            radial-gradient(circle at top left, rgba(37, 99, 235, 0.08), transparent 34rem),
            linear-gradient(135deg, #f6f7fb 0%, #ffffff 45%, #f7fbf7 100%);
        --panel-bg: rgba(255, 255, 255, 0.94);
        --ink: #172033;
        --muted: #647084;
        --line: #dfe5f1;
        --shadow: 0 12px 30px rgba(20, 31, 51, 0.07);
        --accent: #2563eb;
        --accent-text: #ffffff;
        --accent-soft: #eaf1ff;
        --score-text: #184fb5;
        --badge-bg: #e9f8f1;
        --badge-text: #11745a;
        --badge-border: #c7ecd9;
        --field-bg: #ffffff;
        --field-text: #172033;
        --field-border: #cfd7e6;
        --placeholder: #8793a7;
        --button-bg: #ffffff;
        --button-text: #172033;
        --button-border: #cfd7e6;
        --button-hover: #eef4ff;
        --result-text: #38445a;
        --mark-bg: #fff0a8;
        --mark-text: #172033;
        --empty-bg: rgba(255, 255, 255, 0.76);
        --sidebar-bg: #ffffff;
        --sidebar-panel: #f8fafc;
        --sidebar-text: #172033;
        --sidebar-muted: #647084;
        --sidebar-line: #dfe5f1;
        --sidebar-field-bg: #ffffff;
        --sidebar-button-bg: #f8fafc;
        --sidebar-button-hover: #eaf1ff;
    }
</style>
""",
    "Dark": """
<style>
    :root {
        --app-background:
            radial-gradient(circle at top left, rgba(96, 165, 250, 0.13), transparent 34rem),
            linear-gradient(135deg, #0b1120 0%, #111827 52%, #10151f 100%);
        --panel-bg: rgba(18, 27, 42, 0.95);
        --ink: #f8fafc;
        --muted: #b6c2d2;
        --line: #2d3b52;
        --shadow: 0 18px 44px rgba(0, 0, 0, 0.28);
        --accent: #60a5fa;
        --accent-text: #07111f;
        --accent-soft: #173a62;
        --score-text: #dbeafe;
        --badge-bg: #123c38;
        --badge-text: #c7fff2;
        --badge-border: #1e6259;
        --field-bg: #0f172a;
        --field-text: #f8fafc;
        --field-border: #334155;
        --placeholder: #94a3b8;
        --button-bg: #182235;
        --button-text: #f8fafc;
        --button-border: #334155;
        --button-hover: #243149;
        --result-text: #d8e0ec;
        --mark-bg: #fde68a;
        --mark-text: #1f2937;
        --empty-bg: rgba(15, 23, 42, 0.78);
        --sidebar-bg: #070b14;
        --sidebar-panel: #101827;
        --sidebar-text: #f8fafc;
        --sidebar-muted: #aab8cb;
        --sidebar-line: #273449;
        --sidebar-field-bg: #0b1120;
        --sidebar-button-bg: #111a2d;
        --sidebar-button-hover: #1e293b;
    }
</style>
""",
}


COMMON_CSS = """
<style>
    .stApp {
        background: var(--app-background);
        color: var(--ink);
    }

    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp h5,
    .stApp h6,
    .stApp label,
    .stApp [data-testid="stMarkdownContainer"] {
        color: var(--ink);
    }

    .main .block-container {
        max-width: 1120px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: var(--sidebar-bg);
        border-right: 1px solid var(--sidebar-line);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] p {
        color: var(--sidebar-text) !important;
    }

    [data-testid="stSidebar"] small,
    [data-testid="stSidebar"] .stCaptionContainer,
    [data-testid="stSidebar"] .stCaptionContainer p {
        color: var(--sidebar-muted) !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: var(--sidebar-line);
    }

    .hero {
        text-align: center;
        padding: 1.25rem 1rem 1.65rem;
    }

    .hero h1 {
        font-size: clamp(2.1rem, 5vw, 4rem);
        line-height: 1.02;
        margin-bottom: 0.75rem;
        letter-spacing: 0;
        color: var(--ink);
    }

    .hero p {
        max-width: 730px;
        margin: 0 auto;
        color: var(--muted);
        font-size: 1.05rem;
    }

    .stat-card {
        background: var(--panel-bg);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem 1.1rem;
        box-shadow: var(--shadow);
        min-height: 92px;
    }

    .stat-card span {
        display: block;
        color: var(--muted);
        font-size: 0.82rem;
        margin-bottom: 0.3rem;
    }

    .stat-card strong {
        font-size: 1.4rem;
        color: var(--ink);
    }

    .search-shell {
        background: var(--panel-bg);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1.25rem;
        box-shadow: var(--shadow);
        margin-top: 0.8rem;
    }

    div[data-testid="stTextInput"] input {
        background: var(--field-bg) !important;
        color: var(--field-text) !important;
        border-radius: 8px;
        border: 1px solid var(--field-border);
        min-height: 3.15rem;
        font-size: 1rem;
    }

    div[data-testid="stTextInput"] input::placeholder {
        color: var(--placeholder) !important;
        opacity: 1;
    }

    div[data-testid="stTextInput"] input:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14);
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button {
        background: var(--button-bg);
        color: var(--button-text);
        border-radius: 8px;
        border: 1px solid var(--button-border);
        min-height: 2.85rem;
        font-weight: 650;
    }

    div.stButton > button:hover,
    div.stButton > button:focus {
        background: var(--button-hover);
        color: var(--button-text);
        border-color: var(--accent);
    }

    div[data-testid="stFormSubmitButton"] button {
        background: var(--accent);
        color: var(--accent-text);
        border-color: var(--accent);
    }

    div[data-testid="stFormSubmitButton"] button:hover,
    div[data-testid="stFormSubmitButton"] button:focus {
        background: var(--accent);
        color: var(--accent-text);
        border-color: var(--accent);
    }

    [data-testid="stFileUploader"] section {
        background: var(--field-bg);
        border-color: var(--field-border);
    }

    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploader"] section * {
        color: var(--ink) !important;
    }

    [data-testid="stSidebar"] div.stButton > button {
        background: var(--sidebar-button-bg);
        color: var(--sidebar-text) !important;
        border-color: var(--sidebar-line);
    }

    [data-testid="stSidebar"] div.stButton > button:hover,
    [data-testid="stSidebar"] div.stButton > button:focus {
        background: var(--sidebar-button-hover);
        color: var(--sidebar-text) !important;
        border-color: var(--accent);
    }

    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        background: var(--sidebar-field-bg);
        border-color: var(--sidebar-line);
    }

    [data-testid="stSidebar"] [data-testid="stFileUploader"] section,
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section * {
        color: var(--sidebar-text) !important;
    }

    .result-card {
        background: var(--panel-bg);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem 1.1rem;
        margin: 0.8rem 0;
        box-shadow: var(--shadow);
    }

    .result-topline {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.7rem;
        margin-bottom: 0.5rem;
    }

    .badge {
        background: var(--badge-bg);
        color: var(--badge-text);
        border: 1px solid var(--badge-border);
        border-radius: 999px;
        padding: 0.25rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .score {
        background: var(--accent-soft);
        color: var(--score-text);
        border-radius: 999px;
        padding: 0.25rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 800;
        white-space: nowrap;
    }

    .result-card h3 {
        color: var(--ink);
        font-size: 1.08rem;
        margin: 0 0 0.4rem;
        letter-spacing: 0;
    }

    .result-card p {
        color: var(--result-text);
        line-height: 1.58;
        margin: 0;
    }

    .why-note {
        background: var(--accent-soft);
        border: 1px solid var(--line);
        border-radius: 8px;
        color: var(--result-text);
        font-size: 0.88rem;
        line-height: 1.48;
        margin-top: 0.8rem;
        padding: 0.7rem 0.8rem;
    }

    .why-note strong {
        color: var(--ink);
    }

    .why-chip {
        border-bottom: 1px dotted currentColor;
        cursor: help;
        font-weight: 800;
    }

    .snippet-list {
        display: grid;
        gap: 0.5rem;
        margin-top: 0.6rem;
    }

    .snippet {
        border-left: 3px solid var(--accent);
        background: var(--empty-bg);
        border-radius: 6px;
        color: var(--result-text);
        line-height: 1.55;
        margin: 0;
        padding: 0.55rem 0.7rem;
    }

    .snippet-note {
        color: var(--muted);
        font-size: 0.84rem;
        margin-top: 0.45rem;
    }

    mark {
        background: var(--mark-bg);
        color: var(--mark-text);
        padding: 0.05rem 0.16rem;
        border-radius: 4px;
    }

    .empty-state {
        border: 1px dashed var(--line);
        border-radius: 8px;
        background: var(--empty-bg);
        color: var(--muted);
        padding: 1.2rem;
        text-align: center;
    }

    [data-testid="stExpander"] {
        background: var(--panel-bg);
        border-color: var(--line);
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: var(--ink) !important;
    }

    [data-testid="stAlert"] {
        background: var(--empty-bg);
        color: var(--ink);
    }

    .small-note {
        color: var(--muted);
        font-size: 0.9rem;
        margin-top: 0.35rem;
    }

    @media (max-width: 760px) {
        .main .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .hero {
            padding-top: 0.75rem;
        }

        .result-topline {
            align-items: flex-start;
            flex-direction: column;
        }
    }
</style>
"""


st.markdown(THEME_CSS[st.session_state.color_theme] + COMMON_CSS, unsafe_allow_html=True)


def highlight_terms(text, query):
    """Highlight exact query words inside a result card."""
    safe_text = html.escape(str(text))
    words = sorted(set(re.findall(r"\w+", query)), key=len, reverse=True)

    for word in words:
        if len(word) < 3:
            continue

        pattern = re.compile(rf"\b({re.escape(word)})\b", re.IGNORECASE)
        safe_text = pattern.sub(r"<mark>\1</mark>", safe_text)

    return safe_text


def query_words(query):
    """Return meaningful query words for explanations and snippets."""
    words = re.findall(r"\w+", query.lower())
    return {word for word in words if len(word) >= 2 and word not in KEYWORD_STOP_WORDS}


def shared_query_words(query, text):
    """Find exact query words that also appear in a document."""
    words = query_words(query)
    text_words = {word.lower() for word in re.findall(r"\w+", str(text))}
    return sorted(words.intersection(text_words))


def semantic_reason(row, query):
    """Create a simple explanation for why a semantic result was selected."""
    score_percent = row["score"] * 100
    shared_words = shared_query_words(query, row["text"])

    if shared_words:
        word_text = ", ".join(shared_words[:5])
        exact_note = f"It also shares exact words with your query: {word_text}."
    else:
        exact_note = "It may not share the same exact words, but the model found a similar meaning."

    return (
        f"Chosen because its embedding was one of the closest to your query embedding "
        f"(cosine similarity {score_percent:.1f}%). {exact_note} "
        "Higher-ranked results are closer in meaning than lower-ranked documents."
    )


def split_into_sentences(text):
    """Split text into readable sentence-sized parts."""
    pieces = re.split(r"(?<=[.!?])\s+|\n+", str(text))
    return [piece.strip() for piece in pieces if piece.strip()]


def matching_sentence_snippets(text, query, limit=3):
    """Return only sentences that contain exact query words."""
    words = query_words(query)
    sentences = split_into_sentences(text)

    if not words:
        return [], 0

    matches = []
    for sentence in sentences:
        sentence_words = {word.lower() for word in re.findall(r"\w+", sentence)}
        if words.intersection(sentence_words):
            matches.append(sentence)

    return matches[:limit], max(0, len(matches) - limit)


def result_card(number, row):
    """Render one semantic search result as a modern card."""
    score_percent = f"{row['score'] * 100:.1f}%"
    category = html.escape(str(row["category"]))
    source_file = html.escape(str(row.get("source_file", "")).strip())
    badge_text = f"#{number} · {category}"
    if source_file:
        badge_text = f"{badge_text} · {source_file}"

    title = html.escape(str(row["title"]))
    text = highlight_terms(row["text"], st.session_state.query)
    reason = html.escape(semantic_reason(row, st.session_state.query))

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-topline">
                <span class="badge">{badge_text}</span>
                <span class="score" title="{reason}">Similarity {score_percent}</span>
            </div>
            <h3>{title}</h3>
            <p>{text}</p>
            <div class="why-note">
                <strong><span class="why-chip" title="{reason}">Why matched?</span></strong>
                {reason}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def keyword_card(number, row):
    """Render a simple keyword baseline result."""
    category = html.escape(str(row["category"]))
    source_file = html.escape(str(row.get("source_file", "")).strip())
    badge_text = f"#{number} · {category}"
    if source_file:
        badge_text = f"{badge_text} · {source_file}"

    title = html.escape(str(row["title"]))
    snippets, remaining_count = matching_sentence_snippets(row["text"], st.session_state.query)
    snippet_html = ""

    for sentence in snippets:
        snippet_html += f'<p class="snippet">{highlight_terms(sentence, st.session_state.query)}</p>'

    if remaining_count:
        snippet_html += f'<p class="snippet-note">+ {remaining_count} more matching sentence(s) hidden.</p>'

    if not snippet_html:
        snippet_html = '<p class="snippet">No exact matching sentence was found for this keyword result.</p>'

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-topline">
                <span class="badge">{badge_text}</span>
                <span class="score">{int(row['keyword_matches'])} keyword hits</span>
            </div>
            <h3>{title}</h3>
            <div class="snippet-list">{snippet_html}</div>
            <p class="snippet-note">Keyword baseline shows exact matching sentences only.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def vector_space_card(number, row, query_text):
    """Render one classic TF-IDF Vector Space Model result."""
    score_percent = f"{row['tfidf_score'] * 100:.1f}%"
    category = html.escape(str(row["category"]))
    doc_id = html.escape(str(row.get("id", number)))
    source_file = html.escape(str(row.get("source_file", "")).strip())
    badge_text = f"Doc {doc_id} · {category}"
    if source_file:
        badge_text = f"{badge_text} · {source_file}"

    title = html.escape(str(row["title"]))
    snippets, remaining_count = matching_sentence_snippets(row["text"], query_text)

    if snippets:
        snippet_html = ""
        for sentence in snippets:
            snippet_html += f'<p class="snippet">{highlight_terms(sentence, query_text)}</p>'
        if remaining_count:
            snippet_html += f'<p class="snippet-note">+ {remaining_count} more matching sentence(s) hidden.</p>'
    else:
        snippet_html = f'<p class="snippet">{highlight_terms(row["text"], query_text)}</p>'

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-topline">
                <span class="badge">#{number} · {badge_text}</span>
                <span class="score">TF-IDF {score_percent}</span>
            </div>
            <h3>{title}</h3>
            <div class="snippet-list">{snippet_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_default_resources(rebuild_version):
    force_rebuild = rebuild_version > 0
    return build_or_load_index(force_rebuild=force_rebuild)


if "query" not in st.session_state:
    st.session_state.query = ""

if "run_search" not in st.session_state:
    st.session_state.run_search = False

if "search_history" not in st.session_state:
    st.session_state.search_history = []

if "rebuild_version" not in st.session_state:
    st.session_state.rebuild_version = 0


with st.sidebar:
    st.title("🔎 ISR Search")
    st.caption("AI-driven semantic search mini project")

    st.divider()
    st.radio(
        "Appearance",
        options=["Light", "Dark"],
        key="color_theme",
        horizontal=True,
    )

    st.divider()
    top_k = st.slider("Number of results", min_value=3, max_value=10, value=5)
    show_keyword_baseline = st.checkbox("Show keyword baseline", value=True)

    uploaded_files = st.file_uploader(
        "Upload CSV or TXT files",
        type=["csv", "txt"],
        accept_multiple_files=True,
        help="Select one or more files. CSV files should include a text column. Title and category columns are optional.",
    )

    if st.button("Refresh embeddings", use_container_width=True):
        st.session_state.rebuild_version += 1
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.subheader("Search history")

    if st.session_state.search_history:
        for saved_query in st.session_state.search_history:
            if st.button(saved_query, use_container_width=True):
                st.session_state.query = saved_query
                st.session_state.run_search = True
                st.rerun()
    else:
        st.caption("Your recent searches will appear here.")

    st.divider()
    st.caption(f"Model: {MODEL_NAME}")
    st.caption("Embeddings are stored locally in the embeddings folder.")


with st.spinner("Loading model and local document index..."):
    default_df, default_embeddings, model = load_default_resources(st.session_state.rebuild_version)

active_df = default_df
active_embeddings = default_embeddings
dataset_name = "Sample ISR Dataset"

if uploaded_files:
    try:
        uploaded_frames = []

        for uploaded_file in uploaded_files:
            uploaded_df = read_uploaded_documents(uploaded_file.name, uploaded_file.getvalue())
            uploaded_df["source_file"] = uploaded_file.name
            uploaded_frames.append(uploaded_df)

        uploaded_df = pd.concat(uploaded_frames, ignore_index=True)

        with st.spinner(f"Creating embeddings for {len(uploaded_df)} uploaded documents..."):
            active_embeddings = create_embeddings(model, uploaded_df["search_text"])

        active_df = uploaded_df
        file_word = "file" if len(uploaded_files) == 1 else "files"
        dataset_name = f"{len(uploaded_files)} uploaded {file_word}"
        st.sidebar.success(f"Loaded {len(uploaded_df)} documents from {len(uploaded_files)} {file_word}.")
    except ValueError as error:
        st.sidebar.error(str(error))


st.markdown(
    """
    <section class="hero">
        <h1>AI Semantic Search</h1>
        <p>Find documents by meaning, not only by exact words. Built for a clean ISR course demo with sentence embeddings and cosine similarity.</p>
    </section>
    """,
    unsafe_allow_html=True,
)


col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown(
        f'<div class="stat-card"><span>Active dataset</span><strong>{html.escape(dataset_name)}</strong></div>',
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        f'<div class="stat-card"><span>Documents</span><strong>{len(active_df)}</strong></div>',
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        f'<div class="stat-card"><span>Vector size</span><strong>{active_embeddings.shape[1]}</strong></div>',
        unsafe_allow_html=True,
    )


st.markdown('<div class="search-shell">', unsafe_allow_html=True)
sample_queries = [
    "medical help for remote villages",
    "students learning with technology",
    "protecting money from fraud",
]

sample_cols = st.columns(3)
for column, sample_query in zip(sample_cols, sample_queries):
    if column.button(sample_query, use_container_width=True):
        st.session_state.query = sample_query
        st.session_state.run_search = True
        st.rerun()

with st.form("search_form"):
    st.text_input(
        "Search query",
        key="query",
        placeholder="Try: clean energy for hospitals, online study help, finding products by meaning...",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("🔎 Search", use_container_width=True)

if submitted:
    st.session_state.run_search = True

st.markdown("</div>", unsafe_allow_html=True)


query = st.session_state.query.strip()
demo_query = query if query else sample_queries[0]

with st.expander("Teacher ISR checklist: preprocessing, inverted index, IR model, ranking, evaluation"):
    st.markdown(
        """
        This section makes the course requirements explicit. The main app is AI semantic search, and this panel shows the classic ISR steps used to explain the retrieval process.
        """
    )

    checklist_rows = [
        {"Requirement": "Group of 5-6 students", "Where shown": "Add group names in presentation/report cover page"},
        {"Requirement": "Search/digital library/recommendation topic", "Where shown": "Title: AI-Driven Semantic Search"},
        {"Requirement": "Create 5-10+ documents/texts", "Where shown": f"{len(active_df)} active documents in CSV/uploaded files"},
        {"Requirement": "Create user query", "Where shown": f"Current/demo query: {demo_query}"},
        {"Requirement": "Preprocess documents", "Where shown": "Tokenize, lowercase, remove punctuation, remove stop words"},
        {"Requirement": "Create inverted index", "Where shown": "Term-to-document table below"},
        {"Requirement": "Use IR model", "Where shown": "Vector Space Model with TF-IDF and cosine similarity"},
        {"Requirement": "Create ranking", "Where shown": "Ranked result cards and TF-IDF ranking below"},
        {"Requirement": "Evaluate model", "Where shown": "Precision, Recall, and F-measure table below"},
    ]
    st.dataframe(pd.DataFrame(checklist_rows), use_container_width=True, hide_index=True)

    isr_tab_a, isr_tab_b, isr_tab_c, isr_tab_d = st.tabs(
        ["Preprocessing", "Inverted index", "Vector model ranking", "Evaluation"]
    )

    with isr_tab_a:
        st.write("Preprocessing steps: tokenize text, convert to lowercase, remove punctuation, and remove English stop words.")
        st.code("Original query: " + demo_query, language="text")
        st.write("Processed query tokens:")
        st.write(preprocess_text(demo_query))

        preview_doc = active_df.iloc[0]
        st.write("Example document before preprocessing:")
        st.code(str(preview_doc["text"]), language="text")
        st.write("Example document tokens after preprocessing:")
        st.write(preprocess_text(preview_doc["text"]))

    with isr_tab_b:
        inverted_index = build_inverted_index(active_df)
        preview_df = pd.DataFrame(inverted_index_preview(inverted_index, limit=15))
        st.write(f"The inverted index contains {len(inverted_index)} unique terms.")
        st.dataframe(preview_df, use_container_width=True, hide_index=True)

        boolean_ids = boolean_retrieval(demo_query, inverted_index)
        if boolean_ids:
            st.write(f"Boolean retrieval for the current/demo query returns document ids: {', '.join(boolean_ids)}")
        else:
            st.write("Boolean retrieval found no document containing all important query terms.")

    with isr_tab_c:
        st.write("This uses a classic Vector Space Model: TF-IDF document vectors + cosine similarity ranking.")
        tfidf_results = vector_space_search(demo_query, active_df, top_k=top_k)

        if tfidf_results.empty:
            st.info("No TF-IDF keyword-vector matches were found for this query.")
        else:
            for index, row in tfidf_results.iterrows():
                vector_space_card(index + 1, row, demo_query)

    with isr_tab_d:
        st.write("Evaluation uses prepared relevance judgments in `data/relevance_judgments.csv` and calculates metrics at the selected top-k value.")
        evaluation_df = evaluate_vector_space_model(default_df, top_k=top_k)
        st.dataframe(evaluation_df, use_container_width=True, hide_index=True)

        metric_cols = st.columns(3)
        metric_cols[0].metric("Average Precision", f"{evaluation_df['precision'].mean():.3f}")
        metric_cols[1].metric("Average Recall", f"{evaluation_df['recall'].mean():.3f}")
        metric_cols[2].metric("Average F-measure", f"{evaluation_df['f_measure'].mean():.3f}")

if st.session_state.run_search and query:
    if query not in st.session_state.search_history:
        st.session_state.search_history.insert(0, query)
        st.session_state.search_history = st.session_state.search_history[:6]

    with st.spinner("Searching by meaning..."):
        semantic_results = semantic_search(query, active_df, active_embeddings, model, top_k=top_k)

    st.subheader("Top semantic matches")
    st.markdown(
        '<p class="small-note">Semantic search ranks documents by vector similarity. Exact highlighted words are only visual clues; the real ranking comes from meaning similarity.</p>',
        unsafe_allow_html=True,
    )
    for index, row in semantic_results.iterrows():
        result_card(index + 1, row)

    if show_keyword_baseline:
        with st.expander("Keyword baseline comparison"):
            st.markdown(
                '<p class="small-note">This ranks results by exact word overlap, so it can miss documents that use different words with similar meaning.</p>',
                unsafe_allow_html=True,
            )
            keyword_results = keyword_search(query, active_df, top_k=top_k)

            if keyword_results.empty:
                st.info("No exact keyword matches were found. This is where semantic search is useful because it can still match by meaning.")
            else:
                for index, row in keyword_results.iterrows():
                    keyword_card(index + 1, row)
elif st.session_state.run_search and not query:
    st.warning("Please enter a search query.")
else:
    st.markdown(
        """
        <div class="empty-state">
            Enter a question or click a suggested query to start searching the document collection.
        </div>
        """,
        unsafe_allow_html=True,
    )
