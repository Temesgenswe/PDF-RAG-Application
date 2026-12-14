import os
from typing import List, Dict, Any

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# -------------------------------------------------------------------
# Page configuration
# -------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind | Chat with your PDF",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------------------
# Styling
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #172033;
        --muted: #68738a;
        --primary: #6757e8;
        --secondary: #12b8a6;
        --surface: #ffffff;
        --line: #e8eaf2;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 85% 2%, rgba(103,87,232,.10), transparent 25rem),
          radial-gradient(circle at 5% 35%, rgba(18,184,166,.08), transparent 23rem),
          #f6f7fc;
        color: var(--ink);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #171b35 0%, #242653 58%, #30306a 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #f5f6ff; }
    [data-testid="stSidebar"] [data-baseweb="input"] {
        background: rgba(255,255,255,.10);
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 10px;
    }
    [data-testid="stSidebar"] input {
        color: white !important;
    }
    [data-testid="stSidebar"] .stCaption { color: #c3c7e6 !important; }
    .hero {
        padding: 1.55rem 1.7rem;
        border-radius: 24px;
        color: white;
        background: linear-gradient(115deg, #5144c9 0%, #7564ed 53%, #10a99d 115%);
        box-shadow: 0 18px 45px rgba(79,67,190,.20);
        position: relative;
        overflow: hidden;
        animation: rise .65s ease-out both;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 240px; height: 240px;
        right: -55px; top: -110px;
        border: 1px solid rgba(255,255,255,.23);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,.06), 0 0 0 58px rgba(255,255,255,.04);
    }
    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.8rem, 4vw, 2.65rem);
        line-height: 1.12;
        margin: .35rem 0 .55rem 0;
        color: white;
    }
    .hero p { color: rgba(255,255,255,.88); margin: 0; max-width: 680px; }
    .eyebrow {
        text-transform: uppercase; letter-spacing: .15em;
        font-size: .72rem; font-weight: 800; opacity: .85;
    }
    .metric-card {
        background: rgba(255,255,255,.88);
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 1rem 1.1rem;
        box-shadow: 0 8px 25px rgba(28,35,70,.045);
        min-height: 100px;
        animation: rise .55s ease-out both;
    }
    .metric-label { color: var(--muted); font-size: .78rem; font-weight: 700; }
    .metric-value { color: var(--ink); font-size: 1.55rem; font-weight: 800; margin-top: .25rem; }
    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.15rem; font-weight: 700; color: #202743;
        margin: .35rem 0 .75rem 0;
    }
    .hint {
        background: #f0efff; border: 1px solid #dfdcff;
        color: #4940a8; padding: .8rem 1rem; border-radius: 13px;
        font-size: .9rem;
    }
    .stButton > button, .stDownloadButton > button {
        border: 0; border-radius: 11px; font-weight: 700;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(83,70,190,.18);
    }
    [data-testid="stChatMessage"] {
        border: 1px solid #eceef5; border-radius: 16px;
        background: rgba(255,255,255,.82);
        animation: rise .3s ease-out both;
    }
    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,.75);
        border: 1px dashed #aaa4ed; border-radius: 16px;
        padding: .6rem;
    }
    @keyframes rise {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (max-width: 700px) {
        .hero { padding: 1.25rem; border-radius: 18px; }
        .metric-card { min-height: 82px; padding: .8rem; }
        .metric-value { font-size: 1.25rem; }
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------
# Configuration and cached model
# -------------------------------------------------------------------
DEFAULT_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource(show_spinner="Loading the local embedding model...")
def load_embedding_model():
    """Download/cache the open-source sentence-transformer model."""
    return SentenceTransformer(EMBEDDING_MODEL)


def get_api_key() -> str:
    """Use the sidebar key first, then Streamlit secrets, then environment."""
    entered = st.session_state.get("groq_api_key_input", "").strip()
    if entered:
        return entered
    try:
        secret_value = st.secrets.get("GROQ_API_KEY", "")
        if secret_value:
            return str(secret_value).strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


# -------------------------------------------------------------------
# PDF parsing, token-aware chunking, and vector index
# -------------------------------------------------------------------
def extract_pdf_text(uploaded_file) -> tuple[str, int]:
    reader = PdfReader(uploaded_file)
    page_texts = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            page_texts.append(f"\n[Page {page_number}]\n{text}")
    return "\n".join(page_texts).strip(), len(reader.pages)


def split_into_token_chunks(
    text: str, tokenizer, chunk_size: int = 350, overlap: int = 60
) -> List[str]:
    """Split text using the embedding model's tokenizer, with token overlap."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(token_ids), step):
        part = token_ids[start : start + chunk_size]
        if not part:
            break
        decoded = tokenizer.decode(part, skip_special_tokens=True).strip()
        if decoded:
            chunks.append(decoded)
        if start + chunk_size >= len(token_ids):
            break
    return chunks


def build_vector_index(chunks: List[str], model):
    vectors = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve_chunks(question: str, model, index, chunks, top_k: int = 4):
    query_vector = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )
    query_vector = np.asarray(query_vector, dtype="float32")
    k = min(top_k, len(chunks))
    scores, positions = index.search(query_vector, k)
    results = []
    for score, position in zip(scores[0], positions[0]):
        if position >= 0:
            results.append((chunks[int(position)], float(score)))
    return results


# -------------------------------------------------------------------
# Sidebar controls
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✦ DocuMind")
    st.caption("Private, document-grounded AI assistant")
    st.markdown("---")
    st.markdown("### ⚙️ Model settings")
    model_name = st.text_input(
        "Groq model name",
        value=st.session_state.get("model_name", DEFAULT_MODEL),
        help="Enter a model ID currently available to your Groq API account.",
        key="model_name",
    )
    st.text_input(
        "Groq API key",
        type="password",
        placeholder="Enter your own key if needed",
        key="groq_api_key_input",
        help="Your entered key is used for this session and is not written to a file.",
    )
    st.caption("If the field is empty, the app checks Streamlit Secrets, then GROQ_API_KEY.")
    st.markdown("---")
    st.markdown("### 🧠 Retrieval settings")
    chunk_size = st.slider("Chunk size (tokens)", 150, 700, 350, 50)
    overlap = st.slider("Chunk overlap (tokens)", 0, 150, 60, 10)
    top_k = st.slider("Relevant chunks to retrieve", 1, 8, 4)
    st.markdown("---")
    st.markdown("### 🔒 Privacy")
    st.caption(
        "PDF text and vectors are held in this Streamlit session's memory. "
        "The PDF is not saved to a permanent database by this starter app. "
        "Your question and retrieved excerpts are sent to Groq for generation."
    )
    st.markdown("---")
    st.caption("Built with Streamlit • FAISS • Sentence Transformers • Groq")


# -------------------------------------------------------------------
# Header
# -------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Your knowledge, in conversation</div>
      <h1>Chat with your documents.</h1>
      <p>Upload a PDF, build a searchable vector index, and get clear answers grounded in your own content.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

# Session state
for key, initial in {
    "chunks": [],
    "index": None,
    "document_name": None,
    "page_count": 0,
    "messages": [],
    "embedding_model": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = initial

# Upload and processing
left, right = st.columns([1.25, 1], gap="large")
with left:
    st.markdown('<div class="section-title">① Upload your PDF</div>', unsafe_allow_html=True)
    uploaded_pdf = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        accept_multiple_files=False,
        help="Text-based PDFs work best. Scanned PDFs need OCR before text can be extracted.",
    )
    process_clicked = st.button(
        "✨ Process document",
        type="primary",
        use_container_width=True,
        disabled=uploaded_pdf is None,
    )
    if process_clicked and uploaded_pdf is not None:
        try:
            with st.spinner("Extracting PDF text..."):
                extracted_text, page_count = extract_pdf_text(uploaded_pdf)
            if not extracted_text:
                st.error(
                    "No selectable text was found. This may be a scanned PDF. "
                    "Add an OCR step (for example, Tesseract) for image-only PDFs."
                )
            else:
                with st.spinner("Loading embedding model and creating token chunks..."):
                    embedding_model = load_embedding_model()
                    chunks = split_into_token_chunks(
                        extracted_text,
                        embedding_model.tokenizer,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                if not chunks:
                    st.error("The PDF did not produce any usable text chunks.")
                else:
                    with st.spinner(f"Embedding {len(chunks)} chunks and building FAISS index..."):
                        vector_index = build_vector_index(chunks, embedding_model)
                    st.session_state.embedding_model = embedding_model
                    st.session_state.chunks = chunks
                    st.session_state.index = vector_index
                    st.session_state.document_name = uploaded_pdf.name
                    st.session_state.page_count = page_count
                    st.session_state.messages = []
                    st.success("Your document is indexed and ready for questions.")
        except Exception as exc:
            st.error(f"Could not process this PDF: {exc}")

with right:
    st.markdown('<div class="section-title">② Your document workspace</div>', unsafe_allow_html=True)
    if st.session_state.index is not None:
        st.markdown(
            f"""
            <div class="hint">
              <b>✓ Ready to chat</b><br>
              {st.session_state.document_name}
            </div>
            """,
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">PDF PAGES</div>'
                f'<div class="metric-value">{st.session_state.page_count}</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">TEXT CHUNKS</div>'
                f'<div class="metric-value">{len(st.session_state.chunks)}</div></div>',
                unsafe_allow_html=True,
            )
        st.write("")
        if st.button("🗑️ Clear document and chat", use_container_width=True):
            st.session_state.chunks = []
            st.session_state.index = None
            st.session_state.document_name = None
            st.session_state.page_count = 0
            st.session_state.messages = []
            st.rerun()
    else:
        st.markdown(
            """
            <div class="metric-card">
              <div class="metric-label">WORKFLOW</div>
              <div style="font-size:1rem;font-weight:700;margin-top:.55rem;color:#202743">
                PDF → Text → Token chunks → Embeddings → FAISS → Groq
              </div>
              <p style="color:#68738a;font-size:.88rem;margin:.55rem 0 0">
                Your document becomes a searchable knowledge source. The language model
                answers using the most relevant retrieved passages.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
st.divider()
st.markdown('<div class="section-title">③ Ask questions about your PDF</div>', unsafe_allow_html=True)

if st.session_state.index is None:
    st.info("Upload and process a PDF to start the conversation.")
else:
    # Render previous turns
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Retrieved document excerpts"):
                    for number, source in enumerate(message["sources"], start=1):
                        st.markdown(f"**Excerpt {number}**")
                        st.caption(f"Similarity score: {source['score']:.3f}")
                        st.write(source["text"])

    prompt = st.chat_input("Ask something from your document...")
    if prompt:
        api_key = get_api_key()
        if not api_key:
            st.warning(
                "Add a Groq API key in the sidebar, or configure GROQ_API_KEY in "
                "Streamlit Cloud → App settings → Secrets."
            )
        elif not model_name.strip():
            st.warning("Enter a Groq model name in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Searching your document..."):
                        retrieved = retrieve_chunks(
                            prompt,
                            st.session_state.embedding_model,
                            st.session_state.index,
                            st.session_state.chunks,
                            top_k=top_k,
                        )
                    context = "\n\n".join(
                        f"[Excerpt {i}]\n{chunk}" for i, (chunk, _) in enumerate(retrieved, 1)
                    )
                    system_prompt = (
                        "You are a careful assistant that answers questions about a supplied PDF. "
                        "Use only the CONTEXT below as the factual source. If the answer is not "
                        "supported by the context, say that the document does not provide enough "
                        "information. Do not invent page numbers or facts. Be clear and concise."
                    )
                    user_prompt = (
                        f"QUESTION:\n{prompt}\n\n"
                        f"CONTEXT FROM THE PDF:\n{context}\n\n"
                        "Answer the question using the context. If useful, refer to the excerpt number."
                    )
                    client = Groq(api_key=api_key)
                    completion = client.chat.completions.create(
                        model=model_name.strip(),
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.2,
                        max_tokens=1200,
                    )
                    answer = completion.choices[0].message.content or "The model returned an empty answer."
                    st.markdown(answer)
                    source_payload = [
                        {"text": chunk, "score": score} for chunk, score in retrieved
                    ]
                    with st.expander("Retrieved document excerpts"):
                        for number, source in enumerate(source_payload, start=1):
                            st.markdown(f"**Excerpt {number}**")
                            st.caption(f"Similarity score: {source['score']:.3f}")
                            st.write(source["text"])
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": source_payload}
                    )
                except Exception as exc:
                    st.error(
                        "The request failed. Check that your API key is valid, the model ID "
                        f"is available to your Groq account, and your network is working.\n\nDetails: {exc}"
                    )

st.caption(
    "Note: FAISS is an open-source vector similarity-search library. This starter version "
    "keeps its index in session memory; it is rebuilt when a new PDF is processed."
)
