"""
Chat-style Q&A interface. Every answer shows the exact source document(s)
it was grounded in, with title, date, page number, a relevance score, a
link to the original DTE page, and a download button for the locally
cached PDF (works even if dte.maharashtra.gov.in is slow/down mid-demo).
Also surfaces related documents by category and captures thumbs up/down
feedback to a local log.

Run:  streamlit run app.py
"""
import json
from datetime import datetime
from pathlib import Path

import streamlit as st
from google import genai

from config import GEMINI_API_KEY, MANIFEST_PATH, RAW_DIR
from rag.retriever import Retriever
from rag.generate import generate_answer

st.set_page_config(page_title="HTE Q&A Assistant", page_icon="📄", layout="wide")

FEEDBACK_LOG_PATH = Path(__file__).parent / "data" / "feedback_log.jsonl"


@st.cache_resource
def load_retriever():
    return Retriever()


@st.cache_resource
def load_client():
    return genai.Client(api_key=GEMINI_API_KEY)


@st.cache_data
def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def distance_to_relevance_pct(distance: float) -> int:
    """Cosine distance (0=identical, 1=unrelated, 2=opposite) -> a 0-100
    'relevance' score for display. Not a calibrated probability - just a
    readable proxy for how close the match was."""
    return max(0, min(100, round((1 - distance) * 100)))


def log_feedback(question: str, answer: str, rating: str):
    entry = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "rating": rating,
    }
    FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# --- Sidebar: corpus overview, builds judge/user trust in what's indexed ---
with st.sidebar:
    st.header("📚 Indexed Documents")
    st.caption("This assistant only answers from these documents.")
    docs = load_manifest()
    categories = sorted(set(d["category"] for d in docs))
    for cat in categories:
        with st.expander(f"{cat} ({sum(1 for d in docs if d['category'] == cat)})"):
            for d in docs:
                if d["category"] == cat:
                    st.markdown(f"- [{d['title']}]({d['url']}) — {d['date']}")

# --- Main chat area ---
st.title("📄 HTE Administrative Q&A Assistant")
st.caption("Instant, reliable access to administrative knowledge.")

if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY not set. Copy .env.example to .env and add your free key from https://aistudio.google.com")
    st.stop()

retriever = load_retriever()
client = load_client()
manifest = load_manifest()
manifest_by_id = {d["id"]: d for d in manifest}

if "history" not in st.session_state:
    st.session_state.history = []


def render_related_docs(chunks):
    if not chunks:
        return
    # Use only the single best (lowest-distance) chunk's category - if we used
    # every retrieved chunk's category, a weak marginal match in an unrelated
    # category (which still passed the distance filter, just barely) pollutes
    # this list with genuinely unrelated documents.
    best_category = chunks[0]["metadata"]["category"]
    cited_ids = {c["metadata"]["doc_id"] for c in chunks}
    related = [d for d in manifest if d["category"] == best_category and d["id"] not in cited_ids]
    if related:
        with st.expander(f"🔗 Related documents ({len(related)})"):
            for d in related[:5]:
                st.markdown(f"- [{d['title']}]({d['url']}) — {d['date']}")


def render_sources(chunks, msg_key: str):
    with st.expander(f"📚 Sources ({len(chunks)})"):
        for i, c in enumerate(chunks):
            m = c["metadata"]
            relevance = distance_to_relevance_pct(c["distance"])
            st.markdown(
                f"**{m['title']}**  \n{m['date']} · {m['category']} · "
                f"page(s) {m['pages']} · relevance ~{relevance}%"
            )
            st.caption(c["text"][:280] + ("..." if len(c["text"]) > 280 else ""))

            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown(f"[Open on DTE website]({m['source_url']})")
            with col2:
                doc_info = manifest_by_id.get(m["doc_id"])
                if doc_info:
                    pdf_path = RAW_DIR / doc_info["filename"]
                    if pdf_path.exists():
                        st.download_button(
                            "Download cached PDF",
                            data=pdf_path.read_bytes(),
                            file_name=doc_info["filename"],
                            mime="application/pdf",
                            key=f"dl_{msg_key}_{i}",
                        )
            st.divider()
    render_related_docs(chunks)


def render_feedback(idx: int, question: str, answer: str):
    col1, col2, _ = st.columns([1, 1, 10])
    with col1:
        if st.button("👍", key=f"up_{idx}"):
            log_feedback(question, answer, "up")
            st.toast("Thanks for the feedback!")
    with col2:
        if st.button("👎", key=f"down_{idx}"):
            log_feedback(question, answer, "down")
            st.toast("Thanks — noted.")


for idx, turn in enumerate(st.session_state.history):
    with st.chat_message(turn["role"]):
        st.write(turn["content"])
        if turn["role"] == "assistant":
            if turn.get("chunks"):
                render_sources(turn["chunks"], msg_key=f"hist{idx}")
            render_feedback(idx, turn.get("question", ""), turn["content"])

query = st.chat_input("Ask about DTE admissions, fees, scholarships, circulars...")
if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching indexed documents..."):
            chunks = retriever.retrieve(query)
            answer = generate_answer(client, query, chunks)
        st.write(answer)
        if chunks:
            render_sources(chunks, msg_key=f"new{len(st.session_state.history)}")

    st.session_state.history.append({
        "role": "assistant", "content": answer, "chunks": chunks, "question": query,
    })
    render_feedback(len(st.session_state.history) - 1, query, answer)