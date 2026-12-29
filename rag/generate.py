"""
Builds a grounded prompt from retrieved chunks and calls Gemini for the
final answer. The system prompt forces citation and forbids answering
from outside knowledge - this is the core of "source-grounded" per the
problem statement.

Retries transient network/API errors a few times before giving up, so one
flaky connection doesn't crash the whole eval run or the live Streamlit
app - it returns an honest "having trouble" message instead of raising.
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import GEN_MODEL

SYSTEM_PROMPT = """You are an assistant answering questions about Maharashtra DTE \
(Directorate of Technical Education) administrative circulars, GRs, and notices.

Rules you must follow:
1. Answer ONLY using the provided context chunks below. Do not use outside knowledge.
2. Every factual claim must cite its source inline like this: [Title, Date].
3. If multiple sources are relevant, cite each one where it supports a claim.
4. If two or more sources present conflicting or inconsistent information (e.g. \
different figures, dates, or eligibility rules for what appears to be the same \
matter), explicitly say so and cite both sources rather than silently picking one.
5. If the answer is not contained in the context, say plainly: \
"I could not find this in the available documents." Do not guess.
6. Be concise and direct - this is for administrative decision-making, not conversation.
"""

MAX_RETRIES = 3


def build_context(chunks):
    blocks = []
    for i, c in enumerate(chunks):
        m = c["metadata"]
        blocks.append(
            f"[Source {i + 1}: {m['title']}, {m['date']}, page(s) {m['pages']}]\n{c['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_answer(client, query: str, chunks: list) -> str:
    if not chunks:
        return "I could not find any relevant documents for this question."

    context = build_context(chunks)
    prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    last_error = "unknown error"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(model=GEN_MODEL, contents=prompt)
            text = (response.text or "").strip()
            if text:
                return text
            last_error = "model returned an empty response"
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            if "RESOURCE_EXHAUSTED" in last_error:
                break  # a 2-4s backoff can't fix a rate/quota limit - fail fast instead of hanging

        if attempt < MAX_RETRIES:
            time.sleep(2 ** attempt)

    return (
        "Sorry, I'm having trouble reaching the answer service right now "
        f"({last_error}). Please try asking again in a moment."
    )