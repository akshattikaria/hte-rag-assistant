"""
Evaluation harness for retrieval and answer quality.

What it automates:
  - Retrieval hit-rate: for each in_corpus question, is the expected
    document among the retrieved chunks? (checked automatically, no API
    call needed for this part)
  - Distance distribution: prints the best-match distance for in-corpus
    vs out-of-corpus questions, so you can pick a real MAX_DISTANCE
    value in config.py instead of guessing one.

What it can't automate (and shouldn't try to):
  - Whether the generated answer is actually correct. That needs your
    eyes - it writes every question, retrieved sources, and generated
    answer to eval_report.md for you to grade by hand. For ~15 questions
    against 11 documents, that's a quick read, and it's more trustworthy
    than any automated score would be at this scale.

Run from the project root, after build_index.py:
    python -m eval.run_eval
"""
import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import GEMINI_API_KEY, TOP_K
from rag.retriever import Retriever
from rag.generate import generate_answer
from google import genai

TEST_SET_PATH = Path(__file__).parent / "test_questions.json"
REPORT_PATH = Path(__file__).parent / "eval_report.md"


def run_eval():
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        test_cases = json.load(f)

    retriever = Retriever()
    client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
    if client is None:
        print("WARNING: no GEMINI_API_KEY set - will report retrieval hit-rate only, "
              "skipping generated answers.\n")

    report = [f"# Evaluation report - {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"]
    hits, total_in_corpus = 0, 0
    in_corpus_best, out_of_corpus_best = [], []

    for case in test_cases:
        chunks = retriever.retrieve(case["question"], k=TOP_K, max_distance=None)  # unfiltered for eval
        retrieved_doc_ids = {c["metadata"]["doc_id"] for c in chunks}
        best_distance = min((c["distance"] for c in chunks), default=None)

        if case["type"] == "in_corpus":
            total_in_corpus += 1
            hit = bool(set(case["expected_doc_ids"]) & retrieved_doc_ids)
            hits += hit
            if best_distance is not None:
                in_corpus_best.append(best_distance)
        else:
            hit = None
            if best_distance is not None:
                out_of_corpus_best.append(best_distance)

        answer = generate_answer(client, case["question"], chunks) if client else "(skipped - no API key)"

        report.append(f"## {case['id']} [{case['type']}]: {case['question']}")
        if case["type"] == "in_corpus":
            report.append(f"- Expected doc(s): `{case['expected_doc_ids']}`")
            report.append(f"- Retrieval hit: **{'YES' if hit else 'NO'}**")
        top_matches = [(c["metadata"]["title"], round(c["distance"], 3)) for c in chunks]
        report.append(f"- Top retrieved (title, distance): {top_matches}")
        report.append(f"\n**Generated answer:**\n\n{answer}\n")
        report.append("**Grade:** [ ] correct &nbsp; [ ] partially correct &nbsp; "
                       "[ ] wrong &nbsp; [ ] hallucinated / not grounded\n")
        report.append("---\n")

    print("=" * 60)
    if total_in_corpus:
        print(f"Retrieval hit-rate: {hits}/{total_in_corpus} ({100 * hits / total_in_corpus:.0f}%)")
    if in_corpus_best:
        print(f"In-corpus best-match distance:     "
              f"min={min(in_corpus_best):.3f}  avg={sum(in_corpus_best) / len(in_corpus_best):.3f}  "
              f"max={max(in_corpus_best):.3f}")
    if out_of_corpus_best:
        print(f"Out-of-corpus best-match distance: "
              f"min={min(out_of_corpus_best):.3f}  avg={sum(out_of_corpus_best) / len(out_of_corpus_best):.3f}  "
              f"max={max(out_of_corpus_best):.3f}")
    if in_corpus_best and out_of_corpus_best:
        suggested = (sum(in_corpus_best) / len(in_corpus_best) + min(out_of_corpus_best)) / 2
        print(f"\nSuggested MAX_DISTANCE starting point: ~{suggested:.2f} "
              f"(set this in config.py, then re-run to confirm)")
    print("=" * 60)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(f"\nFull transcript for manual grading: {REPORT_PATH}")


if __name__ == "__main__":
    run_eval()