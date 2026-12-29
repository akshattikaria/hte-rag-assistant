"""
Step 5 of the pipeline.
Chunks each document's page text into pieces sized for embedding, while
keeping track of exactly which page(s) each chunk came from - this is
what makes accurate citations possible later.

Only pages tagged language == "en" by language_check.py are chunked - a
document can legitimately contribute some pages and not others (e.g. a
Marathi original + English annexure in the same PDF). Only processes
documents currently listed in documents_manifest.json.

Strategy: pages are merged together while they fit under CHUNK_MAX_CHARS.
A page longer than the limit is split into overlapping windows.

Run from the project root:  python -m ingest.chunk
"""
import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, CHUNKS_PATH, MANIFEST_PATH, CHUNK_MAX_CHARS, CHUNK_OVERLAP


def chunk_pages(pages, max_chars=CHUNK_MAX_CHARS, overlap=CHUNK_OVERLAP):
    chunks = []
    buf_text, buf_pages = "", []

    def flush():
        if buf_text.strip():
            chunks.append((buf_text.strip(), list(buf_pages)))

    for p in pages:
        if p.get("language") != "en":
            continue  # skip non-English / empty / not-yet-checked pages

        text = (p.get("text") or "").replace("[NON_ENGLISH_CONTENT]", "").strip()
        if not text:
            continue

        if len(text) <= max_chars:
            if buf_text and len(buf_text) + len(text) + 2 <= max_chars:
                buf_text += "\n\n" + text
                buf_pages.append(p["page_number"])
            else:
                flush()
                buf_text, buf_pages = text, [p["page_number"]]
        else:
            flush()
            buf_text, buf_pages = "", []
            start = 0
            while start < len(text):
                end = start + max_chars
                chunks.append((text[start:end], [p["page_number"]]))
                start = end - overlap

    flush()
    return chunks


def chunk_all():
    with open(MANIFEST_PATH) as f:
        manifest_ids = {d["id"] for d in json.load(f)}

    all_chunks = []
    json_files = sorted(p for p in PROCESSED_DIR.glob("*.json") if p.name != "language_report.json")

    for json_path in json_files:
        if json_path.stem not in manifest_ids:
            print(f"[skip] {json_path.stem}.json not in documents_manifest.json - not chunking it")
            continue

        with open(json_path) as f:
            doc = json.load(f)

        if not any(p.get("language") for p in doc["pages"]):
            print(f"[warn] {doc['title']}: no page has a 'language' tag yet - run ingest.language_check first")
            continue

        doc_chunks = chunk_pages(doc["pages"])
        if not doc_chunks:
            print(f"[empty] {doc['title']}: 0 usable English pages - contributes nothing to the index")
            continue

        for i, (text, page_nums) in enumerate(doc_chunks):
            all_chunks.append({
                "chunk_id": f"{doc['id']}_c{i}",
                "doc_id": doc["id"],
                "title": doc["title"],
                "date": doc["date"],
                "category": doc["category"],
                "source_url": doc["url"],
                "pages": page_nums,
                "text": text,
            })
        print(f"[ok] {doc['title']}: {len(doc_chunks)} chunk(s)")

    with open(CHUNKS_PATH, "w") as f:
        for c in all_chunks:
            f.write(json.dumps(c) + "\n")

    print(f"\nTotal chunks: {len(all_chunks)} -> {CHUNKS_PATH}")
    print("Next: python -m embed.build_index")


if __name__ == "__main__":
    chunk_all()
