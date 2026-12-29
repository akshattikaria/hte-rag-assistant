"""
Step 4 of the pipeline. Safety net for the English-only requirement -
now operating PER PAGE, not per document.

Why per-page: several DTE GRs legitimately mix a Marathi original with a
full English-translated annexure in the same PDF. Classifying by document
would throw away the English pages along with the Marathi ones. Instead,
every page gets tagged page["language"] = "en" / "non_en" / "empty",
written back into data/processed/<doc_id>.json. chunk.py then only chunks
pages tagged "en" - a document can contribute a subset of its pages.

Only processes documents currently listed in documents_manifest.json. If
you've removed an entry, its old processed file is reported as orphaned
and skipped, so it can't quietly leak into the index.

Run from the project root:  python -m ingest.language_check
"""
import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, MANIFEST_PATH
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0  # deterministic results


def classify_page(text: str) -> str:
    if not text or not text.strip():
        return "empty"
    if "[NON_ENGLISH_CONTENT]" in text:
        return "non_en"
    sample = text.replace("[NON_ENGLISH_CONTENT]", "").strip()[:2000]
    if not sample:
        return "empty"
    try:
        return "en" if detect(sample) == "en" else "non_en"
    except Exception:
        return "non_en"  # fail closed - better to under-include than leak non-English text


def check_all():
    with open(MANIFEST_PATH) as f:
        manifest_ids = {d["id"] for d in json.load(f)}

    summary = []
    seen = set()

    for json_path in sorted(PROCESSED_DIR.glob("*.json")):
        if json_path.name == "language_report.json":
            continue
        doc_id = json_path.stem
        if doc_id not in manifest_ids:
            print(f"[orphaned] {doc_id}.json exists on disk but isn't in documents_manifest.json - skipping")
            continue
        seen.add(doc_id)

        with open(json_path) as f:
            doc = json.load(f)

        page_langs = []
        for page in doc["pages"]:
            lang = classify_page(page.get("text", ""))
            page["language"] = lang
            page_langs.append(lang)

        with open(json_path, "w") as f:
            json.dump(doc, f, indent=2)

        n_en = page_langs.count("en")
        n_total = len(page_langs)
        if n_en == n_total:
            status = "all_english"
        elif n_en > 0:
            status = "partial_english"
        elif page_langs.count("empty") == n_total:
            status = "all_empty"
        else:
            status = "no_english_pages"

        summary.append({
            "id": doc_id, "title": doc["title"],
            "english_pages": n_en, "total_pages": n_total, "status": status,
        })
        print(f"[{status}] {doc['title']}: {n_en}/{n_total} pages usable as English")

    missing = manifest_ids - seen
    for m in missing:
        print(f"[missing] '{m}' is in the manifest but has no processed JSON yet - run extract.py")

    with open(PROCESSED_DIR / "language_report.json", "w") as f:
        json.dump(summary, f, indent=2)

    zero_english = [s for s in summary if s["english_pages"] == 0]
    usable = len(summary) - len(zero_english)
    print(f"\n{usable}/{len(summary)} documents have at least one usable English page.")
    if zero_english:
        print("These have ZERO usable English pages - remove them from documents_manifest.json,")
        print("or if status is 'all_empty', try re-running python -m ingest.ocr first:")
        for s in zero_english:
            print(f"  - [{s['status']}] {s['title']}")
    print("\nNext: python -m ingest.chunk (automatically uses only the English-tagged pages)")


if __name__ == "__main__":
    check_all()
