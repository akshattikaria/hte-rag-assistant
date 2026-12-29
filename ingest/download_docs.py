"""
Step 1 of the pipeline.
Downloads all PDFs listed in documents_manifest.json into data/raw/.
Run from the project root:  python -m ingest.download_docs
"""
import sys
import time
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import MANIFEST_PATH, RAW_DIR
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; HTE-RAG-Hackathon-Bot/1.0)"}


def download_all():
    with open(MANIFEST_PATH) as f:
        docs = json.load(f)

    ok, failed = 0, []
    for doc in docs:
        out_path = RAW_DIR / doc["filename"]
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"[skip] {doc['filename']} already present")
            ok += 1
            continue
        try:
            resp = requests.get(doc["url"], headers=HEADERS, timeout=30)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            print(f"[ok]   {doc['filename']}  ({len(resp.content) / 1024:.0f} KB)")
            ok += 1
        except Exception as e:
            print(f"[FAIL] {doc['filename']}: {e}")
            failed.append(doc["filename"])
        time.sleep(1)  # be polite to the government server

    print(f"\n{ok}/{len(docs)} documents ready in {RAW_DIR}")
    if failed:
        print("Failed downloads (link may have moved - check the site and update the manifest URL):")
        for f_ in failed:
            print(f"  - {f_}")


if __name__ == "__main__":
    download_all()
