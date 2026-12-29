"""
Step 2 of the pipeline.
For every downloaded PDF: try native text extraction per page.
Pages with near-empty OR garbled text are flagged needs_ocr=True and
rendered to PNG for the OCR step. "Garbled" catches a specific real bug:
some older DTE PDFs use a legacy, non-Unicode font, so PyMuPDF pulls out
raw glyph codes that look like noise (a wall of Latin-1 punctuation mixed
with a few readable characters) instead of real text - trusting that as
"native text" produces useless chunks. Genuine Marathi in proper Unicode
Devanagari does NOT trigger this - only actual encoding corruption does.
Run from the project root:  python -m ingest.extract
"""
import sys
import re
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import MANIFEST_PATH, RAW_DIR, IMAGES_DIR, PROCESSED_DIR
import fitz  # PyMuPDF

MIN_NATIVE_TEXT_CHARS = 20  # below this, treat the page as a scan

# Latin-1 Supplement range - where corrupted legacy-Marathi-font glyphs land
# when PyMuPDF decodes them with the wrong mapping. Real English and real
# Unicode Devanagari text essentially never has more than a few % of this.
_GARBLED_PATTERN = re.compile(r"[\u0080-\u00FF]")
_GARBLED_RATIO_THRESHOLD = 0.08


def looks_garbled(text: str) -> bool:
    if not text:
        return False
    suspicious = len(_GARBLED_PATTERN.findall(text))
    return (suspicious / len(text)) > _GARBLED_RATIO_THRESHOLD


def extract_all():
    with open(MANIFEST_PATH) as f:
        docs = json.load(f)

    for doc in docs:
        pdf_path = RAW_DIR / doc["filename"]
        if not pdf_path.exists():
            print(f"[skip] {doc['filename']} not downloaded yet - run download_docs.py first")
            continue

        pdf_doc = fitz.open(pdf_path)
        pages = []
        n_ocr_needed = 0
        for i, page in enumerate(pdf_doc):
            text = page.get_text().strip()
            garbled = looks_garbled(text)
            needs_ocr = len(text) < MIN_NATIVE_TEXT_CHARS or garbled
            entry = {"page_number": i + 1, "text": text, "needs_ocr": needs_ocr}
            if garbled:
                entry["garbled_native_text"] = True  # for your own debugging visibility

            if needs_ocr:
                n_ocr_needed += 1
                img_dir = IMAGES_DIR / doc["id"]
                img_dir.mkdir(parents=True, exist_ok=True)
                img_path = img_dir / f"page_{i + 1}.png"
                pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))  # 2x zoom for OCR quality
                pix.save(str(img_path))
                entry["image_path"] = str(img_path)
                entry["text"] = ""  # discard the garbled native text - OCR will replace it

            pages.append(entry)
        pdf_doc.close()

        out_path = PROCESSED_DIR / f"{doc['id']}.json"
        with open(out_path, "w") as f:
            json.dump({**doc, "pages": pages}, f, indent=2)

        print(f"[ok] {doc['filename']}: {len(pages)} pages, {n_ocr_needed} need OCR")

    print(f"\nPer-document extraction results saved to {PROCESSED_DIR}")
    print("Next: python -m ingest.ocr")


if __name__ == "__main__":
    extract_all()
