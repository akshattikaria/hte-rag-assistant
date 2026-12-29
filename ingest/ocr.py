"""
Step 3 of the pipeline.
Runs every page flagged needs_ocr=True through Gemini's vision model to
transcribe the text. Uses the free Google AI Studio API tier - get a key
at https://aistudio.google.com and put it in .env as GEMINI_API_KEY.

Retries each page up to 3 times with backoff for TRANSIENT errors only
(timeouts, temporary overload). A daily quota-exhausted error (429,
"PerDay" in the message) is NOT transient - retrying within the same run
cannot help, so the script stops immediately, saves whatever it already
transcribed, and tells you what to do next instead of burning through
every remaining page's retry budget for nothing.

Only processes documents currently listed in documents_manifest.json -
otherwise a document you removed from the manifest but whose old
processed JSON is still sitting on disk gets OCR'd anyway.

Run from the project root:  python -m ingest.ocr
Safe to re-run: only re-OCRs pages that still have empty text.
"""
import sys
import time
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import GEMINI_API_KEY, OCR_MODEL, PROCESSED_DIR, MANIFEST_PATH
from google import genai
from google.genai import types

OCR_PROMPT = (
    "Transcribe all text visible in this scanned government document page exactly "
    "as written, preserving paragraph and line structure as closely as possible. "
    "If the text is not in English, transcribe it anyway in its original script "
    "and add the exact marker [NON_ENGLISH_CONTENT] at the very start of your reply. "
    "Output only the transcription - no commentary, no translation, no summary."
)

MAX_RETRIES = 3
PACING_SECONDS = 0.6  # gentle delay between calls to avoid tripping per-minute limits


class DailyQuotaExhausted(Exception):
    pass


def _is_daily_quota_error(err: Exception) -> bool:
    msg = str(err)
    return "RESOURCE_EXHAUSTED" in msg and "PerDay" in msg


def ocr_page(client, image_path: str) -> str:
    image_bytes = Path(image_path).read_bytes()
    last_error = "unknown error"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=OCR_MODEL,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    OCR_PROMPT,
                ],
            )
            text = (response.text or "").strip()
            if text:
                return text
            last_error = "model returned an empty response"
        except Exception as e:
            if _is_daily_quota_error(e):
                raise DailyQuotaExhausted(str(e)) from e
            last_error = f"{type(e).__name__}: {e}"

        if attempt < MAX_RETRIES:
            wait = 2 ** attempt
            print(f"      attempt {attempt}/{MAX_RETRIES} failed ({last_error}) - retrying in {wait}s")
            time.sleep(wait)

    raise RuntimeError(f"gave up after {MAX_RETRIES} attempts - last error: {last_error}")


def ocr_all():
    if not GEMINI_API_KEY:
        print("ERROR: GEMINI_API_KEY not set. Copy .env.example to .env and add your free key")
        print("from https://aistudio.google.com")
        return

    with open(MANIFEST_PATH) as f:
        manifest_ids = {d["id"] for d in json.load(f)}

    client = genai.Client(api_key=GEMINI_API_KEY)

    json_files = sorted(p for p in PROCESSED_DIR.glob("*.json") if p.name != "language_report.json")
    total_ok, total_fail = 0, 0

    for json_path in json_files:
        if json_path.stem not in manifest_ids:
            continue  # not in the current manifest - don't waste calls on a dropped document

        with open(json_path) as f:
            doc = json.load(f)

        changed = False
        for page in doc["pages"]:
            already_has_text = bool(page.get("text", "").strip())
            if page.get("needs_ocr") and page.get("image_path") and not already_has_text:
                print(f"[ocr] {doc['id']} page {page['page_number']} ...")
                try:
                    page["text"] = ocr_page(client, page["image_path"])
                    changed = True
                    total_ok += 1
                except DailyQuotaExhausted:
                    if changed:
                        with open(json_path, "w") as f:
                            json.dump(doc, f, indent=2)
                    print(f"\nSTOPPING: hit today's free-tier daily request limit.")
                    print(f"{total_ok} page(s) transcribed successfully before this happened - that progress is saved.")
                    print("Retrying right now won't help - this quota resets daily, not per-minute.")
                    print("Options: (1) wait and re-run this same command later/tomorrow - it will")
                    print("    pick up exactly where it left off, only re-OCRing empty pages; or")
                    print("(2) if you're still hitting this a lot, we may need to switch OCR_MODEL")
                    print("    in config.py to an even higher-quota model.")
                    return
                except Exception as e:
                    print(f"      GAVE UP: {e}")
                    total_fail += 1
                time.sleep(PACING_SECONDS)

        if changed:
            with open(json_path, "w") as f:
                json.dump(doc, f, indent=2)

    print(f"\nOCR pass complete: {total_ok} page(s) transcribed, {total_fail} page(s) still failing.")
    if total_fail:
        print("Re-running 'python -m ingest.ocr' will retry only the still-failing pages.")
    print("Next: python -m ingest.language_check")


if __name__ == "__main__":
    ocr_all()
