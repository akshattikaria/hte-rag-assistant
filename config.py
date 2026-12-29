import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = DATA_DIR / "page_images"
PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = DATA_DIR / "chroma_db"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
MANIFEST_PATH = BASE_DIR / "documents_manifest.json"

for d in [RAW_DIR, IMAGES_DIR, PROCESSED_DIR, CHROMA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Get a free key at https://aistudio.google.com -> Get API Key
# This is NOT the same thing as a Google AI Pro subscription. It's free.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Learned the hard way, twice: don't use "-latest" aliases (can silently
# resolve to a restrictive preview model) and don't assume an older stable
# generation still works on a new account (2.5-flash-lite was already
# sunset for new signups when we tried it). gemini-3.5 is the current
# generation and worked. If either of these ever 404s, re-run:
#   python -c "from config import GEMINI_API_KEY; from google import genai; c=genai.Client(api_key=GEMINI_API_KEY); [print(m.name) for m in c.models.list() if 'generateContent' in m.supported_actions]"
# and also check https://ai.dev/rate-limit for the exact quota table on
# your key before picking a replacement, rather than guessing again.
OCR_MODEL = "gemini-3.5-flash-lite"  # simple transcription task, highest free daily quota
GEN_MODEL = "gemini-3.5-flash-lite"       # better quality for answers, much lower call volume anyway

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # local, free, runs on CPU

CHUNK_MAX_CHARS = 2200
CHUNK_OVERLAP = 250
TOP_K = 8

# Cosine distance cutoff (0 = identical, 1 = unrelated, 2 = opposite).
# Chunks farther than this from the query get dropped before generation,
# so a clearly out-of-corpus question returns zero chunks instead of the
# "best of a bad set." Start at None (no filtering), run eval/run_eval.py,
# then set this to a value between the in-corpus and out-of-corpus average
# distances it reports - e.g. 0.65 is a reasonable starting point once you
# see real numbers.
MAX_DISTANCE = 0.35