# HTE Administrative Q&A Assistant

RAG-based Q&A over real Maharashtra DTE circulars, GRs, and notices.
Every answer cites the source document, date, and page.

**Tagline:** Instant, reliable access to administrative knowledge.

## Architecture

```
PDF (dte.maharashtra.gov.in)
  -> extract.py       native text where possible, flags scanned pages
  -> ocr.py            Gemini vision transcribes scanned pages (free tier)
  -> language_check.py safety-net: flags/reports anything not in English
  -> chunk.py           splits into citation-tagged chunks (page-accurate)
  -> build_index.py     local embeddings (sentence-transformers) -> ChromaDB
  -> app.py              Streamlit chat UI: retrieve top-k -> Gemini generates
                          a grounded answer -> UI shows the source docs used
```

Embeddings run **locally** (free, offline, no rate limits during your demo).
OCR and answer generation call the **free** Gemini API tier — not the same
thing as a paid Google AI Pro subscription.

## One-time setup

```bash
cd hte-rag-assistant
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Get a free API key at https://aistudio.google.com -> "Get API Key" (no credit
card needed) and paste it into `.env` as `GEMINI_API_KEY=...`.

## Run the pipeline, in order

```bash
python -m ingest.download_docs      # pulls the PDFs listed in documents_manifest.json into data/raw/
python -m ingest.extract            # native text + flags scanned pages
python -m ingest.ocr                # OCRs flagged pages via Gemini
python -m ingest.language_check     # REVIEW data/processed/language_report.json
python -m ingest.chunk              # writes data/processed/chunks.jsonl
python -m embed.build_index         # builds the local vector store
python -m eval.run_eval             # test retrieval + generation quality (see below)
streamlit run app.py                # launches the chat UI
```

**Stop and check `language_report.json` after step 4.** Anything not marked
`ok` needs a manual look — either a scanned page OCR'd oddly, or a document
that's actually Marathi despite its English-sounding title on the DTE site.
Fix it or remove that entry from `documents_manifest.json`, then continue.

## If a document download fails (step 1)

Government sites reorganize occasionally. If a URL 404s, open
https://dte.maharashtra.gov.in/government-resolutions-orders-letters-circulars-e/
or https://dte.maharashtra.gov.in/desk-circular-office-order-e/, find the
document's current link, and update the `url` field for that entry in
`documents_manifest.json`.

## Evaluating and tuning retrieval quality

`eval/test_questions.json` has 25 questions: 21 that should be answerable
from the corpus (each tagged with which document should be cited, including
a few that legitimately span two documents) and 4 that deliberately fall
outside it. **These questions were written from document titles and
categories, not the actual OCR'd text** - once you've run the pipeline,
skim `eval_report.md` against the real content and fix any question whose
premise doesn't match what the document actually says.

`python -m eval.run_eval` does three things:
1. Checks retrieval hit-rate automatically (is the expected doc in the top-5
   for each in-corpus question?) - printed to your terminal
2. Prints the average "best match" distance for in-corpus vs out-of-corpus
   questions, and suggests a `MAX_DISTANCE` starting point
3. Writes every question + retrieved sources + generated answer to
   `eval/eval_report.md` for you to grade by hand - do this, it's the part
   that actually tells you if answers are correct, not just retrieved

**To tune retrieval:** copy the suggested `MAX_DISTANCE` into `config.py`,
re-run `eval.run_eval`, and confirm out-of-corpus questions now return zero
chunks (check the terminal output / `eval_report.md`) while your hit-rate on
in-corpus questions stays high. If hit-rate drops when you add the filter,
your threshold is too aggressive - raise it slightly. This one number is
the main lever for the "doesn't hallucinate on things it doesn't know"
guarantee, so it's worth actually calibrating rather than guessing.

Other levers, in rough order of impact for this corpus size:
- **MAX_DISTANCE** (above) - biggest effect on false-positive answers
- **TOP_K** in `config.py` - lower it (e.g. 3) if answers cite irrelevant
  extra documents; raise it if a question needing multiple sources (like
  q19-q21) isn't pulling in all of them
- **CHUNK_MAX_CHARS** - most of your circulars are short enough to become
  one chunk already; only relevant if you add longer documents later

## Before your demo

Don't re-run the pipeline live in front of judges — build the index once
ahead of time and just run `streamlit run app.py`. If you're on a different
machine for the demo, copy the whole `data/` folder over (it has everything:
downloaded PDFs, extracted text, and the vector store) so nothing needs to
touch the internet except the actual Gemini answer calls.

## Project layout

```
documents_manifest.json   the source documents (title, date, category, url)
config.py                  all tunable settings in one place
ingest/                    steps 1-5: download, extract, OCR, language check, chunk
embed/build_index.py       step 6: embeddings + vector store
rag/retriever.py           top-k similarity search
rag/generate.py            grounded answer generation with citations
app.py                     Streamlit chat UI
data/                      all generated data lives here (not in git)
```
