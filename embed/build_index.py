"""
Step 6 of the pipeline.
Embeds every chunk locally (no API, no cost) and writes them into a
persistent ChromaDB collection on disk. Run this once after chunking,
and again any time chunks.jsonl changes.
Run from the project root:  python -m embed.build_index
"""
import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import CHROMA_DIR, EMBEDDING_MODEL_NAME, CHUNKS_PATH
from sentence_transformers import SentenceTransformer
import chromadb

COLLECTION_NAME = "hte_documents"


def build_index():
    if not CHUNKS_PATH.exists():
        print(f"ERROR: {CHUNKS_PATH} not found. Run python -m ingest.chunk first.")
        return

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} (first run downloads ~130MB, then it's cached)")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Fresh build each time so stale chunks never linger
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    ids, texts, metadatas = [], [], []
    with open(CHUNKS_PATH) as f:
        for line in f:
            c = json.loads(line)
            ids.append(c["chunk_id"])
            texts.append(c["text"])
            metadatas.append({
                "doc_id": c["doc_id"],
                "title": c["title"],
                "date": c["date"],
                "category": c["category"],
                "source_url": c["source_url"],
                "pages": ",".join(str(p) for p in c["pages"]),
            })

    if not ids:
        print("No chunks found - nothing to index.")
        return

    print(f"Embedding {len(ids)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True).tolist()

    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    print(f"\nIndexed {len(ids)} chunks into '{COLLECTION_NAME}' at {CHROMA_DIR}")
    print("Next: streamlit run app.py")


if __name__ == "__main__":
    build_index()
