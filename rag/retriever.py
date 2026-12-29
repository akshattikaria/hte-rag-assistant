"""
Loads the persisted vector store and answers similarity queries.
Used by app.py at request time - no re-embedding of the corpus happens here.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import CHROMA_DIR, EMBEDDING_MODEL_NAME, TOP_K, MAX_DISTANCE
from sentence_transformers import SentenceTransformer
import chromadb

COLLECTION_NAME = "hte_documents"


class Retriever:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_or_create_collection(
            COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )

    def retrieve(self, query: str, k: int = TOP_K, max_distance: float = MAX_DISTANCE):
        q_emb = self.model.encode([query], normalize_embeddings=True).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=k)

        if not results["ids"] or not results["ids"][0]:
            return []

        chunks = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            if max_distance is not None and distance > max_distance:
                continue  # too dissimilar to the query - don't feed it to the model
            chunks.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": distance,
            })
        return chunks
