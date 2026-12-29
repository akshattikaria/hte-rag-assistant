import sys
sys.path.insert(0, '.')
from rag.retriever import Retriever

r = Retriever()
chunks = r.retrieve("What institutes and seat counts are listed in the annexures of the June 2023 unaided institutes GR?", k=10, max_distance=None)
for c in chunks:
    m = c['metadata']
    print(f"{c['distance']:.3f}  {m['title'][:45]:45s}  pages {m['pages']}")