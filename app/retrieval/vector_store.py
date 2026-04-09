import json
import numpy as np
from pathlib import Path
from typing import List, Dict
import faiss
from app.config import EMBEDDING_MODEL, EMBEDDING_DIM, FAISS_INDEX_PATH, FAISS_META_PATH, TOP_K_VECTOR
from app.schema.models import TextChunk

_local_model = None

def _get_local_model():
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        print("  Loading local embedding model...")
        _local_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _local_model

def _embed(texts, batch=100):
    if EMBEDDING_MODEL == "local":
        model = _get_local_model()
        import numpy as np
        vecs = model.encode(texts, batch_size=batch, show_progress_bar=False)
        return np.array(vecs, dtype=np.float32)
    from openai import OpenAI
    from app.config import OPENAI_API_KEY
    client = OpenAI(api_key=OPENAI_API_KEY)
    vecs = []
    for i in range(0, len(texts), batch):
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts[i:i+batch])
        vecs.extend([r.embedding for r in resp.data])
    import numpy as np
    return np.array(vecs, dtype=np.float32)

class VectorStore:
    def __init__(self):
        self.index = None
        self.meta = []

    def add(self, texts, metadata):
        if not texts: return
        vecs = _embed(texts)
        faiss.normalize_L2(vecs)
        if self.index is None:
            self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.index.add(vecs)
        self.meta.extend(metadata)
        print(f"  Indexed {len(texts)} vectors (total: {self.index.ntotal})")

    def add_chunks(self, chunks):
        self.add([c.text for c in chunks],
                 [{"chunk_id":c.chunk_id,"source_file":c.source_file,"page":c.page,
                   "text":c.text,"section":c.section} for c in chunks])

    def add_image_text(self, description, image_path, image_id):
        if description and description.strip():
            self.add([description], [{"chunk_id":image_id,"source_file":image_path,
                                      "page":None,"text":description,"section":"image"}])

    def search(self, query, top_k=TOP_K_VECTOR):
        if self.index is None or self.index.ntotal == 0:
            return []
        q = _embed([query])
        faiss.normalize_L2(q)
        scores, idxs = self.index.search(q, min(top_k, self.index.ntotal))
        return [{**self.meta[i], "score": float(s)}
                for s, i in zip(scores[0], idxs[0]) if i != -1]

    def save(self):
        Path(FAISS_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, FAISS_INDEX_PATH)
            print(f"  Vector store saved ({self.index.ntotal} vectors)")
        else:
            print("  No vectors to save")
        with open(FAISS_META_PATH, "w") as f:
            json.dump(self.meta, f)

    def load(self):
        if Path(FAISS_INDEX_PATH).exists():
            self.index = faiss.read_index(FAISS_INDEX_PATH)
            print(f"  Vector store loaded ({self.index.ntotal} vectors)")
        if Path(FAISS_META_PATH).exists():
            with open(FAISS_META_PATH) as f:
                self.meta = json.load(f)

    def stats(self):
        return {"total": self.index.ntotal if self.index else 0,
                "sources": len(set(m["source_file"] for m in self.meta))}
