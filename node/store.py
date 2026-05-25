import os
import json
import faiss
import numpy as np
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
DIM = 384
INDEX_PATH = "/index/faiss.index"
META_PATH = "/index/meta.json"


@dataclass
class Chunk:
    text: str
    score: float
    node_id: str
    metadata: dict = field(default_factory=dict)


class NodeStore:
    def __init__(self, node_id: str):
        self.node_id = node_id
        self._model = SentenceTransformer(MODEL_NAME)
        self._index = faiss.IndexFlatIP(DIM)  # cosine via normalized vectors
        self._texts: list[str] = []
        self._meta: list[dict] = []
        self._load()

    def _load(self) -> None:
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            self._index = faiss.read_index(INDEX_PATH)
            with open(META_PATH) as f:
                data = json.load(f)
            self._texts = data["texts"]
            self._meta = data["meta"]

    def _save(self) -> None:
        os.makedirs("/index", exist_ok=True)
        faiss.write_index(self._index, INDEX_PATH)
        with open(META_PATH, "w") as f:
            json.dump({"texts": self._texts, "meta": self._meta}, f)

    def add(self, texts: list[str], metadatas: list[dict]) -> int:
        if not texts:
            return 0
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self._index.add(np.array(vecs, dtype=np.float32))
        self._texts.extend(texts)
        self._meta.extend(metadatas)
        self._save()
        return len(texts)

    def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        if self._index.ntotal == 0:
            return []
        k = min(top_k, self._index.ntotal)
        q = self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        scores, idxs = self._index.search(np.array(q, dtype=np.float32), k)
        return [
            Chunk(text=self._texts[i], score=float(s), node_id=self.node_id, metadata=self._meta[i])
            for s, i in zip(scores[0], idxs[0])
            if i != -1
        ]

    @property
    def doc_count(self) -> int:
        return self._index.ntotal
