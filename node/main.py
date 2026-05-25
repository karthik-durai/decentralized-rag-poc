import glob
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from loader import chunk_text
from store import NodeStore

NODE_ID = os.environ.get("NODE_ID", "node-unknown")
DATA_DIR = os.environ.get("DATA_DIR", "/data")

store: NodeStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    global store
    store = NodeStore(NODE_ID)

    if store.doc_count == 0 and os.path.isdir(DATA_DIR):
        _auto_ingest()

    yield


def _auto_ingest() -> None:
    txt_files = glob.glob(f"{DATA_DIR}/*.txt")
    if not txt_files:
        return
    all_chunks, all_meta = [], []
    for path in txt_files:
        with open(path) as f:
            text = f.read().strip()
        if text:
            chunks, metas = chunk_text(text, source=os.path.basename(path))
            all_chunks.extend(chunks)
            all_meta.extend(metas)
    if all_chunks:
        count = store.add(all_chunks, all_meta)
        print(f"[{NODE_ID}] auto-ingested {count} chunks from {len(txt_files)} files")


app = FastAPI(title=f"RAG Node", lifespan=lifespan)


class IngestRequest(BaseModel):
    texts: list[str]
    metadatas: list[dict] = []
    source: str = ""


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 5


@app.get("/health")
def health():
    return {"status": "ok", "node_id": NODE_ID}


@app.get("/info")
def info():
    return {"node_id": NODE_ID, "doc_count": store.doc_count}


@app.post("/ingest")
def ingest(req: IngestRequest):
    metadatas = req.metadatas or [{"source": req.source}] * len(req.texts)
    all_chunks, all_meta = [], []
    for text, meta in zip(req.texts, metadatas):
        chunks, metas = chunk_text(text, source=meta.get("source", req.source))
        all_chunks.extend(chunks)
        all_meta.extend(metas)
    indexed = store.add(all_chunks, all_meta)
    return {"indexed": indexed, "node_id": NODE_ID}


@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")
    chunks = store.search(req.query, top_k=req.top_k)
    return {
        "node_id": NODE_ID,
        "chunks": [
            {"text": c.text, "score": c.score, "metadata": c.metadata}
            for c in chunks
        ],
    }
