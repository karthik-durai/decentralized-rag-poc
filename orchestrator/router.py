import asyncio
from dataclasses import dataclass, field

import httpx


@dataclass
class Chunk:
    text: str
    score: float
    node_id: str
    metadata: dict = field(default_factory=dict)


class QueryRouter:
    def __init__(self, node_urls: list[str]):
        self.node_urls = [u.rstrip("/") for u in node_urls]

    async def route(self, query: str, top_k_per_node: int = 5) -> list[Chunk]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            results = await asyncio.gather(
                *[self._query_node(client, url, query, top_k_per_node) for url in self.node_urls],
                return_exceptions=True,
            )
        chunks = []
        for r in results:
            if not isinstance(r, Exception):
                chunks.extend(r)
        return chunks

    async def _query_node(
        self, client: httpx.AsyncClient, url: str, query: str, top_k: int
    ) -> list[Chunk]:
        resp = await client.post(f"{url}/retrieve", json={"query": query, "top_k": top_k})
        resp.raise_for_status()
        data = resp.json()
        return [
            Chunk(
                text=c["text"],
                score=c["score"],
                node_id=data["node_id"],
                metadata=c["metadata"],
            )
            for c in data["chunks"]
        ]

    async def node_infos(self) -> list[dict]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            results = await asyncio.gather(
                *[client.get(f"{url}/info") for url in self.node_urls],
                return_exceptions=True,
            )
        infos = []
        for r in results:
            if isinstance(r, Exception):
                infos.append({"node_id": "unknown", "doc_count": 0, "error": str(r)})
            else:
                infos.append(r.json())
        return infos
