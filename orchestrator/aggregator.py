from dataclasses import dataclass

import tiktoken

from router import Chunk

_enc = tiktoken.get_encoding("cl100k_base")


@dataclass
class AggregatedContext:
    chunks: list[Chunk]
    token_count: int
    nodes_contributing: list[str]
    context_str: str


def aggregate(chunks: list[Chunk], max_tokens: int = 2000) -> AggregatedContext:
    ranked = sorted(chunks, key=lambda c: c.score, reverse=True)

    selected: list[Chunk] = []
    total_tokens = 0
    nodes_seen: set[str] = set()

    for chunk in ranked:
        n = len(_enc.encode(chunk.text))
        if total_tokens + n > max_tokens:
            break
        selected.append(chunk)
        total_tokens += n
        nodes_seen.add(chunk.node_id)

    parts = []
    for chunk in selected:
        src = chunk.metadata.get("source", "unknown")
        parts.append(f"[{chunk.node_id} / {src}  score={chunk.score:.3f}]\n{chunk.text}")

    return AggregatedContext(
        chunks=selected,
        token_count=total_tokens,
        nodes_contributing=sorted(nodes_seen),
        context_str="\n\n---\n\n".join(parts),
    )
