import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")
CHUNK_SIZE = 512
OVERLAP = 50


def chunk_text(text: str, source: str = "") -> tuple[list[str], list[dict]]:
    tokens = _enc.encode(text)
    chunks, metas = [], []
    start = 0
    while start < len(tokens):
        end = min(start + CHUNK_SIZE, len(tokens))
        chunk = _enc.decode(tokens[start:end])
        chunks.append(chunk)
        metas.append({"source": source, "token_start": start, "token_end": end})
        if end == len(tokens):
            break
        start += CHUNK_SIZE - OVERLAP
    return chunks, metas
