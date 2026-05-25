import os

import litellm

MODEL = os.environ.get("LITELLM_MODEL", "gpt-4o-mini")
_API_BASE = os.environ.get("LITELLM_PROXY_API_BASE")
_API_KEY = os.environ.get("LITELLM_API_KEY")

_SYSTEM = (
    "You are a research assistant backed by a privacy-preserving distributed knowledge base. "
    "Answer the user's question using only the provided context passages. "
    "Each passage is labelled with its source node and document. "
    "If the context is insufficient, say so. Be concise and cite node sources."
)


async def generate(query: str, context_str: str) -> str:
    messages = [
        {"role": "system", "content": _SYSTEM},
        {
            "role": "user",
            "content": f"Context:\n\n{context_str}\n\nQuestion: {query}",
        },
    ]
    kwargs: dict = {"model": MODEL, "messages": messages}
    if _API_BASE:
        kwargs["api_base"] = _API_BASE
    if _API_KEY:
        kwargs["api_key"] = _API_KEY
    response = await litellm.acompletion(**kwargs)
    return response.choices[0].message.content
