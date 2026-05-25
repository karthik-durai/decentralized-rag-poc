import os

import chainlit as cl

from aggregator import aggregate
from llm import MODEL, generate
from router import QueryRouter

_node_urls = [u.strip() for u in os.environ.get("NODE_URLS", "").split(",") if u.strip()]
_router = QueryRouter(_node_urls)

_STARTERS = [
    cl.Starter(
        label="ML in cancer diagnosis",
        message="How is machine learning being used to improve cancer diagnosis and treatment?",
    ),
    cl.Starter(
        label="DNA and computing",
        message="What is the relationship between DNA storage and modern computing systems?",
    ),
    cl.Starter(
        label="Vaccines and historical disease",
        message="How did the development of vaccines change the course of historical epidemics like the Black Death?",
    ),
    cl.Starter(
        label="Deep learning and genetics",
        message="How has deep learning changed our ability to analyse genetic data and predict protein structure?",
    ),
    cl.Starter(
        label="Quantum computing and cryptography",
        message="What threat does quantum computing pose to current cryptographic systems used on the internet?",
    ),
    cl.Starter(
        label="Evolution and immune system",
        message="How has evolution shaped the human immune system's response to pathogens?",
    ),
]


@cl.set_starters
async def set_starters() -> list[cl.Starter]:
    return _STARTERS


@cl.on_chat_start
async def on_chat_start():
    infos = await _router.node_infos()
    cl.user_session.set("node_infos", infos)


@cl.on_message
async def on_message(message: cl.Message):
    query = message.content.strip()
    if not query:
        return

    # Step 1: fan-out retrieval
    node_infos: list[dict] = cl.user_session.get("node_infos") or []
    node_summary = "  |  ".join(
        f"**{i['node_id']}** {i.get('doc_count', 0):,} chunks"
        for i in node_infos
        if "error" not in i
    )
    async with cl.Step(name=f"Routing to {len(_node_urls)} nodes  [{node_summary}]", type="tool") as step:
        chunks = await _router.route(query, top_k_per_node=5)
        by_node: dict[str, list] = {}
        for c in chunks:
            by_node.setdefault(c.node_id, []).append(c)
        step.output = "\n".join(
            f"{nid}: {len(cs)} chunks  (top score {max(c.score for c in cs):.3f})"
            for nid, cs in sorted(by_node.items())
        ) or "No chunks retrieved."

    if not chunks:
        await cl.Message(content="No relevant passages found across any node.").send()
        return

    # Step 2: aggregate
    async with cl.Step(name="Aggregating context", type="tool") as step:
        ctx = aggregate(chunks)
        step.output = (
            f"{ctx.token_count} tokens from "
            f"{len(ctx.nodes_contributing)} node(s): "
            + ", ".join(ctx.nodes_contributing)
        )

    # Step 3: generate
    async with cl.Step(name=f"Generating answer ({MODEL})", type="llm") as step:
        answer = await generate(query, ctx.context_str)
        step.output = "done"

    # Source panels — one per chunk (up to 8)
    elements = [
        cl.Text(
            name=f"{c.node_id} / {c.metadata.get('source', '?')}  [{c.score:.3f}]",
            content=c.text,
            display="side",
        )
        for c in ctx.chunks[:8]
    ]

    await cl.Message(content=answer, elements=elements).send()
