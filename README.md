# Decentralized RAG — Proof of Concept

A privacy-preserving retrieval-augmented generation system where multiple independent nodes each hold a local text corpus. Queries fan out to all nodes in parallel; each node does local retrieval and returns relevant chunks to a central orchestrator. Raw documents never leave their node, and no node sees another node's data.

## Architecture

```
User Query
     │
     ▼
 Orchestrator (Chainlit UI)
     │
 QueryRouter ──── async HTTP ────────────────────
     │                    │                      │
     ▼                    ▼                      ▼
  node-a              node-b                 node-c
  FastAPI             FastAPI                FastAPI
  FAISS index         FAISS index            FAISS index
  (Biology)           (History/Geography)    (Technology)
     │                    │                      │
  top-k chunks        top-k chunks           top-k chunks
     └────────────────────┴──────────────────────┘
                          │
                  ResultAggregator
                  (merge + re-rank)
                          │
                   LiteLLM (any model)
                          │
                       Answer
```

**Privacy guarantee:** The orchestrator never mounts node volumes or copies documents between nodes. Each node exposes only a `/retrieve` endpoint — it returns the chunks it decides are relevant, nothing more.

## Quickstart

### 1. Fetch data

Downloads Wikipedia articles into each node's data directory. Uses only Python stdlib — no pip required.

```bash
python scripts/fetch_data.py
```

### 2. Configure

```bash
cp .env.example .env
```

Edit `.env` and set the keys for your chosen LLM provider (see [LLM Configuration](#llm-configuration) below).

### 3. Run

```bash
docker compose up --build
```

First build bakes the embedding model (`all-MiniLM-L6-v2`) into the node image — takes ~3 minutes. Subsequent starts are fast.

Nodes auto-ingest their data on first boot. The FAISS index is persisted to named Docker volumes so re-ingestion is skipped on restart.

### 4. Open

```
http://localhost:8000
```

The Chainlit chat UI shows node status, indexed chunk counts, and example questions on load.

## LLM Configuration

Set `LITELLM_MODEL` in `.env` — no code changes required.

| Provider | `LITELLM_MODEL` | Key required |
|---|---|---|
| OpenAI | `gpt-4o-mini` | `OPENAI_API_KEY` |
| Anthropic | `claude-3-haiku-20240307` | `ANTHROPIC_API_KEY` |
| LiteLLM proxy | `litellm_proxy/<model-name>` | `LITELLM_API_KEY` + `LITELLM_PROXY_API_BASE` |
| Ollama (local) | `ollama/mistral` | none — run `ollama pull mistral` |

## Node Data

Each node is seeded with Wikipedia articles on a different topic domain, enabling cross-node retrieval:

| Node | Topic | Articles |
|---|---|---|
| node-a | Biology & Medicine | DNA, Genetics, Cancer, Immune system, CRISPR, Vaccine, Evolution, Neuroscience, Protein, Cell biology |
| node-b | History & Geography | World War II, Renaissance, Industrial Revolution, Ancient Rome, Silk Road, Black Death, Amazon River, Climate change |
| node-c | Technology | Artificial intelligence, Machine learning, Deep learning, Neural network, Quantum computing, Internet, Blockchain, Linux, Cryptography |

### Good cross-node queries

- *"How is machine learning used in cancer diagnosis?"* — node-a + node-c
- *"What threat does quantum computing pose to cryptography?"* — node-c
- *"How did vaccines change the course of historical epidemics?"* — node-a + node-b
- *"How has deep learning changed analysis of genetic data?"* — node-a + node-c

## Project Structure

```
decentralized_rag/
├── docker-compose.yml
├── .env.example
│
├── node/                    # Shared image for all three node containers
│   ├── Dockerfile
│   ├── main.py              # FastAPI: /ingest /retrieve /health /info
│   ├── store.py             # FAISS index + sentence-transformers embeddings
│   └── loader.py            # Text chunking (512 tokens, 50 overlap)
│
├── orchestrator/
│   ├── Dockerfile
│   ├── app.py               # Chainlit UI + example starters
│   ├── router.py            # Async HTTP fan-out to all nodes
│   ├── aggregator.py        # Merge, score-sort, context budget trim
│   └── llm.py               # LiteLLM wrapper
│
├── data/
│   ├── node_a/              # .txt files mounted read-only into node-a
│   ├── node_b/              # .txt files mounted read-only into node-b
│   └── node_c/              # .txt files mounted read-only into node-c
│
└── scripts/
    └── fetch_data.py        # Downloads Wikipedia articles (stdlib only)
```

## Node API

Each node exposes four endpoints:

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/info` | Node ID and indexed chunk count |
| `POST` | `/ingest` | Add documents (chunked automatically) |
| `POST` | `/retrieve` | Query and return top-k scored chunks |

## Ports

| Service | Host port |
|---|---|
| Orchestrator (Chainlit) | 8000 |
| node-a | 8001 |
| node-b | 8002 |
| node-c | 8003 |

## Re-seeding a node

To clear a node's index and re-ingest from scratch:

```bash
docker compose down -v          # removes named volumes
docker compose up --build
```

Or remove just one node's volume:

```bash
docker volume rm decentralized_rag_node_a_index
docker compose up node-a
```

## Adding your own data

Drop `.txt` files into `data/node_X/` before running compose. Nodes auto-ingest any `.txt` files in their mounted `/data` directory on first boot (when the FAISS index is empty).

To ingest additional documents into a running node:

```bash
curl -X POST http://localhost:8001/ingest \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Your document text here"], "source": "my_doc.txt"}'
```
