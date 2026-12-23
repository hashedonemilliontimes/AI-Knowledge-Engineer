# AI-Knowledge-Engineer

2026 5+

Day 1 Advanced RAG FundamentalsChuncking strategies, hybrid search BM 25 + vectors embeddings, metadata filtering and reranking
Hands-on: Build a hybrid-search RAG pipeline with Chroma and FAISS.
Outcome: Understand how to improve retrieval accuracy.

Day 2
Advanced RAG Architectures
Learn: Query rewriting, multi-query retrieval, contextual compression, parent-document retrieval, and corrective RAG.
Hands-on: implement query rewriting + reranking + source citations.Outcome: Build a more reliable, context aware RAG system.

Day 3
Lang chain and LangGraph
Learn: LCEL, prompts, retrievers, tool calling, state management, and LanGraph workflows.
Hands-on: Build a conversational RAG assistant with memory and retrieval tools.
Outcome: Orchestrate multi-step LLM workflows.

Day 4
MCP (model context protocol)
Learn: MCP architecture, clients, servers tools, resources, prompts, and security fundamentals
Hands-on: create a Python MCP server, exposing a document search tool and connect to your LangChain assistant.
Outcome: connect AI assistance to external tools using MCP.

Day 5
And to end project and evaluation
Learn: RAGAS evaluation, LangSmith tracing, hallucination, detection, latency, and retrieval quality.
Hands-on: integrate advanced RAG plus langGraph plus MCP into one assistant. Tested on 20 questions.
Outcome: a working AI assistant with measurable quality.


# Planned structure

rag-lab/
├── .env
├── pyproject.toml          # or requirements.txt
├── data/
│   ├── docs/             # Drop sample markdown/txt/pdf files here
│   └── eval_20q.json     # Your 20-question evaluation set (Day 5)
├── app/
│   ├── main.py           # FastAPI app + lifespan setup + routes
│   ├── config.py         # Pydantic BaseSettings (.env loading)
│   ├── schemas.py        # Request/response models + citations
│   ├── day1_hybrid.py    # Chunking, BM25 + Chroma/FAISS, metadata filter, rerank
│   ├── day2_advanced.py  # Query rewrite, multi-query, compression, parent-doc, CRAG
│   ├── day3_graph.py     # LCEL + LangGraph state, memory, retrieval tools
│   ├── mcp_server.py     # Standalone MCP server exposing document search tool
│   └── day5_eval.py      # RAGAS / retrieval metrics + LangSmith tracing helpers
└── scripts/
    └── run_eval.py       # CLI runner for your 20 test questions


Run 
uvicorn app.main:app --reload

# Vector DB (Chroma) + chunking

The parsed PDF (`data/docs/naga-rules.md`) is chunked by `app/chunk.py` and stored in a
Chroma collection (`naga_rules`) persisted under `app/DB/`, cosine distance.

- **Embeddings run locally.** They use the open-source
  [`Alibaba-NLP/gte-modernbert-base`](https://huggingface.co/Alibaba-NLP/gte-modernbert-base)
  model through sentence-transformers: 768 dimensions, 8,192-token context. Nothing is sent
  to an API. The model (~600 MB) downloads from Hugging Face on first use and is cached in
  `~/.cache/huggingface`. A long context matters here: 15 chunks (mostly tables) are over
  512 tokens, and smaller models like MiniLM or bge-small would silently cut them off.
- **Generation uses Claude** (`CLAUDE_MODEL`, default `claude-opus-5-5`).
- If you change `EMBEDDING_MODEL`, also change `CHROMA_COLLECTION` (or delete the old
  collection). Vectors from different models can't be mixed.

## Setup

1. Copy `.env.example` to `.env` if you don't have one. Embedding and chunking need no keys.
   For generation with Claude, sign in once with `ant auth login` (the Anthropic SDK picks the
   credentials up automatically), or set `ANTHROPIC_API_KEY` in `.env`.
2. Start Chroma (terminal 1) — data is written to `app/DB/`:
   ```bash
   source .venv/bin/activate
   chroma run --path app/DB --port 8001
   ```
   Note: the local `chroma run` server has no authentication, so keep it bound to `localhost`.
   To skip the separate server, set `CHROMA_MODE=persistent` in `.env` and the API opens
   `app/DB` directly (only one process may use the folder at a time).
3. Start the API (terminal 2):
   ```bash
   uvicorn app.main:app --reload
   ```

## Chunk + load

```bash
# preview chunks, nothing written
curl -s -X POST http://127.0.0.1:8000/chunk -H "Content-Type: application/json" -d '{"dry_run": true}'

# chunk, embed and sync into Chroma
curl -s -X POST http://127.0.0.1:8000/chunk
```

Or from the CLI: `python -m app.chunk --dry-run` (prints every chunk) / `python -m app.chunk`.

Re-running is safe: unchanged chunks are skipped (no re-embedding), changed chunks are
re-embedded with a new `update_ts`, and chunks that no longer exist are deleted.

## Chunking strategy (heading + table aware, no overlap)

- The 8 major sections (`NO GI RULES`, `ADULT MEN. WOMEN. ...`, `TEENS NO GI`, `KIDS NO GI`,
  `GI RULES`, `ADULT MEN. WOMEN. ...`, `TEENS GI`, `KIDS GI`) are matched in order with a
  forward-only cursor and set `ruleset` / `division`. The run fails if any is not found.
- Every `##` heading starts a new chunk; consecutive empty headings are kept as context.
- Tables are their own chunks and are never split. Fragments broken across PDF pages are stitched back together.
- Chunks under 40 words (captions, footnotes) merge into the previous chunk; prose over
  500 words is split on paragraph boundaries with the headings repeated.
- Each chunk's text starts with a breadcrumb, e.g. `[GI TEENS > LEGAL VS. ILLEGAL GUILLOTINES]`.

## Record layout

| Planned column    | Chroma field                                  |
|-------------------|-----------------------------------------------|
| `doc_chunk_id`    | `id` (string) + `metadata.doc_chunk_id` (int) |
| `doc_chunk_tx`    | `document` (embedded text)                    |
| `doc_vector_mtda` | `metadata`                                    |
| `create_ts`       | `metadata.create_ts` (ISO-8601 UTC)           |
| `update_ts`       | `metadata.update_ts`                          |

Metadata fields:

| Field | Values |
|---|---|
| `ruleset` | `no_gi`, `gi`, `general` |
| `division` | display string: `all` or e.g. `blue,purple` |
| `div_kids`, `div_teens`, `div_adults_masters_execs`, `div_white`, `div_blue`, `div_purple`, `div_brown_black` | bool filter flags (Chroma metadata can't hold lists). "All divisions" chunks have every flag for their ruleset set |
| `is_all_divisions` | bool |
| `block_type` | `prose`, `table`, `toc`, `front_matter` |
| `section` / `heading` / `section_path` | major section, nearest heading, full path |
| `table_id` | only on table chunks |
| `source`, `line_start`, `word_count`, `content_hash`, `chunker_version` | bookkeeping |

Example filter (Gi rules that apply to blue belts, excluding TOC/front matter):

```python
where = {"$and": [
    {"ruleset": "gi"},
    {"div_blue": True},
    {"block_type": {"$in": ["prose", "table"]}},
]}
```

## Run on Linux / Umbrel with Docker

Docker Compose runs Chroma, the FastAPI backend, and the React/Vite frontend without
installing Python or Node dependencies on the host. Install Docker Engine and the Docker
Compose plugin on the Linux machine first.

```bash
git clone https://github.com/hashedonemilliontimes/AI-Knowledge-Engineer.git
cd AI-Knowledge-Engineer
cp .env.example .env
nano .env
```

Set `ANTHROPIC_API_KEY` in `.env`, then start all services:

```bash
docker compose up --build -d
docker compose logs -f
```

Open `http://<LINUX-MACHINE-IP>:5173` from a browser on your network. The frontend proxies
API calls internally to FastAPI; FastAPI connects to Chroma over the private Compose network.
Only the frontend port (`5173`) is published to the host. Chroma data persists in the
`chroma_data` Docker volume.

On a new install, populate the empty Chroma collection once:

```bash
curl -X POST http://127.0.0.1:5173/api/chunk \
  -H 'Content-Type: application/json' \
  -d '{"file_path":"data/docs/naga-rules.md"}'
```

The first build and first embedding-model download can take a while, especially on an ARM
Umbrel device. Follow logs with `docker compose logs -f api`; stop services with
`docker compose down` (this keeps the Chroma volume). To also delete the stored vectors,
use `docker compose down -v`.
