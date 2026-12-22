from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .ingest import ingest
from .chunk import chunk
from .db import get_all_records
from .retrieval.bm25 import search_bm25

app = FastAPI(title="RAG Learning Lab")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

class UploadRequest(BaseModel):
    file_path: str = "data/docs/naga-rules.pdf"

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/vector-db")
def get_vector_db() -> dict:
    """Return every ID, document, metadata field, and embedding in Chroma."""
    try:
        return get_all_records()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e


@app.post("/query")
def query_docs(req: QueryRequest) -> dict:
    # Start here on Day 1 with hybrid retrieval + reranking,
    # then swap in Day 2/3/5 pipelines behind clean interfaces.
    return {"question": req.question, "top_k": req.top_k, "results": []}


@app.post("/bm25")
def query_bm25(req: QueryRequest) -> dict:
    """Test lexical BM25 retrieval against all text chunks in Chroma."""
    try:
        results = search_bm25(req.question, top_k=req.top_k)
        return {"question": req.question, "results": results}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e


@app.post("/ingest")
def ingest_docs(req: UploadRequest) -> dict:
    ingest(req.file_path)
    return {"status": "ingested"}

class ChunkRequest(BaseModel):
    file_path: str = "data/docs/naga-rules.md"
    dry_run: bool = False  # True = return chunks without writing to Chroma


@app.post("/chunk")
def chunk_docs(req: ChunkRequest = ChunkRequest()) -> dict:
    try:
        return {"status": "chunked", **chunk(req.file_path, dry_run=req.dry_run)}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:  # e.g. section anchors not found
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:  # Chroma unreachable, embedding model failed to load, ...
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")


"""
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"file_path":"data/docs/naga-rules.pdf"}'
"""