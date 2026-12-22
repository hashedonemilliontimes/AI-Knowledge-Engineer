from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .ingest import ingest
from .chunk import chunk
from .db import get_all_records, get_chunk_by_id
from .retrieval.bm25 import search_bm25
from .retrieval.vectormatching import search_vectors
from .retrieval.rrf import hybrid_search
from .rag_agent import answer_question

app = FastAPI(title="RAG Learning Lab")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

class UploadRequest(BaseModel):
    file_path: str = "data/docs/naga-rules.pdf"

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

"""
@app.get("/vector-db")
def get_vector_db() -> dict:
    """Return every ID, document, metadata field, and embedding in Chroma."""
    try:
        return get_all_records()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e


@app.get("/chunks/{chunk_id}")
def get_chunk(chunk_id: str) -> dict:
    """Return one stored chunk for an interactive source citation."""
    try:
        chunk = get_chunk_by_id(chunk_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail="Source chunk not found")
        return chunk
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e
"""

@app.post("/query")
def query_docs(req: QueryRequest) -> dict:
    try:
        return {
            "question": req.question,
            "top_k": req.top_k,
            **answer_question(req.question, top_k=req.top_k),
        }
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e

"""
@app.post("/bm25")
def query_bm25(req: QueryRequest) -> dict:
    """Test lexical BM25 retrieval against all text chunks in Chroma."""
    try:
        results = search_bm25(req.question, top_k=req.top_k)
        return {"question": req.question, "results": results}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e


@app.post("/vector-search")
def query_vectors(req: QueryRequest) -> dict:
    """Test semantic retrieval by embedding the question and querying Chroma."""
    try:
        results = search_vectors(req.question, top_k=req.top_k)
        return {"question": req.question, "results": results}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e


@app.post("/hybrid-search")
def query_hybrid(req: QueryRequest) -> dict:
    """Merge BM25 and vector rankings with reciprocal rank fusion."""
    try:
        results = hybrid_search(req.question, top_k=req.top_k)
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

"""
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"file_path":"data/docs/naga-rules.pdf"}'
"""