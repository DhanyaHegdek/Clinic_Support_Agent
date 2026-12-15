# import logging
# import os

# import psycopg
# from fastapi import FastAPI, HTTPException

# app = FastAPI(title="Support Agent")
# log = logging.getLogger(__name__)


# @app.get("/health")
# def health():
#     try:
#         with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3) as conn:
#             conn.execute("SELECT 1")
#             ext = conn.execute(
#                 "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
#             ).fetchone()
#     except Exception:
#         log.exception("health check failed")
#         raise HTTPException(status_code=503, detail="db unavailable")

#     if ext is None:
#         raise HTTPException(status_code=503, detail="pgvector extension missing")

#     return {"status": "ok", "pgvector": ext[0]}



import os
import time
from typing import Literal
from pydantic import BaseModel, Field
from .answer import answer_question
import psycopg
from fastapi import FastAPI, HTTPException, Query

from .retrieval.search import search

app = FastAPI(title="Support Agent")


@app.get("/health")
def health():
    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3) as conn:
            conn.execute("SELECT 1")
            ext = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"db unavailable: {e}")
    return {"status": "ok", "pgvector": ext[0] if ext else None}


@app.get("/search")
def search_endpoint(
    q: str = Query(..., min_length=2, max_length=500, description="the question"),
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid",
    k: int = Query(5, ge=1, le=20, description="how many chunks to return"),
):
    # Measuring search latency
    start = time.perf_counter()
    try:
        results = search(q, mode=mode, limit=k)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"search failed: {type(e).__name__}: {e}")
    return {
        "query": q,
        "mode": mode,
        "latency_ms": round((time.perf_counter() - start) * 1000),
        "results": [
            {
                "page": r["page"],
                "source": r["source"],
                "score": round(r["score"], 4),
                "found_by": r.get("found_by"),  # only set in hybrid mode
                "snippet": r["content"][:250],
            }
            for r in results
        ],
    }


# Pydantic model
class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    conversation_id: str | None = None

@app.post("/ask")
def ask(req: AskRequest):
    try:
        result = answer_question(req.question, req.conversation_id)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"answer failed: {type(e).__name__}: {e}")
    result.pop("retrieved_chunk_ids")
    return result