import logging
import os
import time
from typing import Literal

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from . import agent, guard
from .answer import answer_question
from .db import get_conn
from .retrieval.search import search
from .tools import hospital
from .tools.auth import Caller, PermissionDenied

app = FastAPI(title="Support Agent")
log = logging.getLogger("uvicorn.error")


@app.get("/health")
def health():
    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3) as conn:
            conn.execute("SELECT 1")
            ext = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except Exception:
        log.exception("health check failed")
        raise HTTPException(status_code=503, detail="db unavailable")
    return {"status": "ok", "pgvector": ext[0] if ext else None}


@app.get("/search")
def search_endpoint(
    q: str = Query(..., min_length=2, max_length=500, description="the question"),
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid",
    k: int = Query(5, ge=1, le=20, description="how many chunks to return"),
):
    guard.check_rate()
    start = time.perf_counter()
    try:
        results = search(q, mode=mode, limit=k)
    except Exception:
        log.exception("search failed")
        raise HTTPException(status_code=502, detail="Search failed. Please try again.")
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


def get_caller(x_demo_user: str | None = Header(default=None)):
    """Who is asking? DEMO ONLY: a username in the X-Demo-User header, looked up in app_users.

    Anyone can send any username, so this is NOT real authentication. It exists so the roles
    can be demonstrated. A real deployment replaces this one function with a login system
    (JWT or OAuth) that returns the same Caller. It only works when ALLOW_DEMO_USERS=true.
    """
    if not x_demo_user:
        return Caller()  # not signed in: a visitor
    if os.environ.get("ALLOW_DEMO_USERS", "").lower() != "true":
        raise HTTPException(status_code=403, detail="Demo users are disabled (set ALLOW_DEMO_USERS=true).")
    if not guard.allowed_user(x_demo_user):
        raise HTTPException(status_code=403, detail="That demo user is not available.")
    with get_conn() as conn:
        row = conn.execute("SELECT role, doctor_id, patient_id FROM app_users WHERE username = %s",
                           (x_demo_user,)).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="Unknown demo user.")
    return Caller(role=row[0], doctor_id=row[1], patient_id=row[2])


@app.get("/beds")
def beds(caller: Caller = Depends(get_caller)):
    """Exact bed counts straight from the database: no model, so no Gemini quota."""
    try:
        with get_conn() as conn:
            return hospital.get_bed_availability(conn, caller)
    except PermissionDenied as e:
        raise HTTPException(status_code=403, detail=str(e))


class ConfirmRequest(BaseModel):
    token: str


@app.post("/confirm")
def confirm_action(req: ConfirmRequest, caller: Caller = Depends(get_caller),
                   x_demo_user: str | None = Header(default=None)):
    """The only place the web page changes a booking. The model is not involved."""
    action = guard.open_action(req.token, x_demo_user or "")
    with get_conn() as conn:
        result = agent.dispatch(conn, caller, action["name"], action["args"])
        if result["ok"]:
            message = agent.action_note(action["name"], result["data"])
            conn.execute("INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'assistant', %s)",
                         (action["cid"], message))
        else:
            message = f"The action could not be completed: {result['error']}"
    return {"answer": message}


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    conversation_id: str | None = None


@app.post("/ask")
def ask(req: AskRequest, caller: Caller = Depends(get_caller),
        x_demo_user: str | None = Header(default=None)):
    user = x_demo_user or ""
    cid, continuing = guard.open_id(req.conversation_id, user)
    guard.check_rate()
    try:
        result = answer_question(req.question, cid if continuing else None, caller=caller, confirm=True)
    except Exception:
        log.exception("answer failed")
        raise HTTPException(status_code=502, detail="Could not answer just now. Please try again.")
    if result.get("pending"):
        result["pending"] = guard.seal_action(result["pending"], user, result["conversation_id"])
    result["conversation_id"] = guard.seal(result["conversation_id"], user)
    result.pop("retrieved_chunk_ids")  # internal detail, kept in the messages table
    result.pop("raw_model", None)      # internal debugging detail, kept in eval result files
    result.pop("trace", None)          # tool arguments stay in the messages table
    result.pop("caller_role", None)
    return result