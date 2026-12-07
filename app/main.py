import logging
import os

import psycopg
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Support Agent")
log = logging.getLogger(__name__)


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

    if ext is None:
        raise HTTPException(status_code=503, detail="pgvector extension missing")

    return {"status": "ok", "pgvector": ext[0]}