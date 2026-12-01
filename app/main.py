import os

import psycopg
from fastapi import FastAPI, HTTPException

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
