
# Imports and the query embedding

from functools import lru_cache

# lru_cache is a decorator used to cache function results.

from ..db import get_conn
from ..embeddings import embed

RRF_K = 60  # standard constant from the original RRF paper
# Reciprocal Rank Fusion. It is an algorithm used to combine results from multiple search methods.

# function converts a Python list of numbers into a string representation of a vector
# Vector databases such as PostgreSQL with the pgvector extension can represent embeddings in vector format.This function prepares the embedding as a vector-formatted string, potentially for use in a SQL query.
def _vec_literal(vec):
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


@lru_cache(maxsize=512)
def embed_query(question):
    return tuple(embed([question], task_type="RETRIEVAL_QUERY")[0])

# nction converts a database row into a Python dictionary
def _to_result(row):
    chunk_id, page, chunk_index, source, content, score = row
    return {"id": chunk_id, "page": page, "chunk_index": chunk_index,
            "source": source, "content": content, "score": float(score)}


def vector_search(question, limit=20):
    vec = _vec_literal(embed_query(question))
    sql = """
        SELECT c.id, c.page, c.chunk_index, d.source, c.content,
               1 - (c.embedding <=> %s::vector) AS score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
    """
    with get_conn() as conn:
        rows = conn.execute(sql, (vec, vec, limit)).fetchall()
    return [_to_result(r) for r in rows]
# <=> operator calculates cosine distance between two vectors

def keyword_search(question, limit=20):
    sql = """
        WITH q AS (
            SELECT to_tsquery('english',
                   replace(plainto_tsquery('english', %s)::text, '&', '|')) AS tsq
        )
        SELECT c.id, c.page, c.chunk_index, d.source, c.content,
               ts_rank(c.fts, q.tsq) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN q
        WHERE c.fts @@ q.tsq
        ORDER BY score DESC
        LIMIT %s
    """
    with get_conn() as conn:
        rows = conn.execute(sql, (question, limit)).fetchall()
    return [_to_result(r) for r in rows]


def rrf(result_lists, rrf_k=RRF_K):
    fused = {}
    for name, results in result_lists.items():
        for rank, r in enumerate(results, start=1):
            entry = fused.setdefault(r["id"], {**r, "score": 0.0, "found_by": {}})
            entry["score"] += 1.0 / (rrf_k + rank)
            entry["found_by"][name] = rank
    return sorted(fused.values(), key=lambda x: x["score"], reverse=True)

def hybrid_search(question, limit=5, candidates=20):
    merged = rrf({
        "vector": vector_search(question, candidates),
        "keyword": keyword_search(question, candidates),
    })
    return merged[:limit]


def search(question, mode="hybrid", limit=5):
    if mode == "vector":
        return vector_search(question, limit)
    if mode == "keyword":
        return keyword_search(question, limit)
    if mode == "hybrid":
        return hybrid_search(question, limit)
    raise ValueError(f"unknown mode: {mode}")