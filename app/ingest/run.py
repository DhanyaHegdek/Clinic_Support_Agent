"""Ingest one PDF: read -> chunk -> embed -> store.

Check first (no API call, no database):
    python -m app.ingest.run docs/sample_hospital_patient_handbook.pdf --dry-run
Real run:
    python -m app.ingest.run docs/sample_hospital_patient_handbook.pdf
"""
import argparse
import os
from pathlib import Path

import psycopg

from .chunk import chunk_page
from .pdf import read_pages


def to_pgvector(vec):
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--title")
    ap.add_argument("--dry-run", action="store_true", help="parse and chunk only")
    args = ap.parse_args()

    path = Path(args.pdf)
    pages = read_pages(path)
    rows = []  # (page, chunk_index, content)
    idx = 0
    for page_no, text in enumerate(pages, start=1):
        for content in chunk_page(text):
            rows.append((page_no, idx, content))
            idx += 1

    print(f"Read {len(pages)} pages -> {len(rows)} chunks")
    if args.dry_run:
        per_page = {}
        for page_no, _, _ in rows:
            per_page[page_no] = per_page.get(page_no, 0) + 1
        print("Chunks per page:", per_page)
        for page_no, i, content in rows[:3]:
            print(f"\n--- chunk {i} (page {page_no}, {len(content)} chars) ---\n{content}")
        return

    from ..embeddings import embed  # imported here so --dry-run needs no API key

    print("Embedding with Gemini...")
    vectors = embed([c for _, _, c in rows], task_type="RETRIEVAL_DOCUMENT")
    if len(vectors) != len(rows):
        raise RuntimeError(f"Expected {len(rows)} embeddings, got {len(vectors)}")

    title = args.title or path.stem.replace("_", " ").title()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        doc_id = conn.execute(
            "INSERT INTO documents (source, title) VALUES (%s, %s) "
            "ON CONFLICT (source) DO UPDATE SET title = EXCLUDED.title RETURNING id",
            (path.name, title),
        ).fetchone()[0]
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))  # safe to re-run
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, page, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector)",
                [(doc_id, p, i, c, to_pgvector(v)) for (p, i, c), v in zip(rows, vectors)],
            )
    print(f"Stored {len(rows)} chunks for '{path.name}' (document id {doc_id}).")


if __name__ == "__main__":
    main()
