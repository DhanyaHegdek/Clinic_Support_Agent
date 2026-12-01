CREATE EXTENSION IF NOT EXISTS vector;

-- One row per uploaded source file (brochure.pdf, faq.md, ...)
CREATE TABLE documents (
    id          SERIAL PRIMARY KEY,
    source      TEXT NOT NULL UNIQUE,          -- file name or URL
    title       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk. Keep the page so answers can cite it.
-- NOTE: vector(768) must match your embedding model's dimension.
--   Gemini embeddings: request output_dimensionality=768
--   all-MiniLM-L6-v2 (local): 384 -> change the number below
CREATE TABLE chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page         INT,
    chunk_index  INT NOT NULL,
    content      TEXT NOT NULL,
    embedding    vector(768),
    fts          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

-- Semantic search (cosine) and keyword search
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_fts_idx       ON chunks USING gin (fts);

-- Bookings. UNIQUE on slot_start prevents double booking at the DB level.
CREATE TABLE bookings (
    id            SERIAL PRIMARY KEY,
    customer_name TEXT NOT NULL,
    contact       TEXT NOT NULL,               -- phone or telegram id
    slot_start    TIMESTAMPTZ NOT NULL UNIQUE,
    status        TEXT NOT NULL DEFAULT 'confirmed'
                  CHECK (status IN ('confirmed', 'cancelled')),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Conversation log (for debugging, evals, handoff review).
-- Do not store personal data you don't need.
CREATE TABLE messages (
    id               BIGSERIAL PRIMARY KEY,
    conversation_id  TEXT NOT NULL,
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content          TEXT NOT NULL,
    retrieved_chunk_ids BIGINT[],
    latency_ms       INT,
    tokens_in        INT,
    tokens_out       INT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX messages_conv_idx ON messages (conversation_id, created_at);

-- Eval history: this table becomes your "41/50 -> 47/50" résumé bullet
CREATE TABLE eval_runs (
    id          SERIAL PRIMARY KEY,
    git_sha     TEXT,
    note        TEXT,                          -- what you changed
    passed      INT NOT NULL,
    total       INT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
