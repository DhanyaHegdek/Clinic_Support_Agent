CREATE EXTENSION IF NOT EXISTS vector;

-- =====================================================================
-- PART 1: RAG (documents the assistant answers from)
-- =====================================================================
CREATE TABLE documents (
    id          SERIAL PRIMARY KEY,
    source      TEXT NOT NULL UNIQUE,          -- file name or URL
    title       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- vector(768) must match your embedding model's dimension.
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
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_fts_idx       ON chunks USING gin (fts);

-- =====================================================================
-- PART 2: Hospital data (SYNTHETIC DATA ONLY, never real patients)
-- =====================================================================
CREATE TABLE departments (
    id    SERIAL PRIMARY KEY,
    name  TEXT NOT NULL UNIQUE
);

CREATE TABLE wards (
    id             SERIAL PRIMARY KEY,
    department_id  INT NOT NULL REFERENCES departments(id),
    name           TEXT NOT NULL UNIQUE,
    ward_type      TEXT NOT NULL CHECK (ward_type IN ('general', 'icu', 'emergency', 'pediatric'))
);

CREATE TABLE beds (
    id          SERIAL PRIMARY KEY,
    ward_id     INT NOT NULL REFERENCES wards(id),
    bed_number  INT NOT NULL,
    is_active   BOOLEAN NOT NULL DEFAULT TRUE,   -- FALSE = under maintenance
    UNIQUE (ward_id, bed_number)
);

CREATE TABLE doctors (
    id                SERIAL PRIMARY KEY,
    full_name         TEXT NOT NULL,
    specialization    TEXT NOT NULL,
    department_id     INT NOT NULL REFERENCES departments(id),
    qualifications    TEXT,
    years_experience  INT,
    bio               TEXT,
    email             TEXT UNIQUE
);

CREATE TABLE patients (
    id             SERIAL PRIMARY KEY,
    full_name      TEXT NOT NULL,
    date_of_birth  DATE NOT NULL,
    gender         TEXT CHECK (gender IN ('female', 'male', 'other')),
    phone          TEXT,
    blood_group    TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- A bed is occupied when it has an admission with no discharge date.
-- The partial unique index below makes double-occupancy impossible.
CREATE TABLE admissions (
    id             SERIAL PRIMARY KEY,
    patient_id     INT NOT NULL REFERENCES patients(id),
    bed_id         INT NOT NULL REFERENCES beds(id),
    admitted_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    discharged_at  TIMESTAMPTZ,
    reason         TEXT
);
CREATE UNIQUE INDEX one_patient_per_bed ON admissions (bed_id) WHERE discharged_at IS NULL;
CREATE UNIQUE INDEX one_bed_per_patient ON admissions (patient_id) WHERE discharged_at IS NULL;

-- Which doctor is responsible for which patient
CREATE TABLE assignments (
    doctor_id    INT NOT NULL REFERENCES doctors(id),
    patient_id   INT NOT NULL REFERENCES patients(id),
    assigned_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (doctor_id, patient_id)
);

CREATE TABLE prescriptions (
    id             SERIAL PRIMARY KEY,
    patient_id     INT NOT NULL REFERENCES patients(id),
    doctor_id      INT NOT NULL REFERENCES doctors(id),
    medication     TEXT NOT NULL,
    dosage         TEXT NOT NULL,
    frequency      TEXT NOT NULL,
    duration_days  INT,
    notes          TEXT,
    prescribed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- A doctor cannot have two confirmed appointments at the same time
CREATE TABLE appointments (
    id          SERIAL PRIMARY KEY,
    patient_id  INT NOT NULL REFERENCES patients(id),
    doctor_id   INT NOT NULL REFERENCES doctors(id),
    slot_start  TIMESTAMPTZ NOT NULL,
    status      TEXT NOT NULL DEFAULT 'confirmed'
                CHECK (status IN ('confirmed', 'cancelled', 'completed')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX one_booking_per_slot
    ON appointments (doctor_id, slot_start) WHERE status = 'confirmed';

-- Logins and roles (used in Phase 2 for role-based access:
-- a doctor sees only their own patients)
CREATE TABLE app_users (
    id          SERIAL PRIMARY KEY,
    username    TEXT NOT NULL UNIQUE,
    role        TEXT NOT NULL CHECK (role IN ('admin', 'doctor', 'nurse', 'patient')),
    doctor_id   INT REFERENCES doctors(id),
    patient_id  INT REFERENCES patients(id)
);

-- Ready-made numbers for the "beds available" tool and the dashboard
CREATE VIEW ward_occupancy AS
SELECT w.id AS ward_id,
       w.name AS ward,
       d.name AS department,
       COUNT(b.id) FILTER (WHERE b.is_active)                      AS total_beds,
       COUNT(a.id)                                                  AS occupied,
       COUNT(b.id) FILTER (WHERE b.is_active) - COUNT(a.id)         AS available
FROM wards w
JOIN departments d ON d.id = w.department_id
LEFT JOIN beds b ON b.ward_id = w.id
LEFT JOIN admissions a ON a.bed_id = b.id AND a.discharged_at IS NULL
GROUP BY w.id, w.name, d.name;

-- =====================================================================
-- PART 3: Logging and evals
-- =====================================================================
CREATE TABLE messages (
    id                   BIGSERIAL PRIMARY KEY,
    conversation_id      TEXT NOT NULL,
    role                 TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content              TEXT NOT NULL,
    retrieved_chunk_ids  BIGINT[],
    latency_ms           INT,
    tokens_in            INT,
    tokens_out           INT,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX messages_conv_idx ON messages (conversation_id, created_at);

CREATE TABLE eval_runs (
    id          SERIAL PRIMARY KEY,
    git_sha     TEXT,
    note        TEXT,                          -- what you changed
    passed      INT NOT NULL,
    total       INT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);