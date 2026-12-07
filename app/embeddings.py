"""All Gemini embedding calls live here, so the model is easy to swap later."""
import math
import os
import time

from google import genai
try:
    from google.genai import errors, types
except ImportError as exc:
    raise ImportError(
        "The Google GenAI SDK is required. Install it with: pip install google-genai"
    ) from exc

MODEL = "gemini-embedding-001"
DIM = 768  # must match vector(768) in db/init.sql

_client = None


def _get_client():
    global _client
    if _client is None:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env and recreate the container.")
        _client = genai.Client(api_key=key)
    return _client


def _normalize(vec):
    # Truncated embeddings are not unit length, so normalize them
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def embed(texts, task_type="RETRIEVAL_DOCUMENT", batch_size=20, retries=5):
    """Return one 768-number vector per text.

    Use task_type="RETRIEVAL_DOCUMENT" for stored chunks and
    "RETRIEVAL_QUERY" for the user's question.
    """
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for attempt in range(retries):
            try:
                resp = _get_client().models.embed_content(
                    model=MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM),
                )
                vectors.extend(_normalize(e.values) for e in resp.embeddings)
                break
            except errors.APIError as e:
                # Retry only rate limits and temporary server errors
                if e.code in (429, 500, 503) and attempt < retries - 1:
                    wait = 2 ** attempt * 3
                    print(f"  API busy (code {e.code}); retrying in {wait}s")
                    time.sleep(wait)
                else:
                    raise
        time.sleep(0.3)  # stay well inside free-tier rate limits
    return vectors
