"""All Gemini text-generation calls live here (embeddings are in embeddings.py).

To switch to Claude or GPT later, only this file changes.
"""
import os
import time

from google import genai
from google.genai import errors, types

# Override with GEMINI_MODEL in .env if this name is retired or you want another model
DEFAULT_MODEL = "gemini-3.5-flash-lite"

_client = None


def model_name():
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def _get_client():
    global _client
    if _client is None:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env and recreate the container.")
        _client = genai.Client(api_key=key)
    return _client


def _max_retries():
    return int(os.environ.get("GEMINI_RETRIES", "4"))


def generate_json(system, user, schema, retries=None):
    """Ask Gemini and get back an object of the pydantic class `schema`.

    Returns (parsed_object, usage) where usage = {"tokens_in", "tokens_out", "retries"}.
    Temporary errors (429, 500, 503) are retried with a growing pause, capped at 30 seconds.
    The number of attempts comes from GEMINI_RETRIES (default 4).
    """
    retries = retries or _max_retries()
    used = 0
    for attempt in range(retries):
        try:
            resp = _get_client().models.generate_content(
                model=model_name(),
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            if resp.parsed is None:
                raise ValueError(f"Model did not return valid JSON: {(resp.text or '')[:200]}")
            u = resp.usage_metadata
            usage = {
                "tokens_in": getattr(u, "prompt_token_count", None) or 0,
                "tokens_out": getattr(u, "candidates_token_count", None) or 0,
                "retries": used,
            }
            return resp.parsed, usage
        except errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < retries - 1:
                wait = min(3 * 2 ** attempt, 30)
                used += 1
                print(f"  LLM busy (code {e.code}); retry {used}/{retries - 1} in {wait}s", flush=True)
                time.sleep(wait)
            else:
                raise