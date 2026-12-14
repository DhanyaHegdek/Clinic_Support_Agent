import os, time
from google import genai
from google.genai import errors, types

DEFAULT_MODEL = "gemini-3.5-flash-lite"
_client = None

def model_name():
    return os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL

def _get_client():
    global _client
    if _client is None:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        _client = genai.Client(api_key=key)
    return _client

def generate_json(system, user, schema, retries=4):
    for attempt in range(retries):
        try:
            resp = _get_client().models.generate_content(
                model=model_name(),
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=schema,
                    #  forces Gemini to return JSON that matches a pydantic class
                ),
            )
            if resp.parsed is None:
                raise ValueError("Model did not return valid JSON")
            u = resp.usage_metadata
            usage = {"tokens_in": getattr(u, "prompt_token_count", None) or 0,
                     "tokens_out": getattr(u, "candidates_token_count", None) or 0}
            return resp.parsed, usage
        except errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(2 ** attempt * 3)
            else:
                raise