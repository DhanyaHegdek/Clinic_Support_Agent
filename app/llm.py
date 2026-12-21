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


def _with_retries(call, retries=None):
    """Run call(). Temporary errors (429, 500, 503) are retried with a growing pause,
    capped at 30 seconds. The number of attempts comes from GEMINI_RETRIES (default 4).
    Returns (result, retries_used)."""
    retries = retries or _max_retries()
    used = 0
    for attempt in range(retries):
        try:
            return call(), used
        except errors.APIError as e:
            if e.code in (429, 500, 503) and attempt < retries - 1:
                wait = min(3 * 2 ** attempt, 30)
                used += 1
                print(f"  LLM busy (code {e.code}); retry {used}/{retries - 1} in {wait}s", flush=True)
                time.sleep(wait)
            else:
                raise


def _usage(resp, retries_used):
    u = resp.usage_metadata
    return {
        "tokens_in": getattr(u, "prompt_token_count", None) or 0,
        "tokens_out": getattr(u, "candidates_token_count", None) or 0,
        "retries": retries_used,
    }


def generate_json(system, user, schema, retries=None):
    """Ask Gemini and get back an object of the pydantic class `schema`.

    Returns (parsed_object, usage) where usage = {"tokens_in", "tokens_out", "retries"}.
    """
    def call():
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
        return resp

    resp, used = _with_retries(call, retries)
    return resp.parsed, _usage(resp, used)


def generate_step(system, contents, function_declarations, retries=None):
    """One step of a tool-calling conversation.

    The model is forced to answer by calling one of the declared functions (mode ANY), so
    the final reply is itself a function call. Returns (response, usage).
    """
    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=function_declarations)],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.ANY)),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    resp, used = _with_retries(
        lambda: _get_client().models.generate_content(model=model_name(), contents=contents, config=config),
        retries)
    return resp, _usage(resp, used)