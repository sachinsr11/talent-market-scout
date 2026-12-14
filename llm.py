"""Create the LLM used by the agent."""

import os
import time

import config  # noqa: F401 - loads .env or Streamlit secrets into os.environ
from langchain_groq import ChatGroq

DEFAULT_MODEL = "openai/gpt-oss-120b"


def get_llm(model: str | None = None) -> ChatGroq:
    """Return a Groq chat model. `model` overrides the GROQ_MODEL env var."""
    m = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    return ChatGroq(model=m, temperature=0)


def _structured(model: str, schema):
    """A runnable that produces `schema` via Groq's Structured Output API.

    JSON-schema structured output is more reliable than function calling on Groq
    models, which otherwise sometimes answer with free text instead of a tool call.
    """
    return get_llm(model).with_structured_output(schema, method="json_schema")


def invoke_structured(schema, messages, retries: int = 2):
    """Run structured output, retrying `retries` times, then falling back to a
    second model (GROQ_FALLBACK_MODEL) if one is configured."""
    primary = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    fallback = os.getenv("GROQ_FALLBACK_MODEL", "")

    last_error = None
    for attempt in range(retries + 1):  # first attempt + `retries` retries
        try:
            return _structured(primary, schema).invoke(messages)
        except Exception as e:  # noqa: BLE001 - retry any structured-output failure
            last_error = e
            print(f"[llm] structured output failed (attempt {attempt + 1}/{retries + 1}): {e}")
            if attempt < retries:
                time.sleep(2)  # brief backoff, mainly for rate-limit (429) errors

    if fallback:
        print(f"[llm] retries exhausted - falling back to model {fallback!r}")
        try:
            return _structured(fallback, schema).invoke(messages)
        except Exception as e:  # noqa: BLE001
            last_error = e
            print(f"[llm] fallback model also failed: {e}")

    raise (last_error or RuntimeError("structured output failed"))
