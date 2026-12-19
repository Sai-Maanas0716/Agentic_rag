from __future__ import annotations

import logging
import os
from pathlib import Path
import threading

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

from langfuse import Langfuse, get_client  # noqa: E402
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor  # noqa: E402

logger = logging.getLogger(__name__)

_INIT_LOCK = threading.Lock()
_INSTRUMENTED = False


def init_tracing(*, verify_auth: bool = False) -> Langfuse:
    """Load environment variables, initialize Langfuse, and instrument Google GenAI."""
    global _INSTRUMENTED

    with _INIT_LOCK:
        load_dotenv(PROJECT_ROOT / ".env")
        if os.getenv("LANGFUSE_BASE_URL") and not os.getenv("LANGFUSE_HOST"):
            os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]

        client = get_client()

        if not _INSTRUMENTED:
            GoogleGenAIInstrumentor().instrument()
            _INSTRUMENTED = True

        if verify_auth and not client.auth_check():
            raise RuntimeError(
                "Langfuse authentication failed. Verify LANGFUSE_PUBLIC_KEY, "
                "LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL in .env."
            )

    return client


def get_langfuse_client() -> Langfuse:
    """Return the initialized Langfuse client."""
    return init_tracing()


def flush_traces() -> None:
    """Flush pending Langfuse observations and scores before process exit."""
    try:
        get_client().flush()
    except Exception as exc:
        logger.warning("Failed to flush Langfuse traces: %s", exc)
