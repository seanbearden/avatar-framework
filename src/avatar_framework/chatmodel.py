"""What a cap has to know about a LangChain chat model: its name, and the most it may write."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# What the providers' classes call it; num_predict is Ollama's.
OUTPUT_LIMITS = ("max_tokens", "max_output_tokens", "max_completion_tokens", "num_predict")


def model_name(model: Any) -> str:
    """The provider's name of the model."""
    name = getattr(model, "model_name", None) or getattr(model, "model", None)
    if not name:
        raise ValueError(f"{type(model).__name__} does not say which model it calls")
    return str(name).removeprefix("models/")


def output_limit(model: Any, settings: Mapping[str, Any] | None = None) -> int | None:
    """The most tokens one call may write, or None if nothing limits it. Settings of the one
    call win over the model's own."""
    for where in (settings or {}).get, lambda key: getattr(model, key, None):
        for key in OUTPUT_LIMITS:
            limit = where(key)
            if isinstance(limit, int) and limit > 0:
                return limit
    return None
