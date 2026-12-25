"""One structured question to Claude over the Anthropic API: a prompt in, a checked object out.

The lanes that draft (interview, persona, ideas, time savers, presence, hardware) all ask this
way. Each keeps its own prompt, schema and budget; the ledger is still charged by the caller.
"""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def claude_client(client: Any | None = None, *, timeout: float = 90.0) -> Any:
    """`client`, or a real one with its own retries off: a retry it made by itself would be a
    paid call the ledger never saw."""
    if client is not None:
        return client
    import anthropic  # pip install avatar[llm]

    return anthropic.Anthropic(max_retries=0, timeout=timeout)


def ask_parsed(
    client: Any,
    *,
    model: str,
    system: str,
    prompt: str,
    max_tokens: int,
    schema: type[T],
    what: str,
    effort: str = "",
) -> tuple[T, int, int]:
    """(the answer, tokens in, tokens out). Raises ValueError, naming `what` was asked for, when
    the model declined, was cut off or gave nothing that fits `schema`. `effort` bounds how long
    it thinks, which counts towards `max_tokens`; "" leaves the model's own default."""
    more: dict[str, Any] = {"output_config": {"effort": effort}} if effort else {}
    resp = client.messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=schema,
        **more,
    )
    if resp.stop_reason in ("refusal", "max_tokens") or resp.parsed_output is None:
        raise ValueError(f"no {what} ({resp.stop_reason})")
    return (
        schema.model_validate(resp.parsed_output),
        int(resp.usage.input_tokens),
        int(resp.usage.output_tokens),
    )
