"""One structured question to Claude over the Anthropic API: a prompt in, a checked object out.

The lanes that draft (interview, persona, ideas, time savers, presence, hardware) all ask this
way. Each keeps its own prompt, schema and budget; the ledger is still charged by the caller,
who asks inside `Ledger.paid`, so that an answer of no use is charged too.
"""

from __future__ import annotations

import base64
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .ledger import Unusable, estimate_tokens

T = TypeVar("T", bound=BaseModel)

# An answer that ended this way is not used, even when it parses. "schema_enforcement_failed" is
# what models after Claude 5.5 say when their answer broke the schema: it can still be valid JSON
# with plausible values. Asking again can work.
NOT_AN_ANSWER = ("refusal", "max_tokens", "schema_enforcement_failed")


def unusable(resp: Any) -> bool:
    """Did this response end in a way that rules its content out?"""
    return getattr(resp, "stop_reason", None) in NOT_AN_ANSWER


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
    jpeg: bytes = b"",
) -> tuple[T, int, int]:
    """(the answer, tokens in, tokens out). Raises Unusable, naming `what` was asked for, when
    the model declined, was cut off or gave nothing that fits `schema`. `effort` bounds how long
    it thinks, which counts towards `max_tokens`; "" leaves the model's own default. `jpeg` is a
    picture that goes before the prompt; whoever sends one reserves and charges its tokens."""
    content: Any = prompt
    if jpeg:
        source = {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(jpeg).decode(),
        }
        content = [{"type": "image", "source": source}, {"type": "text", "text": prompt}]
    more: dict[str, Any] = {"output_config": {"effort": effort}} if effort else {}
    try:
        resp = client.messages.parse(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
            **more,
        )
    except ValidationError as exc:
        # The library reads the answer itself, and drops one that was cut off with its count. So
        # it is charged at its worst.
        why = f"no {what} (cut off, or not in the shape asked for)"
        raise Unusable(why, estimate_tokens(system + prompt), max_tokens) from exc
    tin, tout = int(resp.usage.input_tokens), int(resp.usage.output_tokens)
    if unusable(resp) or resp.parsed_output is None:
        raise Unusable(f"no {what} ({resp.stop_reason})", tin, tout)
    return schema.model_validate(resp.parsed_output), tin, tout
