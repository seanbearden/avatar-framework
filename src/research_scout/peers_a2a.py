"""A2A v1.0 messages and cards through the official SDK's types (a2a-sdk, Linux Foundation, Apache-2.0).

The peers lane used to spell the v1.0 wire format by hand. Its JSON now comes from, and is checked
against, the SDK's protocol types (`a2a.types`, the spec's own protobuf schema), so a field
renamed by a later spec revision shows up as a failing test instead of a silent mismatch:

* our Agent Card must parse as an `AgentCard` with no unknown field (`spec_card`, and a test);
* the SendMessage and reply messages we send are built as SDK messages (`send_params`,
  `answer_message`);
* a v1.0 SendMessage that reaches us must parse as a `SendMessageRequest` (`check_send`);
* replies, tasks and cards from other agents are read through the SDK types first
  (`read_reply`, `read_card`), with the hand-written reader in peers.py kept as the fallback
  for the 0.3 dialect and for agents that bend the spec.

What stays ours, on purpose: the dialer (peers.Web resolves every host to public addresses,
follows no redirects and caps each answer at 256 KB; the SDK's client fetches on its own) and the
server (one standard-library service that also serves the home page and the owner's forms; the
SDK's server is Starlette). Nothing here makes a network call.
"""

from __future__ import annotations

from typing import Any

from a2a import types as a2a
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH, PROTOCOL_VERSION_1_0, VERSION_HEADER
from google.protobuf import json_format, struct_pb2
from google.protobuf.message import Message as Proto

CARD_PATH = AGENT_CARD_WELL_KNOWN_PATH  # /.well-known/agent-card.json
VERSION = PROTOCOL_VERSION_1_0
HEADERS = {VERSION_HEADER: VERSION}


class SpecError(ValueError):
    """The JSON does not fit the A2A v1.0 schema."""


def _parse(raw: Any, message: Proto, *, strict: bool) -> Proto:
    if not isinstance(raw, dict):
        raise SpecError("not a JSON object")
    try:
        return json_format.ParseDict(raw, message, ignore_unknown_fields=not strict)
    except json_format.ParseError as exc:
        raise SpecError(str(exc)[:300]) from exc


def _dict(message: Proto) -> dict[str, Any]:
    out: dict[str, Any] = json_format.MessageToDict(message)
    return out


def _value(data: Any) -> struct_pb2.Value:
    return json_format.ParseDict(data, struct_pb2.Value())


# ---- our side ------------------------------------------------------------------------------------


def spec_card(card: dict[str, Any]) -> a2a.AgentCard:
    """Our card as the SDK reads it; SpecError on any unknown field or wrong type."""
    parsed = _parse(card, a2a.AgentCard(), strict=True)
    assert isinstance(parsed, a2a.AgentCard)
    return parsed


def _message(
    role: a2a.Role, message_id: str, text: str, data: Any, context_id: str = ""
) -> a2a.Message:
    parts = [a2a.Part(text=text)]
    if data is not None:
        parts.append(a2a.Part(data=_value(data), media_type="application/json"))
    return a2a.Message(message_id=message_id, role=role, parts=parts, context_id=context_id)


def send_params(text: str, data: dict[str, Any] | None, message_id: str) -> dict[str, Any]:
    """`params` of a v1.0 SendMessage call."""
    return _dict(
        a2a.SendMessageRequest(message=_message(a2a.Role.ROLE_USER, message_id, text, data))
    )


def answer_message(
    text: str, data: dict[str, Any], message_id: str, context_id: str = ""
) -> dict[str, Any]:
    """The `result` of our v1.0 SendMessage answer: a SendMessageResponse holding one message."""
    msg = _message(a2a.Role.ROLE_AGENT, message_id, text, data, context_id)
    return _dict(a2a.SendMessageResponse(message=msg))


def check_send(params: Any) -> None:
    """A v1.0 SendMessage that reached us. Unknown fields are tolerated (forward compatible);
    wrong types and a message without parts are not."""
    req = _parse(params, a2a.SendMessageRequest(), strict=False)
    assert isinstance(req, a2a.SendMessageRequest)
    if not req.HasField("message") or not req.message.parts:
        raise SpecError("params.message.parts is required")


# ---- their side ----------------------------------------------------------------------------------


def _parts(parts: Any) -> tuple[list[str], list[Any], list[str]]:
    texts: list[str] = []
    datas: list[Any] = []
    urls: list[str] = []
    for p in parts:
        kind = p.WhichOneof("content")
        if kind == "text":
            texts.append(p.text)
        elif kind == "data":
            datas.append(json_format.MessageToDict(p.data))
        elif kind == "url":
            urls.append(p.url)
    return texts, datas, urls


def read_reply(result: Any) -> dict[str, Any] | None:
    """A v1.0 SendMessage or GetTask result as {texts, datas, urls, state, task_id}, or None
    when it does not read as v1.0 (then peers.parse_reply's tolerant reader takes over)."""
    if not isinstance(result, dict):
        return None
    try:
        if "task" in result or "message" in result:
            resp = _parse(result, a2a.SendMessageResponse(), strict=False)
            assert isinstance(resp, a2a.SendMessageResponse)
            kind = resp.WhichOneof("payload")
            if kind == "message":
                texts, datas, urls = _parts(resp.message.parts)
                return {"texts": texts, "datas": datas, "urls": urls, "state": "", "task_id": ""}
            if kind != "task":
                return None
            task = resp.task
        elif "status" in result and "kind" not in result:  # a bare v1.0 Task (GetTask)
            got = _parse(result, a2a.Task(), strict=False)
            assert isinstance(got, a2a.Task)
            task = got
        else:
            return None
    except SpecError:
        return None
    texts, datas, urls = _parts(task.status.message.parts)
    for art in task.artifacts:
        t, d, u = _parts(art.parts)
        texts += t
        datas += d
        urls += u
    state = a2a.TaskState.Name(task.status.state).removeprefix("TASK_STATE_").lower()
    return {
        "texts": texts,
        "datas": datas,
        "urls": urls,
        "state": "" if state == "unspecified" else state,
        "task_id": task.id,
    }


def read_card(raw: Any) -> dict[str, Any] | None:
    """What peers.parse_card needs from a v1.0 card: {endpoint, needs_credentials}. None when the
    card does not read as v1.0 or names no v1.0 JSON-RPC interface."""
    if not isinstance(raw, dict) or "supportedInterfaces" not in raw:
        return None
    try:
        card = _parse(raw, a2a.AgentCard(), strict=False)
    except SpecError:
        return None
    assert isinstance(card, a2a.AgentCard)
    endpoint = ""
    for iface in card.supported_interfaces:
        version = iface.protocol_version or VERSION  # supportedInterfaces is itself 1.0
        if iface.protocol_binding.upper() == "JSONRPC" and iface.url and version.startswith("1."):
            endpoint = iface.url
            break
    if not endpoint:
        return None
    return {"endpoint": endpoint, "needs_credentials": bool(card.security_requirements)}
