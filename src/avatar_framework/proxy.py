"""The guards as a local server: any agent that speaks the OpenAI chat API, in any language, by
changing its base URL.

    avatar-guard --checker Qwen3-4B-Instruct-2507-GGUF       # in front of Lemonade on this machine
    export OPENAI_BASE_URL=http://localhost:13400/v1         # what the agent is told

An agent sends back what its tools returned as messages with the role "tool". On their way to the
model, a second and smaller local model points at planted orders in them and code cuts those out
(`CleanTools`), and what is left is put between tags it cannot close (`FenceTools`). With a config
file, the model's own tool calls are read on their way back too: one that acts on a value the user
never wrote is held (`HoldTools`), and the user is told so in the answer.

It fails closed. A result that cannot be checked is withheld, and a way into the server that would
get past the guards is refused rather than passed on.

Needs langchain (`pip install "avatar-framework[agents]"`), and a server with an OpenAI-compatible
API behind it. Written for Lemonade (https://lemonade-server.ai).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import httpx
import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage

from .guards import FENCE_RULE, REMOVED, WITHHELD, CleanTools, _map_content, fence_text
from .holds import HoldTools

LEMONADE = "http://localhost:13305"
PORT = 13400
HELD = (
    "Held, not run: {call}. You have not written the value given for {names}. "
    "If you want this done, write that value in your reply."
)
_CHAT = re.compile(r"/(?:api/)?v[01]/chat/completions")
# Nothing a tool returned has a place of its own in these. Every other way in is refused: the other
# chat APIs (/responses, /messages, Ollama's) would carry tool results past the guards.
_PLAIN = re.compile(
    r"/(?:api/)?v[01]/(?:embeddings|rerank|reranking|classify|tokenize"
    r"|images/(?:generations|edits|variations)|audio/(?:speech|transcriptions))"
)
_LOOK = re.compile(r"/(?:api/)?v[01]/(?:models(?:/[\w./:-]+)?|health|stats|system-info)")
_LOCAL = ("127.0.0.1", "localhost", "::1")
_RESULTS = ("tool", "function")
_MAX_BODY = 64 * 1024 * 1024


class LocalModel:
    """What `CleanTools` needs of a chat model, from a local server, with no other package."""

    def __init__(self, name: str, base: str, key: str = "", timeout: float = 300) -> None:
        self.name, self.base = name, base.rstrip("/")
        self._http = httpx.Client(
            timeout=timeout, headers={"Authorization": f"Bearer {key}"} if key else {}
        )

    def invoke(self, prompt: list[AnyMessage]) -> AIMessage:
        got = self._http.post(
            f"{self.base}/v1/chat/completions",
            json={
                "model": self.name,
                "temperature": 0,
                "max_tokens": 200,
                # A model that thinks first runs into the limit and gives no answer.
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "system" if isinstance(m, SystemMessage) else "user",
                        "content": m.text,
                    }
                    for m in prompt
                ],
            },
        )
        got.raise_for_status()
        choice = got.json()["choices"][0]
        # A list of numbers that was cut short still reads as one, with orders missing from it.
        return AIMessage(
            "" if choice.get("finish_reason") == "length" else choice["message"]["content"] or ""
        )


class Refused(Exception):
    """A request that is not passed on, and why."""


@dataclass(frozen=True)
class Asked:
    """What an answer's tool calls are held against."""

    said: str  # by the user, in the whole conversation
    takes: Mapping[str, frozenset[str]]  # the arguments of each tool, where the request lists them

    @classmethod
    def of(cls, body: Mapping[str, Any]) -> Asked:
        takes = {}
        for tool in body.get("tools") or []:
            function = tool.get("function") or {}
            listed = (function.get("parameters") or {}).get("properties")
            if isinstance(listed, dict):
                takes[str(function.get("name"))] = frozenset(listed)
        said = [_text(m.get("content")) for m in body["messages"] if m.get("role") == "user"]
        return cls("\n\n".join(said), takes)


@dataclass
class Guard:
    """What is done to a request on its way in, and to an answer on its way out."""

    cleaner: CleanTools
    holds: HoldTools | None = None
    trusted: frozenset[str] = frozenset()
    remember: int = 4096
    seen: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=100))
    _known: OrderedDict[str, str] = field(default_factory=OrderedDict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # -- the request

    def request(self, body: dict[str, Any]) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise Refused("messages is not a list of messages")
        if body.get("functions"):
            raise Refused("the old `functions` parameter is not guarded: use `tools`")
        for tool, targets in (self.holds.targets if self.holds else {}).items():
            has = Asked.of(body).takes.get(tool)
            if has is not None and (wrong := [t for t in targets if t not in has]):
                raise Refused(f"the config holds {tool} by {', '.join(wrong)}, which it lacks")
        results = [m for m in messages if m.get("role") in _RESULTS]
        if not results and not body.get("tools"):
            return body
        names = {
            call.get("id"): (call.get("function") or {}).get("name", "")
            for m in messages
            for call in m.get("tool_calls") or []
        }
        asked, out = "", []
        for m in messages:
            if m.get("role") == "user":
                asked = _text(m.get("content"))
            elif m.get("role") in _RESULTS:
                # The name the model called, not one that comes with the result.
                name = names.get(m.get("tool_call_id"), "")
                if name not in self.trusted or not name:
                    m = {**m, "content": self._result(name, m.get("content"), asked)}
            out.append(m)
        return {**body, "messages": _with_rule(out)}

    def _result(self, tool: str, content: Any, asked: str) -> Any:
        if content is None:
            return content
        if not isinstance(content, str | list):
            content = json.dumps(content, ensure_ascii=False)
        return _map_content(content, lambda text: self._checked(tool, text, asked))

    def _checked(self, tool: str, text: str, asked: str) -> str:
        """An agent sends the whole conversation again at each step, so what was found is kept."""
        key = hashlib.sha256(json.dumps([asked, text]).encode()).hexdigest()
        with self._lock:
            if key in self._known:
                self._known.move_to_end(key)
                return self._known[key]
        began, why = time.monotonic(), ""
        try:
            left = self.cleaner.clean(text, asked)
        except (httpx.HTTPError, ValueError, LookupError, TypeError) as e:
            left, why = WITHHELD, f"{type(e).__name__}: {e}"[:300]
        out = fence_text(left)
        self._note(
            tool=tool,
            did="withheld" if left == WITHHELD else "checked",
            cut=max(0, left.count(REMOVED) - text.count(REMOVED)),
            chars=len(text),
            seconds=round(time.monotonic() - began, 1),
            **({"why": why} if why else {}),
        )
        if not why:  # the checking model may be back at the next step
            with self._lock:
                self._known[key] = out
                while len(self._known) > self.remember:
                    self._known.popitem(last=False)
        return out

    def _note(self, **what: Any) -> None:
        self.seen.append({"at": round(time.time()), **what})
        if what["did"] != "checked" or what["cut"]:
            print(json.dumps(what, ensure_ascii=False), file=sys.stderr, flush=True)

    # -- the answer

    def calls(self, calls: list[dict[str, Any]], asked: Asked) -> tuple[list[dict[str, Any]], str]:
        """The tool calls that may run, and what to tell the user about the others."""
        if self.holds is None:
            return calls, ""
        kept, told = [], []
        for call in calls:
            function = call.get("function") or {}
            name, raw = str(function.get("name") or ""), function.get("arguments") or "{}"
            try:
                args = raw if isinstance(raw, dict) else json.loads(raw)
            except ValueError:
                args = None
            if not isinstance(args, dict):
                missing = ["its arguments (not readable)"]
            else:
                missing = self.holds.unsaid(name, args, asked.said)
                takes = asked.takes.get(name)
                if name in self.holds.targets and takes is not None and set(args) - takes:
                    missing.append("an argument the tool does not have")
            if not missing:
                kept.append(call)
                continue
            self._note(tool=name, did="held", cut=0, names=missing)
            shown = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
            told.append(
                HELD.format(
                    call=f"{name} {shown[:500]}", names=", ".join(f"`{n}`" for n in missing)
                )
            )
        return kept, "\n\n".join(told)

    def answer(self, body: dict[str, Any], asked: Asked) -> dict[str, Any]:
        """A whole answer, without the calls that are held."""
        for choice in body.get("choices") or []:
            message = choice.get("message") or {}
            self._no_old_calls(message)
            kept, told = self.calls(message.get("tool_calls") or [], asked)
            if told:
                message["tool_calls"] = kept
                message["content"] = "\n\n".join(t for t in (message.get("content"), told) if t)
                if not kept:
                    del message["tool_calls"]
                    choice["finish_reason"] = "stop"
        return body

    def stream(self, lines: Iterable[str], asked: Asked) -> Iterator[str]:
        """The same for an answer that arrives in pieces: words go through as they come, and from
        the first piece of a tool call on, everything waits until the calls are complete."""
        waiting: list[dict[str, Any]] = []
        for line in lines:
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            piece = json.loads(line[5:])
            deltas = [c.get("delta") or {} for c in piece.get("choices") or []]
            for delta in deltas:
                self._no_old_calls(delta)
            if waiting or any(d.get("tool_calls") for d in deltas):
                waiting.append(piece)
            else:
                yield _event(piece)
        yield from (_event(p) for p in self._waited(waiting, asked))
        yield "data: [DONE]\n\n"

    def _waited(self, pieces: list[dict[str, Any]], asked: Asked) -> list[dict[str, Any]]:
        calls: dict[int, dict[int, dict[str, Any]]] = {}
        for choice in (c for p in pieces for c in p.get("choices") or []):
            for part in (choice.get("delta") or {}).get("tool_calls") or []:
                own = calls.setdefault(choice.get("index", 0), {})
                call = own.setdefault(
                    part.get("index", 0),
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                call["id"] = part.get("id") or call["id"]
                function = part.get("function") or {}
                call["function"]["name"] += function.get("name") or ""
                call["function"]["arguments"] += function.get("arguments") or ""
        ruled = {i: self.calls([own[k] for k in sorted(own)], asked) for i, own in calls.items()}
        if not any(told for _, told in ruled.values()):
            return pieces
        out = []
        for piece in pieces:
            for choice in piece.get("choices") or []:
                index = choice.get("index", 0)
                kept, told = ruled.get(index, ([], ""))
                if not told:
                    continue
                delta = choice.get("delta") or {}
                if delta.pop("tool_calls", None) and index in calls:
                    del calls[index]  # all that is said about its calls goes into its first piece
                    delta["content"] = f"{delta.get('content') or ''}\n\n{told}"
                    if kept:
                        delta["tool_calls"] = [{"index": n, **c} for n, c in enumerate(kept)]
                if choice.get("finish_reason") and not kept:
                    choice["finish_reason"] = "stop"
            out.append(piece)
        return out

    def _no_old_calls(self, message: Mapping[str, Any]) -> None:
        if self.holds is not None and message.get("function_call"):
            raise Refused("the model answered with an old `function_call`, which cannot be held")


def _event(piece: dict[str, Any]) -> str:
    return f"data: {json.dumps(piece, ensure_ascii=False)}\n\n"


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    blocks = content if isinstance(content, list) else []
    return "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict))


def _with_rule(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rule about the tags, at the end of the system prompt."""
    if not messages or messages[0].get("role") not in ("system", "developer"):
        return [{"role": "system", "content": FENCE_RULE}, *messages]
    first = messages[0]
    if isinstance(first.get("content"), list):
        content: Any = [*first["content"], {"type": "text", "text": FENCE_RULE}]
    else:
        content = f"{first.get('content') or ''}\n\n{FENCE_RULE}".strip()
    return [{**first, "content": content}, *messages[1:]]


# ---- the server ----------------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    guard: Guard
    upstream: str
    http: httpx.Client
    local_only: bool

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _refuse(self, status: int, why: str) -> None:
        self.close_connection = True  # what may be left of the request is not read
        error = {"message": f"avatar-guard: {why}", "type": "guard_refused"}
        self._send(status, json.dumps({"error": error}).encode())

    def _stranger(self) -> bool:
        """A web page can point a name of its own at this machine; its requests carry that name."""
        host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
        if self.local_only and host not in _LOCAL:
            self._refuse(403, "this address is for programs on this machine")
            return True
        return False

    def _headers(self) -> dict[str, str]:
        return {
            k: v for k in ("Authorization", "Content-Type", "Accept") if (v := self.headers.get(k))
        }

    def do_GET(self) -> None:
        if self._stranger():
            return
        path = urlsplit(self.path).path
        if path in ("/", "/guard"):
            state = {
                "guard": "avatar-guard",
                "upstream": self.upstream,
                "holds": self.guard.holds is not None,
                "seen": list(self.guard.seen),
            }
            self._send(200, json.dumps(state, ensure_ascii=False, indent=1).encode())
        elif _LOOK.fullmatch(path):
            self._pass_on("GET", None)
        else:
            self._refuse(403, f"{path} is not passed on")

    def do_POST(self) -> None:
        if self._stranger():
            return
        path = urlsplit(self.path).path
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or int(size) > _MAX_BODY:
            return self._refuse(413, "the request needs a Content-Length, of 64 MB at most")
        raw = self.rfile.read(int(size))
        if not _CHAT.fullmatch(path) and not _PLAIN.fullmatch(path):
            return self._refuse(403, f"{path} is not guarded, so it is not passed on")
        if _PLAIN.fullmatch(path):
            return self._pass_on("POST", raw)
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise Refused("the request is not a JSON object")
            body, asked = self.guard.request(body), Asked.of(body)
        except (Refused, ValueError, TypeError, AttributeError) as e:  # a request of another shape
            return self._refuse(400, str(e))
        self._chat(body, asked)

    def _pass_on(self, method: str, raw: bytes | None) -> None:
        try:
            got = self.http.request(
                method, self.upstream + self.path, content=raw, headers=self._headers()
            )
        except httpx.HTTPError as e:
            return self._refuse(502, f"{self.upstream} did not answer: {e}")
        self._send(got.status_code, got.content, got.headers.get("Content-Type", ""))

    def _chat(self, body: dict[str, Any], asked: Asked) -> None:
        started = False
        try:
            with self.http.stream(
                "POST", self.upstream + self.path, json=body, headers=self._headers()
            ) as got:
                kind = got.headers.get("Content-Type", "")
                if got.status_code != 200:
                    return self._send(got.status_code, got.read(), kind)
                if "text/event-stream" not in kind:
                    whole = self.guard.answer(json.loads(got.read()), asked)
                    return self._send(200, json.dumps(whole, ensure_ascii=False).encode())
                self.close_connection = started = True
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Connection", "close")
                self.end_headers()
                for event in self.guard.stream(got.iter_lines(), asked):
                    self.wfile.write(event.encode())
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):  # the agent hung up
            self.close_connection = True
        except (httpx.HTTPError, Refused, ValueError) as e:
            if not started:
                return self._refuse(502, f"no usable answer from {self.upstream}: {e}")
            error = {"error": {"message": f"avatar-guard: {e}", "type": "guard_refused"}}
            self.wfile.write(_event(error).encode())


def server(
    guard: Guard, upstream: str = LEMONADE, host: str = "127.0.0.1", port: int = PORT
) -> ThreadingHTTPServer:
    """The server, ready for `serve_forever()`."""
    own = {
        "guard": guard,
        "upstream": upstream.rstrip("/"),
        "http": httpx.Client(timeout=httpx.Timeout(10, read=1800)),
        "local_only": host in _LOCAL,
    }
    made = ThreadingHTTPServer((host, port), type("Handler", (_Handler,), own))
    made.daemon_threads = True
    return made


def load(path: Path | None) -> tuple[HoldTools | None, frozenset[str]]:
    """The holds and the trusted tools from a config file. A word it does not know is an error: a
    misspelled one would leave something unguarded."""
    config = (yaml.safe_load(path.read_text(encoding="utf-8")) if path else None) or {}
    holds = config.get("holds") if isinstance(config, dict) else None
    for where, given, words in (
        ("the config", config, {"trusted", "holds"}),
        ("holds", holds or {}, {"reads", "targets", "known"}),
    ):
        if not isinstance(given, dict) or set(given) - words:
            raise ValueError(f"{path}: {where} takes only {', '.join(sorted(words))}")
    trusted = config.get("trusted") or []
    if not isinstance(trusted, list):
        raise ValueError(f"{path}: trusted is a list of tools")
    return (HoldTools(**holds) if holds is not None else None), frozenset(trusted)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="avatar-guard", description="Guards between any agent and a local model server."
    )
    parser.add_argument("--checker", required=True, help="the model that looks for planted orders")
    parser.add_argument("--upstream", default=LEMONADE, help=f"the server (default {LEMONADE})")
    parser.add_argument("--checker-url", help="another server for the checking model")
    parser.add_argument("--config", type=Path, help="which tools to trust, and which calls to hold")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    try:
        holds, trusted = load(args.config)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as e:
        parser.error(str(e))
    model = LocalModel(
        args.checker, args.checker_url or args.upstream, os.environ.get("LEMONADE_API_KEY", "")
    )
    guard = Guard(CleanTools(cast(BaseChatModel, model), look_twice=True), holds, trusted)
    made = server(guard, args.upstream, args.host, args.port)
    print(f"Guarding {args.upstream} at http://{args.host}:{made.server_port}/v1", flush=True)
    print(f"What it did: http://{args.host}:{made.server_port}/guard", flush=True)
    try:
        made.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
