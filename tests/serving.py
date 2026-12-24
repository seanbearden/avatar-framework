"""A service's real `serve()` on a free local port, spoken to as a client would (test_http_*.py)."""

from __future__ import annotations

import http.client
import socket
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from email.message import Message
from http.server import ThreadingHTTPServer
from typing import Any

import pytest
import websockets.sync.server
from google.oauth2 import id_token

# What a broken dependency says: a setting and a path, which no answer may repeat.
SECRET = "AVATAR_SECRET_SETTING=hunter2 at /srv/avatar/private.db"
LEAKS = ("Traceback", "hunter2", "AVATAR_", "/srv/", "/home/", 'File "', "RuntimeError")


@dataclass
class Reply:
    status: int
    headers: Message
    body: bytes


@dataclass
class Service:
    port: int
    errors: list[BaseException] = field(default_factory=list)  # what a handler let escape

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 10,
    ) -> Reply:
        """A `Content-Length` given in `headers` is sent as it is, true or not."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, path, body, headers or {})
            got = conn.getresponse()
            return Reply(got.status, got.headers, got.read())
        finally:
            conn.close()

    def raw(self, data: bytes) -> bytes:
        """Bytes `http.client` would not send; everything the service answers."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as sock:
            sock.sendall(data)
            return b"".join(iter(lambda: sock.recv(65536), b""))


@contextmanager
def serving(
    monkeypatch: pytest.MonkeyPatch, serve: Callable[..., None], *args: Any
) -> Iterator[Service]:
    """Run `serve(*args)` until the block ends. Only its address is changed: the handler is its
    own, on a `ThreadingHTTPServer` or (video) a `websockets` server."""
    made: list[Any] = []
    errors: list[BaseException] = []
    up = threading.Event()

    def started(server: Any) -> None:
        made.append(server)
        up.set()

    class Local(ThreadingHTTPServer):
        def __init__(self, _address: Any, handler: Any) -> None:
            super().__init__(("127.0.0.1", 0), handler)
            started(self)

        def serve_forever(self, poll_interval: float = 0.01) -> None:  # quick to shut down
            super().serve_forever(poll_interval)

        def handle_error(self, request: Any, client_address: Any) -> None:
            if (exc := sys.exc_info()[1]) is not None:
                errors.append(exc)

    real_ws = websockets.sync.server.serve

    def local_ws(handler: Any, _host: str, _port: int, **kwargs: Any) -> Any:
        server = real_ws(handler, "127.0.0.1", 0, **kwargs)
        started(server)
        return server

    module = sys.modules[serve.__module__]
    if hasattr(module, "ThreadingHTTPServer"):
        monkeypatch.setattr(module, "ThreadingHTTPServer", Local)
    monkeypatch.setattr(websockets.sync.server, "serve", local_ws)
    thread = threading.Thread(target=serve, args=args, daemon=True)
    thread.start()
    assert up.wait(10), "the service did not start"
    server = made[0]
    try:
        yield Service(server.socket.getsockname()[1], errors)
    finally:
        server.shutdown()
        if isinstance(server, ThreadingHTTPServer):
            server.server_close()
        thread.join(10)


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": " ".join(("Bearer", token))}


def break_bucket(monkeypatch: pytest.MonkeyPatch, blobs: Any) -> None:
    """Every call on `blobs` fails from here on, and says too much about why."""

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(SECRET)

    for name in ("get", "put", "delete", "list"):
        monkeypatch.setattr(blobs, name, fail, raising=False)


def assert_no_leak(reply: Reply) -> None:
    text = reply.body.decode("utf-8", "replace")
    assert not [word for word in LEAKS if word in text], text


def freeze(monkeypatch: pytest.MonkeyPatch, now: datetime, *modules: Any) -> None:
    """`datetime.now()` in each of `modules` answers `now`."""

    class Frozen(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Frozen:
            at = now.astimezone(tz) if tz else now.replace(tzinfo=None)
            return cls.fromisoformat(at.isoformat())

    for module in modules:
        monkeypatch.setattr(module, "datetime", Frozen)


def fake_google(monkeypatch: pytest.MonkeyPatch, audience: str) -> None:
    """Google's check of an ID token, without Google: "id:<email>" is good for `audience`,
    and anything else ("expired:<email>", a forgery) is refused as the library refuses it."""

    def verify(token: str, request: Any, audience: str | None = None) -> dict[str, Any]:
        kind, _, email = token.partition(":")
        if kind != "id" or audience != wanted:
            raise ValueError("Token expired or not ours")
        return {"email": email, "email_verified": True}

    wanted = audience
    monkeypatch.setattr(id_token, "verify_oauth2_token", verify)
