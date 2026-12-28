"""What every web service here owes a stranger's request: an answer, whatever it holds.

`http.server` runs a handler bare: an exception closes the connection without a word, and a
`Content-Length` is whatever the caller wrote (-1 reads until the caller hangs up). `Handler`
closes both doors once, for chat_serve, mcp_serve, peers_serve, phone_serve and vision_ingest.

It also keeps a caller's own mistake out of the 5xx answers. `http.server` says 501 to a method it
does not know and nothing at all to a body that never comes (Cloud Run then says 503 or 504), and
the undo job takes back a Deploy when a service mostly answers 5xx (docs/undo.md). So five requests to
a quiet service, from any scanner, could have taken one back.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import traceback
from http.server import BaseHTTPRequestHandler
from typing import Any

BROKEN = b'{"ok": false}'
CALLERS_FAULT = {501: 405, 505: 400}  # what http.server calls our fault, and what it is


class Handler(BaseHTTPRequestHandler):
    timeout = 30.0  # seconds without a byte from the caller, or without one taken, until we let go
    _asked = False
    _answered = False

    def parse_request(self) -> bool:
        """Refuses a length that is no plain number before any route can read the body."""
        self._asked, self._answered = True, False
        if not super().parse_request():
            return False
        lengths = self.headers.get_all("Content-Length") or []
        # At most 12 digits: int() itself raises on a number of thousands of them.
        if len(set(lengths)) > 1 or not all(re.fullmatch(r"[0-9]{1,12}", n) for n in lengths):
            self.close_connection = True
            self._refuse(400)
            return False
        return True

    def handle_one_request(self) -> None:
        self._asked = False
        try:
            super().handle_one_request()
            if self._asked and not self._answered:
                # A time-out, which http.server passes over in silence: the caller's own, or that
                # of something a route was waiting for.
                self.close_connection = True
                slow = getattr(getattr(self.rfile, "raw", None), "_timeout_occurred", False)
                self._refuse(408 if slow else 500)
        except ConnectionError:  # the caller hung up; there is nobody to answer
            self.close_connection = True
        except Exception:  # noqa: BLE001 - the caller gets a 500, the log gets the reason
            self.close_connection = True
            traceback.print_exc()
            if not self._answered:
                try:
                    self._refuse(500)
                except OSError:
                    pass

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        super().send_error(CALLERS_FAULT.get(code, code), message, explain)

    def send_response_only(self, code: int, message: str | None = None) -> None:
        self._answered = True
        super().send_response_only(code, message)

    def _refuse(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(BROKEN)))
        self.end_headers()
        self.wfile.write(BROKEN)


def loads(body: bytes) -> Any:
    """`json.loads`, with a body nested too deep to read refused like any other bad JSON."""
    try:
        return json.loads(body)
    except RecursionError:
        raise ValueError("nested too deep") from None


def same(given: str, want: str) -> bool:
    """Whether a caller's secret is ours, in constant time. `compare_digest` takes text only
    when it is ASCII, and a header or an address can hold any byte."""
    return hmac.compare_digest(given.encode("utf-8", "replace"), want.encode())


def own_url(host: str) -> str | None:
    """`https://<host>` when the Host header names this very service, else None.

    The address goes into the owner's Approve link and is the audience a Google ID token must be
    for, so a caller may not choose it. Cloud Run gives a service two addresses, both starting
    with its name (K_SERVICE, which it sets itself), and the deploy can only know one of them.
    Off Cloud Run, only this machine counts."""
    host = host.strip().lower()
    service = os.environ.get("K_SERVICE", "")
    if service:
        # <name>-<project number>.<region>.run.app or <name>-<hash>-<region code>.a.run.app
        ours = rf"{re.escape(service)}-(?:[0-9]+\.[a-z0-9-]+|[a-z0-9]+-[a-z0-9]+\.a)\.run\.app"
    else:
        ours = r"(?:localhost|127\.0\.0\.1)(?::[0-9]+)?"
    return f"https://{host}" if re.fullmatch(ours, host) else None
