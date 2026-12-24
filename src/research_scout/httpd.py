"""What every web service here owes a stranger's request: an answer, whatever it holds.

`http.server` runs a handler bare: an exception closes the connection without a word, and a
`Content-Length` is whatever the caller wrote (-1 reads until the caller hangs up). `Handler`
closes both doors once, for chat_serve, mcp_serve, peers_serve, phone_serve and vision_ingest.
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


class Handler(BaseHTTPRequestHandler):
    _answered = False

    def parse_request(self) -> bool:
        """Refuses a length that is no plain number before any route can read the body."""
        self._answered = False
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
        try:
            super().handle_one_request()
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
