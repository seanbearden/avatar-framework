"""Opening a URL a stranger chose, safely: https on port 443, and only if every address its
host resolves to is public. Shared by the peers lane (agent cards, messages) and the vetter
(pages other agents link to), so both follow one rule."""

from __future__ import annotations

import ipaddress
import socket
import threading
from collections.abc import Callable
from typing import TypeVar
from urllib.parse import urlparse

import httpx

Resolver = Callable[[str], list[str]]


def resolve(host: str) -> list[str]:
    return sorted({str(a[4][0]) for a in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)})


class UnsafeAddress(ValueError):
    pass


def check_url(url: str, resolver: Resolver = resolve) -> None:
    """Raise UnsafeAddress unless `url` is https on the default port and its host resolves only
    to public addresses."""
    u = urlparse(url)
    if u.scheme != "https" or not u.hostname or u.username or u.password:
        raise UnsafeAddress(f"not a plain https URL: {url[:100]}")
    if u.port not in (None, 443):
        raise UnsafeAddress("only port 443")
    try:
        addrs = resolver(u.hostname)
    except OSError as exc:
        raise UnsafeAddress(f"cannot resolve {u.hostname}") from exc
    if not addrs:
        raise UnsafeAddress(f"cannot resolve {u.hostname}")
    for a in addrs:
        if not ipaddress.ip_address(a).is_global:
            raise UnsafeAddress(f"{u.hostname} resolves to a non-public address")


T = TypeVar("T")

# One layer of these grows a network read of 64 KB to 66 MB at most. A second layer, or another
# coding, can turn a few bytes into gigabytes.
_CODINGS = ("", "identity", "gzip", "deflate")
ACCEPT_ENCODING = {"Accept-Encoding": "gzip, deflate"}


def read_up_to(resp: httpx.Response, limit: int) -> bytes:
    """At most `limit` bytes of a streamed answer; the rest is never downloaded or unpacked."""
    coding = resp.headers.get("content-encoding", "").strip().lower()
    if coding not in _CODINGS:
        raise httpx.DecodingError(f"unexpected content coding {coding[:40]!r}")
    body = b""
    for chunk in resp.iter_bytes():
        body += chunk
        if len(body) >= limit:
            break
    return body[:limit]


def within(seconds: float, work: Callable[[], T]) -> T:
    """`work()`, given up on after `seconds` in all. A timeout in httpx is per read, so a server
    that sends a byte now and then could otherwise hold a job for hours."""
    done: list[T] = []
    failed: list[BaseException] = []

    def run() -> None:
        try:
            done.append(work())
        except BaseException as exc:  # noqa: BLE001 - raised again below, in the caller's thread
            failed.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if failed:
        raise failed[0]
    if not done:
        raise httpx.ReadTimeout(f"no complete answer in {seconds:g} seconds")
    return done[0]
