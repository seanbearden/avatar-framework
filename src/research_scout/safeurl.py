"""Opening a URL a stranger chose, safely: https on port 443, and only if every address its
host resolves to is public. Shared by the peers lane (agent cards, messages) and the vetter
(pages other agents link to), so both follow one rule."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import urlparse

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
