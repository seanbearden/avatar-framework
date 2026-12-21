"""Per-source quotas: one noisy outsider must not starve a lane (docs/abuse.md).

The global caps in caps.py bound what an attacker can make the avatar spend. They do not stop
one sender from taking all of it, so that the owner's own research, or every other agent, gets
nothing. Three tools for that, all free of I/O so they can be tested and so they run before
anything that costs money (a bucket read, a model call):

- `client_key`: who is calling, for counting. On Cloud Run the caller's address is the LAST
  entry of X-Forwarded-For; everything before it is whatever the caller typed, so counting by
  the first entry lets one caller be a new "sender" on every request. IPv6 hands every home a
  /64 and providers a /48, so addresses are counted by /48 there.
- `RateLimiter`: a sliding-window counter per key plus one for everyone, in memory. The public
  services run on one instance at most, so an in-memory count is the real count; a flood is
  turned away for the price of a little CPU instead of a bucket listing per request.
- `fair_share`: pick up to `limit` items, round robin across sources, at most `per_key` from
  any one, oldest first inside each. Used where outside links queue for paid triage and
  vetting.
"""

from __future__ import annotations

import hashlib
import ipaddress
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Hashable, Iterable
from typing import TypeVar

T = TypeVar("T")


def client_address(forwarded_for: str, peer: str) -> str:
    """The caller's address as the platform saw it: the right-most X-Forwarded-For entry."""
    parts = [p.strip() for p in (forwarded_for or "").split(",") if p.strip()]
    return parts[-1] if parts else (peer or "")


def network_of(address: str) -> str:
    """The unit one party controls cheaply: the address for IPv4, its /48 for IPv6."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address[:64]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/48", strict=False))
    return str(ip)


def client_key(forwarded_for: str, peer: str, salt: str) -> str:
    """A short hash of the caller's network: enough to count per sender, not to identify."""
    net = network_of(client_address(forwarded_for, peer))
    return hashlib.sha256(f"{salt}:{net}".encode()).hexdigest()[:12]


class RateLimiter:
    """At most `per_key` events per key and `total` events overall in any `window` seconds."""

    def __init__(
        self,
        *,
        per_key: int,
        total: int,
        window: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self.per_key, self.total, self.window = per_key, total, window
        self._clock, self._max_keys = clock, max_keys
        self._keys: dict[str, deque[float]] = defaultdict(deque)
        self._all: deque[float] = deque()
        self._lock = threading.Lock()
        self.refused = 0  # turned away since start, for the log line and tests

    def _trim(self, q: deque[float], now: float) -> None:
        while q and now - q[0] >= self.window:
            q.popleft()

    def allow(self, key: str) -> bool:
        with self._lock:
            now = self._clock()
            self._trim(self._all, now)
            q = self._keys[key]
            self._trim(q, now)
            if len(q) >= self.per_key or len(self._all) >= self.total:
                self.refused += 1
                return False
            q.append(now)
            self._all.append(now)
            if len(self._keys) > self._max_keys:  # a flood of new keys must not eat memory
                for k in [k for k, v in self._keys.items() if not v or now - v[-1] >= self.window]:
                    del self._keys[k]
            return True


class DayCounter:
    """Counts for today, kept in memory and seeded once from a slow source (a bucket listing).

    `seed(day)` returns how many events, and per key, the durable record already holds for
    that day; it is read once per day per process, not once per request."""

    def __init__(self, seed: Callable[[str], dict[str, int]]) -> None:
        self._seed = seed
        self._day = ""
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _roll(self, day: str) -> None:
        if day != self._day:
            self._counts = dict(self._seed(day))
            self._day = day

    def get(self, day: str, key: str | None = None) -> int:
        with self._lock:
            self._roll(day)
            if key is None:
                return sum(self._counts.values())
            return self._counts.get(key, 0)

    def add(self, day: str, key: str) -> None:
        with self._lock:
            self._roll(day)
            self._counts[key] = self._counts.get(key, 0) + 1


def fair_share(
    items: Iterable[T], key: Callable[[T], Hashable], limit: int, per_key: int
) -> list[T]:
    """Round robin across keys, in the order items arrive within each key."""
    if limit <= 0 or per_key <= 0:
        return []
    groups: dict[Hashable, list[T]] = {}
    for it in items:
        groups.setdefault(key(it), []).append(it)
    out: list[T] = []
    for rnd in range(per_key):
        for g in groups.values():
            if rnd < len(g):
                out.append(g[rnd])
                if len(out) >= limit:
                    return out
    return out


def log_quota(lane: str, rule: str, key: str = "") -> None:
    """One line Cloud Logging counts (infra/abuse.tf): a burst of these means someone is
    leaning on a limit. Never a body or an address, only the hashed key."""
    print(f"QUOTA_HIT lane={lane} rule={rule}" + (f" key={key}" if key else ""), flush=True)
