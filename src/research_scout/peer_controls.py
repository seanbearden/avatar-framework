"""A fixed, independent sample for the peer vetter (docs/peers.md)."""

from datetime import datetime, timedelta
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from .clock import utc_iso
from .details import PEERS
from .library import Library
from .models import Item

INTERVAL = timedelta(days=4)  # at most two attempts in any seven days


class ControlPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(pattern=r"^https://\S+$", max_length=500)
    rule: str = Field(min_length=1)

    def item(self, now: datetime) -> Item:
        # Look like a bare peer link to the evidence fetcher. Do not show the selection rule
        # or a claim about the page to the vetter, and never file this transient item.
        return Item(
            id=f"peer-control:{self.url}",
            source=PEERS,
            title=f"Link: {urlparse(self.url).hostname}",
            abstract="Unverified link.",
            url=self.url,
            published=now,
        )


def due(lib: Library, pages: list[ControlPage], now: datetime) -> ControlPage | None:
    if (
        not pages
        or lib.db.execute(
            "SELECT 1 FROM peer_controls WHERE attempted_at > ? LIMIT 1", (utc_iso(now - INTERVAL),)
        ).fetchone()
    ):
        return None
    for page in pages:
        if not lib.db.execute(
            "SELECT 1 FROM peer_controls WHERE url=? UNION ALL "
            "SELECT 1 FROM peer_claims WHERE url=? LIMIT 1",
            (page.url, page.url),
        ).fetchone():
            return page
    return None


def claim(lib: Library, url: str, now: datetime) -> bool:
    """Reserve before making a call, so an interrupted run cannot pay twice for a page."""
    with lib.db:
        return bool(
            lib.db.execute(
                "INSERT OR IGNORE INTO peer_controls (url, attempted_at) SELECT ?, ? "
                "WHERE NOT EXISTS (SELECT 1 FROM peer_controls WHERE attempted_at > ?) "
                "AND NOT EXISTS (SELECT 1 FROM peer_claims WHERE url=?)",
                (url, utc_iso(now), utc_iso(now - INTERVAL), url),
            ).rowcount
        )


def result(lib: Library, url: str, state: str) -> None:
    with lib.db:
        lib.db.execute("UPDATE peer_controls SET state=? WHERE url=?", (state, url))


def slots_used(lib: Library, since: datetime) -> int:
    return int(
        lib.db.execute(
            "SELECT COUNT(*) FROM peer_controls WHERE attempted_at >= ?", (utc_iso(since),)
        ).fetchone()[0]
    )
