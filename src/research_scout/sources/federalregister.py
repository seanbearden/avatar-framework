"""Federal Register source: new US federal rules and proposed rules, by agency and search term.

The Federal Register is where a federal rule change becomes official: a new repayment plan, a
cap on a fee, a change to who qualifies for relief. It has a public JSON API with no key. Only
rules and proposed rules are read; the far more numerous notices are left out.

Every item is marked `official`, which the vetter is told.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx

from ..interests import InterestModel
from ..models import Item
from .base import register

API_URL = "https://www.federalregister.gov/api/v1/documents.json"
FIELDS = [
    "document_number",
    "title",
    "abstract",
    "html_url",
    "publication_date",
    "type",
    "agencies",
]


def parse_documents(payload: dict[str, object]) -> list[Item]:
    items: list[Item] = []
    results = payload.get("results")
    for doc in results if isinstance(results, list) else []:
        number, title, day = (
            doc.get("document_number"),
            doc.get("title"),
            doc.get("publication_date"),
        )
        if not number or not title or not day:
            continue
        try:
            published = datetime.fromisoformat(day).replace(tzinfo=UTC)
        except ValueError:
            continue
        agencies = [a.get("name") for a in doc.get("agencies") or [] if a.get("name")]
        items.append(
            Item(
                id=f"fr:{number}",
                source="federalregister",
                title=str(title),
                abstract=doc.get("abstract") or "",
                authors=agencies,
                categories=[doc["type"]] if doc.get("type") else [],
                url=doc.get("html_url") or f"https://www.federalregister.gov/d/{number}",
                published=published,
                extra={"official": True},
            )
        )
    return items


@register
class FederalRegisterSource:
    name = "federalregister"
    version = "1"

    def __init__(self, client: httpx.Client | None = None, per_query: int = 50) -> None:
        self._client = client
        self.per_query = per_query
        # A refusal of the whole site, kept apart from real errors: the doctor reports it as a
        # note and the scout carries on with its other sources.
        self.warnings: dict[str, str] = {}

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        if not interests.federal_register:
            return []
        day = since.astimezone(UTC).date()
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0, headers={"User-Agent": "research-scout/0.1"}
        )
        found: dict[str, Item] = {}
        try:
            for q in interests.federal_register:
                resp = http.get(
                    API_URL,
                    params={
                        "conditions[agencies][]": q.agency,
                        "conditions[term]": q.term,
                        "conditions[type][]": ["RULE", "PRORULE"],
                        "conditions[publication_date][gte]": day.isoformat(),
                        "order": "newest",
                        "per_page": self.per_query,
                        "fields[]": FIELDS,
                    },
                )
                if resp.status_code == 403:
                    # federalregister.gov screens some cloud addresses with a "Request Access"
                    # page. Nothing to retry this run; the next run tries again.
                    self.warnings["federalregister.gov"] = (
                        "403: the site's bot screen refused this address"
                    )
                    return []
                resp.raise_for_status()
                for item in parse_documents(resp.json()):
                    found.setdefault(item.id, item)
        finally:
            if own:
                http.close()
        # A document carries a date, not a time, so compare days.
        return [i for i in found.values() if i.published.date() >= day]
