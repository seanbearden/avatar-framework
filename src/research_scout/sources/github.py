"""GitHub source: public repositories matching the interest model's queries, found four ways.

    new      created since the last run, with at least `github_min_stars` stars
    rising   created in the last `github_rising_days` days, pushed since the last run, with at
             least `github_rising_min_stars` stars
    popular  no search words at all: any young repository with very many stars, and any
             repository of any age under one of the listed GitHub topics that clears that
             topic's bar (`github_popular`)
    small    narrow searches with no bar on stars, for a subject whose good work is too young to
             have any (`github_small`): only ones with a README, which comes along

The first search alone brought almost nothing worth reading: a repository a day or two old is
usually a name, a one-line description and no README, and the best of a day's crop had one to
three stars. A tool worth trying is more often a few weeks old, has a README and has been
picked up by some people, and it only shows up in a search that looks further back than the
last run. A rising repository is reported once (the library knows it afterwards), unless its
description changes.

Both of those need one of a few phrases in the name, description or topics, so most of what is
popular on GitHub never came past. The popular scan reads by subject instead, as the arXiv
source does by category. The lists run to hundreds of names a day, nearly all the same as the
day before, so it leaves out what the library already has (`known`, set by pipeline.py) and
takes at most `per_run` of the rest. The lists take turns, so a field with ten repositories is
not behind one with six hundred, and each list gives its most stars per day of age first: what
is taking off now comes before what has been famous for years. A description is one line where a
paper has an abstract, so the start of each one's README comes along in `extra["readme"]` for
the first reader (judges/triage.py).

A known repository comes back when it takes off: at `again_factor` times the stars it had when it
was last read. It is marked in `extra["again"]`, which makes it count as changed, so triage and
the vetter read it afresh. The next return is measured from the stars it came back with.

Uses the public repository search API (10 searches a minute without credentials, 30 with the
avatar's token, which is sent when AVATAR_GITHUB_TOKEN is set: Cloud Run shares its outgoing
addresses, so the limit without one is shared with strangers). Stars are kept in `extra` as a
weak popularity signal; they are not evidence of merit, and a judge should treat them that way.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from itertools import zip_longest

import httpx

from ..details import readme_start
from ..errtext import error_text
from ..interests import GithubPopular, GithubSmall, InterestModel
from ..models import Item
from .base import BAD_ENTRY, register, skipped_note

API_URL = "https://api.github.com/search/repositories"
PAGE = 100  # the most one search page holds
MAX_PAGES = 10  # GitHub lists the first 1,000 results of a search and no more
# At least this long from one call of the popular scan to the next: under GitHub's 30 searches a
# minute with a token and 10 without one.
PAUSE_S = 2.2
PAUSE_NO_TOKEN_S = 6.5
MIN_AGE_DAYS = 7.0  # a repository a few hours old would otherwise beat everything on pace


def auth_headers() -> dict[str, str]:
    """The avatar's token for reading public GitHub data, when the job has one."""
    token = os.environ.get("AVATAR_GITHUB_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def parse_repos(
    payload: dict[str, object], found_by: str = "new", skipped: list[int] | None = None
) -> list[Item]:
    items: list[Item] = []
    raw = payload.get("items")
    if not isinstance(raw, list):
        raise ValueError("GitHub did not answer with search results")
    lost = 0
    for repo in raw:
        try:
            full_name = repo.get("full_name")
            created = repo.get("created_at")
            if not full_name or not created:
                continue
            owner = repo.get("owner") or {}
            items.append(
                Item(
                    id=f"github:{full_name}",
                    source="github",
                    title=full_name,
                    abstract=repo.get("description") or "",
                    authors=[owner.get("login", "")] if owner.get("login") else [],
                    categories=list(repo.get("topics") or []),
                    url=repo.get("html_url") or f"https://github.com/{full_name}",
                    published=datetime.fromisoformat(created.replace("Z", "+00:00")),
                    extra={
                        "stars": int(repo.get("stargazers_count") or 0),
                        "language": repo.get("language"),
                        "pushed_at": repo.get("pushed_at"),
                        "found_by": found_by,
                    },
                )
            )
        except BAD_ENTRY:  # a number where text was expected, say: that repository only
            lost += 1
    if lost and skipped is not None:
        skipped.append(lost)
    return items


def pace(item: Item, now: datetime) -> float:
    """Stars per day of a repository's life."""
    age = (now - item.published).total_seconds() / 86400
    return float(item.extra.get("stars") or 0) / max(age, MIN_AGE_DAYS)


@register
class GithubSource:
    name = "github"
    version = "2"

    def __init__(
        self,
        client: httpx.Client | None = None,
        per_query: int = 30,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self.per_query = per_query
        self._sleep = sleep
        # What the library already has, by id: stars when last read, and the `again` mark.
        self.known: dict[str, tuple[int | None, str]] = {}
        # A failed "rising" or "popular" search is reported here and what was found is still
        # returned (pipeline.py lists these as errors of the run).
        self.warnings: dict[str, str] = {}
        self.notes: dict[str, str] = {}  # read, but imperfectly; not a failure
        self._skipped: list[int] = []

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        extra = interests.github_popular or interests.github_small
        if not interests.github_queries and extra is None:
            return []
        since = since.astimezone(UTC)
        day = since.date().isoformat()
        searches = [("new", f"created:>={day}", interests.github_min_stars)]
        if interests.github_rising_days > 0:
            born = (since - timedelta(days=interests.github_rising_days)).date().isoformat()
            searches.append(
                (
                    "rising",
                    f"created:>={born} pushed:>={day} stars:>={interests.github_rising_min_stars}",
                    interests.github_rising_min_stars,
                )
            )
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0,
            headers={
                "User-Agent": "research-scout/0.1",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                **auth_headers(),
            },
        )
        found: dict[str, Item] = {}
        self.warnings, self.notes, self._skipped = {}, {}, []
        try:
            for found_by, window, min_stars in searches:
                for q in interests.github_queries:
                    try:
                        resp = http.get(
                            API_URL,
                            params={
                                "q": f"{q} {window}",
                                "sort": "stars",
                                "order": "desc",
                                "per_page": self.per_query,
                            },
                        )
                        resp.raise_for_status()
                        read = parse_repos(resp.json(), found_by, self._skipped)
                    except (httpx.HTTPError, ValueError) as exc:  # or an answer of no use
                        if found_by == "new":
                            raise
                        self.warnings[found_by] = error_text(exc, 200)
                        break
                    for item in read:
                        if found_by == "new" and item.published < since:
                            continue
                        if int(item.extra.get("stars") or 0) < min_stars:
                            continue
                        found.setdefault(item.id, item)
            if interests.github_popular is not None:
                for item in self._popular(http, since, interests.github_popular, found):
                    if start := readme_start(item.title, http):
                        item.extra["readme"] = start
                    found[item.id] = item
            if interests.github_small is not None:
                for item in self._small(http, since, interests.github_small, found):
                    found[item.id] = item
        finally:
            if own:
                http.close()
        for item in found.values():
            # Whichever search finds it next, a repository that came back keeps its mark, or
            # it would count as changed once more and be paid for once more.
            if mark := self.known.get(item.id, (None, ""))[1]:
                item.extra.setdefault("again", mark)
        if self._skipped:
            self.notes["repositories"] = skipped_note(self._skipped)
        return list(found.values())

    def _small(
        self, http: httpx.Client, since: datetime, small: GithubSmall, found: dict[str, Item]
    ) -> list[Item]:
        """Repositories of the narrow searches that the library does not have, with a README.
        The searches take turns, latest push first. They look back the whole `days` every time:
        what was not taken on one night is there on the next."""
        born = (since - timedelta(days=small.days)).date().isoformat()
        pause = PAUSE_S if auth_headers() else PAUSE_NO_TOKEN_S
        lists: list[list[Item]] = []
        try:
            for q in small.queries:
                self._sleep(pause)
                resp = http.get(
                    API_URL,
                    params={"q": f"{q} created:>={born}", "sort": "updated", "per_page": PAGE},
                )
                resp.raise_for_status()
                lists.append(parse_repos(resp.json(), "small", self._skipped))
        except (httpx.HTTPError, ValueError) as exc:  # what was read before it is still good
            self.warnings["small"] = error_text(exc, 200)
        new = {
            i.id: i
            for turn in zip_longest(*lists)
            for i in turn
            if i is not None and i.id not in self.known and i.id not in found
        }
        taken: list[Item] = []
        for item in list(new.values())[: small.per_run * 4]:  # some have no README
            if start := readme_start(item.title, http):
                item.extra["readme"] = start
                taken.append(item)
            if len(taken) == small.per_run:
                break
        return taken

    def _took_off(self, item: Item, popular: GithubPopular) -> bool:
        """Whether a repository the library has gained enough stars to be read again."""
        before = self.known[item.id][0]
        if not popular.again_factor or before is None:
            return False
        stars = int(item.extra.get("stars") or 0)
        return stars >= before * popular.again_factor and stars - before >= popular.min_stars

    def _popular(
        self, http: httpx.Client, since: datetime, popular: GithubPopular, found: dict[str, Item]
    ) -> list[Item]:
        """Popular repositories the library does not have, and the ones it has that took off."""
        day = since.date().isoformat()
        born = (since - timedelta(days=popular.days)).date().isoformat()
        searches = [(f"created:>={born}", popular.min_stars)]
        searches += [(f"topic:{topic}", stars) for topic, stars in popular.topics.items()]
        pause = PAUSE_S if auth_headers() else PAUSE_NO_TOKEN_S
        lists: list[dict[str, Item]] = [{} for _ in searches]
        back: dict[str, Item] = {}
        wait = pause
        try:
            for (what, min_stars), fresh in zip(searches, lists, strict=True):
                for page in range(1, MAX_PAGES + 1):
                    self._sleep(wait)
                    asked = time.monotonic()
                    resp = http.get(
                        API_URL,
                        params={
                            "q": f"{what} pushed:>={day} stars:>={min_stars}",
                            "sort": "stars",
                            "order": "desc",
                            "per_page": PAGE,
                            "page": page,
                        },
                    )
                    resp.raise_for_status()
                    wait = max(0.0, pause - (time.monotonic() - asked))
                    payload = resp.json()
                    for item in parse_repos(payload, "popular", self._skipped):
                        if item.id in self.known:
                            if self._took_off(item, popular):
                                item.extra["again"] = f"{item.extra['stars']} stars, {day}"
                                back.setdefault(item.id, item)
                            continue
                        if item.id in found:
                            continue
                        if int(item.extra.get("stars") or 0) >= min_stars:
                            fresh.setdefault(item.id, item)
                    if len(payload.get("items") or []) < PAGE:
                        break
        except (httpx.HTTPError, ValueError) as exc:
            # What was read before the failure is still good; the rest comes tomorrow.
            self.warnings["popular"] = error_text(exc, 200)
        ranked = [sorted(x.values(), key=lambda i: (-pace(i, since), i.id)) for x in [back, *lists]]
        turns = (i for turn in zip_longest(*ranked) for i in turn if i is not None)
        return list({i.id: i for i in turns}.values())[: popular.per_run]
