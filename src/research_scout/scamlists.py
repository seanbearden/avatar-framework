"""Is this name or web address on a regulator's warning list? (docs/scamlists.md)

Financial regulators in many countries publish warnings about firms and websites. Those that
belong to IOSCO, their international organisation, send them to one public list, I-SCAN. Once a
day the threat watch copies that list to the private chat bucket (`refresh`), and /scam looks a
name or an address up in the copy (`command`). The lookup is made here, so what the owner asks about
is never sent to anyone, and no model is involved.

- **No match is not a clean bill.** Every answer without a warning says so.
- **A warning can name an honest firm.** An imitator uses its name, so a match on a name says
  whom the warning is about, and a merely similar name is kept apart from a listed one.
- **Listed addresses are written so that they cannot be tapped** (`example[.]com`).
- The names in the list were chosen by the people warned about. They are shown to the owner, cut
  short, and stay out of the history the chat model reads (`chat._MARKED`).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx

from .blobs import Blobs

OBJECT = "scams/iscan.jsonl.gz"
PAGE = "https://www.iosco.org/i-scan/"
EXPORT = (
    f"{PAGE}?export-to-csv&ValidationDateStart=&NCA_ID=&CATEGORYID=&ID=&PRODUCTID="
    "&SUBSECTION=main&ValidationDateEnd=&Keywords=&PAGE=1"
)
USER_AGENT = "avatar-threat-watch/0.1"
COLUMNS = {"nca_name", "commercial_name", "url", "validation_date"}
MIN_ROWS = 5000  # the list had about 48,800 in December 2026
KEEP_SHARE = 0.8  # a new copy with fewer rows than this share of the last is not believed
STALE_DAYS = 3
NAME_CHARS = 80
SHOWN, SHOWN_SIMILAR = 6, 5
MIN_SIMILAR = 5  # letters: shorter names are like too many others

IMITATOR, NO_PERMISSION, OTHER = "imitator", "no permission", "other"
_SAYS = {
    IMITATOR: "it imitates a licensed firm",
    NO_PERMISSION: "it offers financial services without permission",
    OTHER: "a warning of another kind",
}
_CATEGORIES = {
    "Registered/Licensed entity impersonators": IMITATOR,
    "Unregistered/Unlicensed entity offering financial products or services": NO_PERMISSION,
}
# Sites where anyone can put a page: a warning about one page says nothing about the rest.
SHARED = (
    "apple.com", "blogspot.com", "discord.com", "discord.gg", "facebook.com", "github.io",
    "google.com", "instagram.com", "linkedin.com", "linktr.ee", "medium.com", "netlify.app",
    "pages.dev", "reddit.com", "t.me", "telegram.me", "telegram.org", "tiktok.com",
    "twitter.com", "vercel.app", "wa.me", "web.app", "webflow.io", "weebly.com", "whatsapp.com",
    "wixsite.com", "wordpress.com", "x.com", "youtube.com",
)  # fmt: skip
# Legal forms only. "Capital" or "Group" is part of who a firm is, and stays.
_FORMS = frozenset(
    "ltd limited llc llp lp inc incorporated corp corporation co company plc sa sas sarl srl spa "
    "ou ag gmbh bv nv ab as asa aps pte pty sl kft sro doo ood eood pvt bhd".split()
)
_LOOKALIKES = str.maketrans("аеорсухіѕјԁ01358", "aeopcyxisjdolesb")
_HOST = re.compile(r"(?=.{4,253}$)(?:[\w](?:[\w-]{0,61}[\w])?\.)+[^\W\d_][\w-]{1,62}")


@dataclass(frozen=True)
class Warning_:
    names: tuple[str, ...]
    addresses: tuple[str, ...]  # hosts; on a SHARED site, with the page
    authority: str
    country: str
    kind: str
    day: str  # YYYY-MM-DD, or ""
    url: str  # the regulator's own page, or ""
    phrases: tuple[str, ...]  # the names as they are compared, made once with the copy


# ---- names and addresses -------------------------------------------------------------------


def _clean(text: str, limit: int = NAME_CHARS) -> str:
    """One line, without control or direction characters."""
    kept = "".join(c if unicodedata.category(c)[0] != "C" else " " for c in text)
    kept = " ".join(kept.split())
    return kept if len(kept) <= limit else kept[: limit - 1].rstrip() + "…"


def address(text: str) -> str:
    """The host in a web or mail address, without "www." and, on a SHARED site, with the page.
    "" when it is not an address."""
    word = text.strip().strip(".,;:!?\"'()[]<>").lower()
    if not word or any(c.isspace() for c in word):
        return ""
    word = re.sub(r"^[a-z]{0,6}:/{1,2}", "", word)
    host, slash, rest = word.partition("/")
    host = re.split(r"[?#]", host)[0].rsplit("@", 1)[-1]
    host = re.sub(r":\d{1,5}$", "", host).strip(".").removeprefix("www.")
    if not _HOST.fullmatch(host):
        return ""
    if not host.isascii():
        try:
            host = host.encode("idna").decode()
        except UnicodeError:
            return ""
    page = re.split(r"[?#]", rest)[0].strip("/") if slash else ""
    return f"{host}/{page}" if page and _shared(host) else host


def _under(host: str, parents: Iterable[str]) -> bool:
    return any(host == p or host.endswith("." + p) for p in parents)


def _shared(host: str) -> bool:
    return _under(host, SHARED)


def _words(name: str) -> list[str]:
    text = unicodedata.normalize(
        "NFKD", re.sub(r"\((?:clone?|new|updated)[^)]*\)", " ", name, flags=re.I)
    )
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = re.sub(r"\b(?:[a-z]\.){2,}", lambda m: m.group().replace(".", ""), text)  # "s.r.l."
    words = re.findall(r"[^\W_]+", text)
    return [w for w in words if w not in _FORMS] or words


def _label(host: str) -> str:
    """The part of a host someone chose: "etoro" in etoro.com, app.etoro.com and etoro.co.uk."""
    parts = host.split("/")[0].split(".")
    end = -2 if len(parts) > 2 and len(parts[-2]) <= 3 and len(parts[-1]) == 2 else -1
    label = parts[:end][-1]
    if label.startswith("xn--"):
        try:
            label = label.encode().decode("idna")
        except UnicodeError:
            pass
    return label.replace("-", "").translate(_LOOKALIKES)


def _near(a: str, b: str) -> bool:
    """Whether one can be typed for the other: 1 changed letter, or 2 in 9 letters or more."""
    most = 2 if min(len(a), len(b)) >= 9 else 1
    if abs(len(a) - len(b)) > most or len(set(a) ^ set(b)) > 2 * most:
        return False
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (x != y)))
        if min(row) > most:
            return False
    return row[-1] <= most


# ---- the daily copy --------------------------------------------------------------------------


def parse(text: Iterable[str]) -> Iterator[Warning_]:
    """The warnings in I-SCAN's CSV export."""
    rows = csv.DictReader(text)
    if missing := COLUMNS - set(rows.fieldnames or []):
        raise ValueError(f"not the I-SCAN list: no column {', '.join(sorted(missing))}")

    def many(value: str | None, apart: str = r"\|") -> list[str]:
        return [p for p in re.split(apart, value or "") if p.strip()]

    for r in rows:
        names = [r["commercial_name"] or ""]
        names += many(r.get("other_commercial_names")) + many(r.get("corporate_names"))
        given = many(r["url"], r"[|,;\s]+") + many(r.get("other_urls"), r"[|,;\s]+")
        found = [address(a) for a in given]
        # Only when the full address is missing: of a page on a shared site these name the site.
        if not any(found):
            found = [address(r.get("fqdn") or ""), address(r.get("domain_name") or "")]
        kinds = {_CATEGORIES.get(c.strip()) for c in many(r.get("categories_detailed"))}
        names = [n for n in map(_clean, names) if n]
        yield Warning_(
            tuple(dict.fromkeys(names)),
            tuple(dict.fromkeys(a for a in found if a)),
            _clean(r["nca_name"] or ""),
            _clean(r.get("nca_jurisdiction") or ""),
            next((k for k in (IMITATOR, NO_PERMISSION) if k in kinds), OTHER),
            (r["validation_date"] or "").strip()[:10],
            (r.get("nca_url") or "").strip(),
            tuple(dict.fromkeys(" ".join(_words(n)) for n in names)),
        )


def _head(raw: bytes) -> dict[str, Any]:
    with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as f:
        head = json.loads(f.readline())
    return head if isinstance(head, dict) else {}


def refresh(blobs: Blobs, client: httpx.Client, now: datetime) -> int:
    """Copy the list. Raises, and keeps the last copy, when what came is not a full list."""
    r = client.get(EXPORT, headers={"user-agent": USER_AGENT}, timeout=180)
    r.raise_for_status()
    # utf-8-sig: the export starts with a byte order mark. newline="": a field can hold one.
    text = io.TextIOWrapper(io.BytesIO(r.content), "utf-8-sig", errors="replace", newline="")
    out, count, newest = io.BytesIO(), 0, ""
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for w in parse(text):
            count += 1
            newest = max(newest, w.day)
            f.write(json.dumps([*vars(w).values()], ensure_ascii=False) + "\n")
    try:
        before = int(_head(blobs.get(OBJECT) or b"").get("rows") or 0)
    except (OSError, EOFError, ValueError):  # no copy yet, or one that cannot be read
        before = 0
    if count < max(MIN_ROWS, before * KEEP_SHARE):
        raise RuntimeError(f"I-SCAN's list came with {count} warnings, after {before}")
    head = {"copied": now.astimezone(UTC).isoformat(), "rows": count, "newest": newest}
    # Two gzip members read as one file, so the count can go first without a second pass.
    blobs.put(OBJECT, gzip.compress((json.dumps(head) + "\n").encode()) + out.getvalue())
    return count


def read(raw: bytes) -> tuple[dict[str, Any], Iterator[Warning_]]:
    """The copy's own facts, and its warnings one at a time: the whole list is never in memory."""

    def warnings() -> Iterator[Warning_]:
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as f:
            next(f)
            for line in f:
                names, addresses, *rest, phrases = json.loads(line)
                authority, country, kind, day, url = rest
                yield Warning_(
                    tuple(names),
                    tuple(addresses),
                    authority,
                    country,
                    kind,
                    day,
                    url,
                    tuple(phrases),
                )

    return _head(raw), warnings()


# ---- the lookup ------------------------------------------------------------------------------


@dataclass
class Found:
    listed: list[Warning_]
    similar: list[Warning_]
    pages: int = 0  # warnings about pages on the shared site he asked about


def look_up(warnings: Iterable[Warning_], asked: str) -> Found:
    where = address(asked)
    words = _words(asked)
    name = "".join(words)
    host = where.split("/")[0]
    shared = bool(host) and _shared(host)
    label = _label(host) if host and not shared else ""
    # What a listed name or address is compared with, when neither is the one he asked about.
    like = label or ("" if where else name)
    like = like if len(like) >= MIN_SIMILAR else ""
    phrase = "" if where or len(name) < MIN_SIMILAR else f" {' '.join(words)} "
    found = Found([], [])
    for w in warnings:
        if where and any(_same_place(where, a) for a in w.addresses):
            found.listed.append(w)
            continue
        if where == host and shared and any(_under(a.split("/")[0], [host]) for a in w.addresses):
            found.pages += 1
            continue
        keys = [p.replace(" ", "") for p in w.phrases]
        if name and name in keys:
            found.listed.append(w)
        elif (
            (phrase and any(phrase in f" {p} " for p in w.phrases))
            or (like and any(_near(like, k) for k in keys))
            or (like and any(_like(like, a) for a in w.addresses))
        ):
            found.similar.append(w)
    for some in (found.listed, found.similar):
        some.sort(key=lambda w: w.day, reverse=True)
    return found


def _same_place(asked: str, listed: str) -> bool:
    """The same address, or one inside the other: app.example.com and example.com."""
    if "/" in asked or "/" in listed:  # a page on a shared site
        if "/" not in asked or "/" not in listed:
            return False
        return asked == listed or asked.startswith(listed + "/") or listed.startswith(asked + "/")
    if _shared(asked) or _shared(listed):
        return asked == listed and asked not in SHARED
    return _under(asked, [listed]) or _under(listed, [asked])


def _like(like: str, listed: str) -> bool:
    if _shared(listed.split("/")[0]):
        return False
    return _near(like, _label(listed)) or like in listed.split(".")[0].split("-")


# ---- the answer ------------------------------------------------------------------------------


def _untappable(text: str) -> str:
    return re.sub(r"(?<=\w)\.(?=\w)", "[.]", text)


def _day(iso: str) -> str:
    try:
        d = date.fromisoformat(iso[:10])
    except ValueError:
        return "no date"
    return f"{d:%b} {d.day}, {d.year}"


def _link(w: Warning_) -> str:
    """The regulator's page, unless what is in its place is a site the warning is about."""
    try:
        parts = urlsplit(w.url)
        host = (parts.hostname or "").removeprefix("www.")
    except ValueError:
        return PAGE
    if parts.scheme not in ("http", "https") or not host or any(c.isspace() for c in w.url):
        return PAGE
    return PAGE if any(_same_place(host, a) for a in w.addresses) else w.url


def _line(w: Warning_) -> str:
    known = [*w.names[:2], *(a for a in w.addresses[:2] if a not in w.names)]
    who = f"{w.authority} ({w.country})" if w.country else w.authority
    return (
        f"• {who}, {_day(w.day)}: {_SAYS[w.kind]}. "
        f"Listed as {_untappable(', '.join(known)) or 'no name'}.\n{_link(w)}"
    )


def _lines(some: list[Warning_], most: int) -> list[str]:
    more = len(some) - most
    return [_line(w) for w in some[:most]] + ([f"And {more} more."] if more > 0 else [])


HOW = "Send /scam and a firm's name or a web address. Example: /scam example.com"
NOT_YET = "I don't have the regulators' warning lists yet. I copy them once a day."


def command(blobs: Blobs, asked: str, now: datetime) -> str:
    """/scam <name or web address>: every regulator's warning about it in the last copy."""
    asked = _clean(asked, 200)
    if not address(asked) and len("".join(_words(asked))) < 2:
        return HOW
    raw = blobs.get(OBJECT)
    if raw is None:
        return NOT_YET
    head, warnings = read(raw)
    found = look_up(warnings, asked)
    what = _untappable(_clean(asked))
    lines: list[str] = []
    if n := len(found.listed):
        lines.append(f"Yes, {n} regulator warning{'s name' if n > 1 else ' names'} {what}:")
        lines += _lines(found.listed, SHOWN)
        if not address(asked):
            lines.append(
                "This is a match on the name only. Another firm can have the same name, and an "
                "imitator uses a real firm's name, so compare the web address."
            )
    else:
        lines.append(
            f"No regulator warning names {what}. That does not make it safe: a scam nobody has "
            "reported yet looks the same here."
        )
    if found.pages:
        lines.append(
            f"{what} is a site where anyone can put a page. Warnings about pages on it: {found.pages:,}. "
            "Send me the full address of the page."
        )
    if found.similar:
        lines.append("Similar, but not the same. The one you asked about may be the real one:")
        lines += _lines(found.similar, SHOWN_SIMILAR)
    copied = datetime.fromisoformat(head["copied"])
    age = (now - copied).days
    lines.append(
        f"Source: IOSCO I-SCAN, {head['rows']:,} warnings that regulators sent in, the newest "
        f"from {_day(str(head['newest']))}. Not every regulator sends all of its warnings."
        + (f" My copy is {age} days old." if age >= STALE_DAYS else "")
    )
    return "\n".join(lines)


# "is example.com a scam?" in plain words, only with a web address in it: "is this a scam?" is
# a question for the model.
ASK_RX = re.compile(
    r"^(?:(?:hey|hi|please|can you|could you)[\s,]+)*"
    r"(?:(?:is|check (?:if|whether))\s+(?P<a>\S+\.\S+)\s+(?:is\s+)?(?:a\s+|an?\s+known\s+)?"
    r"(?:scam|fraud|legit|legitimate|safe|real)(?: site| website)?"
    r"|(?:any|are there(?: any)?)\s+(?:regulator |scam )?warnings? (?:about|on|for)\s+(?P<b>\S+\.\S+?))"
    r"[\s?.!]*$",
    re.I,
)


def asked_in_words(text: str) -> str:
    """The address in a plain question of whether it is a scam, or ""."""
    m = ASK_RX.match(text)
    where = (m["a"] or m["b"]) if m else ""
    return where if address(where) else ""
