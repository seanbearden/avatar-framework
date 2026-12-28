"""Find anything private in text or in a tree. Blunt on purpose: a false alarm leaves a file out
of the public copy; a miss publishes it.

A finding names the rule, the file and the line, never the text that matched, so reports and CI
logs can be read by anyone with access to the private repository without repeating the secret.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Shapes of secrets and personal data. Each is checked on every line of every file.
BUILTIN_RULES: tuple[tuple[str, str], ...] = (
    ("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
    ("phone", r"(?<![\w.])(?:\+?1[\s.-]?)?\(?[2-9]\d{2}\)?[\s.-]\d{3}[\s.-]\d{4}(?![\w.])"),
    ("github-token", r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    ("anthropic-key", r"\bsk-ant-[A-Za-z0-9_-]{10,}"),
    ("api-key", r"\bsk-(?:or-|proj-)?[A-Za-z0-9_-]{20,}"),
    ("aws-key", r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    ("google-key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("slack-token", r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    ("private-key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----|AGE-SECRET-KEY-1[0-9A-Z]{20,}"),
    ("telegram-token", r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b"),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ("coordinates", r"-?\b\d{1,2}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}\b"),
    ("coordinates", r"(?i)\blat(?:itude)?\b\W{1,4}-?\d{1,2}\.\d{2,}"),
    ("phone", r"(?<![\w+.])\+[1-9]\d{0,2}[\s.-]?(?:\(?\d{1,4}\)?[\s.-]?){2,4}\d{3,4}(?!\w)"),
    ("id-number", r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])"),
    ("card-number", r"(?<![\w-])(?:\d{4}[ -]){3}\d{4}(?![\w-])"),
    ("birth-date", r"(?i)\b(?:born|birthday|birth ?date|date of birth|dob)\b.{0,15}\b\d{4}\b"),
    (
        "street-address",
        r"\b\d{1,5} (?:[NSEW]\.? )?(?:[A-Z][a-z]+ ){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr"
        r"|Lane|Ln|Boulevard|Blvd|Court|Ct|Way|Place|Pl|Terrace|Circle)\b",
    ),
    (
        "zip-code",
        r"\b(?:A[KLRZ]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|N[CDEHJMVY]|O[HKR]|PA"
        r"|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY]) \d{5}(?:-\d{4})?\b",
    ),
    (
        "ip-address",
        r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\w.])",
    ),
    ("mac-address", r"(?i)(?<![\w:-])(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}(?![\w:-])"),
    ("home-folder", r"(?:/Users/|/home/|\\Users\\)[A-Za-z][\w.-]*"),
    ("claude-link", r"claude\.ai/(?:artifact|code|chat|project|share|public)s?/[\w/-]{6,}"),
    ("claude-link", r"\b(?:cmsg|session|chan|conv)_[A-Za-z0-9]{16,}"),
    ("cloud-account", r"\barn:aws[\w-]*:[\w-]*:[\w-]*:\d{12}\b|\bprojects/\d{9,13}\b"),
    ("cloud-account", r"-\d{9,13}\.[a-z0-9-]+\.run\.app\b"),
    ("api-key", r"\bhf_[A-Za-z0-9]{30,}"),
    ("money-large", r"\$\s?\d{1,3}(?:,\d{3})+|\$\s?\d{4,}"),
    ("finances", ""),  # filled in below, from _FINANCE
)

# Words about someone's own money. Each is written in two pieces so that this file, which is
# public, passes its own check; the pattern is built from the joined words.
_FINANCE = (
    ("de", "bts?"),
    ("indeb", "ted"),
    ("lo", "ans?"),
    ("mort", "gage"),
    ("sal", "ary"),
    ("pay", "check"),
    ("credit ", "score"),
    ("credit ", "card"),
    ("bank ", "account"),
    ("routing ", "number"),
    ("account ", "number"),
    ("s", "sn"),
    ("social ", "security"),
)
BUILTIN_RULES = tuple(
    (name, r"(?i)\b(?:" + "|".join(a + b for a, b in _FINANCE) + r")\b")
    if name == "finances"
    else (name, rx)
    for name, rx in BUILTIN_RULES
)

TEXT_SUFFIXES = frozenset(
    {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".sql", ".cfg", ".ini", ".xml", ""}
)
MAX_BYTES = 512 * 1024


@dataclass(frozen=True)
class Finding:
    path: str
    line: int  # 0 = the file itself (its name, or that it is not plain text)
    rule: str

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "line": self.line, "rule": self.rule}


def any_of(words: Iterable[str]) -> str:
    """A pattern for "any of these exact strings" that shares their common beginnings.

    It accepts exactly what `"|".join(map(re.escape, words))` accepts. The plain form tries every
    word at every position of every line, and the private config gives thousands of phrases: a
    scan of the public copy took minutes. This form drops all words with another beginning at
    the first character that differs."""
    groups: dict[str, list[str]] = {}
    ends = False
    for w in dict.fromkeys(words):
        if w:
            groups.setdefault(w[0], []).append(w[1:])
        else:
            ends = True
    parts = [
        re.escape(first) + (re.escape(rest[0]) if len(rest) == 1 else any_of(rest))
        for first, rest in groups.items()
    ]
    if ends:
        parts.append("")  # a word ends here; the longer ones are tried first
    return parts[0] if len(parts) == 1 else "(?:" + "|".join(parts) + ")"


def phone_pattern(term: str) -> str:
    """For a term that is a phone number: its digits, however they are grouped, with or without
    the country code. "" for any other term."""
    digits = re.sub(r"\D", "", term)
    if re.search(r"[^\d\s().+/-]", term) or not 10 <= len(digits) <= 15:
        return ""
    national = digits[-10:]
    return r"(?<!\d)(?:\+?\d{1,3}[\s().+/-]{0,3})?" + r"[\s().+/-]{0,3}".join(national) + r"(?!\d)"


def fold(text: str) -> str:
    """The text without accents and without characters nobody sees, either of which would hide a
    name from an exact match."""
    if text.isascii():
        return text
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", text)
        if unicodedata.category(c) not in ("Mn", "Cf")
    )


class Checker:
    """Rules (regexes) and private terms (exact words, case ignored)."""

    def __init__(
        self,
        terms: Iterable[str] = (),
        *,
        allow: Iterable[str] = (),
        rules: Iterable[tuple[str, str]] = BUILTIN_RULES,
        second: Callable[[Path], list[Finding]] | None = None,
    ) -> None:
        # A second, independent scanner over whole trees (gitleaks.py). It can only add findings.
        self.second = second
        self.rules = [(name, re.compile(rx)) for name, rx in rules]
        self.allow = [re.compile(rx) for rx in allow]
        clean = sorted({t.strip() for t in terms if len(t.strip()) >= 3}, key=len, reverse=True)
        # The same terms as runs of words, to find one that is broken over lines, by its first two.
        clean += [f for t in clean if (f := fold(t)) != t]
        phones = dict.fromkeys(p for t in clean if (p := phone_pattern(t)))
        self.phone_rx = re.compile("|".join(phones)) if phones else None
        self.runs: dict[tuple[str, str], list[tuple[str, ...]]] = {}
        for t in clean:
            run = tuple(w for w, _ in _words(t))
            if len(run) >= 2:
                self.runs.setdefault((run[0], run[1]), []).append(run)
        self.term_rx = (
            re.compile(
                rf"(?<![A-Za-z0-9])(?:{any_of(clean)})(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            if clean
            else None
        )

    def _allowed(self, hit: str) -> bool:
        return any(a.fullmatch(hit) for a in self.allow)

    def line_rules(self, line: str) -> list[str]:
        out: list[str] = []
        for text in dict.fromkeys((line, fold(line))):
            for name, rx in self.rules:
                if any(not self._allowed(m.group(0)) for m in rx.finditer(text)):
                    out.append(name)
            if any(rx is not None and rx.search(text) for rx in (self.term_rx, self.phone_rx)):
                out.append("private-term")
        return list(dict.fromkeys(out))

    def scan_text(self, path: str, text: str) -> list[Finding]:
        found = [Finding(path, 0, f"name:{r}") for r in self.line_rules(path)]
        for n, line in enumerate(text.splitlines(), 1):
            found += [Finding(path, n, r) for r in self.line_rules(line)]
        known = {f.line for f in found if f.rule == "private-term"}
        return found + [Finding(path, n, "private-term") for n in self.wrapped(text) - known]

    def wrapped(self, text: str) -> set[int]:
        """The lines where a term starts that goes on over a line break. Only the words count:
        a break often comes with a comment sign, a quote or an indent."""
        words = _words(fold(text))
        found: set[int] = set()
        for i in range(len(words) - 1):
            for run in self.runs.get((words[i][0], words[i + 1][0]), ()):
                part = words[i : i + len(run)]
                if part[0][1] != part[-1][1] and tuple(w for w, _ in part) == run:
                    found.add(part[0][1])
        return found

    def scan_file(self, root: Path, path: Path) -> list[Finding]:
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            return [Finding(rel, 0, "symlink")]
        if path.suffix not in TEXT_SUFFIXES and path.name not in {"LICENSE", ".gitignore"}:
            return [Finding(rel, 0, "not-text")]
        data = path.read_bytes()
        if len(data) > MAX_BYTES:
            return [Finding(rel, 0, "too-large")]
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return [Finding(rel, 0, "not-text")]
        return self.scan_text(rel, text)

    def scan_tree(self, root: Path) -> list[Finding]:
        found: list[Finding] = []
        for path in walk(root):
            found += self.scan_file(root, path)
        if self.second is not None:
            found += self.second(root)
        return found


def _words(text: str) -> list[tuple[str, int]]:
    """Each word in lower case, with its line."""
    return [
        (w, n)
        for n, line in enumerate(text.splitlines(), 1)
        for w in re.findall(r"[^\W_]+", line.lower())
    ]


def walk(root: Path) -> Iterator[Path]:
    """Every file under root except .git, in a stable order. Symlinks are yielded, not followed."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for name in sorted(filenames):
            yield Path(dirpath) / name
        for d in dirnames:
            p = Path(dirpath) / d
            if p.is_symlink():
                yield p


# ---- where private terms come from ---------------------------------------------------------------


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _phrases(text: str) -> Iterator[str]:
    """Sentences and clauses of a config value that are specific enough to be a fingerprint."""
    for part in re.split(r"(?<=[.!?;:])\s+|\n+|\s+-\s+", text):
        part = " ".join(part.split()).strip(" \"'`.,;:()[]")
        if len(part) >= 24 and len(part.split()) >= 4:
            yield part


def harvest_config(paths: Iterable[Path]) -> set[str]:
    """Phrases from the private config files (persona, interests, ...). If one turns up in a file
    meant for the public copy, that file is quoting private config and stays out."""
    terms: set[str] = set()
    for path in paths:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        for s in _strings(data):
            terms.update(_phrases(s))
    return terms


def harvest_names(paths: Iterable[Path], fine: Iterable[str] = ()) -> set[str]:
    """The short values of private config files whose every name counts: his town, the people he
    worked with, his devices. `harvest_config` passes them over, because it takes only phrases.
    A value without a capital, a digit, a dot or an @ is an ordinary word and is left out, as is
    one that matches a pattern in `fine`."""
    skip = [re.compile(rx) for rx in fine]
    terms: set[str] = set()
    for path in paths:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        for s in _values(data):
            s = " ".join(s.split())
            if len(s) >= 4 and len(s.split()) <= 5 and re.search(r"[A-Z0-9@.]", s):
                if not any(rx.fullmatch(s) for rx in skip):
                    terms.add(s)
    return terms


def _values(node: Any) -> Iterator[str]:
    """The strings of a config, without its keys, which are code."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _values(v)
    elif isinstance(node, list):
        for v in node:
            yield from _values(v)


def harvest_env(names: Iterable[str], env: dict[str, str] | None = None) -> set[str]:
    """Every string in the named environment variables (private facts the deploy passes in as
    secrets, e.g. AVATAR_COMMUNITY). JSON values give each string leaf; plain text gives each
    non-empty line."""
    env = dict(os.environ) if env is None else env
    terms: set[str] = set()
    for name in names:
        raw = env.get(name, "")
        if not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        # One bare number is JSON too, and is a term like any other line.
        leaves = list(_strings(data)) if isinstance(data, dict | list | str) else raw.splitlines()
        terms.update(s.strip() for s in leaves if len(s.strip()) >= 4)
    return terms
