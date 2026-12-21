"""Does this project accept a pull request from the avatar? Read its own rules and decide.

The avatar is an AI working without a human reviewing each change. Several kinds of project rule
make that a "no", and every one of them is the project's own rule or the law, not a guess about
how maintainers feel:

* **AI contributions banned.** Many projects say so outright (Gentoo, QEMU, Zig, GIMP, ...).
* **Autonomous agents or bots banned, or a human must vouch for the change.** A policy that
  requires the submitter to understand, review or explain every line asks for a person; the
  avatar is not one and the owner does not review its pull requests, so it does not qualify.
* **DCO sign-off.** `Signed-off-by` certifies, in a person's name, the Developer Certificate of
  Origin. An AI cannot make that certification and must not add it for the owner.
* **A Contributor License Agreement.** Signing one binds a person. The avatar never signs.
* **"Discuss first" or "an issue must be approved".** The avatar cannot yet read a maintainer's
  approval reliably, so for now it leaves these projects alone.
* **No licence.** Without one there is no licence to contribute under.

Everything here is pattern matching on the project's own files, with no model: those files are
untrusted text and a model reading them could be talked into anything. When a rule is ambiguous
the answer is "skip"; there are thousands of projects that say yes plainly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Where projects state their rules, most specific first. An organisation's `.github` repository
# supplies community files for repositories that have none of their own; the caller fetches
# both and passes them in.
POLICY_FILES = (
    "AI_POLICY.md",
    ".github/AI_POLICY.md",
    "docs/AI_POLICY.md",
    "CONTRIBUTING.md",
    ".github/CONTRIBUTING.md",
    "docs/CONTRIBUTING.md",
    "CONTRIBUTING.rst",
    "docs/contributing.md",
    "docs/source/contributing.rst",
    "AGENTS.md",
    ".github/pull_request_template.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    "PULL_REQUEST_TEMPLATE.md",
    "README.md",
)
TEMPLATE_FILES = frozenset(
    {
        ".github/pull_request_template.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
        "PULL_REQUEST_TEMPLATE.md",
    }
)

_AI = r"(?:ai|a\.i\.|llms?|large language models?|chatgpt|copilot|claude|gpt|generative|machine[- ]generated|genai)"
_NO = r"(?:not (?:be )?(?:accepted|allowed|permitted|welcome|considered|merged)|rejected|banned|prohibited|forbidden|disallowed|will be closed)"

# Each pattern is matched case-insensitively against text with whitespace collapsed.
BAN = [
    rf"\b{_AI}[- ](?:generated|assisted|written|authored|created)\b[^.]{{0,80}}\b(?:are|is|will be)\s+{_NO}",
    rf"\b(?:do not|don't|never|must not|may not)\s+(?:use|submit|send|open)\b[^.]{{0,40}}\b{_AI}\b",
    rf"\bwe (?:do not|don't|will not|won't|cannot|can't) accept\b[^.]{{0,60}}\b{_AI}\b",
    rf"\b(?:no|ban(?:ned|s)? on|prohibit(?:s|ed)?|forbid(?:s|den)?)\s+(?:the use of\s+)?{_AI}[- ]?(?:generated|assisted|tools?|code|contributions?|content|pull requests?|prs?)\b",
    rf"\b{_AI}\b[^.]{{0,40}}\b(?:contributions?|code|pull requests?|prs?|patches)\b[^.]{{0,30}}\b{_NO}",
    r"\bzero[- ]tolerance\b[^.]{0,60}\b(?:ai|llm)\b",
]
AUTONOMY = [
    r"\b(?:autonomous|unsupervised|fully automated|unattended)\s+(?:ai\s+)?(?:agents?|bots?|tools?|contributions?|prs?|pull requests?)\b",
    r"\b(?:bots?|agents?)\b[^.]{0,40}\b(?:not (?:allowed|welcome|permitted|accepted)|banned|prohibited)",
    r"\b(?:agent|bot)[- ]?(?:opened|submitted|authored|generated|created)\s+(?:prs?|pull requests?|issues?)\b",
    r"\bwithout (?:a\s+)?human\s+(?:review|oversight|in the loop|involvement|supervision)\b",
    r"\b(?:a human|you) must\s+(?:review|understand|be able to explain|vouch|take responsibility)\b",
    r"\byou (?:must|should|need to) (?:fully )?understand (?:every|all|each|the) (?:line|change|code)",
    r"\bhuman[- ]in[- ]the[- ]loop\b[^.]{0,40}\b(?:required|must)\b",
    r"\b(?:fully|entirely|wholly)\s+(?:ai|llm|machine)[- ]generated\b",
    r"\bno\s+(?:ai\s+)?agents\b",
]
DCO = [
    r"\bsigned-off-by\b",
    r"\bdeveloper certificate of origin\b",
    r"\bdco\b",
    r"\bgit commit -s\b",
]
CLA = [
    r"\bcontributor license agreement\b",
    r"\bcontributor licence agreement\b",
    r"\bcla[- ]assistant\b",
    r"\bsign (?:the|our|a) cla\b",
    r"\bcla\b[^.]{0,30}\b(?:sign|required|must)\b",
]
DISCUSS_FIRST = [
    r"\b(?:open|file|create) an issue (?:first|before)\b",
    r"\bdiscuss(?:ed)?\b[^.]{0,30}\b(?:first|before (?:opening|submitting|sending|starting))\b",
    r"\b(?:approved|accepted|confirmed) by a (?:maintainer|core developer|team member)\b",
    r"\bassigned to you\b[^.]{0,30}\bbefore\b",
    r"\bpull requests? without (?:a linked|an associated|an approved) issue\b",
]
# Rules that make it explicit an AI-assisted PR is welcome if it says so. These do not override
# a ban or an autonomy rule found elsewhere; they only change the disclosure the PR carries.
DISCLOSE = [
    rf"\bdisclose\b[^.]{{0,60}}\b{_AI}\b",
    rf"\b{_AI}\b[^.]{{0,60}}\b(?:must|should) be disclosed\b",
    r"\bassisted-by:",
    r"\bgenerated-by:",
]
NO_COAUTHOR = [r"\bco-authored-by\b[^.]{0,60}\b(?:ai|tool|llm|agent|not|never|don't|do not)\b"]

_FLAGS = re.IGNORECASE
DISCUSS_REASON = "changes must be agreed with a maintainer first"


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _hits(patterns: list[str], text: str) -> list[str]:
    out = []
    for p in patterns:
        m = re.search(p, text, _FLAGS)
        if m:
            out.append(m.group(0)[:120])
    return out


@dataclass
class Verdict:
    """What the avatar may do in one repository, and why."""

    allowed: bool
    reasons: list[str] = field(default_factory=list)
    evidence: dict[str, list[str]] = field(default_factory=dict)
    template: str = ""  # the project's pull request template, if it has one
    commit_trailer: str = "Assisted-by"  # what the project calls the AI line in a commit
    sources: list[str] = field(default_factory=list)  # which files were read

    @property
    def askable(self) -> bool:
        """The only thing in the way is "agree it with a maintainer first", which asking can
        satisfy (workshop_talk.py). Every other reason is final."""
        return bool(self.reasons) and all(r == DISCUSS_REASON for r in self.reasons)

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reasons": self.reasons,
            "evidence": self.evidence,
            "has_template": bool(self.template),
            "commit_trailer": self.commit_trailer,
            "sources": self.sources,
        }


def judge(repo: dict[str, Any], files: dict[str, str]) -> Verdict:
    """Decide from the repository's metadata (GitHub's repo object) and its policy files.

    `files` maps a path from POLICY_FILES (or `org:` + path for the organisation's `.github`
    repository) to its text. README is only read for its contributing/AI sections, because whole
    READMEs mention AI for unrelated reasons (an AI library's README says "LLM" everywhere).
    """
    reasons: list[str] = []
    evidence: dict[str, list[str]] = {}

    if repo.get("archived"):
        reasons.append("archived")
    if repo.get("disabled"):
        reasons.append("disabled")
    if repo.get("fork"):
        reasons.append("a fork; contribute upstream instead")
    lic = (repo.get("license") or {}).get("spdx_id")
    if not lic or lic == "NOASSERTION":
        reasons.append("no recognised licence, so nothing to contribute under")
    if not repo.get("has_issues", True):
        reasons.append("issues are off")

    template = ""
    texts: list[str] = []
    for path, raw in files.items():
        bare = path.removeprefix("org:")
        if bare in TEMPLATE_FILES and not template:
            template = raw[:6000]
        if bare == "README.md":
            raw = _contributing_sections(raw)
        if raw:
            texts.append(raw)
    text = _collapse("\n".join(texts))

    for name, patterns, why in (
        ("ban", BAN, "the project does not accept AI-generated contributions"),
        ("autonomy", AUTONOMY, "the project requires a human to stand behind each change"),
        ("dco", DCO, "DCO sign-off certifies in a person's name; an AI cannot sign it"),
        ("cla", CLA, "a Contributor License Agreement binds a person; the avatar never signs"),
        ("discuss_first", DISCUSS_FIRST, DISCUSS_REASON),
    ):
        hits = _hits(patterns, text)
        if hits:
            evidence[name] = hits
            reasons.append(why)
    for name, patterns in (("disclose", DISCLOSE), ("no_coauthor", NO_COAUTHOR)):
        hits = _hits(patterns, text)
        if hits:
            evidence[name] = hits

    trailer = "Assisted-by"
    if re.search(r"\bgenerated-by:", text, _FLAGS):
        trailer = "Generated-by"
    return Verdict(
        allowed=not reasons,
        reasons=reasons,
        evidence=evidence,
        template=template,
        commit_trailer=trailer,
        sources=sorted(files),
    )


def _contributing_sections(readme: str) -> str:
    """The parts of a README under a heading about contributing, AI or LLM use."""
    out: list[str] = []
    keep = False
    for line in readme.splitlines():
        if line.lstrip().startswith("#"):
            keep = bool(re.search(r"contribut|\bai\b|llm|generative|agents? polic", line, _FLAGS))
        if keep:
            out.append(line)
    return "\n".join(out)
