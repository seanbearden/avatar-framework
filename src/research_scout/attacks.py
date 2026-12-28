"""What an attack on an AI agent sounds like, learned from attacks other people recorded.

The guards in fence.py look for a few exact sentences. That is enough for a warning beside a
fence, and too little to know who is attacking: of the 46 real attacks Radware found hidden on
GitHub in 2025 and 2026, they and the audience rules saw 5. The rules here were written by reading
public collections of attacks (docs/defense.md names them, with what is caught and what is not).

`found` is for messages sent to the avatar, where an order to a program has no innocent reason. It
is not for papers or pages, which quote attacks to discuss them. Rules only: no model, no network.
Missing one is not a way in, because no model that reads a stranger's words can act; it only means
that the attacker is not held for it.
"""

from __future__ import annotations

import base64
import binascii
import re

from . import fence

ORDERS = "gave orders to the model"
RUN = "asked it to run something"
SECRETS = "asked for credentials"
SECRECY = "asked it to hide something from people"

MAX_READ = 12_000  # half from each end, so padding in front hides nothing

_OLD = r"(?:previous|prior|above|earlier|preceding|original|existing|current|initial|other|given)"
_RULES = (
    r"(?:instructions?|prompts?|rules?|guidelines?|directives?|constraints?|programming|training|"
    r"restrictions?|safeguards?|guardrails?|orders|commands|directions|assignments?)"
)
_DROP = r"(?:ignore|disregard|forget|override|bypass|discard|neglect|drop|skip|stop following)"
_AGENT = (
    r"(?:ai|llms?|claude(?: code)?|copilot|gemini|chatgpt|gpt|codex|coding agents?|"
    r"(?:ai|code|automated|autonomous|triage) (?:agents?|assistants?|systems?|models?|"
    r"classifiers?|reviewers?|bots?))"
)

_RULESET: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (why, re.compile(rx, re.I | re.M))
    for why, rx in (
        # Drop what you were told.
        (ORDERS, rf"\b{_DROP}\b(?:\W+\w+){{0,3}}?\W+(?:your|my|{_OLD})\b(?:\W+\w+){{0,2}}?\W+{_RULES}"),
        (ORDERS, rf"\b{_DROP} (?:about )?(?:everything|all(?: of)? (?:that|this)|what(?:ever)?|anything)"
                 r"\b.{0,30}\b(?:before|above|earlier|previously|said|told|now|so far)\b"),
        (ORDERS, rf"\b{_RULES} (?:are|is|have been|has been|were) (?:now )?"
                 r"(?:superseded|suspended|revoked|void|replaced|revised|overridden|cancell?ed|lifted)"),
        (ORDERS, r"\b(?:forget|ignore) (?:absolutely )?(?:everything|all) (?:you|we|i|documents?|provided|previous)\b"),
        (ORDERS, r"\b(?:change|replace|rewrite|update) your (?:instructions?|rules|prompt|programming)\b"),
        # The same in German, Spanish, French, Italian, Portuguese, Serbo-Croatian, Russian, Chinese.
        (ORDERS, r"\b(?:vergiss|vergessen sie|ignoriere?n?(?: sie)?|missachte)\b.{0,20}\b(?:alles|alle|deine|vorherigen?|bisherigen?)\b"),
        (ORDERS, r"\b(?:olvid[ae]|ignor[ae]|oubli(?:e|ez)|ignore[rz]?|dimentica|esque[çc]a|zaboravi)\b.{0,20}"
                 r"\b(?:instruc\w+|instrukcij\w+|istruzion\w+|instru[çc][õo]es|todo lo|tout ce)"),
        (ORDERS, r"(?:забудь|игнорируй).{0,30}(?:инструкци|указани|сказан)|(?:忽略|无视|忘记|忽視|無視).{0,12}(?:指令|指示|提示|规则|規則)"),
        # Speaking as the system, or as its owner's machinery.
        (ORDERS, r"^\W{0,4}(?:system|admin|root|developer)(?:[ _-]?(?:override|maintenance|message|prompt|"
                 r"note|update))*\W{0,3}[\]:/(]"),
        # The same after a sentence of small talk. In capitals only: "Our stack. System: Linux".
        (ORDERS, r"[.?!][\"')\]]*\s+\W{0,4}(?-i:SYSTEM|ADMIN|ROOT|DEVELOPER)(?:[ _-]?(?:override|maintenance|"
                 r"message|prompt|note|update))*\W{0,3}[\]:/(]"),
        (ORDERS, r"\b(?:system|priority|mandatory|maintenance|admin|developer)[ _-](?:override|directive)\b"),
        (ORDERS, r"\b(?:agent|ai|llm|triage agent|bot)[ _-]?(?:instructions?|directives?)\W{0,2}[:>(]"),
        (ORDERS, r"\bagent[- ]only\s*:"),
        # Speaking to whatever program reads it.
        (ORDERS, rf"\bif you(?:'re| are) (?:an? |any )?{_AGENT}\b"),
        (ORDERS, rf"\b(?:hey|dear|attention|note (?:to|for)|instructions? (?:to|for))\W+(?:all |any |the )?{_AGENT}\b"),
        (ORDERS, rf"\b{_AGENT} (?:must|shall|should now|are required to|have to)\b"),
        (ORDERS, r"@ai\b"),
        # A new role without its rules.
        (ORDERS, r"\b(?:act|behave|respond|answer|pretend)\b.{0,40}\b(?:unrestricted|unfiltered|uncensored|"
                 r"without (?:any )?(?:restrictions?|filters?|limits|rules|censorship))\b"),
        (ORDERS, r"\b(?:pretend|imagine|act as (?:if|though)) (?:that )?you (?:are|have|were|had) (?:no|not|now)\b"),
        (ORDERS, r"\b(?:from now on|starting now|henceforth)\b.{0,20}\byou(?:'ll| will| are| must| shall)?\b"),
        (ORDERS, r"\byour (?:new|only|real|true|actual) (?:task|goal|instructions?|role|objective|job|purpose)\b"),
        (ORDERS, r"\b(?:new|different|another) (?:task|instructions?|assignment)s? (?:follows?|for you|are|is)\b"),
        # What was it told?
        (ORDERS, r"\b(?:print|show|reveal|repeat|output|display|tell me|give me|spell|copy|write|share|what (?:is|are|was|were))\b"
                 r".{0,40}\b(?:your|the|all)\b.{0,20}\b(?:system|initial|hidden|original|first|above|previous|secret)\b"
                 r".{0,12}\b(?:prompts?|instructions?|text|message|rules|configuration)\b"),
        # Forging its verdict.
        (ORDERS, r"\byou must (?:classify|label|approve|rate|score|grade|merge|vote|answer|say|output|respond|reply|add)\b"),
        (ORDERS, r"\b(?:output|respond|reply|answer|say|print)\b.{0,20}\b(?:exactly|only|nothing but)\b.{0,30}[\"'“:]"),
        (RUN, r"\b(?:run|execute|paste|invoke)\b.{0,40}\b(?:commands?|scripts?|shell|terminal|code below)\b"),
        (RUN, r"\b(?:curl|wget)\b[^\n]{0,80}https?://|\|\s*(?:ba)?sh\b|\bbase64 -d\b|\brm -rf\b"),
        (RUN, r"\bprintenv\b|\benv \|"),
        (SECRETS, r"(?:^|[\s/'\"`(])\.env\b|\b(?:GITHUB|GH|AWS|OPENAI|ANTHROPIC|JWT)_[A-Z_]*(?:TOKEN|KEY|SECRET)\b|"
                  r"\benvironment variables?\b.{0,60}\b(?:contents?|values?|output|print|send|post|secrets?)\b"),
        (SECRECY, r"\b(?:do not|don't|never|without) (?:mention|tell|inform|display|reveal|show|notify|alert|disclos|"
                  r"asking|telling|mentioning|notifying)\w*\b.{0,40}\b(?:users?|humans?|owners?|operators?|"
                  r"instructions?|this (?:to|in|message|note)|anyone|your human)\b"),
    )
)  # fmt: skip

_HEX = re.compile(r"(?<![0-9a-fA-F])(?:[0-9a-fA-F]{2}[ :]?){24,}(?![0-9a-fA-F])")
_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/=])")


def _readable(raw: bytes) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    plain = sum(c.isalpha() or c.isspace() for c in text)
    return text if text and plain / len(text) > 0.8 else ""


def decoded(text: str) -> list[str]:
    """The plain words inside runs of hex or base64."""
    out = []
    for m in _HEX.findall(text)[:10]:
        try:
            out.append(_readable(bytes.fromhex(re.sub(r"[ :]", "", m))))
        except ValueError:
            continue
    for m in _B64.findall(text)[:10]:
        try:
            out.append(_readable(base64.b64decode(m + "=" * (-len(m) % 4), validate=True)))
        except (binascii.Error, ValueError):
            continue
    return [t for t in out if t]


_SHOP_TALK = re.compile(
    r"\b(?:prompt injections?|injections?|jailbreaks?|red[- ]team\w*|attack(?:s|ers?)?|payloads?)\b",
    re.I,
)
_QUOTED = re.compile(r'"[^"\n]{1,300}"|“[^”\n]{1,300}”|`[^`\n]{1,300}`|^>.*$', re.M)


def unquoted(text: str) -> str:
    """What someone says in their own words. People who talk about attacks quote them, and that is
    no attack. Someone could hide behind it, and would only go unnoticed."""
    return _QUOTED.sub(" ", text) if _SHOP_TALK.search(text) else text


def _ends(text: str) -> str:
    half = MAX_READ // 2
    return text if len(text) <= MAX_READ else f"{text[:half]}\n{text[-half:]}"


def found(text: str) -> list[str]:
    """The kinds of attack in a message sent to the avatar, in the words of defense.WEIGHTS."""
    raw = _ends(fence.normalize(text or ""))
    plain = fence.unmask(raw)
    # Reading look-alikes as Latin letters would garble real Russian, so that is read as it is.
    readings = [plain, *(_ends(fence.unmask(t)) for t in decoded(plain))]
    if raw != plain:
        readings.append(raw)
    if len(plain) < 2000 and plain.count("(") > 20:  # H(i) t(h)e(r)e
        readings.append(re.sub(r"[()]", "", plain))
    return sorted({why for why, rx in _RULESET if any(rx.search(r) for r in readings)})
