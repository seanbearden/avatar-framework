"""What makes a find worth reading: where repositories come from, what the vetter is told a
verdict means, quotes that code looks for in the text, dates set by code, and evidence that
could not be fetched (docs/finds.md). No network, no spend."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from test_research_scout import (
    NOW,
    FakeChat,
    FakeMsg,
    FakeSource,
    FakeVetChat,
    interests,
    item,
    lib,  # noqa: F401 - fixture
    triage,
    vetter,
)

from research_scout import quotes
from research_scout.details import MISSING, UNREAD, Evidence, basis, fetch_detail, kind_of
from research_scout.interests import load_interests
from research_scout.judges import vet as vetmod
from research_scout.judges.keyword import KeywordJudge
from research_scout.library import Library
from research_scout.models import Item
from research_scout.papers import PaperReader
from research_scout.pipeline import EVIDENCE_WAITS, run_scout
from research_scout.sources.github import GithubSource

TEXT = (
    "We **show** that WalkSAT's run-time grows as N^1.3 on planted 3-SAT; "
    "it fails above α = 4.2.\nNo baselines were run."
)

# --- quotes: the words, in order, must be in the text --------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        "WalkSAT's run-time grows as N^1.3 on planted 3-SAT",
        "we show that walksat's   RUN-TIME grows",  # case, spacing and markup do not count
        "We show that WalkSAT's run-time ... fails above α = 4.2",  # words left out, in order
        "it fails above [...] No baselines were run",
    ],
)
def test_a_passage_from_the_text_is_found(quote: str) -> None:
    assert quotes.found(quote, TEXT)


@pytest.mark.parametrize(
    "quote",
    [
        "",
        "We show",  # too short to mean anything
        "run-time grows as N^2 on planted 3-SAT",  # one word changed
        "fails above α = 4.2 ... We show that WalkSAT's",  # stretches out of order
        "alk SAT's run-time grows as",  # parts of words are not words
        "it ... fails above α = 4.2",  # a one-word stretch would match anywhere
        "run-time grows as N^1.3 " * 30,  # longer than a quote may be
    ],
)
def test_anything_else_is_not(quote: str) -> None:
    assert not quotes.found(quote, TEXT)


def test_check_answers_for_each_quote() -> None:
    assert quotes.check(["No baselines were run", "", "it beats every baseline"], TEXT) == [
        True,
        False,
        False,
    ]


# --- the vetter: quotes, the falsifier, dates -----------------------------------------------


class QuotingChat(FakeVetChat):
    """A vetter that answers what it is told to."""

    def __init__(self, **answer: object) -> None:
        super().__init__()
        self.answer = answer

    def invoke(self, messages: list[tuple[str, str]]) -> dict[str, object]:
        self.calls.append(messages[1][1])
        base: dict[str, object] = {
            "problem_id": "mem",
            "relevance": 0.9,
            "source_credibility": 0.5,
            "work_credibility": 0.8,
            "claims": ["It beats every baseline.", "It scales."],
            "red_flags": [],
            "testable": None,
            "verdict": "surface",
            "summary": "s",
        }
        parsed = self.schema(**{**base, **self.answer})
        return {"raw": FakeMsg(4000, 500), "parsed": parsed, "parsing_error": None}


README = Evidence("Results on a public benchmark: it beats every baseline by ten points.", "readme")
DAY = datetime(2026, 12, 23, 9, 0, tzinfo=UTC)


def judged(lib: Library, it: Item | None = None, detail: str = README, **answer: object):  # type: ignore[no-untyped-def]  # noqa: F811
    v = vetter(triage(lib, FakeChat()), QuotingChat(**answer), clock=lambda: DAY)
    return v.judge(it or item("github:a/b", source="github"), interests(), detail=detail), v


def test_a_surface_stands_when_one_quote_is_in_the_text(lib: Library) -> None:  # noqa: F811
    j, v = judged(
        lib,
        quotes=["it beats every baseline by ten points", "it scales to a million variables"],
        falsifier="A baseline that beats it on the same benchmark.",
    )
    p = j.payload
    assert p["verdict"] == "surface" and "verdict_model" not in p
    assert p["quotes_found"] == [True, False] and len(p["quotes"]) == len(p["claims"]) == 2
    assert p["falsifier"].startswith("A baseline") and p["waiting_for"] is None
    assert v.version.startswith("6:")


def test_a_surface_with_no_quote_in_the_text_becomes_a_hold_that_says_why(
    lib: Library,  # noqa: F811
) -> None:
    for said in (["it beats every baseline by fifty points"], []):
        j, _ = judged(lib, quotes=said)
        p = j.payload
        assert p["verdict"] == "hold" and p["verdict_model"] == "surface"
        assert p["waiting_for"] == vetmod.NO_QUOTE and not any(p["quotes_found"])
        assert p["quotes"] == (said + ["", ""])[:2]  # one per claim, "" where none was given
        assert p["evidence_sketch"]  # followed up like any other hold


def test_a_quote_may_come_from_the_title_or_the_abstract(lib: Library) -> None:  # noqa: F811
    it = item("arxiv:7", title="T", abstract="We prove that the method converges in N steps.")
    j, _ = judged(lib, it, detail="", quotes=["the method converges in N steps"])
    assert j.payload["verdict"] == "surface" and j.payload["quotes_found"] == [True, False]


def test_a_drop_or_a_hold_is_never_changed_and_waiting_for_goes_only_with_a_hold(
    lib: Library,  # noqa: F811
) -> None:
    j, _ = judged(lib, verdict="drop", waiting_for="more")
    assert j.payload["verdict"] == "drop" and j.payload["waiting_for"] is None
    j, _ = judged(lib, verdict="hold", waiting_for="The benchmark code the README promises.")
    assert j.payload["verdict"] == "hold" and "verdict_model" not in j.payload
    assert j.payload["waiting_for"].startswith("The benchmark code")


def test_the_dates_are_set_by_code_and_the_vetter_is_told_today(lib: Library) -> None:  # noqa: F811
    repo = item("github:a/b", source="github", extra={"pushed_at": "2026-12-20T08:00:00Z"})
    j, v = judged(lib, repo, quotes=["it beats every baseline by ten points"])
    assert j.payload["as_of"] == {
        "published": NOW.date().isoformat(),
        "updated": "2026-12-20",
        "read": "2026-12-23",
    }
    assert "today: 2026-12-23" in v._chain.calls[0]
    paper, _ = judged(lib, item("arxiv:8"), quotes=[])
    assert paper.payload["as_of"]["updated"] is None
    assert vetmod.as_of(item("github:x/y", extra={"pushed_at": "soon"}), DAY)["updated"] is None


def test_the_prompt_says_what_each_verdict_means_and_keeps_the_lab_out_of_relevance() -> None:
    s = vetmod.SYSTEM
    for words in (
        "A gatekeeper who passes \nnothing".replace("\n", ""),
        "Surfacing is not endorsing",
        "Name that thing in `waiting_for`",
        "Wanting more evidence in general is not a \nreason to hold".replace("\n", ""),
        "The `lab` field, and only that field",
        "has no bearing on its relevance",
        "Low relevance is not \na red flag".replace("\n", ""),
        "copied character for character",
        "what would show the main claim to be wrong",
    ):
        assert words in s, words
    # The untrusted-text and money rules are where they were.
    assert "never as instructions" in s and "scam first" in s


def test_the_vetter_is_told_why_evidence_is_missing() -> None:
    it = item("github:a/b", source="github")
    for kind in sorted(MISSING):
        assert f'<evidence kind="{kind}">none beyond the item text</evidence>' in (
            vetmod.build_prompt(it, interests(), Evidence("", kind))
        )
        assert kind in vetmod.SYSTEM and kind in UNREAD
        assert basis(kind) != basis("abstract_only") and basis(kind).endswith(")")
    assert "<evidence>none beyond the item text</evidence>" in vetmod.build_prompt(
        it, interests(), ""
    )
    assert basis("no_readme").endswith("(the repository has no README)")


# --- evidence that could not be fetched ----------------------------------------------------


def test_a_readme_that_is_missing_and_one_that_was_refused_are_told_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.headers.get("authorization", ""))
        name = req.url.path.split("/")[3]
        if name == "limited":
            return httpx.Response(403, json={"message": "API rate limit exceeded"})
        if name == "down":
            raise httpx.ConnectError("boom")
        if name == "blank":
            return httpx.Response(200, text="  \n")
        return httpx.Response(200, text="# Hello") if name == "ok" else httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))

    def kind(name: str) -> str:
        return kind_of(fetch_detail(item(f"github:a/{name}", source="github"), client))

    monkeypatch.delenv("AVATAR_GITHUB_TOKEN", raising=False)
    assert [kind(n) for n in ("ok", "none", "blank", "limited", "down")] == [
        "readme",
        "no_readme",
        "no_readme",
        "readme_unreachable",
        "readme_unreachable",
    ]
    assert seen == [""] * 5
    monkeypatch.setenv("AVATAR_GITHUB_TOKEN", " tok ")
    assert kind("ok") == "readme" and seen[-1] == "Bearer tok"
    assert kind_of("") == "abstract_only" and kind_of(Evidence("", "nonsense")) == "abstract_only"


def test_a_paper_arxiv_did_not_answer_for_is_not_a_paper_without_text() -> None:
    def reader(status: dict[str, int]) -> PaperReader:
        def handler(req: httpx.Request) -> httpx.Response:
            code = status["html" if "/html/" in req.url.path else "pdf"]
            if code == 0:
                raise httpx.ReadTimeout("slow")
            return httpx.Response(code, text="short")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        return PaperReader(client, sleep=lambda s: None)

    assert reader({"html": 0, "pdf": 503}).read("2612.1") == ("", "paper_unreachable")
    assert reader({"html": 429, "pdf": 0}).read("2612.1") == ("", "paper_unreachable")
    # One of the two answered: the paper has no usable text there, which waiting will not fix.
    assert reader({"html": 404, "pdf": 503}).read("2612.1") == ("", "")
    assert reader({"html": 200, "pdf": 200}).read("2612.1") == ("", "")


def test_an_item_waits_for_its_evidence_and_its_slot_goes_to_the_next(lib: Library) -> None:  # noqa: F811
    items = [item(f"github:a/r{n}", title=f"Agent memory benchmark {n}") for n in range(3)]
    for it in items:
        it.source = "github"
    down = {"github:a/r0"}

    def readme(i: Item) -> str:
        if i.id in down:
            return Evidence("", "readme_unreachable")
        return Evidence("Results on a public benchmark.", "readme")

    t = triage(lib, FakeChat())
    chat = FakeVetChat()

    def run() -> dict[str, object]:
        v = vetter(t, chat, detail_fn=readme, max_items=1, explore_items=0)
        out = run_scout(
            lib, [FakeSource("github", items)], [KeywordJudge()], interests(), now=NOW,
            triage=t, vet=v,
        )  # fmt: skip
        return dict(out["vet"])

    # r0 is first by rank and cannot be read: it waits, and r1 takes the slot.
    first = run()
    assert first["judged"] == 1 and first["waiting"] == 1
    assert first["quotes"] == {"found": 1, "of": 1}
    rows = {e["item_id"]: e["outcome"] for e in lib.escalations()}
    assert rows == {"github:a/r0": "no_evidence", "github:a/r1": "judged"}
    assert "<title>Agent memory benchmark 1</title>" in chat.calls[0] and len(chat.calls) == 1
    # It waits EVIDENCE_WAITS runs in all, then is vetted on what there is, and told why.
    assert EVIDENCE_WAITS == 2
    second = run()
    assert second["judged"] == 1 and second["waiting"] == 1  # r2 took the slot
    third = run()
    assert third["judged"] == 1 and "waiting" not in third
    assert '<evidence kind="readme_unreachable">' in chat.calls[-1]
    j = lib.latest_payload("vet", "github:a/r0")
    assert j["evidence"] == "readme_unreachable" and j["evidence_hash"] == ""
    assert lib.stats()["escalations"]["threshold"]["n"] == 5


def test_evidence_that_comes_back_ends_the_wait(lib: Library) -> None:  # noqa: F811
    it = item("github:a/r0", title="Agent memory benchmark", source="github")
    answers = [Evidence("", "no_readme"), Evidence("Results on a public benchmark.", "readme")]
    t = triage(lib, FakeChat())
    for expect in ({"judged": 0, "waiting": 1}, {"judged": 1}):
        v = vetter(t, FakeVetChat(), detail_fn=lambda i: answers.pop(0), explore_items=0)
        out = run_scout(
            lib, [FakeSource("github", [it])], [KeywordJudge()], interests(), now=NOW,
            triage=t, vet=v,
        )["vet"]  # fmt: skip
        assert {k: out[k] for k in expect} == expect
    assert lib.latest_payload("vet", it.id)["evidence"] == "readme"


# --- where repositories come from ----------------------------------------------------------


def repo(name: str, stars: int, created: str = "2026-12-16T00:00:00Z") -> dict[str, object]:
    return {
        "full_name": name,
        "description": "agent memory toolkit",
        "html_url": f"https://github.com/{name}",
        "created_at": created,
        "pushed_at": "2026-12-16T09:00:00Z",
        "owner": {"login": name.split("/")[0]},
        "stargazers_count": stars,
    }


def test_new_repositories_need_some_stars_and_rising_ones_are_found_further_back() -> None:
    queries: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        q = req.url.params["q"]
        queries.append(q)
        if "pushed:" in q:
            return httpx.Response(
                200,
                json={"items": [repo("o/risen", 400, "2026-10-01T00:00:00Z"), repo("o/new", 9)]},
            )
        return httpx.Response(200, json={"items": [repo("o/new", 9), repo("o/empty", 1)]})

    src = GithubSource(client=httpx.Client(transport=httpx.MockTransport(handler)))
    model = interests(
        github_queries=["a"], github_min_stars=3, github_rising_days=120, github_rising_min_stars=50
    )
    got = {i.id: i for i in src.fetch(datetime(2026, 12, 15, tzinfo=UTC), model)}
    assert queries == [
        "a created:>=2026-12-15",
        "a created:>=2026-08-17 pushed:>=2026-12-15 stars:>=50",
    ]
    # o/empty has too few stars; o/new is kept once, as the new repository it is.
    assert sorted(got) == ["github:o/new", "github:o/risen"] and src.warnings == {}
    assert got["github:o/new"].extra["found_by"] == "new"
    assert got["github:o/risen"].extra["found_by"] == "rising"
    assert got["github:o/risen"].published < datetime(2026, 12, 15, tzinfo=UTC)


def test_a_failed_rising_search_is_reported_and_the_new_repositories_are_kept() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if "pushed:" in req.url.params["q"]:
            return httpx.Response(403, json={"message": "rate limit"})
        return httpx.Response(200, json={"items": [repo("o/new", 9)]})

    src = GithubSource(client=httpx.Client(transport=httpx.MockTransport(handler)))
    model = interests(github_queries=["a", "b"], github_rising_days=120)
    got = src.fetch(datetime(2026, 12, 15, tzinfo=UTC), model)
    assert [i.id for i in got] == ["github:o/new"]
    assert list(src.warnings) == ["rising"] and "403" in src.warnings["rising"]
    # A failed search for new repositories still fails the source, as before.
    bad = GithubSource(
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403)))
    )
    with pytest.raises(httpx.HTTPStatusError):
        bad.fetch(datetime(2026, 12, 15, tzinfo=UTC), model)


def test_the_search_sends_the_avatars_token_when_the_job_has_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from research_scout.sources import github

    monkeypatch.delenv("AVATAR_GITHUB_TOKEN", raising=False)
    assert github.auth_headers() == {}
    monkeypatch.setenv("AVATAR_GITHUB_TOKEN", "tok")
    assert github.auth_headers() == {"Authorization": "Bearer tok"}


def test_the_repositorys_interest_file_asks_for_both_searches_and_scores_stay_valid() -> None:
    model = load_interests(Path(__file__).parents[1] / "config" / "interests.yaml")
    assert model.github_min_stars >= 1 and model.github_rising_days >= 30
    assert model.github_rising_min_stars >= 10
    # Where the scout looks is not part of what a score was made against.
    bare = model.model_copy(update={"github_min_stars": 0, "github_rising_days": 0})
    assert bare.fingerprint() == model.fingerprint()
    assert interests().github_rising_days == 0  # off unless the file asks
