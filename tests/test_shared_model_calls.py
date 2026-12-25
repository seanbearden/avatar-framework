"""The one structured call and the one judging loop that the lanes share."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from research_scout.claude_parse import ask_parsed, claude_client
from research_scout.judges.triage import JudgeError
from research_scout.judges.turns import MAX_CONSECUTIVE_ERRORS, judge_in_turn
from research_scout.ledger import BudgetExceeded


class Answer(BaseModel):
    text: str


class Client:
    def __init__(self, stop: str = "end_turn", parsed: Any = None) -> None:
        self.asked: list[dict[str, Any]] = []
        self._stop, self._parsed = stop, parsed
        self.messages = self

    def parse(self, **kw: Any) -> Any:
        self.asked.append(kw)
        usage = SimpleNamespace(input_tokens=11, output_tokens=7)
        return SimpleNamespace(stop_reason=self._stop, parsed_output=self._parsed, usage=usage)


def ask(client: Client) -> tuple[Answer, int, int]:
    return ask_parsed(
        client, model="m", system="s", prompt="p", max_tokens=5, schema=Answer, what="ideas"
    )


def test_a_structured_answer_comes_back_with_what_it_used() -> None:
    client = Client(parsed={"text": "hi"})
    assert ask(client) == (Answer(text="hi"), 11, 7)
    assert client.asked == [
        {
            "model": "m",
            "max_tokens": 5,
            "system": "s",
            "messages": [{"role": "user", "content": "p"}],
            "output_format": Answer,
        }
    ]


@pytest.mark.parametrize(
    ("stop", "parsed"),
    [
        ("refusal", {"text": "x"}),
        ("max_tokens", {"text": "x"}),
        ("schema_enforcement_failed", {"text": "x"}),
        ("end_turn", None),
    ],
)
def test_a_refusal_a_cut_off_or_an_empty_answer_is_an_error(stop: str, parsed: Any) -> None:
    with pytest.raises(ValueError, match=rf"no ideas \({stop}\)"):
        ask(Client(stop, parsed))


def test_langchain_does_not_hand_over_an_answer_that_broke_its_schema() -> None:
    """The judges read `parsed`. langchain-anthropic before 1.9.3 filled it in even when Claude
    5.6 said the answer broke the schema, and gave up on an answer with a sentence before it."""
    lc = pytest.importorskip("langchain_anthropic")
    messages = pytest.importorskip("langchain_core.messages")
    outputs = pytest.importorskip("langchain_core.outputs")

    class Canned(lc.ChatAnthropic):  # type: ignore[misc, name-defined]
        reply: Any = None

        def _generate(self, *a: Any, **kw: Any) -> Any:
            return outputs.ChatResult(generations=[outputs.ChatGeneration(message=self.reply)])

    def judged_as(stop: str, *texts: str) -> dict[str, Any]:
        reply = messages.AIMessage(
            content=[{"type": "text", "text": t} for t in texts],
            response_metadata={"stop_reason": stop},
        )
        model = Canned(model="claude-sonnet-5-6", api_key="x", max_tokens=99, reply=reply)
        chain = model.with_structured_output(Answer, include_raw=True, method="json_schema")
        out: dict[str, Any] = chain.invoke("q")
        return out

    good = '{"text": "hi"}'
    assert judged_as("end_turn", good)["parsed"] == Answer(text="hi")
    assert judged_as("end_turn", "Here it is.", good)["parsed"] == Answer(text="hi")
    broken = judged_as("schema_enforcement_failed", good)
    assert broken["parsed"] is None and broken["parsing_error"] is not None


def test_the_real_client_never_retries_by_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert claude_client(timeout=60.0).max_retries == 0
    mine = object()
    assert claude_client(mine) is mine


class Judge:
    """Answers from a list: an exception is raised, anything else is a judgement."""

    def __init__(self, answers: list[Any]) -> None:
        self.answers = answers

    def judge(self, item: Any, interests: Any) -> Any:
        got = self.answers.pop(0)
        if isinstance(got, Exception):
            raise got
        return got


def turn(answers: list[Any]) -> tuple[list[Any], dict[str, Any], list[Any], list[Any]]:
    stored: list[Any] = []
    lib: Any = SimpleNamespace(add_judgement=lambda j, run_id: stored.append(j))
    out: dict[str, Any] = {"skipped": 0, "stopped": None}
    judge: Any = Judge(answers)
    interests: Any = None
    items: Any = ((f"item{i}", {"mark": i}) for i in range(len(answers)))
    done: list[Any] = list(judge_in_turn(lib, judge, interests, "run", items, out))
    return done, out, stored, answers


def judged() -> Any:
    return SimpleNamespace(payload={})


def test_a_refused_budget_stops_before_the_next_item() -> None:
    done, out, stored, left = turn([judged(), BudgetExceeded("cap"), judged()])
    assert done == ["item0"] and stored[0].payload == {"mark": 0}
    assert out["stopped"].startswith("budget: ") and out["skipped"] == 0
    assert len(left) == 1  # never asked


def test_failures_in_a_row_stop_it_and_a_success_starts_the_count_again() -> None:
    bad = [JudgeError("bad")] * MAX_CONSECUTIVE_ERRORS
    done, out, _, left = turn([*bad[:-1], judged(), *bad, judged()])
    assert len(done) == 1 and out["skipped"] == 2 * MAX_CONSECUTIVE_ERRORS - 1
    assert "failures in a row" in out["stopped"] and len(left) == 1
