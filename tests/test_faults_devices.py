"""The devices use urllib, so faults.py's faults are played here through a fake urlopen: a report
or a press counts as taken only when the avatar says so."""

from __future__ import annotations

import io
import urllib.error
import urllib.request
from collections.abc import Callable
from email.message import Message
from http.client import IncompleteRead
from typing import Any

import pytest
from faults import FAULTS, Fault

from research_scout import net_agent, pi_agent, pi_touch

URL = "https://avatar.example/device?key=not-a-real-key"


class _Answer(io.BytesIO):
    def __init__(self, fault: Fault) -> None:
        # urllib follows a redirected POST as a GET, so the caller sees the other page's 200.
        super().__init__(b"{}" if fault.status == 301 else fault.body)
        self.halfway = fault.halfway

    def read(self, size: int | None = -1) -> bytes:
        if self.halfway:
            raise IncompleteRead(b"")
        return super().read(size)


@pytest.fixture
def urlopen(monkeypatch: pytest.MonkeyPatch) -> Callable[[Fault], list[Any]]:
    def arm(fault: Fault) -> list[Any]:
        sent: list[Any] = []

        def fake(req: Any, **_: Any) -> _Answer:
            sent.append(req)
            if fault.raises:
                raise urllib.error.URLError("down")
            if fault.status >= 400:
                raise urllib.error.HTTPError(URL, fault.status, "no", Message(), None)
            return _Answer(fault)

        monkeypatch.setattr(urllib.request, "urlopen", fake)
        return sent

    return arm


WRITES: dict[str, Callable[[], object]] = {
    "net_post": lambda: net_agent._taken(net_agent.post(URL, {"a": 1})),
    "pi_post": lambda: pi_agent.post(URL, {"a": 1}),
    "touch_request": lambda: pi_touch._request(URL, {"a": "b"}),
}


@pytest.mark.parametrize("fault", FAULTS, ids=str)
@pytest.mark.parametrize("name", WRITES)
def test_a_report_that_failed_is_not_taken(
    name: str, fault: Fault, urlopen: Callable[[Fault], list[Any]]
) -> None:
    sent = urlopen(fault)
    with pytest.raises(Exception) as failed:  # noqa: PT011 - any error, never a quiet success
        WRITES[name]()
    assert "not-a-real-key" not in str(failed.value)
    assert len(sent) == 1


def test_a_sign_in_page_is_not_shown_as_the_avatars_words() -> None:
    with pytest.raises(ValueError):
        pi_agent.told(b"<html>Sign in to this network</html>", None)
    assert pi_agent.told(b"hello", None) == ("hello", None)
