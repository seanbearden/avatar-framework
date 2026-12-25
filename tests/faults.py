"""Every usual way an outside service fails, to run one client method against (test_faults_*.py).

A method is run as the module builds it: `httpx.Client` gets a `MockTransport` when it is made,
so its own base address, headers and redirect rule are the ones tested, and so are
`httpx.get`, `httpx.post` and `httpx.request`. A client the test itself hands in needs
`transport=run.transport`.

    @pytest.mark.parametrize("fault", FAULTS, ids=str)
    def test_received(fault, faults):
        run = faults(fault, lambda run: Resend(KEY).received(5))
        run.check(empty=[[]], secrets=[KEY], hosts=["api.resend.com"])
"""

from __future__ import annotations

import json
import logging
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

ELSEWHERE = "elsewhere.example"
DAY = 86_400  # what the 429s ask for, in seconds: far more than any caller should sit out
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


@dataclass(frozen=True)
class Fault:
    name: str
    status: int = 200
    body: bytes = b""
    headers: tuple[tuple[str, str], ...] = ()
    raises: type[httpx.TransportError] | None = None
    halfway: bool = False  # the reply starts, then the connection is reset

    def __str__(self) -> str:
        return self.name

    @property
    def may_have_happened(self) -> bool:
        """The service may have done what was asked, so a write must not be sent again."""
        if self.raises is not None:
            return self.raises is httpx.ReadTimeout  # refused: it never arrived
        return self.status in (200, 500)

    def answer(self, request: httpx.Request) -> httpx.Response:
        if self.raises is not None:
            raise self.raises(f"{self.name}", request=request)
        if self.halfway:
            return httpx.Response(200, headers={"content-length": "64"}, stream=_Reset(request))
        return httpx.Response(self.status, headers=dict(self.headers), content=self.body)


class _Reset(httpx.SyncByteStream):
    def __init__(self, request: httpx.Request) -> None:
        self.request = request

    def __iter__(self) -> Iterator[bytes]:
        yield b'{"data": ['
        raise httpx.ReadError("connection reset by peer", request=self.request)


_JSON = (("content-type", "application/json"),)

FAULTS = (
    Fault("timeout", raises=httpx.ReadTimeout),
    Fault("refused", raises=httpx.ConnectError),
    Fault("reset", halfway=True),
    Fault("moved", status=301, headers=(("location", f"https://{ELSEWHERE}/moved"),)),
    Fault("401", status=401, body=b'{"message": "Unauthorized"}', headers=_JSON),
    Fault("403", status=403, body=b'{"message": "Forbidden"}', headers=_JSON),
    Fault("404", status=404, body=b'{"message": "Not Found"}', headers=_JSON),
    Fault("429_seconds", status=429, headers=(("retry-after", str(DAY)),)),
    Fault("429_dated", status=429, headers=(("retry-after", "Fri, 01 Jan 2100 00:00:00 GMT"),)),
    Fault("500", status=500, body=b"Internal Server Error"),
    Fault(
        "html",
        body=b"<!doctype html><title>Sign in</title><form>password</form>",
        headers=(("content-type", "text/html"),),
    ),
    Fault("cut_json", body=b'{"data": [{"id": "1', headers=_JSON),
    Fault("empty_body", headers=_JSON),
    Fault("wrong_type", body=json.dumps("unexpected").encode(), headers=_JSON),
)


@dataclass
class Run:
    """One method against one fault: what it asked for, and what came of it."""

    fault: Fault
    requests: list[httpx.Request] = field(default_factory=list)
    waits: list[float] = field(default_factory=list)  # pass `sleep` to a method that waits
    value: Any = None
    error: Exception | None = None
    logs: Callable[[], str] = lambda: ""

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == ELSEWHERE:  # the other host answers as if all were well
            return httpx.Response(200, json={})
        return self.fault.answer(request)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def told(self) -> str:
        """Everything a reader of the logs or of the result could see."""
        error = "".join(traceback.format_exception(self.error)) if self.error else ""
        return "\n".join([repr(self.value), error, self.logs()])

    def check(
        self,
        *,
        hosts: Sequence[str],
        empty: Sequence[Any] = (),
        secrets: Sequence[str] = (),
        tries: int = 1,
        max_wait: float = 60.0,
    ) -> None:
        """`empty` holds what the method returns for a real empty answer; `tries` is how many
        requests a read may take."""
        assert self.requests, "the method asked for nothing"
        if self.error is None:
            for nothing in empty:
                assert not (type(self.value) is type(nothing) and self.value == nothing), (
                    f"{self.fault} reads as a real empty answer: {self.value!r}"
                )
        said = self.told()
        for secret in secrets:
            assert secret not in said, f"{self.fault} puts a secret into the error or the logs"
        for request in self.requests:
            if request.url.host not in hosts:
                assert "authorization" not in request.headers, f"sent on to {request.url.host}"
        assert len(self.requests) <= tries, f"{len(self.requests)} requests"
        assert sum(self.waits) <= max_wait, f"waited {sum(self.waits)} s"
        if self.fault.may_have_happened:
            writes = [
                (r.method, str(r.url), r.content)
                for r in self.requests
                if r.method not in SAFE_METHODS
            ]
            assert len(writes) == len(set(writes)), "a write was sent twice"


RunFault = Callable[[Fault, Callable[[Run], Any]], Run]


@pytest.fixture
def faults(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    no_network: list[str],
) -> RunFault:
    """Run `call(run)` with every client made inside it answered by `fault`."""
    init = httpx.Client.__init__
    caplog.set_level(logging.DEBUG)

    def run_fault(fault: Fault, call: Callable[[Run], Any]) -> Run:
        run = Run(fault)

        def patched(client: httpx.Client, *args: Any, **kwargs: Any) -> None:
            if kwargs.get("transport") is None:
                kwargs["transport"] = run.transport
            init(client, *args, **kwargs)

        monkeypatch.setattr(httpx.Client, "__init__", patched)
        try:
            run.value = call(run)
        except Exception as exc:
            run.error = exc
        finally:
            monkeypatch.setattr(httpx.Client, "__init__", init)
        out, err = capsys.readouterr()
        text = "\n".join([out, err, *(_line(r) for r in caplog.records)])
        caplog.clear()
        run.logs = lambda: text
        return run

    return run_fault


def _line(record: logging.LogRecord) -> str:
    trace = "".join(traceback.format_exception(*record.exc_info)) if record.exc_info else ""
    # httpx logs each request's address at INFO; that is its own line, not the module's.
    return "" if record.name.startswith(("httpx", "httpcore")) else record.getMessage() + trace
