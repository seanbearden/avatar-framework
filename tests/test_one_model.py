"""deploy/dev/one_model.py: a /build reaches one model, and stops if another answers (docs/dev.md)."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

_spec = importlib.util.spec_from_file_location(
    "one_model", Path(__file__).parent.parent / "deploy/dev/one_model.py"
)
assert _spec and _spec.loader
one = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(one)

GROK = "x-ai/grok-4.7"


@pytest.mark.parametrize(
    ("asked", "answered", "openrouter", "same"),
    [
        (GROK, "x-ai/grok-4.7-20260916", True, True),
        (GROK, "x-ai/grok-4.7-mini", True, False),
        (GROK, "other/grok-4.7", True, False),
        ("gpt-6.2-sol", "gpt-6.2-sol-2026-11-01", False, True),
        ("gpt-6.2-sol", "gpt-6.2", False, False),
        ("deepseek-v4p1-flash-1214", "deepseek/deepseek-v4.1-flash-1214", False, True),
        ("deepseek-v4p1-flash-1214", "deepseek-v4p1-flash-1017", False, False),
        ("qwen4-avatar:35b", "qwen4-avatar:35b", False, True),
        ("qwen4-avatar:35b", "qwen4-avatar:8b", False, False),
    ],
)
def test_same_model(asked: str, answered: str, openrouter: bool, same: bool) -> None:
    assert one.same_model(asked, answered, openrouter=openrouter) is same


class Gateway:
    """A stand-in gateway: answers with `events` as a stream, or `body` in one piece."""

    def __init__(self) -> None:
        self.seen: list[tuple[dict[str, Any], str]] = []
        self.events: list[Any] = []
        self.body: Any = None
        self.status = 200


@pytest.fixture
def gateway() -> Gateway:
    return Gateway()


@pytest.fixture
def ask(
    tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., tuple[int, str]]]:
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            gateway.seen.append((json.loads(raw), self.headers.get("Authorization", "")))
            self.send_response(gateway.status)
            stream = gateway.body is None
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.end_headers()
            if stream:
                self.wfile.write(b": waiting\n\n")
                for e in gateway.events:
                    self.wfile.write(f"data: {json.dumps(e)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.wfile.write(json.dumps(gateway.body).encode())

    handled = threading.Semaphore(0)

    class Proxy(ThreadingHTTPServer):
        def shutdown_request(self, request: Any) -> None:  # called once its handler has returned
            super().shutdown_request(request)
            handled.release()

    servers = [ThreadingHTTPServer(("127.0.0.1", 0), Upstream)]
    # The path is part of the address so that the OpenRouter rules apply to this stand-in.
    up = f"http://127.0.0.1:{servers[0].server_port}//openrouter.ai/api/v1"
    record = one.Record(tmp_path / "log")
    servers.append(Proxy(("127.0.0.1", 0), one.handler(GROK, up, "sk", "xai", record, 10)))
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()

    def call(path: str = "/chat/completions", **body: Any) -> tuple[int, str]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{servers[1].server_port}/v1{path}",
            json.dumps({"model": GROK, **body}).encode(),
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode()
        finally:  # a call is recorded after its answer went out, so the log may lag the answer
            assert handled.acquire(timeout=10)

    yield call
    for s in servers:
        s.shutdown()
        s.server_close()


def _chunk(model: str, text: str) -> dict[str, Any]:
    return {"model": model, "provider": "xAI", "choices": [{"delta": {"content": text}}]}


def test_an_answer_passes_through_and_is_recorded(
    ask: Any, gateway: Gateway, tmp_path: Path
) -> None:
    used = {"prompt_tokens": 7, "completion_tokens": 2, "cost": 0.25}
    gateway.events = [_chunk(GROK, "hello"), {"model": GROK, "choices": [], "usage": used}]
    status, text = ask(stream=True)
    assert status == 200 and "hello" in text and text.rstrip().endswith("[DONE]")
    sent, auth = gateway.seen[0]
    assert auth == "Bearer sk"
    assert sent["provider"] == {"order": ["xai"], "allow_fallbacks": False}
    row = json.loads((tmp_path / "log").read_text())
    assert (row["answered"], row["host"], row["tokens_in"], row["usd"]) == (GROK, "xAI", 7, 0.25)
    assert one.report(tmp_path / "log") == (
        f"1 model calls, every one answered by `{GROK}` at xAI, $0.25",
        True,
    )


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("other", ["x-ai/grok-4.6", None])
def test_another_models_answer_never_arrives_and_ends_the_run(
    ask: Any, gateway: Gateway, tmp_path: Path, stream: bool, other: str | None
) -> None:
    said = {**_chunk(other or "", "contaminated"), "model": other}
    if stream:
        gateway.events = [said]
    else:
        gateway.body = said
    _, text = ask()
    assert "contaminated" not in text and "error" in text
    # Nothing more goes out, even to the right model.
    status, _ = ask()
    assert status == 400 and len(gateway.seen) == 1
    line, good = one.report(tmp_path / "log")
    assert not good and "one model only" in line and (other or "did not say") in line


@pytest.mark.parametrize(
    "body",
    [{"model": "x-ai/grok-4.6"}, {"models": [GROK, "openai/gpt-6"]}, {"plugins": [{"id": "web"}]}],
)
def test_a_request_for_a_second_model_is_not_sent(
    ask: Any, gateway: Gateway, tmp_path: Path, body: dict[str, Any]
) -> None:
    assert ask(**body)[0] == 400
    assert gateway.seen == [] and not one.report(tmp_path / "log")[1]


def test_the_responses_format_names_its_model_inside(
    ask: Any, gateway: Gateway, tmp_path: Path
) -> None:
    done = {"model": GROK, "usage": {"input_tokens": 3, "output_tokens": 4}}
    gateway.events = [
        {"type": "response.created", "response": {"model": GROK}},
        {"type": "response.output_text.delta", "delta": "hi"},
        {"type": "response.completed", "response": done},
    ]
    assert "hi" in ask("/responses")[1]
    row = json.loads((tmp_path / "log").read_text())
    assert (row["tokens_in"], row["tokens_out"]) == (3, 4)
    assert ask("/embeddings")[0] == 400


def test_xais_price_is_read_in_its_own_unit(ask: Any, gateway: Gateway, tmp_path: Path) -> None:
    gateway.body = {"model": GROK, "usage": {"cost_in_usd_ticks": 5_000_000_000}}
    ask()
    assert json.loads((tmp_path / "log").read_text())["usd"] == 0.5


def test_a_gateway_error_is_passed_on_and_is_nobodys_answer(
    ask: Any, gateway: Gateway, tmp_path: Path
) -> None:
    gateway.status, gateway.body = 429, {"error": {"message": "slow down"}}
    status, text = ask()
    assert status == 429 and "slow down" in text
    assert one.report(tmp_path / "log") == ("no model answered", False)
    gateway.status, gateway.body = 200, {"model": GROK, "choices": []}
    assert ask()[0] == 200  # the same model may be tried again
    assert "1 more failed without an answer" in one.report(tmp_path / "log")[0]
