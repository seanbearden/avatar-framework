"""What httpd.py promises for every web service: an answer to any request, and one own address."""

from __future__ import annotations

from collections.abc import Iterator
from http.server import ThreadingHTTPServer

import pytest
from serving import SECRET, Service, assert_no_leak, serving

from research_scout import httpd


def serve() -> None:
    class Handler(httpd.Handler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/late":
                self.send_response(200)
                self.end_headers()
            if self.path == "/slow":
                raise TimeoutError
            raise RuntimeError(SECRET)

        def do_POST(self) -> None:  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer(("0.0.0.0", 0), Handler).serve_forever()


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> Iterator[Service]:
    with serving(monkeypatch, serve) as s:
        yield s


def test_a_failure_is_a_500_that_says_nothing_and_a_reason_in_the_log(
    http: Service, capfd: pytest.CaptureFixture[str]
) -> None:
    got = http.request("GET", "/")
    assert (got.status, got.body) == (500, httpd.BROKEN)
    assert_no_leak(got)
    assert "RuntimeError" in capfd.readouterr().err


def test_a_failure_after_the_answer_began_adds_no_second_one(http: Service) -> None:
    assert http.raw(b"GET /late HTTP/1.0\r\n\r\n").count(b"HTTP/1.0") == 1


@pytest.mark.parametrize("length", ["-1", "lots", "+3", "3_0", "9" * 5000, "\xb2"])
def test_a_length_that_is_no_plain_number_is_refused(http: Service, length: str) -> None:
    raw = f"POST / HTTP/1.0\r\nContent-Length: {length}\r\n\r\nabc".encode("latin-1")
    assert http.raw(raw).startswith(b"HTTP/1.0 400")


def test_an_honest_body_arrives(http: Service) -> None:
    assert http.request("POST", "/", b"abc").body == b"abc"


@pytest.mark.parametrize(
    ("host", "ours"),
    [
        ("avatar-mcp-123456789.us-central1.run.app", True),
        ("Avatar-MCP-abc123xyz-uc.a.run.app", True),
        ("avatar-mcp-1.us-central1.run.app.evil.example", False),
        ("avatar-mcp.evil.example", False),
        ("avatar-phone-123456789.us-central1.run.app", False),
        ("avatar-mcp-1.us-central1.run.app/x", False),
        ("localhost", False),
        ("", False),
    ],
)
def test_on_cloud_run_only_the_services_own_names_count(
    monkeypatch: pytest.MonkeyPatch, host: str, ours: bool
) -> None:
    monkeypatch.setenv("K_SERVICE", "avatar-mcp")
    assert httpd.own_url(host) == (f"https://{host.lower()}" if ours else None)


def test_off_cloud_run_only_this_machine_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("K_SERVICE", raising=False)
    assert httpd.own_url("127.0.0.1:8080") == "https://127.0.0.1:8080"
    assert httpd.own_url("evil.example") is None


@pytest.mark.parametrize(("lengths", "status"), [(("3", "30"), b"400"), (("3", "3"), b"200")])
def test_two_lengths_that_disagree_are_refused(
    http: Service, lengths: tuple[str, str], status: bytes
) -> None:
    """A proxy may read one and this service the other: the rest of the body is a request."""
    head = "".join(f"Content-Length: {n}\r\n" for n in lengths)
    raw = f"POST / HTTP/1.0\r\n{head}\r\nabc".encode()
    assert http.raw(raw).startswith(b"HTTP/1.0 " + status)


def test_json_nested_too_deep_is_bad_json() -> None:
    """A RecursionError is no ValueError: a route that refuses bad JSON would answer a 500."""
    with pytest.raises(ValueError, match="nested too deep"):
        httpd.loads(b"[" * 100_000)
    assert httpd.loads(b"[[1]]") == [[1]]


@pytest.mark.parametrize(
    ("given", "ours"),
    [("s3cret", True), ("s3cres", False), ("", False), ("s3cret\u00e9", False), ("\u00e9", False)],
)
def test_same_tells_the_secret_from_any_other_text(given: str, ours: bool) -> None:
    assert httpd.same(given, "s3cret") is ours


@pytest.mark.parametrize(
    ("line", "status"),
    [("HEAD / HTTP/1.1", b" 405 "), ("PROPFIND / HTTP/1.1", b" 405 "), ("GET / HTTP/3.0", b" 400")],
)
def test_an_odd_request_is_the_callers_fault_not_ours(
    http: Service, line: str, status: bytes
) -> None:
    """A 5xx here would count toward taking back a Deploy (lifeboat/undo.py)."""
    got = http.raw(f"{line}\r\nHost: x\r\n\r\n".encode())
    assert status in got


def test_a_body_that_never_comes_gets_an_answer(
    http: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpd.Handler, "timeout", 0.2)
    got = http.raw(b"POST / HTTP/1.0\r\nContent-Length: 10\r\n\r\nabc")
    assert got.startswith(b"HTTP/1.0 408") and got.endswith(httpd.BROKEN)


def test_a_time_out_of_our_own_is_still_a_failure(http: Service) -> None:
    assert http.request("GET", "/slow").status == 500


def test_a_caller_who_says_nothing_is_let_go_without_a_word(
    http: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpd.Handler, "timeout", 0.2)
    assert http.raw(b"") == b""


def test_a_silent_caller_is_answered_before_cloud_run_gives_up_on_us() -> None:
    """Its own answer then is a 504, and the shortest limit in infra/ is two minutes."""
    assert httpd.Handler.timeout is not None and 0 < httpd.Handler.timeout < 60
