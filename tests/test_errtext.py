"""Error text that is safe to log, store and show (errtext.py).

Two rules are pinned here. An error from an HTTP client is told by its type and status, never
by its words: those describe the request, and a request can hold a secret in its address or
in a header. Any other error keeps its words and loses every address in them.

The things the client says below are what httpx 0.29 really said when tried on 2026-12-21.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import httpx
import pytest

from research_scout import errtext
from research_scout.errtext import REMOVED, error_text, plain, without_urls

TOPIC = "the-topic-name-is-the-lock"
TOKEN = "the-token-is-the-key"
SECRET = f"https://ntfy.example/{TOPIC}/json?poll=1&since=abc"


def status_error(status: int) -> httpx.HTTPStatusError:
    """The client's own error for a request to SECRET that was answered with `status`."""
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(status)))
    try:
        client.get(SECRET).raise_for_status()
    except httpx.HTTPStatusError as exc:
        return exc
    raise AssertionError("the server did not refuse")


def from_package(module: str, *bases: type) -> type:
    """An error class as if `module` had defined it."""
    return type("Refused", bases or (Exception,), {"__module__": module})


# ---- an error from an HTTP client ---------------------------------------------------------------


def test_a_refused_request_is_told_by_its_status_and_not_by_its_address() -> None:
    exc = status_error(429)
    assert TOPIC in str(exc)  # the premise: the client's own words name the address
    assert error_text(exc) == "HTTPStatusError: HTTP 429"
    assert error_text(status_error(503)) == "HTTPStatusError: HTTP 503"
    assert error_text(status_error(301)) == "HTTPStatusError: HTTP 301"


@pytest.mark.parametrize(
    ("exc", "text"),
    [
        # a token with a newline after it, as a pasted secret often has: the header is quoted
        (
            httpx.LocalProtocolError(f"Illegal header value b'Bearer {TOKEN}\\n'"),
            "LocalProtocolError",
        ),
        (httpx.InvalidURL("Invalid port: ':1'"), "InvalidURL"),
        (httpx.ConnectError("[Errno 111] Connection refused"), "ConnectError"),
        (httpx.ReadTimeout("timed out"), "ReadTimeout"),
        (
            httpx.UnsupportedProtocol("Request URL has an unsupported protocol 'ftp://'."),
            "UnsupportedProtocol",
        ),
    ],
)
def test_a_request_that_got_no_answer_is_told_by_the_error_type_alone(
    exc: Exception, text: str
) -> None:
    assert error_text(exc) == text


def test_what_counts_as_an_http_client_is_the_package_an_error_class_comes_from() -> None:
    words = f"Max retries exceeded with url: /{TOPIC}/json (no scheme, so no pattern sees it)"
    for module in (
        "httpx",
        "httpcore._exceptions",
        "h11._util",
        "h2.exceptions",
        "requests.exceptions",
        "urllib3.exceptions",
    ):
        assert error_text(from_package(module)(words)) == "Refused", module

    class Ours(httpx.TransportError):
        """Built on a client's error, so it may be raised with the client's words."""

    assert error_text(Ours(words)) == "Ours"

    # a package whose name only starts like a client's is another package
    assert error_text(from_package("httpxtra.errors")("kept")) == "Refused: kept"
    assert error_text(from_package("requests_like")("kept")) == "Refused: kept"


def test_only_a_real_status_code_is_told() -> None:
    def refused(code: object) -> Exception:
        exc: Exception = from_package("requests.exceptions")(f"for url: {SECRET}")
        exc.response = SimpleNamespace(status_code=code)  # type: ignore[attr-defined]
        return exc

    assert error_text(refused(404)) == "Refused: HTTP 404"
    for odd in (None, "404", True, 4.04, SECRET):
        assert error_text(refused(odd)) == "Refused", odd
    no_answer = refused(404)
    no_answer.response = None  # type: ignore[attr-defined]
    assert error_text(no_answer) == "Refused"


# ---- any other error ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "text"),
    [
        (
            RuntimeError(f"could not reach {SECRET} in time"),
            f"RuntimeError: could not reach {REMOVED} in time",
        ),
        # punctuation after an address belongs to the sentence, and stays
        (
            OSError("404 GET https://storage.example/b/x/o/y?alt=media: No such object: x/y"),
            f"OSError: 404 GET {REMOVED}: No such object: x/y",
        ),
        (
            ValueError("bad 'gs://bucket/key', \"HTTP://A.B/c\" and (ftp://h/p) [wss://s/q]."),
            f"ValueError: bad '{REMOVED}', \"{REMOVED}\" and ({REMOVED}) [{REMOVED}].",
        ),
        # nothing inside an address ends it: not a bracket, a quote or a comma
        (
            RuntimeError(f"GET http://[2001:db8::1]:8080/it's/(a),b/{TOPIC} failed"),
            f"RuntimeError: GET {REMOVED} failed",
        ),
        # and nothing in front of one hides it
        (RuntimeError(f"url={SECRET}"), f"RuntimeError: url={REMOVED}"),
        (RuntimeError(f"2{SECRET}"), f"RuntimeError: 2{REMOVED}"),
        # words about addresses are not addresses
        (
            ValueError("the address needs 'http://' or 'https://' in front"),
            "ValueError: the address needs 'http://' or 'https://' in front",
        ),
        (
            ValueError("ratio a:b, path a/b//c, and a lone c://"),
            "ValueError: ratio a:b, path a/b//c, and a lone c://",
        ),
        # one line, whatever the error's own layout
        (RuntimeError("first line\n  second\tline\n"), "RuntimeError: first line second line"),
        (KeyError("library.sqlite"), "KeyError: 'library.sqlite'"),
        (TimeoutError(), "TimeoutError"),
    ],
)
def test_other_errors_keep_their_words_and_lose_every_address(
    exc: BaseException, text: str
) -> None:
    assert error_text(exc) == text


def test_an_error_from_elsewhere_keeps_its_words_even_if_it_has_a_response() -> None:
    class NotFound(Exception):
        """Shaped like a storage client's error: it has a response, and useful words."""

        response = httpx.Response(404)

    exc = NotFound("404 GET https://storage.example/o/y: No such object: bucket/y")
    assert error_text(exc) == f"NotFound: 404 GET {REMOVED}: No such object: bucket/y"


def test_the_text_is_cut_to_its_limit_after_the_address_is_gone() -> None:
    long = RuntimeError("x" * 50 + " " + SECRET + " " + "y" * 400)
    text = error_text(long, 120)
    assert len(text) == 120 and TOPIC not in text and REMOVED in text
    assert len(error_text(long)) == 300


def test_an_address_cut_in_two_is_removed_all_the_same() -> None:
    """Only the start of a very long text is looked at. Where that cut falls inside an
    address, the part before the cut must go too: it can already hold the secret."""
    cut_at = errtext._SCAN
    head = "x" * (cut_at - 30) + " "
    text = plain(head + SECRET + " tail", limit=cut_at)
    assert head.strip() in text and text.endswith(" " + REMOVED)
    assert "ntfy.example" not in text and TOPIC[:8] not in text


def test_a_long_run_of_letters_in_front_does_not_hide_an_address() -> None:
    """A scheme is looked for in the last few dozen letters before "://", not the whole run."""
    text = plain(f"{'a' * 500}{SECRET} x", 2_000)
    assert text.startswith("a" * 400) and text.endswith(f"{REMOVED} x")
    assert "ntfy.example" not in text and TOPIC not in text


def test_removing_addresses_twice_changes_nothing_more() -> None:
    once = without_urls(f"see {SECRET}, then {SECRET}.")
    assert once == f"see {REMOVED}, then {REMOVED}." and without_urls(once) == once
    assert without_urls("no address here: a/b, c:d, e.f") == "no address here: a/b, c:d, e.f"
    assert plain(f"  two\n lines {SECRET}\t", 100) == f"two lines {REMOVED}"


def test_a_long_run_of_letters_without_an_address_costs_little() -> None:
    """A hash or an encoded body in an error: tens of thousands of letters and no "://". With
    no bound on the length of a scheme, every letter starts a search to the end of the run,
    and 60,000 letters took 18 seconds where this ran in 25 milliseconds."""
    blob = "deadbeef" * 7_500
    start = time.perf_counter()
    assert without_urls(blob) == blob
    assert time.perf_counter() - start < 2.0
