"""The workstation's speed test (docs/workstation.md), with stand-ins for llama.cpp and the download."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from research_scout import station_speed as sp

DATA = bytes(range(256)) * 400


def model(**kw: Any) -> dict[str, Any]:
    return {
        "name": "tiny", "size": "small", "dense": True, "repo": "a/b", "rev": "main",
        "file": "tiny.gguf", "bytes": len(DATA), "sha256": hashlib.sha256(DATA).hexdigest(),
    } | kw  # fmt: skip


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Serves DATA and hangs up in the middle of the first answer."""
    asked: list[str] = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.headers["Range"])
            start = int(asked[-1].split("=")[1].rstrip("-"))
            rest = DATA[start:]
            self.send_response(206)
            self.send_header("Content-Length", str(len(rest)))
            self.end_headers()
            self.wfile.write(rest[:5000] if len(asked) == 1 else rest)

        def log_message(self, *a: Any) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), H) as server:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()  # fmt: skip
        monkeypatch.setattr(sp, "HF", f"http://127.0.0.1:{server.server_port}")
        yield asked
        server.shutdown()


def test_a_broken_download_goes_on_where_it_stopped(hub: list[str], tmp_path: Path) -> None:
    path = sp.fetch(model(), tmp_path, pause=0)
    assert path.read_bytes() == DATA
    assert len(hub) == 2 and hub[1] != "bytes=0-"
    sp.fetch(model(), tmp_path)
    assert len(hub) == 2  # it is there: nothing is asked again


def test_another_file_than_expected_is_deleted(hub: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="not the one expected"):
        sp.fetch(model(sha256="0" * 64), tmp_path, pause=0)
    assert [p.name for p in tmp_path.iterdir()] == ["tiny.gguf.wrong"]


def test_a_file_that_comes_wrong_twice_is_not_downloaded_again(
    hub: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sp, "MODELS", [model(sha256="0" * 64), model(name="two", file="two.gguf")])
    monkeypatch.setattr(sp, "FOR_HALOGEN", model(name="three", file="three.gguf"))
    monkeypatch.setattr(sp.time, "sleep", lambda s: None)
    again = ["fetch", "--models", str(tmp_path)]
    with pytest.raises(SystemExit, match="not the one expected"):
        sp.main(again)  # the service starts it again
    assert sp.main(again) == 0
    asked = len(hub)
    assert sp.main(again) == 0 and len(hub) == asked
    assert {p.name for p in tmp_path.iterdir()} == {"tiny.gguf.wrong", "two.gguf", "three.gguf"}


def test_the_downloads_stay_well_inside_the_homes_monthly_limit() -> None:
    assert sum(sp.whole(m) for m in [*sp.MODELS, sp.FOR_HALOGEN]) < 400e9


def row(**kw: Any) -> dict[str, Any]:
    return {
        "backends": "Vulkan", "gpu_info": "Radeon 8060S (RADV STRIX_HALO)", "build_number": 13849,
        "n_prompt": 0, "n_gen": 0, "n_depth": 0, "avg_ts": 50.0, "stddev_ts": 0.5,
    } | kw  # fmt: skip


def test_bench_is_read_and_the_processor_does_not_pass_for_the_graphics_chip() -> None:
    text = "a warning\n" + json.dumps(
        [
            row(n_prompt=512, avg_ts=700.0),
            row(n_gen=128),
            row(n_gen=128, n_depth=16384, avg_ts=40),
            row(n_prompt=32768, avg_ts=400.0),
        ]
    )
    got = sp.read_bench(text)
    assert (got["read"]["tps"], got["write"]["tps"], got["write_deep"]["tps"]) == (700, 50, 40)
    assert got["read_long"]["tps"] == 400
    said = {"at": "now", "machine": sp.machine(None), "models": [model() | got]}
    assert "| 700 | 400 | 82 |" in sp.report(said)  # 32,768 tokens at 400 a second


def test_the_long_prompt_is_left_out_of_a_quick_run() -> None:
    full, quick = (sp.bench_runs(Path("b"), Path("m"), deep=d) for d in (True, False))
    assert [r[r.index("-p") + 1] for r in full] == ["512", "0", "32768"] and len(quick) == 1


def test_only_the_graphics_chip_counts() -> None:
    got = sp.read_bench(json.dumps([row(n_gen=128)]))
    assert sp.on_graphics(got)
    assert not sp.on_graphics(got | {"graphics": "llvmpipe (LLVM 22)"})
    assert not sp.on_graphics(got | {"backend": "CPU"})
    assert not sp.on_graphics({})


def test_the_report_says_what_went_wrong_and_what_the_memory_gave(tmp_path: Path) -> None:
    good = {"name": "a", "bytes": 16_700_000_000, "dense": True, "memory_gb_s": 200.4,
            "write": {"tps": 12.0}, "graphics": "Radeon", "backend": "Vulkan", "build": 1}  # fmt: skip
    slow = good | {"name": "b", "graphics": "llvmpipe"}
    broken = {"name": "c", "bytes": 1, "dense": False, "problem": "OSError: no room"}
    text = sp.report({"at": "now", "machine": sp.machine(None), "models": [good, slow, broken]})
    assert "200.4 GB/s" in text and "b ran on the processor" in text
    assert "c did not finish.** OSError: no room" in text


def test_the_chips_sensors(tmp_path: Path) -> None:
    hw = tmp_path / "hwmon" / "hwmon3"
    hw.mkdir(parents=True)
    (hw / "power1_average").write_text("98000000\n")
    (hw / "temp1_input").write_text("71000\n")
    s = sp.Sensors(tmp_path)
    s.look()
    assert s.said() == {"watts": 98.0, "hottest_c": 71.0}
    assert sp.Sensors(None).said() == {"watts": None, "hottest_c": None}


def test_a_model_that_fails_does_not_end_the_test(tmp_path: Path) -> None:
    got = sp.run(
        [model(), model(name="two")], tmp_path, tmp_path, tmp_path / "o", say=lambda s: None
    )
    assert [("problem" in m) for m in got["models"]] == [True, True]
    assert (tmp_path / "o" / "results.md").exists()


def test_every_model_is_pinned_and_can_be_picked() -> None:
    for m in [*sp.MODELS, sp.FOR_HALOGEN]:
        assert re.fullmatch(r"[0-9a-f]{40}", m["rev"]) and re.fullmatch(
            r"[0-9a-f]{64}", m["sha256"]
        )
    assert {m["name"] for m in sp.picked("large")} == {
        "mistral-5-nano", "gpt-oss-120b", "qwen3.8-flash-next",
    }  # fmt: skip
    assert len(sp.picked("")) == len(sp.MODELS)
    with pytest.raises(SystemExit):
        sp.picked("gpt-6")


FAKE = """#!{python}
import json, os, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
if not os.environ["HALOGEN_CHECKPOINT"].endswith("halogen-flash-next/qwen38-flash-next-v2.hgn"):
    sys.exit("no checkpoint")
class H(BaseHTTPRequestHandler):
    def do_GET(self): self.say({{}})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = len(body["messages"][0]["content"].split())
        self.say({{"timings": {{"prompt_n": n, "prompt_ms": n / 2, "prompt_per_second": 2000.0,
                   "predicted_per_second": 60.0}}}})
    def say(self, what):
        out = json.dumps(what).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
        self.wfile.write(out)
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", {port}), H).serve_forever()
"""


def test_halogen_gets_the_same_questions_and_the_long_prompt(tmp_path: Path) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    start = tmp_path / "entrypoint.sh"
    start.write_text(FAKE.format(python=sys.executable, port=port))
    start.chmod(0o755)
    got = sp.measure_halogen(tmp_path, tmp_path, None, start=str(start), port=port)
    assert "problem" not in got and sp.on_graphics(got)
    assert got["answer"]["tps"] == 60 and got["answer"]["long"]["tokens"] > 24000
    text = sp.report({"at": "now", "machine": sp.machine(None), "models": [got]})
    assert "2000 tokens per second" in text and "Halogen 0.27.1, by Peonist LLC" in text
    assert "llama-bench -m" not in text  # its weights run nowhere else


def test_an_engine_that_will_not_start_says_why(tmp_path: Path) -> None:
    start = tmp_path / "e"
    start.write_text("#!/bin/sh\necho there is no /dev/kfd\nexit 1\n")
    start.chmod(0o755)
    got = sp.measure_halogen(tmp_path, tmp_path, None, start=str(start))
    assert "no /dev/kfd" in got["problem"] and not sp.on_graphics(got)


def test_a_model_in_several_files_is_fetched_and_counted_whole(
    hub: list[str], tmp_path: Path
) -> None:
    sha = hashlib.sha256(DATA).hexdigest()
    m = model(dir="d", more=[("sub/two.bin", len(DATA), sha)])
    sp.fetch(m, tmp_path, pause=0)
    sp.fetch_all(m, tmp_path)
    assert (tmp_path / "d/tiny.gguf").exists() and (tmp_path / "d/sub/two.bin").exists()
    assert sp.whole(m) == 2 * len(DATA)
