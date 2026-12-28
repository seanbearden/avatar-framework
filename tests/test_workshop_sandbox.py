"""The workshop's sandbox runner (workshop_sandbox.py) against hostile projects.

No network: the steps that would clone or install are faked. Archives are really unpacked, and
pytest and the commands given to `_run` really run, on this machine's own interpreter.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from research_scout import workshop_sandbox as ws

SHA = "a" * 40
ARCHIVE = f"jobs/{'0' * 32}.tar.gz"
REAL_RUN = ws._run
TESTS = ("tests before", "tests after", "the project's tests")


class Steps:
    """Stands in for `_run`: notes every step and its environment. `checkout` makes the files a
    clone would bring; the test steps run for real when `pytest_runs`."""

    def __init__(
        self,
        checkout: Callable[[Path], None] | None = None,
        pytest_runs: bool = False,
        fail: str = "",
    ) -> None:
        self.checkout, self.pytest_runs, self.fail = checkout, pytest_runs, fail
        self.seen: list[tuple[str, dict[str, str]]] = []

    def __call__(
        self, name: str, argv: list[str], cwd: Path, timeout: int, env: dict[str, str]
    ) -> ws.StepResult:
        self.seen.append((name, dict(env)))
        if name == "checkout" and self.checkout:
            self.checkout(cwd)
        if self.pytest_runs and name in TESTS:
            return REAL_RUN(name, [sys.executable, *argv[1:]], cwd, timeout, env)
        return ws.StepResult(name, int(bool(self.fail) and name.startswith(self.fail)), 0.0, "")

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.seen]


def tarball(*members: tuple[str, bytes] | tarfile.TarInfo) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz", compresslevel=1) as tar:
        for m in members:
            if isinstance(m, tarfile.TarInfo):
                tar.addfile(m)
            else:
                info = tarfile.TarInfo(m[0])
                info.size = len(m[1])
                tar.addfile(info, io.BytesIO(m[1]))
    return out.getvalue()


def member(name: str, kind: bytes, target: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, target
    return info


def outside(tmp_path: Path) -> list[str]:
    """Everything under `tmp_path` that is not the work folder or inside it."""
    found = (p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    return sorted(str(p) for p in found if p.parts[0] != "work")


def archive_job(
    files: dict[str, str] | None = None, tests: list[str] | None = None, **kw: Any
) -> ws.SandboxJob:
    return ws.SandboxJob("", SHA, files or {}, tests or [], archive=ARCHIVE, **kw)


# --- nothing written outside the work folder ------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["top/../escaped", "top/../../escaped", "top/a/../../../escaped", "{abs}", "/escaped"],
)
def test_an_archive_that_climbs_out_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    steps = Steps()
    monkeypatch.setattr(ws, "_run", steps)
    name = name.format(abs=tmp_path / "escaped")
    res = ws.run_job(archive_job(), tmp_path / "work", tarball((name, b"x")))
    assert not res.ok and res.error.startswith("bad archive: unsafe archive member")
    assert steps.names == [] and outside(tmp_path) == []


@pytest.mark.parametrize(
    "name", ["../escaped", "..", "top//etc/escaped", "top/./../", "escaped-at-top"]
)
def test_odd_names_stay_inside_the_work_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(ws, "_run", Steps())
    ws.run_job(archive_job(), tmp_path / "work", tarball((name, b"x")))
    assert outside(tmp_path) == []


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE])
@pytest.mark.parametrize("target", ["{outside}", "../../..", "/etc/passwd"])
def test_links_in_an_archive_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: bytes, target: str
) -> None:
    monkeypatch.setattr(ws, "_run", Steps())
    data = tarball(
        member("top/link", kind, target.format(outside=tmp_path)), ("top/link/escaped", b"x")
    )
    res = ws.run_job(archive_job(), tmp_path / "work", data)
    assert not res.ok and "unsafe archive member 'top/link'" in res.error
    assert outside(tmp_path) == []


def test_many_files_large_files_and_devices_stay_inside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ws, "_run", Steps())
    data = tarball(
        *[(f"top/many/{i % 50}/{i}", b"x") for i in range(2000)],
        ("top/large", bytes(20_000_000)),
        member("top/pipe", tarfile.FIFOTYPE),
        member("top/device", tarfile.CHRTYPE),
    )
    assert ws.run_job(archive_job(), tmp_path / "work", data).ok
    root = tmp_path / "work" / "repo"
    assert sum(1 for p in (root / "many").rglob("*") if p.is_file()) == 2000
    assert (root / "large").stat().st_size == 20_000_000
    assert not (root / "pipe").exists() and not (root / "device").exists()
    assert outside(tmp_path) == []


@pytest.mark.parametrize("data", [None, b"not a tarball"])
def test_a_missing_or_broken_archive_is_a_clear_failure(tmp_path: Path, data: bytes | None) -> None:
    res = ws.run_job(archive_job(), tmp_path / "work", data)
    assert not res.ok and "archive" in res.error and not res.fails_before_passes_after


@pytest.mark.parametrize("path", ["../escaped", "a/../../escaped", "{abs}", ".github/x.yml"])
def test_a_patch_path_that_climbs_out_is_refused_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    steps = Steps()
    monkeypatch.setattr(ws, "_run", steps)
    job = archive_job({path.format(abs=tmp_path / "escaped"): "x"})
    with pytest.raises(ValueError, match="not a writable path"):
        ws.run_job(job, tmp_path / "work", tarball(("top/a", b"")))
    assert steps.names == [] and not (tmp_path / "work").exists()


def test_a_patch_is_not_written_through_a_link_in_the_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "elsewhere").mkdir()
    link = Steps(checkout=lambda repo: (repo / "docs").symlink_to(tmp_path / "elsewhere"))
    monkeypatch.setattr(ws, "_run", link)
    job = ws.SandboxJob("https://github.com/a/b", SHA, {"docs/escaped": "x"}, [])
    res = ws.run_job(job, tmp_path / "work")
    assert not res.ok and "through a link" in res.error
    assert not (tmp_path / "elsewhere" / "escaped").exists()


# --- no key or token reaches the commands ---------------------------------------------------

SECRETS = (
    "ANTHROPIC_API_KEY",
    "AVATAR_WORKSHOP_GITHUB_TOKEN",
    "AVATAR_VISION_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "OPENROUTER_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "AWS_SECRET_ACCESS_KEY",
    "PIP_EXTRA_INDEX_URL",
    "PYTHONPATH",
    "GIT_ASKPASS",
    "SSH_AUTH_SOCK",
)
PASSED_ON = {
    "HOME", "LANG", "LC_ALL", "TMPDIR", "PATH", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
    "https_proxy", "http_proxy", "no_proxy", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "PIP_CERT",
    "PIP_INDEX_URL", "VIRTUAL_ENV", "PIP_DISABLE_PIP_VERSION_CHECK", "GIT_TERMINAL_PROMPT",
}  # fmt: skip


def test_no_step_of_either_kind_of_job_sees_the_parents_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in SECRETS:
        monkeypatch.setenv(name, f"do-not-leak-{name}")
    steps = Steps(checkout=lambda repo: (repo / "pyproject.toml").write_text(""))
    monkeypatch.setattr(ws, "_run", steps)
    url = "https://github.com/a/b"
    ws.run_job(ws.SandboxJob(url, SHA, {}, []), tmp_path / "tests")
    ws.run_script(
        ws.SandboxJob(url, SHA, {}, ["t.py"], script="pass", packages=["numpy"]),
        tmp_path / "script",
    )
    assert steps.names == [
        "git init", "fetch", "checkout", "venv", "install .[test]", "pytest", "tests before",
        "tests after",
        "venv", "packages", "git init", "fetch", "checkout", "install .[test]", "pytest",
        "the project's tests", "script",
    ]  # fmt: skip
    for name, env in steps.seen:
        assert set(env) <= PASSED_ON, name
        assert not [v for v in env.values() if "do-not-leak" in v], name


def test_a_real_command_prints_none_of_the_parents_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in SECRETS:
        monkeypatch.setenv(name, "do-not-leak")
    code = "import os; print(dict(os.environ))"
    step = ws._run("env", [sys.executable, "-c", code], tmp_path, 20, ws._clean_env(tmp_path))
    assert step.exit_code == 0 and "VIRTUAL_ENV" in step.tail
    assert "do-not-leak" not in step.tail


@pytest.mark.parametrize(
    "name", ["PIP_INDEX_URL", "HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"]
)
def test_a_token_inside_a_url_setting_is_not_passed_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    token = "do-not-leak"
    monkeypatch.setenv(name, "https://user:" + token + "@index.invalid/simple")
    assert token not in ws._clean_env(tmp_path).get(name, "")


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="needs Linux /proc")
def test_a_command_cannot_read_the_parents_environment_from_proc(tmp_path: Path) -> None:
    # A parent of its own: /proc shows the environment a process started with.
    child = "import os; print(open(f'/proc/{os.getppid()}/environ').read())"
    parent = (
        "import sys; from pathlib import Path; from research_scout import workshop_sandbox as ws\n"
        f"step = ws._run('read', [sys.executable, '-c', {child!r}], Path('.'), 20, "
        "ws._clean_env(Path('.')))\nprint(step.tail)"
    )
    done = subprocess.run(
        [sys.executable, "-c", parent],
        cwd=tmp_path,
        env={**os.environ, "ANTHROPIC_API_KEY": "do-not-leak"},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "do-not-leak" not in done.stdout


# --- commands that hang, flood, linger or fail ----------------------------------------------


def run_python(tmp_path: Path, code: str, timeout: int = 20) -> ws.StepResult:
    return ws._run("step", [sys.executable, "-c", code], tmp_path, timeout, dict(os.environ))


def test_a_command_that_hangs_is_stopped_and_says_so(tmp_path: Path) -> None:
    step = run_python(tmp_path, "import time; print('got here', flush=True); time.sleep(60)", 1)
    assert step.exit_code == 124 and step.seconds < 10
    assert step.tail == "timed out after 1s\ngot here\n"


@pytest.mark.parametrize(
    ("code", "exit_code", "last"),
    [
        ("import sys; sys.exit('it broke')", 1, "it broke\n"),
        ("raise SystemExit(3)", 3, ""),
        ("import os; os.kill(os.getpid(), 9)", -9, ""),
    ],
)
def test_a_command_that_fails_keeps_its_exit_code(
    tmp_path: Path, code: str, exit_code: int, last: str
) -> None:
    step = run_python(tmp_path, code)
    assert (step.exit_code, step.tail) == (exit_code, last)


def test_a_flood_of_output_keeps_only_its_tail(tmp_path: Path) -> None:
    step = run_python(tmp_path, "print('x' * 5_000_000); print('the end')")
    assert step.exit_code == 0 and len(step.tail) == ws.OUTPUT_TAIL
    assert step.tail.endswith("the end\n")


def test_a_flood_that_never_ends_is_stopped(tmp_path: Path) -> None:
    code = "import time\nwhile True:\n    print('y' * 10_000, flush=True); time.sleep(0.01)"
    step = run_python(tmp_path, code, 1)
    assert step.exit_code == 124 and len(step.tail) == ws.OUTPUT_TAIL


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat")
        return not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        return False


@pytest.fixture
def lingering(tmp_path: Path) -> Iterator[Callable[..., str]]:
    """Code that starts a long-lived child and notes its id; the child is killed afterwards."""
    note = tmp_path / "pid"

    def code(then: str = "", quiet: bool = False) -> str:
        pipes = ", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL" if quiet else ""
        return (
            "import subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']{pipes})\n"
            f"open({str(note)!r}, 'w').write(str(p.pid))\n{then}"
        )

    yield code
    if note.exists():
        with contextlib.suppress(ProcessLookupError):  # it may be gone already
            os.kill(int(note.read_text()), signal.SIGKILL)


def test_a_hung_command_with_a_child_still_returns(
    tmp_path: Path, lingering: Callable[..., str]
) -> None:
    start = time.monotonic()
    step = run_python(tmp_path, lingering("time.sleep(60)"), 1)
    assert step.exit_code == 124 and time.monotonic() - start < 20


def test_a_finished_command_is_not_reported_as_timed_out_because_of_its_child(
    tmp_path: Path, lingering: Callable[..., str]
) -> None:
    assert run_python(tmp_path, lingering(), 1).exit_code == 0


def test_a_child_left_running_is_stopped_with_its_step(
    tmp_path: Path, lingering: Callable[..., str]
) -> None:
    assert run_python(tmp_path, lingering(quiet=True)).exit_code == 0
    pid, deadline = int((tmp_path / "pid").read_text()), time.monotonic() + 5
    while alive(pid) and time.monotonic() < deadline:  # killed, but it takes a moment to go
        time.sleep(0.02)
    assert not alive(pid)


def test_output_that_is_not_text_still_ends_in_a_result(tmp_path: Path) -> None:
    step = run_python(tmp_path, "import sys; sys.stdout.buffer.write(b'\\xff\\xfe')")
    assert step.exit_code == 0


@pytest.mark.parametrize(
    ("runner", "fail", "error"),
    [
        (ws.run_job, "git init", "git init failed"),
        (ws.run_job, "fetch", "fetch failed"),
        (ws.run_job, "checkout", "checkout failed"),
        (ws.run_job, "venv", "could not make a virtualenv"),
        (ws.run_job, "install", "the project did not install"),
        (ws.run_job, "pytest", "could not install pytest"),
        (ws.run_script, "venv", "could not make a virtualenv"),
        (ws.run_script, "packages", "could not install the packages"),
        (ws.run_script, "git init", "git init failed"),
        (ws.run_script, "fetch", "fetch failed"),
        (ws.run_script, "checkout", "checkout failed"),
        (ws.run_script, "install", "the project did not install"),
    ],
)
def test_a_setup_step_that_fails_ends_the_job_and_names_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: Callable[[ws.SandboxJob, Path], ws.SandboxResult],
    fail: str,
    error: str,
) -> None:
    steps = Steps(lambda repo: (repo / "pyproject.toml").write_text(""), fail=fail)
    monkeypatch.setattr(ws, "_run", steps)
    script = "pass" if runner is ws.run_script else ""
    packages = ["numpy"] if script else []
    job = ws.SandboxJob("https://github.com/a/b", SHA, {}, [], script=script, packages=packages)
    res = runner(job, tmp_path)
    assert (res.ok, res.error, res.before, res.after) == (False, error, None, None)
    assert steps.names[-1].startswith(fail) and not res.fails_before_passes_after
    assert res.summary() == f"setup: failed\nerror: {error}"


# --- fails_before_passes_after --------------------------------------------------------------

CHECK = b"from calc import add\n\n\ndef test_add():\n    assert add(2, 2) == 4\n"
RIGHT = "def add(a, b):\n    return a + b\n"
# Not the same size as RIGHT: with no install between them, the patch lands in the same second as
# the unpacking, and Python would take a same-sized file's cached bytecode for the new one.
WRONG = "def add(a, b):\n    return a - b - 0\n"


def project(calc: str) -> bytes:
    return tarball(("top/calc.py", calc.encode()), ("top/test_calc.py", CHECK))


@pytest.mark.parametrize(
    ("before", "after", "proved"),
    [(WRONG, RIGHT, True), (WRONG, WRONG, False), (RIGHT, RIGHT, False), (RIGHT, WRONG, False)],
    ids=["fail-pass", "fail-fail", "pass-pass", "pass-fail"],
)
def test_fails_before_passes_after_in_all_four_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: str, after: str, proved: bool
) -> None:
    monkeypatch.setattr(ws, "_run", Steps(pytest_runs=True))
    job = archive_job({"calc.py": after}, ["test_calc.py"])
    res = ws.run_job(job, tmp_path / "work", project(before))
    assert res.before is not None and res.after is not None, res.summary()
    assert (res.before.exit_code, res.after.exit_code) == (before == WRONG, after == WRONG)
    assert res.ok is (after == RIGHT) and res.fails_before_passes_after is proved


def test_without_a_run_before_nothing_is_proved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ws, "_run", Steps(pytest_runs=True))
    job = archive_job({"calc.py": RIGHT}, ["test_calc.py"], baseline=False)
    res = ws.run_job(job, tmp_path / "work", project(WRONG))
    assert res.ok and res.before is None and not res.fails_before_passes_after


def test_tests_that_hang_end_the_job_in_a_clear_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ws, "_run", Steps(pytest_runs=True))
    monkeypatch.setattr(ws, "TEST_TIMEOUT_S", 2)
    hang = b"import time\n\n\ndef test_hang():\n    time.sleep(60)\n"
    job = archive_job(tests=["test_hang.py"], baseline=False)
    res = ws.run_job(job, tmp_path / "work", tarball(("top/test_hang.py", hang)))
    assert not res.ok and res.after is not None and res.after.exit_code == 124
    assert "tests with the patch: exit 124\ntimed out after 2s" in res.summary()


def test_a_new_test_file_that_never_ran_before_proves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ws, "_run", Steps(pytest_runs=True))
    job = archive_job({"test_new.py": "def test_nothing():\n    pass\n"}, ["test_new.py"])
    res = ws.run_job(job, tmp_path / "work", project(RIGHT))
    assert res.ok, res.summary()
    assert not res.fails_before_passes_after


def test_a_new_test_that_needs_the_patch_proves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run before has the patch's test and not its fix."""
    monkeypatch.setattr(ws, "_run", Steps(pytest_runs=True))
    test = "from calc import add\n\n\ndef test_add():\n    assert add(2, 2) == 4\n"
    job = archive_job({"calc.py": RIGHT, "test_new.py": test}, ["test_new.py"])
    res = ws.run_job(job, tmp_path / "work", project(WRONG))
    assert res.before is not None and res.before.exit_code == 1, res.summary()
    assert res.fails_before_passes_after


@pytest.mark.parametrize(
    ("code", "proves"), [(0, False), (1, True), (2, True), (4, False), (5, False), (124, False)]
)
def test_what_the_run_before_has_to_say(code: int, proves: bool) -> None:
    before, after = ws.StepResult("before", code, 0.1, ""), ws.StepResult("after", 0, 0.1, "")
    assert ws.SandboxResult("j", True, before, after, []).fails_before_passes_after is proves


@pytest.mark.parametrize("path", ["./.github/workflows/x.yml", "a//b.py", "./a.py", "a/./b.py"])
def test_a_path_written_another_way_is_refused(path: str) -> None:
    with pytest.raises(ValueError, match="not a writable path"):
        archive_job({path: "x"}).validate()


# ---- extras -------------------------------------------------------------------------------


def _tried(root: Path) -> list[str]:
    return [a[-1] for a in ws._install_argvs(root)]


def test_only_extras_the_project_has_are_tried(tmp_path: Path) -> None:
    toml = tmp_path / "pyproject.toml"
    toml.write_text('[project]\nname = "p"\n[project.optional-dependencies]\ndev = ["pytest"]\n')
    assert _tried(tmp_path) == [".[dev]", "."]
    toml.write_text('[project]\nname = "p"\n')
    assert _tried(tmp_path) == ["."]
    unknown = [".[test]", ".[tests]", ".[dev]", "."]
    for text in ('[project]\ndynamic = ["optional-dependencies"]\n', "[tool.x]\n", "not toml"):
        toml.write_text(text)
        assert _tried(tmp_path) == unknown


def test_an_extra_pip_only_warns_about_is_not_taken_for_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done: list[str] = []

    def step(
        name: str, argv: list[str], cwd: Path, timeout: int, env: dict[str, str]
    ) -> ws.StepResult:
        done.append(name)
        if name == "checkout":
            (cwd / "setup.py").write_text("")
        missing = name in ("install .[test]", "install .[tests]")
        said = "WARNING: p 0 does not provide the extra 'test'" if missing else ""
        return ws.StepResult(name, 0, 0.0, said)

    monkeypatch.setattr(ws, "_run", step)
    job = ws.SandboxJob("https://github.com/o/r", SHA, {}, ["tests/test_a.py"])
    assert ws.run_job(job, tmp_path / "a").ok
    script = ws.SandboxJob("https://github.com/o/r", SHA, {}, [], script="print(1)")
    assert ws.run_script(script, tmp_path / "b").ok
    assert [n for n in done if n.startswith("install ")] == [
        "install .[test]", "install .[tests]", "install .[dev]",
    ] * 2  # fmt: skip


# --- the job file, the wait and the result ---------------------------------------------------


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_nothing_runs_when_the_parent_cannot_be_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command could read this process's environment, with its tokens, from /proc."""

    class Libc:
        def prctl(self, *_: object) -> int:
            return -1

    started: list[object] = []
    monkeypatch.setattr(ws.ctypes, "CDLL", lambda *_, **__: Libc())
    monkeypatch.setattr(ws.subprocess, "Popen", lambda *a, **__: started.append(a))
    with pytest.raises(OSError, match="could not protect"):
        ws._run("step", [sys.executable, "-c", ""], tmp_path, 20, {})
    assert started == []


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"extras": "dev; rm"}, "extras must be names"),
        ({"extras": "dev,"}, "extras must be names"),
        ({"archive": "jobs/../other.tar.gz"}, "archive must be"),
        ({"packages": ["requests"], "script": "1"}, "packages must be from"),
        ({"script": "1"}, "takes no archive"),
        ({"script": "1", "archive": "", "files": {"a.py": "x"}}, "takes no archive and no patch"),
        ({"script": "1", "archive": ""}, "no commit and no tests"),
        ({"script": "1", "archive": "", "sha": "", "tests": ["tests/test_a.py"]}, "no commit"),
    ],
)
def test_a_job_that_mixes_two_kinds_or_names_odd_things_is_refused(
    change: dict[str, object], why: str
) -> None:
    archive_job().validate()
    archive_job(extras="dev,test").validate()
    ws.SandboxJob("", "", {}, [], script="1", packages=sorted(ws.SCRIPT_PACKAGES)).validate()
    job = archive_job()
    for name, value in change.items():
        setattr(job, name, value)
    with pytest.raises(ValueError, match=why):
        job.validate()


class Shelf(dict[str, bytes]):
    """The sandbox bucket."""

    def put(self, name: str, data: bytes) -> None:
        self[name] = data


def test_an_odd_job_is_refused_before_anything_is_written_or_started(tmp_path: Path) -> None:
    odd, shelf = archive_job({"../x.py": ""}), Shelf()
    cloud = ws.CloudRunSandbox(
        bucket=shelf, project="p", region="r", bucket_name="b", http=object()
    )
    for go in (partial(ws.run_job, odd, tmp_path), partial(ws.run_script, odd, tmp_path),
               partial(cloud.start, odd)):  # fmt: skip
        with pytest.raises(ValueError, match="not a writable path"):
            go()
    assert not shelf and not list(tmp_path.iterdir())


def test_the_local_runner_hands_over_the_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AVATAR_WORKSHOP_LOCAL_SANDBOX", "1")
    got: list[tuple[object, ...]] = []

    def runner(job: ws.SandboxJob, folder: Path, *rest: object) -> ws.SandboxResult:
        got.append((folder.is_dir(), *rest))
        return ws.SandboxResult(job.id, True, None, None, [])

    ws.LocalSandbox(runner=runner, bucket=Shelf({ARCHIVE: b"tar"})).run(archive_job())
    ws.LocalSandbox(runner=runner).run(archive_job())
    clone = ws.SandboxJob("https://github.com/a/b", SHA, {}, [])
    ws.LocalSandbox(runner=runner, bucket=Shelf()).run(clone)
    assert got == [(True, b"tar"), (True, None), (True,)]


def test_the_job_in_the_cloud_writes_its_result_whatever_happens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, shelf = archive_job(), Shelf()
    with pytest.raises(FileNotFoundError, match=f"jobs/{job.id}.json"):
        ws.sandbox_main(f"gs://b/jobs/{job.id}.json", shelf, tmp_path / "work")
    shelf.put(f"jobs/{job.id}.json", json.dumps(asdict(job)).encode())
    # The archive never came.
    ws.sandbox_main(f"gs://b/jobs/{job.id}.json", shelf, tmp_path / "work")
    assert json.loads(shelf[f"results/{job.id}.json"])["error"] == "the archive was not found"

    def broken(*_: object) -> None:
        raise MemoryError("no room")

    monkeypatch.setattr(ws, "run_job", broken)
    ws.sandbox_main(f"gs://b/jobs/{job.id}.json", shelf, tmp_path / "work")
    assert json.loads(shelf[f"results/{job.id}.json"])["error"] == "MemoryError: no room"


def test_a_result_is_waited_for_and_not_for_ever(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(ws.time, "monotonic", lambda: clock[0])

    class Http:
        def post(self, *_: object, **__: object) -> object:
            return object()

    def go(shelf: Shelf, ready_at: float) -> tuple[ws.SandboxResult, list[float]]:
        waits: list[float] = []
        clock[0] = 0.0

        def sleep(s: float) -> None:
            waits.append(s)
            clock[0] += s
            if clock[0] >= ready_at:
                done = ws.SandboxResult(job.id, True, None, None, [])
                shelf.put(f"results/{job.id}.json", json.dumps(asdict(done)).encode())

        box = ws.CloudRunSandbox(bucket=shelf, project="p", region="r", bucket_name="b",
                                 wait_s=60, http=Http(), sleep=sleep)  # fmt: skip
        return box.run(job), waits

    job = archive_job()
    found, waits = go(Shelf(), ready_at=30)
    assert found.ok and waits == [15, 15]
    late, waits = go(Shelf(), ready_at=90)
    assert (late.ok, late.error, sum(waits)) == (False, "no result in time", 60)
