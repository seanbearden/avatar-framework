"""Where other people's code runs: never in the process that holds the avatar's keys.

The workshop's fix loop holds a model key and a GitHub token. A project's tests are code written
by strangers, and running them is running that code. So the loop never runs them itself: it
writes a job (repository, commit, the edited files, which tests) to the sandbox bucket and
starts the `avatar-workshop-sandbox` Cloud Run job, whose service account can do nothing but
read that job and write its result. No secret is mounted there. The loop reads the result back.

`run_job` is the part that executes inside the sandbox. It also backs `LocalSandbox`, which runs
it in a temporary directory on this machine for tests and development; that is not a sandbox and
says so.

What a job runs is decided here, not by the model: install the project (pip, in a fresh venv),
then `python -m pytest` on test files that exist in the repository. The model only chooses which
test files. It cannot name a command.

The follow-through (follow.py) uses the same sandbox for one more kind of job, a script: a short
Python program the avatar wrote to try one claim, or to use one project the way its README says.
`run_script` runs it in the same place with the same nothing to steal, and hands back what it
printed. There `before` is the project's own tests and `after` is the script.
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any, Protocol
from urllib.parse import urlsplit, urlunsplit

OUTPUT_TAIL = 6000  # characters of each step's output kept
INSTALL_TIMEOUT_S = 600
TEST_TIMEOUT_S = 600
# A script job has to end inside the sandbox job's 1,500 seconds (infra/workshop.tf), installs
# and the project's own tests included.
SCRIPT_TIMEOUT_S = 600
SCRIPT_INSTALL_TIMEOUT_S = 180  # per attempt; there are up to four
SCRIPT_TESTS_TIMEOUT_S = 180
SCRIPT_PACKAGES = frozenset({"numpy", "scipy"})
_SAFE_TEST = re.compile(r"^[A-Za-z0-9_./-]+\.py(::[A-Za-z0-9_\[\]-]+)*$")
_NO_EXTRA = "does not provide the extra"  # pip's warning, and it still exits 0
_PR_SET_DUMPABLE, _PR_CAPBSET_DROP = 4, 24  # Linux prctl options
# CAP_SYS_PTRACE, CAP_SYS_ADMIN, CAP_PERFMON: with any of these, root reads every process.
_LOOKS_INTO_OTHERS = (19, 21, 38)


def runnable(test: str) -> bool:
    """A test file, or one test in it: tests/test_x.py::TestClass::test_name."""
    return bool(_SAFE_TEST.match(test)) and ".." not in test.split("/")


@dataclass
class SandboxJob:
    clone_url: str
    sha: str
    files: dict[str, str]  # path -> full new content (the patch)
    tests: list[str]  # test files (or file::test) to run, existing or added by the patch
    baseline: bool = True  # also run the tests before the patch, to show they fail without it
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # The skill builder (skillsmith.py) tests against the avatar's own private repository, which
    # the sandbox cannot clone: the caller puts a tarball of it at `archive` in the sandbox
    # bucket instead, installs these extras, and reuses the image's packages (system_site).
    archive: str = ""
    extras: str = ""
    system_site: bool = False
    tidy: bool = False  # format the patch, and lint and type-check it, as CI will (skillsmith.py)
    # A script job (follow.py): the program to run, and what to install for it. With a
    # `clone_url` the project is installed first; without one the script stands alone.
    script: str = ""
    packages: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not set(self.packages) <= SCRIPT_PACKAGES:
            raise ValueError(f"packages must be from {sorted(SCRIPT_PACKAGES)}")
        if self.script and (self.archive or self.files):
            raise ValueError("a script job takes no archive and no patch")
        if self.script and not self.clone_url:
            if self.sha or self.tests:
                raise ValueError("a script on its own has no commit and no tests")
            return
        if self.archive:
            if not re.fullmatch(r"jobs/[0-9a-f]{32}\.tar\.gz", self.archive):
                raise ValueError("archive must be jobs/<id>.tar.gz in the sandbox bucket")
        elif not re.match(r"^https://github\.com/[\w.-]+/[\w.-]+(\.git)?$", self.clone_url):
            raise ValueError("clone_url must be a github.com repository")
        if self.extras and not re.fullmatch(r"[a-z0-9]+(,[a-z0-9]+)*", self.extras):
            raise ValueError("extras must be names separated by commas")
        if not re.fullmatch(r"[0-9a-f]{40}", self.sha):
            raise ValueError("sha must be a full commit id")
        for t in self.tests:
            if not runnable(t):
                raise ValueError(f"not a test path: {t!r}")
        for p in self.files:
            parts = p.split("/")
            if {"", ".", ".."} & set(parts) or parts[0] == ".github":
                raise ValueError(f"not a writable path: {p!r}")


@dataclass
class StepResult:
    name: str
    exit_code: int
    seconds: float
    tail: str


@dataclass
class SandboxResult:
    job_id: str
    ok: bool  # setup worked and the tests pass with the patch
    before: StepResult | None  # tests without the patch (None if not run)
    after: StepResult | None
    setup: list[StepResult]
    error: str = ""
    tidied: dict[str, str] = field(default_factory=dict)  # path -> the text as ruff formats it

    @property
    def fails_before_passes_after(self) -> bool:
        """Only a test that ran and failed (pytest's 1), or could not be imported (2), counts.
        One that was not found (4, 5) or ran out of time says nothing about the patch."""
        return bool(self.ok and self.before is not None and self.before.exit_code in (1, 2))

    def summary(self) -> str:
        lines = [f"setup: {'ok' if all(s.exit_code == 0 for s in self.setup) else 'failed'}"]
        if self.error:
            lines.append(f"error: {self.error}")
        for label, step in (("before the patch", self.before), ("with the patch", self.after)):
            if step is not None:
                lines.append(f"tests {label}: exit {step.exit_code}\n{step.tail[-2500:]}")
        return "\n".join(lines)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SandboxResult:
        def step(x: dict[str, Any] | None) -> StepResult | None:
            return StepResult(**x) if x else None

        return cls(
            job_id=d["job_id"],
            ok=bool(d["ok"]),
            before=step(d.get("before")),
            after=step(d.get("after")),
            setup=[StepResult(**s) for s in d.get("setup", [])],
            error=d.get("error", ""),
            tidied={str(k): str(v) for k, v in (d.get("tidied") or {}).items()},
        )


class Sandbox(Protocol):
    def run(self, job: SandboxJob) -> SandboxResult: ...


# ---- inside the sandbox ------------------------------------------------------------------


def _tail(f: IO[bytes]) -> str:
    size = f.seek(0, os.SEEK_END)
    f.seek(max(0, size - 4 * OUTPUT_TAIL))
    return f.read().decode("utf-8", "replace")


def _run(name: str, argv: list[str], cwd: Path, timeout: int, env: dict[str, str]) -> StepResult:
    """One command and whatever it started: they end together. Its output goes to files, so a
    child that keeps them open holds nothing up, and a flood is never read whole."""
    t0 = time.monotonic()
    if sys.platform == "linux":
        # A clean child environment does not hide /proc/<parent>/environ. Keep the parent
        # non-dumpable after the command exits too, in case a descendant outlives it.
        libc = ctypes.CDLL(None, use_errno=True)
        zero = ctypes.c_ulong(0)
        if libc.prctl(_PR_SET_DUMPABLE, zero, zero, zero, zero) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"could not protect the parent environment: {os.strerror(err)}")
        # Root may read any process, flag or not. What it starts from here on goes without the
        # rights that let it. Refused to everyone else, who never had them.
        for right in _LOOKS_INTO_OTHERS:
            libc.prctl(_PR_CAPBSET_DROP, ctypes.c_ulong(right), zero, zero, zero)
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        p = subprocess.Popen(  # noqa: S603 - argv built here, never from the model
            argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr, start_new_session=True
        )
        late = ""
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            late, code = f"timed out after {timeout}s\n", 124
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        out = late + _tail(stdout) + _tail(stderr)
    return StepResult(name, code, round(time.monotonic() - t0, 1), out[-OUTPUT_TAIL:])


def _without_login(value: str) -> str:
    """A URL without the user name and password that may be written into it."""
    u = urlsplit(value)
    return urlunsplit(u._replace(netloc=u.netloc.rpartition("@")[2]))


def _clean_env(venv: Path) -> dict[str, str]:
    """Nothing from the parent environment but what a build needs. No tokens, no keys. Proxy and
    certificate settings are kept so pip can reach the package index where one is required."""
    keep = {
        "HOME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "PATH",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
        "https_proxy",
        "http_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "PIP_CERT",
        "PIP_INDEX_URL",
    }
    env = {k: v for k, v in os.environ.items() if k in keep}
    for k in env:
        if k == "PIP_INDEX_URL" or k.upper() in ("HTTP_PROXY", "HTTPS_PROXY"):
            env[k] = _without_login(env[k])
    env["PATH"] = f"{venv / 'bin'}:{env.get('PATH', '/usr/bin:/bin')}"
    env["VIRTUAL_ENV"] = str(venv)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _extras(root: Path) -> set[str] | None:
    """The extras pyproject.toml lists, or None when they are said somewhere else."""
    try:
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        if "optional-dependencies" in project.get("dynamic", []):
            return None
        return {str(e).lower() for e in project.get("optional-dependencies", {})}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _installed(step: StepResult) -> bool:
    """pip only warns about an extra that does not exist and installs the rest: not that one."""
    return step.exit_code == 0 and _NO_EXTRA not in step.tail


def _install_argvs(root: Path) -> list[list[str]]:
    """Install the project and pytest. Extras are tried in order and the first that works wins,
    so the order is: test extras, dev extras, plain. Extras the project plainly does not have are
    left out."""
    if (root / "pyproject.toml").exists() or (root / "setup.py").exists():
        extras = ["test", "tests", "dev"]
        if (named := _extras(root)) is not None:
            extras = [e for e in extras if e in named]
        return [
            ["python", "-m", "pip", "install", "-q", "-e", where]
            for where in (*(f".[{e}]" for e in extras), ".")
        ]
    for req in ("requirements-dev.txt", "requirements-test.txt", "requirements.txt"):
        if (root / req).exists():
            return [["python", "-m", "pip", "install", "-q", "-r", req]]
    return []


def _unpack(data: bytes, root: Path) -> None:
    """A GitHub tarball (one top folder) into `root`, refusing links and paths that escape."""
    root.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            parts = m.name.split("/")[1:]
            if not parts or not parts[0]:
                continue
            if m.issym() or m.islnk() or ".." in parts or m.name.startswith("/"):
                raise ValueError(f"unsafe archive member {m.name!r}")
            dest = root.joinpath(*parts)
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(m)
                if src is not None:
                    dest.write_bytes(src.read())


def _write(root: Path, files: dict[str, str]) -> None:
    """The patch, into the checkout and nowhere else: the project may have brought links."""
    inside = root.resolve()
    for path, content in files.items():
        dest = root / path
        if not dest.resolve().is_relative_to(inside):
            raise ValueError(f"{path!r} leads out of the repository through a link")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


def _tidy(files: dict[str, str], root: Path, env: dict[str, str]) -> tuple[StepResult, bool]:
    """Format these Python files in place, then what CI asks of them beyond the tests, with the
    versions CI uses. (the step that says what is wrong, whether all is well)"""
    py = [p for p in files if p.endswith(".py")]
    lock = root / "requirements" / "ci.lock"
    pins = re.findall(r"^((?:ruff|mypy)==[\w.]+)", lock.read_text() if lock.exists() else "", re.M)
    steps = [
        *([["pip", "install", "-q", *pins]] if pins else []),
        ["ruff", "format", "-q", *py],
        ["ruff", "check", "-q", *py],
        ["mypy", *[p for p in py if p.startswith("src/")]],
    ]
    step = StepResult("tidy", 0, 0.0, "")
    for argv in steps:
        step = _run("tidy", ["python", "-m", *argv], root, 300, env)
        if step.exit_code != 0:
            return step, False
    return step, True


def run_job(job: SandboxJob, workdir: Path, archive: bytes | None = None) -> SandboxResult:
    job.validate()
    root = workdir / "repo"
    venv = workdir / "venv"
    setup: list[StepResult] = []
    env = _clean_env(venv)
    git_env = {**env, "PATH": os.environ.get("PATH", "/usr/bin:/bin")}

    def failed(msg: str) -> SandboxResult:
        return SandboxResult(job.id, False, None, None, setup, msg)

    if job.archive:
        if archive is None:
            return failed("the archive was not found")
        try:
            _unpack(archive, root)
        except (ValueError, tarfile.TarError) as exc:
            return failed(f"bad archive: {exc}")
    else:
        root.mkdir(parents=True)
    for name, argv in (
        ()
        if job.archive
        else (
            ("git init", ["git", "init", "-q"]),
            ("fetch", ["git", "fetch", "-q", "--depth", "1", job.clone_url, job.sha]),
            ("checkout", ["git", "checkout", "-q", "FETCH_HEAD"]),
        )
    ):
        step = _run(name, argv, root, 300, git_env)
        setup.append(step)
        if step.exit_code != 0:
            return failed(f"{name} failed")

    venv_argv = [sys.executable, "-m", "venv", str(venv)]
    if job.system_site:
        venv_argv.insert(3, "--system-site-packages")
    step = _run("venv", venv_argv, workdir, 120, git_env)
    setup.append(step)
    if step.exit_code != 0:
        return failed("could not make a virtualenv")
    installed = False
    argvs = (
        [["python", "-m", "pip", "install", "-q", "-e", f".[{job.extras}]"]]
        if job.extras
        else _install_argvs(root)
    )
    for argv in argvs:
        step = _run("install " + argv[-1], argv, root, INSTALL_TIMEOUT_S, env)
        setup.append(step)
        if _installed(step):
            installed = True
            break
    if not installed and argvs:
        return failed("the project did not install")
    step = _run("pytest", ["python", "-m", "pip", "install", "-q", "pytest"], root, 300, env)
    setup.append(step)
    if step.exit_code != 0:
        return failed("could not install pytest")

    pytest = ["python", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *job.tests]
    chosen = {t.split("::")[0] for t in job.tests}
    before = None
    try:
        if job.baseline:
            # With the patch's own tests, without the rest of it: that is what they have to show.
            _write(root, {p: text for p, text in job.files.items() if p in chosen})
            before = _run("tests before", pytest, root, TEST_TIMEOUT_S, env)
        _write(root, job.files)
    except ValueError as exc:
        return failed(str(exc))
    tidied: dict[str, str] = {}
    if job.tidy:  # before the patch's own code has run
        step, fine = _tidy(job.files, root, env)
        if not fine:
            return SandboxResult(job.id, False, before, step, setup)
        tidied = {p: (root / p).read_text("utf-8") for p in job.files if p.endswith(".py")}
    after = _run("tests after", pytest, root, TEST_TIMEOUT_S, env)
    return SandboxResult(job.id, after.exit_code == 0, before, after, setup, tidied=tidied)


def run_script(job: SandboxJob, workdir: Path) -> SandboxResult:
    """A script job: the project if there is one, its own tests, then the script."""
    job.validate()
    root = workdir / "repo"
    root.mkdir(parents=True)
    venv = workdir / "venv"
    env = _clean_env(venv)
    git_env = {**env, "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    setup: list[StepResult] = []

    def failed(msg: str) -> SandboxResult:
        return SandboxResult(job.id, False, None, None, setup, msg)

    def did(name: str, argv: list[str], where: Path, limit: int, use: dict[str, str]) -> bool:
        setup.append(_run(name, argv, where, limit, use))
        return setup[-1].exit_code == 0

    if not did("venv", [sys.executable, "-m", "venv", str(venv)], workdir, 120, git_env):
        return failed("could not make a virtualenv")
    pip = ["python", "-m", "pip", "install", "-q"]
    if job.packages and not did("packages", [*pip, *sorted(job.packages)], root, 300, env):
        return failed("could not install the packages")
    before = None
    if job.clone_url:
        for name, argv in (
            ("git init", ["git", "init", "-q"]),
            ("fetch", ["git", "fetch", "-q", "--depth", "1", job.clone_url, job.sha]),
            ("checkout", ["git", "checkout", "-q", "FETCH_HEAD"]),
        ):
            if not did(name, argv, root, 300, git_env):
                return failed(f"{name} failed")
        argvs = _install_argvs(root)
        if not argvs:
            return failed("the project has nothing to install with pip")
        if not any(
            did("install " + a[-1], a, root, SCRIPT_INSTALL_TIMEOUT_S, env)
            and _installed(setup[-1])
            for a in argvs
        ):
            return failed("the project did not install")
        if job.tests and did("pytest", [*pip, "pytest"], root, 180, env):
            tests = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *job.tests]
            before = _run("the project's tests", tests, root, SCRIPT_TESTS_TIMEOUT_S, env)
    # Outside the checkout, so nothing in the project is imported by standing next to it.
    alone = workdir / "script"
    alone.mkdir()
    (alone / "try.py").write_text(job.script, encoding="utf-8")
    after = _run("script", ["python", "-I", "try.py"], alone, SCRIPT_TIMEOUT_S, env)
    return SandboxResult(job.id, after.exit_code == 0, before, after, setup)


# ---- the caller's side --------------------------------------------------------------------


class LocalSandbox:
    """Runs a job on this machine. Not isolated: for tests and for development only. It refuses
    unless AVATAR_WORKSHOP_LOCAL_SANDBOX=1, so a misconfigured cloud job cannot fall back to it."""

    def __init__(self, *, runner: Any = run_job, bucket: Any = None) -> None:
        if os.environ.get("AVATAR_WORKSHOP_LOCAL_SANDBOX") != "1":
            raise RuntimeError(
                "LocalSandbox runs other people's code on this machine; "
                "set AVATAR_WORKSHOP_LOCAL_SANDBOX=1 if that is what you want"
            )
        self._runner = runner
        self.bucket = bucket  # where archive jobs' tarballs are (skill builder), if any

    def run(self, job: SandboxJob) -> SandboxResult:
        with tempfile.TemporaryDirectory(prefix="workshop-") as tmp:
            try:
                if job.archive:
                    data = self.bucket.get(job.archive) if self.bucket is not None else None
                    return self._runner(job, Path(tmp), data)  # type: ignore[no-any-return]
                if job.script:
                    return run_script(job, Path(tmp))
                return self._runner(job, Path(tmp))  # type: ignore[no-any-return]
            finally:
                shutil.rmtree(tmp, ignore_errors=True)


class CloudRunSandbox:
    """Starts the sandbox job with the job file as an argument and waits for its result."""

    def __init__(
        self,
        *,
        bucket: Any,  # vision.GcsBlobs-like: put(name, bytes), get(name) -> bytes | None
        project: str,
        region: str,
        job_name: str = "avatar-workshop-sandbox",
        bucket_name: str,
        wait_s: float = 1500.0,
        http: Any = None,
        sleep: Any = time.sleep,
    ) -> None:
        self.bucket, self.bucket_name = bucket, bucket_name
        self.url = f"https://run.googleapis.com/v2/projects/{project}/locations/{region}/jobs/{job_name}:run"
        self.wait_s, self._sleep = wait_s, sleep
        self._http = http

    def _session(self) -> Any:
        if self._http is not None:
            return self._http
        import google.auth  # comes with google-cloud-storage
        from google.auth.transport.requests import AuthorizedSession

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        return AuthorizedSession(creds)  # type: ignore[no-untyped-call,unused-ignore]

    def start(self, job: SandboxJob) -> str:
        """Start the job and do not wait. Returns why it could not start, or ""."""
        job.validate()
        name = f"jobs/{job.id}.json"
        self.bucket.put(name, json.dumps(asdict(job)).encode())
        r = self._session().post(
            self.url,
            json={
                "overrides": {
                    "containerOverrides": [
                        {"args": ["workshop-sandbox", f"gs://{self.bucket_name}/{name}"]}
                    ]
                }
            },
        )
        code = getattr(r, "status_code", 200)
        return f"could not start: {code}" if code >= 300 else ""

    def result(self, job_id: str) -> SandboxResult | None:
        """What a started job wrote, or None while it has written nothing."""
        raw = self.bucket.get(f"results/{job_id}.json")
        return SandboxResult.from_dict(json.loads(raw)) if raw else None

    def run(self, job: SandboxJob) -> SandboxResult:
        if why := self.start(job):
            return SandboxResult(job.id, False, None, None, [], why)
        deadline = time.monotonic() + self.wait_s
        while time.monotonic() < deadline:
            if (found := self.result(job.id)) is not None:
                return found
            self._sleep(15)
        return SandboxResult(job.id, False, None, None, [], "no result in time")


def sandbox_main(job_uri: str, bucket: Any, workdir: Path) -> SandboxResult:
    """Entry point inside the sandbox container: read the job, run it, write the result."""
    name = job_uri.split("/", 3)[3] if job_uri.startswith("gs://") else job_uri
    raw = bucket.get(name)
    if raw is None:
        raise FileNotFoundError(name)
    job = SandboxJob(**json.loads(raw))
    try:
        if job.script:
            result = run_script(job, workdir)
        else:
            archive = bucket.get(job.archive) if job.archive else None
            result = run_job(job, workdir, archive)
    except Exception as exc:  # noqa: BLE001 - the caller needs a result either way
        result = SandboxResult(job.id, False, None, None, [], f"{type(exc).__name__}: {exc}")
    bucket.put(f"results/{job.id}.json", json.dumps(asdict(result)).encode())
    return result
