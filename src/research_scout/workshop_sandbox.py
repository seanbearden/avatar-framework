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
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

OUTPUT_TAIL = 6000  # characters of each step's output kept
INSTALL_TIMEOUT_S = 600
TEST_TIMEOUT_S = 600
_SAFE_TEST = re.compile(r"^[A-Za-z0-9_./-]+\.py(::[A-Za-z0-9_\[\]-]+)?$")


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

    def validate(self) -> None:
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
            if not _SAFE_TEST.match(t) or ".." in t.split("/"):
                raise ValueError(f"not a test path: {t!r}")
        for p in self.files:
            if p.startswith("/") or ".." in p.split("/") or p.startswith(".github/"):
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

    @property
    def fails_before_passes_after(self) -> bool:
        return bool(self.ok and self.before is not None and self.before.exit_code != 0)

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
        )


class Sandbox(Protocol):
    def run(self, job: SandboxJob) -> SandboxResult: ...


# ---- inside the sandbox ------------------------------------------------------------------


def _run(name: str, argv: list[str], cwd: Path, timeout: int, env: dict[str, str]) -> StepResult:
    t0 = time.monotonic()
    try:
        p = subprocess.run(  # noqa: S603 - argv built here, never from the model
            argv,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out, code = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else ""
        out, code = (
            f"timed out after {timeout}s\n{exc.stdout if isinstance(exc.stdout, str) else partial}",
            124,
        )
    return StepResult(name, code, round(time.monotonic() - t0, 1), str(out)[-OUTPUT_TAIL:])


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
    env["PATH"] = f"{venv / 'bin'}:{env.get('PATH', '/usr/bin:/bin')}"
    env["VIRTUAL_ENV"] = str(venv)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _install_argvs(root: Path) -> list[list[str]]:
    """Install the project and pytest. Extras are tried in order and the first that works wins,
    so the order is: test extras, dev extras, plain."""
    if (root / "pyproject.toml").exists() or (root / "setup.py").exists():
        return [
            ["python", "-m", "pip", "install", "-q", "-e", ".[test]"],
            ["python", "-m", "pip", "install", "-q", "-e", ".[tests]"],
            ["python", "-m", "pip", "install", "-q", "-e", ".[dev]"],
            ["python", "-m", "pip", "install", "-q", "-e", "."],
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
        if step.exit_code == 0:
            installed = True
            break
    if not installed and argvs:
        return failed("the project did not install")
    step = _run("pytest", ["python", "-m", "pip", "install", "-q", "pytest"], root, 300, env)
    setup.append(step)
    if step.exit_code != 0:
        return failed("could not install pytest")

    pytest = ["python", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *job.tests]
    before = None
    if job.baseline:
        before = _run("tests before", pytest, root, TEST_TIMEOUT_S, env)
    for path, content in job.files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    after = _run("tests after", pytest, root, TEST_TIMEOUT_S, env)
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

    def run(self, job: SandboxJob) -> SandboxResult:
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
        if getattr(r, "status_code", 200) >= 300:
            return SandboxResult(job.id, False, None, None, [], f"could not start: {r.status_code}")
        deadline = time.monotonic() + self.wait_s
        while time.monotonic() < deadline:
            raw = self.bucket.get(f"results/{job.id}.json")
            if raw:
                return SandboxResult.from_dict(json.loads(raw))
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
        archive = bucket.get(job.archive) if job.archive else None
        result = run_job(job, workdir, archive)
    except Exception as exc:  # noqa: BLE001 - the caller needs a result either way
        result = SandboxResult(job.id, False, None, None, [], f"{type(exc).__name__}: {exc}")
    bucket.put(f"results/{job.id}.json", json.dumps(asdict(result)).encode())
    return result
