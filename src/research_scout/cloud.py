"""Cloud persistence for the library: one SQLite file in a Cloud Storage bucket.

Why a file in a bucket and not BigQuery as the system of record: the scout writes row at a time
(upserts, cursors, single judgements), which SQLite does well and BigQuery does badly (DML
quotas, no cheap point updates). With one scheduled writer a file is enough. BigQuery is the
right place for *analysis* of the library and can be added as a read-only mirror loaded from
this file.

Safety against lost updates: the download records the object's generation and the upload is
conditional on it (`if_generation_match`). If anything else wrote the library in between, the
upload is refused and the job fails loudly instead of overwriting. Object versioning on the
bucket (see infra/) keeps earlier generations for rollback.

That refusal is the last line, not the plan. There are eight scheduled writers now, and most
of them save once, at the end, after their pushes and pull requests have gone out. A refused
save then loses the record of what was sent, and the next run sends it again. So each writer
first takes the library's turn (`LibraryTurn`): one small object in the same bucket that says
who is working on the library and until when. A job that finds it taken waits a little and
otherwise does nothing this time, before it has fetched, spent or sent anything.
"""

from __future__ import annotations

import json
import signal
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any, Protocol

LIBRARY_OBJECT = "library.sqlite"
TURN_OBJECT = "library.turn"
# A turn outlives its holder's timeout by this much, so a job that is still inside its last
# upload is never taken for dead.
TURN_GRACE_S = 60.0
# Per job: how long it may hold the library (its Cloud Run timeout in infra/, which a test
# keeps equal) and how long it waits for another job to finish before it gives this run up.
# The waits are short next to the timeouts: an hourly job that finds the library busy loses
# nothing by coming back in an hour.
TURNS: dict[str, tuple[float, float]] = {
    "scout": (1800.0, 300.0),
    "deliver": (300.0, 120.0),
    "notebook": (600.0, 120.0),
    "vision": (600.0, 30.0),
    "peers": (600.0, 120.0),
    "interview": (600.0, 60.0),
    "workshop": (3600.0, 300.0),
    "skills": (3600.0, 300.0),
    "follow": (900.0, 120.0),
    "expedition": (300.0, 60.0),
}


class LibraryConflict(RuntimeError):
    """The library object changed in the bucket while this run was working on its copy."""


class LibraryBusy(LibraryConflict):
    """Another job is working on the library and did not finish within this job's wait."""


class ObjectStore(Protocol):
    def download(self, name: str, dest: Path) -> int | None:
        """Download to `dest`. Return the object's generation, or None if it does not exist."""

    def upload(self, name: str, src: Path, *, if_generation_match: int | None) -> int:
        """Upload `src`. With a generation, succeed only if the object is still at it (0 means
        "only if absent"); raise LibraryConflict otherwise. None uploads unconditionally."""

    def exists(self, name: str) -> bool: ...

    def list(self, prefix: str) -> list[str]:
        """Names of the objects under `prefix`, sorted."""


DOWNLOAD_TRIES = 4

# The mark that a conditional write leaves in its object's metadata. The clients of Google and
# Amazon send an upload again when no answer comes. If the first try had arrived all the same,
# the second finds its object in the way and is refused as if somebody else had written it. The
# mark tells the two apart; the content cannot, since two services may claim with the same bytes.
WRITE_MARK = "write"


def own_write(bucket: Any, name: str, mark: str) -> int | None:
    """After a refused write to a Google bucket: the object's generation if that very write made
    it, or None if somebody else did or this account may not look."""
    try:
        blob = bucket.get_blob(name)
        if blob is not None and (blob.metadata or {}).get(WRITE_MARK) == mark:
            return int(blob.generation)
    except Exception as exc:  # noqa: BLE001 - then the refusal stands
        print(f"a refused write not looked up: {type(exc).__name__}", file=sys.stderr)
    return None


class GcsStore:
    def __init__(self, bucket: str) -> None:
        from google.cloud import storage  # optional dependency: pip install avatar[gcp]

        self._bucket = storage.Client().bucket(bucket)

    def download(self, name: str, dest: Path) -> int | None:
        from google.api_core.exceptions import NotFound, PreconditionFailed

        # The object can be replaced between the look and the read. The bytes must be the
        # generation returned, so the read is pinned to it, and a miss is simply read again.
        for _ in range(DOWNLOAD_TRIES):
            blob = self._bucket.get_blob(name)
            if blob is None:
                return None
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                blob.download_to_filename(str(dest), if_generation_match=blob.generation)
            except (PreconditionFailed, NotFound):
                continue
            return int(blob.generation)
        raise LibraryConflict(f"{name} kept changing in the bucket while it was being read")

    def upload(self, name: str, src: Path, *, if_generation_match: int | None) -> int:
        from google.api_core.exceptions import PreconditionFailed

        blob, mark = self._bucket.blob(name), uuid.uuid4().hex
        if if_generation_match is not None:
            blob.metadata = {WRITE_MARK: mark}
        try:
            blob.upload_from_filename(str(src), if_generation_match=if_generation_match)
        except PreconditionFailed as exc:
            if (generation := own_write(self._bucket, name, mark)) is not None:
                return generation
            raise LibraryConflict(f"{name} changed in the bucket during this run") from exc
        return int(blob.generation)

    def exists(self, name: str) -> bool:
        return self._bucket.get_blob(name) is not None

    def list(self, prefix: str) -> list[str]:
        return sorted(b.name for b in self._bucket.list_blobs(prefix=prefix))


class LibraryTurn:
    """An ObjectStore that takes the library's turn before it hands the library out.

    Everything is passed through to the store inside. The first download of the library
    takes the turn (so a job that is stopped or switched off never takes it), and leaving
    the `with` block gives it back. The turn is one object, written only on the condition
    that nobody else wrote it in between, so two jobs can never both hold it.

    `at_save` is for a job that is safe against a refused save and must not wait to start
    (vision: the owner is waiting for what a photo says, and an unsaved result stays in its inbox
    for the next run). It reads without the turn and takes it only to save, so that it does
    not save into the middle of a job that is not safe.

    A holder that dies without giving it back (killed at its timeout) is passed over once
    its time is up: `hold_s` is the job's own timeout, so by then it cannot still be working.
    """

    def __init__(
        self,
        inner: ObjectStore,
        who: str,
        *,
        hold_s: float | None = None,
        wait_s: float | None = None,
        poll_s: float = 5.0,
        at_save: bool = False,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        hold, wait = TURNS[who] if who in TURNS else (600.0, 60.0)
        self.inner = inner
        self.who = who
        self.hold_s = hold if hold_s is None else hold_s
        self.wait_s = wait if wait_s is None else wait_s
        self.poll_s = poll_s
        self.at_save = at_save
        self._clock = clock
        self._sleep = sleep
        self._token = uuid.uuid4().hex
        self._generation: int | None = None  # of the turn object while this job holds it
        self._old_sigterm: Any = None

    # ---- the store inside ----------------------------------------------------------------

    def download(self, name: str, dest: Path) -> int | None:
        if name == LIBRARY_OBJECT and not self.at_save:
            self.take()
        return self.inner.download(name, dest)

    def upload(self, name: str, src: Path, *, if_generation_match: int | None) -> int:
        if name == LIBRARY_OBJECT:
            self.take()  # already held, except by a job that takes it only to save
        return self.inner.upload(name, src, if_generation_match=if_generation_match)

    def exists(self, name: str) -> bool:
        return self.inner.exists(name)

    def list(self, prefix: str) -> list[str]:
        return self.inner.list(prefix)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)  # read/write and the like, where the store has them

    # ---- the turn ------------------------------------------------------------------------

    @property
    def held(self) -> bool:
        return self._generation is not None

    def _write(self, body: dict[str, Any], generation: int) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turn.json"
            path.write_text(json.dumps(body, sort_keys=True), encoding="utf-8")
            return self.inner.upload(TURN_OBJECT, path, if_generation_match=generation)

    def _read(self) -> tuple[int, dict[str, Any]]:
        """The turn object's generation (0 when there is none) and what it says. One that
        cannot be read says nothing, which reads as free: it is replaced on the same
        condition as any other, so this cannot take a turn from a live holder."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turn.json"
            generation = self.inner.download(TURN_OBJECT, path)
            if generation is None:
                return 0, {}
            try:
                said = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                said = {}
        return generation, said if isinstance(said, dict) else {}

    def _taken(self, said: dict[str, Any], now: datetime) -> bool:
        if not said.get("who") or said.get("free"):
            return False
        try:
            return datetime.fromisoformat(str(said.get("until"))) > now
        except ValueError:
            return False  # no readable end: nobody can be shown to hold it

    def take(self) -> None:
        """Take the turn, waiting up to `wait_s` for a job that holds it. Raises LibraryBusy
        when it is still held then."""
        if self.held:
            return
        started = self._clock()
        while True:
            now = self._clock()
            generation, said = self._read()
            if said.get("token") == self._token:  # written, although the answer said otherwise
                self._generation = generation
                return
            if not self._taken(said, now):
                mine = {
                    "who": self.who,
                    "token": self._token,
                    "since": now.isoformat(),
                    "until": (now + timedelta(seconds=self.hold_s + TURN_GRACE_S)).isoformat(),
                }
                try:
                    self._generation = self._write(mine, generation)
                    return
                except LibraryConflict:
                    continue  # another job took it in the same moment: look again
            waited = (now - started).total_seconds()
            if waited >= self.wait_s:
                raise LibraryBusy(
                    f"the {said.get('who')} job has been working on the library since "
                    f"{str(said.get('since'))[:19]}, so this {self.who} run did nothing"
                )
            self._sleep(max(0.0, min(self.poll_s, self.wait_s - waited)))

    def release(self) -> None:
        """Give the turn back. Never raises: a turn that is not given back ends by itself."""
        generation, self._generation = self._generation, None
        if generation is None:
            return
        try:
            freed = {"free": True, "by": self.who, "at": self._clock().isoformat()}
            self._write(freed, generation)
        except LibraryConflict:
            pass  # its time was up and another job has it now
        except Exception as exc:  # noqa: BLE001 - the work is done; the turn ends by itself
            print(f"the library's turn was not given back: {type(exc).__name__}", file=sys.stderr)

    def __enter__(self) -> LibraryTurn:
        # Cloud Run ends a job at its timeout with SIGTERM. Turned into an exit, it lets the
        # `with` block give the turn back instead of leaving it held until its time is up.
        if threading.current_thread() is threading.main_thread():

            def leave(signum: int, frame: FrameType | None) -> None:
                raise SystemExit(128 + signum)

            self._old_sigterm = signal.signal(signal.SIGTERM, leave)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()
        if self._old_sigterm is not None:
            signal.signal(signal.SIGTERM, self._old_sigterm)
            self._old_sigterm = None
