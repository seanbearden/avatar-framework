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
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class LibraryConflict(RuntimeError):
    """The library object changed in the bucket while this run was working on its copy."""


class ObjectStore(Protocol):
    def download(self, name: str, dest: Path) -> int | None:
        """Download to `dest`. Return the object's generation, or None if it does not exist."""

    def upload(self, name: str, src: Path, *, if_generation_match: int | None) -> int:
        """Upload `src`. With a generation, succeed only if the object is still at it (0 means
        "only if absent"); raise LibraryConflict otherwise. None uploads unconditionally."""

    def exists(self, name: str) -> bool: ...

    def list(self, prefix: str) -> list[str]:
        """Names of the objects under `prefix`, sorted."""


class GcsStore:
    def __init__(self, bucket: str) -> None:
        from google.cloud import storage  # optional dependency: pip install avatar[gcp]

        self._bucket = storage.Client().bucket(bucket)

    def download(self, name: str, dest: Path) -> int | None:
        blob = self._bucket.get_blob(name)
        if blob is None:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(dest), if_generation_match=blob.generation)
        return int(blob.generation)

    def upload(self, name: str, src: Path, *, if_generation_match: int | None) -> int:
        from google.api_core.exceptions import PreconditionFailed

        blob = self._bucket.blob(name)
        try:
            blob.upload_from_filename(str(src), if_generation_match=if_generation_match)
        except PreconditionFailed as exc:
            raise LibraryConflict(f"{name} changed in the bucket during this run") from exc
        return int(blob.generation)

    def exists(self, name: str) -> bool:
        return self._bucket.get_blob(name) is not None

    def list(self, prefix: str) -> list[str]:
        return sorted(b.name for b in self._bucket.list_blobs(prefix=prefix))
