"""Cloud Storage access for the lifeboat. Its own few lines, not research_scout's."""

from __future__ import annotations


class GcsStore:
    def __init__(self, bucket: str) -> None:
        from google.cloud import storage

        self._bucket = storage.Client().bucket(bucket)

    def read(self, name: str) -> bytes | None:
        blob = self._bucket.get_blob(name)
        return None if blob is None else bytes(blob.download_as_bytes())

    def write(self, name: str, data: bytes) -> None:
        self._bucket.blob(name).upload_from_string(data)
