"""The watchdog's few calls to Cloud Run and Cloud Scheduler, over their REST APIs.

Its identity can start the two scout jobs (run.invoker on each) and read job and schedule state
(run.viewer, cloudscheduler.viewer). Nothing here can create, change or delete anything.
"""

from __future__ import annotations

from typing import Any

RUN = "https://run.googleapis.com/v2"
SCHEDULER = "https://cloudscheduler.googleapis.com/v1"


class GcpCloud:
    def __init__(
        self,
        project: str,
        regions: dict[str, str],
        job: str = "research-scout",
        schedule: str = "research-scout-daily",
        session: Any = None,
    ) -> None:
        self.project, self.regions, self.job, self.schedule = project, regions, job, schedule
        if session is None:
            import google.auth
            from google.auth.transport.requests import AuthorizedSession

            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            session = AuthorizedSession(creds)
        self._s = session

    def _job_url(self, body: str) -> str:
        return f"{RUN}/projects/{self.project}/locations/{self.regions[body]}/jobs/{self.job}"

    def run_job(self, body: str) -> bool:
        try:
            r = self._s.post(self._job_url(body) + ":run", json={}, timeout=60)
        except Exception:  # noqa: BLE001
            return False
        return bool(200 <= r.status_code < 300)

    def job_ready(self, body: str) -> bool:
        try:
            r = self._s.get(self._job_url(body), timeout=30)
            if r.status_code != 200:
                return False
            cond = (r.json().get("terminalCondition") or {}).get("state")
        except Exception:  # noqa: BLE001
            return False
        return cond in (None, "CONDITION_SUCCEEDED")

    def schedule_paused(self) -> bool | None:
        url = (
            f"{SCHEDULER}/projects/{self.project}/locations/{self.regions['primary']}"
            f"/jobs/{self.schedule}"
        )
        try:
            r = self._s.get(url, timeout=30)
            if r.status_code != 200:
                return None
            return bool(r.json().get("state") == "PAUSED")
        except Exception:  # noqa: BLE001
            return None
