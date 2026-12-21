"""scout-watchdog: run by its own schedule, from its own image, in its own region."""

from __future__ import annotations

import json
import os
import sys

from .core import run_watchdog


def main() -> int:
    data_bucket = os.environ.get("AVATAR_GCS_BUCKET")
    control_bucket = os.environ.get("AVATAR_CONTROL_BUCKET")
    if not data_bucket or not control_bucket:
        print("set AVATAR_GCS_BUCKET and AVATAR_CONTROL_BUCKET", file=sys.stderr)
        return 2
    from .gcs import GcsStore

    data, control = GcsStore(data_bucket), GcsStore(control_bucket)
    result = run_watchdog(data, control)
    # The ladder needs to know both regions; without them (an older deploy) it only watches.
    project = os.environ.get("AVATAR_PROJECT")
    primary, standby = (
        os.environ.get("AVATAR_PRIMARY_REGION"),
        os.environ.get("AVATAR_STANDBY_REGION"),
    )
    if project and primary and standby:
        from .gcp import GcpCloud
        from .ladder import ntfy_notify, run_ladder

        topic = os.environ.get("AVATAR_NTFY_TOPIC", "")
        notify = (
            ntfy_notify(
                topic,
                os.environ.get("AVATAR_NTFY_TOKEN", ""),
                os.environ.get("AVATAR_NTFY_SERVER", "https://ntfy.sh"),
            )
            if topic
            else None
        )
        cloud = GcpCloud(project, {"primary": primary, "standby": standby})
        result = run_ladder(data, control, result, cloud, notify=notify)
    print(json.dumps({"state": result.state, **result.detail}, sort_keys=True, default=str))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
