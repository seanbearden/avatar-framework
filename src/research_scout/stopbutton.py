"""The stop button on the owner's desk, and /stop on Telegram: the whole avatar stops
(docs/stopbutton.md).

    button --held 1.5 s--> Pi --POST .../<signature>--> here --STOP--> control bucket
                                                             --message--> the owner's Telegram
    the owner --"/stop now"--> Telegram --> here --STOP--> control bucket

STOP is the switch every job and service already reads before it does anything (docs/survival.md).
Until now it took a command in a terminal to set it.

- **It can only stop.** The chat service may create the object named STOP and no other, and may
  not delete it (infra/chat.tf). Whoever got hold of the Pi's address could stop the avatar and
  nothing more; only the owner, signed in to Google, starts it again.
- **The path is the key**: the same signed one from which the Pi fetches its screen's text.
- **The Pi keeps trying** until this answers, so an answer is given only once STOP is set.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime

from .blobs import Blobs

STOP = "STOP"
MAX_BODY = 200


def resume_url(bucket: str) -> str:
    """Where the owner deletes STOP, in a phone's browser as well."""
    return f"https://console.cloud.google.com/storage/browser/{bucket}"


class StopButton:
    def __init__(
        self,
        control: Blobs,
        bucket: str,
        tell: Callable[[str], None],
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._control, self._bucket, self._tell, self._now = control, bucket, tell, now

    def press(self, body: bytes) -> tuple[int, str]:
        """The Pi's report of a press. Returns a status and a log note."""
        try:
            asked = json.loads(body)
        except ValueError:
            asked = None
        if not isinstance(asked, dict) or asked.get("stop") is not True:
            return 400, "not a press"
        try:
            new = self._set("stop button")
        except Exception as exc:  # noqa: BLE001 - the Pi tries again
            return 500, f"STOP not set: {type(exc).__name__}"
        if not new:
            return 200, "already stopped"
        try:
            self._tell(self._words("Stopped: the button on your desk was held down."))
        except Exception as exc:  # noqa: BLE001 - it is stopped, and the button's light says so
            return 200, f"stopped; not told: {type(exc).__name__}"
        return 200, "stopped"

    def command(self, rest: str) -> str:
        """`/stop` on Telegram, and what follows it. Returns what to tell the owner. The word "now" is
        asked for, so that a slip of the thumb does not switch everything off."""
        if rest.strip().lower().rstrip(".!") != "now":
            return (
                "This switches all of me off, my phone line and the missing-you alarm too, until "
                "you start me again on a Google page. To do it, send: /stop now"
            )
        try:
            new = self._set("telegram")
        except Exception as exc:  # noqa: BLE001 - he must know that it did not work
            print(f"/stop: {type(exc).__name__}")
            return "That did NOT work: I couldn't set the switch, so I'm still running. Try again."
        return self._words("Stopped." if new else "I was stopped already.")

    def resume(self) -> str:
        return f"To start me again, delete the file named STOP here: {resume_url(self._bucket)}"

    def _set(self, by: str) -> bool:
        """True when this set STOP, False when it was set already. Raises when it is not set."""
        said = json.dumps({"by": by, "at": self._now().isoformat()}).encode()
        try:
            return self._control.put(STOP, said, if_absent=True)
        except Exception:
            # Google may refuse to replace one that is there: that is a stop as well.
            if self._control.get(STOP) is None:
                raise
            return False

    def _words(self, how: str) -> str:
        return (
            f"{how} Every job and service checks this switch before it does anything. Something "
            "already running may finish first. My phone line, the missing-you alarm and the desk "
            f"guard are off too.\n\n{self.resume()}"
        )
