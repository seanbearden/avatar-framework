"""The avatar in the owner's car (docs/car.md): a read-only look at his Tesla through the Fleet API.

Two pieces, both read-only:

* **Link.** `/car` in Telegram, before the car is linked, answers with Tesla's sign-in link.
  the owner signs in and approves; Tesla sends him back to the chat service's `/car/callback`, which
  swaps the one-time code for tokens (`exchange_code`) and keeps them in the chat bucket.
* **Look.** `/car` afterwards answers with the car's last report (charge, range, charging,
  locked, software). Each run of the hourly `avatar-interview` job takes the same look, keeps
  one line for the chat and phone briefs (`STATE_OBJECT`), and tells the owner once when the battery
  is low and unplugged in the evening, or when a software update is waiting.

Lines kept in code:

* **Never wakes the car, never commands it.** `FleetReader` can reach three paths only: the
  vehicle list, one vehicle's summary and `vehicle_data_cached` (Tesla: "never wakes it").
  `wake_up`, live `vehicle_data`, `signed_command` and every command path raise. The scopes
  asked for are `openid offline_access vehicle_device_data`: no location, no commands.
* **Spend.** Tesla bills per request ($0.002 a data request, with a $10 monthly credit for
  individual developers). At most `CAR_MAX_REQUESTS_PER_DAY` requests a day, counted in the
  bucket before each one: about $3.60 a month at worst, inside the credit.
* **Tokens.** Tesla's refresh token is single use and lasts three months; each refresh returns
  a new one, which is saved before the access token is used. The last one used stays valid for
  24 hours (Tesla), so a refresh that races another one loses nothing.
"""

from __future__ import annotations

import contextlib
import json
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from .blobs import Blobs, read_json
from .clock import ET
from .settings import load_yaml, validated

PT = ZoneInfo("America/Los_Angeles")  # the owner's clock for the evening battery check

AUTH_URL = "https://auth.tesla.com/oauth2/v3/authorize"
TOKEN_URL = "https://fleet-auth.prd.vn.cloud.tesla.com/oauth2/v3/token"
FLEET_NA = "https://fleet-api.prd.na.vn.cloud.tesla.com"
# Read-only. vehicle_location and vehicle_cmds are left out on purpose.
SCOPES = "openid offline_access vehicle_device_data"
PUBLIC_KEY_PATH = "/.well-known/appspecific/com.tesla.3p.public-key.pem"
CALLBACK_PATH = "/car/callback"

CAR_MAX_REQUESTS_PER_DAY = 60  # x $0.002 = $0.12 a day at most
PENDING_MINUTES = 30  # a sign-in link is good for this long

TOKEN_OBJECT = "car/token.json"
STATE_OBJECT = "car/state.json"  # the last look, for /car, the briefs and the alerts
ALERTS_OBJECT = "car/alerts.json"
PUBLIC_KEY_OBJECT = "car/public-key.pem"  # written by the deploy; public by design
PENDING_PREFIX = "car/pending/"
REQUESTS_PREFIX = "car/requests/"

# The only Fleet API paths this module can call. Everything is a GET.
_LIST = re.compile(r"^/api/1/vehicles$")
_ONE = re.compile(r"^/api/1/vehicles/([A-Za-z0-9]{1,32})$")
_CACHED = re.compile(r"^/api/1/vehicles/([A-Za-z0-9]{1,32})/vehicle_data_cached$")
ALLOWED_PATHS = (_LIST, _ONE, _CACHED)


class CarConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    low_battery_percent: int = Field(20, ge=5, le=80)
    evening_hour: int = Field(18, ge=0, le=23)  # Pacific: battery alerts only from this hour
    stale_hours: int = Field(12, ge=1, le=72)  # older looks are called old in the brief


def load_car_config(path: Path) -> CarConfig:
    return validated(CarConfig, load_yaml(path), path)


# (method, url, headers, form or None) -> (status, parsed JSON body or {})
Http = Callable[[str, str, dict[str, str], dict[str, str] | None], tuple[int, Any]]


def httpx_http(
    method: str, url: str, headers: dict[str, str], form: dict[str, str] | None
) -> tuple[int, Any]:
    import httpx

    resp = httpx.request(method, url, headers=headers, data=form, timeout=30.0)
    try:
        body = resp.json()
    except ValueError:
        body = {}
    return resp.status_code, body


class CarError(RuntimeError):
    """Something the owner can act on, worded for him. Never carries a token."""


# ---- linking ----------------------------------------------------------------------------------


def redirect_uri(base_url: str) -> str:
    return base_url.rstrip("/") + CALLBACK_PATH


def start_link(blobs: Blobs, client_id: str, base_url: str, now: datetime) -> str:
    """Tesla's sign-in link, with a single-use state that `finish_link` checks."""
    state = secrets.token_hex(16)
    blobs.put(f"{PENDING_PREFIX}{state}.json", json.dumps({"ts": now.isoformat()}).encode())
    query = urlencode(
        {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri(base_url),
            "scope": SCOPES,
            "state": state,
            "locale": "en-US",
            "prompt": "login",
            "prompt_missing_scopes": "true",
        }
    )
    return f"{AUTH_URL}?{query}"


def exchange_code(
    code: str, *, client_id: str, client_secret: str, base_url: str, http: Http
) -> dict[str, Any]:
    status, body = http(
        "POST",
        TOKEN_URL,
        {"Content-Type": "application/x-www-form-urlencoded"},
        {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "audience": FLEET_NA,
            "redirect_uri": redirect_uri(base_url),
        },
    )
    if status != 200 or not isinstance(body, dict) or not body.get("refresh_token"):
        why = body.get("error", "") if isinstance(body, dict) else ""
        raise CarError(
            f"Tesla refused the sign-in ({status} {str(why)[:60]}). Send /car to try again."
        )
    return body


def _save_tokens(blobs: Blobs, body: dict[str, Any], now: datetime) -> dict[str, Any]:
    record = {
        "access_token": str(body.get("access_token", "")),
        "refresh_token": str(body["refresh_token"]),
        "expires": (now + timedelta(seconds=int(body.get("expires_in") or 3600))).isoformat(),
        "linked": now.isoformat(),
        "scope": str(body.get("scope", SCOPES)),
    }
    old = read_json(blobs, TOKEN_OBJECT)
    if isinstance(old, dict) and old.get("linked") and body.get("keep_linked", True):
        record["linked"] = old["linked"]
    blobs.put(TOKEN_OBJECT, json.dumps(record).encode())
    return record


def finish_link(
    params: dict[str, str],
    blobs: Blobs,
    *,
    exchange: Callable[[str], dict[str, Any]],
    now: datetime,
) -> tuple[int, str]:
    """Tesla's redirect back: check the state, swap the code, save the tokens. Returns the
    status and a sentence for the page."""
    state, code = params.get("state", ""), params.get("code", "")
    if params.get("error"):
        return 400, "Tesla said no (you may have declined). Send /car in Telegram to try again."
    if not re.fullmatch(r"[0-9a-f]{32}", state) or not code or len(code) > 2048:
        return 400, "That link is not one I made. Send /car in Telegram for a fresh one."
    name = f"{PENDING_PREFIX}{state}.json"
    pending = read_json(blobs, name)
    if not isinstance(pending, dict):
        return 400, "That sign-in link was used or has expired. Send /car for a fresh one."
    blobs.delete(name)  # single use, whatever happens next
    try:
        started = datetime.fromisoformat(str(pending.get("ts")))
    except ValueError:
        started = now - timedelta(days=1)
    if now - started > timedelta(minutes=PENDING_MINUTES):
        return 400, "That sign-in link has expired. Send /car in Telegram for a fresh one."
    try:
        body = exchange(code)
    except CarError as exc:
        return 502, str(exc)
    granted = set(str(body.get("scope", SCOPES)).split())
    if "vehicle_device_data" not in granted:
        return 400, "Tesla didn't grant vehicle data, so I can't see the car. Send /car to retry."
    body["keep_linked"] = False
    _save_tokens(blobs, body, now)
    return (
        200,
        "Linked. Your avatar can now read your car's charge and status, and nothing else. Send /car in Telegram.",
    )


# ---- tokens and reading -----------------------------------------------------------------------


def access_token(blobs: Blobs, client_id: str, http: Http, now: datetime) -> str:
    """A live access token, refreshing (and saving the new refresh token) when it is near expiry."""
    tok = read_json(blobs, TOKEN_OBJECT)
    if not isinstance(tok, dict) or not tok.get("refresh_token"):
        raise CarError("Your car isn't linked yet. Send /car in Telegram to link it.")
    try:
        expires = datetime.fromisoformat(str(tok.get("expires")))
    except ValueError:
        expires = now
    if tok.get("access_token") and expires - now > timedelta(minutes=5):
        return str(tok["access_token"])
    status, body = http(
        "POST",
        TOKEN_URL,
        {"Content-Type": "application/x-www-form-urlencoded"},
        {
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": str(tok["refresh_token"]),
        },
    )
    if status == 401 or (isinstance(body, dict) and body.get("error") == "login_required"):
        raise CarError(
            "Tesla ended the link (it lasts 3 months unused, or the password changed). Send /car to link again."
        )
    if status != 200 or not isinstance(body, dict) or not body.get("access_token"):
        raise CarError(f"Tesla's sign-in server answered {status}; I'll try again later.")
    if not body.get("refresh_token"):
        body["refresh_token"] = tok["refresh_token"]
    return str(_save_tokens(blobs, body, now)["access_token"])


def _count_request(blobs: Blobs, now: datetime) -> None:
    day = f"{REQUESTS_PREFIX}{now.astimezone(ET):%Y-%m-%d}/"
    if len(blobs.list(day)) >= CAR_MAX_REQUESTS_PER_DAY:
        raise CarError(
            f"I've made {CAR_MAX_REQUESTS_PER_DAY} requests to Tesla today, my daily limit. Back tomorrow."
        )
    blobs.put(f"{day}{now:%H%M%S}-{secrets.token_hex(4)}", b"")


@dataclass
class FleetReader:
    """Read-only Fleet API client. It refuses every path but the three in ALLOWED_PATHS."""

    blobs: Blobs
    client_id: str
    http: Http
    now: datetime
    base: str = FLEET_NA

    def get(self, path: str) -> tuple[int, Any]:
        if not any(rx.match(path) for rx in ALLOWED_PATHS):
            raise ValueError(f"not a read-only path this lane may call: {path}")
        token = access_token(self.blobs, self.client_id, self.http, self.now)
        _count_request(self.blobs, self.now)
        return self.http("GET", self.base + path, {"Authorization": f"Bearer {token}"}, None)

    def vehicles(self) -> list[dict[str, Any]]:
        status, body = self.get("/api/1/vehicles")
        if status != 200:
            raise CarError(f"Tesla's vehicle list answered {status}.")
        cars = body.get("response") if isinstance(body, dict) else None
        if not isinstance(cars, list):
            raise CarError("Tesla's vehicle list came back unreadable; I'll try again later.")
        return [v for v in cars if isinstance(v, dict)]

    def cached(self, vin: str) -> tuple[int, dict[str, Any]]:
        status, body = self.get(f"/api/1/vehicles/{vin}/vehicle_data_cached")
        if status != 200:
            return status, {}
        if not isinstance(body, dict) or "response" not in body:
            raise CarError("The car's last report came back unreadable; I'll try again later.")
        return status, body["response"] or {}


# ---- what a look says -------------------------------------------------------------------------


def _ts(block: dict[str, Any]) -> datetime | None:
    raw = block.get("timestamp")
    if isinstance(raw, int | float) and raw > 0:
        return datetime.fromtimestamp(raw / 1000 if raw > 1e11 else raw, UTC)
    return None


def summarize(vehicle: dict[str, Any], data: dict[str, Any], now: datetime) -> dict[str, Any]:
    """The fields the avatar uses, from a vehicle list entry and its cached data. Tolerant:
    cached data carries only a subset of keys (Tesla), so every field may be missing."""
    charge = data.get("charge_state") or {}
    vstate = data.get("vehicle_state") or {}
    update = vstate.get("software_update") or {}
    stamps = [t for t in (_ts(charge), _ts(vstate)) if t is not None]
    return {
        "name": str(vehicle.get("display_name") or data.get("display_name") or "Your Tesla")[:40],
        "vin_tail": str(vehicle.get("vin", ""))[-4:],
        "online": str(vehicle.get("state", "")),
        "battery": charge.get("battery_level"),
        "range_mi": charge.get("battery_range"),
        "charging": charge.get("charging_state"),
        "limit": charge.get("charge_limit_soc"),
        "minutes_to_full": charge.get("minutes_to_full_charge"),
        "locked": vstate.get("locked"),
        "odometer": vstate.get("odometer"),
        "version": str(vstate.get("car_version", "")).split(" ")[0] or None,
        "update_status": update.get("status") or None,
        "update_version": update.get("version") or None,
        "reported": max(stamps).isoformat() if stamps else None,
        "looked": now.isoformat(),
    }


def _age(iso: str | None, now: datetime) -> str:
    if not iso:
        return "time unknown"
    minutes = int((now - datetime.fromisoformat(iso)).total_seconds() // 60)
    if minutes < 2:
        return "just now"
    if minutes < 90:
        return f"{minutes} min ago"
    if minutes < 48 * 60:
        return f"{minutes // 60} h ago"
    return f"{minutes // 1440} days ago"


def describe(s: dict[str, Any], now: datetime) -> str:
    """One plain line, good for a text and for speech."""
    parts = []
    if isinstance(s.get("battery"), int | float):
        part = f"{s['battery']:.0f}% charged"
        if isinstance(s.get("range_mi"), int | float):
            part += f", about {s['range_mi']:.0f} miles of range"
        parts.append(part)
    charging = s.get("charging")
    if charging == "Charging":
        mins = s.get("minutes_to_full")
        parts.append(
            f"charging (full in {mins} min)" if isinstance(mins, int) and mins > 0 else "charging"
        )
    elif charging in ("Disconnected", None):
        parts.append("not plugged in" if charging else "")
    elif charging:
        parts.append(f"plugged in ({str(charging).lower()})")
    if s.get("locked") is True:
        parts.append("locked")
    elif s.get("locked") is False:
        parts.append("unlocked")
    if s.get("update_status") in ("available", "scheduled", "downloading", "downloading_wifi_wait"):
        v = s.get("update_version")
        parts.append(
            f"software update {v} {s['update_status'].replace('_', ' ')}"
            if v
            else "software update waiting"
        )
    body = ", ".join(p for p in parts if p) or "no recent report from the car"
    return f"{s.get('name', 'Your Tesla')}: {body} (as of {_age(s.get('reported'), now)})."


def look(reader: FleetReader, blobs: Blobs, now: datetime) -> dict[str, Any]:
    """One look: the vehicle list only when no VIN is known yet, then cached data."""
    known = read_json(blobs, STATE_OBJECT)
    vin = known.get("vin") if isinstance(known, dict) else None
    vehicle: dict[str, Any] = (known or {}).get("vehicle") or {} if isinstance(known, dict) else {}
    if not vin:
        cars = reader.vehicles()
        if not cars:
            raise CarError("Tesla shows no car on this account.")
        vehicle = {k: cars[0].get(k) for k in ("vin", "display_name", "state")}
        vin = str(vehicle.get("vin") or "")
    status, data = reader.cached(str(vin))
    if status in (404, 412):
        # No cached report yet, or the car doesn't support it: say so, never wake it.
        data = {}
    elif status != 200:
        raise CarError(f"Tesla answered {status} for the car's last report.")
    s = summarize(vehicle, data, now)
    blobs.put(STATE_OBJECT, json.dumps({"vin": vin, "vehicle": vehicle, "summary": s}).encode())
    return s


def brief_line(blobs: Blobs, cfg: CarConfig, now: datetime) -> str:
    """The car's line for the chat and phone briefs, or "" when there is no look."""
    known = read_json(blobs, STATE_OBJECT)
    s = known.get("summary") if isinstance(known, dict) else None
    if not isinstance(s, dict):
        return ""
    line = describe(s, now)
    with contextlib.suppress(ValueError, TypeError):
        if now - datetime.fromisoformat(str(s.get("looked"))) > timedelta(hours=cfg.stale_hours):
            line += " This look is old."
    return f"the owner's car (Tesla, read-only, from the avatar's last look): {line}"


# ---- alerts -----------------------------------------------------------------------------------


def alerts(
    s: dict[str, Any], sent: dict[str, Any], cfg: CarConfig, now: datetime
) -> tuple[list[str], dict[str, Any]]:
    """What to tell the owner about this look, and the record of what was told. Each alert goes once:
    low battery once a (Pacific) day, an update once per version."""
    out: list[str] = []
    sent = dict(sent)
    local = now.astimezone(PT)
    battery = s.get("battery")
    if (
        isinstance(battery, int | float)
        and battery <= cfg.low_battery_percent
        and s.get("charging") == "Disconnected"
        and local.hour >= cfg.evening_hour
        and sent.get("low_battery_day") != f"{local:%Y-%m-%d}"
    ):
        out.append(f"{s.get('name', 'Your Tesla')} is at {battery:.0f}% and not plugged in.")
        sent["low_battery_day"] = f"{local:%Y-%m-%d}"
    version = s.get("update_version")
    if s.get("update_status") == "available" and version and sent.get("update_version") != version:
        out.append(f"{s.get('name', 'Your Tesla')} has software update {version} ready to install.")
        sent["update_version"] = version
    return out, sent


def run_car(
    cfg: CarConfig,
    *,
    blobs: Blobs,
    client_id: str,
    tell: Callable[[str], None] | None,
    push: Callable[[str, str, str], None] | None,
    http: Http = httpx_http,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The hourly look (from the interview job). Does nothing until the car is linked."""
    now = now or datetime.now(UTC)
    if not cfg.enabled or not client_id:
        return {"enabled": False}
    if read_json(blobs, TOKEN_OBJECT) is None:
        return {"linked": False}
    reader = FleetReader(blobs, client_id, http, now)
    try:
        s = look(reader, blobs, now)
    except CarError as exc:
        return {"error": str(exc)[:200]}
    messages, sent = alerts(s, read_json(blobs, ALERTS_OBJECT) or {}, cfg, now)
    told = 0
    for text in messages:
        try:
            if tell is not None:
                tell(text)
            elif push is not None:
                push("Your car", text, "")
            else:
                continue
            told += 1
        except Exception:  # noqa: BLE001 - an alert that failed goes again next hour
            sent = read_json(blobs, ALERTS_OBJECT) or {}
            break
    else:
        blobs.put(ALERTS_OBJECT, json.dumps(sent).encode())
    return {"looked": True, "told": told, "battery": s.get("battery")}


def car_reply(
    *,
    blobs: Blobs,
    client_id: str,
    client_secret: str,
    base_url: str,
    http: Http = httpx_http,
    now: datetime | None = None,
) -> str:
    """What `/car` answers in Telegram."""
    now = now or datetime.now(UTC)
    if not client_id or not client_secret:
        return (
            "Your car isn't set up yet: the Tesla developer app's keys aren't saved (docs/car.md)."
        )
    if read_json(blobs, TOKEN_OBJECT) is None:
        link = start_link(blobs, client_id, base_url, now)
        return (
            "Tap to link your Tesla (read-only: charge and status, no location, no commands). "
            f"Sign in and approve; the link works for {PENDING_MINUTES} minutes.\n{link}"
        )
    try:
        return describe(look(FleetReader(blobs, client_id, http, now), blobs, now), now)
    except CarError as exc:
        return str(exc)
