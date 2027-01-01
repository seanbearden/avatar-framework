"""What Google Cloud and Amazon cost, and where the month is heading (docs/bills.md).

Google sends the state of each budget to a Pub/Sub topic several times a day, with the month's cost
so far (infra/bills.tf). This reads two of them: the whole billing account, and the avatar's own
project. Amazon is asked directly: its budget holds the month's cost before credits, and its free
tier service says which plan the account is on, what credit is left and when the plan ends. Each of
those reads is free.

Every scout run keeps the day's figures. From them come the pace of the last days, a forecast for
the month, `/bills` in the chat, one summary a week, and warnings: each is told once in a month.
A cloud that stops answering is a warning too, because silence is not a small bill.

What this cannot see: another billing account, and Google's tax. Google's figures run hours to a
day behind, so this is a smoke alarm and not a meter.
"""

from __future__ import annotations

import base64
import calendar
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from .errtext import error_text
from .library import Library
from .settings import load_yaml, validated

STATE_CURSOR = "bills:state"
REPORT_CURSOR = "bills:report"
GOOGLE, AVATAR, AWS = "google", "google_avatar", "aws"
NAMES = {GOOGLE: "Google Cloud", AVATAR: "the avatar's own project", AWS: "Amazon (AWS)"}
# Google's subscriptions, by what each one's budget covers (infra/bills.tf).
SUBSCRIPTIONS = {GOOGLE: "avatar-bills-account", AVATAR: "avatar-bills-avatar"}
KEEP_DAYS = 70
MAX_PULLS = 10
AWS_BUDGET = "avatar"  # infra/aws/main.tf


class BillsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    google_limit_usd: float = Field(gt=0)
    aws_limit_usd: float = Field(gt=0)
    told_at: list[float] = Field(default_factory=lambda: [0.5, 0.9, 1.0])
    pace_days: int = Field(default=7, ge=2, le=28)
    pace_min_days: int = Field(default=3, ge=1, le=28)
    jump_times: float = Field(default=3.0, gt=1)
    jump_usd: float = Field(default=3.0, gt=0)
    credit_left_usd: float = 25.0
    plan_days_left: list[int] = Field(default_factory=lambda: [60, 14])
    silent_days: int = Field(default=4, ge=1)
    weekday: int = Field(default=0, ge=0, le=6)

    def limit(self, bill: str) -> float:
        return self.aws_limit_usd if bill == AWS else self.google_limit_usd


def load_bills_config(path: Path) -> BillsConfig:
    return validated(BillsConfig, load_yaml(path), path)


@dataclass(frozen=True)
class Figure:
    """A month's cost so far. `month` is YYYY-MM."""

    month: str
    usd: float
    last_month_usd: float | None = None


@dataclass(frozen=True)
class Plan:
    """Amazon's account plan. `credit_usd` and `ends` are None when it does not say."""

    kind: str  # FREE or PAID
    credit_usd: float | None
    ends: date | None


@dataclass
class Seen:
    """What one run could read, and why the rest could not be."""

    figures: dict[str, Figure] = field(default_factory=dict)
    plan: Plan | None = None
    errors: dict[str, str] = field(default_factory=dict)


# ---- Google: the budgets' own messages ---------------------------------------------------------


def budget_figure(data: Any) -> tuple[str, Figure] | None:
    """(start of the month, its figure) from one budget message; None when it is not one."""
    if not isinstance(data, dict) or data.get("currencyCode", "USD") != "USD":
        return None
    start = str(data.get("costIntervalStart") or "")
    try:
        datetime.fromisoformat(start.replace("Z", "+00:00"))
        cost = float(data["costAmount"])
        last = (
            float(data["budgetAmount"])
            if "LAST_MONTH" in str(data.get("budgetAmountType"))
            else None
        )
    except (KeyError, TypeError, ValueError):
        return None
    return start, Figure(start[:7], cost, last)


class GoogleBudgets:
    """Reads the budget messages that wait in the avatar's two subscriptions."""

    def __init__(self, token: str, project: str, client: httpx.Client) -> None:
        self._http, self._project = client, project
        self._headers = {"Authorization": f"Bearer {token}"}

    def _call(self, name: str, verb: str, body: dict[str, Any]) -> dict[str, Any]:
        resp = self._http.post(
            f"https://pubsub.googleapis.com/v1/projects/{self._project}/subscriptions/{name}:{verb}",
            headers=self._headers,
            json=body,
        )
        resp.raise_for_status()
        return dict(resp.json() or {})

    def latest(self, name: str) -> Figure | None:
        """The newest figure waiting, or None when nothing came. Messages can arrive twice and out
        of order, so the newest is by the time it was published."""
        best: tuple[str, str, Figure] | None = None
        for _ in range(MAX_PULLS):
            try:
                rows = self._call(name, "pull", {"maxMessages": 100}).get("receivedMessages") or []
            except httpx.ReadTimeout:
                break  # with nothing waiting, Google holds the call open
            if not rows:
                break
            for row in rows:
                msg = row.get("message") or {}
                try:
                    data = json.loads(base64.b64decode(msg.get("data") or ""))
                except ValueError:
                    continue
                if found := budget_figure(data):
                    # By month first: a late correction to last month is not this month's cost.
                    key = (found[0], str(msg.get("publishTime") or ""), found[1])
                    if best is None or key[:2] > best[:2]:
                        best = key
            self._call(name, "acknowledge", {"ackIds": [r["ackId"] for r in rows]})
        return best[2] if best else None


# ---- Amazon: its budget and its account plan ------------------------------------------------------


def aws_figure(client: Any, account: str, now: datetime) -> Figure:
    """The month's cost before credits, from the budget Terraform made."""
    spend = client.describe_budget(AccountId=account, BudgetName=AWS_BUDGET)["Budget"]
    actual = spend["CalculatedSpend"]["ActualSpend"]
    if actual.get("Unit", "USD") != "USD":
        raise ValueError(f"Amazon's budget is in {actual['Unit']}, not USD")
    return Figure(f"{now.astimezone(UTC):%Y-%m}", float(actual["Amount"]))


def aws_plan(client: Any) -> Plan:
    got = client.get_account_plan_state()
    credit = got.get("accountPlanRemainingCredits") or {}
    ends = got.get("accountPlanExpirationDate")
    return Plan(
        str(got.get("accountPlanType") or "unknown"),
        float(credit["amount"]) if credit.get("amount") is not None else None,
        ends.date() if isinstance(ends, datetime) else None,
    )


def read_all(
    google: GoogleBudgets | None, aws: Callable[[], tuple[Any, Any, str]] | None, now: datetime
) -> Seen:
    """Every source on its own: one that fails costs its own figure and nothing else."""
    seen = Seen()
    for bill, sub in SUBSCRIPTIONS.items() if google else ():
        try:
            if figure := google.latest(sub):  # type: ignore[union-attr]
                seen.figures[bill] = figure
        except Exception as exc:  # noqa: BLE001
            seen.errors[bill] = error_text(exc, 200)
    if aws is not None:
        try:
            budgets, freetier, account = aws()
        except Exception as exc:  # noqa: BLE001
            seen.errors[AWS] = error_text(exc, 200)
            return seen
        try:
            seen.figures[AWS] = aws_figure(budgets, account, now)
        except Exception as exc:  # noqa: BLE001
            seen.errors[AWS] = error_text(exc, 200)
        try:
            seen.plan = aws_plan(freetier)
        except Exception as exc:  # noqa: BLE001
            seen.errors["aws_plan"] = error_text(exc, 200)
    return seen


# ---- the arithmetic ----------------------------------------------------------------------------
# `rows` is one bill's history: [day, month, usd], oldest first, one row a day.


def days_cost(rows: list[list[Any]]) -> list[tuple[date, float, int]]:
    """(day, cost since the row before, days between them). A new month starts from zero; what the
    old month still gained after its last row is not known and is left out."""
    out = []
    for before, after in zip(rows, rows[1:], strict=False):
        d0, d1 = date.fromisoformat(before[0]), date.fromisoformat(after[0])
        gained = after[2] - before[2] if after[1] == before[1] else after[2]
        out.append((d1, max(0.0, float(gained)), max(1, (d1 - d0).days)))
    return out


def pace(rows: list[list[Any]], cfg: BillsConfig) -> float | None:
    """Dollars a day over the last `pace_days`; None until the history is long enough."""
    if not rows:
        return None
    since = date.fromisoformat(rows[-1][0]) - timedelta(days=cfg.pace_days)
    steps = [s for s in days_cost(rows) if s[0] - timedelta(days=s[2]) >= since]
    span = sum(s[2] for s in steps)
    return sum(s[1] for s in steps) / span if span >= cfg.pace_min_days else None


def forecast(rows: list[list[Any]], cfg: BillsConfig) -> float | None:
    """Where the month ends at the pace of the last days."""
    per_day = pace(rows, cfg)
    if per_day is None:
        return None
    day = date.fromisoformat(rows[-1][0])
    if f"{day:%Y-%m}" != rows[-1][1]:
        return None  # the newest figure is still last month's
    left = calendar.monthrange(day.year, day.month)[1] - day.day
    return float(rows[-1][2]) + per_day * left


def jump(rows: list[list[Any]], cfg: BillsConfig) -> tuple[float, float] | None:
    """(the last day's cost, the usual day's) when the last day stands out."""
    steps = days_cost(rows)
    if len(steps) < 1 + cfg.pace_min_days or steps[-1][2] != 1:
        return None
    last = steps[-1][1]
    earlier = steps[:-1][-cfg.pace_days :]
    usual = sum(s[1] for s in earlier) / sum(s[2] for s in earlier)
    return (last, usual) if last >= max(cfg.jump_usd, cfg.jump_times * usual) else None


# ---- what is kept, said and warned ----------------------------------------------------------------


def load_state(lib: Library) -> dict[str, Any]:
    try:
        got = json.loads(lib.get_cursor(STATE_CURSOR) or "{}")
    except ValueError:
        got = {}
    got = got if isinstance(got, dict) else {}
    for key in ("rows", "last_month", "told"):
        if not isinstance(got.get(key), dict):
            got[key] = {}
    return got


def remember(state: dict[str, Any], seen: Seen, today: date) -> None:
    oldest = (today - timedelta(days=KEEP_DAYS)).isoformat()
    state.setdefault("since", today.isoformat())
    for bill, fig in seen.figures.items():
        rows = [r for r in state["rows"].get(bill, []) if oldest <= r[0] < today.isoformat()]
        if rows and fig.month < rows[-1][1]:
            continue  # an old message, after a newer month was seen
        state["rows"][bill] = [*rows, [today.isoformat(), fig.month, round(fig.usd, 4)]]
        if fig.last_month_usd is not None:
            state["last_month"][bill] = round(fig.last_month_usd, 2)
    if seen.plan is not None:
        state["plan"] = asdict(seen.plan) | {
            "ends": seen.plan.ends.isoformat() if seen.plan.ends else None
        }


def _usd(x: float) -> str:
    return f"${x:,.2f}"


def bill_line(bill: str, state: dict[str, Any], cfg: BillsConfig) -> str:
    rows = state["rows"].get(bill) or []
    name = NAMES[bill][0].upper() + NAMES[bill][1:]
    if not rows:
        return f"{name}: no figure yet."
    day, month, usd = rows[-1]
    when = f"{date.fromisoformat(month + '-01'):%B}"
    text = f"{name}: {_usd(usd)} so far in {when} (read {date.fromisoformat(day):%b %-d})"
    end = forecast(rows, cfg)
    text += f", heading for about {_usd(end)}" if end is not None else ", too early to forecast"
    if bill != AVATAR:
        text += f". Your limit is {_usd(cfg.limit(bill))}"
    last = state["last_month"].get(bill)
    return text + (f". The month before was {_usd(last)}." if last is not None else ".")


def plan_line(state: dict[str, Any]) -> str:
    plan = state.get("plan")
    if not plan:
        return ""
    credit = plan.get("credit_usd")
    left = f", {_usd(credit)} of credit left" if credit is not None else ""
    if plan["kind"] == "FREE":
        ends = f", until {plan['ends']}" if plan.get("ends") else ""
        return (
            f"Amazon plan: free{left}{ends}. When the credit or the time runs out, Amazon closes "
            "the account, and the avatar's backup copies there go with it."
        )
    return f"Amazon plan: {plan['kind'].lower()}{left}. Past the credit, your card pays."


def report(state: dict[str, Any], cfg: BillsConfig) -> str:
    """What `/bills` says."""
    lines = [bill_line(b, state, cfg) for b in (GOOGLE, AVATAR, AWS)]
    if said := plan_line(state):
        lines.append(said)
    lines.append(
        "Google's figures run up to a day behind and leave out tax. Amazon's are before credits. "
        "Google accounts other than the avatar's are not in here."
    )
    return "\n\n".join(lines)


def warnings(state: dict[str, Any], cfg: BillsConfig, today: date) -> list[tuple[str, str]]:
    """(key, text) of everything worth a warning now. The key says what was told, so that each is
    told once: a month's in that month, a plan's once."""
    out: list[tuple[str, str]] = []
    for bill in (GOOGLE, AWS):
        rows = state["rows"].get(bill) or []
        name, limit = NAMES[bill], cfg.limit(bill)
        last_seen = date.fromisoformat(rows[-1][0] if rows else state["since"])
        if (today - last_seen).days >= cfg.silent_days:
            out.append(
                (
                    f"{bill}:silent:{last_seen}",
                    f"I have had no figure from {name} since {last_seen:%b %-d}, so I can't see "
                    "that bill now.",
                )
            )
            continue
        if not rows:
            continue
        month, usd = rows[-1][1], float(rows[-1][2])
        passed = [s for s in cfg.told_at if usd >= s * limit]
        if passed:
            share = max(passed)
            out.append(
                (
                    f"{bill}:{month}:{share:g}",
                    f"{name} has cost {_usd(usd)} this month, past {share:.0%} of your "
                    f"{_usd(limit)} limit.",
                )
            )
        end = forecast(rows, cfg)
        if end is not None and end > limit and usd < limit:
            out.append(
                (
                    f"{bill}:{month}:heading",
                    f"{name} is heading for about {_usd(end)} this month, over your {_usd(limit)} "
                    f"limit. It has cost {_usd(usd)} so far.",
                )
            )
        if up := jump(rows, cfg):
            out.append(
                (
                    f"{bill}:jump:{rows[-1][0]}",
                    f"{name} cost {_usd(up[0])} in one day. A usual day is {_usd(up[1])}.",
                )
            )
    plan = state.get("plan") or {}
    credit = plan.get("credit_usd")
    free = plan.get("kind") == "FREE"
    then = "Amazon closes the account" if free else "your card pays"
    if credit is not None and credit <= cfg.credit_left_usd:
        out.append(
            ("aws:credit", f"Amazon credit is down to {_usd(credit)}. When it is gone, {then}.")
        )
    if free and plan.get("ends"):
        left = (date.fromisoformat(plan["ends"]) - today).days
        due = [d for d in cfg.plan_days_left if left <= d]
        if due:
            out.append(
                (
                    f"aws:plan:{plan['ends']}:{min(due)}",
                    f"Amazon's free plan ends in {max(0, left)} days ({plan['ends']}). Without an "
                    "upgrade it closes the account, with the avatar's backup copies in it.",
                )
            )
    return out


def run_bills(
    lib: Library, cfg: BillsConfig, seen: Seen, now: datetime, tz: tzinfo = UTC
) -> dict[str, Any]:
    """Keep the day's figures, and say what is new. `push` goes out only after the library is saved."""
    today = now.astimezone(tz).date()
    state = load_state(lib)
    remember(state, seen, today)
    told: dict[str, str] = state["told"]
    fresh = [(k, text) for k, text in warnings(state, cfg, today) if k not in told]
    for key, _ in fresh:
        told[key] = today.isoformat()
    old = (today - timedelta(days=400)).isoformat()
    state["told"] = {k: v for k, v in told.items() if v >= old}
    text = report(state, cfg)
    out: dict[str, Any] = {
        "where": "",
        "summary": {
            "read": sorted(seen.figures),
            "plan": seen.plan.kind if seen.plan else None,
            "warned": [k for k, _ in fresh],
        },
    }
    if seen.errors:
        out["summary"]["error"] = "; ".join(f"{k}: {v}" for k, v in sorted(seen.errors.items()))
    weekly = today.weekday() == cfg.weekday and state.get("weekly") != today.isoformat()
    if fresh:
        out["push"] = ("Cloud bill warning", "\n".join(t for _, t in fresh) + "\n\n" + text)
    elif weekly and any(state["rows"].values()):
        out["push"] = ("Cloud bills this week", text)
    if weekly:
        state["weekly"] = today.isoformat()
    lib.set_cursor(STATE_CURSOR, json.dumps(state))
    lib.set_cursor(REPORT_CURSOR, text)
    return out


def report_on_file(lib: Library) -> str:
    """What `/bills` says, as the last scout run wrote it; "" before the first."""
    return lib.get_cursor(REPORT_CURSOR) or ""


def aws_clients(role_arn: str, region: str) -> tuple[Any, Any, str]:
    """(budgets, free tier, account id), signed in as the scout's Google identity, with no key.
    Both services answer in us-east-1 only."""
    import boto3

    from .replicas import _aws_config, gcp_to_aws

    creds = gcp_to_aws(role_arn, region)
    made = [
        boto3.client(name, region_name="us-east-1", config=_aws_config(), **creds)
        for name in ("budgets", "freetier")
    ]
    return made[0], made[1], role_arn.split(":")[4]
