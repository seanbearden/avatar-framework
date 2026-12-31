"""Cost ledger with hard stops checked *before* each paid call.

Rule: a call may start only if its worst-case cost fits under every remaining cap (job, ET day,
ET month). Worst case = estimated input tokens + max_tokens priced as output. After the call the
actual cost is recorded in the library. A refused call raises BudgetExceeded; callers stop paid
work for that run and fall back to free components. Nothing here can raise a cap.

Prices are Anthropic first-party list prices in USD per million tokens (input, output), as of
2026-12-18. Vertex AI prices its Claude models separately; re-check before the GCP step.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from .caps import Caps
from .clock import day_and_month, utc_iso
from .failkind import timed_out
from .library import Library

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5-6": (2.00, 10.00),  # read 2026-12-25
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5-6": (4.00, 20.00),  # read 2026-12-24
}

# Gemini on Vertex AI in the avatar's own project, for private lanes without a Claude key
# (timesaver.py). Same figures as phone.GEMINI_PRICES_PER_MTOK (a test keeps them equal);
# "vertex/" keeps them apart from any model a gateway lists, whose prices are learned.
VERTEX_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "vertex/gemini-3.1-flash-lite": (0.25, 1.50),
    "vertex/gemini-2.5-flash-lite": (0.10, 0.40),
    "vertex/gemini-2.5-flash": (0.30, 2.50),
}

# Other labs' models through Arena's gateway, for kaggle_ideas.py. Arena charges what the maker
# charges, by its own word, and its list of models carries no price (gateway.py). So these are the
# highest list prices seen for each on OpenRouter on 2026-12-28, not Arena's own figures.
ARENA_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "arena/gpt-6.2-sol": (2.00, 10.00),
    "arena/deepseek-v4p1-flash-1214": (0.21, 1.10),
}


class BudgetExceeded(RuntimeError):
    pass


class Unusable(ValueError):
    """An answer came that is of no use: declined, cut off, or not what was asked for. It was
    paid for all the same, so it carries what it took."""

    def __init__(self, message: str, input_tokens: int, output_tokens: int) -> None:
        super().__init__(message)
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


def was_paid(exc: BaseException) -> bool:
    """Did this failed call cost money? An answer that cannot be used did. One that came too
    late may have, and is counted. A provider that refused the call or broke down charges
    nothing."""
    return isinstance(exc, ValueError) or timed_out(exc)


def is_free(model: str) -> bool:
    """An OpenRouter free variant: served at no charge, and the only kind arena.py will call."""
    return model.startswith("openrouter/") and model.endswith(":free")


# Prices read from a provider's own list and checked before being trusted (gateway.py). They
# live in the library; a Ledger loads them when it is made. A model in no table has no
# price, and a call that cannot be priced is never authorised.
LEARNED: dict[str, tuple[float, float]] = {}


def learn_prices(prices: dict[str, tuple[float, float]]) -> None:
    """Replace the learned prices. A pinned price is never overridden by a learned one."""
    LEARNED.clear()
    LEARNED.update({m: p for m, p in prices.items() if m not in PRICES_PER_MTOK})


def list_price(model: str) -> tuple[float, float]:
    """USD per million input and output tokens."""
    if is_free(model):
        return 0.0, 0.0
    if model in PRICES_PER_MTOK:
        return PRICES_PER_MTOK[model]
    if model in VERTEX_PRICES_PER_MTOK:
        return VERTEX_PRICES_PER_MTOK[model]
    if model in ARENA_PRICES_PER_MTOK:
        return ARENA_PRICES_PER_MTOK[model]
    if model in LEARNED:
        return LEARNED[model]
    raise KeyError(f"no price for {model}; it is neither pinned nor learned from a provider")


def price(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = list_price(model)
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout


def estimate_tokens(text: str) -> int:
    """Deliberately pessimistic: about 3 characters per token (English is nearer 4)."""
    return len(text) // 3 + 1


def billable(usage: dict[str, Any] | None, prompt: str, max_tokens: int) -> tuple[int, int]:
    """Input and output tokens to charge for one call. A provider or gateway that reports no
    usage must not make the call free in the books, or the caps stop meaning anything: a
    missing count is charged at what was authorised (the estimated prompt, the full output
    allowance)."""
    usage = usage or {}
    tin = _tokens(usage.get("input_tokens")) or estimate_tokens(prompt)
    tout = _tokens(usage.get("output_tokens")) or max_tokens
    return tin, tout


def _tokens(n: Any) -> int:
    """A reported token count, or 0 where it is missing, negative or not a number: a count
    that could lower the books is no count."""
    try:
        x = float(n)
    except (TypeError, ValueError):
        return 0
    return int(x) if math.isfinite(x) and x > 0 else 0


def _usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """What a call is charged in the books: never less than nothing."""
    return max(0.0, price(model, max(0, input_tokens), max(0, output_tokens)))


def money(usd: float) -> str:
    """Dollars for a person to read. Amounts under a cent keep four places: one cheap call
    costs a fraction of a cent, and "$0.00" would read as nothing recorded."""
    if usd <= 0:
        return "$0.00"
    return f"${usd:.4f}" if usd < 0.01 else f"${usd:.2f}"


@dataclass
class Ledger:
    library: Library
    caps: Caps
    run_id: str
    now: datetime = field(default_factory=lambda: datetime.now(UTC))
    job_spent: float = 0.0
    # Inside `within`: where job_spent may not go past.
    purse_ends: float | None = field(default=None, init=False, repr=False)
    # The worst cases of the calls that are under way (`hold`): not spent yet, and not free.
    held: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        learn_prices(self.library.model_prices())

    def _spent(self) -> tuple[float, float]:
        day, month = day_and_month(self.now)
        end = self.now + timedelta(days=1)
        return self.library.capped_between(day, end), self.library.capped_between(month, end)

    def headroom(self) -> float:
        day, month = self._spent()
        room = min(
            self.caps.usd_per_job - self.job_spent,
            self.caps.usd_per_day - day,
            self.caps.usd_per_month - month,
        )
        if self.purse_ends is not None:
            room = min(room, self.purse_ends - self.job_spent)
        return room - self.held

    @contextmanager
    def within(self, usd: float) -> Iterator[None]:
        """A purse inside the caps. A call made in here may start only if its worst case also
        fits under what is left of `usd`, counting what the calls in here have cost so far. It
        can only narrow the room: every cap holds as before, and so does a purse around this
        one."""
        outer = self.purse_ends
        ends = self.job_spent + max(0.0, usd)
        self.purse_ends = ends if outer is None else min(outer, ends)
        try:
            yield
        finally:
            self.purse_ends = outer

    def authorize(self, model: str, prompt: str, max_tokens: int) -> float:
        """Return the worst-case cost, or raise BudgetExceeded if it does not fit."""
        return self.authorize_tokens(model, estimate_tokens(prompt), max_tokens)

    def authorize_tokens(self, model: str, input_tokens: int, max_tokens: int) -> float:
        """Like `authorize`, for a caller that counts its own input (images are not text)."""
        worst = price(model, input_tokens, max_tokens)
        room = self.headroom()
        if worst > room:
            raise BudgetExceeded(
                f"{model}: worst case ${worst:.4f} exceeds remaining headroom ${room:.4f}"
            )
        return worst

    def hold(self, model: str, prompt: str, max_tokens: int) -> float:
        """Like `authorize`, for a call made while others are still under way: its worst case
        counts against every cap until `release`, so calls that run side by side fit under the
        caps together and not only one by one."""
        worst = self.authorize(model, prompt, max_tokens)
        self.held += worst
        return worst

    def release(self, worst: float) -> None:
        """The call is over. What it cost goes in through `record`, as for any call."""
        self.held = max(0.0, self.held - worst)

    def record(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        purpose: str,
        item_id: str | None = None,
    ) -> float:
        usd = _usd(model, input_tokens, output_tokens)
        self.job_spent += usd
        self.library.record_cost(
            run_id=self.run_id,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usd=usd,
            purpose=purpose,
            item_id=item_id,
        )
        return usd

    @contextmanager
    def paid(
        self,
        *,
        model: str,
        input_tokens: int,
        max_tokens: int,
        purpose: str,
        item_id: str | None = None,
    ) -> Iterator[None]:
        """Around one call, which starts only if its worst case fits. What a good answer cost,
        the caller records. What a useless one cost is recorded here, or no cap would ever see
        it: at its true size when that is known, else at the worst case."""
        self.authorize_tokens(model, input_tokens, max_tokens)
        try:
            yield
        except Exception as exc:
            if was_paid(exc):
                known = exc if isinstance(exc, Unusable) else None
                self.record(
                    model=model,
                    input_tokens=known.input_tokens if known else input_tokens,
                    output_tokens=known.output_tokens if known else max_tokens,
                    purpose=purpose,
                    item_id=item_id,
                )
            raise

    def reserve(
        self,
        *,
        model: str,
        input_tokens: int,
        max_tokens: int,
        purpose: str,
        item_id: str | None = None,
    ) -> int:
        """Record a call at its worst case before it is made; return the row for `settle`. A
        call that raises, times out or is killed before it is settled stays in the books at
        that worst case, never at nothing."""
        usd = _usd(model, input_tokens, max_tokens)
        self.job_spent += usd
        return self.library.record_cost(
            run_id=self.run_id,
            model=model,
            input_tokens=input_tokens,
            output_tokens=max_tokens,
            usd=usd,
            purpose=purpose,
            item_id=item_id,
        )

    def settle(self, row: int, *, model: str, input_tokens: int, output_tokens: int) -> float:
        """Replace a reserved call's worst case with what it cost. A count the provider did not
        report (zero, negative, not a number) keeps the reserved figure, as `billable` does."""
        db = self.library.db
        was = db.execute(
            "SELECT input_tokens, output_tokens, usd FROM costs WHERE id=?", (row,)
        ).fetchone()
        if was is None:
            return self.record(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                purpose="unreserved",
            )
        tin = _tokens(input_tokens) or int(was[0])
        tout = _tokens(output_tokens) or int(was[1])
        usd = _usd(model, tin, tout)
        with db:
            db.execute(
                "UPDATE costs SET input_tokens=?, output_tokens=?, usd=? WHERE id=?",
                (tin, tout, usd, row),
            )
        self.job_spent += usd - float(was[2])
        return usd

    def cancel(self, row: int) -> None:
        """Take back a reserved call that certainly cost nothing (refused before it ran)."""
        db = self.library.db
        was = db.execute("SELECT usd FROM costs WHERE id=?", (row,)).fetchone()
        if was is None:
            return
        with db:
            db.execute("DELETE FROM costs WHERE id=?", (row,))
        self.job_spent -= float(was[0])

    @contextmanager
    def reserved(
        self,
        *,
        model: str,
        input_tokens: int,
        max_tokens: int,
        purpose: str,
        item_id: str | None = None,
    ) -> Iterator[int]:
        """Like `paid`, for a job that can be stopped mid-call: the worst case is in the books
        before the call starts and stays there if the job dies. The caller settles the row it
        is given with what a good answer cost. A useless answer is settled here at its true
        size when that is known; a call that never ran is taken back."""
        self.authorize_tokens(model, input_tokens, max_tokens)
        row = self.reserve(
            model=model,
            input_tokens=input_tokens,
            max_tokens=max_tokens,
            purpose=purpose,
            item_id=item_id,
        )
        try:
            yield row
        except Exception as exc:
            if isinstance(exc, Unusable):
                self.settle(
                    row, model=model, input_tokens=exc.input_tokens, output_tokens=exc.output_tokens
                )
            elif not was_paid(exc):
                self.cancel(row)
            raise


def spent_this_month(lib: Library, purpose: str, now: datetime) -> float:
    """What the calls made for one purpose have cost since the first of the month, Eastern."""
    row = lib.db.execute(
        "SELECT COALESCE(SUM(usd), 0) FROM costs WHERE purpose=? AND ts >= ?",
        (purpose, utc_iso(day_and_month(now)[1])),
    ).fetchone()
    return float(row[0])
