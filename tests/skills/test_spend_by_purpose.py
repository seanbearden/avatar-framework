from datetime import timedelta

from research_scout.skills.base import FakeContext, run_with
from research_scout.skills.spend_by_purpose import SpendByPurpose


def _cost(ctx: FakeContext, days_ago: float, purpose: str, usd: float) -> None:
    ts = (ctx.now - timedelta(days=days_ago)).isoformat()
    ctx.db.execute(
        "INSERT INTO costs (ts, run_id, model, input_tokens, output_tokens, usd, purpose) "
        "VALUES (?, 'r', 'claude-haiku-5-5', 10, 10, ?, ?)",
        (ts, usd, purpose),
    )


def test_empty_week() -> None:
    out = run_with(SpendByPurpose, FakeContext())
    assert "No paid calls" in out.text
    assert out.push is None
    assert out.public


def test_groups_and_pushes_when_doubled() -> None:
    ctx = FakeContext()
    _cost(ctx, 1, "triage", 0.9)
    _cost(ctx, 2, "vet", 0.6)
    _cost(ctx, 2, "vet", 0.1)
    _cost(ctx, 3, "chat", 0.02)
    _cost(ctx, 3, "brief", 0.01)
    _cost(ctx, 9, "vet", 0.5)
    _cost(ctx, 15, "vet", 0.5)
    out = run_with(SpendByPurpose, ctx)
    assert "| triage |" in out.text and "| vet |" in out.text
    assert "$1.63" in out.text and "$0.50" in out.text
    assert out.push == (
        "Spend more than doubled: $1.63 this week, $0.50 last. "
        "triage $0.90 (was $0.00), vet $0.70 (was $0.50), chat $0.02 (was $0.00)."
    )


def test_no_push_when_paid_work_began_during_the_week_before() -> None:
    ctx = FakeContext()
    _cost(ctx, 1, "kalshi", 23.69)
    _cost(ctx, 9, "kalshi", 2.13)
    out = run_with(SpendByPurpose, ctx)
    assert "$23.69" in out.text and "$2.13" in out.text
    assert out.push is None


def test_no_push_when_spend_did_not_double() -> None:
    ctx = FakeContext()
    _cost(ctx, 1, "vet", 1.5)
    _cost(ctx, 9, "vet", 1.0)
    _cost(ctx, 15, "vet", 1.0)
    assert run_with(SpendByPurpose, ctx).push is None
