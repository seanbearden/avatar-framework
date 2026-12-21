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
    _cost(ctx, 9, "vet", 0.5)
    out = run_with(SpendByPurpose, ctx)
    assert "| triage |" in out.text and "| vet |" in out.text
    assert "$1.50" in out.text and "$0.50" in out.text
    assert out.push and "doubled" in out.push
