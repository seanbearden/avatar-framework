"""Where the money went this week, by purpose and model. Written by hand as the pattern the
avatar's own skills follow (docs/skills.md)."""

from __future__ import annotations

from datetime import timedelta

from .base import Context, Skill, SkillResult, register


@register
class SpendByPurpose(Skill):
    name = "spend_by_purpose"
    description = "This week's model spend, by what it was for and which model, against last week"
    gap = ""

    def run(self, ctx: Context) -> SkillResult:
        week = ctx.now - timedelta(days=7)
        before = ctx.now - timedelta(days=14)
        now_rows = ctx.query(
            "SELECT purpose, model, COUNT(*) AS calls, SUM(usd) AS usd FROM costs "
            "WHERE ts >= ? AND ts < ? GROUP BY purpose, model ORDER BY usd DESC",
            (week.isoformat(), ctx.now.isoformat()),
        )
        last = ctx.query(
            "SELECT COALESCE(SUM(usd), 0) AS usd FROM costs WHERE ts >= ? AND ts < ?",
            (before.isoformat(), week.isoformat()),
        )
        total = sum(float(r["usd"] or 0) for r in now_rows)
        previous = float(last[0]["usd"] or 0) if last else 0.0
        lines = [
            "# Spend this week",
            "",
            f"${total:.2f} in the last 7 days (the 7 before: ${previous:.2f}).",
            "",
        ]
        if not now_rows:
            lines.append("No paid calls.")
        else:
            lines += ["| Purpose | Model | Calls | USD |", "|---|---|---:|---:|"]
            for r in now_rows:
                lines.append(
                    f"| {r['purpose']} | {r['model']} | {r['calls']} | {float(r['usd'] or 0):.3f} |"
                )
        push = None
        if previous > 0 and total > 2 * previous and total >= 1.0:
            push = f"Spend doubled this week: ${total:.2f} against ${previous:.2f}."
        # Purposes and model names hold nothing private, so the chat may quote this.
        return SkillResult("\n".join(lines), push=push, public=True)
