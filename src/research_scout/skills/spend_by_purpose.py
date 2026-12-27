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
            "SELECT purpose, SUM(usd) AS usd FROM costs WHERE ts >= ? AND ts < ? GROUP BY purpose",
            (before.isoformat(), week.isoformat()),
        )
        first = ctx.query("SELECT MIN(ts) AS ts FROM costs WHERE usd > 0")
        total = sum(float(r["usd"] or 0) for r in now_rows)
        was = {r["purpose"]: float(r["usd"] or 0) for r in last}
        previous = sum(was.values())
        # A week that paid work began in is not a usual week: against it, any full week "doubled".
        full_week_before = bool(first and first[0]["ts"] and first[0]["ts"] <= before.isoformat())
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
        if full_week_before and previous > 0 and total > 2 * previous and total >= 1.0:
            by_purpose: dict[str, float] = {}
            for r in now_rows:
                by_purpose[r["purpose"]] = by_purpose.get(r["purpose"], 0.0) + float(r["usd"] or 0)
            top = sorted(by_purpose.items(), key=lambda kv: -kv[1])[:3]
            most = ", ".join(f"{p} ${usd:.2f} (was ${was.get(p, 0.0):.2f})" for p, usd in top)
            push = f"Spend more than doubled: ${total:.2f} this week, ${previous:.2f} last. {most}."
        # Purposes and model names hold nothing private, so the chat may quote this.
        return SkillResult("\n".join(lines), push=push, public=True)
