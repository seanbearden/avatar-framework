"""avatar-scout init | run | finds | rate | score: the scout from a terminal, or from cron."""

from __future__ import annotations

import argparse
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

from research_scout.library import FEEDBACK_KINDS
from research_scout.modelconfig import gateway_misroute

from .quality import lines
from .scout import Scout


def template() -> str:
    """The interests file a newcomer starts from."""
    return (files("avatar_framework") / "interests.yaml").read_text(encoding="utf-8")


def report(run: dict[str, Any]) -> list[str]:
    """What a run did, in a few lines."""
    counts = ", ".join(f"{k} {c['fetched']} ({c['new']} new)" for k, c in run["counts"].items())
    lines = [f"Fetched: {counts or 'nothing'}"]
    lines += [f"  {source} failed, the run went on: {e}" for source, e in run["errors"].items()]
    for name in ("triage", "vet"):
        step = run[name]
        if not step:
            continue
        lines.append(f"{name.capitalize()}: {step['judged']} read, ${step['usd']:.4f}")
        if step["skipped"]:
            lines.append(f"  {step['skipped']} skipped: the call failed or the answer did not fit")
        if step["stopped"]:
            lines.append(f"  stopped early: {step['stopped'].splitlines()[0]}")
    return lines


def show(scout: Scout, limit: int) -> None:
    finds = scout.finds(limit)
    if not finds:
        print("\nNo finds yet. Try more --days, or other keywords in the interests file.")
    for f in finds:
        print(f"\n{f.score:.2f}  {f.title}\n      {f.verdict or f.step}: {f.why}\n      {f.url}")
        print(f"      rate it: avatar-scout rate {f.id} useful")


def show_left_out(scout: Scout, n: int) -> None:
    items = scout.left_out(n)
    print("Drawn at random from what it left out. Rate each one, then: avatar-scout score")
    for item in items:
        print(
            f"\n{item.title}\n      {item.url}\n      rate it: avatar-scout rate {item.id} useful"
        )
    if not items:
        print("\nNothing: every item it judged is a find, or rated.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="avatar-scout", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="write an interests file to edit")
    init.add_argument("path", nargs="?", type=Path, default=Path("interests.yaml"))

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--interests", type=Path, default=Path("interests.yaml"))
    shared.add_argument("--db", default="scout.sqlite", help="the library, a SQLite file")
    shared.add_argument("--limit", type=int, default=10, help="how many finds to show")

    run = sub.add_parser("run", parents=[shared], help="fetch what is new, judge it, show the best")
    run.add_argument("--days", type=float, default=3, help="how far back a first run looks")
    run.add_argument(
        "--model", help="claude-..., openrouter/<name>:free, or <provider>:<name> for any other"
    )
    run.add_argument(
        "--price", type=float, nargs=2, metavar=("IN", "OUT"), help="its USD per million tokens"
    )
    run.add_argument("--items", type=int, default=10, help="with --model: how many it reads")
    run.add_argument("--max-usd", type=float, default=0.25, help="with --model: stop before this")

    finds = sub.add_parser("finds", parents=[shared], help="show the best finds again")
    finds.add_argument(
        "--left-out", type=int, metavar="N", help="N random items it left out, to rate as well"
    )
    sub.add_parser("score", parents=[shared], help="how good its finds are, by your ratings")

    rate = sub.add_parser("rate", parents=[shared], help="say what a find was worth")
    rate.add_argument("id")
    rate.add_argument("kind", choices=sorted(FEEDBACK_KINDS))
    args = p.parse_args(argv)

    if args.command == "init":
        if args.path.exists():
            p.error(f"{args.path} is already there")
        args.path.write_text(template(), encoding="utf-8")
        print(f"Wrote {args.path}. Put your own problems in it, then: avatar-scout run")
        return 0
    if not args.interests.exists():
        p.error(f"no {args.interests}; start with: avatar-scout init")
    if why := gateway_misroute():
        p.error(why)

    options: dict[str, Any] = {}
    if args.command == "run":
        options = {
            "model": args.model,
            "price": tuple(args.price) if args.price else None,
            "triage_items": args.items,
            "max_usd": args.max_usd,
        }
    elif not Path(args.db).exists():
        p.error(f"no {args.db}; start with: avatar-scout run")
    try:
        scout = Scout(args.interests, db=args.db, **options)
    except (ValueError, RuntimeError, ImportError) as exc:
        p.error(str(exc))
    with scout:
        if args.command == "rate":
            try:
                scout.rate(args.id, args.kind)
            except KeyError as exc:
                p.error(str(exc.args[0]))
            print("Noted.")
            return 0
        if args.command == "run":
            result = scout.run(days=args.days)
            print("\n".join(report(result)))
            show(scout, args.limit)
            # Every source failing is a failed run, for the scheduler that started it.
            return 1 if result["errors"] and not result["counts"] else 0
        if args.command == "score":
            print("\n".join(lines(scout.quality())))
        elif args.left_out:
            show_left_out(scout, args.left_out)
        else:
            show(scout, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
