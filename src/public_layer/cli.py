"""public-layer export | check | publish (docs/public-layer.md).

    public-layer export --out DIR [--report FILE]   build the public copy; exit 1 if blocked
    public-layer check DIR                          scan a tree; exit 1 on any finding
    public-layer publish DIR --report FILE          push DIR to the public repository

Output names rules, files and lines only, never matched text.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from public_layer import export, publish
from public_layer.leakcheck import Finding

ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="public-layer")
    p.add_argument("--root", type=Path, default=ROOT)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--report", type=Path)
    c = sub.add_parser("check")
    c.add_argument("tree", type=Path)
    u = sub.add_parser("publish")
    u.add_argument("tree", type=Path)
    u.add_argument("--report", type=Path, required=True)
    u.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)

    cfg = export.load_config(a.root / export.CONFIG)
    if a.cmd == "export":
        report = export.build(a.root, a.out, cfg)
        if a.report:
            export.write_report(report, a.report)
        print(report.summary())
        return 1 if report.blocked else 0
    if a.cmd == "check":
        findings = export.checker_for(a.root, cfg).scan_tree(a.tree)
        for f in findings:
            print(f"{f.path}:{f.line} {f.rule}")
        print(f"{len(findings)} finding(s)")
        return 1 if findings else 0
    # publish
    data = json.loads(a.report.read_text(encoding="utf-8"))
    report = export.Report(
        kept=data["kept"],
        dropped=data["dropped"],
        gate=[Finding(**f) for f in data["gate"]],
        missing_required=data["missing_required"],
    )
    result = publish.publish(
        a.tree,
        cfg,
        report,
        checker=export.checker_for(a.root, cfg),
        token=os.environ.get("PUBLIC_LAYER_TOKEN", ""),
        source_repo=os.environ.get("GITHUB_REPOSITORY", "owner/avatar"),
        dry_run=a.dry_run,
    )
    print(result)
    return 0 if result.startswith(("published", "unchanged", "dry run", "off")) else 1


if __name__ == "__main__":
    sys.exit(main())
