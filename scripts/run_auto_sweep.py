#!/usr/bin/env python3
r"""Fast Standalone CLI for the VPFT Autonomous 4-Depth Equation-Sweep & Auto-Drill Engine.

Uses the lightweight `types.ModuleType("pft5")` bypass so cold runs finish in `< 15 s`:
  .venv/bin/python scripts/run_auto_sweep.py --profile full --max-depth 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import types
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

pft5_pkg = types.ModuleType("pft5")
pft5_pkg.__path__ = [str(SRC_DIR / "pft5")]
sys.modules["pft5"] = pft5_pkg

from pft5.auto_sweep_engine import render_dossier_markdown, run_autonomous_sweep  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="VPFT Autonomous 4-Depth Equation-Sweep & Recursive Auto-Drill CLI"
    )
    parser.add_argument(
        "--profile",
        choices=("quick", "full", "tier-s"),
        default="full",
        help="Sweep breadth profile (default: full).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        choices=(0, 1, 2, 3),
        help="Maximum recursive drill depth (0=sweep, 1=locus/deformation, 2=10-seed certify, 3=DAG match).",
    )
    parser.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None, help="Optional path to write JSON dossier.")
    parser.add_argument("--md-out", "--out-md", dest="md_out", type=Path, default=None, help="Optional path to write Markdown dossier.")
    parser.add_argument(
        "--exclude-known",
        action="store_true",
        help="Exclude hits already promoted into the Proof DAG (show only novel leads beyond --known-round).",
    )
    parser.add_argument(
        "--known-round",
        type=int,
        default=25,
        help="Highest promoted round excluded by --exclude-known (default: 25).",
    )
    args = parser.parse_args(argv)

    report = run_autonomous_sweep(
        profile=args.profile,
        max_depth=args.max_depth,
        project_root=PROJECT_ROOT,
        exclude_known=args.exclude_known,
        known_up_to_round=args.known_round,
    )
    md_text = render_dossier_markdown(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text + "\n", encoding="utf-8")

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
