#!/usr/bin/env python3
"""
Synchronized View Exporter for the VPFT Proof Dependency DAG (Schema v1.2)
==========================================================================
Loads `PFT_5.0/proof_graph/vpft_dag.yaml`, enforces all pure-theory Schema v1.2
governance gates and workspace AST/Lean/discovery-ledger coupling checks (without
blocking on manuscript `.tex` slices), and writes synchronized artifacts:
  - docs/VPFT_THEORY_ROADMAP.md
  - docs/vpft_wbs_dashboard.md
  - docs/vpft_logic_tree.mmd
  - docs/vpft_split_scorecard.md
  - docs/vpft_nogo_ledger.md
  - docs/narrative_planks_PaperI_EFT.md (when PaperI_EFT slice is present)
  - docs/narrative_planks_Paper1.md (when Paper1 slice is present)
  - theory/generated_dag_ledger.tex
  - proof_graph/releases/paper1_v1_manifest.json
  - proof_graph/releases/paperI_eft_v1_manifest.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import List, Optional


def _load_dag_module(project_root: Path):
    """Import `src/pft5/proof_dag_engine.py` directly without triggering heavy package `__init__`."""
    engine_path = project_root / "src" / "pft5" / "proof_dag_engine.py"
    spec = importlib.util.spec_from_file_location("vpft_proof_dag_engine", engine_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {engine_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def export_all_views(project_root: Path) -> int:
    pde = _load_dag_module(project_root)
    dag = pde.ProofDAG.load_workspace_dag(project_root)

    # Enforce pure-theory gates and code/Lean/ledger coupling before exporting
    # (Publication slices are audited on demand via --audit-paper <SLICE>.)
    errors: List[str] = []
    errors.extend(dag.audit_all_gates())
    errors.extend(dag.audit_workspace_coupling(project_root=project_root))

    if errors:
        print("Proof DAG audit failed — refusing to export stale views:", file=sys.stderr)
        for err in errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1

    docs_dir = project_root / "docs"
    theory_dir = project_root / "theory"
    releases_dir = project_root / "proof_graph" / "releases"
    docs_dir.mkdir(parents=True, exist_ok=True)
    releases_dir.mkdir(parents=True, exist_ok=True)

    has_paper_i = "PaperI_EFT" in dag.publication_slices
    has_paper1 = "Paper1" in dag.publication_slices

    (docs_dir / "VPFT_THEORY_ROADMAP.md").write_text(
        dag.export_theory_roadmap_markdown() + "\n",
        encoding="utf-8",
    )
    (docs_dir / "vpft_logic_tree.mmd").write_text(
        dag.export_mermaid(paper_scope="PaperI_EFT" if has_paper_i else None) + "\n",
        encoding="utf-8",
    )
    (docs_dir / "vpft_wbs_dashboard.md").write_text(
        dag.export_wbs_dashboard() + "\n",
        encoding="utf-8",
    )
    (docs_dir / "vpft_split_scorecard.md").write_text(
        dag.export_split_scorecard_markdown(paper_scope=None) + "\n",
        encoding="utf-8",
    )
    (docs_dir / "vpft_nogo_ledger.md").write_text(
        dag.export_nogo_ledger_markdown() + "\n",
        encoding="utf-8",
    )
    if has_paper_i:
        (docs_dir / "narrative_planks_PaperI_EFT.md").write_text(
            dag.export_narrative_markdown(paper_scope="PaperI_EFT") + "\n",
            encoding="utf-8",
        )
    if has_paper1:
        (docs_dir / "narrative_planks_Paper1.md").write_text(
            dag.export_narrative_markdown(paper_scope="Paper1") + "\n",
            encoding="utf-8",
        )
    (theory_dir / "generated_dag_ledger.tex").write_text(
        dag.export_latex_paper3_table(paper_scope=None) + "\n",
        encoding="utf-8",
    )

    manifest_bits: List[str] = []
    if has_paper1:
        m_paper1 = dag.export_freeze_manifest("Paper1")
        (releases_dir / "paper1_v1_manifest.json").write_text(
            json.dumps(m_paper1, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_bits.append(f"Paper1 sha256={m_paper1['sha256'][:12]}...")
    if has_paper_i:
        m_paper_i = dag.export_freeze_manifest("PaperI_EFT")
        (releases_dir / "paperI_eft_v1_manifest.json").write_text(
            json.dumps(m_paper_i, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_bits.append(f"PaperI_EFT sha256={m_paper_i['sha256'][:12]}...")

    suffix = ("; " + ", ".join(manifest_bits)) if manifest_bits else ""
    print(f"Exported all VPFT Complete-Theory Proof DAG views ({len(dag.nodes)} nodes{suffix}).")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export VPFT Proof DAG synchronized artifacts.")
    parser.add_argument("--all", action="store_true", help="Export all views and freeze manifests (default).")
    args = parser.parse_args(argv)
    _ = args.all
    project_root = Path(__file__).resolve().parents[1]
    return export_all_views(project_root)


if __name__ == "__main__":
    raise SystemExit(main())
