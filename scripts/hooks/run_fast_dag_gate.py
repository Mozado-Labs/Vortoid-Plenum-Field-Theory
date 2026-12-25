#!/usr/bin/env python3
"""
Antigravity Stop Hook: Fast Proof Dependency DAG Gate (< 1s)
=============================================================
Executes `src/pft5/proof_dag_engine.py --audit-json` directly (bypassing heavy
pft5/__init__.py imports) whenever an agent turn completes. Blocks ending the
turn with `{"decision": "continue", "reason": ...}` if any v1.0/v1.1 gate or
workspace AST/LaTeX coupling check fails, while respecting Antigravity's
`continuationActive` and terminal-reason loop guards.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict


STOP_ALLOW_REASONS = {
    "USER_CANCELED",
    "ERROR",
    "MAX_INVOCATIONS",
    "MAX_FORCED_INVOCATIONS",
    "MAX_TOKEN_BUDGET_EXCEEDED",
    "TERMINAL_CUSTOM_HOOK",
}


def evaluate_stop_payload(payload: Dict[str, Any], engine_override: Path | None = None) -> Dict[str, Any]:
    """Run the fast Proof DAG gate and return an Antigravity Stop decision JSON object."""
    if payload.get("continuationActive") is True or payload.get("stop_hook_active") is True:
        return {"decision": "allow"}

    try:
        exec_num = int(payload.get("executionNum") or 0)
    except (TypeError, ValueError):
        exec_num = 0
    if exec_num >= 2:
        return {"decision": "allow"}

    if payload.get("terminationReason") in STOP_ALLOW_REASONS:
        return {"decision": "allow"}

    project_root = Path(__file__).resolve().parents[2]
    engine = engine_override or (project_root / "src" / "pft5" / "proof_dag_engine.py")
    if not engine.exists():
        return {"decision": "allow"}

    errors = []
    gates_passed = False
    if engine_override is None:
        try:
            spec = importlib.util.spec_from_file_location("vpft_fast_dag_engine", engine)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load spec for {engine}")
            pde = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = pde
            spec.loader.exec_module(pde)
            dag_path = project_root / "proof_graph" / "vpft_dag.yaml"
            if dag_path.exists():
                merged = pde._load_registry_dict(dag_path)
                dag = pde.ProofDAG(merged, source_path=dag_path.resolve())
                errors = dag.audit_all_gates()
                errors.extend(dag.audit_workspace_coupling(project_root=project_root))
                gates_passed = len(errors) == 0
            else:
                return {"decision": "allow"}
        except Exception as exc:
            errors = [f"{type(exc).__name__}: {exc}"]
            gates_passed = False
    else:
        try:
            proc = subprocess.run(
                [sys.executable, str(engine), "--audit-json"],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                timeout=12,
            )
        except subprocess.TimeoutExpired:
            return {
                "decision": "continue",
                "reason": "VPFT Proof DAG Stop Gate timed out after 12s; verify proof_dag_engine.py --audit-json runs cleanly.",
            }
        except OSError as exc:
            return {
                "decision": "continue",
                "reason": f"VPFT Proof DAG Stop Gate could not invoke {engine}: {exc}",
            }

        try:
            audit = json.loads(proc.stdout.strip() or "{}")
        except json.JSONDecodeError:
            audit = {}

        gates_passed = proc.returncode == 0 and audit.get("gates_passed") is True
        if not gates_passed:
            errors = list(audit.get("errors") or [])
            if not errors:
                detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                errors = [detail[:600]]

    if gates_passed:
        # Auto-refresh Theory Roadmap & WBS Dashboard if any proof_graph YAML is newer
        try:
            proof_graph_dir = project_root / "proof_graph"
            yaml_files = list(proof_graph_dir.rglob("*.yaml")) if proof_graph_dir.exists() else []
            roadmap_doc = project_root / "docs" / "VPFT_THEORY_ROADMAP.md"
            dashboard_doc = project_root / "docs" / "vpft_wbs_dashboard.md"
            exporter = project_root / "scripts" / "export_proof_views.py"
            if yaml_files and exporter.exists():
                max_yaml_mtime = max(p.stat().st_mtime for p in yaml_files)
                needs_refresh = (
                    not roadmap_doc.exists()
                    or not dashboard_doc.exists()
                    or roadmap_doc.stat().st_mtime < max_yaml_mtime
                    or dashboard_doc.stat().st_mtime < max_yaml_mtime
                )
                if needs_refresh:
                    subprocess.run(
                        [sys.executable, str(exporter), "--all"],
                        cwd=str(project_root),
                        capture_output=True,
                        text=True,
                        timeout=8,
                    )
        except Exception:
            pass
        return {"decision": "allow"}

    shown = errors[:10]
    bullets = "\n".join(f"- {err}" for err in shown)
    if len(errors) > 10:
        bullets += f"\n- ... ({len(errors) - 10} more error(s))"

    return {
        "decision": "continue",
        "reason": (
            "VPFT Proof DAG Stop Gate failed (<1s audit). "
            "Resolve these Schema v1.1 / coupling violations before completing the turn:\n"
            + bullets
        ),
    }


def main() -> int:
    raw = sys.stdin.read().strip()
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        payload = {}

    if not isinstance(payload, dict):
        payload = {}

    result = evaluate_stop_payload(payload)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
