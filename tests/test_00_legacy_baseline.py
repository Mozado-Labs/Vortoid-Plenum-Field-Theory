"""Baseline reproducibility tests for PFT 4.35 reference checkers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
PFT435_REF = ROOT / "PFT_4.35_ref"

pytestmark = pytest.mark.skipif(
    not PFT435_REF.exists(),
    reason="Legacy sibling PFT_4.35_ref/ directory is local-only and excluded from git.",
)


def _run_legacy(rel_path: str) -> subprocess.CompletedProcess[str]:
    script = PFT435_REF / rel_path
    assert script.exists(), f"Missing reference script: {script}"
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=str(PFT435_REF),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )


def test_legacy_operational_metric_identities() -> None:
    proc = _run_legacy("theory/operational_metric_20260916/check_identities.py")
    data = json.loads(proc.stdout)
    assert data["passed"] == len(data["checks"])
    assert all(data["checks"].values())


def test_legacy_gp_periodic_cover() -> None:
    proc = _run_legacy("supporting_artifacts/check_gp_periodic_cover.py")
    data = json.loads(proc.stdout)
    assert data["checks_pass"] is True
    assert data["periodic_cover"]["port_count"] == 41472
    assert data["periodic_cover"]["route_count"] == 82944


def test_legacy_port_phase_bloch() -> None:
    proc = _run_legacy("supporting_artifacts/check_port_phase_bloch.py")
    data = json.loads(proc.stdout)
    assert all(data["checks"].values())
    assert abs(data["target_acoustic_coefficient"] - 4.0 / 3.0) < 1e-12


def test_legacy_villain_coframe_dual() -> None:
    proc = _run_legacy("supporting_artifacts/check_villain_coframe_dual.py")
    assert "PASS actual quotient port complex: 24 ports, 48 routes, 12 faces" in proc.stdout
    assert "PASS positive sector compliances cannot produce dual ratio -1/2" in proc.stdout
