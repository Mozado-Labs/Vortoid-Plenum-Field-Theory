r"""Thin DAG verifier wrapper for VPFT Round 94 (`L8.1.17` `CERTIFIED_BU`, Track C Step C2,
Core Lean 4 §76, `NG-IV.145a/b/c`). Not eagerly imported in `pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round94_four_form_wv_portal_grain_wall_kinetic_jeans_and_seam_compliance_screening_closure import (
    audit_round94_dual_track_quarantine,
    run_round94_fast_smoke,
    run_round94_full_verification,
)


def verify_l8117_fast_smoke() -> Dict[str, Any]:
    """Tier-2 fast smoke for L8.1.17 (< 2s)."""
    return run_round94_fast_smoke()


def verify_l8117_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 3-grid pure-BU + quarantined Pillar 4 verification for L8.1.17."""
    return run_round94_full_verification(quick=quick)


__all__ = [
    "audit_round94_dual_track_quarantine",
    "verify_l8117_fast_smoke",
    "verify_l8117_full_closure",
]
