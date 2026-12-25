r"""Thin DAG verifier wrapper for VPFT Round 95 (`L8.1.18` `CERTIFIED_BU`, Track C Step C3,
Core Lean 4 §77, `NG-IV.146a/b`). Not eagerly imported in `pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round95_polycrystalline_4form_coherence_variational_audit_minihalo_evaporation_and_kids1000_efe_lensing_closure import (
    audit_round95_dual_track_quarantine,
    run_round95_fast_smoke,
    run_round95_full_verification,
)


def verify_l8118_fast_smoke() -> Dict[str, Any]:
    """Tier-2 fast smoke for L8.1.18 (< 2s)."""
    return run_round95_fast_smoke()


def verify_l8118_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 3-grid pure-BU + quarantined Pillar 4 verification for L8.1.18."""
    return run_round95_full_verification(quick=quick)


__all__ = [
    "audit_round95_dual_track_quarantine",
    "verify_l8118_fast_smoke",
    "verify_l8118_full_closure",
]
