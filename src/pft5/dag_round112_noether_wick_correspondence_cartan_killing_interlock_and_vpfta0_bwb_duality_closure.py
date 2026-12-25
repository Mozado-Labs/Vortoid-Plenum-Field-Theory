r"""Thin DAG verifier wrapper for VPFT Round 112 (`L0.0.7` & `L0.0.7a_NOGO` `CERTIFIED_BU`,
Architecture, Core Lean 4 §94 Tier-1, `NG-IV.164a/b`). Not eagerly imported in `pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round112_noether_wick_correspondence_cartan_killing_interlock_and_vpfta0_bwb_duality_closure import (
    audit_round112_pure_bu_quarantine,
    run_round112_fast_smoke,
    run_round112_full_verification,
)


def verify_l007_fast_smoke() -> Dict[str, Any]:
    """Tier-2 fast smoke for L0.0.7 & L0.0.7a_NOGO (< 2s)."""
    return run_round112_fast_smoke()


def verify_l007_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 3-pillar pure-BU verification for L0.0.7 & L0.0.7a_NOGO."""
    return run_round112_full_verification(quick=quick)


__all__ = [
    "audit_round112_pure_bu_quarantine",
    "verify_l007_fast_smoke",
    "verify_l007_full_closure",
]
