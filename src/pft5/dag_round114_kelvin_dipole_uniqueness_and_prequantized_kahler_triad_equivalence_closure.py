r"""Thin DAG verifier wrapper for VPFT Round 114 (`L0.0.8` & `L0.0.8a_NOGO` `CERTIFIED_BU`,
Architecture, Core Lean 4 §96 Tier-1, `NG-IV.166a/b`). Not eagerly imported in `pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round114_kelvin_dipole_uniqueness_and_prequantized_kahler_triad_equivalence_closure import (
    audit_round114_pure_bu_quarantine,
    run_round114_fast_smoke,
    run_round114_full_verification,
)


def verify_l008_fast_smoke() -> Dict[str, Any]:
    """Tier-2 fast smoke for L0.0.8 & L0.0.8a_NOGO (< 2s)."""
    return run_round114_fast_smoke()


def verify_l008_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 3-pillar pure-BU verification for L0.0.8 & L0.0.8a_NOGO."""
    return run_round114_full_verification(quick=quick)


__all__ = [
    "audit_round114_pure_bu_quarantine",
    "verify_l008_fast_smoke",
    "verify_l008_full_closure",
]
