"""DAG wrapper for Round 129 (`U-13` -> `L5.2.30` & `L5.2.30a_NOGO`, Lean 4 §111)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round129_u13_matter_enhanced_msw_neutrino_resonance_and_nsi_bounds_closure import (
    run_round129_fast_smoke,
    run_round129_full_verification,
)


def verify_l5230_fast_smoke() -> Dict[str, Any]:
    """Run fast Guard 0 + Lean 4 §111 + Pillar 1 symbolic + quick numerical smoke."""
    return run_round129_fast_smoke()


def verify_l5230_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run complete Round 129 U-13 MSW neutrino resonance & NSI closure audit."""
    return run_round129_full_verification(quick=quick)


__all__ = ["verify_l5230_fast_smoke", "verify_l5230_full_closure"]
