"""DAG wrapper for Round 130 (`U-14` -> `L6.4.15` & `L6.4.15a_NOGO`, Lean 4 §112)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round130_u14_discrete_cpt_lattice_algebra_and_antimatter_closure import (
    run_round130_fast_smoke,
    run_round130_full_verification,
)


def verify_l6415_fast_smoke() -> Dict[str, Any]:
    """Run fast Guard 0 + Lean 4 §112 + Pillar 1 symbolic + quick numerical smoke."""
    return run_round130_fast_smoke()


def verify_l6415_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run complete Round 130 U-14 discrete CPT lattice algebra & antimatter WEP audit."""
    return run_round130_full_verification(quick=quick)


__all__ = ["verify_l6415_fast_smoke", "verify_l6415_full_closure"]
