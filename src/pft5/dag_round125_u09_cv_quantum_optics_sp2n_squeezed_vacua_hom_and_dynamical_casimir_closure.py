"""DAG wrapper for Round 125 (`U-09` -> `L6.3.5` & `L6.3.5a_NOGO`, Lean 4 §107)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round125_u09_cv_quantum_optics_sp2n_squeezed_vacua_hom_and_dynamical_casimir_closure import (
    run_round125_fast_smoke,
    run_round125_full_verification,
)


def verify_l635_fast_smoke() -> Dict[str, Any]:
    """Run fast Guard 0 + Lean 4 §107 + Pillar 1 symbolic + quick numerical smoke."""
    return run_round125_fast_smoke()


def verify_l635_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run complete Round 125 U-09 CV quantum optics, Sp(24,R) DCE, HOM, & TMSV audit."""
    return run_round125_full_verification(quick=quick)


__all__ = ["verify_l635_fast_smoke", "verify_l635_full_closure"]
