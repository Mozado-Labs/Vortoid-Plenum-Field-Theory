"""DAG wrapper for Round 132 (`U-02a` -> `L7.3.22` & `L7.3.22a_NOGO`, Core Lean 4 §114)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round132_u02a_quenched_su3_thermal_deconfinement_and_cfl_neutron_star_closure import (
    run_round132_fast_smoke,
    run_round132_full_verification,
)


def verify_l7322_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §114 presence, Pillar 1 SymPy, quick Pillars 2-3, & Pillar 4 L4 manifest."""
    return run_round132_fast_smoke()


def verify_l7322_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar U-02a quenched SU(3)_c deconfinement, QHC-CFL NS match, & Colab L4 closure."""
    return run_round132_full_verification(quick=quick)


__all__ = ["verify_l7322_fast_smoke", "verify_l7322_full_closure"]
