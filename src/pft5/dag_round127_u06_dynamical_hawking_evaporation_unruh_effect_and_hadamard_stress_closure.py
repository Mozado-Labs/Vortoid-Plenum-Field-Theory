"""DAG wrapper for Round 127 (`U-06` -> `L7.3.20` & `L7.3.20a_NOGO`, Lean 4 §109)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round127_u06_dynamical_hawking_evaporation_unruh_effect_and_hadamard_stress_closure import (
    run_round127_fast_smoke,
    run_round127_full_verification,
)


def verify_l7320_fast_smoke() -> Dict[str, Any]:
    """Run fast Guard 0 + Lean 4 §109 + Pillar 1 symbolic + quick numerical smoke."""
    return run_round127_fast_smoke()


def verify_l7320_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run complete Round 127 U-06 dynamical Hawking, Unruh, and Hadamard stress closure audit."""
    return run_round127_full_verification(quick=quick)


__all__ = ["verify_l7320_fast_smoke", "verify_l7320_full_closure"]
