"""DAG wrapper for Round 126 (`U-12` -> `L6.4.14` & `L6.4.14a_NOGO`, Lean 4 §108)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round126_u12_nonperturbative_strong_field_qed_schwinger_magnetar_birefringence_and_luxe_closure import (
    run_round126_fast_smoke,
    run_round126_full_verification,
)


def verify_l6414_fast_smoke() -> Dict[str, Any]:
    """Run fast Guard 0 + Lean 4 §108 + Pillar 1 symbolic + quick numerical smoke."""
    return run_round126_fast_smoke()


def verify_l6414_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run complete Round 126 U-12 nonperturbative strong-field QED, Schwinger, & magnetar audit."""
    return run_round126_full_verification(quick=quick)


__all__ = ["verify_l6414_fast_smoke", "verify_l6414_full_closure"]
