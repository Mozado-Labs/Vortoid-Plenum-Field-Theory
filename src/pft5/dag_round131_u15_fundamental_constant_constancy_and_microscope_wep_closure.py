"""DAG wrapper for Round 131 (`U-15` -> `L8.1.28` & `L8.1.28a_NOGO`, Lean 4 §113)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round131_u15_fundamental_constant_constancy_and_microscope_wep_closure import (
    run_round131_fast_smoke,
    run_round131_full_verification,
)


def verify_l8128_fast_smoke() -> Dict[str, Any]:
    """Run fast Guard 0 + Lean 4 §113 + Pillar 1 symbolic + quick numerical smoke."""
    return run_round131_fast_smoke()


def verify_l8128_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run complete Round 131 U-15 fundamental-constant constancy & MICROSCOPE WEP audit."""
    return run_round131_full_verification(quick=quick)


__all__ = ["verify_l8128_fast_smoke", "verify_l8128_full_closure"]
