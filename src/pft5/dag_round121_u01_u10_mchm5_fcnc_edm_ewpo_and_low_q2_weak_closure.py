"""DAG wrapper for Round 121 (U-01 + U-10 -> L5.2.28 & L5.2.28a_NOGO, Core Lean 4 sec 103)."""
from __future__ import annotations

from typing import Any, Dict

from ._round121_u01_u10_mchm5_fcnc_edm_ewpo_and_low_q2_weak_closure import (
    run_round121_fast_smoke,
    run_round121_full_verification,
)


def verify_l5228_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §103 presence, & pure-BU SymPy Pillar 1."""
    return run_round121_fast_smoke()


def verify_l5228_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar U-01 + U-10 FCNC/EDM/EWPO/low-Q^2 weak-mixing closure."""
    return run_round121_full_verification(quick=quick)
