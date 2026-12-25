"""DAG wrapper for L8.1.24 & L8.1.24a_NOGO (Round 110: Unified Three-Scale Zero-Parameter
Master Dielectric Susceptibility Operator & Six-Regime Closure, Step 3, Core Lean 4 §92).
"""
from __future__ import annotations

from typing import Any, Dict

from ._round110_unified_three_scale_master_dielectric_operator_and_six_regime_closure import (
    run_round110_fast_smoke,
    run_round110_full_verification,
)


def verify_l8124_fast_smoke() -> Dict[str, Any]:
    """Fast pure-BU AST-quarantine, Lean 4 §92 presence, & 3-scale sum-rule smoke check."""
    return run_round110_fast_smoke()


def verify_l8124_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar L8.1.24* unified 3-scale master dielectric susceptibility closure."""
    return run_round110_full_verification(quick=quick)
