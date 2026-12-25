"""DAG verification wrapper for L8.1.23* (Round 107, F-01, Core Lean 4 §89)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round107_nonlinear_curved_dirac_bergmann_zero_param_bao_wigner_seitz_s8_and_low_l_isw import (
    run_round107_fast_smoke,
    run_round107_full_verification,
)


def verify_l8123_fast_smoke() -> Dict[str, Any]:
    return run_round107_fast_smoke()


def verify_l8123_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round107_full_verification(quick=quick)
