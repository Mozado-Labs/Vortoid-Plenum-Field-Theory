"""DAG verification wrapper for L7.3.15 & L7.3.15a_NOGO (Round 101, M-03, Core Lean 4 §83)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round101_single_sigma_rhf_variational_consistency_and_calibrated_eos import (
    run_round101_fast_smoke,
    run_round101_full_verification,
)


def verify_l7315_fast_smoke() -> Dict[str, Any]:
    return run_round101_fast_smoke()


def verify_l7315_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round101_full_verification(quick=quick)
