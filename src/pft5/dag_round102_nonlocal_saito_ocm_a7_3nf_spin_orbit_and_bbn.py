"""DAG verification wrapper for L7.3.16 & L7.3.16a_NOGO (Round 102, M-04 / F-09, Core Lean 4 §84)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round102_nonlocal_saito_ocm_a7_3nf_spin_orbit_and_bbn import (
    run_round102_fast_smoke,
    run_round102_full_verification,
)


def verify_l7316_fast_smoke() -> Dict[str, Any]:
    return run_round102_fast_smoke()


def verify_l7316_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round102_full_verification(quick=quick)
