"""DAG verification wrapper for L8.1.20* & L8.1.21* (Round 103, C-06 / C-07 / C-08 / M-05 / F-01, Core Lean 4 §85)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round103_cassini_gaia_nogo_thaw_qumond_s8_and_stueckelberg_dirac_bergmann import (
    run_round103_fast_smoke,
    run_round103_full_verification,
)


def verify_l8120_l8121_fast_smoke() -> Dict[str, Any]:
    return run_round103_fast_smoke()


def verify_l8120_l8121_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round103_full_verification(quick=quick)
