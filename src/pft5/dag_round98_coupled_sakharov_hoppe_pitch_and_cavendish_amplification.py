"""DAG verification wrapper for L1.1.10 & L1.1.10a_NOGO (Round 98, M-02a / F-04, Core Lean 4 §80)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round98_coupled_sakharov_hoppe_pitch_and_cavendish_amplification import (
    run_round98_fast_smoke,
    run_round98_full_verification,
)


def verify_l1110_fast_smoke() -> Dict[str, Any]:
    return run_round98_fast_smoke()


def verify_l1110_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round98_full_verification(quick=quick)
