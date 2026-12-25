"""DAG verification wrapper for L5.2.26* (Round 105, F-02, Core Lean 4 §87)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round105_hall_rasin_vub_nogo_open_chain_strong_cp_and_cogenesis_cp_sign import (
    run_round105_fast_smoke,
    run_round105_full_verification,
)


def verify_l5226_fast_smoke() -> Dict[str, Any]:
    return run_round105_fast_smoke()


def verify_l5226_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round105_full_verification(quick=quick)
