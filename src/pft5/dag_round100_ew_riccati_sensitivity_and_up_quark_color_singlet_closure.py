"""DAG verification wrapper for L5.2.25 & L5.2.25a_NOGO (Round 100, C-05 / M-01 / F-02, Core Lean 4 §82)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round100_ew_riccati_sensitivity_and_up_quark_color_singlet_closure import (
    run_round100_fast_smoke,
    run_round100_full_verification,
)


def verify_l5225_fast_smoke() -> Dict[str, Any]:
    return run_round100_fast_smoke()


def verify_l5225_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round100_full_verification(quick=quick)
