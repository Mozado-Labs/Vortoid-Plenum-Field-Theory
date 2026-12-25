"""DAG verification wrapper for L1.1.11* (Round 104, F-04, Core Lean 4 §86)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round104_seeley_dewitt_coupled_pitch_beltrami_impedance_and_cavendish_threshold import (
    run_round104_fast_smoke,
    run_round104_full_verification,
)


def verify_l1111_fast_smoke() -> Dict[str, Any]:
    return run_round104_fast_smoke()


def verify_l1111_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round104_full_verification(quick=quick)
