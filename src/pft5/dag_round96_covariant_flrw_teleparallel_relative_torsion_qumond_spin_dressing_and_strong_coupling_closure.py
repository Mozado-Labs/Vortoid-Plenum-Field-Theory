"""DAG verification wrapper for L8.1.19 (Round 96, Track C Step C4, Core Lean 4 §78)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round96_covariant_flrw_teleparallel_relative_torsion_qumond_spin_dressing_and_strong_coupling_closure import (
    run_round96_fast_smoke,
    run_round96_full_verification,
)


def verify_l8119_fast_smoke() -> Dict[str, Any]:
    return run_round96_fast_smoke()


def verify_l8119_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round96_full_verification(quick=quick)
