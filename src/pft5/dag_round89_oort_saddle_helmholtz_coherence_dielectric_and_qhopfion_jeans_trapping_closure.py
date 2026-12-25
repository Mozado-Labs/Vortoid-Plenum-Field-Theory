"""Thin ProofDAG verification wrapper for Round 89 (Track A Step A3 — P1b + P1c, L8.1.15).

Deliberately NOT imported in `pft5/__init__.py` to preserve <1s DAG engine startup.
"""

from __future__ import annotations

from typing import Any, Dict

from pft5._round89_oort_saddle_helmholtz_coherence_dielectric_and_qhopfion_jeans_trapping_closure import (
    run_round89_fast_smoke,
    run_round89_full_core,
)


def verify_l8115_fast_smoke() -> Dict[str, Any]:
    return run_round89_fast_smoke()


def verify_l8115_oort_saddle_helmholtz_coherence_and_jeans_trapping(
    quick: bool = False,
) -> Dict[str, Any]:
    return run_round89_full_core(quick=quick)
