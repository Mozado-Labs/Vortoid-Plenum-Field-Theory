"""Thin Proof-DAG verification entry points for Round 92 (Track A Step A6 — P3b Closure,
L7.3.13_NLO_OPE_RHO_QUARTET_TENSOR_A7_CLUSTER_FOLDING_RADIAL_E1_CAPTURE_AND_COUPLED_IRK4_BBN_CLOSURE).
NOT eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from typing import Any, Dict

from pft5._round92_nlo_ope_tensor_a7_cluster_folding_e1_capture_and_irk4_bbn_closure import (
    run_round92_fast_smoke,
    run_round92_full_verification,
)


def verify_l7313_fast_smoke() -> Dict[str, Any]:
    return run_round92_fast_smoke()


def verify_l7313_nlo_ope_tensor_a7_e1_capture_and_irk4_bbn(quick: bool = False) -> Dict[str, Any]:
    return run_round92_full_verification(quick=quick)
