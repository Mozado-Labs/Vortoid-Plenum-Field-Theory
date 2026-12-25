"""Thin Proof-DAG verification entry points for Round 91 (Track A Step A5 — P2a + P2b,
L8.1.16_WEYL_KR_CRYSTALLIZATION_BOGOLIUBOV_KINATION_ONSET_ALL_K_DECONSTRUCTED_QHOPFION_SCREENING_AND_4FORM_SEESAW_CHARGE_CLOSURE).
NOT eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from typing import Any, Dict

from pft5._round91_weyl_kr_preheating_kination_all_k_qhopfion_screening_and_4form_charge_closure import (
    run_round91_fast_smoke,
    run_round91_full_verification,
)


def verify_l8116_fast_smoke() -> Dict[str, Any]:
    return run_round91_fast_smoke()


def verify_l8116_weyl_kr_kination_all_k_qhopfion_and_4form_charge(quick: bool = False) -> Dict[str, Any]:
    return run_round91_full_verification(quick=quick)
