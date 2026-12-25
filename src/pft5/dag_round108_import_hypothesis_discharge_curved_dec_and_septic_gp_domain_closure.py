"""DAG verification wrapper for L4.3.20* & L4.4.18 (Round 108, All-9 BU Import Discharge, Core Lean 4 §90)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round108_import_hypothesis_discharge_curved_dec_and_septic_gp_domain_closure import (
    run_round108_fast_smoke,
    run_round108_full_verification,
)


def verify_l4320_fast_smoke() -> Dict[str, Any]:
    return run_round108_fast_smoke()


def verify_l4320_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round108_full_verification(quick=quick)
