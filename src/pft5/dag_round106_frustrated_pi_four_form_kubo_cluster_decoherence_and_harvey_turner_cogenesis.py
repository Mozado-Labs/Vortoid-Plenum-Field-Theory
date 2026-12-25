"""DAG verification wrapper for L8.1.22* (Round 106, F-03, Core Lean 4 §88)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round106_frustrated_pi_four_form_kubo_cluster_decoherence_and_harvey_turner_cogenesis import (
    run_round106_fast_smoke,
    run_round106_full_verification,
)


def verify_l8122_fast_smoke() -> Dict[str, Any]:
    return run_round106_fast_smoke()


def verify_l8122_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round106_full_verification(quick=quick)
