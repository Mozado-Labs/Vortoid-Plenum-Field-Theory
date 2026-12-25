"""DAG wrapper for Round 118 (Frontier F-10 / L7.3.18 & L7.3.18a_NOGO, Core Lean 4 sec 100)."""
from __future__ import annotations

from typing import Any, Dict

from ._round118_f10_supranuclear_dbhf_skyrmion_pasta_eos_and_colab_provenance import (
    run_round118_fast_smoke,
    run_round118_full_verification,
)


def verify_l7318_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §100 presence, SymPy Pillar 1, & Pillar 4 GPU manifest (<1.5s)."""
    return run_round118_fast_smoke()


def verify_l7318_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar pure-BU DBHF/Half-Skyrmion/RPW-WS-TOV + Colab Tesla T4 closure."""
    return run_round118_full_verification(quick=quick)
