"""DAG wrapper for Round 120 (Frontier F-12 / L7.3.19 & L7.3.19a_NOGO, Core Lean 4 sec 102)."""
from __future__ import annotations

from typing import Any, Dict

from ._round120_f12_cross_sector_box_upgrades_and_colab_provenance import (
    run_round120_fast_smoke,
    run_round120_full_verification,
)


def verify_l7319_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §102 presence, SymPy Pillar 1, & Pillar 4 L4 manifest."""
    return run_round120_fast_smoke()


def verify_l7319_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar F-12a/b/c/d cross-sector box-upgrade + Colab NVIDIA L4 closure."""
    return run_round120_full_verification(quick=quick)
