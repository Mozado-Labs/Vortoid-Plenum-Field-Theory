"""DAG wrapper for L0.0.6 & L0.0.6a_NOGO (Round 111: Tier-1 Structural Lean 4 Keystone
Upgrade Across L0 -> L8 & Corpus Synthesis Closure, Step 4, Core Lean 4 §93).
"""
from __future__ import annotations

from typing import Any, Dict

from ._round111_tier1_structural_lean4_keystone_upgrade_and_dag_coupling import (
    run_round111_fast_smoke,
    run_round111_full_verification,
)


def verify_l006_fast_smoke() -> Dict[str, Any]:
    """Fast pure-BU AST-quarantine, Lean 4 §93 Tier-1 structural audit, and 9-keystone DAG check."""
    return run_round111_fast_smoke()


def verify_l006_full_closure() -> Dict[str, Any]:
    """Full Step 4 L0.0.6* Tier-1 structural Lean 4 keystone upgrade & corpus closure."""
    return run_round111_full_verification()
