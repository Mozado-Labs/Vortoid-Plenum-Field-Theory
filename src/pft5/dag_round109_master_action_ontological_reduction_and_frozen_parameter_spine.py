"""DAG wrapper for L6.0.4 & L6.0.4a_NOGO (Round 109: Master Action 19->5 Ontological Reduction
& End-to-End Frozen Zero-Parameter Spine L0 -> L8, Step 2, Core Lean 4 §91).
"""
from __future__ import annotations

from typing import Any, Dict

from ._round109_master_action_ontological_reduction_and_frozen_parameter_spine import (
    run_round109_fast_smoke,
    run_round109_full_verification,
)


def verify_l604_fast_smoke() -> Dict[str, Any]:
    """Fast pure-BU AST-quarantine, Lean 4 §91 presence, and 19->5 ontology smoke check."""
    return run_round109_fast_smoke()


def verify_l604_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar L6.0.4* ontological reduction, variational/Schur elimination, & frozen spine closure."""
    return run_round109_full_verification(quick=quick)
