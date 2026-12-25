"""
DAG Entrypoint for Round 133 (`U-03a` / `L3.2.11` & `L3.2.11a_NOGO`).

Provides fast algebraic/quarantine smoke checks (`verify_l3211_fast_smoke`) and full
4-pillar closure checks (`verify_l3211_full_closure`) without eager-importing inside `pft5/__init__.py`.
"""

from __future__ import annotations

from typing import Any, Dict

from ._round133_u03a_quenched_su3_cornell_quarkonia_and_2loop_dglap_closure import (
    run_round133_fast_smoke,
    run_round133_full_verification,
)


def verify_l3211_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §115 presence, 7 SymPy proofs, & fast BU+P4 smoke."""
    return run_round133_fast_smoke()


def verify_l3211_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar `L3.2.11` & `L3.2.11a_NOGO` closure suite."""
    return run_round133_full_verification(quick=quick)
