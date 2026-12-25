"""
DAG Entrypoint for Round 134 (`U-07` / `L8.1.29` & `L8.1.29a_NOGO`).

Provides fast algebraic/quarantine smoke checks (`verify_l8129_fast_smoke`) and full
4-pillar closure checks (`verify_l8129_full_closure`) without eager-importing inside `pft5/__init__.py`.
"""

from __future__ import annotations

from typing import Any, Dict

from ._round134_u07_precrystallization_disordered_plenum_genesis_and_fnl_closure import (
    run_round134_fast_smoke,
    run_round134_full_verification,
)


def verify_l8129_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §116 presence, 7 SymPy proofs, & fast BU+P4 smoke."""
    return run_round134_fast_smoke()


def verify_l8129_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar `L8.1.29` & `L8.1.29a_NOGO` closure suite."""
    return run_round134_full_verification(quick=quick)
