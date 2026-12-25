"""DAG Entrypoint for Round 138 (`DC-04` / `L5.2.32` & `L5.2.32a_NOGO`).

Provides fast algebraic/quarantine smoke checks (`verify_l5232_fast_smoke`) and full
4-pillar closure checks (`verify_l5232_yukawa_normalization_bounds_and_alpha_ge_closure`)
without eager-importing inside `pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def verify_l5232_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §120 presence, and Pillar 1 7/7 SymPy smoke."""
    from pft5._round138_dc04_absolute_yukawa_normalization_bounds_and_alpha_ge_closure import run_round138_fast_smoke
    return run_round138_fast_smoke()


def verify_l5232_yukawa_normalization_bounds_and_alpha_ge_closure(quick: bool=False) -> Dict[str, Any]:
    """Run full 4-pillar `DC-04` (`L5.2.32` & `L5.2.32a_NOGO`) closure suite."""
    from pft5._round138_dc04_absolute_yukawa_normalization_bounds_and_alpha_ge_closure import run_round138_full_verification
    return run_round138_full_verification(quick=quick)
