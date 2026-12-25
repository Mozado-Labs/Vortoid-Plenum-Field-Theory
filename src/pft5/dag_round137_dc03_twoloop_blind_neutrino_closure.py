"""DAG Entrypoint for Round 137 (`DC-03` / `L5.2.31` & `L5.2.31a_NOGO`).

Provides fast algebraic/quarantine smoke checks (`verify_l5231_fast_smoke`) and full
4-pillar closure checks (`verify_l5231_twoloop_blind_neutrino_closure`) without
eager-importing inside `pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def verify_l5231_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §119 presence, 7 SymPy proofs, & fast BU smoke."""
    from pft5._round137_dc03_twoloop_weinberg_seesaw_majorana_phases_and_blind_neutrino_closure import run_round137_fast_smoke
    return run_round137_fast_smoke()


def verify_l5231_twoloop_blind_neutrino_closure(quick: bool=False) -> Dict[str, Any]:
    """Run full 4-pillar `DC-03` (`L5.2.31` & `L5.2.31a_NOGO`) closure suite."""
    from pft5._round137_dc03_twoloop_weinberg_seesaw_majorana_phases_and_blind_neutrino_closure import run_round137_full_verification
    return run_round137_full_verification(quick=quick)
