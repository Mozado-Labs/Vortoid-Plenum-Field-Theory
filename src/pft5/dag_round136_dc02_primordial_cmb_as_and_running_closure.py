"""DAG Entrypoint for Round 136 (`DC-02` / `L8.1.31` & `L8.1.31a_NOGO`).

Provides fast algebraic/quarantine smoke checks (`verify_l8131_fast_smoke`) and full
4-pillar closure checks (`verify_l8131_full_closure`) without eager-importing inside `pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def verify_l8131_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §118 presence, 7 SymPy proofs, & fast BU+P4 smoke."""
    from pft5._round136_dc02_primordial_cmb_as_seeley_dewitt_r2_nogo_and_mukhanov_sasaki_closure import run_round136_fast_smoke
    return run_round136_fast_smoke()


def verify_l8131_full_closure(quick: bool=False) -> Dict[str, Any]:
    """Run full 4-pillar `DC-02` (`L8.1.31` & `L8.1.31a_NOGO`) closure suite."""
    from pft5._round136_dc02_primordial_cmb_as_seeley_dewitt_r2_nogo_and_mukhanov_sasaki_closure import run_round136_full_verification
    return run_round136_full_verification(quick=quick)
