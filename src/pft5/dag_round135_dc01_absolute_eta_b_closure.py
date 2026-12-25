"""DAG Entrypoint for Round 135 (`DC-01` / `L8.1.30` & `L8.1.30a_NOGO`).

Provides fast algebraic/quarantine smoke checks (`verify_l8130_fast_smoke`) and full
4-pillar closure checks (`verify_l8130_full_closure`) without eager-importing inside `pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def verify_l8130_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §117 presence, 7 SymPy proofs, & fast BU+P4 smoke."""
    from pft5._round135_dc01_absolute_baryon_to_photon_ratio_kr_torsion_cogenesis_closure import run_round135_fast_smoke
    return run_round135_fast_smoke()


def verify_l8130_full_closure(quick: bool=False) -> Dict[str, Any]:
    """Run full 4-pillar `DC-01` (`L8.1.30` & `L8.1.30a_NOGO`) closure suite."""
    from pft5._round135_dc01_absolute_baryon_to_photon_ratio_kr_torsion_cogenesis_closure import run_round135_full_verification
    return run_round135_full_verification(quick=quick)
