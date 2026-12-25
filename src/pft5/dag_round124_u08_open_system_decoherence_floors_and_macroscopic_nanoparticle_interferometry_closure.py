"""DAG wrapper for Round 124 (U-08 -> L6.2.24 & L6.2.24a_NOGO, Core Lean 4 sec 106)."""
from __future__ import annotations

from typing import Any, Dict

from ._round124_u08_open_system_decoherence_floors_and_macroscopic_nanoparticle_interferometry_closure import (
    run_round124_fast_smoke,
    run_round124_full_verification,
)


def verify_l6224_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §106 presence, & pure-BU SymPy Pillar 1."""
    return run_round124_fast_smoke()


def verify_l6224_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar U-08 GKSL decoherence, 52-cochain T_Vor, modular cluster, & MAQRO/TEQ closure."""
    return run_round124_full_verification(quick=quick)
