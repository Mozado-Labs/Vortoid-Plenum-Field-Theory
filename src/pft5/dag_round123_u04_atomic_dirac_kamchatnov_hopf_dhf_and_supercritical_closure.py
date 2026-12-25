"""DAG wrapper for Round 123 (U-04 -> L6.4.13 & L6.4.13a_NOGO, Core Lean 4 sec 105)."""
from __future__ import annotations

from typing import Any, Dict

from ._round123_u04_atomic_dirac_kamchatnov_hopf_dhf_and_supercritical_closure import (
    run_round123_fast_smoke,
    run_round123_full_verification,
)


def verify_l6413_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §105 presence, & pure-BU SymPy Pillar 1."""
    return run_round123_fast_smoke()


def verify_l6413_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar U-04 atomic Dirac BVP, CREMA/MuSEUM, DHF, & supercritical diving closure."""
    return run_round123_full_verification(quick=quick)
