"""Thin lazy DAG bridge for Round 158 (L8.1.32 / L8.1.32a_NOGO, UV-06):
chi_condensate Crystallization Matching Boundary (DC-02) & 6-Sector 1D AMY-LPM
Kinetic Thermalization + Non-Equilibrium B-L Baryogenesis Closure (DC-01).
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round158_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §140, and Pillar 1 exact SymPy proofs."""
    from pft5._round158_chi_crystallization_matching_and_amy_lpm_kinetic_baryogenesis_closure import (
        run_round158_fast_smoke,
    )

    return run_round158_fast_smoke()


def verify_round158_full(compile_lean: bool = True) -> Dict[str, Any]:
    """Run full Round 158 closure (Guard 0, Lean 4 §140, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round158_chi_crystallization_matching_and_amy_lpm_kinetic_baryogenesis_closure import (
        run_round158_full_closure,
    )

    return run_round158_full_closure(compile_lean=compile_lean)
