"""Thin lazy DAG bridge for Round 154 (L1.1.14 / L1.1.14a_NOGO, UV-01):
Converged p_rem = 9 Disphenoid Beltrami Mode, 6-Point Stagnation-Saddle Muckenhoupt
A_2(R^3) & Analyticity Classification, 3D Kelvin-Thomson Sub-Planck Maxwell Wave-Speed
No-Go, & Pure-BU Symplectic Core-Regime Boundary on T_Vor.
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round154_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §136, and Pillar 1 exact SymPy proofs."""
    from pft5._round154_tvor_constitutive_symplectic_and_muckenhoupt_boundary_closure import (
        run_round154_fast_smoke,
    )

    return run_round154_fast_smoke()


def verify_round154_full() -> Dict[str, Any]:
    """Run full Round 154 closure (Guard 0, Lean 4 §136, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round154_tvor_constitutive_symplectic_and_muckenhoupt_boundary_closure import (
        run_round154_full_closure,
    )

    return run_round154_full_closure()
