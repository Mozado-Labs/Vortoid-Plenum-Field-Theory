"""Thin lazy DAG bridge for Round 163 (L0.0.9 / L0.0.9a_NOGO, TH-01):
Unified Z_2-Graded Plenum Super-Connection Equivalence, Exact SU(4)_c Zero-Pseudoreal
Frobenius-Schur Theorem & MCHM5 S^9 Coset Lock, Palatini Tri-Obstruction vs. Metric/TEGR
Lock, Zero-Switch Dielectric Lock, & 2-Loop Riccati Port-Boundary Exclusion (NG-IV.215a/b).
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round163_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §145, and Pillar 1 exact SymPy proofs."""
    from pft5._round163_th01_graded_plenum_superconnection_and_bottom_up_rigidity_closure import (
        run_round163_fast_smoke,
    )

    return run_round163_fast_smoke()


def verify_round163_full(compile_lean: bool = True) -> Dict[str, Any]:
    """Run full Round 163 closure (Guard 0, Lean 4 §145, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round163_th01_graded_plenum_superconnection_and_bottom_up_rigidity_closure import (
        run_round163_full_closure,
    )

    return run_round163_full_closure(compile_lean=compile_lean)
