"""Thin lazy DAG bridge for Round 162 (L5.2.39 / L5.2.39a_NOGO, F-13a-3):
Exploratory Small-Volume 8^4-12^4 Dynamical SU(4)_c (N_f^(4)=2 + N_f^(6)=3) Stout-Smeared
2D_4^* 18-Plane Wilson-Clover RHMC Unquenching, Sea-Screening Shift, Dynamical Meson &
Chimera-Baryon Spectroscopy, & Sharp No-Go Boundaries (NG-IV.214a/b).
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round162_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §144, and Pillar 1 exact SymPy proofs."""
    from pft5._round162_f13a3_su4_dynamical_rhmc_closure import (
        run_round162_fast_smoke,
    )

    return run_round162_fast_smoke()


def verify_round162_full() -> Dict[str, Any]:
    """Run full Round 162 closure (Guard 0, Lean 4 §144, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round162_f13a3_su4_dynamical_rhmc_closure import (
        run_round162_full_closure,
    )

    return run_round162_full_closure()
