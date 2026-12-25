"""Thin lazy DAG bridge for Round 161 (L5.2.38 / L5.2.38a_NOGO, F-13a-2):
Valence 12^4-16^4 SU(4)_c 2D_4^* Symanzik Spectroscopy in 4 & SO(6) Sextet Representations,
Gauge-Invariant Lattice Chimera Baryons (5_F, 10_F, 3/2^+, Bare Z_B / F_4^3), 5D Shamir DWF
(L_s = 4, 8, 12) Chiral Restoration, & Sharp No-Go Boundaries (NG-IV.213a/b).
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round161_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §143, and Pillar 1 exact SymPy proofs."""
    from pft5._round161_f13a2_su4_valence_spectroscopy_closure import (
        run_round161_fast_smoke,
    )

    return run_round161_fast_smoke()


def verify_round161_full() -> Dict[str, Any]:
    """Run full Round 161 closure (Guard 0, Lean 4 §143, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round161_f13a2_su4_valence_spectroscopy_closure import (
        run_round161_full_closure,
    )

    return run_round161_full_closure()
