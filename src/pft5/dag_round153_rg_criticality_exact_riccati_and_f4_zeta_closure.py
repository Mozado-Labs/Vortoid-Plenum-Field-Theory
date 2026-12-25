"""Thin lazy DAG bridge for Round 153 (L5.2.36 / L5.2.36a_NOGO, Pathway E):
Exact F_4 (2D_4^*) Unimodular Self-Duality, Epstein & Discrete Spectral Zeta,
Closed-Form 2L/3L PGJ SU(4)_c Riccati First Integrals, CBZ/KSZ Fixed-Point Audit,
& Luo-Wang-Xiao 2-Loop A_1/E_g Higgs Stability Criticality.
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round153_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §135, and Pillar 1 exact SymPy proofs."""
    from pft5._round153_rg_criticality_exact_riccati_and_f4_zeta_closure import (
        run_round153_fast_smoke,
    )

    return run_round153_fast_smoke()


def verify_round153_full() -> Dict[str, Any]:
    """Run full Round 153 closure (Guard 0, Lean 4 §135, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round153_rg_criticality_exact_riccati_and_f4_zeta_closure import (
        run_round153_full_closure,
    )

    return run_round153_full_closure()
