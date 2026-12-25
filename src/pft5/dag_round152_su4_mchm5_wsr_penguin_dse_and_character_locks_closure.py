"""Thin lazy DAG bridge for Round 152 (L5.2.35 / L5.2.35a_NOGO, Pathway D):
Exact Buras 4x4 (Q_3..Q_6) Fierz-Penguin Right-Eigenvector RG, WSR1+WSR2 Vector-Axial Bootstrap,
3-Site MCHM5 Cauchy Residue CW Potentials, Kink-Free Composite GL(4) SU(4)_c DSE, &
2D_4^* Symanzik (1, -1/12) Jensen Variational Character Mean-Field.
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round152_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §134, and Pillar 1 exact SymPy proofs."""
    from pft5._round152_su4_mchm5_wsr_penguin_dse_and_character_locks_closure import (
        run_round152_fast_smoke,
    )

    return run_round152_fast_smoke()


def verify_round152_full() -> Dict[str, Any]:
    """Run full Round 152 closure (Guard 0, Lean 4 §134, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round152_su4_mchm5_wsr_penguin_dse_and_character_locks_closure import (
        run_round152_full_closure,
    )

    return run_round152_full_closure()
