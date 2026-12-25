"""Thin lazy DAG bridge for Round 156 (L5.3.11 / L5.3.11a_NOGO, UV-03):
Minimal Rank <= 5 Chiral Pati-Salam Uniqueness, Spin(10) -> G_PS Symmetric-Space
Involution & Proton-Decay Selection, G_V x O_h^D Commutants & BCC V_0 Wilczek-Zee
spin(4)_spacetime Collapse, 3-Grid FHS Convergence, 2D_4^* Custodial / Z_2^L x Z_2^R
Center, & Independent U_EW_chiral UV Link-Fiber Ontology Boundary.
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round156_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §138, and Pillar 1 exact SymPy proofs."""
    from pft5._round156_pati_salam_chiral_uniqueness_and_uew_fiber_boundary_closure import (
        run_round156_fast_smoke,
    )

    return run_round156_fast_smoke()


def verify_round156_full() -> Dict[str, Any]:
    """Run full Round 156 closure (Guard 0, Lean 4 §138, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round156_pati_salam_chiral_uniqueness_and_uew_fiber_boundary_closure import (
        run_round156_full_closure,
    )

    return run_round156_full_closure()
