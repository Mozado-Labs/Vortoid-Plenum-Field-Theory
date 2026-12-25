"""Thin lazy DAG bridge for Round 155 (L1.2.5 / L1.2.5a_NOGO, UV-02):
12-Vortoid Graph G_V Bloch Wilczek-Zee / Berry Link Holonomy, Spatial-Inversion
Homogeneous Metric-Strain Neutrality, 3-Regime Lie-Algebra Rank Classification,
3-Grid SVD-Polar Plaquette Convergence, Vacuum Scaling (O(eps^4) vs. O(eps^2)),
Dual-Kelvin T_Kel Symanzik Gluon Complex, & Independent SU(3)_c UV Link-Fiber Boundary.
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round155_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §137, and Pillar 1 exact SymPy proofs."""
    from pft5._round155_gv_wilczek_zee_su3_holonomy_and_link_fiber_boundary_closure import (
        run_round155_fast_smoke,
    )

    return run_round155_fast_smoke()


def verify_round155_full() -> Dict[str, Any]:
    """Run full Round 155 closure (Guard 0, Lean 4 §137, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round155_gv_wilczek_zee_su3_holonomy_and_link_fiber_boundary_closure import (
        run_round155_full_closure,
    )

    return run_round155_full_closure()
