r"""Round 54 Public DAG Verifier Wrapper (`dag_round54_turbulent_moving_seam_ns_collar_convergence_closures.py`)
==============================================================================================================
Public thin wrapper exporting `run_round54_fast_smoke()` and
`verify_l419_turbulent_moving_seam_ns_collar_convergence()` for the graduated
pure `CERTIFIED_BU` Campaign Z2 node `L4.1.9_OPEN_NS_COLLAR` (final open node
in the 250-node VPFT Proof DAG). Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from ._round54_turbulent_moving_seam_ns_collar_convergence_closures import (
    run_round54_fast_smoke_core,
    verify_round54_turbulent_moving_seam_ns_collar_convergence_core,
)


def run_round54_fast_smoke() -> dict[str, object]:
    """Run unmarked fast (< 0.5s) algebraic and offline Lean 4 §36 smoke checks."""
    return run_round54_fast_smoke_core()


def verify_l419_turbulent_moving_seam_ns_collar_convergence() -> dict[str, object]:
    """Run all 4 Round 54 Campaign Z2 (`L4.1.9_OPEN_NS_COLLAR`) verification pillars."""
    return verify_round54_turbulent_moving_seam_ns_collar_convergence_core()
