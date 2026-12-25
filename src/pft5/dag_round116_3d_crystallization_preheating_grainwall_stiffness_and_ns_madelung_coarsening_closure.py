"""DAG wrapper for L8.1.26 & L8.1.26a_NOGO (Round 116 / Frontier F-08: 3+1D Weyl-Waterfall
Preheating, 11-Component Symplectic Radiation, 3D Kibble-Zurek Grain-Wall Homogenization,
1536^2 Zero-Proxy Spin-Connection Dressing, & Unseeded 256^3 NS-Madelung Coarsening,
Core Lean 4 §98).
"""
from __future__ import annotations

from typing import Any, Dict

from ._round116_3d_crystallization_preheating_grainwall_stiffness_and_ns_madelung_coarsening_closure import (
    run_round116_fast_smoke,
    run_round116_full_verification,
)


def verify_l8126_fast_smoke() -> Dict[str, Any]:
    """Fast pure-BU AST-quarantine, Lean 4 §98 presence, SymPy, and CPU Pillar 2/3 smoke."""
    return run_round116_fast_smoke()


def verify_l8126_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Frontier F-08 closure including Colab Tesla T4 & Drive provenance audit."""
    return run_round116_full_verification(quick=quick)
