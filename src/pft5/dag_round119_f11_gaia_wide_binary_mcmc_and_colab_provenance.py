"""DAG wrapper for L8.1.27 & L8.1.27a_NOGO (Round 119 / Frontier F-11:
Forward 3D Kepler-EFE Projected-Orbit + Hierarchical Triple Photocentre
Gaia DR3/DR4 Wide-Binary Bayesian MCMC, Double-Helmholtz Cubic Screening,
NG-IV.171a/b No-Go Closures, & Gaia DR4 Forecast, Core Lean 4 §101).
"""
from __future__ import annotations

from typing import Any, Dict

from ._round119_f11_gaia_wide_binary_mcmc_and_colab_provenance import (
    run_round119_fast_smoke,
    run_round119_full_verification,
)


def verify_l8127_fast_smoke() -> Dict[str, Any]:
    """Fast pure-BU AST-quarantine, Lean 4 §101 presence, SymPy, and CPU Pillar 2/3 smoke."""
    return run_round119_fast_smoke()


def verify_l8127_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Frontier F-11 closure including Colab GPU & Drive provenance audit."""
    return run_round119_full_verification(quick=quick)
