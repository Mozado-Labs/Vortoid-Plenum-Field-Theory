"""DAG wrapper for L8.1.25 & L8.1.25a_NOGO (Round 113 / Frontier F-06: 3D Triaxial
Cosmological QUMOND PM N-Body, Ab Initio Cosmic-Web EFE KiDS-1000 Lensing, Triaxial
Hills Evaporation, Dynamic Coma DF44 Seam Hysteresis, & Core Lean 4 §95).
"""
from __future__ import annotations

from typing import Any, Dict

from ._round113_triaxial_3d_qumond_nbody_hills_efe_and_df44_hysteresis_closure import (
    run_round113_fast_smoke,
    run_round113_full_verification,
)


def verify_l8125_fast_smoke() -> Dict[str, Any]:
    """Fast pure-BU AST-quarantine, Lean 4 §95 presence, SymPy, and CPU 3D/Hills/RK4 smoke."""
    return run_round113_fast_smoke()


def verify_l8125_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Frontier F-06 closure including Colab NVIDIA L4 & Drive provenance audit."""
    return run_round113_full_verification(quick=quick)
