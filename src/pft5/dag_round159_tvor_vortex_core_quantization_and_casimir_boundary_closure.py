"""Thin lazy DAG bridge for Round 159 (L1.1.15 / L1.1.15a_NOGO, UV-07):
Semiclassical / 1-Loop Collective Vortex-Core Quantization on T_Vor,
Rasetti-Regge Coadjoint Casimir Nullspace, DEC 1-Loop Impedance Cancellation,
Sub-Cell H^1 Casimir Dichotomy, Sub-Nyquist Kelvin-Wave Census, & Core Delocalization Boundary.
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round159_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §141, and Pillar 1 exact SymPy proofs."""
    from pft5._round159_tvor_vortex_core_quantization_and_casimir_boundary_closure import (
        run_round159_fast_smoke,
    )

    return run_round159_fast_smoke()


def verify_round159_full() -> Dict[str, Any]:
    """Run full Round 159 closure (Guard 0, Lean 4 §141, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round159_tvor_vortex_core_quantization_and_casimir_boundary_closure import (
        run_round159_full_closure,
    )

    return run_round159_full_closure()
