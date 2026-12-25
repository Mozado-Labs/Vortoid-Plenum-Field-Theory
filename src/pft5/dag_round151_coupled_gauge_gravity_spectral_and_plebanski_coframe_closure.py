"""Thin lazy DAG bridge for Round 151 (L1.1.13 / L1.1.13a_NOGO, Pathway C):
Coupled Gauge-Gravity Seeley-DeWitt Spectral Ratio, 4D Cochain Supertrace Annihilation,
Exact eta_c Cancellation, & Plebanski-Tamm-Gordon Curved Acoustic-Metric T_Vor Homogenization.
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round151_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §133, and Pillar 1 exact SymPy proofs."""
    from pft5._round151_coupled_gauge_gravity_spectral_and_plebanski_coframe_closure import (
        run_round151_fast_smoke,
    )

    return run_round151_fast_smoke()


def verify_round151_full() -> Dict[str, Any]:
    """Run full Round 151 closure (Guard 0, Lean 4 §133, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round151_coupled_gauge_gravity_spectral_and_plebanski_coframe_closure import (
        run_round151_full_closure,
    )

    return run_round151_full_closure()
