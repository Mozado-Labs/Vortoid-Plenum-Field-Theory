"""Thin lazy DAG bridge for Round 149 (FP-10): Boltzmann H-Theorem, Onsager-Casimir, Green-Kubo, & T_Vor Kinetics."""
from __future__ import annotations

from typing import Any, Dict


def verify_fp10_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 quarantine, Core Lean 4 §131, and Pillar 1 exact SymPy proofs."""
    from pft5._round149_fp10_boltzmann_h_theorem_onsager_reciprocity_and_green_kubo_closure import (
        run_fp10_fast_smoke,
    )

    return run_fp10_fast_smoke()


def verify_fp10_full() -> Dict[str, Any]:
    """Run full FP-10 closure (Guard 0, Lean 4 §131, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round149_fp10_boltzmann_h_theorem_onsager_reciprocity_and_green_kubo_closure import (
        run_fp10_full_closure,
    )

    return run_fp10_full_closure()
