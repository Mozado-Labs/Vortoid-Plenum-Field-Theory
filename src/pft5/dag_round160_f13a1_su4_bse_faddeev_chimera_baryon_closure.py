"""Thin lazy DAG bridge for Round 160 (L5.2.37 / L5.2.37a_NOGO, F-13a-1):
Continuum SU(4)_c Rainbow-Ladder DSE (4 & 6 Reps), Maris-Tandy & Schwinger-CI Meson/Diquark
Bethe-Salpeter Spectra, Coupled 3x3 Covariant Faddeev Chimera-Baryon Solver (Q Q chi),
Partial-Compositeness Overlap Z_B / F_4^3, & Sharp No-Go Boundaries (NG-IV.212a/b).
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round160_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §142, and Pillar 1 exact SymPy proofs."""
    from pft5._round160_f13a1_su4_bse_faddeev_chimera_baryon_closure import (
        run_round160_fast_smoke,
    )

    return run_round160_fast_smoke()


def verify_round160_full() -> Dict[str, Any]:
    """Run full Round 160 closure (Guard 0, Lean 4 §142, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round160_f13a1_su4_bse_faddeev_chimera_baryon_closure import (
        run_round160_full_closure,
    )

    return run_round160_full_closure()
