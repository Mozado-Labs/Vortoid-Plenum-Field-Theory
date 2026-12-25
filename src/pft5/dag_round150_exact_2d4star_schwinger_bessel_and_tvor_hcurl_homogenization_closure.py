"""Thin lazy DAG bridge for Round 150 (L1.1.12 / L1.1.12a_NOGO, Pathways A & B):
Exact Infinite-Volume 2D_4^* Schwinger-Bessel Integrals, B_4 Weyl-Orbit Sunsets,
T_Vor p/h-Refined H^1/H(curl) Variational Sandwiches, & R50->R62 a_UV Provenance Audit.
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round150_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §132, and Pillar 1 exact SymPy proofs."""
    from pft5._round150_exact_2d4star_schwinger_bessel_and_tvor_hcurl_homogenization_closure import (
        run_round150_fast_smoke,
    )

    return run_round150_fast_smoke()


def verify_round150_full() -> Dict[str, Any]:
    """Run full Round 150 closure (Guard 0, Lean 4 §132, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round150_exact_2d4star_schwinger_bessel_and_tvor_hcurl_homogenization_closure import (
        run_round150_full_closure,
    )

    return run_round150_full_closure()
