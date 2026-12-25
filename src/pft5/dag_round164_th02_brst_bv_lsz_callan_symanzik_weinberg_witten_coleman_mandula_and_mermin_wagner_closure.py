"""Thin lazy DAG bridge for Round 164 (L0.0.10 / L0.0.10a_NOGO, TH-02):
Non-Abelian BRST/BV/Slavnov-Taylor & Compact-Haar Gribov/Neuberger 0/0 Bypass,
LSZ/Kallen-Lehmann/Cutkosky Optical-Theorem Unitarity, Callan-Symanzik RG PDE,
Weinberg-Witten / Coleman-Mandula Evasion & Compatibility, and Mermin-Wagner-Hohenberg
d <= 2 Infrared Fluctuation Theorem (NG-IV.216a/b).
"""
from __future__ import annotations

from typing import Any, Dict


def verify_round164_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §146, and Pillar 1 exact SymPy proofs."""
    from pft5._round164_th02_brst_bv_lsz_callan_symanzik_weinberg_witten_coleman_mandula_and_mermin_wagner_closure import (
        run_round164_fast_smoke,
    )

    return run_round164_fast_smoke()


def verify_round164_full(compile_lean: bool = True) -> Dict[str, Any]:
    """Run full Round 164 closure (Guard 0, Lean 4 §146, Pillars 1-3 pure-BU, Pillar 4 quarantined)."""
    from pft5._round164_th02_brst_bv_lsz_callan_symanzik_weinberg_witten_coleman_mandula_and_mermin_wagner_closure import (
        run_round164_full_closure,
    )

    return run_round164_full_closure(compile_lean=compile_lean)
