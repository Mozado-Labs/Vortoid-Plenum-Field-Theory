"""DAG verification wrapper for L5.2.24 (Round 93, Track C Step C1):
Unified Pati-Salam P_q/P_l Quark-Lepton Basis-Alignment Theorem (NG-IV.144a),
Type-II 2HDM tan(beta) > 1 Non-Unification No-Go (NG-IV.144b) vs. cos^2(theta_R) = 3/5
Hypercharge-Weighted P_l Bottom-Tau Closure, and 5-Segment Sequential Seesaw RG Synthesis.
"""

from __future__ import annotations

from typing import Any, Dict

from pft5._round93_unified_ps_quark_lepton_basis_alignment_bottom_tau_and_sequential_seesaw_rg_closure import (
    audit_round93_ast_quarantine,
    verify_l5224_fast_smoke,
    verify_l5224_unified_ps_basis_alignment_bottom_tau_and_sequential_seesaw_rg,
)

__all__ = [
    "audit_round93_ast_quarantine",
    "verify_l5224_fast_smoke",
    "verify_l5224_unified_ps_basis_alignment_bottom_tau_and_sequential_seesaw_rg",
]


def verify_l5224_round93_closure(quick: bool = False) -> Dict[str, Any]:
    return verify_l5224_unified_ps_basis_alignment_bottom_tau_and_sequential_seesaw_rg(quick=quick)
