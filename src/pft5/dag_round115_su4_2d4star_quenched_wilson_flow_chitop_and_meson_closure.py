"""DAG wrapper for L5.2.27 & L5.2.27a_NOGO (Round 115 / Frontier F-07: Quenched 4D SU(4)_c
2D_4^* Symanzik (1, -1/12) Wilson Flow, chi_top, 12-Bond Meson Spectroscopy, NG-IV.167a/b No-Go
Foils, & Core Lean 4 §97).
"""
from __future__ import annotations

from typing import Any, Dict

from ._round115_su4_2d4star_quenched_wilson_flow_chitop_and_meson_closure import (
    run_round115_fast_smoke,
    run_round115_full_verification,
)


def verify_l5227_fast_smoke() -> Dict[str, Any]:
    """Fast pure-BU AST-quarantine, Lean 4 §97 presence, SymPy, and CPU 2D_4^*/D_W/Coleman smoke."""
    return run_round115_fast_smoke()


def verify_l5227_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Frontier F-07 closure including Colab NVIDIA L4 & Drive provenance audit."""
    return run_round115_full_verification(quick=quick)
