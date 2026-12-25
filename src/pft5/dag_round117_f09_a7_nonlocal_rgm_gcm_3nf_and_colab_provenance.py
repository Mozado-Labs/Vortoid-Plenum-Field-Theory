"""DAG wrapper for L7.3.17 & L7.3.17a_NOGO (Round 117 / Frontier F-09:
Fully Nonlocal 7-Nucleon Antisymmetrized RGM/GCM Slater Exchange Kernels,
30-Triad 6D Fujita-Miyazawa 2pi-3NF, Outgoing Coulomb Hankel S_34(0) / C_ANC^2,
NG-IV.169a/b No-Go Closures, & IRK4 BBN, Core Lean 4 §99).
"""
from __future__ import annotations

from typing import Any, Dict

from ._round117_f09_a7_nonlocal_rgm_gcm_3nf_and_colab_provenance import (
    run_round117_fast_smoke,
    run_round117_full_verification,
)


def verify_l7317_fast_smoke() -> Dict[str, Any]:
    """Fast pure-BU AST-quarantine, Lean 4 §99 presence, SymPy, and CPU Pillar 2/3 smoke."""
    return run_round117_fast_smoke()


def verify_l7317_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar Frontier F-09 closure including Colab GPU & Drive provenance audit."""
    return run_round117_full_verification(quick=quick)
