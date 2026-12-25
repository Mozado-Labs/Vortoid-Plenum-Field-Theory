"""Thin DAG wrapper for Round 64 Wave 5 Pass 1 (Referee-Hardened):
Pure-BU partial bypasses & exact no-go boundaries for `#10 L6.4.0b_EFT`
(`L6.4.12` `CERTIFIED_BU`, `NG-IV.119a`) and `#12 L4.1.0b_EFT`
(`IMP.PDE.BOURGAIN_GINIBRE_VELO_3D_SUBCRITICAL_GP_GLOBAL_WELLPOSEDNESS`
`IMPORT_VALID_BU` & `L4.1.5` `CERTIFIED_BU`, `NG-IV.119b/c`).
"""
from __future__ import annotations

from typing import Any, Dict

from pft5._round64_finite_dk_compact_haar_qed_remainder_and_lions_gp_global_regularity_bypass import (
    run_round64_fast_smoke_core,
    run_round64_finite_dk_and_lions_gp_bypasses_core,
)


def run_round64_fast_smoke() -> Dict[str, Any]:
    return run_round64_fast_smoke_core()


def run_round64_finite_dk_and_lions_gp_bypasses() -> Dict[str, Any]:
    return run_round64_finite_dk_and_lions_gp_bypasses_core()
