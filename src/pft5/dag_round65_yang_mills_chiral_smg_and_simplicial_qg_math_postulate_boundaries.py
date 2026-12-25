"""Thin DAG wrapper for Round 65 Wave 5 Pass 2:
Pure-BU partial bypasses & exact mathematical no-go boundaries for the
remaining 3 OPEN (MATH) postulates:
  - #11 L3.2.0b_EFT -> IMP.QFT.OSTERWALDER_SEILER_STRONG_COUPLING_SU3_MASS_GAP (IMPORT_VALID_BU)
    & L3.2.8 (CERTIFIED_BU, NG-IV.120c)
  - #13 L5.3.0b_EFT -> L5.3.10 (CERTIFIED_BU, NG-IV.120b)
  - #14 L4.3.0b_EFT -> L4.3.19 (CERTIFIED_BU, NG-IV.120a)
"""
from __future__ import annotations

from typing import Any, Dict

from pft5._round65_yang_mills_chiral_smg_and_simplicial_qg_math_postulate_boundaries import (
    run_round65_fast_smoke_core,
    run_round65_math_postulate_boundaries_core,
)


def run_round65_fast_smoke() -> Dict[str, Any]:
    return run_round65_fast_smoke_core()


def run_round65_math_postulate_boundaries() -> Dict[str, Any]:
    return run_round65_math_postulate_boundaries_core()
