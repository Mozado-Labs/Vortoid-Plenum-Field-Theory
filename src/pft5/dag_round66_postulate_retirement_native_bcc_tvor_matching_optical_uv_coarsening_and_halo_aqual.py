"""Thin DAG wrapper for Round 66 (Wave 6):
  1. Target 1: Retirement of `L4.4.0_EFT` & `L6.4.0_EFT_COV_RENORM` (`11 -> 9` `POSTULATE_EFT`,
     strictly `B_4`-consistent Sakharov & `Z_E === Z_B` Uehling bridges)
  2. Target 2: Pure-BU `L5.2.13` Native 4D `W(F_4) supset B_4` Stacked-BCC 24-Cell `2 D_4^*`
     Fermion `MSbar` Matching, 3D+1D `O_h^D` BCC x `Z_T` Prism Anisotropy (`NG-IV.121d(i)`), &
     Unit-IR-Normalized 4D `T_Vor x Z_T` Hodge Projectors / Optical Tadpole Excess (`NG-IV.121d(ii)`)
     + Governed `L5.2.0b_EFT` / `L5.2.9_OPEN_ALPHA_EM` Update
  3. Target 3: Pure-BU `L7.1.6` 44-Band `T_Vor` Optical UV Non-Thermalization (`NG-IV.121a`) &
     3D FLRW Polycrystalline Grain Coarsening (`NG-IV.121b`)
  4. Target 4: Pure-BU `L8.1.10` Dimensionless Cored-Condensate AQUAL Scale Separation +
     Governed `L8.9.2_OPEN_3D_VOID_COSMO` SPARC Fork Classification (`NG-IV.121c`)
"""
from __future__ import annotations

from typing import Any, Dict

from pft5._round66_postulate_retirement_native_bcc_tvor_matching_optical_uv_coarsening_and_halo_aqual import (
    run_round66_fast_smoke_core,
    run_round66_full_core,
)


def run_round66_fast_smoke() -> Dict[str, Any]:
    return run_round66_fast_smoke_core()


def run_round66_full() -> Dict[str, Any]:
    return run_round66_full_core()
