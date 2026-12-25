r"""VPFT Round 49 Closure: Campaign `Z4` — Promotion of Pure-BU `L3.2.6` (`CERTIFIED_BU`)
& Graduation of `L3.2.9_OPEN_NS_SKYRME` (`CONDITIONAL_EFT`), `NG-IV.104a/b/c`, & Core Lean 4 §31
================================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round49FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    e_S_val: float
    lam6_Fpi_val: float
    pw_gap_54: float
    eLi_150: float
    eBe_150: float


@dataclass(frozen=True)
class Round49NSSkyrmeSU3AndClusterResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    # Pillar 1
    p1_passed: bool
    p1_e_S_val: float
    p1_lam6_Fpi_val: float
    p1_fpi_over_sqrt_sigma: float
    p1_fpi_sigma_rel_err: float
    p1_planck_overshoot_decades: float
    # Pillar 2
    p2_passed: bool
    p2_pw_gap_54: float
    p2_plaq_15: float
    p2_plaq_45: float
    p2_plaq_54_L4: float
    p2_plaq_54_L3: float
    p2_plaq_jackknife_err: float
    p2_plaq_L3_jackknife_err: float
    p2_sc_15_rel_err: float
    p2_chi22_45: float
    p2_chi22_54_L4: float
    p2_chi22_54_L3: float
    p2_m0pp_eff_54: float
    p2_max_unit_err: float
    p2_max_det_err: float
    p2_ab_collapse_ratio: float
    # Pillar 3
    p3_passed: bool
    p3_max_sw_err: float
    p3_max_q_parity_err: float
    p3_mean_q: float
    p3_chi_top: float
    p3_vw_delta_F: float
    # Pillar 4
    p4_passed: bool
    p4_p_a7: float
    p4_eLi_600: float
    p4_eBe_600: float
    p4_dSO_Li: float
    p4_err_Li_kev: float
    p4_err_Be_kev: float
    p4_p_3a: float
    p4_e0_c12: float
    p4_e1_hoyle: float
    p4_rms0_c12: float
    p4_rms1_hoyle: float
    p4_hoyle_radius_ratio: float
    p4_c12_box_drift_e0: float
    p4_hoyle_box_drift_140_165: float
    p4_hoyle_box_drift_165_190: float
    p4_e0_nogo: float
    p4_e1_nogo: float


@lru_cache(maxsize=1)
def verify_round49_fast_smoke() -> Round49FastSmokeResult:
    from ._round49_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closures import (
        run_round49_fast_smoke_core,
    )

    return Round49FastSmokeResult(**run_round49_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l326_and_l329_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closure() -> (
    Round49NSSkyrmeSU3AndClusterResult
):
    from ._round49_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closures import (
        run_round49_full_core,
    )

    return Round49NSSkyrmeSU3AndClusterResult(**run_round49_full_core())
