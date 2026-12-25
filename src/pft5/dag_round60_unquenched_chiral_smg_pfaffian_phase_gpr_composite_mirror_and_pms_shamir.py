r"""VPFT Round 60 Closure: Wave 4 Campaign `#6` (`L5.3.9` CERTIFIED_BU, `L5.3.0b_EFT` OPEN (MATH),
& Graduated `L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER` — Closing 100% of `L5_Strong_Electroweak`
& Unblocking `L4.4.9_OPEN_BOOST_CPS`).
==================================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round60FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    p1_sym_n2_splits: bool
    p1_sym_n3_irred: bool
    p1_s9_phase_err: float
    p1_s9_winding: float
    p1_ng115a_s1_winding: float
    p1_gsm_max_trace: float
    p1_delta_1p_over_g: float
    p1_delta_neut_over_g: float


@dataclass(frozen=True)
class Round60UnquenchedChiralSMGResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    # Pillar 1: UFD Signed-Pfaffian Rigidity (NG-IV.115a) & 2^32-State Single-Site Haar/Casimir Closure
    p1_passed: bool
    p1_sym_n2_splits: bool
    p1_sym_n3_irred: bool
    p1_det_m0_err: float
    p1_skew_err: float
    p1_unnorm_rel_err: float
    p1_s9_phase_err: float
    p1_s9_winding: float
    p1_ng115a_s1_winding: float
    p1_haar_moment_max_err: float
    p1_top_32ferm_coeff: int
    p1_c2_16_err: float
    p1_c2_10_err: float
    p1_ph_mults: tuple[int, int, int]
    p1_delta_1p_over_g: float
    p1_delta_neut_over_g: float
    p1_gsm_max_trace: float
    # Pillar 2: 5D Shamir Chiral-Gauge Signed Pfaffian Invariance (NG-IV.115b) & 3-Vol Unquenched MC
    p2_passed: bool
    p2_skew_err_5d: float
    p2_schur_la_err: float
    p2_schur_phase_err: float
    p2_chiral_arg_chk: float
    p2_det_u16_err: float
    p2_gsm_gauge_la_err: float
    p2_gsm_gauge_phase_err: float
    p2_ng115b_anom_phase_shift: float
    p2_ng115b_anom_det_match_err: float
    p2_mc_cos_v4_v8_v16: tuple[float, float, float]
    p2_mc_cos_err_v4_v8_v16: tuple[float, float, float]
    p2_mc_arg_std_v4_v8_v16: tuple[float, float, float]
    p2_mc_phi2_v4_v8_v16: tuple[float, float, float]
    p2_mc_phi2_err_v4_v8_v16: tuple[float, float, float]
    p2_mc_plaq_v4_v8_v16: tuple[float, float, float]
    p2_mc_plaq_err_v4_v8_v16: tuple[float, float, float]
    p2_mc_backreaction_v4_v8_v16: tuple[float, float, float]
    p2_mc_acc_phi_v4_v8_v16: tuple[float, float, float]
    p2_mc_acc_u_v4_v8_v16: tuple[float, float, float]
    # Pillar 3: 3-Volume Golterman-Petcher-Rivas Phi-Averaged Composite Mirror Decay (NG-IV.115c)
    p3_passed: bool
    p3_chi_cov_err: float
    p3_gpr_gauge_cov_err: float
    p3_max_cg_res: float
    p3_m_gpr_fc_4_6_8: tuple[float, float, float]
    p3_m_gpr_fc_err_4_6_8: tuple[float, float, float]
    p3_m_gpr_cc_4_6_8: tuple[float, float, float]
    p3_m_gpr_cc_err_4_6_8: tuple[float, float, float]
    p3_ratio_fc_half_4_6_8: tuple[float, float, float]
    p3_m_drift_6_to_8: float
    p3_ng115c_weak_ratio_r3: float
    p3_ng115c_pms_ratio_r3: float
    p3_ng115c_ratio_collapse_gain: float
    p3_ng115c_m_weak: float
    # Pillar 4: Disordered-PMS + Non-Pure-Gauge G_SM 5D O_h^D BCC Shamir Wall Decoupling (L_s = 6, 10, 14)
    p4_passed: bool
    p4_non_pure_gauge_plaq_norm: float
    p4_mean_plaq_norm: float
    p4_bdg_cov_err: float
    p4_ens_mean_phi_norm: float
    p4_leak_6_10_14: tuple[float, float, float]
    p4_leak_err_6_10_14: tuple[float, float, float]
    p4_gap_6_10_14: tuple[float, float, float]
    p4_gap_err_6_10_14: tuple[float, float, float]
    p4_chiral_6_10_14: tuple[float, float, float]
    p4_leak_suppression_6_to_14: float
    p4_alpha_eff_shamir: float


@lru_cache(maxsize=1)
def run_round60_fast_smoke() -> Round60FastSmokeResult:
    from pft5._round60_unquenched_chiral_smg_pfaffian_phase_gpr_composite_mirror_and_pms_shamir import (
        run_round60_fast_smoke_core,
    )

    return Round60FastSmokeResult(**run_round60_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l539_and_l531_round60_closure() -> Round60UnquenchedChiralSMGResult:
    from pft5._round60_unquenched_chiral_smg_pfaffian_phase_gpr_composite_mirror_and_pms_shamir import (
        verify_l539_and_l531_round60_core,
    )

    return Round60UnquenchedChiralSMGResult(**verify_l539_and_l531_round60_core())
