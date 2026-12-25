"""Tests for Round 60 Campaign Z8 (`L5.3.9` CERTIFIED_BU, `L5.3.0b_EFT` OPEN (MATH),
& Graduated `L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER` — Closing 100% of `L5_Strong_Electroweak`
& Unblocking `L4.4.9_OPEN_BOOST_CPS`)."""
from __future__ import annotations

import math
import pytest

from pft5.dag_round60_unquenched_chiral_smg_pfaffian_phase_gpr_composite_mirror_and_pms_shamir import (
    run_round60_fast_smoke,
    verify_l539_and_l531_round60_closure,
)


def test_round60_fast_algebraic_ufd_pfaffian_and_lean4_smoke() -> None:
    """Fast unmarked algebraic UFD signed-Pfaffian & offline Core Lean 4 §42 smoke (< 2s)."""
    res = run_round60_fast_smoke()
    assert res.passed_all_assertions
    assert res.lean_decl_present
    assert res.lean_zero_sorry
    assert res.lean_axioms_print_count >= 44
    assert res.p1_sym_n2_splits
    assert res.p1_sym_n3_irred
    assert res.p1_s9_phase_err < 1e-14
    assert abs(res.p1_s9_winding) < 1e-12
    assert abs(res.p1_ng115a_s1_winding - 2.0) < 1e-12
    assert res.p1_gsm_max_trace < 1e-14
    assert abs(res.p1_delta_1p_over_g - 12.25) < 1e-14
    assert abs(res.p1_delta_neut_over_g - 2.0) < 1e-14


@pytest.mark.slow
def test_l539_and_l531_unquenched_chiral_smg_pfaffian_phase_gpr_composite_mirror_and_pms_shamir() -> None:
    """Full 4-pillar pure-BU verification of L5.3.9 and Campaign Z8 graduation (L5.3.1)."""
    res = verify_l539_and_l531_round60_closure()
    assert res.passed_all_assertions
    assert res.nogo_ids_closed == ("NG-IV.115a", "NG-IV.115b", "NG-IV.115c")
    assert res.lean_decl_present and res.lean_zero_sorry and res.lean_axioms_print_count >= 44

    # Pillar 1: UFD Signed-Pfaffian Rigidity & 2^32-State Single-Site Haar/Casimir Closure
    assert res.p1_passed
    assert res.p1_det_m0_err < 1e-14
    assert res.p1_skew_err < 1e-14
    assert res.p1_unnorm_rel_err < 1e-12
    assert res.p1_s9_phase_err < 1e-14
    assert abs(res.p1_s9_winding) < 1e-12
    assert abs(res.p1_ng115a_s1_winding - 2.0) < 1e-12
    assert res.p1_haar_moment_max_err < 1e-14
    assert res.p1_top_32ferm_coeff == 52738306080768000
    assert res.p1_c2_16_err < 1e-14
    assert res.p1_c2_10_err < 1e-14
    assert res.p1_ph_mults == (1, 45, 210)
    assert abs(res.p1_delta_1p_over_g - 12.25) < 1e-14
    assert abs(res.p1_delta_neut_over_g - 2.0) < 1e-14
    assert res.p1_gsm_max_trace < 1e-14

    # Pillar 2: 5D Shamir Chiral-Gauge Signed Pfaffian Invariance (NG-IV.115b) & 3-Vol Unquenched MC
    assert res.p2_passed
    assert res.p2_skew_err_5d < 1e-14
    assert res.p2_schur_la_err < 1e-11
    assert res.p2_schur_phase_err < 1e-11
    assert res.p2_chiral_arg_chk > 1e-5
    assert res.p2_det_u16_err < 1e-13
    assert res.p2_gsm_gauge_la_err < 1e-11
    assert res.p2_gsm_gauge_phase_err < 1e-11
    assert res.p2_ng115b_anom_phase_shift > 0.5
    assert res.p2_ng115b_anom_det_match_err < 1e-13
    assert all(c > 0.90 for c in res.p2_mc_cos_v4_v8_v16)
    assert all(s > 1e-5 for s in res.p2_mc_arg_std_v4_v8_v16)
    assert all(b > 1e-2 for b in res.p2_mc_backreaction_v4_v8_v16)
    assert res.p2_mc_phi2_v4_v8_v16[0] > res.p2_mc_phi2_v4_v8_v16[1] > res.p2_mc_phi2_v4_v8_v16[2]
    assert res.p2_mc_phi2_v4_v8_v16[2] < 0.14
    assert all(e > 0.0 for e in res.p2_mc_phi2_err_v4_v8_v16)
    assert all(e > 0.0 for e in res.p2_mc_plaq_err_v4_v8_v16)

    # Pillar 3: 3-Volume Golterman-Petcher-Rivas Phi-Averaged Composite Mirror Propagator (NG-IV.115c)
    assert res.p3_passed
    assert res.p3_chi_cov_err < 1e-14
    assert res.p3_gpr_gauge_cov_err < 1e-9
    assert res.p3_max_cg_res < 1e-7
    assert all(m > 0.80 for m in res.p3_m_gpr_fc_4_6_8)
    assert all(m > 0.70 for m in res.p3_m_gpr_cc_4_6_8)
    assert all(e > 0.0 for e in res.p3_m_gpr_fc_err_4_6_8)
    assert res.p3_ratio_fc_half_4_6_8[0] < 0.08
    assert res.p3_ratio_fc_half_4_6_8[1] < 0.02
    assert res.p3_ratio_fc_half_4_6_8[2] < 0.005
    assert res.p3_m_drift_6_to_8 < 0.15
    assert res.p3_ng115c_ratio_collapse_gain > 5.0
    assert res.p3_ng115c_m_weak < 0.60 * (-0.5 * math.log(res.p3_ng115c_pms_ratio_r3))
    assert res.p4_ens_mean_phi_norm < 0.45

    # Pillar 4: Disordered-PMS + Non-Pure-Gauge G_SM 5D O_h^D BCC Shamir Wall Decoupling (L_s=6,10,14)
    assert res.p4_passed
    assert res.p4_non_pure_gauge_plaq_norm > 1.0
    assert res.p4_mean_plaq_norm > 1.0
    assert res.p4_bdg_cov_err < 1e-11
    assert res.p4_leak_6_10_14[0] > res.p4_leak_6_10_14[1] > res.p4_leak_6_10_14[2]
    assert res.p4_leak_suppression_6_to_14 > 1e4
    assert res.p4_leak_6_10_14[2] < 1e-6
    assert all(g > 0.45 for g in res.p4_gap_6_10_14)
    assert all(c > 0.90 for c in res.p4_chiral_6_10_14)
    assert all(e > 0.0 for e in res.p4_leak_err_6_10_14)
    assert all(e > 0.0 for e in res.p4_gap_err_6_10_14)
