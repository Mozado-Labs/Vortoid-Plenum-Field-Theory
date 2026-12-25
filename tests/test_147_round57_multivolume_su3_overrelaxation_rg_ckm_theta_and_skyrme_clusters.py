"""Tests for Round 57 (Wave 4 Campaign #3, Z4: `L3.2.7` `CERTIFIED_BU` &
`L3.2.9_OPEN_NS_SKYRME` `CONDITIONAL_EFT` Graduation, closing 100% of `L3_Solitons`,
unblocking `L5.2.9_OPEN_ALPHA_EM`, `NG-IV.112a/b/c/d`, Core Lean 4 §39).
"""
from __future__ import annotations

import pytest

from pft5.dag_round57_multivolume_su3_overrelaxation_rg_ckm_theta_and_skyrme_clusters import (
    run_round57_fast_smoke,
    verify_l327_and_l329_round57_closure,
)


def test_round57_fast_algebraic_and_lean4_smoke() -> None:
    res = run_round57_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 41
    assert res.sym_ok is True
    assert res.or_dS_W < 1e-11
    assert res.polar_unit_err < 1e-14
    assert res.polar_det_err < 1e-14
    assert res.polar_gauge_cov_err < 1e-13
    assert res.ape_gauge_inv_err < 1e-13
    assert 0.0 < res.lam_over_mu_2l < 1.0
    assert res.min_eval_u > 0.0
    assert res.min_eval_d > 0.0
    assert res.theta_q_tree < 1e-12
    assert abs(res.J_ckm) > 1e-5
    assert res.eg_identity_err < 1e-12
    assert res.delta_theta_ckm < 1e-14
    assert res.theta_q_nonherm > 0.3


@pytest.mark.slow
def test_l327_and_l329_multivolume_su3_overrelaxation_rg_ckm_theta_and_skyrme_clusters() -> None:
    res = verify_l327_and_l329_round57_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.112a", "NG-IV.112b", "NG-IV.112c", "NG-IV.112d")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 41
    assert res.sym_ok is True

    # Pillar 1: 3-volume confined 4D SU(3)_c heat-bath + microcanonical OR + gauge-covariant 4-axis APE 0++ (NG-IV.112a)
    assert res.p1_passed is True
    assert res.or_dS_W < 1e-11
    assert res.polar_unit_err < 1e-14
    assert res.polar_det_err < 1e-14
    assert res.polar_gauge_cov_err < 1e-13
    assert res.ape_gauge_inv_err < 1e-13
    assert 0.46 < res.su3_L4_W11 < 0.51
    assert 0.46 < res.su3_L6_W11 < 0.51
    assert 0.46 < res.su3_L8_W11 < 0.51
    assert res.su3_w11_drift_6_8 < 0.015
    assert res.su3_L4_chi22 > 0.45
    assert res.su3_L6_chi22 > 0.45
    assert res.su3_L8_chi22 > 0.45
    assert res.su3_L8_poly < res.su3_L6_poly < res.su3_L4_poly < 0.08
    assert 0.0 < res.su3_L4_poly_err < 0.05
    assert 0.0 < res.su3_L6_poly_err < 0.03
    assert 0.0 < res.su3_L8_poly_err < 0.02
    assert res.su3_L6_am0pp > 1.0
    assert res.su3_L8_am0pp > 1.0
    assert 0.0 < res.su3_L4_am0pp_err < 0.8
    assert 0.0 < res.su3_L6_am0pp_err < 0.8
    assert 0.0 < res.su3_L8_am0pp_err < 0.6
    assert res.su3_am0pp_drift_6_8 < 0.25
    assert res.su3_deconf_L4_poly > 3.0 * res.su3_L4_poly
    assert 0.0 < res.su3_deconf_L4_poly_err < 0.15
    assert res.su3_deconf_L4_chi22 < 0.4 * res.su3_L4_chi22

    # Pillar 2: Dimensionless 2-loop Caswell-Jones RG & Parisi/Lepage-Mackenzie tadpole scaling (NG-IV.112b)
    assert res.p2_passed is True
    assert res.su3_L6_b530_chi22 > res.su3_L6_chi22 > res.su3_L6_b560_chi22 > 0.35
    assert res.su3_L6_b530_poly < 0.05
    assert res.su3_L6_b560_poly < 0.05
    assert 0.0 < res.su3_L6_b530_poly_err < 0.03
    assert 0.0 < res.su3_L6_b560_poly_err < 0.03
    assert res.cv_bare_2l < res.cv_bare_1l
    assert res.tadpole_offset_reduction > 15.0
    assert 0.0 < res.lam_over_mu_1l < res.lam_over_mu_2l < 1.0

    # Pillar 3: Bipartite-parity positive-definite Hermitian-Yukawa CKM Strong CP closure (NG-IV.112c)
    assert res.p3_passed is True
    assert res.ckm_herm_err == 0.0
    assert res.ckm_min_eval_u > 0.0
    assert res.ckm_min_eval_d > 0.0
    assert res.ckm_det_u_re > 0.0
    assert res.ckm_det_d_re > 0.0
    assert res.ckm_theta_q_tree < 1e-12
    assert res.ckm_unit_err < 1e-14
    assert 1e-5 < abs(res.ckm_jarlskog) < 1e-4
    assert res.ckm_max_low_order_im < 1e-15
    assert res.ckm_eg_identity_err < 1e-13
    assert res.ckm_eg_hier_rel_err < 1e-6
    assert res.ckm_delta_theta < 1e-14
    assert res.ckm_nonherm_theta_q > 0.3

    # Pillar 4: Skyrme-HLS + Zero-Parameter TF Pauli + 1/9 DW Spin-Orbit A=7 & Complex-Scaled 12C Hoyle (NG-IV.112d)
    assert res.p4_passed is True
    assert res.skyrme_max_baryon_norm_err < 1e-3
    assert 0.8 < res.skyrme_R_eq_B3_fm < 1.3
    assert 0.9 < res.skyrme_R_eq_B4_fm < 1.4
    assert res.skyrme_v_tf_43_zero_mev > 120.0
    assert res.skyrme_v_tf_44_zero_mev > 150.0
    assert res.skyrme_v44_core_zero_mev > 150.0
    assert res.skyrme_v44_min_mev < -20.0
    assert -3.0 < res.li7_e32_480_mev < res.li7_e12_480_mev < -0.5
    assert -2.0 < res.be7_e32_480_mev < res.be7_e12_480_mev < -0.1
    assert 0.25 < res.li7_so_split_mev < 0.55
    assert 0.25 < res.be7_so_split_mev < 0.55
    assert 0.7 < res.a7_coulomb_mirror_shift_mev < 1.3
    assert 1.85 < res.p_a7_li < 2.15
    assert 1.85 < res.p_a7_be < 2.15
    assert res.li7_collapse_lam6_zero_mev < -300.0
    assert res.c12_gauss_fit_max_err_mev < 0.85
    assert -8.0 < res.c12_e0_re_mev < -5.0
    assert res.c12_e0_im_abs_mev < 2e-3
    assert 0.25 < res.c12_hoyle_re_th08_mev < 1.35
    assert res.c12_hoyle_angle_spread_re_mev < 2e-3
    assert res.c12_hoyle_box_spread_re_mev < 0.010
    assert res.c12_hoyle_grid_drift_mev < 5e-3
    assert res.c12_cont_to_hoyle_im_ratio > 50.0
    assert abs(res.c12_cont_im_th11_mev) > abs(res.c12_cont_im_th08_mev) > abs(res.c12_cont_im_th05_mev) > 0.03
    assert res.c12_collapse_lam6_zero_mev < -800.0
