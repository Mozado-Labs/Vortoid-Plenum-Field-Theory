"""Test suite 88: Precision Electroweak M_W, Fermi G_F, Peskin-Takeuchi Oblique
(S, T, U), Out-of-Sample sin^2 theta_W(M_Z), and TM_1 Majorana m_bb Audit (`PaperII_EXP`).
"""

from __future__ import annotations

import pytest

from pft5.precision_electroweak_mw_oblique_and_majorana_mbb_audit import (
    verify_out_of_sample_sin2_theta_w_and_so4_sensitivity,
    verify_peskin_takeuchi_oblique_stu_at_nmssm_mssm,
    verify_sirlin_awramik_radiative_mw_and_fermi_gf,
    verify_tm1_majorana_mbb_mass_ratio_and_fweak_scorecard,
)

pytestmark = pytest.mark.slow


def test_sirlin_awramik_radiative_mw_and_fermi_gf() -> None:
    res = verify_sirlin_awramik_radiative_mw_and_fermi_gf()
    assert res.sympy_sirlin_onshell_residual == 0
    assert res.sympy_resummation_linear_residual == 0
    assert res.sympy_custodial_doublet_rho_residual == 0
    assert res.sympy_triplet_rho_shift != 0
    assert 37.27 < res.a0_scale_gev < 37.29
    assert res.mw_tree_gev > 80.90 and res.mw_tree_sigma_vs_pdg > 40.0
    assert res.mw_qed_only_gev < 80.00 and res.mw_qed_only_sigma_vs_pdg < -25.0
    assert res.two_loop_shift_vs_1loop_mev < 25.0
    assert 0.035 < res.delta_r_vpft_hom < 0.039
    assert abs(res.mw_vpft_diff_pdg_mev) < 15.0
    assert abs(res.mw_vpft_sigma_vs_pdg) < 1.25
    assert abs(res.mw_vpft_sigma_vs_cms24) < 1.0
    assert abs(res.mw_vpft_triaxial_rel_err) < 5.0e-4
    assert res.gf_from_vew_rel_err < 1.0e-5
    assert res.gf_inverse_from_mw_sm_dr_rel_err < 1.0e-3


def test_peskin_takeuchi_oblique_stu_at_nmssm_mssm() -> None:
    res = verify_peskin_takeuchi_oblique_stu_at_nmssm_mssm()
    assert res.sympy_ft_decoupling_residual == 0
    assert res.sympy_top_t_drho_residual == 0
    assert res.sympy_u_passarino_veltman_residual == 0
    assert res.sympy_u_quartic_decoupling_residual == 0
    assert res.quad_64_to_128_u_drift < 1.0e-14
    assert abs(res.mssm_stu[0]) < 1.0e-3 and 0.0 < res.mssm_stu[1] < 1.0e-3
    assert abs(res.mssm_stu[2]) < 1.0e-4
    assert res.mssm_chi2_st < 2.30
    assert abs(res.nmssm_stu[0]) < 5.0e-3 and 0.0 < res.nmssm_stu[1] < 0.02
    assert res.nmssm_chi2_st < res.mssm_chi2_st < 2.30
    assert abs(res.mw_vpft_nmssm_sigma_vs_pdg) < 1.0
    assert abs(res.mw_vpft_nmssm_sigma_vs_cms24) < 0.5
    assert res.chiral_4gen_chi2_st > 10.0
    assert res.technicolor_su4_s > 0.6 and res.technicolor_su4_chi2_st > 50.0


def test_out_of_sample_sin2_theta_w_and_so4_sensitivity() -> None:
    res = verify_out_of_sample_sin2_theta_w_and_so4_sensitivity()
    assert res.sympy_pati_salam_3_8_residual == 0
    assert res.rg_ode_rtol_drift < 1.0e-9
    assert res.pdg_sin2_tw_bracketed_zero_input
    assert res.lep_eff_sin2_tw_bracketed_zero_input
    assert 0.2300 < res.forward_sin2_tw_msbar_bracket[0] < res.forward_sin2_tw_msbar_bracket[1] < 0.2320
    assert 0.1175 < res.forward_alpha_s_bracket[0] <= res.forward_alpha_s_bracket[1] < 0.1205
    assert 0.2325 < res.two_input_sin2_tw_range[0] < res.two_input_sin2_tw_range[1] < 0.2365
    assert res.non_susy_su5_mgut_gev < 1.0e15
    assert abs(res.non_susy_su5_sigma_vs_pdg) > 400.0
    assert res.vplus_vminus_chiral_lr_asymmetry == 0.0
    assert abs(res.sens_d_s2w_d_ln_ms) < 0.01 and abs(res.sens_d_s2w_d_ln_mr) < 0.01


def test_tm1_majorana_mbb_mass_ratio_and_fweak_scorecard() -> None:
    res = verify_tm1_majorana_mbb_mass_ratio_and_fweak_scorecard()
    assert res.sympy_tm1_ue1_sq_residual == 0
    assert res.sympy_mbb_m1_zero_residual == 0
    assert abs(sum(res.tm1_ue_sq_weights) - 1.0) < 1.0e-15
    assert 1.5 < res.mbb_no_m1_zero_band_mev[0] < res.mbb_no_m1_zero_band_mev[1] < 4.0
    assert res.sum_mnu_no_m1_zero_ev < 0.072
    assert res.mbb_no_1mev_grid_vs_triangle_err_mev < 1.0e-3
    assert 2.0 < res.mbb_no_destructive_funnel_m1_mev[0] < 3.0
    assert 6.0 < res.mbb_no_destructive_funnel_m1_mev[1] < 7.5
    assert 15.0 < res.mbb_io_m3_zero_band_mev[0] < res.mbb_io_m3_zero_band_mev[1] < 50.0
    assert res.sum_mnu_io_ev > 0.072
    c_127 = res.seesaw_ratio_candidates["Bevel_theta0_over_ceps_sq_1_over_27"]
    assert abs(c_127["m2_over_m3_rel_err"]) < 0.15
    assert res.scorecard_totals == (0, 1, 1, 1, 5, 2)
    assert res.w5_passes_g1_to_g5_only_g6_open
