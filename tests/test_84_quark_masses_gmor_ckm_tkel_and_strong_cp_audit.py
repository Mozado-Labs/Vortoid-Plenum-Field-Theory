"""Tests for Pillar 84 (Milestone 43): Short-Term Rank #1 Quark Mass RG Spectrum,
DSE-GMOR Pion/Kaon Masses, CKM CP Phase & Hermitian C_F=4/3 Texture, Dual-Kelvin
T_Kel x Z_T 1-Loop Tadpole Matching, and Strong CP O_h Parity Audit
(`EXP.QCD_FLAVOR.QUARK_MASSES_GMOR_CKM_TKEL_AND_STRONG_CP`).
"""

import pytest
import sympy as sp

from pft5.quark_masses_gmor_ckm_tkel_and_strong_cp_audit import (
    verify_ckm_cp_phase_jarlskog_and_hermitian_texture,
    verify_dual_kelvin_1loop_tadpole_and_lambda_matching,
    verify_quark_mass_rg_btau_and_gmor_meson_audit,
    verify_strong_cp_bipartite_parity_and_qcd_flavor_scorecard,
)

pytestmark = pytest.mark.slow


def test_quark_mass_rg_btau_and_gmor_meson_audit() -> None:
    res = verify_quark_mass_rg_btau_and_gmor_meson_audit()
    assert res.rg_2loop_drift_tol12 < 1.0e-9
    assert 4000.0 < res.ms_star_gev < 4200.0
    assert 1.1e13 < res.mr_star_gev < 1.3e13
    assert 4.6 < res.tan_beta_star < 4.8
    assert 168.0 < res.mt_pole_triaxial_1_over_sqrt3_gev < 173.0
    assert abs(res.mt_pole_triaxial_rel_err) < 0.025
    assert 180.0 < res.mt_pole_gauge_yukawa_gev < 190.0
    assert 0.01 < res.hrs_delta_b_total < 0.03
    assert 4.5 < res.mb_corrected_qfp_gev < 5.0
    assert res.koide_q_up > 0.80
    assert res.koide_q_down > 0.70
    assert 0.22 < res.gst_sqrt_ratio_md_ms < 0.23
    assert res.sympy_gmor_residual == 0
    assert res.dse_uv_convergence_drift < 1.0e-3
    assert 90.0 < res.f_pi_dse_mev < 100.0
    assert 295.0 < res.chiral_condensate_cbrt_mev < 315.0
    assert abs(res.m_pi_rel_err) < 0.08
    assert abs(res.m_k_rel_err) < 0.09


def test_ckm_cp_phase_jarlskog_and_hermitian_texture() -> None:
    res = verify_ckm_cp_phase_jarlskog_and_hermitian_texture()
    assert 70.0 < res.tetrahedral_angle_deg < 71.0
    assert 67.0 < res.octa_bevel_angle_deg < 68.0
    assert abs(res.octa_bevel_gamma_sigma) < 0.75
    for metrics in res.bevel_ckm_by_phase.values():
        assert metrics["unit_err"] < 1.0e-14
        assert 2.5e-5 < metrics["J_CP"] < 3.1e-5
    assert abs(res.hall_rasin_vus_rel_err) < 0.003
    assert 88.0 < res.hall_rasin_alpha_deg < 91.0
    assert res.hermitian_fx_hermiticity_err < 1.0e-15
    assert res.hermitian_fx_unitarity_err < 1.0e-14
    assert 0.220 < res.hermitian_fx_vus < 0.225
    assert 0.041 < res.hermitian_fx_vcb < 0.0435
    assert 0.0083 < res.hermitian_fx_vtd < 0.0092
    assert 1.3e-5 < res.hermitian_fx_jarlskog < 1.8e-5
    assert abs(res.hermitian_fx_arg_det_rad) < 1.0e-11
    assert res.sympy_hermitian_det_imag_residual == 0


def test_dual_kelvin_1loop_tadpole_and_lambda_matching() -> None:
    res = verify_dual_kelvin_1loop_tadpole_and_lambda_matching()
    assert res.bloch_bianchi_nilpotency_err < 1.0e-14
    assert res.bloch_pure_gauge_zero_modes == 12
    assert res.bloch_acoustic_c2_err < 1.0e-4
    assert res.bloch_optical_gap > 1.30
    assert abs(res.z4_bessel_tadpole_i0 - 0.154933390231) < 1.0e-10
    assert res.sympy_su3_plaquette_tadpole_coeff == sp.Rational(5, 12)
    for eq_val in res.tkel_equipartition_by_nk.values():
        assert abs(eq_val - 24.0) < 1.0e-10
    assert res.tkel_nk8_to_nk12_drift < 1.0e-4
    assert abs(res.tkel_mean_plaquette_fluctuation - 18.0 / 85.0) < 1.0e-12
    assert res.tkel_phi_hex_by_nk[12] > res.tkel_phi_sq_by_nk[12] > res.tkel_phi_tmp_by_nk[12]
    assert 9.5 < res.tkel_lambda_msbar_over_lat_range[0] < res.tkel_lambda_msbar_over_lat_range[1] < 14.0
    assert res.tkel_lambda_msbar_over_lat_mid < res.z4_lambda_ratio_exact


def test_strong_cp_bipartite_parity_and_qcd_flavor_scorecard() -> None:
    sc = verify_strong_cp_bipartite_parity_and_qcd_flavor_scorecard()
    assert sc.parity_involution_verified is True
    assert sc.ym_action_parity_invariance_err < 1.0e-12
    assert sc.pontryagin_top_q_parity_odd_err < 1.0e-13
    assert sc.theta_ym_uv_forced_zero == 0.0
    assert sc.hermitian_tree_theta_q_exact_zero == 0
    assert sc.sm_ellis_gaillard_delta_theta_bound < 1.0e-18
    assert sc.sm_neutron_edm_bound_ecm < 1.0e-33
    assert sc.edm_safety_margin_orders > 9.0
    assert sc.totals_by_model == {
        "P1_Fitted_SM_Quark_Yukawas": 0,
        "P2_Pure_MSSM_SUSY_With_General_Soft_Phases": 1,
        "P3_Z3_Cubic_Lattice_PQ_Unmatched": 2,
        "P4_Hermitian_FX_Without_RG_or_TKel": 3,
        "P5_VPFT_Triaxial_RG_DSE_GMOR_TKel_StrongCP": 5,
        "P6_Ab_Initio_4D_Lattice_QCD_And_Yukawas": 5,
    }
    assert sc.p5_passes_g1_to_g5_and_leaves_g6_open is True
