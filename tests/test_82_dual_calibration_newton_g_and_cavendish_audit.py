"""Tests for Pillar 82 (Milestone 40): Dual-Calibration First-Principles Newton's Constant G
Architecture & Out-of-Sample Cavendish G_SI Prediction
(`EXP.GRAV.DUAL_CALIBRATION_NEWTON_G_AND_CAVENDISH_PREDICTION`).
"""

import math
import pytest

from pft5.dual_calibration_newton_g_and_cavendish_audit import (
    G_CODATA_SI,
    verify_asymptotic_high_re_and_inviscid_kport_convergence,
    verify_dual_calibration_g_scorecard_and_error_budget,
    verify_route1_pixel_uv_non_double_counted_g_partition,
    verify_route2_lab_atom_out_of_sample_cavendish_g,
)

pytestmark = pytest.mark.slow


def test_asymptotic_high_re_and_inviscid_kport_convergence() -> None:
    res = verify_asymptotic_high_re_and_inviscid_kport_convergence()
    assert res.re_gamma_grid == (80.0, 160.0, 320.0, 640.0, 1280.0)
    assert res.inviscid_euler_eta_k_by_n[16] < res.inviscid_euler_eta_k_by_n[20]
    assert res.inviscid_euler_eta_k_by_n[20] < res.inviscid_euler_eta_k_by_n[24]
    assert abs(res.inviscid_euler_eta_k_by_n[24] - 0.60374) < 1.0e-3
    assert res.inviscid_n20_to_n24_rel_drift < 0.005
    assert res.richardson_vs_euler24_rel_diff < 5.0e-4
    assert -1.15 < res.re_deficit_loglog_slope < -0.85
    assert res.static_reuss_voigt_bracket[0] < res.inviscid_euler_eta_k_by_n[24] < res.static_reuss_voigt_bracket[1]
    assert 0.77 < res.fluid_dk_over_lpl_re320 < res.fluid_dk_over_lpl_inviscid < 0.82


def test_route1_pixel_uv_non_double_counted_g_partition() -> None:
    res = verify_route1_pixel_uv_non_double_counted_g_partition()
    assert res.symbolic_partition_residual == 0
    assert res.tadpole_nk10_to_nk12_rel_drift < 5.0e-4
    assert 1.15 < res.mu_bz_over_mu_cell < 1.21
    dk = res.route1_dk_over_lpl_by_sector
    assert 0.78 < dk["Bare_Fluid_Inviscid"] < 0.82
    assert 1.20 < dk["Unified_ChiralReduced_6Field"] < 1.28
    assert 1.48 < dk["Unified_Full_6Field"] < 1.58
    assert 1.72 < dk["Naive_DoubleCounted_6Field_Plus_Coframe"] < 1.84
    gh = res.route1_ghat_uv_by_sector
    assert 0.60 < gh["Unified_ChiralReduced_6Field"] < 0.70
    assert 0.40 < gh["Unified_Full_6Field"] < 0.46
    assert 12.0 < res.prohibited_double_count_bias_pct < 20.0


def test_route2_lab_atom_out_of_sample_cavendish_g() -> None:
    res = verify_route2_lab_atom_out_of_sample_cavendish_g()
    assert res.symbolic_route2_cavendish_residual == 0
    assert res.observed_g_codata_si == pytest.approx(G_CODATA_SI, rel=1e-12)
    assert 38.2 < res.chain2b_alpha_gp_hierarchy_decades < 38.3
    assert 6.5 < res.chain2a_ms_tev < 7.8
    assert 5.0e12 < res.chain2a_mr_gev < 6.5e12
    assert 6.0e18 < res.chain2a_mu_uv_gev < 8.0e18
    assert 0.5 < res.chain2a_g_by_sector_si["Unified_Full_6Field"] / G_CODATA_SI < 2.1
    assert res.chain2b_g_qcd_emp_by_sector_si["Unified_Full_6Field"] < G_CODATA_SI
    assert res.chain2b_g_qcd_emp_by_sector_si["Unified_ChiralReduced_6Field"] > G_CODATA_SI
    assert 5.5 < res.chain2b_ab_initio_c_n_over_lam_lo < 6.1
    assert res.chain2b_skyrme_full6_log10_err < 0.25
    assert 0.5 < res.chain2c_g_electron_ck1_si / G_CODATA_SI < 1.0
    assert res.chain2c_g_electron_ck045_si / G_CODATA_SI < 0.15


def test_dual_calibration_g_scorecard_and_error_budget() -> None:
    sc = verify_dual_calibration_g_scorecard_and_error_budget()
    assert sc.totals_by_model == {
        "K1_SM_Plus_GR_G_Input": 1,
        "K2_Legacy_NGamma_1e6_Fluid": 0,
        "K3_Bare_Fluid_Only_ZeroLoop": 2,
        "K4_Route1_Pixel_Only_Or_DoubleCounted": 3,
        "K5_VPFT_Dual_Calibration_RouteI_Plus_RouteII": 5,
        "K6_Ab_Initio_6Field_Exact_Decimal_G_Closure": 5,
    }
    assert sc.k5_passes_g1_to_g5_and_leaves_g6_open is True
    assert sc.five_remaining_elements_log_spread["G1_Re_inf_turbulence_vs_Re320"] < 0.05
