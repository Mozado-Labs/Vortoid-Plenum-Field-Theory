"""Pillar 76 (Milestone 34): Pytest suite for Weinberg Smooth-Adjustment No-Go,
Zero-Parameter Dark-Energy Scale Audit, Grain-Gated 4-Form Nucleation
("Why Now?" Trigger), & 3D Cosmic-Web Buchert + 64-Ray Optical Averaging.
"""

from __future__ import annotations

import pytest

from pft5.dynamical_dark_energy_scale_and_3d_void_averaging import (
    verify_3d_inhomogeneous_cosmic_web_buchert_and_raytracing,
    verify_dark_energy_origin_and_3d_void_scorecard,
    verify_grain_gated_4form_nucleation_and_why_now_trigger,
    verify_weinberg_nogo_and_zero_param_de_scale_audit,
)


def test_weinberg_nogo_and_zero_param_de_scale_audit() -> None:
    res = verify_weinberg_nogo_and_zero_param_de_scale_audit()
    assert res.minimal_scalar_tuning_residual == 0
    assert res.weinberg_dilatation_identity_residual == 0
    assert res.four_form_step_taylor_residual == 0
    assert res.four_form_eos_plus_one_residual == 0
    assert res.casimir_eos_minus_one_third_residual == 0

    assert 2.20 < res.lambda_de_obs_mev < 2.31
    gs_lo, gs_hi = res.grav_susy_scale_range_mev
    assert 1.15 < gs_lo < res.lambda_de_obs_mev < gs_hi < 2.60
    assert 3.90 < res.ms_exact_for_de_tev < 5.45

    assert res.candidate_log10_ratios["1_bare_planck_uv"][0] > 30.0
    assert res.candidate_log10_ratios["2_unscreened_susy_loop"][0] > 14.0
    assert res.candidate_log10_ratios["6_ew_higgs_seesaw"][1] < -1.5
    assert abs(res.candidate_eos_w["7_expanding_grain_casimir"] - 1.0 / 3.0) < 1.0e-12
    assert res.candidate_eos_w["8_gravitational_susy_4form_step"] == -1.0


def test_grain_gated_4form_nucleation_and_why_now_trigger() -> None:
    res = verify_grain_gated_4form_nucleation_and_why_now_trigger()
    assert res.bounce_stationarity_residual == 0
    assert res.bounce_action_exact_residual == 0
    assert res.cdl_israel_safety_margin > 1.0e59

    assert 0.45 < res.xi_dom_t0_mm_range[0] < res.xi_dom_t0_mm_range[1] < 0.75
    assert 0.20 < res.critical_bubble_radius_mm < 0.32
    assert 0.9 < res.z_cross_range[0] < res.z_cross_mid < res.z_cross_range[1] < 1.8

    assert res.omega_wall_at_recomb_gated < 1.0e-12
    assert res.omega_wall_at_recomb_ungated > 1.0e-10
    assert res.gated_3aii_chi2_18 < 20.0
    assert res.expanding_casimir_chi2_18 > 1.0e4
    assert 67.4 < res.gated_3aii_h0 < 68.4
    assert 1.040 < res.gated_3aii_theta100 < 1.042
    assert -1.005 < res.gated_3aii_w0_eff < -0.990
    assert 0.98 < res.gated_3aii_isw_ratio_lcdm < 1.03
    assert res.gated_3aii_continuity_max_err < 1.0e-6


@pytest.mark.slow
def test_3d_inhomogeneous_cosmic_web_buchert_and_raytracing() -> None:
    res = verify_3d_inhomogeneous_cosmic_web_buchert_and_raytracing()
    assert 300.0 < res.v_rms_kms < 430.0
    assert max(res.global_t3_omega_q_by_n.values()) < 1.0e-14
    assert res.rd_150_omega_q_convergence_drift_48_64 < 1.0e-6
    assert res.rd_150_dh_convergence_drift_48_64 < 1.0e-6
    assert res.rd_150_omega_q_by_n[64] < 2.0e-3
    assert res.rd_150_delta_h_over_h0_by_n[64] < 0.015

    assert res.los_quadrature_48_vs_96_max_err < 1.0e-6
    assert abs(res.los_mean_delta_dm_over_dm) < 0.002
    assert res.los_rms_delta_dm_over_dm < 0.015
    assert res.los_max_abs_delta_dm_over_dm < 0.015


@pytest.mark.slow
def test_dark_energy_origin_and_3d_void_scorecard() -> None:
    res = verify_dark_energy_origin_and_3d_void_scorecard()
    assert res.architecture_totals == (1, 3, 3, 1, 5, 6)
    assert res.d5_gates_passed_or_bounded == 5
    assert res.d5_gate_statuses[-1].startswith("OPEN_FRONTIER")
