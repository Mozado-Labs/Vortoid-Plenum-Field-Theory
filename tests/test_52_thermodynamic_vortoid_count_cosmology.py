"""Tests for Pillar 52: Thermodynamic and Vortoid-Count Cosmology in VPFT."""

from __future__ import annotations

import math

from pft5.thermodynamic_vortoid_count_cosmology import (
    verify_kraichnan_holographic_grain_bound_and_3aii_irreversibility,
    verify_microscopic_horizon_clausius_and_padmanabhan_equipartition,
    verify_partition_cumulants_jerk_and_entropy_concavity,
    verify_static_box_weyl_and_vortoid_count_master_law,
)


def test_static_box_weyl_and_vortoid_count_master_law() -> None:
    res = verify_static_box_weyl_and_vortoid_count_master_law()
    assert res.weyl_c_star_residual == 0
    assert res.weyl_hbar_residual == 0
    assert res.weyl_lpl_dk_ratio_residual == 0
    assert res.weyl_1loop_alpha_drift_residual == 0
    assert res.hubble_n_rate_residual == 0
    assert res.q_growth_exponent_residual == 0
    assert res.weighted_p_eff_residual == 0
    assert res.dtk_eta_vs_n_residual == 0
    assert res.reynolds_seam_continuity_residual == 0
    assert abs(res.planck18_age_gyr - 13.795) < 0.03
    assert abs(res.planck18_z_acc - 0.632) < 0.003
    assert abs(res.planck18_p_eff0 - 0.8425) < 0.001
    assert abs(res.planck18_q0 - (-0.5275)) < 0.002
    assert abs(res.planck18_particle_horizon_glyr - 46.2) < 0.3
    assert abs(res.planck18_event_horizon_glyr - 16.7) < 0.2
    assert 1.4e184 < res.planck18_n_obs0 < 1.7e184


def test_partition_cumulants_jerk_and_entropy_concavity() -> None:
    res = verify_partition_cumulants_jerk_and_entropy_concavity()
    assert res.cumulant_1_residual == 0
    assert res.cumulant_2_residual == 0
    assert res.dp_dtau_var_residual == 0
    assert res.cumulant_jerk_residual == 0
    assert res.lcdm_jerk_exact == 1
    assert res.wcdm_jerk_residual == 0
    assert res.option_3aii_jerk_residual == 0
    assert res.horizon_s_dot_residual == 0
    assert res.horizon_s_ddot_general_residual == 0
    assert res.horizon_s_ddot_ml_q_residual == 0
    assert 2.20e122 < res.s_h0_kb < 2.35e122
    assert 3.25e122 < res.s_ds_kb < 3.40e122
    assert abs(res.j0_3aii_best - 0.9875) < 0.003


def test_microscopic_horizon_clausius_and_padmanabhan_equipartition() -> None:
    res = verify_microscopic_horizon_clausius_and_padmanabhan_equipartition()
    assert res.k_port_e_eddy_ratio_residual == 0
    assert res.facet_entropy_k_port_residual == 0
    assert res.smarr_horizon_energy_residual == 0
    assert res.smarr_k_port_linear_residual == 0
    assert res.clausius_scale_free_lpl_residual == 0
    assert res.clausius_k_port_power_residual == 0
    assert res.padmanabhan_bulk_sur_ratio_residual == 0
    assert res.padmanabhan_vortoid_count_residual == 0
    assert abs(res.ds_facet_planck_kb - math.sqrt(2.0)) < 1e-12
    assert abs(res.bits_per_facet_planck - 2.04028) < 1e-3
    assert abs(res.today_n_bulk_over_n_sur - 0.5273) < 1e-3
    assert abs(res.today_clausius_over_lpl - 0.4727) < 1e-3


def test_kraichnan_holographic_grain_bound_and_3aii_irreversibility() -> None:
    res = verify_kraichnan_holographic_grain_bound_and_3aii_irreversibility()
    assert 2.0e60 < res.turbulent_holographic_overshoot < 2.3e60
    assert abs(res.xi_holo_t0_m - 3.629e-15) < 1.0e-16
    assert abs(res.xi_holo_reh_1e13_init_lpl - 4875.16) < 2.0
    assert abs(res.xi_holo_reh_1e13_t0_m - 1.010e-5) < 1.0e-7
    assert abs(res.xi_holo_reh_1e10_t0_m - 1.010e-6) < 1.0e-8
    assert 5.5e-30 < res.xi_crystallon_init_m < 7.5e-30
    assert res.xi_crystallon_init_lpl > 10.0 * res.xi_holo_reh_1e13_init_lpl
    lo_lh, hi_lh = res.lhaaso_grb_safe_window_m
    assert lo_lh < res.xi_crystallon_t0_prompt_1e13_m < res.xi_crystallon_t0_full_tb_m < hi_lh
    assert res.holographic_margin_exponent_residual == 0
    assert res.gsl_step_entropy_residual == 0
    assert res.delta_s_1pct_3aii_kb > 3.0e120
