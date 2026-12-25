"""Tests for Pillar 47: Disphenoid Coxeter-Beltrami ground-state eigenmode, 1D vs. 3D Woltjer-Moffatt interface stability, exact T1 Power-diagram pinch-off transitions, and cooperative inviscid cascade hierarchy."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.slow

from pft5.disphenoid_beltrami_and_t1_cascade import (
    verify_disphenoid_coxeter_harmonics_and_beltrami,
    verify_slab_vs_3d_two_disphenoid_woltjer_stability,
    verify_t1_pinchoff_and_cascade_fourform_bridge,
    verify_version_1b_bridge_inflation_wall_t1_and_nogos,
)


def test_disphenoid_coxeter_harmonics_and_beltrami_convergence() -> None:
    res = verify_disphenoid_coxeter_harmonics_and_beltrami()
    assert res.disphenoid_volume_err < 1e-13
    assert res.coxeter_four_face_match is True
    assert res.harmonics_center_max_err < 1e-13
    assert res.harmonics_wall_flux_max < 1e-13
    assert res.td_cavity_strain_norm < 1e-10
    assert abs(res.toroidal_lamb_curl_residual) > 0.05
    assert res.p0_rank == 3
    assert res.p0_helicity_max_norm < 1e-13
    assert res.lambda_sphere_equal_vol < res.lambda1_p6 < 4.6475
    assert 4.54 < res.lambda1_p6 < 4.56
    assert res.beltrami_l2_residual_p6 < 0.12
    assert res.beltrami_wall_impermeability_p6 < 1e-13
    assert res.center_owner_axis_alignment_ratio > 2.15
    assert 1.20 < res.dk1_over_lpl_beltrami < 1.24


def test_slab_outcome_c_vs_3d_two_disphenoid_woltjer_stability() -> None:
    res = verify_slab_vs_3d_two_disphenoid_woltjer_stability()
    assert res.capillary_unit_rel_err < 5e-4
    assert res.slab_bare_max_omega_i > 0.5
    assert res.slab_plateau_omega_i_at_sigma5 > 1e-3
    assert res.pinned_arnold_gap_p5 > 0.008
    assert res.pinned_arnold_gap_p6 > 0.009
    assert res.max_linear_balance_err < 1e-10
    assert 0.05 < res.piola_p6_sigma_crit_pw2 < 0.25
    assert res.extension_sensitivity_rel_diff < 0.08


def test_t1_pinchoff_thresholds_and_cooperative_cascade_bridge() -> None:
    res = verify_t1_pinchoff_and_cascade_fourform_bridge()
    assert res.subthreshold_baseline_counts == (2, 14, 24, 12)
    assert res.one_seed_pre_t1_counts == (15, 50, 48, 13)
    assert res.one_seed_post_t1_counts == (21, 59, 51, 13)
    assert abs(res.one_seed_post_t1_uv_product - 8.0) < 0.05
    assert res.two_seed_pre_t1_counts == (28, 86, 72, 14)
    assert res.two_seed_post_t1_counts == (60, 126, 80, 14)
    assert abs(res.two_seed_post_t1_uv_product - 8.0) < 0.15
    assert res.desitter_cascade_ode_residual == 0
    assert res.mass_unit_duality_ratio_residual == 0
    assert 380.0 < res.s12_action_ngamma_1 < 390.0
    assert 123.0 < res.s12_action_ngamma_3 < 141.0
    assert 1.04 < res.eta_c_ngamma_3 < 1.19


def test_version_1b_subscale_bridge_inflation_wall_t1_and_nogos() -> None:
    res = verify_version_1b_bridge_inflation_wall_t1_and_nogos()
    assert res.lambda_star_sympy_residual == 0
    assert res.linear_inflation_endpoint_residual == 0
    assert res.static_108_child_count == 96
    assert res.static_108_rh_lh_counts == (48, 48)
    assert res.static_108_axis_counts == (32, 32, 32)
    assert res.static_144_bond_max_gap_err < 1e-13
    assert res.static_144_bond_max_vel_slip < 1e-12
    assert 0.03 < res.min_nonbond_gap_lam1 < 0.04
    assert res.min_nonbond_gap_lam_one_third > 0.11
    assert res.min_cross_bridge_gap_all > 0.25
    assert res.inward_recursion_limit_err_depth4 < 0.003
    assert 0.28 < res.v1b_total_energy_fraction < 0.295
    assert 0.28 < res.v1b_enstrophy_ratio_sum < 0.30
    assert 0.55 < res.wall_port_pg1g2_speed_ratio < 0.60
    assert res.wall_buckling_lobe_pg1g2_alignment > 0.95
    assert abs(res.wall_b1_minf_disc_threshold - (12.0 - 4.0 * 2.0**0.5)) < 1e-12
    assert res.wall_b1_area_before_and_after[0] > 0.0 and res.wall_b1_area_before_and_after[1] == 0.0
    assert 4.90 < res.wall_b2_g1g2_disc_threshold < 4.91
    assert res.wall_b2_area_v12_before_and_after[0] > 0.0 and res.wall_b2_area_v12_before_and_after[1] == 0.0
    assert res.wall_b2_area_g12_after > 10.0
    assert res.nogo12_branch_enstrophy_growth > 1.0
    assert res.nogo13_odd_5cycle_min_mismatches >= 1
    assert res.nogo14_v1b_child_coordination == 2
    assert res.nogo14_missing_trisection_sites == 216
    assert res.nogo14_wall_b2_max_cell_faces > 4
