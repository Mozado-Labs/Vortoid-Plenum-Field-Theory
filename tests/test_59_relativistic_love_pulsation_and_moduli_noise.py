"""Tests for Pillar 59: Relativistic Soliton-Star Fold Bifurcation, Radial Pulsation
Sturm-Liouville Turning Point, Coupled 6-State l=2 Tidal Love Curve, and
First-Principles Metric-Matched Moduli Noise on Q=2 M_2.
"""

from __future__ import annotations

import pytest

from pft5.relativistic_love_pulsation_and_moduli_noise import (
    verify_coupled_6state_relativistic_l2_tidal_love,
    verify_metric_matched_moduli_noise_and_m2_relaxation,
    verify_relativistic_radial_pulsation_turning_point,
    verify_soliton_star_fold_and_komar_adm,
)


@pytest.mark.slow
def test_soliton_star_fold_and_komar_adm() -> None:
    res = verify_soliton_star_fold_and_komar_adm()
    assert 72.9 < res.mu_v0_flat_energy < 73.1
    assert 0.93 < res.mu_v0_flat_r_half < 0.95
    assert res.mu_v0_iso_vs_areal_rel_diff_at_0p08 < 1e-5
    assert res.mu_v0_max_komar_adm_rel_err < 1e-8
    assert 0.428 < res.mu_v0_fold_lapse < 0.436
    assert 0.249 < res.mu_v0_fold_eps_g_max < 0.255
    assert 0.200 < res.mu_v0_fold_madm_max < 0.203
    assert 0.140 < res.mu_v0_fold_binding_fraction < 0.155
    assert res.mu_v0_three_grid_finest_rel_drift < 1e-8
    assert 0.405 < res.mu_v05_fold_lapse < 0.425
    assert 0.268 < res.mu_v05_fold_eps_g_max < 0.276
    assert res.both_branches_fold_below_photon_sphere_threshold is True


@pytest.mark.slow
def test_relativistic_radial_pulsation_turning_point() -> None:
    res = verify_relativistic_radial_pulsation_turning_point()
    assert res.symbolic_integrating_factor_residual_zero == 0
    assert res.lower_branch_omega0_sq_min > 0.0
    assert res.upper_branch_omega0_sq_max < 0.0
    assert res.turning_point_lapse_discrepancy < 1.5e-3


@pytest.mark.slow
def test_coupled_6state_relativistic_l2_tidal_love() -> None:
    res = verify_coupled_6state_relativistic_l2_tidal_love()
    assert res.symbolic_e6_aniso_stress_zero == 0
    assert res.symbolic_h2_shear_identity_zero == 0
    assert res.symbolic_eq_tt_vacuum_hinderer_residual_zero == 0
    assert res.mu_v05_max_radius_invariance_rel_err < 1e-4
    # Relativistic tidal stiffness softens monotonically with compactness
    le4 = res.mu_v05_lambda_times_eps4
    assert all(le4[i] > le4[i + 1] > 0.0 for i in range(len(le4) - 1))
    assert res.mu_v05_lambda_at_eps_0p25 > 15.0
    assert res.mu_v05_lambda_at_fold_max > 5.0
    assert res.mu_v0_massless_tail_ratio_r50_over_r30_at_0p08 > 1.35
    assert res.mu_v0_massless_tail_ratio_r50_over_r30_at_0p25 > 1.35


def test_metric_matched_moduli_noise_and_m2_relaxation() -> None:
    res = verify_metric_matched_moduli_noise_and_m2_relaxation()
    assert res.symbolic_noise_projection_residual_zero == 0
    assert res.m2_exact_4pi2_rel_err < 1e-10
    assert 5.39 < res.m2_gaa_at_zero < 5.40
    assert res.m2_offdiag_max < 1e-12
    assert abs(res.m2_ricci_scalar_at_zero) > 0.15
    assert res.m2_max_projected_noise_metric_err < 1e-14
    assert res.spectral_gap_eps0 < 1e-12
    assert res.kl_trapped_eps0_history[-1] > 0.50
    assert res.spectral_gap_eps010 > 0.01
    assert res.kl_ergodic_eps010_history[-1] < 1e-6
    assert res.mass_conservation_max_err < 1e-11
