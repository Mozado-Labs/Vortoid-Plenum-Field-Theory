"""Tests for Pillar 57: 12-Cell Periodic H^1 Homogenization, 3D Beltrami
Action Audit, Ab Initio Vacuum Polarization, and Non-Circular alpha_EM^-1(0).
"""

from __future__ import annotations

import pytest
import sympy as sp

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import ALPHA_EM_CODATA_INV
from pft5.periodic_12cell_homogenization_and_ab_initio_alpha_em import (
    verify_3d_beltrami_symplectic_action_and_impulse,
    verify_brillouin_uv_scale_and_ab_initio_vacuum_polarization,
    verify_noncircular_forward_alpha_em_prediction,
    verify_periodic_12cell_h1_homogenization,
)


@pytest.mark.slow
def test_periodic_12cell_h1_homogenization() -> None:
    res = verify_periodic_12cell_h1_homogenization()
    assert res.dof_count_by_degree == {1: 2, 2: 16, 3: 54, 4: 128, 5: 250}
    assert res.face_normal_vel_max < 1e-13
    assert res.face_beltrami_speed_jump_max < 1e-9
    assert res.max_cubic_isotropy_err < 2e-3
    assert res.reuss_sigma_belt < res.sigma_hom_belt_by_degree[5] < res.voigt_sigma_belt
    assert res.reuss_sigma_bub < res.sigma_hom_bub_by_degree[5] < res.voigt_sigma_bub
    assert res.p4_to_p5_rel_drift_belt < 1e-3
    assert res.p4_to_p5_rel_drift_bub < 2e-4
    assert 25.0 < res.alpha0_inv_homog_belt < 26.0
    assert 25.2 < res.alpha0_inv_homog_bub < 26.2


@pytest.mark.slow
def test_3d_beltrami_symplectic_action_and_impulse() -> None:
    res = verify_3d_beltrami_symplectic_action_and_impulse()
    assert res.net_bounded_impulse_max < 1e-13
    assert res.axial_ang_mom_by_degree[7] > 1.45
    assert abs(res.axial_ang_mom_by_degree[7] - res.axial_ang_mom_by_degree[6]) / res.axial_ang_mom_by_degree[7] < 5e-3
    assert res.meridional_poloidal_flux_p7 > 3.5
    assert 1.5 < res.helicity_over_flux_sq_p7 < 1.8
    assert abs(res.eta_hbar_rel_offset_vs_horn) < 0.08
    assert 24.5 < res.alpha0_inv_pure_3d_beltrami < 26.2


@pytest.mark.slow
def test_brillouin_uv_scale_and_ab_initio_vacuum_polarization() -> None:
    res = verify_brillouin_uv_scale_and_ab_initio_vacuum_polarization()
    assert res.bz_gauge_zero_max < 1e-12
    assert res.bz_em_n8_to_n10_rel_drift < 1e-4
    assert 1.15 < res.bz_em_scale_ratio_by_nk[10] < 1.20
    assert 0.64 < res.bz_scalar_scale_ratio_by_nk[10] < 0.68
    assert res.symbolic_feynman_norm_integral == 1
    assert res.symbolic_on_shell_log_integral == sp.Rational(-5, 3)
    assert 8.3 < res.ab_initio_total_shift_pdg_lam < 9.0
    assert 8.2 < res.ab_initio_total_shift_vpft_lam < 8.9


@pytest.mark.slow
def test_noncircular_forward_alpha_em_prediction() -> None:
    res = verify_noncircular_forward_alpha_em_prediction()
    for name, tol in (
        ("Pure-3D-Belt", 0.015),
        ("12Cell-Homog-Belt", 0.020),
        ("12Cell-Homog-Bub", 0.025),
    ):
        a0_uv, ms_tev, mr_gev, a_mz, a_0, rel_err = res.predictions_at_mu_cell[name]
        assert a0_uv > 24.0
        assert 3.0 < ms_tev < 10.0
        assert 1.0e12 < mr_gev < 1.0e14
        assert 125.0 < a_mz < 135.0
        assert abs(rel_err) < tol
    lo_c, hi_c = res.homog_belt_color_bracket_a0_0
    assert lo_c < ALPHA_EM_CODATA_INV < hi_c
    assert res.hadronic_nonpert_gap_vs_empirical > 0.0
    assert res.quadrature_uncertainty_on_alpha_em_0 > 3.0
