"""Tests for Pillar 36: 1-loop Schwinger g-2, tidal Love bounds, simplicial Cartan-Regge nullity, and chiral (2,2,2) Weinberg angle."""

from __future__ import annotations

import math

import pytest
import sympy as sp

from pft5.loop_tidal_and_sublattice_milestones import (
    prove_bps_stress_cancellation_and_tidal_love_bounds,
    prove_chiral_sublattice_isotropy_and_uv_weinberg_angle,
    prove_one_loop_schwinger_anomaly_and_core_expansion,
    prove_stueckelberg_nogo_and_simplicial_cartan_regge_nullity,
)

pytestmark = pytest.mark.slow


def test_one_loop_schwinger_anomaly_and_core_expansion() -> None:
    res = prove_one_loop_schwinger_anomaly_and_core_expansion()
    assert res.kernel_uv_asymptotic_residual == 0
    assert res.moment_0_exact == sp.Rational(1, 2)
    assert res.moment_1_exact == sp.Rational(1, 3)
    assert res.moment_3_half_exact == sp.Rational(32, 35)
    assert res.core_coeff_eps2 == sp.Rational(-2, 3)
    assert res.core_coeff_eps3 == sp.Rational(128, 105)
    assert res.max_massive_photon_stieltjes_quad_err < 1e-10
    assert res.core_series_err_at_eps_0p01 < 2e-8
    assert res.core_series_err_at_eps_0p05 < 2e-5
    assert res.delta_a_e_at_lep2_bound < 3.0e-18
    assert res.delta_a_mu_at_lep2_bound < 1.0e-13
    assert res.delta_a_e_at_bench < 1.0e-19
    assert res.delta_a_mu_at_bench < 3.0e-15


def test_bps_stress_cancellation_and_tidal_love_bounds() -> None:
    res = prove_bps_stress_cancellation_and_tidal_love_bounds()
    assert res.pointwise_bps_trace_stress_residual == 0
    assert res.hedgehog_cartesian_pitch_residual_zero is True
    assert sp.simplify(res.uniform_norm_factor_1pn4_sq - 4 * sp.pi**2) == 0
    assert res.bps_mass_second_moment_r2 == sp.Rational(3, 7)
    assert res.lambda_uniform_coeff == sp.Rational(1, 28)
    assert res.lambda_two_mode_coeff == sp.Rational(521, 3248)
    assert res.two_mode_enhancement_ratio == sp.Rational(521, 116)
    assert res.k2_uniform_coeff == sp.Rational(3, 56)
    assert res.k2_two_mode_coeff == sp.Rational(1563, 6496)
    assert res.lambda_bounds_uniform[0.05] > 58.6
    assert res.lambda_bounds_two_mode[0.05] > 263.4
    assert res.lambda_bounds_two_mode[0.08] > 40.2
    assert res.lambda_bounds_ten_mode[0.05] > res.lambda_bounds_two_mode[0.05]
    assert res.newtonian_self_gravity_energy_negative is True
    assert res.bps_skyrme_muv0_c_tidal_unif > 0.0
    assert res.bps_skyrme_muv0_lambda_at_0p08 > 0.0


def test_stueckelberg_nogo_and_simplicial_cartan_regge_nullity() -> None:
    res = prove_stueckelberg_nogo_and_simplicial_cartan_regge_nullity()
    assert res.stueckelberg_simultaneous_cov_err < 1e-13
    assert res.stueckelberg_ghost_curvature_at_fixed_e > 1e-2
    assert res.n_simplices == 3
    assert res.n_expected_lorentz_zero_modes == 18
    assert res.simplicial_finite_lorentz_invariance_err < 1e-12
    assert res.off_shell_orbit_invariance_max_err < 1e-13
    assert len(res.off_shell_orbit_hessian_null_eigenvalues) == 18
    assert max(res.off_shell_orbit_hessian_null_eigenvalues) < 1e-7
    assert res.off_shell_orbit_lowest_physical_eigenvalue > 1e-2
    assert res.noether_identity_residual_max < 5e-5
    assert len(res.on_shell_cartesian_hessian_null_eigenvalues) == 18
    assert max(res.on_shell_cartesian_hessian_null_eigenvalues) < 1e-12


def test_chiral_sublattice_isotropy_and_uv_weinberg_angle() -> None:
    res = prove_chiral_sublattice_isotropy_and_uv_weinberg_angle()
    assert res.v_plus_axis_counts == (2, 2, 2)
    assert res.v_minus_axis_counts == (2, 2, 2)
    assert res.stokes_v_plus_tensor_err < 1e-14
    assert res.stokes_v_minus_tensor_err < 1e-14
    assert res.bare_uv_sin2_theta_w == sp.Rational(3, 8)
    assert 1.0e13 < res.sm_single_step_mu_uv_gev < 1.1e13
    assert 1.8e-29 < res.sm_single_step_d_k_m < 2.0e-29
    assert 0.205 < res.sm_sin2_theta_w_at_symanzik_dk < 0.208
    assert 8.5e10 < res.lr_parity_breaking_scale_m_r_gev < 9.2e10
