"""Test suite 61: Strained-Disphenoid 3D Stokes/Euler Collar & Port-Stiffness Bridge."""

from __future__ import annotations

import pytest

from pft5.strained_disphenoid_stokes_collar_and_kport import (
    verify_3d_taylor_hood_stokes_and_euler_collar_exponent,
    verify_converged_p9_beltrami_shear_and_12cell_stability,
    verify_nonlinear_o_phi2_collar_morphing_and_ppn_invariance,
    verify_three_way_gravity_bridge_unification,
)


@pytest.mark.slow
def test_converged_p9_beltrami_shear_and_12cell_stability() -> None:
    res = verify_converged_p9_beltrami_shear_and_12cell_stability()
    assert res.p8_to_p9_lambda1_rel_drift < 5.0e-5
    assert res.p8_to_p9_voigt_rel_drift < 0.005
    assert res.p8_to_p9_max_diag_rel_drift < 0.01
    assert 0.630 < res.eta_k_voigt_by_degree[9] < 0.636
    assert res.h5_p9_min_eig_single_cell < -0.05
    assert res.h5_p9_naive_reuss_negative < 0.0
    assert res.h12_crystal_cubic_symmetry_err < 1.0e-5
    assert res.h12_crystal_min_eig > 0.14
    assert res.eta_k_12cell_reuss_p9 > 0.45
    assert res.vertex_inversion_mod4_max_err == 0.0
    assert res.vertex_shift_strain_coupling_norm < 1.0e-13
    assert res.dk1_over_lpl_bracket[0] < 0.85 < 1.20 < res.dk1_over_lpl_bracket[1]


@pytest.mark.slow
def test_3d_taylor_hood_stokes_and_euler_collar_exponent() -> None:
    res = verify_3d_taylor_hood_stokes_and_euler_collar_exponent()
    assert res.stokes_thin_collar_abs_err_from_half < 5.0e-5
    assert res.euler_thin_collar_abs_err_from_half < 5.0e-5
    assert res.stokes_max_div_l2_rel_err < 1.0e-8
    assert res.stokes_p5_to_p6_rel_drift_bi1 < 0.005
    assert res.stokes_p5_to_p6_rel_drift_bi200 < 0.01
    assert res.euler_p5_to_p6_rel_drift_bi200 < 0.01
    assert res.is_monotone_decreasing_with_bi


def test_nonlinear_o_phi2_collar_morphing_and_ppn_invariance() -> None:
    res = verify_nonlinear_o_phi2_collar_morphing_and_ppn_invariance()
    assert res.symbolic_incompressibility_residual == 0
    assert res.symbolic_clash_free_tangency_residual == 0
    assert res.symbolic_o_phi2_stokes_speed_residual == 0
    assert res.symbolic_1pn_alpha_residual == 0
    assert res.symbolic_1pn_beta_residual == 0
    assert res.symbolic_2pn_clock_rate_residual == 0
    assert res.all_orders_nonlinear_stokes_max_rel_err < 2.0e-4
    assert abs(res.ppn_gamma_all_bi - 1.0) < 1e-14
    assert abs(res.ppn_beta_all_bi - 1.0) < 1e-14
    assert res.min_r_prop_across_phi > 0.25


@pytest.mark.slow
def test_three_way_gravity_bridge_unification() -> None:
    res = verify_three_way_gravity_bridge_unification()
    assert res.t1_normal_gram_offdiag_err < 1.0e-14
    assert res.twelve_cell_gram_avg_err_from_4_thirds_i3 < 1.0e-14
    assert res.exact_uniform_flux_harmonic_residual < 1.0e-14
    assert res.symbolic_port_poisson_tegr_match_residual == 0
    assert res.symbolic_kport_kappa_g_identity_residual == 0
    assert res.planck_overlap_nonempty
