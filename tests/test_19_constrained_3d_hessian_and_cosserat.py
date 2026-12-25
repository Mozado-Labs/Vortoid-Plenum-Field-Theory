"""Tests for Pillar 19: Constrained 3D Non-Radial FE & 24-Port Riemannian Newton-Hessian Audits and Cosserat Schur Reaction."""

from __future__ import annotations

import pytest
import sympy as sp

pytestmark = pytest.mark.slow

from pft5.constrained_3d_hessian import (
    prove_cosserat_schur_reaction_tegr,
    prove_periodic_torus_pitch_frustration,
    solve_3d_constrained_kuhn_fe_hessian,
    solve_3d_discrete_port_graph_hessian,
)


def test_periodic_torus_pitch_frustration_theorem() -> None:
    res = prove_periodic_torus_pitch_frustration()
    assert res.trace_identity_residual == 0
    cp_s, L_s, ell_s = sp.symbols("c_p L ell_d", positive=True)
    assert sp.simplify(res.cauchy_schwarz_prefactor - cp_s**2 / (6 * L_s**3 * ell_s**2)) == 0
    assert res.torus_integral_trace > 0.0
    assert res.cauchy_schwarz_lower_bound > 0.0
    assert res.actual_pitch_energy > res.cauchy_schwarz_lower_bound
    assert res.strictly_frustrated is True


def test_3d_constrained_kuhn_fe_stationarity_and_hessian() -> None:
    res = solve_3d_constrained_kuhn_fe_hessian()
    assert res.closed_boundary_faces == 0
    assert res.initial_degree_north == 1
    assert res.converged_degree_north == 1
    assert res.converged_degree_south == 1
    assert res.all_accepted_degrees_one is True
    assert res.min_hemisphere_margin > 0.65
    assert res.grad_fd_max_err < 1e-9
    assert res.max_site_tangent_grad < 1e-10
    assert res.rms_mass_tangent_grad < 1e-10
    assert res.hessian_symmetry_error < 1e-11
    assert res.lowest_raw_eigenvalues[0] > 0.0
    assert res.lowest_mass_eigenvalues[0] > 0.0
    # Clear spectral separation between the 3 lattice-pinned translation modes and excited non-radial breathing modes
    assert res.lowest_mass_eigenvalues[3] > 5.0 * res.lowest_mass_eigenvalues[2]


def test_3d_discrete_port_graph_gp_stationarity_and_hessian() -> None:
    # Default resolved dynamic threshold ell_d = 4.0 d_K keeps Q_h = +1 locked and converges < 1e-12
    res = solve_3d_discrete_port_graph_hessian()
    assert abs(res.route_normal_cond - 6.277730) < 1e-4
    assert res.initial_degree == 1
    assert res.converged_degree == 1
    assert res.all_accepted_degrees_one is True
    assert res.grad_fd_max_err < 1e-9
    assert res.max_port_tangent_grad < 1e-10
    assert res.rms_mass_tangent_grad < 1e-10
    assert res.hessian_symmetry_error < 1e-11
    assert res.lowest_raw_eigenvalues[0] > 0.0
    assert res.lowest_mass_eigenvalues[0] > 0.0

    # Contrast: sub-period core ell_d = 2.4 d_K satisfies static Nyquist sampling (Q_0=+1) but unwinds dynamically to Q=0
    sub_period = solve_3d_discrete_port_graph_hessian(side=5, ell_d=2.4, free_radius=4.6)
    assert abs(sub_period.route_normal_cond - 6.277730) < 1e-4
    assert sub_period.initial_degree == 1
    assert sub_period.converged_degree == 0
    assert sub_period.all_accepted_degrees_one is False


def test_cosserat_schur_complement_reaction_tegr() -> None:
    res = prove_cosserat_schur_reaction_tegr()
    assert res.positively_definite_microscopic_branch is True
    assert res.schur_tegr_residual == 0
    assert res.effective_irrep_weights == (sp.Rational(1, 2), sp.Rational(-2, 3), sp.Rational(3, 2))

    mu_v = sp.Symbol("mu_v", positive=True)
    assert sp.simplify(res.required_chi_gamma_sq - (mu_v / 2 + sp.Rational(2, 3))) == 0

    t_s, z_s, cs_s, kG_s = sp.symbols("t z c_star kappa_G", positive=True)
    hp = sp.Function("h_plus")(t_s, z_s)
    hx = sp.Function("h_cross")(t_s, z_s)
    expected_L = (
        (sp.diff(hp, t_s) ** 2 + sp.diff(hx, t_s) ** 2) / cs_s**2
        - (sp.diff(hp, z_s) ** 2 + sp.diff(hx, z_s) ** 2)
    ) / (4 * kG_s)
    expected_H = (
        (sp.diff(hp, t_s) ** 2 + sp.diff(hx, t_s) ** 2) / cs_s**2
        + (sp.diff(hp, z_s) ** 2 + sp.diff(hx, z_s) ** 2)
    ) / (4 * kG_s)
    assert sp.simplify(res.tt_lagrangian_density - expected_L) == 0
    assert sp.simplify(res.tt_hamiltonian_density - expected_H) == 0
