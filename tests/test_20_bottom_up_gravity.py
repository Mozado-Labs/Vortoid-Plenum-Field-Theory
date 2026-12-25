"""Tests for bottom-up emergence of Newtonian gravity and (1, 2, -4) fluid coframe gravity."""

from __future__ import annotations

import pytest
import sympy as sp

from pft5.bottom_up_gravity import (
    prove_3d_fluid_frame_indifference_selects_tegr,
    prove_bottom_up_newtonian_gravity_from_disphenoid,
    verify_discrete_3d_lattice_newtonian_law,
    verify_discrete_3d_newtonian_convergence,
)

pytestmark = pytest.mark.slow


def test_bottom_up_newtonian_gravity_derivation() -> None:
    res = prove_bottom_up_newtonian_gravity_from_disphenoid()
    m0, m1, m2, r, c_star, K_port, d_K, sigma_port, grad_PhiN = sp.symbols(
        "m_0 m_1 m_2 r c_star K_port d_K sigma_port grad_PhiN", positive=True
    )

    assert res.edge_dipole_max_norm < 1e-14
    assert res.edge_second_moment_residual < 1e-14
    assert sp.simplify(res.soliton_morphing_pull_sign - m0 * c_star**2) == 0
    assert sp.simplify(res.homogenized_plenum_modulus - K_port / (4 * d_K)) == 0
    assert sp.simplify(res.port_conductance_modulus - sigma_port) == 0

    expected_G = c_star**4 * d_K / (sp.pi * K_port)
    assert sp.simplify(res.emergent_G_eff - expected_G) == 0
    assert sp.simplify(res.emergent_kappa_G - 8 * d_K / K_port) == 0
    assert sp.simplify(res.two_soliton_interaction_energy + expected_G * m1 * m2 / r) == 0
    assert sp.simplify(res.two_soliton_radial_force + expected_G * m1 * m2 / r**2) == 0
    assert res.wep_mass_independent is True
    assert sp.simplify(res.eikonal_free_fall_accel + grad_PhiN) == 0


def test_discrete_3d_lattice_newtonian_law() -> None:
    res = verify_discrete_3d_lattice_newtonian_law(side_cells=12)
    assert res.total_vortoids == 12 * 12**3
    assert res.cg_relative_residual < 1e-10
    assert res.max_rel_error_outer_shell < 0.025
    assert res.directional_anisotropy_ratio < 0.015
    assert abs(res.fitted_power_law_exponent + 1.0) < 0.025
    assert res.two_soliton_force_near < res.two_soliton_force_far < 0.0
    assert res.two_soliton_force_rel_error < 0.04
    conv = verify_discrete_3d_newtonian_convergence()
    assert conv.shell_rel_l2_errors[0] > conv.shell_rel_l2_errors[1] > conv.shell_rel_l2_errors[2]
    assert conv.empirical_order_p > 1.7


def test_3d_fluid_frame_indifference_selects_tegr() -> None:
    res = prove_3d_fluid_frame_indifference_selects_tegr()
    assert res.unique_c2_over_c1 == 2
    assert res.unique_c3_over_c1 == -4
    assert res.passive_3d_rank == 6
    assert res.fluid_tegr_3d_rank == 3
    assert res.derived_alpha_coeff == 1
    assert res.derived_beta_coeff == -2
    assert res.derived_gamma_ppn == 1
    assert sp.simplify(res.derived_lambda_R_coeff + (5 - 2 * sp.sqrt(2))) == 0
    assert sp.simplify(res.derived_lambda_r_coeff + (3 - 2 * sp.sqrt(2))) == 0
