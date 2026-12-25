"""Tests for Module 27: Emergent Dirac bispinor, Pauli g = 2, and soliton rotor bounds."""

import sympy as sp

from pft5.dirac_spinor_and_gyromagnetic import (
    analyze_soliton_rotor_vs_dirac_gyromagnetic_bounds,
    prove_emergent_dirac_equation_and_pauli_g_two,
)


def test_emergent_dirac_equation_and_pauli_g_two():
    res = prove_emergent_dirac_equation_and_pauli_g_two()
    assert res.clifford_anticommutator_max_residual == 0
    assert res.plane_wave_dirac_residual == sp.zeros(4, 1)
    assert res.current_hermitian_spatial_matrices is True
    assert res.dirac_current_continuity_residual == 0
    assert res.pauli_squared_hamiltonian_residual == sp.zeros(4, 1)
    assert res.g_dirac == 2


def test_soliton_rotor_vs_dirac_gyromagnetic_bounds():
    res = analyze_soliton_rotor_vs_dirac_gyromagnetic_bounds()
    eta_rot = sp.Symbol("eta_rot", positive=True)
    assert sp.simplify(res.virial_ell_d_over_compton_sym - sp.sqrt(7) / (2 * sp.pi**2 * sp.sqrt(eta_rot))) == 0
    assert sp.simplify(res.convective_rigid_rotor_g_sym - sp.Rational(7, 3) / (sp.pi**4 * eta_rot)) == 0
    assert 0.13 < res.ell_over_compton_unit_stiffness < 0.14
    assert res.min_eta_rot_for_10tev_bound > 6.8e12
    assert res.core_delta_a_e_bench < 1.3e-13
    assert res.core_delta_a_mu_bench < 2.5e-9
