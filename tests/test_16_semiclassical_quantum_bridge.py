"""Tests for Pillar 16: Semiclassical quantum bridge -- de Broglie waves & SU(2) spin-1/2 quantization."""

from __future__ import annotations

import sympy as sp

from pft5.semiclassical_quantum_bridge import (
    prove_de_broglie_and_klein_gordon_soliton_kinematics,
    prove_su2_collective_coordinate_spin_quantization,
)


def test_de_broglie_and_klein_gordon_soliton_kinematics() -> None:
    res = prove_de_broglie_and_klein_gordon_soliton_kinematics()
    assert res.klein_gordon_residual == 0
    assert res.covariant_wave_residual == 0
    assert res.wep_kg_mass_invariance_residual == 0
    v, beta0 = sp.symbols("v beta_0", real=True)
    c_star = sp.Symbol("c_star", positive=True)
    c_op = c_star * sp.exp(beta0)
    assert sp.simplify(res.group_velocity - v) == 0
    assert sp.simplify(res.phase_times_group_velocity - c_op**2) == 0
    # Verify numerical Compton-scaled dispersion matches E^2 - p^2 = 1 and lambda_dB = 2*pi / k
    assert float(max(abs(res.omega_over_omega0**2 - res.k_over_k_compton**2 - 1.0))) < 1e-12
    assert float(max(abs(res.v_group_over_c - res.v_over_c_grid))) < 1e-12


def test_su2_collective_coordinate_spin_quantization() -> None:
    res = prove_su2_collective_coordinate_spin_quantization()
    assert res.su2_kinetic_trace_residual == 0
    assert res.s2_angular_average_coeff == sp.Rational(2, 3)
    assert res.ground_spin_J == sp.Rational(1, 2)
    assert res.ground_multiplicity == 2
    assert res.allowed_fermion_spins == (sp.Rational(1, 2), sp.Rational(3, 2), sp.Rational(5, 2))
    assert res.excluded_integer_spins == (sp.Integer(0), sp.Integer(1), sp.Integer(2))
    assert res.ground_rotational_shift_coeff == sp.Rational(3, 8)
    assert res.first_excitation_gap_coeff == sp.Rational(3, 2)
    assert res.second_over_first_gap_ratio == sp.Rational(8, 3)
