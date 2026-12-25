"""Tests for Module 32: UV-finite lattice Casimir force & Poloidal-Hill QNM / inner-ring optical damping."""

import sympy as sp

from pft5.casimir_lattice_and_qnm_stability import (
    analyze_remnant_qnm_ringdown_and_inner_ring_damping,
    prove_uv_finite_lattice_casimir_force,
)


def test_uv_finite_lattice_casimir_force():
    res = prove_uv_finite_lattice_casimir_force()
    d_sym, hbar_sym, c_sym = sp.symbols("d hbar_eff c_op", positive=True)
    assert all(f < 0.0 for f in res.piston_forces_lattice)
    assert res.piston_rel_errors[-1] < 1e-4
    assert res.euler_maclaurin_b4_value == sp.Rational(-1, 30)
    assert sp.simplify(res.symbolic_3d_casimir_energy_prefactor + sp.pi**2 * hbar_sym * c_sym / (720 * d_sym**3)) == 0
    assert sp.simplify(res.symbolic_3d_casimir_pressure_prefactor + sp.pi**2 * hbar_sym * c_sym / (240 * d_sym**4)) == 0
    assert res.lab_plate_100nm_rel_correction < 1e-40


def test_remnant_qnm_ringdown_and_inner_ring_damping():
    res = analyze_remnant_qnm_ringdown_and_inner_ring_damping()
    assert res.r_reg_0p02_rel_diff < 1e-4
    assert res.trapped_cavity_energy_ratio_undamped > 0.25
    assert res.trapped_cavity_energy_ratio_optical_damped < 0.01
    assert res.optical_suppression_factor > 1000.0
