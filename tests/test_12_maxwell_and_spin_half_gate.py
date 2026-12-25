"""Tests for Pillar 12: (3+1)D Maxwell lightcone & Lorentz force + Finkelstein-Rubinstein spin-1/2 dipole."""

from __future__ import annotations

import math

import sympy as sp

from pft5.maxwell_and_spin_half_gate import (
    prove_3plus1_maxwell_lightcone_and_lorentz_force,
    prove_finkelstein_rubinstein_spin_half_and_dipole,
)


def test_maxwell_3plus1_lightcone_and_lorentz_force() -> None:
    res = prove_3plus1_maxwell_lightcone_and_lorentz_force()
    assert res.conformal_alpha_derivative == 0
    assert res.c_em_over_c_op == 1
    assert res.c_em_over_c_gw == 1
    assert res.gauge_null_residual == sp.zeros(4, 1)
    assert res.offshell_rank == 3
    assert res.onshell_rank == 1
    w = sp.Symbol("w", positive=True)
    assert sp.simplify(res.transverse_eigenvalue - (1 - w**2)) == 0
    assert res.div_B_residual == 0
    assert res.faraday_residual == sp.zeros(3, 1)
    assert res.lorentz_force_residuals == sp.zeros(3, 1)


def test_finkelstein_rubinstein_spin_half_and_dipole() -> None:
    res = prove_finkelstein_rubinstein_spin_half_and_dipole()
    assert res.hedgehog_equivariance_residual == sp.zeros(2, 2)
    assert res.half_trace_0 == 1
    assert res.half_trace_2pi == -1
    assert res.half_trace_4pi == 1
    assert res.baryon_inertia_I_B == 2
    assert res.ode_residual == 0
    assert sp.simplify(res.core_a_mag_0 - 1 / (3 * sp.pi**2)) == 0
    assert sp.simplify(res.far_field_r3_a_mag - 1 / (4 * sp.pi)) == 0
    assert res.a_mag_grid[0] < res.a_mag_singular[0]
    expected_tail = 1.0 - 4.0 / (math.pi * float(res.r_grid[-1]))
    assert abs(float(res.r3_norm_dipole[-1]) - expected_tail) < 1e-4
