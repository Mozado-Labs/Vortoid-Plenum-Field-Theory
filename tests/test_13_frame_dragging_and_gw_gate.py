"""Tests for Pillar 13: TEGR Lense-Thirring frame dragging, preferred-frame PPN=0 & binary GW power."""

from __future__ import annotations

import sympy as sp

from pft5.frame_dragging_and_gw_gate import (
    prove_binary_quadrupole_gw_radiation,
    prove_tegr_lense_thirring_and_preferred_frame_gate,
)


def test_tegr_lense_thirring_and_preferred_frame_gate() -> None:
    res = prove_tegr_lense_thirring_and_preferred_frame_gate()
    assert res.det_e_stationary == 1
    assert res.vector_torsion_norm_sq == 0
    assert res.mixed_torsion_contraction == 0
    assert res.tegr_curl_coeff_kappaG == sp.Rational(-1, 2)
    assert res.alpha1_PPN == 0
    assert res.alpha2_PPN == 0
    assert res.alpha3_PPN == 0
    assert res.bps_moment_of_inertia == sp.Rational(2, 7)
    assert res.w_lt_ode_residual == 0
    assert sp.simplify(res.w_lt_origin_value - sp.Integer(1024) / (105 * sp.pi)) == 0
    assert res.w_lt_far_field_r3 == sp.Rational(4, 7)
    assert res.w_lt_soliton[0] < res.w_lt_point_singular[0]
    assert abs(float(res.w_lt_soliton[-1] / res.w_lt_point_singular[-1]) - 1.0) < 5e-3


def test_binary_quadrupole_gw_radiation_and_zero_dipole() -> None:
    res = prove_binary_quadrupole_gw_radiation()
    m1, m2, R, G_N, c_op = sp.symbols("m1 m2 R G_N c_op", positive=True)
    expected = sp.Rational(32, 5) * (G_N**4) * (m1**2) * (m2**2) * (m1 + m2) / ((c_op**5) * (R**5))
    assert res.dipole_vector == sp.zeros(3, 1)
    assert res.quadrupole_trace == 0
    assert sp.simplify(res.gw_luminosity_formula - expected) == 0
    assert res.power_exponent_in_R == -5
