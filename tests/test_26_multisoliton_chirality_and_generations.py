"""Tests for Step 4: Q=3 rational map, color neutrality, bevel parity, J=1/2 virial core & 100-TeV bounds."""

from __future__ import annotations

import sympy as sp

from pft5.multisoliton_chirality_and_generations import (
    analyze_q3_tetrahedral_rational_map_soliton,
    prove_quantum_rotor_core_stabilization_and_collider_bounds,
    prove_triaxial_color_neutrality_and_bevel_parity_violation,
)


def test_q3_tetrahedral_rational_map_soliton() -> None:
    res = analyze_q3_tetrahedral_rational_map_soliton()
    assert abs(res.baryon_charge_q3 - 3.0) < 1e-3
    assert res.procrustes_pitch_reduction_ratio < 0.70
    assert res.exceeds_flat_bogomolnyi_floor is True
    assert res.relaxed_q3_energy > res.three_times_bps_e_star


def test_triaxial_color_neutrality_and_bevel_parity_violation() -> None:
    res = prove_triaxial_color_neutrality_and_bevel_parity_violation()
    assert res.single_axis_quadrupole_norm > 0.5
    assert res.single_axis_quadrupole_trace_max < 1e-13
    assert res.two_axis_sum_norm > 0.5
    assert res.three_axis_color_singlet_sum_error < 1e-13
    assert abs(res.port_surface_helicity_magnitude - 1.0) < 1e-12
    assert res.parity_flips_all_port_helicities is True


def test_quantum_rotor_core_stabilization_and_collider_bounds() -> None:
    res = prove_quantum_rotor_core_stabilization_and_collider_bounds()
    hbar_eff = sp.Symbol("hbar_eff", positive=True)
    assert sp.simplify(res.quartic_inertia_integral_val - 3 * sp.pi / 512) == 0
    assert sp.simplify(res.lambda_4_coeff - sp.pi**2) == 0
    assert sp.simplify(res.virial_equilibrium_ell_d - (sp.Rational(9, 7) * hbar_eff**2) ** sp.Rational(1, 4)) == 0
    assert res.virial_rot_over_stat_ratio == sp.Rational(1, 3)
    assert res.breathing_curvature_positive is True
    assert res.form_factor_linear_slope_at_0 == 0
    assert res.form_factor_quadratic_coeff == sp.Rational(-1, 2)
    assert res.cross_section_suppression_10tev < 0.05
    assert res.cross_section_suppression_100tev > 0.60
