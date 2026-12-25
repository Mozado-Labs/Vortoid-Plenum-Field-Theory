"""Tests for Pillar 15: UV Brillouin dispersion, strong-field nonsingular cores & empirical scorecard."""

from __future__ import annotations

import math

import sympy as sp

from pft5.observational_bounds_and_uv import (
    L_PLANCK_M,
    analyze_brillouin_uv_dispersion_and_liv_bounds,
    analyze_strong_field_nonsingular_core_and_form_factor,
    evaluate_empirical_observational_scorecard,
)


def test_brillouin_uv_dispersion_and_lhaaso_bound() -> None:
    uv = analyze_brillouin_uv_dispersion_and_liv_bounds()
    assert uv.max_odd_parity_diff < 1e-14
    assert math.isinf(uv.vpft_linear_e_qg1_gev)
    for c2 in uv.c2_by_direction.values():
        assert abs(c2 - 4.0 / 3.0) < 1e-8
    for z4 in uv.zeta4_by_direction.values():
        assert 0.110 < z4 < 0.112
    assert uv.zeta4_anisotropy_ratio < 1e-3
    assert L_PLANCK_M < uv.d_K_max_meters < 1e-26


def test_strong_field_nonsingular_cores_and_form_factor() -> None:
    sf = analyze_strong_field_nonsingular_core_and_form_factor()
    N0, N2, P0, P2, q = sp.symbols("N0 N2 P0 P2 q", positive=True)
    assert sp.simplify(sf.ricci_origin_formula - 6 * (-2 * N0 * P2 - N2 * P0) / (N0 * P0**3)) == 0
    assert sp.simplify(sf.kretschmann_origin_formula - (48 * P2**2 / P0**6 + 12 * N2**2 / (N0**2 * P0**4))) == 0

    assert sf.baryon_norm == 1
    assert sf.baryon_rms_radius_sq == 3
    assert sp.simplify(sf.form_factor_expr - (1 + q) * sp.exp(-q)) == 0
    assert sf.max_form_factor_quad_error < 1e-8
    assert sf.ell_d_max_meters < 3e-20

    assert len(sf.snapshots) == 4
    for snap in sf.snapshots:
        assert abs(snap.gamma_eff - 1.0) < 1e-5
        assert math.isfinite(snap.kretschmann_0) and snap.kretschmann_0 > 0.0
        assert snap.N0 > 0.0 and snap.Psi0 > 1.0
        assert snap.central_c_op_ratio < 1.0
        assert snap.binding_energy > 0.0
        assert snap.kretschmann_soliton_profile[0] < snap.kretschmann_schwarzschild_profile[0]

    # Strongest field has strictly larger central spatial factor Psi0 & smaller c_op(0)/c_*
    assert sf.snapshots[-1].Psi0 > sf.snapshots[0].Psi0
    assert sf.snapshots[-1].central_c_op_ratio < sf.snapshots[0].central_c_op_ratio


def test_empirical_observational_scorecard() -> None:
    sc = evaluate_empirical_observational_scorecard()
    assert sc.total_count == 10
    assert sc.passed_count == 10
    assert sc.all_passed is True
