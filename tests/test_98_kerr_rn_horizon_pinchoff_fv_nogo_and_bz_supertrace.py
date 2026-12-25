"""Tests for Pillar 98 (Milestone 57): Rotating Kerr Ergosphere vs. ZAMO Horizon Pinch-Off,
Reissner-Nordstrom Surface-Gravity Slope & Critical Charge, Cell-Centered Disphenoid FV
Coframe Gravity No-Go, and Full-BZ T_Vor Spectral Moments & Quadratic-Tadpole Supertrace.
"""

from __future__ import annotations

import math

import pytest
import sympy as sp

from pft5.kerr_rn_horizon_pinchoff_fv_nogo_and_bz_supertrace import (
    verify_cell_centered_fv_coframe_gravity_nogo,
    verify_kerr_ergosphere_vs_zamo_horizon_pinchoff,
    verify_reissner_nordstrom_extremal_and_critical_charge,
    verify_tvor_bz_supertrace_and_spectral_moments,
)

pytestmark = pytest.mark.slow


def test_kerr_ergosphere_vs_zamo_horizon_pinchoff() -> None:
    res = verify_kerr_ergosphere_vs_zamo_horizon_pinchoff()
    assert res.sympy_static_ergo_R_residual == 0
    assert res.sympy_zamo_eq_ergo_N2_residual == 0
    assert res.sympy_zamo_eq_ergo_R_residual == 0
    assert res.sympy_zamo_extremal_eq_ergo_R_residual == 0
    assert abs(res.zamo_extremal_eq_ergo_R_numeric - (11.0 + 5.0 * math.sqrt(2.0)) / 71.0) < 1e-14
    assert res.sympy_zamo_horizon_R_residual == 0
    assert res.sympy_zamo_horizon_r_ratio_residual == 0
    assert abs(res.zamo_eq_core_peak_r_over_M[0.0] - 2.0 * (2.0 + math.sqrt(2.0))) < 1e-12
    assert 6.785 < res.zamo_eq_core_peak_r_over_M[1.0] < 6.787
    assert res.max_zamo_peak_equation_residual < 1e-12


def test_reissner_nordstrom_extremal_and_critical_charge() -> None:
    res = verify_reissner_nordstrom_extremal_and_critical_charge()
    assert res.sympy_horizon_R_residual == 0
    assert res.sympy_horizon_r_ratio_residual == 0
    assert res.sympy_surface_gravity_slope_residual == 0
    assert res.sympy_extremal_linear_slope_residual == 0
    assert res.sympy_extremal_quadratic_coeff_residual == 0
    assert res.sympy_peak_formula_residual == 0
    assert abs(res.extremal_r_peak_over_M_numeric - (2.0 + math.sqrt(2.0)) * (1.0 + math.sqrt(math.sqrt(2.0) / 2.0))) < 1e-12
    assert res.sympy_turnaround_radius_residual == 0
    assert res.sympy_turnaround_N2_residual == 0
    assert res.sympy_critical_charge_residual == 0
    assert res.sympy_critical_charge_cos_identity_residual == 0
    assert abs(res.critical_charge_numeric - math.sqrt(2.0 + math.sqrt(2.0))) < 1e-14


def test_cell_centered_fv_coframe_gravity_nogo() -> None:
    res = verify_cell_centered_fv_coframe_gravity_nogo()
    assert res.max_T_det_err_from_27_over_32 < 1e-14
    assert res.max_k0_constant_err < 1e-14
    assert res.max_linear_gradient_err < 1e-14
    assert abs(res.commutator_norm_k0 - 0.5) < 1e-12
    assert res.commutator_acoustic_norm_k01 > 1e-5
    assert abs(res.commutator_acoustic_scaling_exponent - 2.0) < 0.05
    for dname in ("[100]", "[110]", "[111]"):
        assert abs(res.fv_scalar_c2_by_dir[dname] - 1.0) < 1e-7
    assert res.max_fv_scalar_zeta4_err < 5e-5
    assert res.tegr_low_k_counts_by_dir == {
        "[100]": (2, 4),
        "[110]": (6, 8),
        "[111]": (14, 16),
    }


def test_tvor_bz_supertrace_and_spectral_moments() -> None:
    res = verify_tvor_bz_supertrace_and_spectral_moments()
    assert res.max_pointwise_str_err < 1e-12
    assert all(x > 0.0 for x in res.r3_bz_tadpoles)
    assert all(x > 0.0 for x in res.r2_bz_tadpoles)
    assert abs(res.r3_bz_str_inv) < 1e-12
    assert abs(res.r2_bz_str_inv) < 1e-12
    assert abs(res.generic_bz_str_inv) < 1e-12
    assert res.r3_first_moments_exact == (sp.Rational(15, 16), sp.Rational(335, 16), sp.Rational(56), sp.Rational(36))
    assert res.r2_first_moments_exact == (sp.Rational(11, 12), sp.Rational(227, 12), sp.Rational(54), sp.Rational(36))
    assert res.r3_second_moments_exact == (sp.Rational(489, 1024), sp.Rational(128443, 3072), sp.Rational(529, 3), sp.Rational(135))
    assert res.r2_second_moments_exact == (sp.Rational(29, 64), sp.Rational(2081, 64), sp.Rational(2673, 16), sp.Rational(135))
    assert res.max_moment_bz_err < 1e-11
    assert res.sympy_exact_moment_str_residuals == (0, 0, 0, 0)
