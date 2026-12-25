"""Tests for Phase 4: Quantitative VPFT-native horizon mechanisms & cumulative-pitch baryogenesis."""

from __future__ import annotations

import sympy as sp

from pft5.horizon_mechanisms import (
    analyze_cumulative_pitch_and_overrotation_baryogenesis,
    evaluate_inhomogeneous_timescape_vs_braking,
    prove_nonsingular_stiff_bounce,
    prove_shared_su2_singlet_correlations,
    quantify_dark_matter_optical_and_hopfion_channels,
)


def test_cumulative_pitch_and_overrotation_baryogenesis() -> None:
    res = analyze_cumulative_pitch_and_overrotation_baryogenesis()
    ell_d, c_p = sp.symbols("ell_d c_p", positive=True)
    n4 = sp.Symbol("n4", real=True)

    assert res.det_W_plus_sign_positive is True
    assert res.det_W_minus_sign_negative is True
    assert sp.simplify(res.bps_overrotation_excess_sym - 8 * sp.pi**2 * c_p**2 * ell_d) == 0
    assert res.relaxed_min_energy_q_minus_one > 10.0 * res.bps_energy_q_plus_one
    assert res.antimatter_overrotation_energy_ratio > 10.0

    # Non-opposite scalar pitch trace across +N and -N
    assert sp.simplify(res.scalar_trace_K_sym - (1 + n4) * (2 + n4)) == 0
    assert res.scalar_trace_diff_pm == 0
    assert sp.simplify(res.knot_cumulative_pitch_sym - 4 * sp.pi**2 * ell_d**2) == 0
    assert res.void_energy_scales_inverse_volume is True
    assert res.void_compensation_energy_large_box < res.relaxed_min_energy_q_minus_one


def test_inhomogeneous_timescape_vs_harmonic_braking() -> None:
    res = evaluate_inhomogeneous_timescape_vs_braking()
    assert res.n_data_points == 8
    assert res.eds_zero_lambda_chi2_over_n > 20.0
    assert res.naive_potential_variance_braking < 1e-9
    assert res.ring_void_clock_chi2_over_n < 1.5
    assert res.domain_braking_chi2_over_n < 1.5


def test_nonsingular_stiff_bounce() -> None:
    res = prove_nonsingular_stiff_bounce()
    assert res.bounce_hdot_residual_sym == 0
    assert res.bounce_hdot_positive is True
    assert res.a_min >= 0.999999
    assert res.a_ddot_at_bounce > 0.0
    assert res.max_curvature_at_bounce > 0.0
    assert res.is_time_symmetric is True
    assert res.shear_to_stiff_ratio_constant is True


def test_dark_matter_optical_and_hopfion_channels() -> None:
    res = quantify_dark_matter_optical_and_hopfion_channels()
    assert res.certified_optical_gap > 0.60
    assert res.m_opt_raw_gev > 1.8e11
    assert res.m_opt_hodge_gev > 1.5e11
    assert res.neutral_hopfion_charge == 0
    assert res.neutral_hopfion_eta_em == 0
    assert res.neutral_hopfion_rn_charge_term == 0
    assert res.neutral_hopfion_gravitates is True


def test_shared_su2_singlet_correlations() -> None:
    res = prove_shared_su2_singlet_correlations()
    ta, pa, tb, pb = sp.symbols("theta_a phi_a theta_b phi_b", real=True)
    expected_corr = -(sp.sin(ta) * sp.sin(tb) * sp.cos(pa - pb) + sp.cos(ta) * sp.cos(tb))
    assert sp.simplify(res.singlet_correlation_sym - expected_corr) == 0
    assert sp.simplify(res.chsh_value_sym - 2 * sp.sqrt(2)) == 0
    assert res.chsh_exceeds_bell_bound is True
    assert res.marginal_a_plus_sym == sp.Rational(1, 2)
    assert res.marginal_a_minus_sym == sp.Rational(1, 2)
    assert res.no_signaling_exact is True
