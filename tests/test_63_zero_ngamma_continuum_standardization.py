"""Pillar 63 (Milestone 21): Pytest verification suite for Zero-N_Gamma
Infinitely Divisible Continuum Fluid Standardization (N_Gamma === 1).
"""

from __future__ import annotations

import pytest

from pft5.zero_ngamma_continuum_standardization import (
    verify_head_to_head_ngamma_deprecation_scorecard,
    verify_unified_zero_ngamma_planck_baseline_and_rg_invariance,
    verify_zero_ngamma_continuum_parameter_reduction,
    verify_zero_ngamma_holography_kibble_zurek_and_liv_margins,
)


def test_zero_ngamma_continuum_parameter_reduction() -> None:
    res = verify_zero_ngamma_continuum_parameter_reduction()
    assert res.symbolic_continuum_log_det == -2
    assert res.symbolic_continuum_rank == 3
    assert res.symbolic_legacy_4param_rank == 3
    assert res.symbolic_legacy_4param_nullity == 1
    assert res.symbolic_lpl_over_dk_residual == 0
    assert res.symbolic_alpha0_inv_residual == 0
    assert res.symbolic_alpha3_inv_residual == 0
    assert res.symbolic_eta6_residual == 0
    assert res.symbolic_dimless_zero_grad_max_err == 0
    assert 8.0 < res.beltrami_p8_crest_factor < 12.0
    assert res.legacy_monolithic_heal_over_dk_ng1e6 > 2.0e5


@pytest.mark.slow
def test_unified_zero_ngamma_planck_baseline_and_rg_invariance() -> None:
    res = verify_unified_zero_ngamma_planck_baseline_and_rg_invariance()
    env_lo, env_hi = res.fluid_dk_full_envelope
    ov_lo, ov_hi = res.planck_overlap_window
    assert 0.70 < env_lo < 0.85
    assert 1.15 < env_hi < 1.25
    assert ov_lo < ov_hi
    assert 1.0 < res.matched_dirac_n12_pure3d_4port < res.matched_dirac_n12_horn_4port < 4.0
    assert res.legacy_ng1e6_sakharov_gind_overshoot_range[0] > 1.5e5
    assert res.alpha_em0_pure3d_span_across_stiffness < 1.50
    assert res.alpha_em0_homog_span_across_stiffness < 1.50
    assert 0.117 < res.alpha_s_mz_homog_range[0] <= res.alpha_s_mz_homog_range[1] < 0.126
    assert 0.01 < res.neutrino_scale_ev_at_voigt_4port[0] < res.neutrino_scale_ev_at_voigt_4port[1] < 0.10


@pytest.mark.slow
def test_zero_ngamma_holography_kibble_zurek_and_liv_margins() -> None:
    res = verify_zero_ngamma_holography_kibble_zurek_and_liv_margins()
    assert res.facet_entropy_formula_residual == 0
    assert 1.0 < res.facet_bits_zero_ngamma_range[0] < res.facet_bits_zero_ngamma_range[1] < 3.5
    assert res.facet_bits_ng1e6_range[0] > 1.0e6
    assert 4.0e-4 < res.xi_kelvin_coarsened_zero_ngamma_range_m[0] < res.xi_kelvin_coarsened_zero_ngamma_range_m[1] < 1.0e-3
    assert res.kz_holo_margin_decades > 8.0
    assert res.polycrystal_biref_100mev_max_rad < 1.0e-12
    assert res.monocrystal_1mev_zero_ngamma_range_rad[1] < 1.0e-7
    assert res.monocrystal_1mev_ng1e6_range_rad[0] > 0.02
    assert res.rayleigh_lscat_10tev_min_over_dhub > 1.0e20
    assert res.lhaaso_18tev_dk_margin_decades > 7.0


@pytest.mark.slow
def test_head_to_head_ngamma_deprecation_scorecard() -> None:
    res = verify_head_to_head_ngamma_deprecation_scorecard()
    assert res.zero_ngamma_gates_passed == 6
    assert res.legacy_ng1e6_gates_passed == 1
    assert res.soft_4susy_cps_zero_ngamma < 1.0e-32
    assert res.soft_4susy_cps_ng1e6 > 1.0e-28
    assert all(res.log10_advantage_zero_over_1e6[g] > 5.0 for g in res.gate_names)
