"""Tests for Milestone 49 / Pillar 90: Galactic a_0, Inflationary A_s, and DM Relic Omega_c h^2."""

from pft5.galactic_a0_inflation_as_and_dark_matter_audit import (
    AS_PLANCK,
    OMEGA_C_H2_PLANCK,
    SPARC_G_DAGGER_MS2,
    SPARC_OBS_SCATTER_DEX,
    verify_dark_matter_relic_hopfion_and_wimpzilla_budget,
    verify_dark_sector_scorecard,
    verify_galactic_a0_4form_horizon_and_sparc_rar,
    verify_tweak_b_inflation_as_normalization_and_scale_audit,
)


def test_galactic_a0_4form_horizon_and_sparc_rar() -> None:
    res = verify_galactic_a0_4form_horizon_and_sparc_rar()
    assert res.btfr_exponent_residual == 0
    assert res.deep_mond_rar_ratio_residual == 0
    assert 0.8e-10 < res.a0_hds_2pi_ms2 < 1.0e-10
    assert 1.0e-10 < res.a0_h0_2pi_ms2 < 1.15e-10
    assert 1.05e-10 < res.a0_h0_6_verlinde_ms2 < 1.15e-10
    assert res.a0_sqrt_lambda_bracket_ms2[0] < SPARC_G_DAGGER_MS2 < res.a0_sqrt_lambda_bracket_ms2[1]
    assert res.sparc_rms_dex_sqrt_lambda_2pi < 0.05 < SPARC_OBS_SCATTER_DEX
    assert res.planck_lattice_accel_ms2 > 1.0e50
    assert res.kz_grain_accel_ms2 > 1.0e19
    assert res.high_g_solar_system_deviation < 1.0e-13


def test_tweak_b_inflation_as_normalization_and_scale_audit() -> None:
    res = verify_tweak_b_inflation_as_normalization_and_scale_audit()
    assert res.as_identity_residual == 0
    assert 50.5 < res.n_star_sc < 52.0
    assert 0.960 < res.ns_sc < 0.966
    assert 0.0035 < res.r_sc < 0.0045
    assert 7.5e15 < res.lambda0_req_fourth_root_gev < 8.6e15
    assert 2.8e13 < res.m_phi_req_gev < 3.5e13
    assert res.sakharov_1loop_as_overshoot > 1.0e9
    assert res.as_from_pi_mr_range[0] < AS_PLANCK < res.as_from_pi_mr_range[1]
    assert 0.5 < res.as_from_lambda_sym2 / AS_PLANCK < 2.0


def test_dark_matter_relic_hopfion_and_wimpzilla_budget() -> None:
    res = verify_dark_matter_relic_hopfion_and_wimpzilla_budget()
    assert res.equatorial_b0_residual == 0
    assert res.equatorial_e2_residual == 0
    assert res.equatorial_e4_residual == 0
    assert res.planck_optical_gap_gev > 5.0e18
    assert res.planck_optical_overclosure_safe
    assert 1.5 < res.hopfion_bs_mass_gev < 2.6
    assert 1.8 < res.hopfion_asymmetric_ratio_for_dm < 3.5
    assert res.bogoliubov_unitarity_err < 1.0e-7
    assert res.bogoliubov_om_h2_scan[0] > res.bogoliubov_om_h2_scan[-1]
    assert 2.0e13 < res.bogoliubov_exact_match_mx_gev < 9.0e13
    assert 900.0 < res.nmssm_wimp_mass_gev < 1300.0
    assert abs(res.nmssm_wimp_om_h2 - OMEGA_C_H2_PLANCK) < 1.0e-3


def test_dark_sector_and_early_universe_scorecard() -> None:
    res = verify_dark_sector_scorecard()
    assert res.g5_vpft_score == 5
    assert res.gate_scores["G5_VPFT_Horizon_SUSY_Relic_Unified"] == 5
    assert res.gate_scores["G1_Pure_LambdaCDM_Particle_DM"] < res.g5_vpft_score
    assert res.gate_scores["G2_Classical_MOND_TeVeS"] < res.g5_vpft_score
    assert res.gate_scores["G3_VPFT_Local_Grain_Accel"] < res.g5_vpft_score
    assert res.gate_scores["G4_VPFT_Naive_1Loop_R2_WIMPzilla"] < res.g5_vpft_score
    assert len(res.tier3_open_gaps) == 3
