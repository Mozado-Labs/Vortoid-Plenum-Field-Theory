"""Test suite 86: Cosmic Baryon-to-Photon Ratio (eta_B), Effective Neutrinos (N_eff),
& Primordial 6-Species BBN Abundances (Y_p, D/H) Audit (PaperII_EXP).
"""

from __future__ import annotations

import pytest

from pft5.baryogenesis_neff_and_bbn_abundances_audit import (
    verify_cmb_baryon_concordance_and_bbn_scorecard,
    verify_leptogenesis_sphaleron_and_quench_baryogenesis_audit,
    verify_neutrino_decoupling_neff_and_relic_non_contamination,
    verify_weak_freezeout_and_6species_bbn_network,
)

pytestmark = pytest.mark.slow


def test_leptogenesis_sphaleron_and_quench_baryogenesis_audit() -> None:
    res = verify_leptogenesis_sphaleron_and_quench_baryogenesis_audit()
    assert res.sympy_harvey_turner_sm_residual == 0
    assert res.sympy_harvey_turner_mssm_residual == 0
    assert res.sympy_casas_ibarra_orthog_residual == 0
    assert res.sympy_davidson_ibarra_asymp_residual == 0
    assert abs(res.c_sph_sm - 28.0 / 79.0) < 1.0e-14
    assert abs(res.c_sph_mssm - 8.0 / 23.0) < 1.0e-14
    assert res.crystallon_decay_into_mr_kinematically_open
    assert 0.5 < res.crystallon_kinematic_beta_nr < 0.7
    assert res.thermal_unsplit_z_init > 2000.0
    assert res.thermal_unsplit_eta10_ceiling < 1.0e-100
    assert res.thermal_boltzmann_rtol_drift < 1.0e-7
    assert res.bevel_hierarchy_eta10[7] < res.bevel_hierarchy_eta10[6] < 6.12 < res.bevel_hierarchy_eta10[5]
    assert 2.0e9 < res.exact_thermal_m1_star_gev < 1.0e10
    assert 1.0e-4 < res.nonthermal_crystallon_br_star < 1.0e-1
    assert res.chiral_quench_antimatter_excess_ratio > 10.0
    assert 1.0e-9 < res.chiral_quench_eta_quench_star < 1.0e-7


def test_neutrino_decoupling_neff_and_relic_non_contamination() -> None:
    res = verify_neutrino_decoupling_neff_and_relic_non_contamination()
    assert res.sympy_entropy_temperature_ratio_residual == 0
    assert res.sympy_neff_energy_ratio_residual == 0
    assert res.qed_quad_drift < 1.0e-10
    assert 0.005 < res.delta_neff_qed_plasma < 0.020
    assert 0.015 < res.delta_neff_incomplete_decoupling < 0.060
    assert res.neff_ode_rtol_drift < 1.0e-7
    assert res.t_nu_e_over_t_gam_final > res.t_nu_mu_over_t_gam_final > res.t_nu_over_t_gam_std
    assert 3.025 < res.neff_vpft_pred < 3.065
    assert abs(res.neff_sigma_vs_planck) < 0.5
    assert res.kr_bbn_delta_neff_ceiling < 1.0e-22
    assert res.heavy_susy_nr_bbn_delta_neff_ceiling < 1.0e-30
    assert res.four_form_bbn_delta_neff == 0.0
    assert res.excluded_light_taste_fermion_delta_neff > 0.34


def test_weak_freezeout_and_6species_bbn_network() -> None:
    res = verify_weak_freezeout_and_6species_bbn_network()
    assert res.weak_rate_quad_drift < 1.0e-12
    assert res.detailed_balance_max_err < 1.0e-13
    assert res.bbn_ode_rtol_drift < 1.0e-5
    assert res.max_baryon_number_nonconservation < 1.0e-12
    assert 0.239 < res.sm_ref_yp < 0.251
    assert 2.2e-5 < res.sm_ref_dh < 2.8e-5
    assert 0.5e-5 < res.sm_ref_he3_over_h < 2.0e-5
    assert 0.24 < res.vpft_mid_yp < 0.28
    assert 2.2e-5 < res.vpft_mid_dh < 3.0e-5
    assert res.yp_pdg_bracketed_by_vpft
    assert res.dh_pdg_bracketed_by_vpft
    assert 1.24 < res.bbn_implied_q_np_star_mev < 1.34
    assert res.bbn_q_np_narrowing_factor > 10.0
    assert res.sens_dln_yp_dln_qnp < -0.5
    assert res.sens_dln_yp_dln_taun > 0.5
    assert res.sens_dln_dh_dln_eta < -1.3
    assert res.pure_em_q_np_mev < -0.511
    assert res.pure_em_free_proton_fraction < 1.0e-3
    assert res.pure_em_dh_ratio > 10.0


def test_cmb_baryon_concordance_and_bbn_scorecard() -> None:
    res = verify_cmb_baryon_concordance_and_bbn_scorecard()
    assert abs(res.eta10_vpft_target - 6.12) < 1.0e-12
    assert 0.0220 < res.omega_b_h2_pred < 0.0227
    assert abs(res.omega_b_h2_sigma_vs_planck) < 0.35
    assert 0.55 < res.baryon_to_photon_drag_r_at_rec < 0.70
    assert res.low_eta10_dh > 1.0e-4
    assert res.low_eta10_omega_b_h2_sigma > 50.0
    assert res.high_eta10_dh < 1.0e-5
    assert res.high_eta10_omega_b_h2_sigma > 50.0
    assert res.scorecard_totals == (3, 3, 3, 4, 5, 1)
    assert res.b5_vpft_passes_g1_to_g5_only_g6_open
