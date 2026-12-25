"""Tests for Module 28: Joint BAO + Pantheon SNe Ia + Planck CMB theta_* distance test."""

from pft5.void_cosmology_joint_distance_test import THETA_100_PLANCK, evaluate_joint_bao_sne_cmb_void_cosmology


def test_joint_bao_sne_cmb_void_cosmology_p2_closure():
    res = evaluate_joint_bao_sne_cmb_void_cosmology()
    assert res.eds_zero_lambda.chi2_total > 30000.0
    assert res.lcdm_baseline.chi2_total / res.lcdm_baseline.n_observables < 1.1
    assert res.vpft_braking_p2_free_wm.reduced_chi2 < 1.1
    assert abs(res.vpft_braking_p2_free_wm.theta_100 - THETA_100_PLANCK) < 5e-4
    assert res.max_sne_delta_mu_mag < 0.03


def test_fixed_omega_m_prior_stress_and_shifts():
    res = evaluate_joint_bao_sne_cmb_void_cosmology()
    assert res.vpft_braking_p2_fixed_wm.chi2_total > res.vpft_braking_p2_free_wm.chi2_total
    assert 0.01 < res.wm_fractional_shift_vs_planck < 0.15
    assert 0.005 < res.rd_fractional_shift_vs_planck < 0.05
