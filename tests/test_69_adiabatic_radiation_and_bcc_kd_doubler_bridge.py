"""Tests for Pillar 69 (Milestone 27): Adiabatic Acceleration Radiation Suppression
and BCC Chiral-Walk vs. T_Vor 52 -> 8 Kahler-Dirac Doubler/Taste Bridge.
"""

from __future__ import annotations

import pytest

from pft5.adiabatic_radiation_and_bcc_kd_doubler_bridge import (
    verify_adiabatic_stern_gerlach_fast_gap_suppression,
    verify_bcc_bz_fermion_doubler_taxonomy_and_valley_suppression,
    verify_bcc_two_valley_to_tvor_kahler_dirac_bridge_and_scorecard,
    verify_subsonic_cherenkov_lock_and_soliton_form_factor,
)


def test_subsonic_cherenkov_lock_and_soliton_form_factor() -> None:
    res = verify_subsonic_cherenkov_lock_and_soliton_form_factor()
    assert max(res.subsonic_cherenkov_powers) < 1e-8
    assert res.subsonic_cherenkov_powers[0] == 0.0
    assert res.subsonic_cherenkov_powers[1] < 1e-14
    assert all(p > 0.0 for p in res.supersonic_cherenkov_powers)
    assert res.supersonic_max_rel_err < 1e-2
    assert abs(res.spectral_subsonic_energy_slope) < 1e-9
    assert res.spectral_supersonic_energy_slope > 1e-2
    assert res.monopole_moment_err < 1e-12
    assert res.sg_accel_m_per_s2 > 1e9
    assert res.sg_phonon_radiation_bound < 1e-50


@pytest.mark.slow
def test_adiabatic_stern_gerlach_fast_gap_suppression() -> None:
    res = verify_adiabatic_stern_gerlach_fast_gap_suppression()
    assert res.mid_transit_leakages[-1] < res.mid_transit_leakages[0]
    assert abs(res.leakage_loglog_slope + 2.0) < 0.08
    assert res.sech_residual_excitations[-1] / res.sech_residual_excitations[0] < 1e-4
    assert res.sech_log_slope < -10.0
    assert res.sech_log_r2 > 0.99
    assert res.c0_over_sech_ratio_max_tau > 1e3
    assert res.lab_sg_fast_leakage_bound < 1e-35
    assert res.collider_10tev_fast_leakage_bound < 1e-8


@pytest.mark.slow
def test_bcc_bz_fermion_doubler_taxonomy_and_valley_suppression() -> None:
    res = verify_bcc_bz_fermion_doubler_taxonomy_and_valley_suppression()
    assert res.n_bcc_weyl_nodes_total == 4
    assert res.n_onshell_zero_valleys == 2
    assert res.n_pi_floquet_valleys == 2
    assert res.reciprocal_translation_max_err < 1e-14
    assert res.valley_chiralities_gamma_pminus_h_pplus == (-1, 1, -1, 1)
    assert res.net_nielsen_ninomiya_chirality == 0
    assert res.sp_minus_conjugation_all_orders_err < 1e-14
    assert res.sp_minus_linear_dirac_o_k2_err < 3.0
    assert res.intervalley_gaussian_r2 > 0.999
    assert res.intervalley_suppression_r3p5 < 1e-8


@pytest.mark.slow
def test_bcc_two_valley_to_tvor_kahler_dirac_bridge_and_scorecard() -> None:
    res = verify_bcc_two_valley_to_tvor_kahler_dirac_bridge_and_scorecard()
    assert res.tvor_counts == (2, 14, 24, 12)
    assert res.tvor_gamma_zero_modes == 8
    assert abs(res.tvor_k0_optical_gap - (0.5 * 3.0**0.5)) < 1e-12
    assert res.tvor_min_boundary_gap > 0.35
    assert res.bridge_unitarity_err < 1e-14
    assert res.bridge_dirac_hamiltonian_rel_err < 1e-9
    assert res.bridge_su2_taste_comm_err < 1e-9
    assert res.uv_bcc_octupole_split_k01 > 1e-4
    assert res.uv_tvor_schur_quad_shift_k01 < 1e-2
    assert res.scorecard_totals == (0, 2, 3, 3, 2, 5)
    assert res.scorecard_matrix[-1] == (True, True, True, True, True, False)
