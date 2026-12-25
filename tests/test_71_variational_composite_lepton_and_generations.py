"""Tests for Pillar 71 (Milestone 29): Variational Composite Lepton Core Scale
(R/d_K ~ 4.5e3-6.6e3) & Topological Crossing-Multiplicity / Triaxial Z_3 Generations.
"""

from __future__ import annotations

import math

import pytest

from pft5.variational_composite_lepton_and_generations import (
    verify_coprime_beat_ew_strain_variational_equilibrium,
    verify_crossing_multiplicity_and_codimension_obstructions,
    verify_naive_coulomb_shear_collapse_and_weisskopf_shield,
    verify_triaxial_z3_circulant_koide_and_generation_scorecard,
)


def test_naive_coulomb_shear_collapse_and_weisskopf_shield() -> None:
    res = verify_naive_coulomb_shear_collapse_and_weisskopf_shield()
    assert abs(res.pdg_mu_over_e - 206.768283) < 1e-5
    assert abs(res.pdg_tau_over_e - 3477.22828) < 1e-4
    assert abs(res.pdg_koide_q - 2.0 / 3.0) < 1e-5

    for x_s, e_gev in zip(res.naive_x_star_by_stiffness, res.naive_e_min_gev_by_stiffness):
        assert 0.14 < x_s < 0.17
        assert e_gev > 1.0e17
    assert res.naive_e_at_r4522_gev > 1.0e13

    assert res.weisskopf_linear_cancellation_flag is True
    assert 0.02 < res.weisskopf_delta_m_over_m_at_4522 < 0.07
    assert 0.02 < res.weisskopf_delta_m_over_m_at_6600 < 0.07


@pytest.mark.slow
def test_coprime_beat_ew_strain_variational_equilibrium() -> None:
    res = verify_coprime_beat_ew_strain_variational_equilibrium()
    assert res.sympy_first_deriv_residual_zero == 0
    assert res.sympy_second_deriv_positive is True
    assert res.sympy_virial_ratio_residual_zero == 0
    assert res.sympy_c_eps_scaling_residual_zero == 0

    assert abs(res.virial_e_beat_fraction - 1.0 / 3.0) < 1e-14
    assert abs(res.virial_e_strain_fraction - 2.0 / 3.0) < 1e-14
    assert abs(res.virial_strain_over_beat_ratio - 2.0) < 1e-14

    for x_s, e_mev, c_ex, x_ex in zip(
        res.x_star_c1_by_stiffness,
        res.e_min_mev_c1_by_stiffness,
        res.c_eps_exact_me_by_stiffness,
        res.x_star_exact_me_by_stiffness,
    ):
        assert 5.5e3 < x_s < 6.2e3
        assert 0.40 < e_mev < 0.45
        assert 1.10 < c_ex < 1.25
        assert 5.3e3 < x_ex < 6.0e3

    assert res.r_meters_c1_ns_dyn < 1.0e-31
    assert res.baryon_to_lepton_radius_ratio > 1.0e15
    assert 2.5 < res.c_eps_for_milestone26_r4522 < 4.0
    assert min(res.scan_e_total_mev_ns_dyn) < 0.43


def test_crossing_multiplicity_and_codimension_obstructions() -> None:
    res = verify_crossing_multiplicity_and_codimension_obstructions()
    assert abs(res.n_m_fixed_l_required[1] - 206.768) < 0.01
    assert abs(res.n_m_fixed_l_required[2] - 3477.228) < 0.01
    assert res.n_m_relaxed_third_power_required[1] > 8.0e6
    assert res.n_m_relaxed_third_power_required[2] > 4.0e10

    assert res.df_values == (3, 2, 1)
    assert res.df_beat_exponents == (6, 4, 2)
    assert 5.7e3 < res.df_x_star_ns_dyn[0] < 5.9e3
    assert 4.5e4 < res.df_x_star_ns_dyn[1] < 5.0e4
    assert 3.9e6 < res.df_x_star_ns_dyn[2] < 4.3e6
    assert 0.41 < res.df_e_min_mev_ns_dyn[0] < 0.43
    assert 260.0 < res.df_e_min_mev_ns_dyn[1] < 280.0
    assert 2.3e8 < res.df_e_min_mev_ns_dyn[2] < 2.5e8
    assert res.df_fails_lepton_spectrum is True


def test_triaxial_z3_circulant_koide_and_generation_scorecard() -> None:
    res = verify_triaxial_z3_circulant_koide_and_generation_scorecard()
    assert abs(res.theta_0_rad - 2.0 / 9.0) < 1e-15
    assert abs(res.koide_q_exact - 2.0 / 3.0) < 1e-14
    assert res.koide_q_rel_err < 1.5e-5
    assert res.circulant_matrix_eig_max_err < 1e-13

    assert abs(res.predicted_masses_mev[0] - res.pdg_masses_mev[0]) < 1e-12
    assert res.mu_over_e_rel_err < 2.0e-5
    assert res.tau_over_e_rel_err < 1.0e-4

    assert 1.8e11 < res.coprime_l_by_generation[0] < 2.1e11
    assert 4.4e3 < res.coprime_r_over_dk_by_generation[0] < 4.6e3
    assert 1.7e3 < res.coprime_r_over_dk_by_generation[1] < 2.0e3
    assert 1.1e3 < res.coprime_r_over_dk_by_generation[2] < 1.3e3
    assert res.n_gates_passed_or_bounded == 5
    assert len(res.scorecard_gates) == 6
    assert res.scorecard_statuses[-1].startswith("OPEN_FRONTIER")
