"""Tests for Pillar 75 (Milestone 33): Full-BZ D_4 Site-OS Reflection Positivity,
Real-Time Minkowski No-Go vs Bounded Pachner Foam, T_Vor Dim-5 Shield & STr=0
Aether Cancellation, and Dynamical SU(4) M_SUSY Transmutation Audit.
"""

from __future__ import annotations

import pytest

from pft5.os_positivity_lorentzian_foam_and_msusy_audit import (
    verify_d4_site_vs_link_os_positivity_and_bz_double_cover,
    verify_dynamical_msusy_transmutation_and_l449_scorecard,
    verify_realtime_minkowski_d4_nogo_vs_bounded_pachner_foam,
    verify_tvor_cpt_dim5_shield_and_str_aether_cancellation,
)


def test_d4_site_vs_link_os_positivity_and_bz_double_cover() -> None:
    res = verify_d4_site_vs_link_os_positivity_and_bz_double_cover()
    assert res.d4_root_count == 24
    assert res.g_star_d4_phase_err < 1e-15
    assert res.d4_k2_double_cover_shift_err < 1e-14
    assert res.d4_bz_volume_over_pi4 == 8.0
    assert res.link_reflection_off_lattice_count == 24
    assert res.site_reflection_on_lattice_count == 24

    assert res.sympy_contour_integral_err == 0.0
    assert res.quadrature_propagator_err_pi_pi_0 < 1e-13
    assert res.quadrature_propagator_err_pi_pi_pi < 1e-13

    assert res.link_os_min_eig_bz < -0.10
    assert res.link_os_neg_k_frac > 0.30
    assert res.site_os_min_eig_bz >= -1e-13
    assert res.site_os_min_trace_bz > 0.10

    assert res.diagonal_1111_a3_rank2_err < 1e-14
    assert res.diagonal_1111_alpha_minus_abs_beta_min > 0.01
    assert res.diagonal_1111_site_os_min_eig >= -1e-13
    assert 0.0 < res.two_step_transfer_max_eig < 1.0
    assert res.two_step_energy_real_min > 0.05


def test_realtime_minkowski_d4_nogo_vs_bounded_pachner_foam() -> None:
    res = verify_realtime_minkowski_d4_nogo_vs_bounded_pachner_foam()
    assert abs(res.minkowski_w_sp_over_w_null + 2.0) < 1e-14
    assert abs(res.minkowski_t0000 + 12.0) < 1e-12
    assert abs(res.minkowski_t1111 - 12.0) < 1e-12
    assert abs(res.minkowski_rank4_boost_defect - 24.0) < 1e-12
    assert res.wick_rank4_err < 1e-14
    assert res.f4_nonneg_minkowski_rank2_residual >= 11.9

    assert res.kuhn_max_vertex_simplices == (120, 120, 120, 120)
    assert abs(res.kuhn_valence_loglog_slope) < 1e-13
    assert res.poisson_sprinkling_loglog_slope == 2.0

    assert res.n_foam_realizations == 16
    assert res.foam_max_ecr_boost_err < 1e-13
    assert res.foam_max_dirac_boost_err < 1e-13
    assert res.foam_max_total_boost_err < 1e-13


@pytest.mark.slow
def test_tvor_cpt_dim5_shield_and_str_aether_cancellation() -> None:
    res = verify_tvor_cpt_dim5_shield_and_str_aether_cancellation()
    assert res.dim5_violation_ratio_vs_1e22 > 1.0e3
    assert res.dim6_shielded_cps < 1.0e-30
    assert abs(res.tvor_chirality_sum) < 1e-14
    assert res.tvor_dipole_norm < 1e-14
    assert res.tvor_chiral_octupole_norm < 1e-14
    assert res.oh_rank3_parity_odd_nullity < 1e-15

    assert res.unbroken_susy_d2_max < 1e-8
    assert 1.90 < res.str_nonzero_loglog_slope < 2.10
    assert 3.85 < res.str_zero_loglog_slope < 4.15
    assert res.str_zero_d2_values[0] < 0.01 * res.str_nonzero_d2_values[0]
    assert res.radiative_aether_log_shift_at_ms_star < 1.0e-29


@pytest.mark.slow
def test_dynamical_msusy_transmutation_and_l449_scorecard() -> None:
    res = verify_dynamical_msusy_transmutation_and_l449_scorecard()
    assert res.m_soft_2loop_ck1_gev_by_nh[3] < 1.0
    assert res.m_soft_2loop_ck1_gev_by_nh[5] > 1.0e7
    assert res.su4_jump_ratio_3_to_4 > 1.0e4
    assert res.su4_jump_ratio_4_to_5 > 1.0e3
    assert 1.0e13 < res.lambda_sym_1loop_by_nh[4] < 2.5e13
    assert 3.0e13 < res.lambda_sym_2loop_by_nh[4] < 5.0e13
    assert 0.25 < res.c_kappa_star_pure3d_2loop < 0.55
    assert 0.25 < res.c_kappa_star_homog_belt_2loop < 0.65
    assert 1.0e6 < res.gmsb_str0_lambda_dsb_gev < 3.0e6
    assert 4.0 < res.gmsb_str0_b_eff_req < 7.0

    assert res.architecture_totals == (1, 1, 2, 3, 5, 6)
    assert res.b5_gates_passed_or_bounded == 5
    assert res.b5_gate_statuses[-1].startswith("OPEN_FRONTIER")
