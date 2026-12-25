"""Tests for Pillar 72 (Milestone 30): Koopman Fast-Cycle Ergodic Born Lifting,
Multi-Pair KR/Hopf Capacity, Discrete Invariant-Set (I_U) Cosmic-Bell Audit,
and Particle-Scale Vortoid Simulation Readiness Matrix.
"""

from __future__ import annotations

import math

import pytest

from pft5.koopman_born_lifting_and_cosmic_bell import (
    verify_bcc_winding_conservation_and_kr_capacity,
    verify_invariant_set_and_cosmic_bell_bounds,
    verify_koopman_fast_cycle_born_lifting,
    verify_particle_scale_simulation_readiness_and_qm_scorecard,
)


@pytest.mark.slow
def test_koopman_fast_cycle_born_lifting() -> None:
    res = verify_koopman_fast_cycle_born_lifting()
    assert res.perm_orthogonality_err == 0.0
    assert res.fine_shannon_entropy_drift < 1e-14
    assert res.cesaro_uniform_max_err < 1e-14
    assert res.sympy_lambert_born_residual_zero == 0
    assert all(res.coprime_single_orbit_flags)
    assert res.equal_l_orbit_counts == res.l_grid

    for err, bound in zip(res.lambert_born_max_errs, res.lambert_born_1_over_p_bounds):
        assert err <= bound + 1e-15
    assert res.lambert_born_loglog_slope_vs_l < -1.5
    assert res.electron_extrapolated_born_bound < 3.0e-23

    assert res.pointer_diagonal_max_err < 1e-14
    assert res.pointer_offdiag_factors[0] < 0.40
    assert res.pointer_offdiag_factors[-1] < 1e-10
    assert res.pointer_16mode_recurrence_ticks > 3.0e19
    assert res.independent_two_wing_max_chsh <= 2.0 + 1e-12


def test_bcc_winding_conservation_and_kr_capacity() -> None:
    res = verify_bcc_winding_conservation_and_kr_capacity()
    assert res.max_abs_divergence == 0
    assert res.obstacle_core_flux_leak == 0
    assert res.winding_drift_l1 == 0
    assert res.final_active_edges > res.init_active_edges

    assert res.t3_f2_linear_collisions == (0, 0, 0, 1, 3, 7)
    assert res.kr_pair_capacities == (1, 6, 15, 28, 66, 190)
    assert abs(abs(res.hopf_internal_link_num) - 1.0) < 1e-3
    assert res.hopf_net_t3_winding == (0, 0, 0)
    assert res.borromean_pairwise_lk_max < 1e-13
    assert res.borromean_milnor_mu123 == 1


@pytest.mark.slow
def test_invariant_set_and_cosmic_bell_bounds() -> None:
    res = verify_invariant_set_and_cosmic_bell_bounds()
    for err, bnd in zip(res.max_corr_errs_by_nont, res.analytic_pi_over_nont_bounds):
        assert err <= bnd + 1e-15
    assert res.worst_chsh_by_nont[-1] > 2.828
    assert res.min_nont_for_1e4_corr == 31416
    assert 14.5 < res.min_bits_for_1e4_corr < 15.5
    assert res.electron_iu_bits > 74.5
    assert res.electron_angle_quantum_rad < 1e-22

    assert res.hall_max_i_abs_err < 1e-6
    assert res.hall_max_m_abs_err < 1e-4
    assert abs(res.hall_m_min_analytic[2] - 0.27614237) < 1e-6
    assert abs(res.hall_i_min_bits_analytic[2] - 0.04627385) < 1e-6
    assert abs(res.hall_maximal_cheat_i_bits - math.log2(4.0 / 3.0)) < 1e-12

    assert 13.5 < res.cosmic_t_age_gyr < 14.0
    assert 7.5 < res.cosmic_tlb_z1_gyr < 8.1
    assert 11.9 < res.cosmic_tlb_z2_gyr < 12.5
    assert 7.5 < res.cosmic_z_ov_84deg < 8.5
    assert res.cosmic_age_frac_84deg > 0.94
    assert res.cosmic_age_frac_180deg > 0.97
    assert 3.4 < res.cosmic_z_crit_antipodal_no_infl < 3.9
    assert res.tweak_b_conformal_expansion_log10 > 22.0


def test_particle_scale_simulation_readiness_and_qm_scorecard() -> None:
    res = verify_particle_scale_simulation_readiness_and_qm_scorecard()
    assert len(res.sim_layer_names) == 7
    assert res.n_solidified_cell_layers == 5
    assert res.n_topological_constraint_layers == 1
    assert res.n_open_tier3_layers == 1
    assert 70.0 < res.single_electron_ram_tb < 80.0
    assert 3.5e11 < res.ticks_per_compton_period < 4.2e11

    assert res.scorecard_totals == (1, 2, 2, 3, 5, 6)
    assert res.m5_gates_passed_or_bounded == 5
    assert res.m5_gate_statuses[-1].startswith("OPEN_FRONTIER")
