"""Tests for Pillar 73 (Milestone 31): Coupled Multi-Vortoid 5-Layer Cell-State Step
(3D Laguerre-D3Q15-Coframe-Automaton-DEC) & Expanded [0, 8 d_K)^3 / 96-Cell NS Audit.
"""

from __future__ import annotations

import pytest

from pft5.coupled_vortoid_step_and_96cell_ns import (
    verify_96cell_gravity_robustness_and_sim_scorecard,
    verify_96cell_vs_12cell_ns_and_kport_convergence,
    verify_coupled_5layer_vortoid_stepper,
    verify_strained_disphenoid_t1_and_laguerre_lock,
)


def test_coupled_5layer_vortoid_stepper() -> None:
    res = verify_coupled_5layer_vortoid_stepper()
    assert res.grid_side == 6
    assert res.n_steps == 16
    assert res.reversible_nu_tau_half == 0.0
    assert res.max_mass_rel_drift < 1e-14
    assert res.max_momentum_abs_drift < 1e-13
    assert res.max_proper_radius_constraint_err < 1e-15
    assert 0.9 < res.clock_min_n <= res.clock_max_n < 1.1
    assert res.max_spinor_norm_drift < 1e-13
    assert res.gauge_covariance_max_err < 1e-13
    assert res.homog_dispersion_max_err < 1e-13
    assert res.max_bianchi_err < 1e-14
    assert res.max_gauss_drift < 1e-14
    assert res.final_field_energy > 0.0


@pytest.mark.slow
def test_96cell_vs_12cell_ns_and_kport_convergence() -> None:
    res = verify_96cell_vs_12cell_ns_and_kport_convergence()
    assert res.tiling_energy_abs_diff < 1e-13
    assert res.tiling_enstrophy_abs_diff < 1e-13
    assert res.tiling_biot_abs_diff < 1e-13
    assert res.tiling_kport_rel_diff < 1e-12

    assert res.max_leray_div_rel_err < 1e-13
    for fl in res.flux_ratio_96cell_by_eps:
        assert fl < 0.21
    assert res.kport_96_vs_12_rel_drift < 0.01
    assert res.mu_eg_96cell > 0.0
    assert res.mu_t2g_96cell > 0.0
    assert 0.53059 < res.eta_k_dyn_96cell < 0.63310
    assert res.grid_n24_to_n32_energy_drift_96cell < 0.005


@pytest.mark.slow
def test_strained_disphenoid_t1_and_laguerre_lock() -> None:
    res = verify_strained_disphenoid_t1_and_laguerre_lock()
    assert res.sympy_vertex_split_residual_zero == 0
    assert 0.85 < res.sec_area_loglog_slope < 1.05
    assert res.solar_gamma_1e6_area_ratio_est < 2.0e-5
    assert res.vertex0_power_equalization_err < 1e-13
    assert res.two_vertex_weight_obstruction_max > 0.1
    assert res.lp_birth_threshold_max_err < 1e-4


def test_96cell_gravity_robustness_and_sim_scorecard() -> None:
    res = verify_96cell_gravity_robustness_and_sim_scorecard()
    assert abs(res.nu_96cell_est - 0.5) < 2.0e-4
    assert res.abs_delta_nu_96_12 < 1.0e-5
    assert res.ppn_gamma == 1.0 and res.ppn_beta == 1.0
    assert 0.74 < res.dk_dyn_96cell_over_lpl < 0.85
    assert res.scorecard_totals == (1, 2, 4, 3, 5, 6)
    assert res.s5_gates_passed_or_bounded == 5
    assert res.s5_gate_statuses[-1].startswith("OPEN_FRONTIER")
