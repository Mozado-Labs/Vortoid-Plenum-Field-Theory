"""Tests for Pillar 67 (Milestone 25): Unsteady Multi-Cell 3D Navier-Stokes Vortex
Reconnection Selection of Bi_* & D3Q15 Coarse-Graining Bridge.
"""

from __future__ import annotations

import pytest

from pft5.unsteady_ns_reconnection_and_biot_selection import (
    verify_12cell_spectral_ns_vortex_reconnection_and_sheet_scaling,
    verify_d3q15_dual_lattice_boltzmann_and_beltrami_exactness,
    verify_dynamic_biot_selection_and_unsteady_strained_kport,
    verify_selected_biot_gravity_rg_robustness_and_scorecard,
)


def test_d3q15_dual_lattice_boltzmann_and_beltrami_exactness() -> None:
    res = verify_d3q15_dual_lattice_boltzmann_and_beltrami_exactness()
    assert abs(res.weight_ratio_hex_over_sq - 2.0) < 1e-14
    assert res.dual_ym_ratio_sq_over_hex == 3.0
    assert abs(res.c_s_sq - (2.0 / 3.0)) < 1e-14
    assert abs(res.naive_8face_t_xxxx_over_t_xxyy - 1.0) < 1e-14
    assert res.d3q15_zeroth_err < 1e-15
    assert res.d3q15_rank2_isotropy_err < 1e-15
    assert res.d3q15_rank4_isotropy_err < 1e-15
    assert res.reversible_involution_nu_tau_half == 0.0
    for tau in res.lb_tau_grid:
        assert abs(res.lb_decay_ratio_by_tau[tau] - 1.0) < 0.025
    assert res.lb_mesh_error_by_n[24] < res.lb_mesh_error_by_n[16] < res.lb_mesh_error_by_n[12]


@pytest.mark.slow
def test_12cell_spectral_ns_vortex_reconnection_and_sheet_scaling() -> None:
    res = verify_12cell_spectral_ns_vortex_reconnection_and_sheet_scaling()
    assert res.initial_bevel_normal_leak_max < 1e-13
    assert res.max_leray_div_rel_err < 1e-13
    assert res.inviscid_energy_rel_drift < 1e-5
    assert res.n24_to_n32_energy_rel_drift < 0.005
    assert max(res.enstrophy_amp_by_re.values()) > 1.15
    assert -0.65 < res.sheet_thinning_loglog_slope < -0.35


@pytest.mark.slow
def test_dynamic_biot_selection_and_unsteady_strained_kport() -> None:
    res = verify_dynamic_biot_selection_and_unsteady_strained_kport()
    assert -0.60 < res.bi_lam_slope < -0.40
    assert res.bi_lam_at_re_1e6 < 5.0e-3
    assert res.bi_sat_flux_bound < 0.25
    assert res.unstrained_reynolds_deviatoric_max < 1e-12
    assert res.kport_n24_to_n32_rel_drift < 0.01
    assert res.mu_eg_dyn_n32 > 0.0
    assert res.mu_t2g_dyn_n32 > 0.0
    lo_s, hi_s = res.static_crystal_bracket
    assert lo_s < res.eta_k_dyn_high_re < hi_s


@pytest.mark.slow
def test_selected_biot_gravity_rg_robustness_and_scorecard() -> None:
    res = verify_selected_biot_gravity_rg_robustness_and_scorecard()
    assert res.abs_err_nu_bi_rev < 5.0e-5
    assert res.abs_err_nu_bi_sat < 2.5e-3
    assert res.rel_pct_shift_bi_sat < 0.5 < res.rel_pct_deficit_rigid_bi200
    assert res.ppn_gamma == 1.0
    assert res.ppn_beta == 1.0
    assert res.nonlinear_stokes_phi_max_err < 1.0e-3
    assert max(res.dk_dyn_over_lpl, res.sakharov_dk_window[0]) < min(1.2173, res.sakharov_dk_window[1])
    assert res.alpha_em_inv_shift_span < 1.5
    assert res.f6_gates_passed == 6
    assert res.f5_gates_passed == 5
