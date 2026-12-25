"""Tests for Pillar 127: Round 37 Axiom & No-Go Workaround Closures:
- Pillar A (`L8.1.6`, `NG-IV.90a/b`): Isorotating Q-Hopfion Cap-Unwinding Arrest, Coleman
  Q-Ball Stability, & Massless/Sub-Critical No-Gos;
- Pillar B (`L4.4.7`, `NG-IV.91`): Stroboscopic Breathing Tick Z_T + L_s=12 Intra-Cell
  Shamir DW-PV B_4 Speed Lock & Smooth Temporal Form-Factor Asymmetry No-Go;
- Pillar C (`L1.1.5`, `NG-IV.92`): Compressible hbar-TEGR Cellular Mach Lock, Zero-P_0
  Circulation-Korteweg Quintic d_K Uniqueness, & Incompressible Scale-Freeness No-Go;
backed by Lean 4 §19 (`workaround_qhopfion_shamir_b4_and_weber_dk_identities`).
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures import (
    run_round37_fast_smoke,
    verify_l115_compressible_mach_planck_weber_cavitation_dk_lock_closure,
    verify_l447_stroboscopic_breathing_tick_ls12_shamir_b4_speed_lock_closure,
    verify_l816_isorotating_qhopfion_cap_stabilization_closure,
)


def test_round37_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §19 and algebraic invariants."""
    res = run_round37_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert abs(res.ward_16_pi2 - 16.0 * math.pi**2) < 1e-12
    assert abs(res.shamir_os_floor - 0.10) < 1e-15
    assert 0.0 < res.mach_cport1_at_12413 < 0.1
    assert res.margin_kort_only > res.margin_circ_only > 2.27


@pytest.mark.slow
def test_l816_isorotating_qhopfion_cap_stabilization_closure() -> None:
    """Verify L8.1.6, NG-IV.90a/b, & Lean 4 §19: Q-Hopfion cap-unwinding arrest,
    3-grid Coleman Q-ball stability, high-Q equatorial lock, & 3-grid RK4 capture."""
    res = verify_l816_isorotating_qhopfion_cap_stabilization_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.90",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.all_sympy_zero is True
    assert res.ward_e2_err < 1e-11 and res.ward_e4_err < 1e-11 and res.ward_qh_err < 1e-10
    assert res.ng90b_omega_star > 1.5 and res.ng90b_E_tot > 180.0
    assert abs(res.Q_H_abs_160 - 1.0) < 1e-10
    assert res.drift_x_120_160 < 1e-6 and res.drift_a_120_160 < 1e-6 and res.drift_E_120_160 < 1e-8
    assert res.hess_min_160 > 190.0 and res.omega_star_160 < 3.5 and res.binding_margin_160 > 75.0
    assert res.eq_lock_dEdx_1 < 0.0 and res.eq_lock_omega < 3.5 and res.eq_lock_E_tot < 3.5 * 900.0
    assert 3.95 < res.p_rk4_cap < 4.05 and res.cons_dE_rk4 < 1e-10
    assert res.x_damp_err < 1e-8 and res.x_ng48_collapse < 1e-10


@pytest.mark.slow
def test_l447_stroboscopic_breathing_tick_ls12_shamir_b4_speed_lock_closure() -> None:
    """Verify L4.4.7, NG-IV.91, & Lean 4 §19: joint single-taste, global OS positivity,
    & L=4,6 1-loop QED photon/rainbow B_4 speed lock vs. smooth Gaussian filter no-go."""
    res = verify_l447_stroboscopic_breathing_tick_ls12_shamir_b4_speed_lock_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.91",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.n_light_modes == 4 and res.fifth_sv0 > 0.90
    assert res.m_res_Ls12 < 1e-11 and res.min_doubler_sv > 1.0
    assert res.os_violations_12cubed == 0 and abs(res.min_Bk_12cubed - 0.10) < 1e-12
    assert res.qed4_ward_err < 1e-14 and res.qed4_photon_speed_split < 1e-14
    assert res.qed6_ward_err < 1e-14 and res.qed6_photon_speed_split < 1e-14
    assert res.qed6_mass_err < res.qed4_mass_err
    assert res.qed4_aniso_speed_split > 8e-4
    assert res.rain4_fermion_speed_split < 1e-14
    assert res.ng91_quad_drift_48_72 < 1e-8 and res.ng91_smooth_filter_speed_split > 1e-4


@pytest.mark.slow
def test_l115_compressible_mach_planck_weber_cavitation_dk_lock_closure() -> None:
    """Verify L1.1.5, NG-IV.92, & Lean 4 §19: incompressible scale-freeness no-go,
    hbar-TEGR cellular Mach lock, zero-P_0 quintic uniqueness, & 4-window overlap."""
    res = verify_l115_compressible_mach_planck_weber_cavitation_dk_lock_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.92",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.all_sympy_ok is True
    assert res.rank_incomp == 2 and res.nullity_incomp == 0 and res.rank_aug_L == 3
    assert res.beta_kort > 0.0 and res.ma_cport1 < 0.1 and res.ma_cport_quarter < 0.25
    assert res.x_star < res.x_sonic_cport1
    assert res.margin_circ_only < res.spinodal_ratio < res.margin_kort_only
    assert res.we_l226 < 2.0 * math.pi and res.in_sakharov_window is True
    assert 3.95 < res.p_rk4_relax < 4.05
    assert res.y_comp_err < 1e-12 and res.y_dil_err < 1e-12
    assert res.max_p_grav_res < 1e-13 and res.max_dF_step <= 1e-15
