"""Tests for Round 46: Campaign M4 — Promotion of `L6.4.9` (`CERTIFIED_BU`: 3-Grid
`L=4,6,8` 2-Loop Lattice QED Ward/`B_4` Lock, Continuum `a -> 0` Frezzotti-Rossi
Twisted-Mass Lattice QED, 4-Loop Pati-Salam UV Landau-Pole Shield, & 3-Grid `J=3/2`
Skyrme-Rotor Delta-Polarizability Loop Decoupling), Graduation of `L6.9.2_OPEN_2LOOP_QED`,
`NG-IV.101a/b/c`, & Lean 4 §28.
"""
from __future__ import annotations

import pytest

from pft5.dag_round46_continuum_lattice_qed_landau_shield_and_skyrme_hvp_hlbl import (
    run_round46_fast_smoke,
    verify_l649_and_l692_continuum_lattice_qed_and_skyrme_hvp_hlbl_closure,
)


def test_round46_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) smoke test certifying Lean 4 §28 & SymPy twisted-mass/Laporta/KH/KSRF identities."""
    res = run_round46_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 30
    assert res.sym_ok is True
    assert res.a1_6_err < 1e-13


@pytest.mark.slow
def test_l649_and_l692_continuum_lattice_qed_and_skyrme_hvp_hlbl_closures() -> None:
    """Full Round 46 verification promoting L6.4.9 (CERTIFIED_BU) and graduating L6.9.2_OPEN_2LOOP_QED."""
    res = verify_l649_and_l692_continuum_lattice_qed_and_skyrme_hvp_hlbl_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.101a", "NG-IV.101b", "NG-IV.101c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 30
    assert res.sym_ok is True
    assert res.a1_6_err < 1e-13

    # Pillar 1: 3-Grid L=4,6,8 2-loop Ward/B_4 lock + continuum twisted-mass lattice QED vs Wilson
    assert res.p1_passed is True
    assert res.max_ward2_L468 < 1e-15
    assert res.max_b4_lock_L468 < 1e-15
    assert res.ward2_L8 < 1e-15
    assert res.b4_lock_L8 < 1e-15
    assert res.tm_ueh_err_04 < 1e-5
    assert res.p_tm_ueh_2 > 1.35
    assert 0.75 < res.p_wil_ueh_2 < 1.05
    assert res.wilson_ratio_ueh > 15.0
    assert res.tm_c2_err_04 < 1e-4
    assert res.p_tm_c2_2 > 1.20
    assert 0.75 < res.p_wil_c2_2 < 1.05
    assert res.wilson_ratio_c2 > 14.0
    assert res.ueh_sym_extrap_err < 5e-6
    assert res.c2_sym_extrap_err < 5e-5

    # Pillar 2: 4-Loop QED + asymptotically free 3-gen Pati-Salam UV shield vs NG-IV.101a
    assert res.p2_passed is True
    assert 79.0 < res.t_landau_1l < 82.0
    assert 0.0 < res.t_blowup_2l < res.t_landau_1l
    assert 3.85 < res.p_ps_rk4 < 4.25
    assert 0.0 < res.alpha_em_uv < res.alpha_em_ps < 0.02
    assert res.max_ps_alpha < 0.05

    # Pillar 3: 3-Grid 4D Euclidean J=3/2 Skyrme-rotor Delta-polarizability loop vs NG-IV.101b
    assert res.p3_passed is True
    assert res.max_rs_spin12_leak < 1e-14
    assert res.delta_loop_drift_24_32 < 5e-5
    assert res.beta_M_fm3 > 0.0
    assert res.da_e_delta_loop < 1e-14
    assert res.dnu_2S_delta_kHz < 0.02
    assert res.bad_min_rs_8 > res.bad_min_rs_4 > res.bad_min_rs_2 > 0.0
    assert res.bad_min_rs_ratio_8_4 > 15.0

    # Pillar 4: 3-Grid Skyrme BVP + zero-meson-input N_c=3 KSRF HVP/HLbL (NG-IV.101c) + 4L a_e & 2L Lamb
    assert res.p4_passed is True
    assert 1.95 < res.p_skyrme_E < 2.05
    assert 1.95 < res.p_skyrme_r2 < 2.05
    assert abs(res.skyrme_B_480 - 1.0) < 1e-4
    assert 0.0 < res.f_skyrme_Mrho < 0.85
    assert 760.0 < res.M_rho_ksrf_MeV < 800.0
    assert 140.0 < res.G_rho_ksrf_MeV < 165.0
    assert res.hvp_mu_drift < 1e-10
    assert res.hvp_e_drift < 1e-10
    assert 1.35e-12 < res.a_e_hvp_216 < 1.85e-12
    assert 5.0e-8 < res.a_mu_hvp_216 < 6.2e-8
    assert res.hlbl_mu_drift < 1e-7
    assert res.hlbl_e_drift < 1e-4
    assert res.a_mu_hlbl_48 > 5.0e-10
    assert 6.0e-10 < res.a_mu_hlbl_skyrme_36 < 9.5e-10
    assert res.hlbl_mu_skyrme_drift < 1e-5
    assert res.a_e_hlbl_48 > 1e-14
    assert res.wzw_div_50 > res.wzw_div_10 > res.wzw_div_2 > 0.0
    assert res.wzw_div_ratio > 2.5
    assert res.a_e_err < 1.5e-12
    assert res.nu_lamb_err_MHz < 0.05
    assert res.nu_core_shift_Hz < 1e-28
