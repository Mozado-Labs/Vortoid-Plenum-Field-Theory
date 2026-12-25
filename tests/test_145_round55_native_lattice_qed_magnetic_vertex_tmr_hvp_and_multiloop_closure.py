"""Tests for Round 55 (Wave 4 Campaign #1 — L6.4.11 CERTIFIED_BU & L6.9.2_OPEN_2LOOP_QED
CONDITIONAL_EFT Graduation): Native 4D Twisted-Mass Lattice Schwinger Vertex (0 continuum
counterterms), 3-Volume 2-Loop Lattice Ward Identities (Planar + Crossed), Pure-BU
Cellular-Initialized 3x3 Machacek-Vaughn Pati-Salam RG & Dimensionless S^3 Rotor Decoupling,
and 3-Spacing Euclidean Lattice TMR HVP + Multi-Loop EFT Closure (NG-IV.110a/b/c, Lean 4 §37).
"""
from __future__ import annotations

import pytest

from pft5.dag_round55_native_lattice_qed_magnetic_vertex_tmr_hvp_and_multiloop_closure import (
    run_round55_fast_smoke,
    verify_l6411_and_l692_round55_closure,
)


def test_round55_fast_algebraic_and_lean4_smoke() -> None:
    res = run_round55_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 39
    assert res.sym_ok is True
    assert abs(res.ps_gf_b1_4 - (32.0 / 3.0)) < 1e-14
    assert abs(res.ps_gf_B2_12 - 4.5) < 1e-14
    assert abs(res.ps_gf_B2_21 - 22.5) < 1e-14


@pytest.mark.slow
def test_l6411_and_l692_native_lattice_qed_magnetic_vertex_tmr_hvp_and_multiloop_closures() -> None:
    res = verify_l6411_and_l692_round55_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.110a", "NG-IV.110b", "NG-IV.110c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sym_ok is True

    # Pillar 1: Native 4D Twisted-Mass Lattice Schwinger Vertex (0 continuum counterterms) vs NG-IV.110a
    assert res.p1_passed is True
    assert abs(res.cont_f2_08 - 0.5) < 5e-4
    assert res.tm_quad_drift_16 < 3e-3
    assert res.tm_quad_drift_08 < 3e-3
    assert res.p_tm_2 > 1.70
    assert res.tm_sym_extrap_err < 3e-3
    assert res.wilson_err_ratio_08 > 35.0
    assert res.wil_lin_extrap_err > 0.25

    # Pillar 2: 3-Volume 2-Loop Lattice Ward (Planar L=4,6,8 + Crossed L=3,4,5) & 3-Grid C_2^VP
    assert res.p2_passed is True
    assert res.max_rain_ward_L468 < 1e-12
    assert res.max_cross_ward_L345 < 1e-10
    assert res.c2_vp_err_48 < 1e-7
    assert res.c2_vp_drift_36_48 < 1e-7

    # Pillar 3: Pure-BU Cellular-Initialized 3x3 Machacek-Vaughn Pati-Salam RG & Dimensionless S^3 Rotor
    assert res.p3_passed is True
    assert 0.0 < res.uv_gf_alpha4 < res.alpha_uv_cellular
    assert 0.0 < res.uv_gf_alpha2L < res.alpha_uv_cellular
    assert 0.0 < res.uv_h_alpha4 < res.alpha_uv_cellular
    assert res.p_rk4_uv > 3.90
    assert res.p_rk4_ir > 3.90
    assert res.offdiag_shift_ir > 1e-4
    assert 100.0 < res.t_abelian_blowup_2l < res.t_abelian_landau_1l
    assert res.rotor_spin12_leak < 1e-14
    assert res.rotor_p32_idem < 1e-13
    assert res.rotor_p32_tr_err < 1e-13
    assert res.rotor_quad_drift < 2e-5
    assert 2.75 < res.p_rotor_decouple_1 < 2.95
    assert 2.75 < res.p_rotor_decouple_2 < 2.95
    assert 2.90 < res.p_rotor_logstripped_1 < 3.05
    assert 2.90 < res.p_rotor_logstripped_2 < 3.05

    # Pillar 4: 3-Spacing Discrete Euclidean TMR Spectral Discretization vs NG-IV.110c & Multi-Loop EFT Synthesis
    assert res.p4_passed is True
    assert res.tmr_laplace_rel_err < 1e-10
    assert 1.85 < res.p_hvp_mu_2 < 2.15
    assert 1.85 < res.p_hvp_e_2 < 2.15
    assert res.a_mu_lat_extrap_rel_err < 2e-4
    assert res.a_e_lat_extrap_rel_err < 2e-4
    assert res.short_t_loss_frac > 0.50
    assert res.a_e_err_vs_fan2023 < 1e-12
    assert 1.0 < res.nu_lamb_err_kHz < 15.0
    assert 1e-36 < res.nu_core_shift_Hz < 1e-30
