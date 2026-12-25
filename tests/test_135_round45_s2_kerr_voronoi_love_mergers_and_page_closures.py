"""Tests for Round 45: Campaign M1 — Promotion of `L7.3.6` (`CERTIFIED_BU`: `s = -2` Kerr
Sasaki-Nakamura Superradiance, Microscopic Voronoi Port+KMS Reflectivity, & Unitary Page
Evaporation), Graduation of `L7.3.9_OPEN_LOVE_3D`, `NG-IV.100a/b/c`, & Lean 4 §27.
"""
from __future__ import annotations

import pytest

from pft5.dag_round45_s2_kerr_voronoi_love_mergers_and_page_closures import (
    run_round45_fast_smoke,
    verify_l736_and_l739_s2_kerr_voronoi_love_mergers_and_page_closure,
)


def test_round45_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) smoke test certifying Lean 4 §27 & Pillar 1 SymPy SN/port identities."""
    res = run_round45_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 29
    assert res.p1_sym_ok is True
    assert res.a22_0_err < 1e-14


@pytest.mark.slow
def test_l736_and_l739_s2_kerr_voronoi_love_mergers_and_page_closures() -> None:
    """Full Round 45 verification promoting L7.3.6 (CERTIFIED_BU) and graduating L7.3.9_OPEN_LOVE_3D."""
    res = verify_l736_and_l739_s2_kerr_voronoi_love_mergers_and_page_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.100a", "NG-IV.100b", "NG-IV.100c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 29

    # Pillar 1: s = -2 Kerr Sasaki-Nakamura superradiance, Voronoi+KMS quenching, & NG-IV.100a
    assert res.p1_passed is True
    assert res.p1_sym_ok is True
    assert res.a22_0_err < 1e-14
    assert 3.80 < res.p_sn < 4.20
    assert res.flux_err_2400 < 1e-4
    assert res.gain_pct_095 > 15.0
    assert res.gain_pct_099 > 50.0
    assert res.gain_pct_0998 > 100.0
    assert res.weak_wall_s0_loop < 1.0
    assert res.weak_wall_s2_loop > 1.20
    assert res.max_kms_loop < 1.0
    assert res.max_vor_loop < 1.0
    assert res.qnm_im_ll_099 > 0.0
    assert res.qnm_im_vor_099 < 0.0
    assert res.min_vor_echo_amp > 0.01

    # Pillar 2: Exact 12-qubit unitary interior-to-echo Page evaporation vs. NG-IV.100b
    assert res.p2_passed is True
    assert res.gate_unit_err < 1e-14
    assert res.max_purity_err < 1e-13
    assert res.s_init < 1e-13
    assert res.s_page_mid > 0.75 * res.page_ceil
    assert res.s_page_peak <= res.page_ceil + 1e-12
    assert res.s_page_final < 1e-12
    assert res.s_hawking_final > 4.0

    # Pillar 3: Variable-c_s^2(n) Chiral-Pion + Sextic L_6 Nuclear EoS TOV/Love/I-Q vs. NG-IV.100c
    assert res.p3_passed is True
    assert res.p3_sym_ok is True
    assert 3.75 < res.p_m < 4.30
    assert 3.75 < res.p_r < 4.30
    assert 3.75 < res.p_lam < 4.30
    assert 0.0 < res.max_cs2 < 0.85
    assert res.m_max > 2.08
    assert res.c_max < 4.0 / 9.0
    assert 100.0 < res.lam_14 <= 580.0
    assert res.yy_i_err < 0.015
    assert res.yy_q_err < 0.025
    assert res.m_max_no_l6 < 1.0

    # Pillar 4: 3-Grid (3+1)D weak-field Newtonian-Poisson U(1) Q-ball merger surrogate & TT GW convergence
    assert res.p4_passed is True
    assert res.merger_d23 < res.merger_d12
    assert res.p_merger >= 1.80
    assert res.merger_max_hp > 1e-4
    assert res.merger_max_hx > 1e-3
    assert res.headon_max_hx < 1e-14
    assert res.merger_dQ < 1e-14
    assert res.merger_dE < 5e-4
    assert 0.5 < res.merger_N_min < 1.0
