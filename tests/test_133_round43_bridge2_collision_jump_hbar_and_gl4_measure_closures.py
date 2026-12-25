"""Tests for Pillar 133: Round 43 Decisive Bridge 2 (Walls 1 & 2) Test, Ab Initio
Dimensionless Action Quantum Lock, & Convergent Non-Compact GL(4,R)/SO(1,3)
Picard-Lefschetz Simplicial Measure (`L6.2.23`, `NG-IV.98a/b/c`, Lean 4 §25).
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round43_bridge2_collision_jump_hbar_and_gl4_measure_closures import (
    run_round43_fast_smoke,
    verify_l6223_bridge2_collision_jump_hbar_and_gl4_measure_closure,
)


def test_round43_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §25, eta_hbar_circ, & rank bounds."""
    res = run_round43_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert abs(res.eta_hbar_circ - 8.0 / (3.0 * math.pi)) < 1e-14
    assert res.pair_3_4 == 48 < res.tens_3_4 == 64
    assert res.pair_6_2 == 60 < res.tens_6_2 == 64
    assert res.rect_err == 0.0


@pytest.mark.slow
def test_l6223_bridge2_collision_jump_hbar_and_gl4_measure_closure() -> None:
    """Verify L6.2.23, NG-IV.98a/b/c, & Lean 4 §25 across all 4 pillars."""
    res = verify_l6223_bridge2_collision_jump_hbar_and_gl4_measure_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.98",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    # Pillar 1: Ab initio dimensionless action quantum lock
    assert res.p1_sym_ok is True
    assert abs(res.eta_hbar_circ - 8.0 / (3.0 * math.pi)) < 1e-14
    assert 0.095 < res.eta_hbar_rel_homog < 0.105
    assert 0.085 < res.eta_hbar_rel_fsi < 0.095
    assert res.ma_homog < 0.15 and res.ma_fsi < 0.15
    assert 4.5 < res.g_dimless < 5.5
    # Pillar 2: Non-compact GL(4,R)/SO+(1,3) Picard-Lefschetz + hard-core measure & NG-IV.98a
    assert res.p2_sym_ok is True
    assert res.boost_vol_at_8 > 1e6 and res.euclid_ghp_div > 1e14
    assert res.max_boost_recon_err < 1e-12 and res.max_lorentz_orth_err < 1e-12
    assert res.min_fp_abs_det > 1.0
    assert res.fresnel_err < 1e-11 and res.tau_inv_1d < 1e-10 and res.p_pl_1d > 3.5
    assert res.d2_64_96 < res.d2_48_64 and res.d2_64_96 < 1e-4 and res.tau_inv_2d < 1e-7
    assert 0.40 < res.v_hc < 0.43 and res.hc_drift < 1e-6 and res.hc_tau_inv < 1e-7
    assert res.deg_div_val > 4e5
    # Pillar 3: Bridge 2 Wall 1 M_8(C) Spinar collision & NG-IV.98b
    assert res.p3_sym_ok is True
    assert 3.95 < res.p_hoppe_m8 < 4.05 and res.dE_m8 < 1e-11 and res.dC_m8 < 1e-11
    assert res.off_norm_fin > 2.0 * res.off_norm_init and res.sv_ab_min > 0.03
    assert 3.98 < res.E_ad_ratio < 4.02 and res.J_ad_err < 5e-3
    assert abs(res.fine_lp_ceiling - 2.0) < 1e-12
    assert res.chsh_passive <= 2.000001 and res.sig_passive < 1e-15 and res.sig_active > 0.05
    # Pillar 4: Bridge 2 Wall 2 coarse-grained Pi_dot vs Route M2-C Bell-Bohm jump & NG-IV.98c
    assert res.p4_sym_ok is True
    assert res.w_pos_from_neg_cl > 0.02 and res.w_neg_from_pos_cl > 0.02
    assert res.bidir_prod_cl > 1e-3 and res.p_mid_cl > 0.03
    assert 3.95 < res.p_bell_rk4 < 4.05
    assert res.kl_init > 0.10 and res.kl_fin < 1e-11 and res.kl_viols == 0
    assert res.max_bidir_bell == 0.0 and res.norm_P_err < 1e-13
    assert abs(res.nodal_pole_ratio - 100.0) < 1e-12
    assert res.chsh_bell_err < 1e-12 and res.max_sig_bell < 1e-14
