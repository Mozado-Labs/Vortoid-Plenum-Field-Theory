"""Tests for Round 59 (Wave 4 Campaign #5, Z2: `L4.1.4` `CERTIFIED_BU`,
`L4.1.0b_EFT` `OPEN (MATH)` Clay 3D Navier-Stokes global regularity postulate,
and `L4.1.9_OPEN_NS_COLLAR` `CONDITIONAL_EFT` graduation, closing 100% of `L4.1`
fluid-collar spine & completing Phase 4B, `NG-IV.114a/b/c`, Core Lean 4 §41).
"""
from __future__ import annotations

import pytest

from pft5.dag_round59_multielement_polyhedral_ale_freeslip_ns_fsi_corner_kato_and_t1_collar import (
    run_round59_fast_smoke,
    verify_l414_and_l419_round59_closure,
)


def test_round59_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) smoke test certifying Lean 4 §41 & exact SymPy polyhedral NS/ALE identities."""
    res = run_round59_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 43
    assert res.sym_ok is True
    assert abs(res.exp_convex_kelvin - 0.0) < 1e-15
    assert res.exp_reentrant < -1.5


@pytest.mark.slow
def test_l414_and_l419_multielement_polyhedral_ale_freeslip_ns_collar_closures() -> None:
    """Full Round 59 verification promoting L4.1.4 (CERTIFIED_BU) and graduating L4.1.9_OPEN_NS_COLLAR."""
    res = verify_l414_and_l419_round59_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.114a", "NG-IV.114b", "NG-IV.114c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 43
    assert res.sym_ok is True

    # Pillar 1: Multi-element h-refined (8, 64, 216) 3D Taylor-Hood disphenoid collar & strictly disjoint NG-IV.114a
    assert res.p1_passed is True
    assert res.p1_vol_err_max < 1e-13
    assert res.p1_disjoint_mask_overlap_max == 0.0
    assert res.p1_max_un < 1e-14
    assert res.p1_max_skew < 1e-12
    assert res.p1_work_frac_216el > 0.50
    assert 1.75 < res.p1_h_order_p < 4.50
    assert 0.80 < res.p1_re_order_fs < 1.15
    assert res.p1_ng114a_admit_choke_drop > 0.04
    assert res.p1_g_ns_over_fs_640 > 3.50
    assert res.p1_g_ns_floor_1280 > 0.09
    assert res.p1_g_fs_1280 < 0.025

    # Pillar 2: 2D polar vector-Helmholtz / Womersley dihedral wedge (same-Re=640 96^2 ratio) & zero-injection Neumann corner Laplace (NG-IV.114b)
    assert res.p2_passed is True
    assert 1.85 < res.p2_wedge_h_order_p < 2.35
    assert 1.75 < res.p2_wedge_h_order_ns < 2.35
    assert 1.40 < res.p2_laplace_h_order_p < 2.35
    assert 0.94 < res.p2_wedge_re_order_fs < 1.06
    assert 0.20 < res.p2_wedge_re_order_ns < 0.34
    assert res.p2_same_re640_ns_over_fs > 50.0
    assert res.p2_convex_corner_decay_ratio < 0.62
    assert res.p2_ng114b_reentrant_blowup_ratio > 1.70
    assert res.p2_convex_h2_ratio < 1.0
    assert res.p2_ng114b_reentrant_h2_blowup > 2.0

    # Pillar 3: Bounded 3D moving-wall polyhedral cell ALE free-slip NS FSI (covariant Hodge curl-curl)
    assert res.p3_passed is True
    assert res.p3_enstrophy_amp_24 > 1.35
    assert res.p3_max_div_24 < 1e-12
    assert res.p3_visc_e_err_24 < 1e-7
    assert res.p3_inviscid_e_err < 1e-9
    assert res.p3_spatial_order_p > 1.85
    assert res.p3_wall_d23 < res.p3_wall_d12
    assert 0.92 < res.p3_re_order_u < 1.08
    assert 0.90 < res.p3_re_order_wall < 1.10

    # Pillar 4: Simulated 2D NS Borda-Carnot NG-IV.114c & bounded polyhedral Filippov T1 swap
    assert res.p4_passed is True
    assert res.p4_bc_u_min_step_re80 < -0.06
    assert res.p4_bc_loss_step_re80 > 0.25
    assert res.p4_bc_u_min_conf_re80 > 0.45
    assert res.p4_bc_loss_conf_re80 < 1e-12
    assert 1.10 < res.p4_bc_h_order_p < 2.20
    assert res.p4_t1_crossings_24 >= 1
    assert res.p4_t1_visc_e_err_24 < 1e-6
    assert res.p4_t1_spatial_order_p > 1.85
    assert 0.92 < res.p4_t1_re_order_p < 1.08
    assert res.p4_t1_inviscid_e_err < 1e-8
    assert res.p4_t1_filippov_gain > 100.0
