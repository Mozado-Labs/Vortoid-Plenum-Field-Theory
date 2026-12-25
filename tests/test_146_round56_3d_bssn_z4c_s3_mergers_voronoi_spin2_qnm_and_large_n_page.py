"""Tests for Round 56 (Wave 4 Campaign #2 — L7.3.8 CERTIFIED_BU & L7.3.9_OPEN_LOVE_3D
CONDITIONAL_EFT Graduation, closing 100% of standalone Paper3):
True 12-Cell L1.1.3 <110> Voronoi Disphenoid 5x5 Spin-2 TT Impedance, 3-Grid Complex-omega
Kerr s = -2 QNM Stability, Arbitrary-N / N <= 256 (dim H_sub = 2^256 ~ 1.16e77,
dim H_tot = 2^512) Unitary Page Curve, and Full 22-Component Hyperbolic 3+1D BSSN/Z4c
Binary S^3 (N_S3, B = 1 + 1 = 2) Spatial-E_4 Skyrme Soliton-Star Merger (NG-IV.111a/b/c,
Lean 4 §38).
"""
from __future__ import annotations

import pytest

from pft5.dag_round56_3d_bssn_z4c_s3_mergers_voronoi_spin2_qnm_and_large_n_page import (
    run_round56_fast_smoke,
    verify_l738_and_l739_round56_closure,
)


def test_round56_fast_algebraic_and_lean4_smoke() -> None:
    res = run_round56_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 40
    assert res.sym_ok is True
    assert abs(res.disp_iso_eigenvalue - (4.0 / 3.0)) < 1e-14


@pytest.mark.slow
def test_l738_and_l739_3d_bssn_z4c_s3_mergers_voronoi_spin2_qnm_and_large_n_page_closures() -> None:
    res = verify_l738_and_l739_round56_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.111a", "NG-IV.111b", "NG-IV.111c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sym_ok is True

    # Pillar 1: True 12-Cell L1.1.3 <110> Voronoi Disphenoid 5x5 Spin-2 TT Impedance & Zero-Birefringence
    assert res.p1_passed is True
    assert abs(res.r_el_inviscid_l221 - (1.0 / 7.0)) < 1e-15
    assert res.r_110_long_biref_z > 0.24
    assert abs(res.r_long_only_E_z - 1.0) < 1e-15
    assert 0.05 < res.r_el_3d_disp < 0.12
    assert res.max_26dir_aniso < 1e-14
    assert res.max_26dir_biref < 1e-14
    assert res.max_3d_disp_loop_gain < 0.15
    assert res.max_long_only_loop_gain > 1.40

    # Pillar 2: 3-Grid Complex-omega Kerr s = -2 Sasaki-Nakamura QNMs vs NG-IV.111b
    assert res.p2_passed is True
    assert res.abel_liouville_err < 5e-4
    assert res.max_junit_err < 5e-3
    assert res.w_bomb_099_im > 3e-3
    assert res.res_bomb_099 < 1e-11
    assert 3.70 < res.p_qnm_bomb_099 < 4.30
    assert res.w_disp_099_im < -0.05
    assert res.res_disp_099 < 1e-9
    assert res.p_qnm_disp_099 > 3.30
    assert res.w_bomb_095_im > 1e-4
    assert res.w_disp_095_im < -0.02

    # Pillar 3: Large-N (N <= 256, dim H = 2^256 ~ 1.16e77) Unitary Page Curve vs NG-IV.111c
    assert res.p3_passed is True
    assert res.page_max_purity_err < 1e-13
    assert res.page_max_s_end < 1e-12
    assert res.page_err_256 < 5e-3
    assert res.page_err_256 < res.page_err_32
    assert res.s_hawking_256_overshoot > 177.0

    # Pillar 4: Full 21-Field 3+1D BSSN/Z4c + S^3 (N_S3, B = 2) Binary Merger vs NG-IV.111a
    assert res.p4_passed is True
    assert 3.80 < res.p_ricci_4th < 4.15
    assert res.ricci_err_32 < 2e-4
    assert res.merger_M0_l2_32 < 1e-8
    assert res.merger_H0_l2_32 < 1e-10
    assert res.merger_q_norm_err_32 < 1e-14
    assert 0.80 < res.merger_al_min_32 < 0.98
    assert abs(abs(res.merger_B_init_32) - 2.0) < 0.05
    assert abs(res.merger_B_end_32 - res.merger_B_init_32) < 0.06
    assert res.merger_max_hp22_32 > 1e-6
    assert res.merger_max_hx22_32 > 1e-7
    assert res.merger_headon_max_hx22 < 1e-10
    assert res.merger_d23 < res.merger_d12
    assert res.p_merger >= 1.90
    assert res.z4c_seeded_H_end < res.bssn_undamped_seeded_H_end
    assert res.z4c_seeded_Th_end < res.z4c_undamped_seeded_Th_end
    assert res.newt_cf_h22_max < 1e-15
