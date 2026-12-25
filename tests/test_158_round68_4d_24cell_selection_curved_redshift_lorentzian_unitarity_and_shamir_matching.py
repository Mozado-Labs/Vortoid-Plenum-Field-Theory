"""Tests for Wave 8 Stage 1 / Round 68 (`L4.4.11` & `L5.2.14` `CERTIFIED_BU`,
narrowed `L4.4.0b_EFT` & updated `L4.4.9_OPEN_BOOST_CPS`, `NG-IV.123a/b/c`, Core Lean 4 §50).
"""
from __future__ import annotations

import pytest

from pft5.dag_round68_4d_24cell_selection_curved_redshift_lorentzian_unitarity_and_shamir_matching import (
    verify_round68_fast_smoke,
    verify_round68_l4411_and_l5214_closures,
)


def test_round68_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round68_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 52
    assert res.ordering_exact is True
    assert res.ratio_24cell == "64/141"
    assert res.ratio_a4 == "12/31"
    assert res.ratio_bcc3d == "16/45"
    assert res.ratio_prism == "192/805"
    assert res.ratio_z4 == "0"
    assert res.tr16_equal_222 is True
    assert res.sin2_tw_exact == "3/8"
    assert res.desert_ratio_sm == "218/115"
    assert res.desert_ratio_k_invariant is True
    assert res.phi_s9_branching_exact is True
    assert res.ml_first_zero == "pi/Omega_0"


@pytest.mark.slow
def test_round68_l4411_and_l5214_4d_24cell_selection_curved_redshift_lorentzian_unitarity_and_shamir_matching() -> None:
    res = verify_round68_l4411_and_l5214_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.123a", "NG-IV.123b", "NG-IV.123c")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_axiom_print_count >= 52

    # Pillar 1: 4D Alexander-McTague 64/141 selection + 12^4 dt-halving + 16^4 4D Swift-Hohenberg PDE
    assert res.p1_ratio_24cell == "64/141"
    assert 0.85 < res.p1_p_dt < 1.20
    assert res.p1_lyapunov_monotone is True
    assert res.p1_bragg_24cell_frac > 0.9999
    assert res.p1_n_active_24 >= 19

    # Pillar 2: Dimer-block OS dichotomy (NG-IV.123b), unimodular 2D_4^* c_tau=1, & Phi_S9_mirror convexity
    assert res.p2_os_sca_16nn_viol == 0
    assert res.p2_os_sca_24nn_min_eig <= -0.015
    assert res.p2_os_wil_24nn_min_eig <= -0.15
    assert res.p2_os_wil_16nn_r05_min_eig <= -0.20
    assert res.p2_os_sh4_24nn_min_eig <= -0.20
    assert abs(res.p2_ctau_2d4_l8_df) < 2.0e-10
    assert res.p2_ctau_2d4_l8_d2f > 7.5
    assert res.p2_d2f_plus_phi_s9 > res.p2_d2f_l4410_base + 3.0
    assert res.p2_compact_peierls_ze_zb_err < 1e-15

    # Pillar 3: Curved Schwarzschild redshift lapse rf* -> 1 & Euclidean-to-Lorentzian 1-tick unitarity
    assert res.p3_rf_err_l12 < 8.0e-3
    assert res.p3_rf_rich_err < 1.0e-3
    assert res.p3_delta_f_rigid_minus_rs_l12 > 0.020
    assert res.p3_p_conv_rf_8_to_12 > 1.80
    assert res.p3_dirac_rf1_parity_err < 1e-11
    assert res.p3_dirac_delta_f_abs > 1.0e-3
    assert res.p3_max_unitarity_err_shamir_48 < 1e-13
    assert res.p3_max_symplectic_err_em_gw < 1e-14
    assert res.p3_max_wick_pole_err < 1e-13
    for ax in ("100", "110", "111"):
        for p_val in res.p3_p_conv_by_axis[ax]:
            assert 1.95 < p_val < 2.05

    # Pillar 4: Native 2D_4^* pure-gauge DEC (NG-IV.123c(i)), exact L_s=12 Shamir MSbar matching, & branching
    assert res.p4_nilp_err < 1e-14
    assert res.p4_ze_zb_l1_err < 1e-13
    assert abs(res.p4_ir_res_ac4 - 1.0) < 1e-6
    assert res.p4_c_plaq_err < 1e-14
    assert 0.1945 < res.p4_i_tad_2d4_scalar < 0.1965
    assert 0.0915655 < res.p4_i_tad_2d4_ac4 < 0.1549334 < res.p4_i_tad_2d4_full12
    assert res.p4_ward_sh < 1e-13
    assert res.p4_ze_zb_sh < 1e-14
    assert res.p4_trace_12_vs_48_err < 1e-12
    assert -0.0042 < res.p4_p1_sh12_lin < -0.0031
    assert res.p4_p1_sh12_lin_quad_diff < 5.0e-4
    assert res.p4_phi_s9_branching_exact is True
