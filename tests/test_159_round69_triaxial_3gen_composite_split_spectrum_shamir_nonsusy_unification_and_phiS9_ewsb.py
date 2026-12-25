"""Tests for Wave 8 Stage 2 / Round 69 (`L5.2.15` `CERTIFIED_BU` & Upgraded Non-SUSY
`L5.2.0b_EFT`, `IMP.EW_FLAVOR.*`, and `L5.2.9_OPEN_ALPHA_EM` `CONDITIONAL_EFT`,
`NG-IV.124a/b`, Core Lean 4 §51).
"""
from __future__ import annotations

import pytest

from pft5.dag_round69_triaxial_3gen_composite_split_spectrum_shamir_nonsusy_unification_and_phiS9_ewsb import (
    verify_round69_fast_smoke,
    verify_round69_l5215_and_nonsusy_l520b_l529_closures,
)


def test_round69_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round69_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 53
    assert res.proj_ok is True
    assert res.dim_ok is True
    assert res.betas_exact is True
    assert res.transmut_ok is True
    assert res.b1_ps_str == ["5/2", "17/6", "19/2"]
    assert res.b1_int_str == ["49/10", "13/6", "-3"]


@pytest.mark.slow
def test_round69_l5215_and_nonsusy_l520b_l529_shamir_phiS9_closure() -> None:
    res = verify_round69_l5215_and_nonsusy_l520b_l529_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.124a", "NG-IV.124b")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_axiom_print_count >= 53

    # Pillar 1 (Pure-BU): Triaxial 3-gen composite & uncolored Landau-pole horizon (NG-IV.124a)
    assert res.p1_uncol_surviving_dt_dt == 0
    assert res.p1_max_dt_landau_uncol < res.p1_dt_dt_pure - 2.5
    assert min(res.p1_y_ir_bu_7mult) > 7.0
    assert 3.85 < res.p1_p_rk4_bu < 4.15

    # Pillar 2 (Pure-BU): 60-digit mpmath Shamir A_5/Yukawa no-go (NG-IV.124b) vs dim transmutation
    assert res.p2_max_open_flat_err < 1e-45
    assert 1.15 < res.p2_slope_a5_12_14 < 1.35
    assert res.p2_sqrt_d2v_a5_ls12 > 4.0e-4
    assert abs(res.p2_d2v_cross_ls12 + 0.07718166) < 1e-5
    assert 39.0 < res.p2_efolds_b4 < 40.0
    assert 3.85 < res.p2_p_rk4_dt < 4.15
    assert 3.85 < res.p2_p_rk4_quart < 4.15
    assert 0.025 < res.p2_lam_uv_pure_bu < 0.065

    # Pillar 3 (Pure-BU): Joint L4.4.10 4D B_4 convexity of non-SUSY Phi_S9_mirror + Shamir split spectrum
    assert res.p3_d2f_uv_ps_nonsusy_93weyl > res.p3_d2f_int_nonsusy_33weyl > res.p3_d2f_plus_phi_s9 > res.p3_d2f_base_l6 > 8.4

    # Pillar 4 (Governed CONDITIONAL_EFT): 100% Non-SUSY Unified L_s=12 Shamir + Phi_S9_mirror (1,2,2)
    assert 3.90 < res.p4_p_rk4_eft < 4.15
    assert res.p4_brackets_all_three is True
    assert res.p4_aem0_bracket[0] < 137.035999084 < res.p4_aem0_bracket[1]
    assert res.p4_as_bracket[0] < 0.1179 < res.p4_as_bracket[1]
    assert res.p4_s2w_bracket[0] < 0.23122 < res.p4_s2w_bracket[1]
    assert res.p4_min_score_nle6 > 1.20
    assert res.p4_lam_mint_for_pdg_mh > 0.008
    assert res.p4_brackets_mh is True
    assert 8500.0 < res.p4_e_sph_gev < 9500.0
    assert res.p4_tau_p_planck_yr > 1e47
    assert res.p4_d_e_pev_ecm < 1e-35
    assert res.p4_br_mu_e_gamma_pev < 1e-24
    assert res.p4_br_kl_mu_e_ps15 < 1e-52
