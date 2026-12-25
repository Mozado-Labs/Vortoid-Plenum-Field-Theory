"""Tests for Round 49: Campaign Z4 — Promotion of Pure-BU `L3.2.6` (`CERTIFIED_BU`)
& Graduation of `L3.2.9_OPEN_NS_SKYRME` (`CONDITIONAL_EFT`), `NG-IV.104a/b/c`, & Core Lean 4 §31.
"""
from __future__ import annotations

import math
import pytest

from pft5.dag_round49_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closures import (
    verify_l326_and_l329_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closure,
    verify_round49_fast_smoke,
)


def test_round49_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) smoke test certifying Lean 4 §31, cellular HLS-Skyrme, Peter-Weyl, & A=7."""
    res = verify_round49_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 33
    assert res.sym_ok is True
    assert abs(res.e_S_val - 6.0) < 1.0e-14
    assert abs(res.lam6_Fpi_val - 3.0 / math.sqrt(8.0)) < 1.0e-14
    assert res.pw_gap_54 > 0.80
    assert abs(res.eLi_150 - (-2.4670)) < 0.08
    assert abs(res.eBe_150 - (-1.5866)) < 0.12


@pytest.mark.slow
def test_l326_and_l329_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closures() -> None:
    """Full Round 49 4-pillar verification certifying L3.2.6 (CERTIFIED_BU) & L3.2.9 graduation."""
    res = verify_l326_and_l329_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.104a", "NG-IV.104b", "NG-IV.104c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 33
    assert res.sym_ok is True

    # Pillar 1 (Cellular/HLS Skyrme Couplings & NG-IV.104a)
    assert res.p1_passed is True
    assert abs(res.p1_e_S_val - 6.0) < 1.0e-14
    assert abs(res.p1_lam6_Fpi_val - 3.0 / math.sqrt(8.0)) < 1.0e-14
    assert res.p1_fpi_sigma_rel_err < 0.025
    assert res.p1_planck_overshoot_decades > 18.5

    # Pillar 2 (2D/1-Plaquette Peter-Weyl Bound, Confined Two-Volume beta=5.40 4D SU(3) Heat-Bath, & NG-IV.104b)
    assert res.p2_passed is True
    assert res.p2_pw_gap_54 > 0.80
    assert res.p2_sc_15_rel_err < 0.08
    assert 0.44 < res.p2_plaq_54_L4 < 0.52
    assert 0.44 < res.p2_plaq_54_L3 < 0.56
    assert 0.0 < res.p2_plaq_jackknife_err < 0.015
    assert 0.0 < res.p2_plaq_L3_jackknife_err < 0.015
    assert res.p2_chi22_45 > 0.65
    assert res.p2_chi22_54_L4 > 0.35
    assert res.p2_chi22_54_L3 > 0.15
    assert res.p2_m0pp_eff_54 > 0.50
    assert res.p2_max_unit_err < 1.0e-13
    assert res.p2_max_det_err < 1.0e-13
    assert res.p2_ab_collapse_ratio < 0.20

    # Pillar 3 (4D Lattice Parity & Vafa-Witten Strong CP Minimum theta_bar_QCD = 0)
    assert res.p3_passed is True
    assert res.p3_max_sw_err < 1.0e-11
    assert res.p3_max_q_parity_err < 1.0e-14
    assert res.p3_mean_q < 1.0e-14
    assert res.p3_chi_top > 0.0
    assert res.p3_vw_delta_F > 0.0

    # Pillar 4 (3-Grid Buck-Dover-Vary A=7 & 3-Grid + 3-Box Ali-Bodmer 3-Alpha 12C Benchmarks vs NG-IV.104c)
    assert res.p4_passed is True
    assert 1.95 < res.p4_p_a7 < 2.05
    assert res.p4_err_Li_kev < 35.0
    assert res.p4_err_Be_kev < 40.0
    assert abs(res.p4_dSO_Li - 0.4776) < 0.025
    assert 1.95 < res.p4_p_3a < 2.05
    assert abs(res.p4_e0_c12 - (-7.2747)) < 0.15
    assert 0.25 < res.p4_e1_hoyle < 0.50
    assert res.p4_hoyle_radius_ratio > 1.35
    assert res.p4_c12_box_drift_e0 < 1.0e-4
    assert res.p4_hoyle_box_drift_165_190 < res.p4_hoyle_box_drift_140_165
    assert res.p4_hoyle_box_drift_165_190 < 5.0e-3
    assert res.p4_e0_nogo < -150.0
    assert res.p4_e1_nogo < -100.0
