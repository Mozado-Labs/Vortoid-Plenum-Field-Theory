"""VPFT Round 145 (`FP-04` / `L6.2.27` & `L6.2.27a_NOGO`, Core Lean 4 §127) test suite.

Covers strict C-01 dual-track AST quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L7.3.13b_EFT clause 19), 7 zero-residual SymPy proofs (DEC Stokes & AB holonomy, Wu-Yang
CP^1 Berry curvature & Chern=+1, Kubo-TKNN identity, QWZ Dirac cones & Chern phases,
Landau/Hofstadter magnetic translations & Streda, Jackiw-Rebbi chiral edge & Laughlin
pump, 2+1D Chern-Simons anomaly inflow & level quantization), standalone T_Vor (2,14,24,12)
Betti numbers & AB ring, CP^1 FHS S^2, QWZ+C=2 FHS/Kubo/edge, Hofstadter 1/3,1/5,2/5,
disordered Bott index, Laughlin cylinder pump, NG-IV.197a/b, quarantined Tonomura/von
Klitzing/Aidelsburger/Jotzu benchmarks, and Core Lean 4 §127.
"""
from __future__ import annotations

import pytest

from pft5.dag_round145_fp04_aharonov_bohm_holonomy_berry_curvature_and_iqhe_quantization_closure import (
    verify_fp04_fast_smoke,
    verify_fp04_full,
)

pytestmark = pytest.mark.slow


def test_round145_fp04_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp04_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] >= 14
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["pillar4_literal_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    lean = res["lean4_sec127"]
    assert lean["passed"] is True
    assert lean["sec127_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_sorry_raw_sec127"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 135

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert all(p1["details"].values())


def test_round145_l6227_fp04_full_ab_berry_chern_and_iqhe_closure() -> None:
    res = verify_fp04_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["tvor_ok"] is True
    assert p2["betti_tvor"] == (1, 3, 3, 1)
    assert p2["max_d1d0"] < 1.0e-14
    assert p2["max_d2d1"] < 1.0e-14
    assert p2["max_gauge_diff"] < 1.0e-13
    assert p2["ab_byers_err"] < 1.0e-13
    assert p2["ab_gauge_err"] < 1.0e-13
    assert 1.9 < p2["p_ab_curr"] < 2.1
    assert p2["ab_null_pi"] < 1.0e-15

    assert p2["s2_ok"] is True
    assert all(it["c_err"] < 1.0e-13 for it in p2["s2_grid"])
    assert 1.9 < p2["p_s2_dens"] < 2.1
    assert p2["s2_gauge_err"] < 1.0e-13

    assert p2["qwz_ok"] is True
    assert abs(p2["qwz_chern_map"]["-1.0"] - (-1.0)) < 1.0e-12
    assert abs(p2["qwz_chern_map"]["1.0"] - 1.0) < 1.0e-12
    assert abs(p2["qwz_chern_map"]["3.0"]) < 1.0e-12
    assert abs(p2["c_higher"] - 2.0) < 1.0e-12
    assert p2["kubo_grid"][2]["err"] < 1.0e-4
    assert abs(p2["s_xy_24"] + p2["s_yx_24"]) < 1.0e-13
    assert abs(p2["s_xx_24"]) < 1.0e-13
    assert p2["edge_e0_max"] < 1.0e-5
    assert p2["edge_loc_min"] > 0.999
    assert p2["triv_gap_min"] > 0.99

    assert p2["iqhe_ok"] is True
    assert p2["hh_max_err"] < 1.0e-12
    assert p2["bott_max_err"] < 1.0e-10
    assert p2["pump"]["delta_q_periodic"] < 1.0e-10
    assert abs(p2["pump"]["pumped_right"] - (-1.0)) < 1.0e-6
    assert abs(p2["pump"]["pumped_right"] + p2["pump"]["pumped_left"]) < 1.0e-6

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng197a_passed"] is True
    assert p3["ng197b_passed"] is True
    assert p3["ng197a_cl_ab_contrast_breach"] == 4.0
    assert abs(p3["ng197a_single_chart_deficit"] - 1.0) < 1.0e-14
    assert p3["ng197a_naive_berry_err"] > 0.5
    assert abs(p3["ng197b_c_trs"]) < 1.0e-13
    assert abs(p3["ng197b_s_trs"]) < 1.0e-10
    assert abs(p3["ng197b_bott_strong_w"]) < 1.0e-12
    assert p3["ng197b_metal_nonint_dist"] > 0.15

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert p4["clause"] == 19
    assert p4["r_k_rel_err"] < 1.0e-12
    assert p4["uv_iqhe_ratio"] < 1.0e-50
    assert abs(p4["aidelsburger_pull_sigma"]) < 1.0
    assert p4["jotzu_match"] is True
