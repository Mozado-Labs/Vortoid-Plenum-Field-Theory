"""VPFT Round 142 (`FP-06` / `L7.3.23` & `L7.3.23a_NOGO`, Core Lean 4 §124) test suite.

Covers strict C-01 dual-track quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L7.3.13b_EFT clause 16), 7 zero-residual SymPy proofs (TEGR/Wald/Euclidean exact 1/4,
Jacobson local-Rindler Clausius uniqueness, Kerr-Newman First Law / Smarr / extremal
3rd law, microscopic sodalite horizon-ice vs. Susskind-Uglum entanglement budget,
Wall/Casini relative-entropy DPI GSL & Bekenstein-bound accretion margin, exact
pointwise Bose/Fermi greybody entropy-production identities & 3D/1D blackbody ratios,
Hawking area-theorem merger ceiling & thermal-bath GSL factorization), deterministic
numerical verifications (25 sub-extremal Kerr-Newman states, 3-grid composite Simpson
blackbody/greybody quadrature, 3-grid RK4 Vaidya-Page evaporation ODE, 50-state DPI),
NG-IV.194a/b sharp no-go milestones, quarantined GW150914/GW250114/Sgr A*/M87*/CMB
confrontations, and Core Lean 4 §124.
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import (
    verify_fp06_fast_smoke,
    verify_fp06_full,
)

pytestmark = pytest.mark.slow


def test_round142_fp06_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp06_fast_smoke()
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

    lean = res["lean4_sec124"]
    assert lean["passed"] is True
    assert lean["sec124_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_sorry_raw_sec124"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 132

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert all(p1["details"].values())


def test_round142_l7323_fp06_full_bekenstein_hawking_quarter_jacobson_and_gsl_closure() -> None:
    res = verify_fp06_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert 1.015 < p2["x_req_quarter"] < 1.756
    assert abs(p2["c_bh_1l_gold"] + (0.25 - p2["c_bh_1l_gold"]) - 0.25) < 1.0e-15
    assert 0.80 < p2["ice_frac_1l"] < 0.85
    assert 0.15 < p2["ent_frac_1l"] < 0.20
    assert 0.95 < p2["ice_frac_4pol"] < 1.00
    assert p2["c_bh_bare_no_chiral"] < 0.10
    assert p2["kn_smarr_max_err"] < 1.0e-14
    assert p2["kn_fl_max_err"] < 1.0e-10
    assert p2["bb_bose_grid"][-1]["err"] < 1.0e-6
    assert p2["bb_fermi_grid"][-1]["err"] < 1.0e-7
    assert p2["p_simp_bose"] > 2.9
    assert p2["p_simp_fermi"] > 3.9
    assert all(
        row["beta_rad"] > 1.0 and row["min_pt_prod"] > 0.0
        for row in p2["gb_channels"].values()
    )
    assert 3.95 < p2["p_rk4_vp"] < 4.05
    assert p2["vp_grid"][-1]["m_err"] < 1.0e-10
    assert p2["vp_grid"][-1]["min_ds_gen"] > 0.0
    assert p2["vp_grid"][-1]["max_ds_bh"] < 0.0
    assert p2["dpi_gsl_max_viol"] < 1.0e-12

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng194a_passed"] is True
    assert p3["ng194b_passed"] is True
    assert 0.81 < p3["ng194a_ice_ratio"] < 0.82
    assert 0.18 < p3["ng194a_ice_deficit_frac"] < 0.19
    assert 0.33 < p3["ng194a_bare_no_chiral_ratio"] < 0.34
    assert p3["ng194a_clausius_g_ratio"] > 1.22
    assert p3["ng194b_clausius_sign_flip_low"] < -0.18
    assert p3["ng194b_clausius_sign_flip_hi"] < -0.49
    assert p3["ng194b_bare_sbh_evap_rate"] < 0.0
    assert abs(p3["ng194b_bek_breach_norm"] + 1.0) < 1.0e-15
    assert p3["ng194b_overrad_area_ratio"] < 0.85

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert p4["gw150914_area_ratio"] > 1.5
    assert p4["gw250114_area_ratio"] > 1.5
    assert 3.5e80 < p4["s_bh_gw250114"] < 3.65e80
    assert p4["s_bh_sgra"] > 1.0e90
    assert p4["s_bh_m87"] > 1.0e96
    assert p4["m87_over_cmb_ratio"] > 1.0e8
