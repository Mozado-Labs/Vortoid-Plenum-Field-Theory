"""VPFT Round 146 (`FP-08` / `L7.3.24` & `L7.3.24a_NOGO`, Core Lean 4 §128) test suite.

Covers strict C-01 dual-track AST quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L7.3.13b_EFT clause 20), 7 zero-residual SymPy proofs, 3-grid RK4 triaxial Korteweg collapse
with Weyl tidal shear, relativistic Bianchi-I finite-cell saturated bounce, exterior
Hartle-Thorne l=2 BVP & stretched-horizon quadrupole scaling, Kerr Geroch-Hansen multipole
ladder & 3-grid Simpson EMRI quadrupole dephasing, NG-IV.198a/b no-go milestones, quarantined
LISA/EHT/LVK empirical bounds, and Core Lean 4 §128.
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round146_fp08_nonspherical_raychaudhuri_singularity_evasion_and_kerr_no_hair_closure import (
    verify_fp08_fast_smoke,
    verify_fp08_full,
)

pytestmark = pytest.mark.slow


def test_round146_fp08_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp08_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] >= 16
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["pillar4_literal_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    lean = res["lean4_sec128"]
    assert lean["passed"] is True
    assert lean["sec128_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_sorry_raw_sec128"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 136

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert all(p1["details"].values())


def test_round146_l7324_fp08_full_raychaudhuri_and_kerr_no_hair_closure() -> None:
    res = verify_fp08_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["tri_ok"] is True
    assert 3.9 < p2["p_tri_rk4"] < 4.1
    assert p2["tri_max_e_drift"] < 1.0e-10
    assert p2["tri_max_raych_res"] < 1.0e-13
    assert p2["tri_a_min"] > 0.1
    assert p2["tri_theta_dot_bounce"] > 0.0
    assert p2["tri_max_aniso"] > 0.05
    assert p2["tri_amin_scan"][0] < p2["tri_amin_scan"][1] < p2["tri_amin_scan"][2]

    assert p2["rel_ok"] is True
    assert 3.9 < p2["p_rel_rk4"] < 4.1
    assert p2["rel_constr_res"] < 1.0e-11
    assert p2["rel_v_min"] > 0.1
    assert math.isfinite(p2["rel_k_max"])
    assert p2["rel_theta_dot_bounce"] > 0.0
    assert p2["rel_shear_frac_bounce"] > 0.2

    assert p2["ht_ok"] is True
    assert 3.9 < p2["p_ht_rk4"] < 4.1
    assert p2["ht_rel_err"] < 1.0e-9
    assert p2["ht_wronsk_err"] < 1.0e-9
    assert 0.98 < p2["ht_p_reg_slope"] < 1.02
    assert abs(p2["ht_q20_log_ratios"][-1] - 1.0) < 1.0e-3

    assert p2["kerr_ok"] is True
    assert p2["kerr_mult_err"] < 1.0e-15
    assert p2["epi_err"] < 1.0e-7
    assert math.isclose(
        p2["emri_dphi_per_dk"],
        (15.0 / 16.0) * (0.9**2) * (1.0 / 0.35 - 1.0 / 0.15),
        rel_tol=1.0e-12,
    )
    assert abs(2.0 * p2["ht_eps_list"][-1] * p2["ht_q22_vals"][-1] - 1.0) < 1.0e-3
    assert 3.9 < p2["p_emri_quad"] < 4.1
    assert p2["emri_err"] < 1.0e-10

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng198a_passed"] is True
    assert p3["ng198b_passed"] is True
    assert p3["ng198a_caustic_crossed"] is True
    assert math.isfinite(p3["ng198a_t_caustic"])
    assert p3["ng198a_a_min_gr"] <= 1.0e-4
    assert p3["ng198a_bounce_margin_ratio"] > 1000.0
    assert p3["ng198a_shear_dom_ratio"] > 10.0
    assert p3["ng198a_tau_err"] < 1.0e-12
    assert p3["ng198b_ht_blowup_ratio"] > 900.0
    assert p3["ng198b_emri_excess_ratio"] > 1.0e4

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert p4["clause"] == 20
    assert p4["lisa"]["dk_alg"] < 1.0e-87
    assert p4["lisa"]["dk_log"] < 1.0e-2
    assert p4["dphi_lisa_alg"] < 1.0e-86
    assert 1.0e-2 < p4["dphi_lisa_log"] < 2.0e-2
    assert math.isclose(
        p4["dphi_lisa_thresh"],
        abs(p2["emri_dphi_per_dk"]) * 1.0e-4,
        rel_tol=1.0e-12,
    )
    assert p4["dphi_lisa_log"] > p4["dphi_lisa_thresh"]
    assert p4["sgr_a"]["dk_log"] < p4["eht_sgra_dk_bound"]
    assert p4["gw250114"]["dk_log"] < p4["lvk_dk_bound"]
