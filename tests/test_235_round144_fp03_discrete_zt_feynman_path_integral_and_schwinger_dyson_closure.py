"""VPFT Round 144 (`FP-03` / `L6.2.26` & `L6.2.26a_NOGO`, Core Lean 4 §126) test suite.

Covers strict C-01 dual-track quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L7.3.13b_EFT clause 18), 7 zero-residual SymPy proofs (CP^1 coherent-state resolution &
Berry-Fubini-Study action, Z_T Strang vs. Lie-Trotter BCH & Gaussian semigroup, discrete
Gel'fand-Yaglom Chebyshev/sinh determinant & Mehler Schrodinger PDE, Schwinger-Keldysh
CTP Keldysh rotation / odd-phi_a quartic vertex / KMS FDT, 0D phi^4 SD tower / convex
Legendre transform / Feynman-Hibbs CCR, discrete Z_T U(1) Ward-Takahashi identity, and
connected cumulants / 1PI self-energy / exact connected SD gap), multi-grid deterministic
verifications, NG-IV.196a/b sharp no-go milestones, quarantined Tonomura/Juffmann/Fein/Leek
confrontations, and Core Lean 4 §126.
"""
from __future__ import annotations

import pytest

from pft5.dag_round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import (
    verify_fp03_fast_smoke,
    verify_fp03_full,
)

pytestmark = pytest.mark.slow


def test_round144_fp03_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp03_fast_smoke()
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

    lean = res["lean4_sec126"]
    assert lean["passed"] is True
    assert lean["sec126_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_sorry_raw_sec126"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 134

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert all(p1["details"].values())


def test_round144_l6226_fp03_full_zt_feynman_path_integral_ctp_and_sd_closure() -> None:
    res = verify_fp03_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["split_ok"] is True
    assert 1.9 < p2["p_strang"] < 2.1
    assert 0.9 < p2["p_lie"] < 1.1
    assert p2["strang_grid"][2]["err"] < 5.0e-3
    assert p2["strang_grid"][2]["norm_err"] < 1.0e-14
    assert p2["lie_over_strang"] > 10.0

    assert p2["cs_ok"] is True
    assert p2["cs_res_err"] < 1.0e-14
    assert p2["cs_prop_grid"][2]["err"] < 5.0e-2
    assert p2["p_cs_prop"] > 0.9
    assert p2["cs_berry_max_err"] < 1.0e-3
    assert 1.95 < p2["p_berry"] < 2.05

    assert p2["eucl_ok"] is True
    assert p2["max_gy_sinh_err"] < 1.0e-12
    assert p2["gy_grid"][2]["err"] < 1.0e-4
    assert 1.95 < p2["p_gy"] < 2.05
    assert p2["tm_grid"][2]["err"] < 5.0e-3
    assert 1.9 < p2["p_tm_e0"] < 2.1
    assert p2["sd_zt_n0_res"] < 1.0e-11
    assert p2["sd_zt_n2_res"] < 1.0e-11
    assert 0.8 < p2["wiener_roughness"] < 1.05
    assert p2["sd0d_grid"][2]["max_res"] < 1.0e-13

    assert p2["ctp_ok"] is True
    assert p2["max_ctp_norm_err"] < 1.0e-14
    assert p2["max_acausal_err"] < 1.0e-8
    assert all(item["err"] < 1.0e-7 for item in p2["ctp_grid"])
    assert p2["wt_ring_res"] < 1.0e-8

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng196a_passed"] is True
    assert p3["ng196b_passed"] is True
    assert p3["ng196a_euler_norm_sq"] > 1.5
    assert p3["ng196a_strang_norm_err"] < 1.0e-14
    assert p3["ng196a_lie_over_strang"] > 10.0
    assert p3["ng196a_smooth_sd_breach"] == -1.0
    assert p3["ng196a_smooth_c1_final"] < 2.0e-2
    assert 0.9 < p3["ng196a_smooth_c1_slope"] < 1.1
    assert p3["ng196a_unnorm_divergence_decades"] > 50.0
    assert p3["ng196b_weighted_norm_breach"] > 0.2
    assert p3["ng196b_acausal_weighted"] > 0.05
    assert p3["ng196b_pert_k20_abs_err"] > 1.0e2
    assert p3["ng196b_mf_rel_err"] > 0.015

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L7.3.13b_EFT"
    assert p4["clause"] == 18
    assert 5.0 < p4["lam_tonomura_pm"] < 6.0
    assert p4["zt_phase_tonomura"] < 1.0e-45
    assert p4["zt_phase_juffmann"] < 1.0e-50
    assert p4["zt_phase_fein"] < 1.0e-45
    assert p4["zt_ratio_leek"] < 1.0e-30
