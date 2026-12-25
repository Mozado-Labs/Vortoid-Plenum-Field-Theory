"""
Pytest Suite for Round 138 (`DC-04` / `L5.2.32` & `L5.2.32a_NOGO`):
Absolute Yukawa Normalization Bounds, 3-Site Harmonic-Mean Top-Partner Ceiling,
2-Loop Higgs Vacuum-Stability Bracket, and Exact 45-Decade `alpha_{G,e}` Factorization.
"""

from __future__ import annotations

import pytest

from pft5.dag_round138_dc04_yukawa_normalization_bounds_and_alpha_ge_closure import (
    verify_l5232_fast_smoke,
    verify_l5232_yukawa_normalization_bounds_and_alpha_ge_closure,
)

pytestmark = pytest.mark.slow


def test_round138_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §120 presence, and 7/7 SymPy identities."""
    res = verify_l5232_fast_smoke()
    assert res["all_passed"] is True, f"DC-04 fast smoke failed: {res}"

    g0 = res["guard0"]
    assert g0["quarantine_clean"] is True
    assert g0["init_lazy_quarantine_clean"] is True
    assert g0["pure_bu_functions_audited"] == 14
    assert g0["forbidden_imports"] == []
    assert g0["round_imports"] == []
    assert g0["benchmark_leaks_in_pure_bu"] == []
    assert g0["empirical_literal_leaks_in_pure_bu"] == []
    assert g0["src_retired_hits"] == []
    assert g0["dag_retired_hits"] == []

    lean = res["lean4"]
    assert lean["lean_presence_passed"] is True
    assert lean["sec120_header_present"] is True
    assert lean["sec120_theorem_present"] is True
    assert lean["sec120_in_print_axioms"] is True
    assert lean["zero_sorry"] is True
    assert lean["n_print_axioms"] >= 128
    assert lean["tier1_count"] >= 64
    assert lean["tier2_count"] == 64

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_identities_passed"] == 7


def test_round138_l5232_dc04_full_yukawa_normalization_bounds_and_alpha_ge_closure() -> None:
    """Verify full 4-pillar DC-04 closure (Pillars 1-3 pure-BU, Pillar 4 quarantined in L5.2.24b_EFT)."""
    res = verify_l5232_yukawa_normalization_bounds_and_alpha_ge_closure(quick=False)
    assert res["all_passed"] is True, f"DC-04 full verification failed: {res['summary']}"

    p2 = res["pillar2"]
    assert p2["passed"] is True
    for k in ("p_rk4_yt", "p_rk4_yb", "p_rk4_ytau", "p_rk4_ye", "p_rk4_lam"):
        assert 3.7 < p2[k] < 4.5, f"Unexpected RK4 order {k}={p2[k]}"
    assert p2["u3_ql_covariance_err"] < 1.0e-14
    assert p2["max_m7_eig_vs_exact_err"] < 1.0e-7
    assert p2["all_below_harmonic_ceiling"] is True
    assert p2["sat_rel_gap"] < 1.0e-2

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng_190a_passed"] is True
    assert p3["ng_190b_passed"] is True
    assert p3["let_kappa_diff"] < 1.0e-10
    assert p3["max_scale_drift"] < 1.0e-13
    assert p3["sbd_ratio_excess"] > 25.0
    assert p3["lin_ratio_10x_ytau"] > 9.95

    p4 = res["pillar4"]
    assert p4["passed"] is True
    uv = p4["uv_targets_mps_star"]
    assert 0.38 < uv["y_t"] < 0.43
    assert 0.0085 < uv["y_tau"] < 0.0105
    assert 0.55 < uv["y_b_over_y_tau"] < 0.62

    stab = p4["vacuum_stability_bracket"]
    assert 3.8 < stab["p_rk4_stab"] < 4.2
    assert 0.94 < stab["y_t_stab_mt"] < 0.98
    assert stab["lam_int_phys"] > 0.01

    tp = p4["top_partner_harmonic_bound"]
    assert 2500.0 < tp["m_partner_gev_min"] < 2900.0
    assert tp["yt_3site_bench"] < tp["harmonic_ceiling_bench"]

    kp = p4["koide_pl_and_alpha_ge"]
    assert abs(kp["mb_mtau_err_pct"]) < 4.0
    assert abs(kp["y_mu_err_pct"]) < 3.0
    assert abs(kp["y_e_err_pct"]) < 5.0
    assert abs(kp["alpha_ge_err_pct"]) < 10.0
    assert kp["decades_closure_err"] < 1.0e-12
