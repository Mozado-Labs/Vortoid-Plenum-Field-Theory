"""Pytest suite for Round 131 (`U-15` -> `L8.1.28` & `L8.1.28a_NOGO`, Core Lean 4 §113):
Fundamental-Constant Constancy (`alpha_dot/alpha = 0`, `mu_dot/mu = 0`, `G_dot/G = 0`),
Topological Integer Charge & Buckingham-Pi Rank-4/Nullity-1 SI-Gauge Locking,
33-Variable Scalar-Free Dirac-Bergmann Tetrad (`2` Tensor DOFs, `0` Scalar Dilaton),
Laue-Virial Composite Atom WEP (`Ti` vs. `Pt` & `Be` vs. `Ti`), Symplectic `IRK4` Orbit/Dual-Clock,
and Quarantined Empirical Confrontations (`PTB Yb+`, `NIST Al+/Hg+`, `Oklo`, `ESPRESSO`, `MICROSCOPE`, `L8.1.19b_EFT`).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit
from pft5.dag_round131_u15_fundamental_constant_constancy_and_microscope_wep_closure import (
    verify_l8128_fast_smoke,
    verify_l8128_full_closure,
)

_EXPECTED_LEAN4_THEOREM = (
    "fundamental_constant_constancy_buckingham_si_gauge_33var_scalar_free_tetrad_"
    "and_microscope_wep_structural_closure"
)


def test_round131_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 AST quarantine, Lean 4 §113 presence, SymPy 0-res, and quick convergence."""
    smoke = verify_l8128_fast_smoke()
    assert smoke["all_passed"]
    assert smoke["guard0_quarantine"]["quarantine_clean"]
    assert smoke["guard0_quarantine"]["n_pure_bu_functions"] >= 12
    assert smoke["lean4_sec113"]["sec113_clean"]
    assert smoke["lean4_sec113"]["n_print_axioms"] >= 121
    assert smoke["pillar1"]["all_symbolic_passed"]
    assert smoke["pillar1"]["n_symbolic_passed"] == 7
    assert smoke["pillar2"]["pillar2_passed"]
    assert smoke["pillar3"]["pillar3_passed"]
    assert smoke["pillar4"]["pillar4_passed"]


@pytest.mark.slow
def test_round131_l8128_u15_full_fundamental_constant_constancy_and_microscope_wep_closure() -> None:
    """Verify full Round 131 U-15 closure + full-corpus Lean 4 §113 [propext, Quot.sound] audit."""
    lean_res = verify_lean4_full_corpus_tier_audit()
    assert lean_res.compiler_returncode == 0
    assert lean_res.total_axiom_targets >= 121
    assert lean_res.tier1_count >= 57
    assert lean_res.tier2_count == 64
    assert lean_res.zero_sorry_verified
    assert lean_res.allowed_axioms_only
    assert _EXPECTED_LEAN4_THEOREM in lean_res.tier1_domain_structural_theorems

    res = verify_l8128_full_closure(quick=False)
    assert res["all_passed"]

    g0 = res["guard0_quarantine"]
    assert g0["quarantine_clean"]
    assert g0["forbidden_imports"] == []
    assert g0["pure_bu_violations"] == []
    assert g0["pillar4_violations"] == []
    assert g0["n_pure_bu_functions"] >= 12

    l113 = res["lean4_sec113"]
    assert l113["sec113_clean"]
    assert l113["n_print_axioms"] >= 121

    p1 = res["pillar1"]
    assert p1["all_symbolic_passed"]
    assert p1["n_symbolic_passed"] == 7
    assert abs(p1["sin2_theta_w_ps"] - 0.375) < 1.0e-15
    assert p1["n_hessian_vars"] == 35

    p2 = res["pillar2"]
    assert p2["pillar2_passed"]
    assert p2["p_flrw_rk4"] >= 3.95
    assert p2["p_bsbm_rk4"] >= 3.95
    assert p2["min_w_eff"] >= -1.0
    assert 1.99 <= p2["p_subplanck_quad"] <= 2.01
    assert p2["max_abs_dalpha_vpft"] == 0.0
    assert p2["max_abs_dmu_vpft"] == 0.0
    assert p2["max_abs_dx_vpft"] == 0.0
    assert p2["dalpha_bsbm_foil"] > 1.0e-5
    assert p2["spine_bare_drift"] > 0.025
    assert p2["p_laue_ti"] >= 3.95
    assert p2["p_laue_pt"] >= 3.95
    assert abs(p2["ti_laue_residual"]) < 1.0e-11
    assert abs(p2["pt_laue_residual"]) < 1.0e-11
    assert p2["ti_mgrav_rel_err"] < 1.0e-12
    assert p2["pt_mgrav_rel_err"] < 1.0e-12
    assert p2["eta_wep_laue_vpft"] < 1.0e-12
    assert p2["f_coul_pair_ratio"] > 1.95
    assert p2["eta_dd_foil_bu"] > 1.0e-9

    p3 = res["pillar3"]
    assert p3["pillar3_passed"]
    assert p3["p_irk4"] >= 3.95
    assert p3["e_max_rel_err"] < 5.0e-10
    assert p3["lz_max_rel_err"] < 1.0e-13
    assert p3["max_eta_wep_vpft"] < 1.0e-15
    assert p3["max_eta_wep_foil"] > 1.0e-6
    assert p3["single_clock_gr_mod"] > 1.0e-2
    assert p3["dual_clock_vpft_mod"] < 1.0e-15
    assert p3["dual_clock_bsbm_mod"] > 1.0e-4
    assert p3["hessian_35var"]["rank_lorentz"] == 0
    assert p3["hessian_35var"]["rank_aux_17"] == 0
    assert p3["hessian_35var"]["cross_norm"] == 0.0
    assert p3["hessian_35var"]["n_phys_dofs"] == 2
    assert p3["p_2h_fv"] >= 1.98
    assert 2.98 <= p3["cubic_near_zone_slope"] <= 3.02

    p4 = res["pillar4"]
    assert p4["pillar4_passed"]
    assert p4["max_empirical_pull_sigma"] < 0.95
    assert p4["pulls"]["microscope_ti_pt"] < 0.60
    assert p4["pulls"]["ptb_yb_alpha_dot"] < 0.75
    assert p4["pulls"]["oklo_149sm_dalpha"] < 0.15
    assert p4["bsbm_quasar_sigma"] > 10.0
    assert p4["dd_foil_microscope_sigma"] > 750.0
    assert p4["brown_rho_microscope_sigma"] > 3000.0
    assert p4["delta_a_bl_over_g"] == 0.0
