"""Pytest suite for Round 126 (`U-12` -> `L6.4.14` & `L6.4.14a_NOGO`, Core Lean 4 §108):
Non-Perturbative Strong-Field QED (`B > B_crit` Schwinger Pair Creation & Instantons,
Relativistic Overlap Landau LLL Protection, Standalone `T_Vor` Witten Magnetic Supertrace,
All-Orders Magnetar `IXPE` Birefringence & Adler Splitting, `SLAC E-144`, `LUXE`, & `PVLAS`).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit
from pft5.dag_round126_u12_nonperturbative_strong_field_qed_schwinger_magnetar_birefringence_and_luxe_closure import (
    verify_l6414_fast_smoke,
    verify_l6414_full_closure,
)

pytestmark = pytest.mark.slow

_EXPECTED_LEAN4_THEOREM = (
    "nonperturbative_strong_field_qed_schwinger_landau_lll_birefringence_"
    "and_adler_photon_splitting_structural_closure"
)
_ALPHA_BU = 1.0 / 137.0
_BIREF_STRONG_ASYMPTOTE = _ALPHA_BU / (6.0 * 3.141592653589793)
_UNIMPROVED_R3_BIREF_110 = 1.0 / 12.0


def test_round126_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 quarantine, SymPy 0-res identities, quick convergence, and Lean 4 §108."""
    lean_res = verify_lean4_full_corpus_tier_audit()
    assert lean_res.total_axiom_targets >= 116
    assert lean_res.tier1_count >= 52
    assert lean_res.tier2_count == 64
    assert lean_res.zero_sorry_verified
    assert lean_res.allowed_axioms_only
    assert _EXPECTED_LEAN4_THEOREM in lean_res.tier1_domain_structural_theorems

    smoke = verify_l6414_fast_smoke()
    assert smoke["all_passed"]
    assert smoke["guard0_quarantine"]["quarantine_clean"]
    assert smoke["lean4_sec108"]["sec108_clean"]
    assert smoke["pillar1"]["all_symbolic_passed"]
    assert smoke["pillar1"]["n_symbolic_passed"] == 7
    assert smoke["pillar2"]["pillar2_passed"]
    assert smoke["pillar3"]["pillar3_passed"]
    assert smoke["pillar4"]["pillar4_passed"]


def test_round126_l6414_u12_full_nonperturbative_strong_field_qed_schwinger_magnetar_and_luxe_closure() -> None:
    """Verify full Round 126 U-12 closure across Pillars 1-4 and NG-IV.178a/b obstructions."""
    res = verify_l6414_full_closure(quick=False)
    assert res["all_passed"]

    g0 = res["guard0_quarantine"]
    assert g0["quarantine_clean"]
    assert g0["forbidden_imports"] == []
    assert g0["pure_bu_violations"] == []
    assert g0["n_pure_bu_functions"] >= 6

    l108 = res["lean4_sec108"]
    assert l108["sec108_clean"]
    assert l108["n_print_axioms"] >= 116

    p1 = res["pillar1"]
    assert p1["all_symbolic_passed"]
    assert p1["n_symbolic_passed"] == 7

    p2 = res["pillar2"]
    assert p2["pillar2_passed"]
    assert p2["beta_supercrit"] > 2.0
    assert p2["max_plaq_err"] < 1.0e-14
    assert p2["max_gw_err"] < 1.0e-12
    assert p2["index_finest"] == -2.0
    assert p2["flux_indices_1_2_3"] == [-1.0, -2.0, -3.0]
    assert p2["max_lll_ov_err"] < 1.0e-12
    assert p2["max_lll_multiflux_err"] < 1.0e-12
    assert 1.85 <= p2["p_n1_23"] <= 2.15
    assert p2["n1_rich_err"] < 5.0e-3
    assert p2["wil_lll_bias_finest"] > 0.35
    assert p2["nilp1_max"] < 1.0e-14
    assert p2["nilp2_max"] < 1.0e-14
    assert p2["witten_str_max"] < 1.0e-13
    assert p2["zeta4_r2_max_err"] < 1.0e-8
    assert abs(p2["biref_r3_110"] - _UNIMPROVED_R3_BIREF_110) < 1.0e-8

    p3 = res["pillar3"]
    assert p3["pillar3_passed"]
    assert p3["sauter_norm_fine"] < 1.0e-8
    assert p3["sauter_fine_err"] < 1.0e-9
    assert p3["p_sauter_23"] >= 3.95
    assert p3["assisted_enhancement"] > 100.0
    assert p3["p_zero_e"] < 1.0e-15
    assert p3["p_eh_12"] >= 3.90
    assert p3["eh_fine_err"] < 1.0e-8
    assert p3["ordering_ok"]
    assert abs(p3["wk_ratio_001"] - 1.0) < 5.0e-4
    assert p3["nX_m1_100"] < _BIREF_STRONG_ASYMPTOTE
    assert 0.90 < p3["no_asy_ratio_100"] < 1.00
    assert p3["wk_overshoot_100"] > 20.0
    assert p3["wk_nx_overshoot_100"] > 2000.0
    assert p3["dn_born_infeld_foil"] == 0.0

    p4 = res["pillar4"]
    assert p4["pillar4_passed"]
    assert 4.41e9 < p4["b_crit_t"] < 4.42e9
    assert 1.32e18 < p4["e_crit_vm"] < 1.33e18
    assert p4["r_pl_4u0142_over_rns"] > 150.0
    assert p4["r_pl_1rxsj1708_over_rns"] > 300.0
    assert p4["r_1rxs_wk_over_ex"] > 2.5
    assert p4["f_qed_1rxs"] > 0.9999
    assert p4["bi_ixpe_excl_sigma"] > 6.5
    assert p4["uv_mag_shift"] < 1.0e-80
    assert p4["n_min_e144"] == 5
    assert p4["chi_luxe_phase0"] < 1.0 < p4["chi_luxe_phase1"]
    assert p4["luxe_phase1_surge"] > 1.0e2
    assert p4["eli_log10_schwinger"] < -1000.0
    assert p4["dn_pvlas_2p5t"] > 2.0e-23
    assert p4["pvlas_pull_sigma"] < 0.6
    assert p4["uv_lab_shift"] < 1.0e-85
