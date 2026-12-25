"""Pytest suite for Round 130 (`U-14` -> `L6.4.15` & `L6.4.15a_NOGO`, Core Lean 4 §112):
Discrete `C, P, T, CPT` Lattice Algebra on `2D_4* × O_h^D`, Chiral Shamir Mirror-SMG + Complex Bevel
`P`/`C`/`CP`/`T`-vs-`CPT` Dichotomy, Discrete Furry & Finite-Lattice Ward Identities on `2D_4*`,
Callan–Witten Antimatter `|q/m|`, `H` vs. `Hbar` Core-Regularized Dirac–Coulomb Spectroscopy,
`O(3)`-vs-`SO(3)` Procrustes Skyrmion Mass, Curved-Coframe `IRK4` Antimatter Free-Fall WEP, and
Quarantined Empirical Confrontations (`ALPHA-2`, `ALPHA`, `BASE`, `PDG`, `ALPHA-g`, `L7.3.13b_EFT`).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit
from pft5.dag_round130_u14_discrete_cpt_lattice_algebra_and_antimatter_closure import (
    verify_l6415_fast_smoke,
    verify_l6415_full_closure,
)

_EXPECTED_LEAN4_THEOREM = (
    "discrete_cpt_2d4star_ohd_kramers_involution_chiral_shamir_isometry_"
    "and_antimatter_wep_structural_closure"
)


def test_round130_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 AST quarantine, Lean 4 §112 presence, SymPy 0-res, and quick convergence."""
    smoke = verify_l6415_fast_smoke()
    assert smoke["all_passed"]
    assert smoke["guard0_quarantine"]["quarantine_clean"]
    assert smoke["guard0_quarantine"]["n_pure_bu_functions"] >= 12
    assert smoke["lean4_sec112"]["sec112_clean"]
    assert smoke["lean4_sec112"]["n_print_axioms"] >= 120
    assert smoke["pillar1"]["all_symbolic_passed"]
    assert smoke["pillar1"]["n_symbolic_passed"] == 7
    assert smoke["pillar2"]["pillar2_passed"]
    assert smoke["pillar3"]["pillar3_passed"]
    assert smoke["pillar4"]["pillar4_passed"]


@pytest.mark.slow
def test_round130_l6415_u14_full_discrete_cpt_lattice_algebra_and_antimatter_closure() -> None:
    """Verify full Round 130 U-14 closure + full-corpus Lean 4 §112 [propext, Quot.sound] audit."""
    lean_res = verify_lean4_full_corpus_tier_audit()
    assert lean_res.compiler_returncode == 0
    assert lean_res.total_axiom_targets >= 120
    assert lean_res.tier1_count >= 56
    assert lean_res.tier2_count == 64
    assert lean_res.zero_sorry_verified
    assert lean_res.allowed_axioms_only
    assert _EXPECTED_LEAN4_THEOREM in lean_res.tier1_domain_structural_theorems

    res = verify_l6415_full_closure(quick=False)
    assert res["all_passed"]

    g0 = res["guard0_quarantine"]
    assert g0["quarantine_clean"]
    assert g0["forbidden_imports"] == []
    assert g0["pure_bu_violations"] == []
    assert g0["pillar4_violations"] == []
    assert g0["n_pure_bu_functions"] >= 12

    l112 = res["lean4_sec112"]
    assert l112["sec112_clean"]
    assert l112["n_print_axioms"] >= 120

    p1 = res["pillar1"]
    assert p1["all_symbolic_passed"]
    assert p1["n_symbolic_passed"] == 7

    p2 = res["pillar2"]
    assert p2["pillar2_passed"]
    assert p2["n_ohd_elements"] == 96
    assert p2["ucpt_err"] < 1.0e-15
    assert p2["bcc_cpt_err"] < 1.0e-14
    assert p2["dw_cpt_op_max"] < 1.0e-14
    assert p2["dw_spec_iso_max"] < 1.0e-13
    assert p2["dw_p_break_min"] > 0.5
    assert p2["dw_c_break_min"] > 0.5
    assert p2["dw_t_break_min"] > 0.03
    assert p2["dw_cp_break_min"] > 0.03
    assert abs(p2["foil_cpt_norm_b015"] - 0.30) < 1.0e-13
    assert p2["foil_spec_split_b015"] > 0.25
    assert p2["overlap_2d4star"]["gw_err"] < 1.0e-13
    assert p2["overlap_2d4star"]["c_dov_conj_err"] < 1.0e-12
    assert p2["overlap_2d4star"]["sv_isometry_err"] < 1.0e-13
    assert max(p2["bz_2d4star"]["furry_max_errs"]) < 1.0e-14
    assert max(p2["bz_2d4star"]["ward_max_errs"]) < 1.0e-13

    p3 = res["pillar3"]
    assert p3["pillar3_passed"]
    assert 3.75 <= p3["p_dirac_23"] <= 4.35
    assert p3["h_hbar_1s2s_rel_diff"] < 1.0e-12
    assert p3["uehling_pm_diff"] == 0.0
    assert abs(p3["axial_torsion_h_split"] - 2.0e-7) < 1.0e-10
    assert 3.85 <= p3["p_skyrme_23"] <= 4.25
    assert p3["skyrme_mass_rel_diff"] < 1.0e-15
    assert p3["so3_overrotation_ratio"] > 40.0
    assert 3.85 <= p3["wep_irk4"]["p_irk4_wep"] <= 4.25
    assert p3["wep_irk4"]["wep_rel_diff_anti"] < 1.0e-12
    assert p3["wep_irk4"]["wep_rel_diff_hole"] < 1.0e-12
    assert p3["wep_irk4"]["morrison_gbar_over_g"] < -0.95
    assert p3["wep_irk4"]["fifth_force_rel_split"] > 0.40

    p4 = res["pillar4"]
    assert p4["pillar4_passed"]
    assert p4["alpha2_1s2s_rel_diff"] < 1.0e-12
    assert p4["alpha2_1s2s_pull"] < 0.01
    assert p4["alpha_hfs_pull"] < 0.25
    assert p4["base_qm_pull"] < 0.2
    assert p4["so3_base_sigma"] > 1.0e9
    assert p4["base_gp_pull"] < 0.2
    assert abs(p4["alphag_pull"]) <= 1.5
    assert p4["morrison_alphag_sigma"] > 8.0
    assert p4["delta_a_bl_over_g"] == 0.0
