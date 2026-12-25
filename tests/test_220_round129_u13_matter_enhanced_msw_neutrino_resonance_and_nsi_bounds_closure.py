"""Pytest suite for Round 129 (`U-13` -> `L5.2.30` & `L5.2.30a_NOGO`, Core Lean 4 §111):
Matter-Enhanced `MSW` Neutrino Resonance (`BS05(OP)` Solar Adiabatic Upturn & `LMA-Dark` Exclusion
`NG-IV.181a` Part 1), Spherical Multi-Shell `CF4` Magnus Chord Evolution (`PREM` Day–Night),
Long-Baseline Terrestrial Appearance (`DUNE` / `NOvA` / `T2K` Normal vs. Inverted Asymmetry Flip
`NG-IV.181a` Part 2), Composite `MCHM5` / Pati–Salam Vector `NSI` Bounds (`NG-IV.181b`), and
Quarantined Confrontations (`L5.2.24b_EFT`).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit
from pft5.dag_round129_u13_matter_enhanced_msw_neutrino_resonance_and_nsi_bounds_closure import (
    verify_l5230_fast_smoke,
    verify_l5230_full_closure,
)

_EXPECTED_LEAN4_THEOREM = (
    "matter_enhanced_msw_wolfenstein_neutral_trace_naumov_invariant_"
    "tm1_first_octant_and_composite_nsi_structural_closure"
)


def test_round129_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 AST quarantine, Lean 4 §111 presence, SymPy 0-res, and quick convergence."""
    smoke = verify_l5230_fast_smoke()
    assert smoke["all_passed"]
    assert smoke["guard0_quarantine"]["quarantine_clean"]
    assert smoke["guard0_quarantine"]["n_pure_bu_functions"] >= 11
    assert smoke["lean4_sec111"]["sec111_clean"]
    assert smoke["lean4_sec111"]["n_print_axioms"] >= 119
    assert smoke["pillar1"]["all_symbolic_passed"]
    assert smoke["pillar1"]["n_symbolic_passed"] == 7
    assert smoke["pillar2"]["pillar2_passed"]
    assert smoke["pillar3"]["pillar3_passed"]
    assert smoke["pillar4"]["pillar4_passed"]


@pytest.mark.slow
def test_round129_l5230_u13_full_matter_enhanced_msw_prem_dune_and_composite_nsi_closure() -> None:
    """Verify full Round 129 U-13 closure + full-corpus Lean 4 §111 [propext, Quot.sound] audit."""
    lean_res = verify_lean4_full_corpus_tier_audit()
    assert lean_res.compiler_returncode == 0
    assert lean_res.total_axiom_targets >= 119
    assert lean_res.tier1_count >= 55
    assert lean_res.tier2_count == 64
    assert lean_res.zero_sorry_verified
    assert lean_res.allowed_axioms_only
    assert _EXPECTED_LEAN4_THEOREM in lean_res.tier1_domain_structural_theorems

    res = verify_l5230_full_closure(quick=False)
    assert res["all_passed"]

    g0 = res["guard0_quarantine"]
    assert g0["quarantine_clean"]
    assert g0["forbidden_imports"] == []
    assert g0["pure_bu_violations"] == []
    assert g0["n_pure_bu_functions"] >= 11

    l111 = res["lean4_sec111"]
    assert l111["sec111_clean"]
    assert l111["n_print_axioms"] >= 119

    p1 = res["pillar1"]
    assert p1["all_symbolic_passed"]
    assert p1["n_symbolic_passed"] == 7

    p2 = res["pillar2"]
    assert p2["pillar2_passed"]
    assert 3.85 <= p2["p_cf4_23"] <= 4.35
    assert p2["cf4_fine_err"] < 1.0e-6
    assert p2["cf4_unit_err"] < 1.0e-12
    assert p2["max_naumov_drift"] < 1.0e-12
    assert p2["ad_diff_b3"] < 0.012
    assert p2["upturn_drop_bu"] > 0.21
    assert p2["cos2t12_bu"] > 1.0 / 3.0
    assert p2["cos2t12_dark"] < -1.0 / 3.0

    p3 = res["pillar3"]
    assert p3["pillar3_passed"]
    assert 3.90 <= p3["p_chord_23"] <= 4.15
    assert p3["err_chord_fine"] < 1.0e-8
    assert p3["chord_unit_err"] < 1.0e-11
    assert p3["chord_alignment_gain"] > 1.0e4
    assert p3["dn_regen_bu"] > 0.005
    assert p3["acp_no_bu"] > 0.55
    assert p3["acp_io_bu"] < -0.15
    assert p3["univ_nsi_prob_shift"] < 1.0e-14
    assert p3["nsi_suppression_ratio_bu"] > 1.0e5

    p4 = res["pillar4"]
    assert p4["pillar4_passed"]
    assert abs(p4["sno_pull"]) <= 1.5
    assert abs(p4["sk4_pull"]) <= 1.0
    assert p4["vac_foil_sno_sig"] > 14.0
    assert p4["vac_foil_sk4_sig"] > 16.0
    assert abs(p4["sk4_dn_pull"]) <= 1.0
    assert abs(p4["kamland_pull"]) <= 1.0
    assert p4["juno_no_io_gap"] > 0.024
    assert p4["dune_no"]["a_cp"] > 0.55
    assert p4["dune_io"]["a_cp"] < -0.15
    assert p4["eps_ps_lq"] < 1.0e-25
    assert p4["coherent_univ_pull"] < 0.25
    assert p4["eps_emu_d"] < 1.0e-8
    assert p4["eps_mutau_d"] < 1.0e-6
    assert p4["dune_nsi_shift"] < 1.0e-4
