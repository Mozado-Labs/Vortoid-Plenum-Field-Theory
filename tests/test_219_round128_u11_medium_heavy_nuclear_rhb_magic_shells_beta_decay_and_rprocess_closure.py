"""Pytest suite for Round 128 (`U-11` -> `L7.3.21` & `L7.3.21a_NOGO`, Core Lean 4 §110):
Medium & Heavy Nuclear Structure (`12 < A <= 250`), Relativistic Dirac Magic Shells
(`{2, 8, 20, 28, 50, 82, 126}` vs. Central No-SO Foil `NG-IV.180a` Part 1),
Variational `DD-RHB` Bogoliubov Pairing & Odd-Even Staggering (`NG-IV.180a` Part 2),
Symmetric & Neutron-Skin Drip Lines (`NG-IV.180b` Part 2), Symplectic `1^+` `pn-QRPA`
Ikeda Sum Rule & Collective `GTGR` `r`-Process Waiting-Point Half-Lives (`NG-IV.180b` Part 1),
and Quarantined `AME2020` / `PREX-II` / `R3B` / `FRIB` / `RIKEN` Confrontations (`L7.3.13b_EFT`).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit
from pft5.dag_round128_u11_medium_heavy_nuclear_rhb_magic_shells_beta_decay_and_rprocess_closure import (
    verify_l7321_fast_smoke,
    verify_l7321_full_closure,
)

pytestmark = pytest.mark.slow

_EXPECTED_LEAN4_THEOREM = (
    "medium_heavy_nuclear_rhb_dirac_magic_shells_bogoliubov_pairing_"
    "and_ikeda_qrpa_structural_closure"
)


def test_round128_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 quarantine, SymPy 0-res identities, quick convergence, and Lean 4 §110."""
    lean_res = verify_lean4_full_corpus_tier_audit()
    assert lean_res.total_axiom_targets >= 118
    assert lean_res.tier1_count >= 54
    assert lean_res.tier2_count == 64
    assert lean_res.zero_sorry_verified
    assert lean_res.allowed_axioms_only
    assert _EXPECTED_LEAN4_THEOREM in lean_res.tier1_domain_structural_theorems

    smoke = verify_l7321_fast_smoke()
    assert smoke["all_passed"]
    assert smoke["guard0_quarantine"]["quarantine_clean"]
    assert smoke["lean4_sec110"]["sec110_clean"]
    assert smoke["pillar1"]["all_symbolic_passed"]
    assert smoke["pillar1"]["n_symbolic_passed"] == 7
    assert smoke["pillar2"]["pillar2_passed"]
    assert smoke["pillar3"]["pillar3_passed"]
    assert smoke["pillar4"]["pillar4_passed"]


def test_round128_l7321_u11_full_medium_heavy_nuclear_rhb_magic_shells_and_qrpa_rprocess_closure() -> None:
    """Verify full Round 128 U-11 closure across Pillars 1-4 and NG-IV.180a/b obstructions."""
    res = verify_l7321_full_closure(quick=False)
    assert res["all_passed"]

    g0 = res["guard0_quarantine"]
    assert g0["quarantine_clean"]
    assert g0["forbidden_imports"] == []
    assert g0["pure_bu_violations"] == []
    assert g0["n_pure_bu_functions"] >= 8

    l110 = res["lean4_sec110"]
    assert l110["sec110_clean"]
    assert l110["n_print_axioms"] >= 118

    p1 = res["pillar1"]
    assert p1["all_symbolic_passed"]
    assert p1["n_symbolic_passed"] == 7

    p2 = res["pillar2"]
    assert p2["pillar2_passed"]
    assert p2["edf_sat_err"] < 1.0e-13
    assert p2["edf_p_err"] < 1.0e-10
    assert p2["edf_k0_err"] < 1.0e-8
    assert 3.95 <= p2["p_numerov_23"] <= 4.05
    assert p2["numerov_errs"][2] < 1.0e-9
    assert p2["p_rhb_nr"] >= 3.5
    assert p2["rhb_nr_drift"] < 1.0e-5
    assert p2["rhb_sh_drift"] < 5.0e-3
    for m_num in (2, 8, 20, 28, 50, 82, 126):
        assert p2["dirac_magic_norm"][m_num] > 0.15
    for m_so in (28, 50, 82, 126):
        assert p2["foil_so_norm"][m_so] < 5.0e-4
    assert p2["b_pair_gain_24"] > 0.0
    assert p2["d3_pair_bu"] > 100.0 * max(1.0e-10, abs(p2["d3_hartree_bu"]))
    assert p2["stiff_skin_inflation_ratio"] > 1.25

    p3 = res["pillar3"]
    assert p3["pillar3_passed"]
    assert p3["max_ikeda_err"] < 1.0e-9
    assert p3["max_symp_err"] < 1.0e-10
    assert p3["pb208_gtgr_shift_over_hw0"] > 0.0
    assert p3["pb208_cent_shift_over_hw0"] > 0.0
    assert p3["ni78_rate_suppression"] > 10.0
    assert p3["f0_gl_drift"] < 1.0e-11
    assert p3["drip_crossed"]

    p4 = res["pillar4"]
    assert p4["pillar4_passed"]
    assert p4["max_rch_rel_err"] <= 0.03
    assert p4["max_ea_rel_err"] <= 0.16
    assert p4["min_magic_gap_mev"] >= 1.75
    assert p4["prex2_sigma"] <= 1.5
    assert p4["r3b_sigma"] <= 1.5
    assert 1.0 <= p4["d3_ca43_mev"] <= 2.0
    assert abs(p4["d3_ca43_unpaired_mev"]) < 0.02
    assert p4["s2n_ca60_mev"] > 0.0
    assert p4["lam_n_ca60_mev"] < 0.0
    assert p4["s2n_ca62_mev"] < 0.0
    assert p4["lam_n_ca62_mev"] > 0.0
    assert 605.0 <= p4["t_half_n_s"] <= 630.0
    assert 14.0 <= p4["pb208_gtgr_corr_mev"] <= 21.5
    assert p4["pb208_gtgr_corr_mev"] > p4["pb208_gtgr_uncorr_mev"] + 4.0
    assert p4["ni78_thalf_uncorr_ms"] < 20.0
    assert 50.0 <= p4["ni78_thalf_corr_ms"] <= 600.0
    assert p4["cd130_thalf_corr_ms"] > p4["cd130_thalf_uncorr_ms"]
