"""Pytest suite for Round 127 (`U-06` -> `L7.3.20` & `L7.3.20a_NOGO`, Core Lean 4 §109):
Dynamical Semiclassical Hawking Evaporation (`M >> M_Pl`), Unruh Bogoliubov Spectra &
KMS Thermal Response, Smooth Collapse & Curved-`T_Vor` Hadamard `<T_{mu nu}>` Regularity vs.
Static Boulware Singularity (`NG-IV.179a`), Dispersive Sonic-Horizon Universality (`d_K -> 0`),
Redheffer Stretched-Horizon `(3+1)D` Greybody Luminosities vs. Lossless Mirror Foil (`NG-IV.179b`),
Vaidya-Page Back-Reaction, and Quarantined `1 M_sun` / `GW250114` / `PBH` / Lab-Unruh / `BEC`.
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit
from pft5.dag_round127_u06_dynamical_hawking_evaporation_unruh_effect_and_hadamard_stress_closure import (
    verify_l7320_fast_smoke,
    verify_l7320_full_closure,
)

pytestmark = pytest.mark.slow

_EXPECTED_LEAN4_THEOREM = (
    "dynamical_hawking_unruh_bogoliubov_hadamard_stress_and_redheffer_"
    "greybody_structural_closure"
)
_CHI_CRIT_BU = 0.631623
_R_EL_VPFT_BU = ((3.0 - 4.0 * _CHI_CRIT_BU) / (3.0 + 4.0 * _CHI_CRIT_BU)) ** 2


def test_round127_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 quarantine, SymPy 0-res identities, quick convergence, and Lean 4 §109."""
    lean_res = verify_lean4_full_corpus_tier_audit()
    assert lean_res.total_axiom_targets >= 117
    assert lean_res.tier1_count >= 53
    assert lean_res.tier2_count == 64
    assert lean_res.zero_sorry_verified
    assert lean_res.allowed_axioms_only
    assert _EXPECTED_LEAN4_THEOREM in lean_res.tier1_domain_structural_theorems

    smoke = verify_l7320_fast_smoke()
    assert smoke["all_passed"]
    assert smoke["guard0_quarantine"]["quarantine_clean"]
    assert smoke["lean4_sec109"]["sec109_clean"]
    assert smoke["pillar1"]["all_symbolic_passed"]
    assert smoke["pillar1"]["n_symbolic_passed"] == 7
    assert smoke["pillar2"]["pillar2_passed"]
    assert smoke["pillar3"]["pillar3_passed"]
    assert smoke["pillar4"]["pillar4_passed"]


def test_round127_l7320_u06_full_dynamical_hawking_unruh_and_hadamard_closure() -> None:
    """Verify full Round 127 U-06 closure across Pillars 1-4 and NG-IV.179a/b obstructions."""
    res = verify_l7320_full_closure(quick=False)
    assert res["all_passed"]

    g0 = res["guard0_quarantine"]
    assert g0["quarantine_clean"]
    assert g0["forbidden_imports"] == []
    assert g0["pure_bu_violations"] == []
    assert g0["n_pure_bu_functions"] >= 7

    l109 = res["lean4_sec109"]
    assert l109["sec109_clean"]
    assert l109["n_print_axioms"] >= 117

    p1 = res["pillar1"]
    assert p1["all_symbolic_passed"]
    assert p1["n_symbolic_passed"] == 7

    p2 = res["pillar2"]
    assert p2["pillar2_passed"]
    assert p2["unruh_bose_finest_err"] < 1.0e-10
    assert p2["unruh_fermi_finest_err"] < 1.0e-10
    assert p2["unruh_delta_indep_err"] < 1.0e-9
    assert p2["kms_commutator_err"] < 1.0e-10
    assert p2["pauli_anticomm_err"] < 1.0e-9
    assert p2["p_unruh_bose_12"] >= 3.95
    assert p2["p_unruh_fermi_12"] >= 3.95
    assert p2["boulware_static_minkowski_exc"] < 1.0e-12
    assert p2["p12_vor_rk4"] >= 3.95
    assert p2["p23_vor_rk4"] >= 3.95
    assert p2["vor_j_conservation_res"] < 1.0e-7
    assert 3.8 <= p2["dk_quadratic_scaling_ratio"] <= 4.2
    assert p2["rel_dev_dk_00375"] < 1.0e-3

    p3 = res["pillar3"]
    assert p3["pillar3_passed"]
    assert p3["p_rw_23"] >= 3.95
    assert p3["max_rw_unitarity_err"] < 1.0e-10
    assert p3["rel_page_l0"] < 0.02
    assert p3["rel_page_l1"] < 0.01
    assert p3["rel_page_l2"] < 0.01
    assert (1.0 - _R_EL_VPFT_BU) < p3["vpft_ratio_s0"] < 1.0
    assert (1.0 - _R_EL_VPFT_BU) < p3["vpft_ratio_s1"] < 1.0
    assert (1.0 - _R_EL_VPFT_BU) < p3["vpft_ratio_s2"] < 1.0
    assert p3["mirror_foil_shutdown"]
    assert p3["sandwich_ok"]
    assert p3["bd_finest_err"] < 1.0e-10
    assert p3["bd_wronsk_err"] < 1.0e-7
    assert p3["p_bd_23"] >= 3.95
    assert p3["beta2_static_foil"] < 1.0e-15
    assert p3["boltzmann_deep_rel_dev"] < 1.0e-3
    assert p3["vaidya_finest_err"] < 1.0e-10
    assert p3["p_vaidya_23"] >= 3.95
    assert p3["t_hawking_end_over_init"] > 2.0

    p4 = res["pillar4"]
    assert p4["pillar4_passed"]
    assert 6.0e-8 <= p4["t_h_1msun_k"] <= 6.4e-8
    assert 1.0e66 <= p4["tau_1msun_yr"] <= 5.0e67
    assert 5.0e-10 <= p4["t_h_gw250114_k"] <= 1.2e-9
    assert p4["t_h_over_t_cmb_gw250114"] < 1.0e-9
    assert 4.0e11 <= p4["m_star_pbh_kg"] <= 7.0e11
    assert 0.39 <= p4["t_unruh_low_k"] <= 0.42
    assert 3.9 <= p4["t_unruh_high_k"] <= 4.2
    assert p4["uv_bec_ratio_sq"] < 1.0e-57
