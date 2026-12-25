"""Tests for Round 123 (U-04 -> L6.4.13 & L6.4.13a_NOGO, Core Lean 4 §105):
Precision Atomic Wave Functions — Core-Regular Radial Dirac-Coulomb BVP with L6.1.2 /
Kamchatnov-Hopf F_B(Q^2), CREMA mu-p/mu-d 2S-2P Lamb Shift & Zemach Moments, MuSEUM Mu/Ps 1S HFS,
N >= 3 Closed-Shell He-Ne Relativistic DHF Exchange vs. Naive Hartree Bias (NG-IV.175b),
and Supercritical Z > 137 / Z > 173 Continuum Diving (NG-IV.175a).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import (
    _run_lean4_kernel_verification,
    verify_lean4_full_corpus_tier_audit,
)
from pft5.dag_round123_u04_atomic_dirac_kamchatnov_hopf_dhf_and_supercritical_closure import (
    verify_l6413_fast_smoke,
    verify_l6413_full_closure,
)

pytestmark = pytest.mark.slow

_SEC105_THEOREM = (
    "core_dirac_frobenius_regularity_kamchatnov_hopf_moments_dhf_"
    "fock_self_interaction_and_supercritical_diving_structural_closure"
)


def test_round123_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l6413_fast_smoke()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["n_pure_bu_functions_audited"] >= 6

    lp = res["lean4_sec105_presence"]
    assert lp["sec105_theorem_present"] is True
    assert lp["sec105_in_print_axioms"] is True
    assert lp["sec105_header_present"] is True
    assert lp["zero_sorry"] is True
    assert lp["n_print_axioms"] >= 113

    p1 = res["pillar1_symbolic"]
    assert p1["kh_fourier_and_r2_ok"] is True
    assert p1["v_sol_poisson_and_origin_ok"] is True
    assert p1["zemach_exact_ratio_ok"] is True
    assert p1["mixed_skyrme_pn_sum_rule_ok"] is True
    assert p1["frobenius_regularity_vs_coulomb_collapse_ok"] is True
    assert p1["uehling_contact_asymptote_ok"] is True
    assert p1["arnowitt_recoil_equal_mass_limit_ok"] is True
    assert p1["positronium_karplus_klein_7_over_12_ok"] is True
    assert p1["grant_dhf_wigner3j_exchange_ok"] is True
    assert p1["dhf_fock_self_interaction_cancellation_ok"] is True

    kres = _run_lean4_kernel_verification()
    assert int(kres["returncode"]) == 0
    assert set(kres["axiom_map"][_SEC105_THEOREM]).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.total_axiom_targets >= 113
    assert tier.tier1_count >= 49
    assert tier.tier2_count == 64
    assert _SEC105_THEOREM in tier.tier1_domain_structural_theorems


def test_round123_l6413_u04_full_atomic_dirac_dhf_and_supercritical_diving_closure() -> None:
    res = verify_l6413_full_closure()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_symbolic_passed"] is True

    p2 = res["pillar2_pure_bu_dirac_uehling_diving"]
    assert p2["pillar2_passed"] is True
    assert 3.75 <= p2["p_dirac_1s"] <= 4.35
    assert p2["drift_1s"] < 1.0e-11
    fs_1s, fs_2s, fs_2p12, fs_2p32 = p2["fs_hierarchy"]
    assert fs_1s > fs_2s > fs_2p12 > fs_2p32 > 0.0
    assert 0.95 <= p2["fd_ratio_zeta005"] <= 1.05
    assert 3.75 <= p2["p_sub110"] <= 4.35
    assert p2["drift_sub110"] < 1.0e-9
    assert 3.75 <= p2["p_zcr"] <= 4.35
    assert p2["drift_zcr"] < 1.0e-8
    assert 2.6 <= p2["diving_zeta135"]["phase_jump_rad"] <= 3.4
    assert 3.75 <= p2["p_uehl"] <= 4.35
    assert p2["drift_uehl"] < 1.0e-9

    p3 = res["pillar3_pure_bu_dhf"]
    assert p3["pillar3_passed"] is True
    assert p3["h_self_int_err"] < 1.0e-7
    assert p3["h_hartree_si_bias"] > 0.18
    assert p3["ne_2p_so_split_eh"] > 0.004
    assert p3["atoms"]["He"]["basis_drift"] < 1.0e-5
    assert p3["atoms"]["Be"]["basis_drift"] < 1.0e-4
    assert p3["atoms"]["Ne"]["basis_drift"] < 1.0e-3
    assert p3["atoms"]["Ne"]["hartree_si_bias"] > 10.0

    p4 = res["pillar4_quarantined_empirical"]
    assert p4["pillar4_passed"] is True
    assert p4["mup_sigma_vpft"] < 10.0
    assert p4["mup_sigma_legacy_nogo"] > 100.0
    assert p4["mud_sigma_vpft"] < 10.0
    assert p4["mu_hfs_ppm"] < 5.0
    assert p4["mu_core_shift_hz"] < 5.0
    assert p4["ps_hfs_ppm"] < 100.0
    assert p4["he_rel_err"] < 2.0e-4
    assert p4["be_rel_err"] < 2.0e-4
    assert p4["ne_rel_err"] < 2.0e-4
    assert p4["dhf_variational_upper"] is True
    assert 169.0 < p4["z_cr_sph"] < 172.0
    assert 172.0 < p4["z_cr_2c"] < 174.5
    assert p4["gam_178_kev"] > 0.1
    assert p4["gam_184_kev"] > 1.0
