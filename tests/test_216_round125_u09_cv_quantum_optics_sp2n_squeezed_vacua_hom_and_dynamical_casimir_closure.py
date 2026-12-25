"""Pytest suite for Round 125 (`U-09` -> `L6.3.5` & `L6.3.5a_NOGO`, Core Lean 4 §107):
Continuous-Variable Quantum Optics (`Sp(2N, R)` Squeezed Vacua, Hong-Ou-Mandel Bunching,
Standalone `T_Vor` Symanzik `r_1 = 2` Zero-Birefringence, and Moving-Collar Dynamical Casimir Effect).
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit
from pft5.dag_round125_u09_cv_quantum_optics_sp2n_squeezed_vacua_hom_and_dynamical_casimir_closure import (
    verify_l635_fast_smoke,
    verify_l635_full_closure,
)

pytestmark = pytest.mark.slow

_EXPECTED_LEAN4_THEOREM = (
    "cv_quantum_optics_sp2n_bogoliubov_squeezing_hom_destructive_bunching_"
    "and_tvor_symanzik_dynamical_casimir_structural_closure"
)
_SYMANZIK_ZETA4_ISO = 2.0 / 9.0
_UNIMPROVED_R3_BIREF_110 = 1.0 / 12.0


def test_round125_fast_algebraic_and_lean4_smoke() -> None:
    """Verify Guard 0 quarantine, SymPy 0-res identities, quick convergence, and Lean 4 §107."""
    lean_res = verify_lean4_full_corpus_tier_audit()
    assert lean_res.total_axiom_targets >= 115
    assert lean_res.tier1_count >= 51
    assert lean_res.tier2_count == 64
    assert lean_res.zero_sorry_verified
    assert lean_res.allowed_axioms_only
    assert _EXPECTED_LEAN4_THEOREM in lean_res.tier1_domain_structural_theorems

    smoke = verify_l635_fast_smoke()
    assert smoke["all_passed"]
    assert smoke["guard0_quarantine"]["quarantine_clean"]
    assert smoke["lean4_sec107"]["sec107_clean"]
    assert smoke["pillar1"]["all_symbolic_passed"]
    assert smoke["pillar1"]["n_symbolic_passed"] == 7
    assert smoke["pillar2"]["pillar2_passed"]
    assert smoke["pillar3"]["pillar3_passed"]
    assert smoke["pillar4"]["pillar4_passed"]


def test_round125_l635_u09_full_cv_quantum_optics_sp2n_hom_and_dynamical_casimir_closure() -> None:
    """Verify full Round 125 U-09 closure across Pillars 1-4 and NG-IV.177a/b obstructions."""
    res = verify_l635_full_closure(quick=False)
    assert res["all_passed"]

    g0 = res["guard0_quarantine"]
    assert g0["quarantine_clean"]
    assert g0["forbidden_imports"] == []
    assert g0["pure_bu_violations"] == []
    assert g0["n_pure_bu_functions"] >= 5

    l107 = res["lean4_sec107"]
    assert l107["sec107_clean"]
    assert l107["n_print_axioms"] >= 115

    p1 = res["pillar1"]
    assert p1["all_symbolic_passed"]
    assert p1["n_symbolic_passed"] == 7

    p2 = res["pillar2"]
    assert p2["pillar2_passed"]
    assert p2["nilp1_max"] < 1.0e-13
    assert p2["nilp2_max"] < 1.0e-13
    assert p2["gauge_max_r2"] < 1.0e-13
    assert p2["opt_min_w2_r2"] > 1.3
    assert p2["zeta4_r2_max_err"] < 1.0e-6
    assert p2["biref_r2_110"] < 1.0e-9
    assert abs(p2["biref_r3_110"] - _UNIMPROVED_R3_BIREF_110) < 1.0e-6
    assert p2["min_inst_eig"] > 0.01
    assert 1.98 <= p2["p_cayley"] <= 2.02
    assert p2["fine_err"] < 0.01
    assert p2["rich_err"] < 5.0e-4
    assert p2["symp_err_24"] < 1.0e-12
    assert p2["williamson_err"] < 1.0e-12
    assert p2["n_dce_acoustic"] > 0.35
    assert p2["opt_over_ac_ratio"] < 1.0e-4
    assert p2["lam_min_2sig_ac"] < 0.45
    assert p2["n_dce_static"] < 1.0e-13
    assert p2["n_dce_rwa_foil"] == 0.0
    assert p2["euler_symp_breach"] > 0.05

    p3 = res["pillar3"]
    assert p3["pillar3_passed"]
    assert p3["hom_simpson_fine_err"] < 1.0e-7
    assert 3.98 <= p3["p_hom_23"] <= 4.02
    assert abs(p3["p11_qm_r2_dip"]) < 1.0e-15
    assert abs(p3["vis_hom_qm_r2"] - 1.0) < 1.0e-15
    assert abs(p3["vis_hom_cl_foil"] - 0.5) < 1.0e-12
    assert p3["p11_r3_mid"] > 0.05
    assert p3["vis_hom_r3_foil"] < 0.90
    assert p3["max_tmsv_symp_err"] < 1.0e-14
    assert p3["max_fock_norm_err"] < 1.0e-12
    assert p3["max_fock_mean_err"] < 1.0e-10
    assert p3["duan_r1_lossy_085"] < 1.0
    assert p3["log_neg_r1_lossless"] > 2.8
    assert p3["log_neg_r173_lossy_0975"] > 2.7

    p4 = res["pillar4"]
    assert p4["pillar4_passed"]
    assert p4["vahl_pull_sigma"] < 1.0e-10
    assert p4["classical_0db_excl_sigma"] == 150.0
    assert p4["dphi_ligo_uv_rad"] < 1.0e-40
    assert p4["v_ligo_ratio"] == 1.0
    assert p4["vis_hom_vpft"] > 0.995
    assert p4["n_squid_peak"] > 0.01
    assert p4["duan_squid"] < 2.0
    assert p4["dpsi_ixpe_r2"] == 0.0
    assert p4["dpsi_lhaaso_r2"] == 0.0
    assert p4["dpsi_lhaaso_r3"] > 1.0e14
    assert p4["dt_lhaaso_uv_s"] < 1.0e-12
