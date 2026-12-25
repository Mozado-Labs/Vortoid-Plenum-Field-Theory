"""Tests for Round 121 (U-01 + U-10 -> L5.2.28 & L5.2.28a_NOGO, Core Lean 4 §103):
Custodial P_LR MCHM5 Z -> b_L bbar_L & Oblique (S, T), Exact Composite Low-Energy Higgs
Determinant Theorem, Pati-Salam P_q/P_l Aligned FCNC & Barr-Zee EDM Suppression (NG-IV.173a/b),
Global EWPO + 7-Channel Higgs Fit, and 3-Grid RK4 Low-Q^2 Weak-Mixing Running.
"""
from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import (
    _run_lean4_kernel_verification,
    verify_lean4_full_corpus_tier_audit,
)
from pft5.dag_round121_u01_u10_mchm5_fcnc_edm_ewpo_and_low_q2_weak_closure import (
    verify_l5228_fast_smoke,
    verify_l5228_full_closure,
)

pytestmark = pytest.mark.slow

_SEC103_THEOREM = (
    "custodial_plr_mchm5_zbb_low_energy_higgs_det_aligned_fcnc_edm_"
    "and_low_q2_weak_running_structural_closure"
)


def test_round121_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l5228_fast_smoke()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["n_pure_bu_functions_audited"] >= 5

    lp = res["lean4_sec103_presence"]
    assert lp["sec103_theorem_present"] is True
    assert lp["sec103_in_print_axioms"] is True
    assert lp["sec103_header_present"] is True
    assert lp["zero_sorry"] is True
    assert lp["n_print_axioms"] >= 111

    p1 = res["pillar1_symbolic"]
    assert p1["mchm5_zbb_zero"] is True
    assert p1["mchm4_zbb_nogo_pos"] is True
    assert p1["rho0_custodial_ok"] is True
    assert p1["let_5plus1_ok"] is True
    assert p1["let_5plus1_indep"] is True
    assert p1["let_5plus5_ok"] is True
    assert p1["let_5plus5_indep"] is True
    assert p1["pq_pl_orthogonality_ok"] is True
    assert p1["collinear_fcnc_zero"] is True
    assert p1["collinear_edm_zero"] is True
    assert p1["strong_cp_open_zero"] is True
    assert p1["ddim_identity_zero"] is True

    kres = _run_lean4_kernel_verification()
    assert int(kres["returncode"]) == 0
    assert set(kres["axiom_map"][_SEC103_THEOREM]).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.total_axiom_targets >= 111
    assert tier.tier1_count >= 47
    assert tier.tier2_count == 64
    assert _SEC103_THEOREM in tier.tier1_domain_structural_theorems


def test_round121_l5228_u01_u10_full_mchm5_fcnc_edm_ewpo_and_low_q2_weak_closure() -> None:
    res = verify_l5228_full_closure()
    assert res["all_passed"] is True
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_symbolic_passed"] is True

    p2 = res["pillar2_pure_bu_fcnc_edm"]
    assert p2["pillar2_passed"] is True
    assert 3.85 <= p2["p_s0"] <= 4.15
    assert 3.85 <= p2["p_d0p"] <= 4.15
    assert 3.85 <= p2["p_bz"] <= 4.15
    assert p2["s0_err_finest"] < 1.0e-9
    assert p2["d0p_err_finest"] < 1.0e-9
    assert p2["bz_err_finest"] < 1.0e-9
    assert p2["theta_q_open"] < 1.0e-14
    assert p2["kaon_lr_suppression"] > 1.0e4
    assert p2["edm_dipole_suppression"] > 1.0e8

    p3 = res["pillar3_pure_bu_ewpo_lowq2"]
    assert p3["pillar3_passed"] is True
    assert 3.85 <= p3["p_ls"] <= 4.15
    assert p3["ls_err_finest"] < 1.0e-7
    assert p3["uv_diff"] < 1.0e-11
    assert abs(p3["dg_lb_tree_mchm5"]) < 1.0e-14
    assert p3["dg_lb_mchm4_nogo"] > 3.0e-3
    assert p3["dt_ferm_bu"] > 0.10
    assert p3["dt_fourplet_nogo"] < -0.10
    assert 3.70 <= p3["p_rk4"] <= 4.35
    assert p3["rk4_err_finest"] < 1.0e-10
    assert p3["delta_sw2_ir_bu"] > 0.0070
    assert p3["delta_sw2_rho_mix"] < 3.0e-5

    p4 = res["pillar4_quarantined_empirical"]
    assert p4["pillar4_passed"] is True
    assert p4["im_c4_sd_vpft"] < 1.0e-18
    assert p4["im_c4_sd_anarchic_nogo"] > 1.0e-14
    assert p4["kl_mue_br_vpft"] < 1.0e-44
    assert p4["mu_egamma_br_vpft"] < 1.0e-30
    assert p4["de_vpft_ecm"] < 1.0e-33
    assert p4["de_anarchic_nogo_ecm"] > 1.0e-26
    assert p4["dn_vpft_ecm"] < 1.0e-30
    assert p4["chi2_st_vpft"] < 5.99
    assert p4["chi2_st_noncust_nogo"] > 500.0
    assert p4["chi2_st_fourplet_nogo"] > 25.0
    assert p4["z_mchm4_nogo"] > 7.0
    assert p4["mw_pull_pdg"] < 2.0
    assert p4["gamma_z_pull"] < 1.0
    assert p4["chi2_higgs_per_dof"] < 0.70
    assert p4["qw_cs_pull"] < 1.0
    assert p4["qw_p_pull"] < 1.0
    assert p4["e158_pull"] < 1.0
    assert p4["coherent_pull"] < 1.0
