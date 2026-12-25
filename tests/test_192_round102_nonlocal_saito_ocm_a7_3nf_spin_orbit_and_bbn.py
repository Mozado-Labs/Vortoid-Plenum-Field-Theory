"""Targeted pytest verification suite for L7.3.16 & L7.3.16a_NOGO
(Round 102, M-04 / F-09, Core Lean 4 §84):
Nonlocal Saito-OCM Pauli Projection, Campi-Bouyssy Slater Knock-On Exchange with
Skyrme-Core Exclusion, Parameter-Free Chew-Low / Kaiser Delta(1232) N2LO
Fujita-Miyazawa 3NF Spin-Orbit Restoration, Compact-Core Numerov Saito Continuum
E1 Capture (S_34), and Actual VPFT-Rate Gamow-Integrated 3-Grid IRK4 BBN Closure.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round102_nonlocal_saito_ocm_a7_3nf_spin_orbit_and_bbn import (
    verify_l7316_fast_smoke,
    verify_l7316_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC84_THEOREM = (
    "saito_ocm_pauli_projection_orthogonality_wildermuth_node_and_3nf_spin_orbit"
)
_L7316_ID = (
    "L7.3.16_NONLOCAL_SAITO_OCM_PAULI_PROJECTION_FUJITA_MIYAZAWA_3NF_SO_AND_VPFT_RATE_BBN_CLOSURE"
)
_L7316_NOGO_ID = (
    "L7.3.16a_NOGO_LOCAL_TF_NODELESS_ANC_STARVATION_AND_2N_ANTITENSOR_SO_COMPRESSION"
)


def test_round102_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §84 presence, and ProofDAG status."""
    res = verify_l7316_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    lc = res["lean4_sec84"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 86

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L7316_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L7316_NOGO_ID].effective_status == "NOGO_MILESTONE"
    assert (
        eval_map["L7.3.13b_EFT_SATURATION_CALIBRATED_RHF_EOS_ECHO_AND_A7_BBN_CONFRONTATION"].effective_status
        == "CONDITIONAL_EFT"
    )


@pytest.mark.slow
def test_round102_l7316_full_3grid_saito_ocm_3nf_so_and_bbn_closure() -> None:
    """Full 4-pillar 3-grid closure + live Lean 4 §84 kernel axiom check for L7.3.16."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l7316_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1_saito_bu"]
    assert p1["passed"] is True
    assert p1["sympy_saito_0res"] is True
    assert 1.90 <= p1["p_saito_bu"] <= 2.15
    assert p1["max_ovlp_0P"] < 1.0e-13
    assert p1["nodes_saito"] == 1
    assert p1["nodes_tf"] == 0
    assert p1["anc_saito_over_tf"] > 2.4

    p2 = res["pillar2_3nf_sympy_bu"]
    assert p2["passed"] is True
    assert p2["res_3nf_sign"] == 0
    assert p2["antitensor_ratio"] == 10

    p3 = res["pillar3_scattering_irk4_bu"]
    assert p3["passed"] is True
    assert p3["max_wronsk_err"] < 1.0e-12
    assert p3["max_scat_ovlp"] < 1.0e-13
    assert 1.90 <= p3["p_eb_saito"] <= 2.15
    assert 1.85 <= p3["p_i2_saito"] <= 2.15
    assert p3["e1_fine_drift"] < 8.0e-3
    assert 3.85 <= p3["p_irk4"] <= 4.15
    assert p3["baryon_cons_err"] < 1.0e-14

    p4 = res["pillar4_quarantined_saito_a7_bbn"]
    assert p4["passed"] is True
    conv = p4["convergence_3grid"]
    assert 1.90 <= conv["p_be_saito"] <= 2.10
    assert 1.90 <= conv["p_li_saito"] <= 2.10
    assert 1.75 <= conv["p_s20_saito"] <= 2.25
    assert conv["max_scat_ovlp_be"] < 1.0e-13

    mods = p4["models"]
    assert mods["NoGo_Saito_2N_Only_SO"]["dso_be7_mev"] < 0.05
    sg = mods["Saito_Gauss_OBEP_FM3NF"]
    ss = mods["Saito_Step_OBEP_FM3NF"]
    assert sg["nodes_be7_32"] == 1 and sg["ovlp_0p_be7"] < 1.0e-13
    assert ss["nodes_be7_32"] == 1 and ss["ovlp_0p_be7"] < 1.0e-13
    assert 0.36 <= sg["dso_be7_mev"] <= 0.50
    assert 0.36 <= sg["dso_li7_mev"] <= 0.52
    assert 0.48 <= sg["s34"]["s34_0_kevb"] <= 0.64
    assert 0.48 <= ss["s34"]["s34_0_kevb"] <= 0.64
    assert p4["s34_boost_over_local_tf"] > 4.0

    bbn = p4["bbn_vpft_rate_irk4"]
    assert bbn["p_yp"] > 3.70
    assert bbn["p_dh_vpft"] > 3.70
    assert bbn["p_li_vpft"] > 3.40
    assert 0.242 < bbn["yp_weak_400"] < 0.252
    assert 2.3e-5 < bbn["dh_vpft"] < 2.8e-5
    assert bbn["li7_over_h_sbbn_ref"] < bbn["li7_over_h_vpft_gauss_eps0"] < bbn["li7_over_h_vpft_gauss_eps05"] < bbn["li7_over_h_vpft_gauss"]
    assert 4.0e-10 <= bbn["li7_over_h_vpft_gauss_eps05"] <= 7.5e-10
    assert 4.0e-10 <= bbn["li7_over_h_vpft_gauss"] <= 1.35e-9

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC84_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 22
    assert tier.tier2_count == 64
