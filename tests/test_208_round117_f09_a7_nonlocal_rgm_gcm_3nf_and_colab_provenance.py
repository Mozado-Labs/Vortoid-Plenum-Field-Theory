"""Targeted pytest verification suite for Frontier F-09 (L7.3.17 & L7.3.17a_NOGO,
Round 117, Core Lean 4 §99):
Fully nonlocal 7-nucleon antisymmetrized RGM/GCM Slater exchange kernels across 539/809/1079,
30-triad 6D spherical Gauss-Legendre N2LO Fujita-Miyazawa 2pi-3NF & 5-channel Schur doorway,
outgoing Coulomb Hankel scattering S_34(0) / C_ANC^2 / S_{t alpha}(0), 3-grid IRK4 BBN, &
NG-IV.169a/b no-go closures executed on Google Colab Tesla T4 with SHA-256 & Google Drive
VPFT_Drive_Data provenance verification.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round117_f09_a7_nonlocal_rgm_gcm_3nf_and_colab_provenance import (
    verify_l7317_fast_smoke,
    verify_l7317_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC99_THEOREM = (
    "seven_nucleon_slater_rgm_pauli_kernel_parity_majorana_splitting_and_n2lo_2pi_3nf_spin_orbit_structural_closure"
)
_L7317_ID = (
    "L7.3.17_NONLOCAL_SEVEN_NUCLEON_SLATER_RGM_GCM_EXCHANGE_6D_FUJITA_MIYAZAWA_2PI_3NF_PERIPHERAL_ANC_S34_AND_IRK4_BBN_CLOSURE"
)
_L7317_NOGO_ID = (
    "L7.3.17a_NOGO_PARITY_BLIND_LOCAL_KNOCKON_2S_INTRUDER_RESONANCE_UNSCREENED_YUKAWA_FOCK_COLLAPSE_AND_2N_ONLY_SO_COMPRESSION"
)


def test_round117_fast_algebraic_and_lean4_smoke() -> None:
    """Pure-BU smoke check for AST quarantine, Lean 4 §99 presence, Pillars 1-3, & ProofDAG status."""
    res = verify_l7317_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 6

    lc = res["lean4_sec99"]
    assert lc["passed"] is True
    assert lc["sec99_header_present"] is True
    assert lc["decl_present"] is True
    assert lc["print_axioms_present"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 107

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["mu_zero_ok"] is True
    assert p1["mu34_ok"] is True
    assert p1["majorana_ratio"] == 2.0
    assert p1["bs_positivity_ok"] is True
    assert p1["s7_ok"] is True
    assert p1["n_s7_perms"] == 5040
    assert p1["n_s7_rows"] == 15
    assert p1["fock_ok"] is True
    assert p1["chew_low_ok"] is True
    assert p1["chew_low_ratio"] == 10.0

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["pauli_zero_max"] < 1.0e-11
    assert p2["max_n_op_diff"] < 1.0e-10
    assert p2["diff_gcm_rgm"] < 5.0e-3
    assert 1.75 <= p2["p_rgm"] <= 2.30
    assert p2["nodes_scr"] == 1
    assert p2["ovlp_0p_scr"] < 1.0e-12
    assert p2["ng169b_overbind_ratio"] > 3.5
    assert p2["ng169b_2n_so_ratio"] < 0.45

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["eb_rgm"] < 0.0
    assert p3["max_im_tan"] < 1.0e-12
    assert p3["delta0_low_rad"] < 0.0
    assert p3["delta0_high_rad"] < 0.0
    assert p3["ng169a_local_peak_ratio"] > 2.5
    assert 0.0 < p3["rgm_offres_ratio"] <= 1.05
    assert 3.85 <= p3["p_irk4"] <= 4.15
    assert p3["irk4_invariant_err"] < 1.0e-14

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L7317_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L7317_NOGO_ID].effective_status == "NOGO_MILESTONE"


def test_round117_l7317_f09_full_a7_nonlocal_rgm_gcm_3nf_and_colab_provenance() -> None:
    """Full 4-pillar Frontier F-09 verification + live Core Lean 4 §99 kernel & Tier-1 audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l7317_full_closure(quick=False)
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert 1.75 <= p2["p_rgm"] <= 2.30
    assert p2["nodes_scr"] == 1
    assert p2["ovlp_0p_scr"] < 1.0e-12

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["max_im_tan"] < 1.0e-12
    assert 3.85 <= p3["p_irk4"] <= 4.15

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["gpu_model"] == "Tesla T4"
    assert p4["fp_precision"] == "float64/complex128"
    assert p4["n_gates_true"] == 12
    assert p4["sha256_valid"] is True
    assert (
        p4["checkpoint_sha256"]
        == "6bde6ab240a6a20cabe8533bb7420fe2da1a9239657027c160e42cb31271abd3"
    )
    assert p4["drive_provenance_valid"] is True
    assert p4["fine_gcm_diff_mev"] < 0.005
    assert 1.85 <= p4["p_be_rgm"] <= 2.15
    assert 1.85 <= p4["p_li_rgm"] <= 2.15
    assert 1.80 <= p4["p_s34_20"] <= 2.20
    assert p4["drift_6d"] < 1.0e-10
    assert p4["ovlp_0p_be7_hv"] < 1.0e-12
    assert p4["dso_be7_hv"] >= 0.45
    assert p4["max_im_tan_delta"] < 1.0e-12
    assert p4["ng169a_peak_ratio"] > 5.0
    assert p4["rgm_peak_ratio"] <= 1.05
    assert p4["ng169b_unscr_e_be7"] < -40.0
    assert p4["ng169b_2n_dso_be7"] < 0.22
    assert 3.70 <= p4["p_irk4_bbn"] <= 4.10

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC99_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.forbidden_axiom_violations == ()
    assert tier.total_axiom_targets >= 107
    assert tier.tier1_count >= 43
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
    assert _LEAN4_SEC99_THEOREM in set(tier.tier1_domain_structural_theorems)
