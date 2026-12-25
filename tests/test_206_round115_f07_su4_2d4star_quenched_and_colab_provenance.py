"""Targeted pytest verification suite for Frontier F-07 (L5.2.27 & L5.2.27a_NOGO,
Round 115, Core Lean 4 §97):
Quenched 4D SU(4)_c 2D_4^* Symanzik (1, -1/12) lattice gauge theory across 8^4, 12^4, 16^4,
RK3 Wilson flow, clover topological susceptibility chi_top, 12-bond Wilson-Dirac meson spectroscopy,
NG-IV.167a/b no-go closures executed on Google Colab NVIDIA L4 with SHA-256 & Google Drive
VPFT_Drive_Data provenance verification.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round115_su4_2d4star_quenched_wilson_flow_chitop_and_meson_closure import (
    verify_l5227_fast_smoke,
    verify_l5227_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC97_THEOREM = (
    "su4_2d4star_parseval_frame_symanzik_clover_o4_cancellation_and_bogomolnyi_structural_closure"
)
_L5227_ID = (
    "L5.2.27_QUENCHED_4D_SU4_2D4STAR_SYMANZIK_WILSON_FLOW_STRING_TENSION_CHITOP_AND_MESON_SPECTROSCOPY_CLOSURE"
)
_L5227_NOGO_ID = (
    "L5.2.27a_NOGO_UNCOOLED_DISLOCATION_BETA16_TOPOLOGICAL_FREEZING_AND_SINGLE_SPECIES_QHOPFION_COLEMAN_INSTABILITY"
)


def test_round115_fast_algebraic_and_lean4_smoke() -> None:
    """Pure-BU smoke check for AST quarantine, Lean 4 §97 presence, Pillars 1-3, & ProofDAG status."""
    res = verify_l5227_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 6

    lc = res["lean4_sec97"]
    assert lc["passed"] is True
    assert lc["decl_present"] is True
    assert lc["print_axioms_present"] is True
    assert lc["sec97_header_present"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 105

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["parseval_ok"] is True
    assert p1["f4_isotropy_ok"] is True
    assert p1["symanzik_unique_ok"] is True
    assert p1["casimir_ok"] is True
    assert p1["bogomolnyi_ok"] is True
    assert p1["beta_su4_ok"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["sym_improvement_ratio"] > 2.5
    assert 2.7 <= p2["p_wf"] <= 3.4
    assert p2["mono_wf"] is True
    assert p2["ng166a_bias_ratio"] > 2.0

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["g5_herm_err"] < 1.0e-13
    assert p3["os_positivity_ok"] is True
    assert p3["hierarchy_ok"] is True
    assert p3["ng166b_ok"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L5227_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L5227_NOGO_ID].effective_status == "NOGO_MILESTONE"


def test_round115_l5227_f07_full_su4_2d4star_quenched_and_colab_provenance() -> None:
    """Full 4-pillar Frontier F-07 verification + live Core Lean 4 §97 kernel & Tier-1 audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l5227_full_closure(quick=False)
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["sym_improvement_ratio"] > 2.5
    assert 2.7 <= p2["p_wf"] <= 3.4
    assert p2["unit_err"] < 1.0e-12
    assert p2["det_err"] < 1.0e-12
    assert p2["ng166a_bias_ratio"] > 2.0

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["g5_herm_err"] < 1.0e-13
    assert p3["cg_res"] < 1.0e-9
    assert p3["os_positivity_ok"] is True
    assert p3["hierarchy_ok"] is True
    assert p3["single_V_col_min"] > 1.05
    assert p3["single_A_col_min"] > 1.02
    assert p3["two_A_stable"] is True
    assert 4.5 <= p3["R_dm_b_2V_ksrf"] <= 6.2
    assert p3["drift_2V_fine"] < 1.0e-2

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["gpu_model"] == "NVIDIA L4"
    assert p4["fp_precision"] == "float64/complex128"
    assert p4["n_gates_true"] == 12
    assert p4["sha256_valid"] is True
    assert (
        p4["checkpoint_sha256"]
        == "7f5120bd1468825bab486a5217cab0395a53e158d298a1f3a240298023fe162f"
    )
    assert p4["drive_provenance_valid"] is True
    assert 3.5 <= p4["p_bloch"] <= 4.5
    assert p4["c2_tri_wls_16"] > 0.0
    assert p4["c2_rho_wls_16"] < 0.0
    assert 2.7 <= p4["p_wf"] <= 3.3
    assert p4["sigma4_16"] > 0.03
    assert p4["fv_drift_12_vs_16"] < 0.05
    assert p4["polyakov_abs_16"] < 0.08
    assert 0.65 <= p4["scaling_ratio_16"] <= 1.35
    assert p4["chi_top_t50_16"] > 0.0
    assert 0.14 <= p4["kappa_chi_16"] <= 0.28
    assert p4["rms_sector_err_t0_16"] > 3.0 * p4["rms_int_dev_t50_16"]
    assert p4["ng166a_b16_frozen_chi"] < 1.0e-8
    assert p4["g5_herm_err"] < 1.0e-12
    assert p4["single_V_col_min"] > 1.05
    assert p4["single_A_col_min"] > 1.02
    assert p4["omega_c_h2_enclosed"] is True

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC97_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.forbidden_axiom_violations == ()
    assert tier.total_axiom_targets >= 105
    assert tier.tier1_count >= 41
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
    assert _LEAN4_SEC97_THEOREM in set(tier.tier1_domain_structural_theorems)
