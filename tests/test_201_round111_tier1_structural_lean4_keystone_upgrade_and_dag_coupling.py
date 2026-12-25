"""Targeted pytest verification suite for L0.0.6 & L0.0.6a_NOGO
(Round 111, Step 4 / Tier-1 Structural Lean 4 Keystone Upgrades Across 6 Domains,
9 ProofDAG Keystone Nodes L0 -> L8 & Formal Corpus Spine Closure, Core Lean 4 §93).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round111_tier1_structural_lean4_keystone_upgrade_and_dag_coupling import (
    verify_l006_fast_smoke,
    verify_l006_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC93_THEOREMS: tuple[str, ...] = (
    "vpft0_five_primitive_independence_and_bloch_selfdual_cone_structural_closure",
    "skyrme_derrick_virial_convexity_and_buckingham_pi_rank1_kernel_structural_closure",
    "reflection_positive_arbitrary_n_gram_and_b4_kms_isotropy_structural_closure",
    "pati_salam_4x4_projector_algebra_georgi_jarlskog_and_sin2_weinberg_structural_closure",
    "spin10_16weyl_all_anomaly_cancellation_and_os_strong_coupling_structural_closure",
    "torsion_24component_irreducible_decomposition_and_weyl_invariance_structural_closure",
    "tier1_structural_keystone_corpus_upgrade_closure",
)
_L006_ID = (
    "L0.0.6_TIER1_STRUCTURAL_LEAN4_KEYSTONE_UPGRADE_AND_L0_TO_L8_FORMAL_SPINE_CLOSURE"
)
_L006_NOGO_ID = (
    "L0.0.6a_NOGO_VACUOUS_ARITHMETIC_WITNESS_MUTATION_BLINDNESS_AND_NON_COMPLEX_TOMOGRAPHY_DEFICIT"
)


def test_round111_fast_algebraic_and_lean4_smoke() -> None:
    """Fast pure-BU AST-quarantine, Lean 4 §93 presence, P1-P3, and ProofDAG status check."""
    res = verify_l006_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 4

    lc = res["lean4_sec93"]
    assert lc["passed"] is True
    assert lc["sec93_header_present"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 101
    assert lc["missing_decls"] == []
    assert lc["missing_prints"] == []
    assert lc["tier2_suffix_hits"] == []
    assert lc["missing_domain_types"] == []

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["canon_anoms_all_zero"] is True
    assert p1["vacuous_literal_mutation_blind"] is True
    assert p1["n_broken_spin10_channels_on_mutation"] >= 4
    assert p1["n_broken_metric_trace_comps_on_flip"] >= 3
    assert p1["sym_C_exact_zero"] is True
    assert p1["sym_R_breach_factored"] is True
    assert p1["sym_H_breach_factored"] is True
    assert p1["si_locked_rank"] == 4
    assert p1["si_locked_v_si_exact"] is True
    assert p1["si_locked_unimodular_gcd"] == 1

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["torsion_ranks"] == (4, 4, 16)
    assert p2["completeness_err"] < 1.0e-13
    assert p2["idempotence_err"] < 1.0e-13
    assert p2["orthogonality_err"] < 1.0e-13
    assert p2["weyl_ax_err"] < 1.0e-13
    assert p2["weyl_ten_err"] < 1.0e-13
    assert p2["weyl_vec_err"] < 1.0e-13
    assert p2["weyl_rank"] == 4
    assert p2["vpft0_5x5_det"] == 4
    assert p2["vpft0_5x5_rank"] == 5
    assert p2["ps_16_count"] == 16
    assert p2["ps_sin2_tw_3_8_exact"] is True

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["keystone_nodes_audited"] == 9
    assert p3["mismatches"] == []
    assert p3["non_certified"] == []
    assert p3["tier2_leaks"] == []

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L006_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L006_NOGO_ID].effective_status == "NOGO_MILESTONE"


def test_round111_l006_tier1_structural_lean4_keystone_upgrade_closure() -> None:
    """Full Step 4 verification + live Core Lean 4 §93 kernel & Tier-1/Tier-2 corpus audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l006_full_closure()
    assert res["all_passed"] is True

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axiom_map = kres["axiom_map"]
    for thm in _LEAN4_SEC93_THEOREMS:
        assert thm in axiom_map
        assert set(axiom_map[thm]).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.forbidden_axiom_violations == ()
    assert tier.total_axiom_targets >= 101
    assert tier.tier1_count >= 37
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
    tier1_set = set(tier.tier1_domain_structural_theorems)
    for thm in _LEAN4_SEC93_THEOREMS:
        assert thm in tier1_set
