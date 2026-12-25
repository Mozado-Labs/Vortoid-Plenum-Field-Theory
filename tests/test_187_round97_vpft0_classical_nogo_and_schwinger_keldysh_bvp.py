"""Targeted pytest verification suite for L0.0.5 & L0.0.5a_NOGO (Round 97, C-04, Core Lean 4 §79):
VPFT-0 Classical Simplex Connectedness Obstruction (NG-IV.148a), 3x5 [M,L,T] Buckingham
Dimensional Kernel (A_SI), and Schwinger-Keldysh Closed-Time-Path vs. Two-Sheeted BVP Equivalence
(NG-IV.148b).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round97_vpft0_classical_nogo_and_schwinger_keldysh_bvp import (
    verify_l005_fast_smoke,
    verify_l005_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC79_THEOREM = (
    "vpft0_simplex_connectedness_obstruction_buckingham_nullspace_and_ctp_retarded_equivalence"
)
_L005_NODE_ID = (
    "L0.0.5_VPFT0_4DRP_AXIOM_BOUNDARY_BUCKINGHAM_RANK3_KERNEL_"
    "AND_SCHWINGER_KELDYSH_CTP_EQUIVALENCE"
)
_L005_NOGO_ID = (
    "L0.0.5a_NOGO_CLASSICAL_SIMPLEX_CONTINUOUS_TRANSDUCTION_"
    "AND_UNAVERAGED_TWOSHEET_POSTSELECTION"
)


def test_round97_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §79 presence, and ProofDAG status."""
    res = verify_l005_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []

    lc = res["lean_sec79"]
    assert lc["present"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 81

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert _L005_NODE_ID in eval_map
    assert _L005_NOGO_ID in eval_map
    assert eval_map[_L005_NODE_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L005_NOGO_ID].effective_status == "NOGO_MILESTONE"


@pytest.mark.slow
def test_round97_l005_full_3grid_vpft0_nogo_and_keldysh_ctp_closure() -> None:
    """Full 3-Pillar 3-grid closure + live Lean 4 §79 kernel axiom check for L0.0.5 & L0.0.5a_NOGO."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l005_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["min_classical_purity_deficit"] > 0.01
    assert p1["most_negative_markov_inverse"] < -0.05
    assert p1["max_quantum_purity_err"] < 1.0e-14
    assert p1["min_4d_rp_transfer_eig"] > 0.1

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["rank_A_SI"] == 3
    assert p2["nullity_A_SI"] == 2
    assert p2["lock_rank"] == 4
    assert p2["lock_nullity"] == 1
    assert p2["v_si_vector"] == [0, 2, 0, 1, -4]

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["rk4_grids"] == [200, 400, 800]
    assert 3.80 <= p3["p_fwd_rk4"] <= 4.30
    assert 3.80 <= p3["p_ctp_rk4"] <= 5.20
    assert p3["past_recovery_err"] < 1.0e-10
    assert p3["max_ctp_vs_ivp_diff"] < 1.0e-10
    assert p3["max_unweighted_sig"] < 1.0e-13
    assert p3["max_post_vs_ivp_diff"] > 0.25
    assert p3["max_postselect_sig"] > 0.25
    assert p3["chsh_unweighted_ctp"] > 2.80
    assert p3["chsh_diagonal_collapsed"] <= 2.0 + 1.0e-12

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC79_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 17
    assert tier.tier2_count == 64
