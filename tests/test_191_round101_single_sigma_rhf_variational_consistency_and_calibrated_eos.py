"""Targeted pytest verification suite for L7.3.15 & L7.3.15a_NOGO
(Round 101, M-03, Core Lean 4 §83):
Variationally Unified Single-Sigma Relativistic Hartree-Fock (g_H === g_F),
Dual-Sigma & Polynomial-n^3 Causality No-Go (NG-IV.152a/b), and 2-Parameter
SNM-Calibrated Single-Sigma + Chiral Fujita-Miyazawa 2pi-3NF Nuclear/TOV EoS Closure.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round101_single_sigma_rhf_variational_consistency_and_calibrated_eos import (
    verify_l7315_fast_smoke,
    verify_l7315_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC83_THEOREM = (
    "variational_single_sigma_hartree_fock_coupling_lock_and_hvh_thermodynamic_identity"
)
_L7315_ID = (
    "L7.3.15_SINGLE_SIGMA_RHF_VARIATIONAL_CONSISTENCY_AND_CALIBRATED_NUCLEAR_TOV_CLOSURE"
)
_L7315_NOGO_ID = (
    "L7.3.15a_NOGO_DUAL_SIGMA_HARTREE_FOCK_MISMATCH_AND_POLYNOMIAL_3NF_ACAUSALITY"
)


def test_round101_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §83 presence, and ProofDAG status."""
    res = verify_l7315_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    lc = res["lean_sec83"]
    assert lc["present"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 85

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L7315_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L7315_NOGO_ID].effective_status == "NOGO_MILESTONE"
    assert (
        eval_map["L7.3.13b_EFT_SATURATION_CALIBRATED_RHF_EOS_ECHO_AND_A7_BBN_CONFRONTATION"].effective_status
        == "CONDITIONAL_EFT"
    )


@pytest.mark.slow
def test_round101_l7315_full_3grid_single_sigma_rhf_and_tov_closure() -> None:
    """Full 4-pillar 3-grid closure + live Lean 4 §83 kernel axiom check for L7.3.15."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l7315_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["sympy_single_action_res"] == 1
    assert p1["sympy_dual_nonzero_res"] == 1
    assert p1["sympy_hvh_envelope_res"] == 1
    assert p1["poly_3nf_cs2_6n0_nogo"] > 1.0
    assert 0.0 < p1["unified_single_sigma_cs2_6n0"] < 1.0

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["variational_gap"] < 1.0e-12
    assert p2["quad_drift"] < 1.0e-8
    assert p2["max_stat_res"] < 1.0e-12
    assert p2["max_thermo_err"] < 1.0e-9

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert 3.65 <= p3["p_M"] <= 4.60
    assert 3.65 <= p3["p_R"] <= 5.60
    assert 3.65 <= p3["p_Lam"] <= 4.60
    assert p3["c_max_dimless"] < 4.0 / 9.0
    assert p3["max_cs2"] < 1.0

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["ng_dual_gauss_mismatch_rel"] > 0.14
    assert p4["ng_dual_step_mismatch_rel"] > 0.17
    assert p4["ng_poly_roy_cs2_6n0"] > 1.25
    mods = p4["models"]
    for m in mods.values():
        assert m["variational_gap"] < 1.0e-12
        assert m["Lambda_1400"] <= 580.0
        assert 0.0 < m["max_cs2"] < 1.0
    assert mods["Model_101C_UnifiedGauss_FM3NF"]["M_max_Msun"] >= 2.073
    assert mods["Model_101D_UnifiedStep_FM3NF"]["M_max_Msun"] >= 2.080

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC83_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 21
    assert tier.tier2_count == 64
