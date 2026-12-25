"""Targeted pytest verification suite for L1.1.10 & L1.1.10a_NOGO (Round 98, M-02a / F-04, Core Lean 4 §80):
Septic Root Enclosure & Drift Audit, Coupled L2.2.9 c_port + 3-Grid 4D BZ Sakharov/Casimir Pitch
Unification ([1.218, 1.295]), and Exponential 51.5-e-Fold Cavendish G Sensitivity No-Go (NG-IV.149a).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round98_coupled_sakharov_hoppe_pitch_and_cavendish_amplification import (
    verify_l1110_fast_smoke,
    verify_l1110_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC80_THEOREM = (
    "xeq_septic_root_bracketing_coupled_sakharov_casimir_pitch_and_cavendish_amplification"
)
_L1110_NODE_ID = (
    "L1.1.10_XEQ_SEPTIC_DRIFT_RECONCILIATION_COUPLED_CPORT_SAKHAROV_CASIMIR_PITCH_"
    "AND_CAVENDISH_SENSITIVITY_CLOSURE"
)
_L1110_NOGO_ID = (
    "L1.1.10a_NOGO_FORWARD_CAVENDISH_G_PRECISION_FROM_ONE_LOOP_CELLULAR_PITCH"
)


def test_round98_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §80 presence, and ProofDAG status."""
    res = verify_l1110_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["emp_leak_hits"] == []

    lc = res["lean_sec80"]
    assert lc["present"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 82

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert _L1110_NODE_ID in eval_map
    assert _L1110_NOGO_ID in eval_map
    assert eval_map[_L1110_NODE_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L1110_NOGO_ID].effective_status == "NOGO_MILESTONE"


@pytest.mark.slow
def test_round98_l1110_full_3grid_coupled_pitch_and_cavendish_nogo_closure() -> None:
    """Full 4-pillar 3-grid closure + live Lean 4 §80 kernel axiom check for L1.1.10 & L1.1.10a_NOGO."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l1110_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["sympy_monotone_ok"] is True
    assert p1["f_lo_certified_neg"] < 0.0
    assert p1["f_hi_certified_pos"] > 0.0
    assert 1.410758 < p1["x_exact_float"] < 1.410759
    assert 3.5 < p1["ppm_drift_vs_141076385"] < 4.5
    assert 0.30 < p1["pct_drift_vs_14063_stale"] < 0.33

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["nk_grids"] == [8, 12, 16]
    assert p2["p_bz_2d4"] >= 1.95
    assert p2["p_bz_b4"] >= 1.95
    assert p2["p_coupled_3grid"] >= 1.95
    assert 1.218 <= p2["x_coupled_min"] <= p2["x_ice"] <= p2["x_coupled_max"] <= 1.295
    assert p2["x_hardcore"] < p2["x_horn"] < p2["x_coupled_min"]

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["sympy_sensitivity_res"] == 0
    assert 102.0 < p3["sensitivity_ir_51p5e"] < 108.0
    assert p3["max_rk4_err"] < 1.0e-12
    assert p3["rel_shift_1pct_pitch"] > 1.50
    assert p3["amp_factor_uncoupled_vs_coupled"] > 1.0e4
    assert p3["required_dx_over_x_for_22ppm"] < 2.2e-7

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert 20.0 < p4["codata_rel_ppm"] < 25.0

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC80_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 18
    assert tier.tier2_count == 64
