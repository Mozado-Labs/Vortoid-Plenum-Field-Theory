"""Targeted pytest verification suite for L5.2.25 & L5.2.25a_NOGO
(Round 100, C-05 / M-01 / F-02, Core Lean 4 §82):
4th-Power Riccati f_EW Sensitivity Band, True Midpoint a_mid = 25.495204 Reconciliation,
and 1/sqrt(3) Color-Singlet (1,2) Up-Quark Moose Link + 2-Loop QCD Closure.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round100_ew_riccati_sensitivity_and_up_quark_color_singlet_closure import (
    verify_l5225_fast_smoke,
    verify_l5225_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC82_THEOREM = (
    "fourth_power_ew_sensitivity_true_midpoint_and_color_singlet_up_link"
)
_L5225_ID = (
    "L5.2.25_TRUE_MIDPOINT_RICCATI_FEW_RECONCILIATION_AND_COLOR_SINGLET_UP_QUARK_2LOOP_QCD_CLOSURE"
)
_L5225_NOGO_ID = (
    "L5.2.25a_NOGO_FOURTH_POWER_RICCATI_FEW_BAND_AND_UNNORMALIZED_UP_QUARK_OVERSHOOT"
)


def test_round100_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §82 presence, and ProofDAG status."""
    res = verify_l5225_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["emp_leak_hits"] == []

    lc = res["lean_sec82"]
    assert lc["present"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 84

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L5225_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L5225_NOGO_ID].effective_status == "NOGO_MILESTONE"
    assert eval_map["L5.2.24b_EFT_DIMENSIONAL_EW_FLAVOR_AND_SEESAW_CONFRONTATION"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round100_l5225_full_3grid_riccati_few_and_up_quark_2loop_closure() -> None:
    """Full 4-pillar 3-grid closure + live Lean 4 §82 kernel axiom check for L5.2.25."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l5225_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["rk4_grids"] == [64, 128, 256]
    assert 3.80 <= p1["p_rk4"] <= 4.30
    assert p1["rk4_err_256"] < 1.0e-9
    assert 9.060 < p1["tc_mid"] < 9.065
    assert 11.40 < p1["band_4th_power_ratio"] < 11.50

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["sympy_det_scaling_res"] == 0
    assert p2["sympy_singlet_trace_res"] == 0
    assert 6.80e-6 < p2["yu1_yu3_tree_singlet"] < 6.95e-6
    assert 2.95 < p2["tree_suppression_factor"] < 3.02
    assert p2["p_antusch_rg"] >= 3.80
    assert p2["theta_q_tree"] < 1.0e-14
    assert p2["theta_q_ir"] < 1.0e-14

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert 1.00e15 < p4["m_ps_mid_gev"] < 1.01e15
    assert 1560.0 < p4["f_ew_mid_gev"] < 1570.0
    assert 0.024 < p4["xi_mid"] < 0.026
    assert 3.00 < p4["unnormalized"]["mu_over_mt_ratio_to_pdg"] < 3.16
    assert abs(p4["color_singlet"]["rel_err_2gev"]) < 0.05
    assert p4["color_singlet"]["theta_q"] < 1.0e-14

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC82_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 20
    assert tier.tier2_count == 64
