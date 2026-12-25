"""Targeted pytest verification suite for L8.1.23 & L8.1.23a_NOGO
(Round 107, F-01 Closure, Core Lean 4 §89):
Nonlinear Curved-Background Dirac-Bergmann Triangular Ellipticity (NG-IV.159a),
Wigner-Seitz Tidal Dipole Screening (NG-IV.159b) & Zero-Free-Parameter Full EH98
BAO S_8 Closure, and Low-l (2 <= l <= 30) ISW Cosmic-Variance Stability.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round107_nonlinear_curved_dirac_bergmann_zero_param_bao_wigner_seitz_s8_and_low_l_isw import (
    verify_l8123_fast_smoke,
    verify_l8123_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC89_THEOREM = (
    "nonlinear_curved_dirac_bergmann_ellipticity_zero_param_bao_wigner_seitz_s8_and_low_l_isw"
)
_L8123_ID = (
    "L8.1.23_NONLINEAR_CURVED_DIRAC_BERGMANN_ELLIPTICITY_ZERO_PARAM_BAO_WIGNER_SEITZ_S8_AND_LOW_L_ISW_CLOSURE"
)
_L8123_NOGO_ID = (
    "L8.1.23a_NOGO_RAW_AQUAL_SADDLE_ELLIPTICITY_BREAKDOWN_AND_UNTRUNCATED_QUMOND_LSS_S8_OVERSHOOT"
)


def test_round107_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §89 presence, and ProofDAG status."""
    res = verify_l8123_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 5

    lc = res["lean4_sec89"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 91

    assert res["pillar1"]["passed"] is True
    assert res["pillar2"]["passed"] is True
    assert res["pillar3"]["passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L8123_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L8123_NOGO_ID].effective_status == "NOGO_MILESTONE"


@pytest.mark.slow
def test_round107_l8123_full_3grid_curved_db_bao_s8_and_isw_closure() -> None:
    """Full 4-pillar verification + live Lean 4 §89 kernel axiom check for L8.1.23*."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l8123_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["sym_aqual_saddle_breakdown_ok"] is True
    assert p1["sym_triangular_curved_ellipticity_ok"] is True
    assert p1["det_j_aux_free_of_y_ok"] is True
    assert p1["dirac_bergmann_tensor_dofs"] == 2

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["sym_ws_limits_ok"] is True
    assert p2["p_rk4"] >= 3.90
    assert p2["rel_untrunc_overshoot"] > 0.065

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["p_isw_quad"] >= 3.80
    assert p3["max_rel_delta_cl_isw"] < 0.03
    assert p3["max_isw_cv_sigma"] < 0.15

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert 147.0 < p4["r_drag_eh98_mpc"] < 154.0
    assert 1.50 < p4["r_ws_mpc"] < 1.65
    assert p4["s4_amb"] > 0.999
    assert p4["p_rk4_eh98"] >= 3.90
    assert p4["s8_untruncated_10mpc_nogo"] > 0.832
    assert 0.759 <= p4["s8_vpft_wigner_seitz"] <= 0.832
    assert p4["isw_l2_cv_sigma"] < 0.05

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC89_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 27
    assert tier.tier2_count == 64
