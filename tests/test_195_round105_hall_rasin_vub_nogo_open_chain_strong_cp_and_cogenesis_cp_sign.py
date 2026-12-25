"""Targeted pytest verification suite for L5.2.26 & L5.2.26a_NOGO
(Round 105, F-02 Closure, Core Lean 4 §87):
Hall-Rasin 5-Zero |V_ub| Ceiling & Destructive Bevel-Cycle No-Go (NG-IV.157a),
Open-Chain 2-Hop Brillouin-Wigner Strong-CP Invariance & m_d/m_s Invariance,
Unitary Seesaw Type-I Leptogenesis Vanishing (NG-IV.157b), and Spontaneous
O_h -> T_d^- Domain Crystallization Selecting sgn(eta_B) = sgn(J_CKM) = +1.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round105_hall_rasin_vub_nogo_open_chain_strong_cp_and_cogenesis_cp_sign import (
    verify_l5226_fast_smoke,
    verify_l5226_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC87_THEOREM = (
    "hall_rasin_vub_ceiling_unitary_seesaw_leptogenesis_vanishing_and_cogenesis_cp_sign"
)
_L5226_ID = (
    "L5.2.26_OPEN_CHAIN_STRONG_CP_INVARIANCE_LIGHT_QUARK_RATIO_AND_SPONTANEOUS_COGENESIS_CP_SIGN_CLOSURE"
)
_L5226_NOGO_ID = (
    "L5.2.26a_NOGO_STRICT_FIVE_ZERO_HALL_RASIN_VUB_CEILING_AND_UNITARY_SEESAW_LEPTOGENESIS_VANISHING"
)


def test_round105_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §87 presence, and ProofDAG status."""
    res = verify_l5226_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 10

    lc = res["lean4_sec87"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 89

    assert res["pillar1"]["passed"] is True
    assert res["pillar2"]["passed"] is True
    assert res["pillar3"]["passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L5226_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L5226_NOGO_ID].effective_status == "NOGO_MILESTONE"


@pytest.mark.slow
def test_round105_l5226_full_3grid_hall_rasin_strong_cp_and_cogenesis_closure() -> None:
    """Full 4-pillar 3-grid closure + live Lean 4 §87 kernel axiom check for L5.2.26*."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l5226_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["sym_det_u_real_ok"] is True
    assert p1["sym_det_d_open_phi_invariant_ok"] is True
    assert p1["bevel_3cycle_interference"] < 0.40
    assert p1["v_ub_5zero_closed_uv"] < 0.0024
    assert p1["j_ckm_closed"] > 0.0
    assert p1["j_ckm_flipped_sign_violation"] < 0.0
    assert p1["theta_q_open_chain"] < 1.0e-14

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["sym_hr_diag_ok"] is True
    assert p2["sym_rg_im_zero_ok"] is True
    assert p2["max_tree_eps1"] < 1.0e-15
    assert p2["max_tree_flavored_eps1"] < 1.0e-15
    assert p2["max_rge_eps1"] < 1.0e-14

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["sym_parity_degeneracy_ok"] is True
    assert p3["p_rk4_min"] >= 3.90
    assert p3["matter_octant_winners"] == ["minus_delta_bev"]

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["vub_rel_err_5zero"] < -0.40
    assert abs(p4["five_zero_closed"]["md_ms_rel_err_pdg24"]) < 0.03
    assert abs(p4["vub_rel_err_open_chain"]) < 0.20
    assert p4["open_chain_2hop"]["theta_q"] < 1.0e-14

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC87_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 25
    assert tier.tier2_count == 64
