"""Tests for Round 81 (`L5.2.22` `CERTIFIED_BU`, Sharpening Derived Bridge `L5.2.0b_EFT`
[`POSTULATE_EFT == 6`, `0` Non-Math Physical EFT Postulates Remaining]: Analytic 3-Site
Bipartite `SO(5)/SO(4)` Chiral Correlator, Golden-Ratio Pole-Residue WSR1/2, O(q^-6) SVZ
OPE, Peskin-Takeuchi Oblique-S Theorem `NG-IV.132a` & FESR/KSRF `g_rho^OPE`, Two-Stage
Buras-Q_6-to-Mass `2D_4^*` Fierz RG Dressing `eta_cond`, and Pendleton-Ross IR Yukawa
Fixed Point + Exact `Tr(G^{1..5})` Intra-Site `SO(5)`-Splitting Theorem `NG-IV.132b`,
Core Lean 4 §63).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round81_3site_ope_ksrf_oblique_s_twostage_fierz_rg_and_pendleton_ross_so5_splitting import (
    verify_round81_fast_smoke,
    verify_round81_l5222_ope_fierz_and_so5_splitting,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round81_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round81_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 65
    assert res.p1_wsr1_res_zero is True
    assert res.p1_wsr2_res_zero is True
    assert res.p1_svz_q6_ok is True
    assert res.p1_s_over_xi_ok is True
    assert 3.80 < res.p1_gr_ksrf_n8 < 4.00 < res.p1_gr_ksrf_n6 < 4.50
    assert 6.20 < res.p1_gr_fesr_n8 < 6.35
    assert res.p1_s_tc_min > 1.5
    assert res.p1_s_pngb_max < 0.16
    assert res.p2_frame_ortho_err < 1e-14
    assert res.p2_rg_sympy_ok is True
    assert res.p2_stage1_rk4_err < 1e-6
    assert 3.9 < res.p2_rk4_2loop_order_p < 4.2
    assert 2.55 < res.p2_eta_cond_2stage < 2.95
    assert 0.75 < res.p2_c6_ir_lo < 0.90
    assert 2.25 < res.p2_c6_ir_hi < 2.55
    assert res.p3_pr_ode_ok is True
    assert res.p3_pr_spread_u8 < 1.06
    assert 0.10 < res.p3_deg_mh_over_mt_max < 0.40
    assert 0.72 < res.p3_mh_mt_ope_dimless < 0.85
    assert 50.0 < res.p3_delta_bg_max < 1.0e4

    # Live ProofDAG invariant verification: L5.2.22 CERTIFIED_BU linked into L5.2.0b_EFT, POSTULATE_EFT == 6
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_nodes = sorted(nid for nid, n in dag.nodes.items() if n.get("local_status") == "POSTULATE_EFT")
    assert len(post_nodes) == 6
    l5222_id = "L5.2.22_THREE_SITE_WSR_OPE_KSRF_OBLIQUE_S_TWOSTAGE_FIERZ_RG_AND_PENDLETON_ROSS_SO5_SPLITTING_CLOSURE"
    assert evals[l5222_id].effective_status == "CERTIFIED_BU"
    assert (
        l5222_id
        in dag.nodes["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"]["depends_on"]
    )
    assert (
        evals["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"].effective_status
        == "CONDITIONAL_EFT"
    )
    assert evals["L5.2.9_OPEN_ALPHA_EM"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round81_l5222_ope_fierz_and_so5_splitting() -> None:
    res = verify_round81_l5222_ope_fierz_and_so5_splitting(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.132a", "NG-IV.132b")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 65
    assert res.p1_wsr1_res_zero is True
    assert res.p1_wsr2_res_zero is True
    assert res.p1_svz_q6_ok is True
    assert res.p1_s_over_xi_ok is True
    assert res.p1_s_tc_min > 1.5
    assert res.p1_s_pngb_max < 0.16
    assert 0.92 < res.p2_tr_gopt < 0.95
    assert res.p2_stage1_rk4_err < 1e-6
    assert 3.9 < res.p2_rk4_2loop_order_p < 4.2
    assert 1.70 < res.p2_eta_q6_uv_ps < 1.8136
    assert 1.48 < res.p2_eta_m_ps_int < 1.60
    assert 2.55 < res.p2_eta_cond_2stage < 2.95
    assert res.p3_pr_ode_ok is True
    assert res.p3_pr_spread_u8 < 1.06
    assert res.p3_pr_spread_u15 < 1.03
    assert res.p3_deg_tr1_to_4_zero is True
    assert res.p3_deg_tr5_exact_ok is True
    assert res.p3_split_tr1_to_2_zero is True
    assert res.p3_split_tr3_exact_ok is True
    assert 0.10 < res.p3_deg_mh_over_mt_max < 0.40
    assert 0.72 < res.p3_mh_mt_ope_dimless < 0.85
    assert res.p4_m_int_bench_enclosed is True
    assert 10.0 < res.p4_m_int_lo_pev < 12.0
    assert 31.6228 < res.p4_m_int_hi_pev < 33.0
    assert res.p4_rg_hi_all3 is True
    assert res.p4_rg_bench_all3 is True
    assert res.p4_rg_geom_all3 is False
    assert res.p4_s_tree_fesr8 < res.p4_s_tree_ksrf6 < 0.16
    assert res.p4_s_tc_fesr8 > 2.0
    assert res.p4_v_rel_err < 0.12
    assert res.p4_mt_rel_err < 0.12
    assert res.p4_mh_rel_err < 0.12
    assert res.p4_m_t1_ope_pred > 2000.0
    assert res.p4_m_rho_ope_pred > 3000.0
