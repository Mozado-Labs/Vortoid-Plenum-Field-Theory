"""Tests for Wave 12 Stage 3B / Round 77 (`L5.2.19` `CERTIFIED_BU` Narrowing `L5.2.0b_EFT`:
Exact Closed-Form IR-Free Riccati `arctan` Stalling & BHL Compositeness No-Go `NG-IV.129c`,
Registered-Field `Phi_S9_mirror` Bipartite Shared-Gauge Twin-Higgs Impossibility vs. Collective
Top-Partner Cancellation `NG-IV.129d`, & Multi-Beta Microcanonical-Overrelaxed 4D Compact-SU(2)
MC + Exact Periodic L=4 Bloch 2-Loop Remainder Extraction on `2D_4^*` Symanzik `(1,-1/12)`,
Core Lean 4 §59).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round77_irfree_riccati_bhl_nogo_bipartite_phiS9_twin_nogo_and_2loop_su2_mc_2d4star import (
    verify_round77_fast_smoke,
    verify_round77_l5219_closures,
    verify_zero_exploratory_imports,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round77_fast_algebraic_and_lean4_smoke() -> None:
    assert verify_zero_exploratory_imports() is True
    res = verify_round77_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 61
    assert res.sympy_riccati_exact is True
    assert res.sympy_antideriv_exact is True
    assert res.disc_riccati == -135
    assert res.disc_beta_lam == -640
    assert 8.8 < res.t_an_k25 < 9.0
    assert 63.0 < res.t_an_k50 < 64.5
    assert res.rel_err_k25 < 1e-4
    assert res.bhl_cross_count == 0
    assert res.b1_unif_exact is True
    assert res.b2_locks_f_eq_vew is True
    assert res.b3_top_quad_cancel is True
    assert res.b3_top_ewsb_quartic_exact is True
    assert abs(res.c1_tri_l4 - 0.16360911) < 1e-6
    assert abs(res.c1_rho_l4 - 0.28165119) < 1e-6

    # Live ProofDAG invariant verification
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert (
        evals[
            "L5.2.19_IRFREE_RICCATI_BHL_STALLING_NOGO_BIPARTITE_PHIS9_TWIN_NOGO_AND_OVERRELAXED_2LOOP_SU2_MC_CLOSURE"
        ].effective_status
        == "CERTIFIED_BU"
    )
    assert (
        dag.nodes["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"][
            "local_status"
        ]
        in {"POSTULATE_EFT", "PASS_ANALYTIC_AND_NUMERIC"}
    )
    assert evals["L5.2.9_OPEN_ALPHA_EM"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round77_l5219_riccati_bipartite_nogo_and_overrelaxed_2loop_su2_mc() -> None:
    res = verify_round77_l5219_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.129c", "NG-IV.129d")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 61

    # Pillar 1: NG-IV.129c Riccati & BHL stalling
    assert res.p1_disc_riccati == -135
    assert res.p1_disc_beta_lam == -640
    assert 8.8 < res.p1_t_an_k25 < 9.0
    assert 63.0 < res.p1_t_an_k50 < 64.5
    assert res.p1_rel_err_k25 < 1e-4
    assert res.p1_rel_err_k50 < 1e-4
    assert res.p1_k50_no_cross_above_25 is True
    assert res.p1_bhl_cross_count == 0
    assert res.p1_box_l8_m13 < -1.5
    assert res.p1_max_box_drift < 0.03

    # Pillar 2: NG-IV.129d Bipartite shared-gauge Twin-Higgs impossibility vs. collective top
    assert res.p2_b1_unif_exact is True
    assert res.p2_b2_theta_flat is True
    assert res.p2_b2_locks_f_eq_vew is True
    assert res.p2_b3_top_quad_cancel is True
    assert res.p2_b3_top_ewsb_quartic_exact is True

    # Pillar 3: Overrelaxed 2-loop MC extraction on Z^4 & 2D_4^*
    assert 0.005 < res.p3_z4_c2_wmean < 0.020
    assert abs(res.p3_d4_c1_tri_l4 - 0.16360911) < 1e-6
    assert abs(res.p3_d4_c1_rho_l4 - 0.28165119) < 1e-6
    assert res.p3_d4_or_action_err < 1e-11
    assert res.p3_d4_or_group_id_err < 1e-14
    assert res.p3_d4_hot_cold_sigma_tri < 3.0
    assert 0.001 < res.p3_d4_c2_tri_wmean < 0.35 * res.p3_d4_c1_tri_sq
    assert res.p3_d4_c2_tri_wmean < res.p3_z4_c2_wmean
    assert res.p3_d4_c2_rho_wmean < -0.001

    # Pillar 4: Quarantined EFT sensitivity
    assert res.p4_mu_cw_k50_gev < 1e-8
    assert res.p4_mc2_bond_all3 is True
    assert res.p4_mc2_vol_all3 is False
    assert res.p4_rel_shift_aem_bond < 0.002
