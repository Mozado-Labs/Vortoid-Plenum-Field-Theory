"""Tests for Wave 13 Stage 3B / Round 79 (`L5.2.20` `CERTIFIED_BU` Narrowing
`L5.2.0b_EFT` while Keeping `POSTULATE_EFT == 7`: `su(4)_c` Two-Cartan-Root Quartic
Lock `kappa_UV === 1/4` vs. `NG-IV.130b`, 2-Site `MCHM5` Obstruction `NG-IV.130c` vs.
100% UV-Finite 3-Site Bipartite `V_+ <-> V_-` `SO(5)/SO(4)` Collective Top Factorization,
& Mean-Field Homogenization Equivalence + 2-Volume `L in {4, 6}` Overrelaxed 4D
Compact-SU(2) MC on `2D_4^*` Symanzik `(1,-1/12)`, Core Lean 4 §61).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round79_su4_cartan_root_quartic_3site_bipartite_mchm5_and_2vol_2d4star_su2_mc import (
    verify_round79_fast_smoke,
    verify_round79_l5220_cartan_3site_and_2vol_mc,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round79_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round79_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 63
    assert abs(res.p1_kap_22 - 0.25) < 1e-14
    assert abs(res.p1_kap_haar - 8.0 / 45.0) < 1e-14
    assert abs(res.p1_kap_su2_triad - 2.0 / 3.0) < 1e-14
    assert 8.85 < res.p1_t_cross_22 < 8.98
    assert 1.2e-4 < res.p1_ratio_22 < 1.5e-4
    assert res.p2_sympy_2site_tr2_zero is True
    assert res.p2_sympy_2site_tr4_exact is True
    assert res.p2_sympy_3site_tr2_zero is True
    assert res.p2_sympy_3site_tr4_zero is True
    assert res.p2_min_mh_over_mt_2site > 1.15
    assert res.p2_uv_cutoff_invariance_err < 1e-10
    assert 0.65 < res.p2_mh_over_mt_3site < 0.85
    assert res.p3_sympy_homog_ok is True
    assert res.p3_c1_tri_l4 < res.p3_c1_tri_l6 < 0.164255

    # Live ProofDAG invariant verification: L5.2.20 CERTIFIED_BU, L5.2.0b_EFT honest POSTULATE_EFT (7 total)
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert (
        evals[
            "L5.2.20_SU4_CARTAN_ROOT_QUARTIC_BOUNDARY_3SITE_BIPARTITE_SO5_COLLECTIVE_TOP_AND_2VOL_2D4STAR_SU2_MC_CLOSURE"
        ].effective_status
        == "CERTIFIED_BU"
    )
    assert (
        dag.nodes["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"][
            "local_status"
        ]
        in {"POSTULATE_EFT", "PASS_ANALYTIC_AND_NUMERIC"}
    )
    assert (
        evals["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"].effective_status
        == "CONDITIONAL_EFT"
    )


@pytest.mark.slow
def test_round79_l5220_cartan_3site_and_2vol_mc() -> None:
    res = verify_round79_l5220_cartan_3site_and_2vol_mc(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.130b", "NG-IV.130c")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 63
    assert abs(res.p1_kap_22 - 0.25) < 1e-14
    assert 8.85 < res.p1_t_cross_22 < 8.98
    assert res.p1_rel_diff_nda < 0.02
    assert res.p2_sympy_3site_tr2_zero is True
    assert res.p2_sympy_3site_tr4_zero is True
    assert res.p2_min_mh_over_mt_2site > 1.15
    assert res.p2_uv_cutoff_invariance_err < 1e-10
    assert 0.65 < res.p2_mh_over_mt_3site < 0.85
    assert res.p3_sympy_homog_ok is True
    assert res.p3_c1_tri_l4 < res.p3_c1_tri_l6 < 0.164255
    assert abs(res.p3_l6_c2_tri) < 0.25 * (res.p3_c1_tri_l6**2)
    assert res.p3_l6_c2_rho < -0.004
    assert res.p3_z_l4_l6 < 3.0
    assert 1500.0 < res.p4_f_ew_gev < 1600.0
    assert res.p4_mt_rel_err < 0.025
    assert res.p4_mh_rel_err < 0.025
    assert res.p4_m_t1_pred > 1400.0
    assert res.p4_tuning_3site < 60.0
    assert res.p4_aem_rel_shift_l6 < 0.002
    assert res.p4_bond_l6_all3 is True
