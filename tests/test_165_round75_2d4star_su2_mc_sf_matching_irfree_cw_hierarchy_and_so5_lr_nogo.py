"""Tests for Wave 11 Stage 3B / Round 75 (`L5.2.18` `CERTIFIED_BU` Narrowing `L5.2.0b_EFT`:
Non-Perturbative 4D Compact $SU(2)$ `2D_4^*` Symanzik `(1,-1/12)` MC & Dirichlet SF Construction,
Optical-Mode Landau-Link Overshoot No-Go (`NG-IV.128d`), IR-Free UV Radiative CW / 1-Loop NDA
Hierarchy, & $SO(5)/SO(4)$ Left-Right Non-Cancellation No-Go (`NG-IV.128e`), Core Lean 4 §57).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round75_2d4star_su2_mc_sf_matching_irfree_cw_hierarchy_and_so5_lr_nogo import (
    verify_round75_fast_smoke,
    verify_round75_l5218_closures,
    verify_zero_exploratory_imports,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round75_fast_algebraic_and_lean4_smoke() -> None:
    assert verify_zero_exploratory_imports() is True
    res = verify_round75_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 59
    assert 1.70 < res.ratio_rho_over_tri_l6 < 1.75
    assert res.frac_lm_landau_l6 > 1.30
    assert res.frac_hf_unimp_l6 < 0.30
    assert res.ir_free_ok is True
    assert 1.2e-4 < res.sig15_cw_ratio < 1.5e-4
    assert 1.2e-4 < res.nda1_ratio < 1.5e-4
    assert res.cw_vs_nda1_rel_diff < 0.02
    assert res.d2_twin_zero is True
    assert res.d2_top_coll_zero is True

    # Live ProofDAG invariant verification
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert (
        evals[
            "L5.2.18_NONPERTURBATIVE_2D4STAR_SU2_MC_OPTICAL_LANDAU_NOGO_IRFREE_CW_HIERARCHY_AND_SO5_LR_NOGO"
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
def test_round75_l5218_2d4star_su2_mc_sf_irfree_cw_and_so5_lr_nogo() -> None:
    res = verify_round75_l5218_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.128d", "NG-IV.128e")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 59

    # Pillar 1: 3-grid Bloch, 4D compact SU(2) MC at beta=8, & exact Dirichlet SF construction
    assert abs(res.p1_i_landau_z4_cal - 0.116200) < 1e-3
    assert res.p1_min_kmat_eig > 1e-4
    assert 0.4379 < res.p1_f_tri_fin < 0.4381
    assert 0.7539 < res.p1_f_rho_fin < 0.7542
    assert 0.195 < res.p1_i_landau_fin < 0.197
    assert 1.25 < res.p1_f_2b_fin < 1.27
    assert res.p1_frac_lm_landau > 1.30
    assert 0.88 < res.p1_frac_lm_landau_sym < 0.92
    assert res.p1_frac_hf_unimp < 0.30
    assert res.p1_mc_staple_err < 1e-12
    assert 0.916 < res.p1_mc_b8_p_tri < 0.920
    assert 0.860 < res.p1_mc_b8_p_rho < 0.864
    assert res.p1_mc_b8_rel_err < 0.01
    assert res.p1_sf_stokes_err < 1e-13
    assert res.p1_sf_stationarity_err < 1e-13
    assert res.p1_sf_envelope_err < 1e-13
    assert res.p1_sf_cartan_zero_err < 1e-11
    assert res.p1_sf_min_pos_ev > 1e-3
    assert res.p1_sf_xi_diff < 1e-7

    # Pillar 2: Pure-BU IR-free CW & NDA ratios
    assert res.p2_ir_free_ok is True
    assert 1.2e-4 < res.p2_sig15_cw_ratio < 1.5e-4
    assert 1.2e-4 < res.p2_nda1_ratio < 1.5e-4
    assert res.p2_cw_vs_nda1_rel_diff < 0.02
    assert 4.0e-4 < res.p2_nda2_ratio < 6.0e-4

    # Pillar 3: SymPy NG-IV.128e
    assert res.p3_d2_twin_zero is True
    assert res.p3_d2_top_coll_zero is True

    # Pillar 4: Quarantined EFT benchmarks
    assert res.p4_ptri_bond_all3 is True
    assert res.p4_ptri_vol_all3 is True
    assert res.p4_landau_bond_all3 is False
    assert res.p4_landau_aem_window[0] > 137.5
    assert res.p4_hf_bond_all3 is False
    assert res.p4_cw_d6_bond_all3 is True
    assert res.p4_cw_d6_vol_all3 is True
    assert res.p4_nda1_d6_bond_all3 is True
    assert res.p4_nda1_d6_vol_all3 is True
    assert res.p4_nda2_d6_bond_all3 is False
    assert 1 <= res.p4_island_bond_all3_and_d6[0] <= 15
    assert res.p4_island_bond_all3_and_d6[1] >= 4
    assert 1 <= res.p4_island_vol_all3_and_d6[0] <= 15
    assert res.p4_island_vol_all3_and_d6[1] >= 5
    assert 14000.0 < res.p4_m_t_ll_gev < 17000.0
    assert 1900.0 < res.p4_m_t_mpw_gev < 2400.0
