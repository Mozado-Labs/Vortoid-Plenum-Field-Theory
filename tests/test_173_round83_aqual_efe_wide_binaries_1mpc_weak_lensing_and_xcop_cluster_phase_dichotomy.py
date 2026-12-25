"""Tests for Round 83 (`L8.1.12` `CERTIFIED_BU`, Run #2 — 9-Decade Galactic,
Wide-Binary, 1 Mpc Weak-Lensing, & X-COP Galaxy-Cluster Gravity Confrontation:
Axisymmetric AQUAL External-Field-Effect Green's Function & Boost Theorem (`NG-IV.134a`)
vs. Gaia DR3 Wide Binaries, Exact RAR Inversion & 1 Mpc Outer-Halo Overshoot No-Go
(`NG-IV.134b`) vs. SPARC RAR / Cassini / Mistele et al. 2024 KiDS-1000 Weak Lensing,
& Superfluid-vs.-Normal Cluster Phase Dichotomy (`NG-IV.134c`) vs. X-COP 11 Clusters,
Core Lean 4 §65).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round83_aqual_efe_wide_binaries_1mpc_weak_lensing_and_xcop_cluster_phase_dichotomy import (
    verify_round83_fast_smoke,
    verify_round83_l8112_galactic_wide_binary_lensing_and_cluster_confrontation,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round83_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round83_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 67
    assert res.p1_green_pde_ok is True
    assert res.p1_gauss_flux_ok is True
    assert res.p1_eta_vpft_ok is True
    assert 1.04 < res.p1_eta_bvp_e2_r5 < 1.06
    assert res.p1_eta_iso_r3 > 2.8
    assert res.p1_simple_overboost_ratio > 6.5
    assert res.p2_rar_inv_ok is True
    assert res.p2_nfw_drop_ratio < 0.70
    assert res.p2_v_galcore_outer_4r200 > 1.45
    assert abs(res.p2_subjeans_flat_ratio - 1.0) < 0.01
    assert res.p3_branch1_crit_ok is True
    assert res.p3_branch2_identity_ok is True
    assert res.p3_y_crit_l819 < 0.16

    # Live ProofDAG invariant verification: L8.1.12 CERTIFIED_BU linked into L8.9.2, POSTULATE_EFT == 6
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_nodes = sorted(nid for nid, n in dag.nodes.items() if n.get("local_status") == "POSTULATE_EFT")
    assert len(post_nodes) == 6
    l8112_id = (
        "L8.1.12_AXISYMMETRIC_AQUAL_EFE_GREEN_BOOST_THEOREM_MPC_WEAK_LENSING_HALO_OVERSHOOT_NOGO_AND_SUPERFLUID_CLUSTER_PHASE_DICHOTOMY_CLOSURE"
    )
    assert evals[l8112_id].effective_status == "CERTIFIED_BU"
    assert l8112_id in dag.nodes["L8.9.2_OPEN_3D_VOID_COSMO"]["depends_on"]
    assert evals["L8.9.2_OPEN_3D_VOID_COSMO"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round83_l8112_galactic_wide_binary_1mpc_lensing_and_xcop_cluster_confrontation() -> None:
    res = verify_round83_l8112_galactic_wide_binary_lensing_and_cluster_confrontation(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.134a", "NG-IV.134b", "NG-IV.134c")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 67
    assert res.p1_green_pde_ok is True
    assert res.p1_gauss_flux_ok is True
    assert res.p1_eta_vpft_ok is True
    assert 1.80 < res.p1_p_efe_bvp < 2.25
    assert res.p1_eta_bvp_e2_err < 2.0e-3
    assert res.p1_eta_iso_r3 > 2.8
    assert res.p1_simple_overboost_ratio > 6.5
    assert res.p2_rar_inv_ok is True
    assert res.p2_nfw_drop_ratio < 0.70
    assert res.p2_galcore_inner_dev < 0.02
    assert res.p2_v_galcore_outer_4r200 > 1.45
    assert abs(res.p2_subjeans_flat_ratio - 1.0) < 0.01
    assert 3.90 < res.p3_p_jeans_rk4 < 4.15
    assert res.p3_branch1_crit_ok is True
    assert res.p3_branch2_identity_ok is True
    assert res.p3_y_crit_l819 < 0.16
    assert 1.90 < res.p4_e_sun_vpft < 2.05
    assert 1.04 < res.p4_eta_inf_vpft < 1.06
    assert 0.02 < res.p4_dv_frac_vpft < 0.035
    assert 0.11 < res.p4_alpha_grav_vpft < 0.16
    assert res.p4_banik_pull_sigma < 2.6
    assert res.p4_banik_simple_pull_sigma > 15.0
    assert abs(res.p4_wb_eta_30kau - res.p4_eta_inf_vpft) < 2.0e-3
    assert res.p4_sparc_gstar_pull_sigma < 0.50
    assert res.p4_dg_sat_vpft < 1.0e-15 < 1.0e-13 < res.p4_dg_sat_simple
    assert res.p4_ltg_1000_chi2_stat_dof < 0.60
    assert res.p4_all_300_chi2_tot_dof < 1.30
    assert res.p4_all_1000_chi2_tot_dof < 1.30
    assert 0.96 < res.p4_mean_obs_flat_ratio < 1.03
    assert res.p4_max_nfw_800_200_ratio < 0.72
    assert 1.35 < res.p4_min_galcore_800_overshoot < 1.45
    assert 1.75 < res.p4_max_galcore_800_overshoot < 1.90
    assert res.p4_galcore_trunc_overshoot_floor > 0.58
    assert res.p4_xcop_hse_bar_500_med < -0.38
    assert res.p4_xcop_hse_dbl_500_med > 0.60
    assert res.p4_xcop_hse_dbl_200_med > 0.90
    assert abs(res.p4_xcop_hse_norm_500_med) < 0.05
    assert res.p4_xcop_hse_norm_500_rms < 0.11
    assert abs(res.p4_xcop_hse_norm_200_med) < 0.06
    assert res.p4_xcop_hse_norm_200_rms < 0.16
    assert res.p4_xcop_bar_500_med < -0.40
    assert res.p4_xcop_dbl_500_med > 0.50
    assert res.p4_xcop_dbl_200_med > 0.80
    assert abs(res.p4_xcop_norm_500_med) < 0.05
    assert res.p4_xcop_norm_500_rms < 0.085
    assert abs(res.p4_xcop_norm_200_med) < 0.05
    assert res.p4_xcop_norm_200_rms < 0.125
    assert res.p4_xcop_norm_yb_500_rms < 0.080
    assert res.p4_xcop_norm_yb_200_rms < 0.115
