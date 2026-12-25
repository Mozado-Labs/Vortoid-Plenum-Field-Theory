"""Tests for Wave 9 Stage 1 / Round 70 (`L3.2.10` & `L6.0.3` `CERTIFIED_BU`,
Retired `L3.2.0_EFT` -> Derived `CONDITIONAL_EFT` Bridge (`9 -> 8` `POSTULATE_EFT`),
`12` Scale-Free Downstream Pure-BU Promotions, `NG-IV.125a/b`, Core Lean 4 §52).
"""
from __future__ import annotations

import math
from pathlib import Path
import pytest

from pft5.dag_round70_l320_skyrme_bridge_retirement_buckingham_si_gauge_and_scale_free_bu_promotions import (
    verify_round70_fast_smoke,
    verify_round70_l320_retirement_l3210_l603_closures,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round70_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round70_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 54
    assert res.es_nc3_exact_two_pi is True
    assert res.chiral_quark_sym_l3_ratio_neg2 is True
    assert res.wzw_ksrf_ratio_exact_9_8 is True
    assert res.eps6_wzw_ksrf_exact_9_2 is True
    assert res.derrick_sympy_ok is True
    assert res.nogo_125a_pure_e2_ev_collapse is True
    assert res.buckingham_dim_rank == 3
    assert res.buckingham_pi_nullity == 2
    assert res.buckingham_lock_rank == 2
    assert res.buckingham_si_rank == 4
    assert res.buckingham_si_nullity == 1
    assert res.buckingham_si_null_vec == (0, 2, 0, 1, -4)
    assert res.scale_invariance_sympy_ok is True

    # Live ProofDAG invariant verification for Stage 1 retirement & scale-free promotions
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert dag.nodes["L3.2.0_EFT"]["local_status"] == "PASS_ANALYTIC_AND_NUMERIC"
    assert evals["L3.2.0_EFT"].effective_status == "CONDITIONAL_EFT"
    assert evals["L3.2.10_CHIRAL_QUARK_WZW_DIMENSIONLESS_SKYRME_RATIOS_AND_DERRICK_DTERM_SCALE_INVARIANCE"].effective_status == "CERTIFIED_BU"
    assert evals["L6.0.3_BUCKINGHAM_PI_ZERO_FREE_DIMENSIONLESS_CONSTANTS_AND_RANK1_SI_UNIT_GAUGE_THEOREM"].effective_status == "CERTIFIED_BU"
    assert evals["IMP.SOL.ADAM_NOETHER_DTERM"].effective_status == "IMPORT_VALID_BU"
    for nid in (
        "L3.2.1",
        "L3.2.2_NO_FIFTH_FORCE",
        "L3.2.3_NATIVE_SKYRME_VARIATIONAL_NOETHER_DTERM",
        "L4.3.2",
        "L5.2.4",
        "L6.1.1_DIRAC_IN_ACTION",
        "L6.1.1_LEVI_CIVITA_SPIN",
        "L6.1.3_MATTER_FOUNDATIONS",
        "L6.2.1_DIRAC_HOPF_REWRITE",
        "L6.2.2_WALLSTROM_R4",
        "EXP.COSMO.FLUID_TRIPLE_WEYL_PENROSE",
    ):
        assert evals[nid].effective_status == "CERTIFIED_BU", f"Expected {nid} CERTIFIED_BU"
    # Critical non-leakage guardrails: empirical MeV / solar-mass / cosmological / calibrated nodes stay CONDITIONAL_EFT
    for nid in (
        "L6.0.2",
        "L7.3.1",
        "L7.3.2_RELATIVISTIC_RADIAL_PULSATION_AND_VOLKOV_PP_WAVE_CLOSURE",
        "L7.3.7_CHIRAL_PION_SEXTIC_L6_EOS_TOV_ILOVEQ_AND_CONFORMAL_TEGR_SOLITON_MERGER_BENCHMARK",
        "L8.1.8_BIPARTITE_QHOPFION_COGENESIS_IRK4_BBN_AND_2D_AXISYMMETRIC_SPARC_EFT_BENCHMARK",
    ):
        assert evals[nid].effective_status == "CONDITIONAL_EFT", f"Expected {nid} CONDITIONAL_EFT"


@pytest.mark.slow
def test_round70_l320_retirement_l3210_l603_and_scale_free_promotions() -> None:
    res = verify_round70_l320_retirement_l3210_l603_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.125a", "NG-IV.125b")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_axiom_print_count >= 54

    # Pillar 1 (L3.2.10 Conditional Algebraic Matching + L_3 Disclosure)
    assert abs(res.p1_es_nc3 - 2.0 * math.pi) < 1e-14
    assert res.p1_es_sympy_residual == 0
    assert abs(res.p1_chiral_quark_sym_to_comm_ratio + 2.0) < 1e-15
    assert abs(res.p1_wzw_lam6_sq_fpi_sq - 1.125) < 1e-15
    assert res.p1_wzw_sympy_residual == 0
    assert abs(res.p1_eps6_wzw_ksrf - 4.5) < 1e-14
    assert res.p1_ps_lam2_conv_err < 1e-12
    assert res.p1_ps_lam3_conv_err < 1e-12
    assert res.p1_ps_lam3_grid_vals[2] > res.p1_ps_lam2_grid_vals[2] > 0.15

    # Pillar 2 (L3.2.10 Strictly Pure-BU Fixed-Mesh O(h^2) FD BVP + 4 Independent Dimensionful BVPs)
    assert res.p2_derrick_sympy_residual == 0
    assert res.p2_nogo_125a_slope_neg is True
    assert res.p2_fd_bvp_e23 < res.p2_fd_bvp_e12
    assert 1.95 < res.p2_fd_bvp_conv_order_p < 2.05
    assert res.p2_fd_bvp_max_newton_res < 1e-11
    assert res.p2_bvp_eps6_half_derrick_err < 1e-8
    assert res.p2_bvp_eps6_half_laue_err < 1e-8
    assert res.p2_bvp_eps6_half_univ_dterm_err < 1e-7
    assert res.p2_bvp_eps6_half_dterm_val < 0.0
    assert res.p2_bvp_eps6_wzw_derrick_err < 1e-8
    assert res.p2_bvp_eps6_wzw_univ_dterm_err < 1e-7
    assert res.p2_4scale_indep_bvp_max_derrick_err < 1e-8
    assert res.p2_4scale_indep_bvp_max_dterm_err < 1e-7
    assert res.p2_4scale_indep_bvp_d_over_m2_spread < 1e-9

    # Pillar 3 (L6.0.3 Conditional Buckingham-Pi + Non-Tautological Operator hbar-Invariance)
    assert res.p3_dim_rank == 3
    assert res.p3_pi_nullity == 2
    assert res.p3_vpft_lock_rank == 2
    assert res.p3_free_dimensionless_params == 0
    assert res.p3_si_rank == 4
    assert res.p3_si_nullity == 1
    assert res.p3_si_null_vector == (0, 2, 0, 1, -4)
    assert res.p3_pi_gauge_residuals == (0, 0)
    assert res.p3_pauli_matrix_g2_hbar_inv_residual == 0
    assert res.p3_madelung_fisher_one_eighth_hbar_inv_residual == 0
    assert res.p3_polar_wallstrom_winding_hbar_inv_residual == 0

    # Pillar 4 (Governed bridge factorization)
    assert res.p4_dimless_c2_c4_unity == (1, 1)
    assert res.p4_l320_bridge_factorized_ok is True
