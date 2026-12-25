"""Tests for Wave 11 Stage 3A / Round 74 (`L4.4.14` `CERTIFIED_BU` Narrowing `L4.4.0b_EFT`:
Sagnac Gravitomagnetic Clock Holonomy, 4D Compact-Clock XY Vortex Confinement, Interacting
Creutz-Luscher Transfer Positivity vs. `NG-IV.128a/b`, and Local-Diamond QCA / Distributed (P2)
Clocks vs. `NG-IV.128c`, Core Lean 4 §56).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round74_sagnac_clock_vortex_confinement_interacting_creutz_transfer_and_local_nyquist import (
    verify_round74_fast_smoke,
    verify_round74_l4414_closures,
    verify_zero_exploratory_imports,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round74_fast_algebraic_and_lean4_smoke() -> None:
    assert verify_zero_exploratory_imports() is True
    res = verify_round74_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 58
    assert res.sympy_quad_zero is True
    assert res.sympy_det_euc == 1
    assert res.sympy_det_neg_lor == 1
    assert res.sympy_lor_inv_ok is True
    assert res.creutz_m2_max_gauss_err < 1e-14
    assert res.creutz_m2_min_lam > 1e-2
    assert res.creutz_m2_max_unit_err < 1e-13
    assert 1.9 < res.trotter_m2_order_range[0] <= res.trotter_m2_order_range[1] < 2.2
    assert res.global_clock_inband_max_err < 1e-13
    assert res.global_clock_oob_min_err > 0.65
    assert res.qca_rdm_diff_n6_n8_max < 1e-13
    assert res.dist_clock_max_err < 1e-13

    # Live ProofDAG invariant check
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert (
        evals[
            "L4.4.14_SAGNAC_CLOCK_HOLONOMY_4D_VORTEX_CONFINEMENT_INTERACTING_CREUTZ_TRANSFER_AND_LOCAL_NYQUIST_CLOSURE"
        ].effective_status
        == "CERTIFIED_BU"
    )
    assert (
        dag.nodes["L4.4.0b_EFT_DISCRETE_4D_B4_STROBOSCOPIC_SPACETIME_KINEMATICS_POSTULATE"][
            "local_status"
        ]
        == "PASS_ANALYTIC_AND_NUMERIC"
    )


@pytest.mark.slow
def test_round74_l4414_sagnac_vortex_creutz_transfer_and_local_nyquist() -> None:
    res = verify_round74_l4414_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.128a", "NG-IV.128b", "NG-IV.128c")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 58

    # Pillar 1: Sagnac & 2-volume 4D XY vortex confinement
    assert res.p1_sympy_quad_zero is True
    assert res.p1_max_df_curl_free < 1e-13
    assert res.p1_df_gravitomagnetic_l6_l8[0] > 1e-3 and res.p1_df_gravitomagnetic_l6_l8[1] > 1e-3
    assert res.p1_z4_dis_l6_r_clock < 0.15 and res.p1_z4_dis_l6_rho_vortex > 0.25
    assert res.p1_z4_ord_l6_r_clock > 0.92 and res.p1_z4_ord_l6_rho_vortex == 0.0
    assert res.p1_d4_dis_l4_r_clock < 0.25 and res.p1_d4_dis_l4_rho_vortex > 0.15
    assert res.p1_d4_dis_l6_r_clock < 0.15 and res.p1_d4_dis_l6_rho_vortex > 0.15
    assert res.p1_d4_ord_l4_r_clock > 0.96 and res.p1_d4_ord_l4_rho_vortex == 0.0
    assert res.p1_d4_ord_l6_r_clock > 0.96 and res.p1_d4_ord_l6_rho_vortex == 0.0

    # Pillar 2: Interacting Creutz-Luscher vs NG-IV.128a/b
    assert res.p2_max_herm_err < 1e-14
    assert res.p2_max_gauss_err < 1e-14
    assert res.p2_min_lam_int > 1e-3
    assert res.p2_max_unit_err < 1e-13
    assert res.p2_eb_asym_min > 0.003 and res.p2_eb_asym_max > 0.04
    assert 1.9 < res.p2_trotter_order_range[0] <= res.p2_trotter_order_range[1] < 2.2
    assert res.p2_os_1tri_min_k_weight > 1e-4
    assert res.p2_os_1tri_viol == 0 and res.p2_os_1tri_min_eval > -1e-9
    assert res.p2_os_sym_viol > 100 and res.p2_os_sym_min_eval < -1e-5

    # Pillar 3: NG-IV.128c vs brickwork QCA & distributed (P2) cell clocks
    assert res.p3_global_clock_inband_max_err < 1e-13
    assert res.p3_global_clock_oob_min_err > 0.65
    assert res.p3_qca_rdm_diff_n4 > 1e-3
    assert res.p3_qca_rdm_diff_n6_n8_max < 1e-13
    assert res.p3_dist_clock_max_err < 1e-13
    assert res.p3_dist_clock_exact_ising_max_err < 1e-13
