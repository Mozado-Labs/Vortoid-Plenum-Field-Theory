"""Tests for Wave 14 / Round 80 (`L5.2.21` `CERTIFIED_BU` & Retirement of `L5.2.0b_EFT`
from Bare Physical `POSTULATE_EFT` into Derived `CONDITIONAL_EFT` Factorization Bridge
[`POSTULATE_EFT: 7 -> 6`, `0` Non-Math Physical EFT Postulates Remaining]: Direct 4D
Compact-SU(4)_c 6-Subgroup Cabibbo-Marinari MC on `2D_4^*` Symanzik `(1,-1/12)`, Cubic
`O_h` Crystal `Delta_R(10,1,3)_s` Radiative CW Alignment `NG-IV.131a` & `2D_4^*` Optical
Fierz Portal `c_6^UV`, and 3-Site Bipartite WSR Gauge Potential `NG-IV.131b` + Blind
Dynamical `V_top + V_gauge` EWSB Minimization, Core Lean 4 §62).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round80_su4_cabibbo_marinari_mc_oh_ps_alignment_3site_wsr_ewsb_and_l520b_bridge import (
    verify_round80_fast_smoke,
    verify_round80_l5221_and_l520b_bridge,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round80_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round80_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 64
    assert res.p2_n_a1g == 2
    assert abs(res.p2_sm_tr4 - 33.0) < 1e-12
    assert abs(res.p2_t3zero_tr4 - 23.0) < 1e-12
    assert abs(res.p2_color_tr4 - 17.0) < 1e-12
    assert abs(res.p2_iso_tr4 - 15.0) < 1e-12
    assert abs(res.p2_sm_gluon_mass_tr) < 1e-14
    assert res.p2_min_opt_ev_12 > 4.33
    assert res.p2_c6_uv_1opt > 0.10
    assert res.p3_wsr1_3site_zero is True
    assert res.p3_wsr2_3site_zero is True
    assert res.p3_det_3site_ok is True
    assert res.p3_wsr1_2site_rho_ok is True
    assert res.p3_wsr1_2site_unequal_ok is True
    assert res.p3_gauge_uv_inv_err < 1e-10
    assert 0.13 < res.p3_th_star_dimless < 0.19
    assert 0.72 < res.p3_mh_over_mt_dimless < 0.82
    assert res.p3_mt1_over_f > 1.30
    assert res.p3_mrho_over_f > 1.70

    # Live ProofDAG invariant verification: L5.2.21 CERTIFIED_BU, L5.2.0b_EFT retired from bare
    # POSTULATE_EFT into derived CONDITIONAL_EFT bridge -> POSTULATE_EFT == 6 (5 OPEN (MATH) + L6.0.1_EFT)
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_nodes = sorted(nid for nid, n in dag.nodes.items() if n.get("local_status") == "POSTULATE_EFT")
    assert len(post_nodes) == 6
    assert post_nodes == [
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE",
        "L4.1.0b_EFT_CLAY_3D_NAVIER_STOKES_GLOBAL_REGULARITY_AND_POLYHEDRAL_KATO_LIMIT_POSTULATE",
        "L4.3.0b_EFT_CONSTRUCTIVE_4D_SIMPLICIAL_QUANTUM_GRAVITY_CONTINUUM_LIMIT_POSTULATE",
        "L5.3.0b_EFT_CONSTRUCTIVE_4D_NONABELIAN_CHIRAL_GAUGE_CONTINUUM_LIMIT_POSTULATE",
        "L6.0.1_EFT",
        "L6.4.0b_EFT_CONSTRUCTIVE_ALL_ORDERS_QED_BOREL_POSTULATE",
    ]
    assert (
        evals[
            "L5.2.21_SU4_CABIBBO_MARINARI_2D4STAR_MC_OH_DELTAR_ALIGNMENT_FIERZ_PORTAL_AND_3SITE_WSR_DYNAMICAL_EWSB_CLOSURE"
        ].effective_status
        == "CERTIFIED_BU"
    )
    assert (
        dag.nodes["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"][
            "local_status"
        ]
        == "PASS_ANALYTIC_AND_NUMERIC"
    )
    assert (
        evals["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"].effective_status
        == "CONDITIONAL_EFT"
    )
    assert evals["L5.2.9_OPEN_ALPHA_EM"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round80_l5221_and_l520b_bridge() -> None:
    res = verify_round80_l5221_and_l520b_bridge(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.131a", "NG-IV.131b")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 64
    assert abs(res.p1_c1_tri_su4_l4 - 0.40902277) < 1e-6
    assert res.p1_hc_sigma_b16 < 3.0
    assert abs(res.p1_c2_tri_over_c1_sq) < 0.35
    assert res.p1_c2_rho_su4_wmean < 0.0
    assert res.p1_max_or_ds_err < 1e-10
    assert res.p1_max_staple_err < 1e-10
    assert res.p2_n_a1g == 2
    assert abs(res.p2_sm_tr4 - 33.0) < 1e-12
    assert res.p2_c6_uv_1opt > 0.10
    assert res.p3_wsr1_3site_zero is True
    assert res.p3_wsr2_3site_zero is True
    assert res.p3_gauge_uv_inv_err < 1e-10
    assert 0.72 < res.p3_mh_over_mt_dimless < 0.82
    assert res.p4_rg_mc_direct_all3 is True
    assert res.p4_rg_env_plus_all3 is True
    assert res.p4_rg_env_minus_all3 is True
    assert res.p4_da4_mc_direct < res.p4_a_uv_half_width
    assert res.p4_v_rel_err < 0.03
    assert res.p4_mt_rel_err < 0.03
    assert res.p4_mh_rel_err < 0.03
    assert res.p4_m_t1_pred > 2000.0
    assert res.p4_m_rho_pred > 2700.0
