"""Tests for Wave 10 Stage 3A / Round 72 (`L4.4.13` `CERTIFIED_BU` Narrowing `L4.4.0b_EFT`
keeping `POSTULATE_EFT == 8`, Level-6/7 Scale-Free Pure-BU Promotions [`L6.1.5`,
`L6.3.1_TVOR_DK_INDEX`, `L7.1.2`], `NG-IV.127a`, Core Lean 4 §54).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round72_l440b_vacuum_nyquist_retirement_sakharov_bu_and_level6_decoupling import (
    verify_round72_fast_smoke,
    verify_round72_l440b_retirement_and_sakharov_bu_closures,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round72_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round72_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 56
    assert res.sympy_nyquist_gauge_ok is True
    assert res.pw_irr_ok is True
    assert res.pw_max_nyq_reconst_err < 1e-13
    assert res.qed_l4_eb_diff < 1e-14
    assert res.qed_l4_ward_err < 1e-14

    # Live ProofDAG invariant verification: L4.4.13 & Level-6/7 pure-BU promotions, post-Round-78 POSTULATE_EFT <= 7
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert (
        dag.nodes["L4.4.0b_EFT_DISCRETE_4D_B4_STROBOSCOPIC_SPACETIME_KINEMATICS_POSTULATE"][
            "local_status"
        ]
        == "PASS_ANALYTIC_AND_NUMERIC"
    )
    for nid in (
        "L4.4.13_VACUUM_NYQUIST_CLOCK_PHASE_GAUGE_INVARIANCE_TICK_RATE_CONVEXITY_AND_INCOMMENSURATE_WARD_CLOSURE",
        "L4.4.0b_EFT_DISCRETE_4D_B4_STROBOSCOPIC_SPACETIME_KINEMATICS_POSTULATE",
        "L4.4.0_EFT",
        "L4.4.1",
        "L6.1.5_NATIVE_BELINFANTE_SPINOR_STRESS_AND_S3_ROTOR",
        "L6.3.1_TVOR_DK_INDEX",
        "L7.1.2",
    ):
        assert evals[nid].effective_status == "CERTIFIED_BU", f"Expected {nid} CERTIFIED_BU"
    assert evals["IMP.GR.SAKHAROV_HEAT_KERNEL"].effective_status == "IMPORT_VALID_BU"

    # Honest non-leakage guardrails: SI/empirical & deferred-math EFT nodes remain CONDITIONAL_EFT
    for nid in (
        "L6.0.2",
        "L4.4.9_OPEN_BOOST_CPS",
        "L6.4.0_EFT_COV_RENORM",
        "L5.2.9_OPEN_ALPHA_EM",
    ):
        assert evals[nid].effective_status == "CONDITIONAL_EFT", f"Expected {nid} CONDITIONAL_EFT"


@pytest.mark.slow
def test_round72_l440b_retirement_sakharov_bu_and_level6_decoupling() -> None:
    res = verify_round72_l440b_retirement_and_sakharov_bu_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.127a",)
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 56

    # Pillar 1: 2-grid x 3-seed Nyquist U(1) gauge invariance vs NG-IV.127a 2-tick anisotropy & inversion
    assert res.p1_sympy_nyquist_gauge_ok is True
    assert res.p1_n_configs == 6
    assert res.p1_max_df_nyquist_abs < 1e-13
    assert res.p1_min_g00_eff > 1.35
    assert res.p1_max_g00_eff > res.p1_min_g00_eff
    assert res.p1_min_df_causal_raw > 0.004
    assert res.p1_max_df_causal_unimod < -0.030

    # Pillar 2: 2-grid x 3-seed pointwise-unimodular det(g) === 1 local tick-rate convexity
    assert res.p2_n_configs == 6
    assert res.p2_max_eta_sum_err < 1e-13
    assert res.p2_max_det_g_err < 1e-14
    assert res.p2_all_monotone is True
    assert res.p2_min_df_amp10 > 0.002
    assert 0.990 < res.p2_min_quad_ratio <= res.p2_max_quad_ratio < 1.005

    # Pillar 3: Multi-mode irrational Page-Wootters O(1/N_T) convergence & 4D Z^4 1-loop QED Ward cross-check
    assert res.p3_pw_freq_err_129 < 0.15 * res.p3_pw_freq_err_17
    assert res.p3_pw_state_err_129 < 0.15 * res.p3_pw_state_err_17
    assert res.p3_pw_max_nyq_reconst_err < 1e-13
    assert res.p3_qed_l4_eb_diff < 1e-14
    assert res.p3_qed_l4_ward_err < 1e-14
    assert res.p3_qed_l6_pi_e < -0.01
    assert res.p3_qed_l6_eb_diff < 1e-14
    assert res.p3_qed_l6_ward_err < 1e-14
