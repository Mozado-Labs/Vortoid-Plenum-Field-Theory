"""Tests for Wave 13 Stage 3A / Round 78 (`L4.4.16` `CERTIFIED_BU`, 5-Primitive 4D
Reflection-Symmetric `(P1)` Unification, & 100% Retirement of `L4.4.0b_EFT`
[`POSTULATE_EFT: 8 -> 7`], Promoting `L4.4.0b_EFT`, `L4.4.0_EFT`,
`IMP.GR.SAKHAROV_HEAT_KERNEL`, and `L4.4.1` to `CERTIFIED_BU` / `IMPORT_VALID_BU`,
`NG-IV.130a`, Core Lean 4 §60).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round78_kms_modular_anisotropy_nogo_and_4d_rp_p1_cobordism_l440b_retirement import (
    verify_round78_fast_smoke,
    verify_round78_l4416_and_l440b_retirement,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round78_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_round78_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 62
    assert res.p1_n_states == 243
    assert res.p1_max_rho_frob_diff > 0.04
    assert res.p1_max_eb_creutz < 1e-13
    assert res.p1_max_eb_ks > 0.13
    assert res.p2_sympy_gram_exact is True
    assert res.p2_am_order_ok is True
    assert res.p2_b4_reynolds_err < 1e-13
    assert res.p2_max_u_err < 1e-14
    assert res.p3_all_5x5_independent is True

    # Live ProofDAG invariant verification: L4.4.0b_EFT retired -> POSTULATE_EFT == 7,
    # Sakharov-Volovik Induced Gravity promoted 100% to CERTIFIED_BU / IMPORT_VALID_BU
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
        "L4.4.16_KMS_MODULAR_ANISOTROPY_NOGO_AND_4D_REFLECTION_POSITIVE_P1_COBORDISM_UNIFICATION_CLOSURE",
        "L4.4.0b_EFT_DISCRETE_4D_B4_STROBOSCOPIC_SPACETIME_KINEMATICS_POSTULATE",
        "L4.4.0_EFT",
        "L4.4.1",
    ):
        assert evals[nid].effective_status == "CERTIFIED_BU", f"Expected {nid} CERTIFIED_BU"
    assert evals["IMP.GR.SAKHAROV_HEAT_KERNEL"].effective_status == "IMPORT_VALID_BU"
    # Non-leakage guardrails: remaining POSTULATE_EFT / CONDITIONAL_EFT nodes stay honest
    assert (
        evals["L5.2.0b_EFT_SPLIT_MULTIPLET_UV_THRESHOLD_AND_ELECTROWEAK_HIGGS_SECTOR_POSTULATE"].effective_status
        == "CONDITIONAL_EFT"
    )
    assert evals["L4.4.9_OPEN_BOOST_CPS"].effective_status == "CONDITIONAL_EFT"
    assert evals["L6.4.0_EFT_COV_RENORM"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round78_l4416_kms_modular_nogo_and_l440b_retirement() -> None:
    res = verify_round78_l4416_and_l440b_retirement(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.130a",)
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 62
    assert res.p1_n_states == 243
    assert res.p1_min_svn > 0.01
    assert res.p1_max_rho_frob_diff > 0.09
    assert res.p1_max_ps_gs_diff > 0.05
    assert res.p1_max_eb_creutz < 1e-13
    assert res.p1_max_eb_ks > 0.13
    assert res.p2_sympy_gram_exact is True
    assert res.p2_am_order_ok is True
    assert res.p2_n_b4 == 384
    assert res.p2_b4_reynolds_err < 1e-13
    assert res.p2_min_lam > 0.05
    assert res.p2_min_cone_ev > 0.0
    assert res.p2_max_u_err < 1e-14
    assert res.p3_all_5x5_independent is True
    assert res.p3_n_modes_n4 > 300
    assert abs(res.p3_rebit_trace_dist - 1.0) < 1e-14
