"""Tests for Wave 12 Stage 3A / Round 76 (`L4.4.15` `CERTIFIED_BU` Narrowing `L4.4.0b_EFT`:
Real-Time Dual-Unitary Light-Cone Obstruction `NG-IV.129a`, Exact Creutz Cosine-Character
Transfer-Matrix Non-Perturbative Finite-d_K E <-> B Symmetry vs. Gaussian Kogut-Susskind
Breaking `NG-IV.129b`, & Choi-Jamiolkowski / OS Modular Continuation Bridge, Core Lean 4 §58).
"""
from __future__ import annotations

from pathlib import Path
import pytest

from pft5.dag_round76_dual_unitary_lightcone_nogo_and_exact_creutz_character_eb_symmetry import (
    verify_round76_fast_smoke,
    verify_round76_l4415_closures,
    verify_zero_exploratory_imports,
)
from pft5.proof_dag_engine import ProofDAG

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_round76_fast_algebraic_and_lean4_smoke() -> None:
    assert verify_zero_exploratory_imports() is True
    res = verify_round76_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 60
    assert res.sympy_du_exact is True
    assert res.sympy_frob_at_pi4_zero is True
    assert res.sympy_frob_at_zero_val == 12
    assert res.sympy_z3_char_exact is True
    assert res.cj_k2_causal_err < 1e-14
    assert res.cj_k4_causal_err < 1e-14
    assert res.cj_k4_kms_diff > 1.0
    assert res.min_bessel_u1 > 0.0
    assert res.creutz_b06_herm_rel < 1e-14
    assert res.creutz_b06_lam_min > 1e-3
    assert res.creutz_b06_eb_diff < 1e-13
    assert res.ks_b06_eb_diff > 0.10

    # Live ProofDAG invariant verification
    dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    evals = dag.evaluate_all()
    post_count = sum(1 for n in dag.nodes.values() if n.get("local_status") == "POSTULATE_EFT")
    assert post_count <= 7
    assert (
        evals[
            "L4.4.15_DUAL_UNITARY_LIGHTCONE_NOGO_EXACT_CREUTZ_CHARACTER_EB_SYMMETRY_AND_OS_MODULAR_BRIDGE_CLOSURE"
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
def test_round76_l4415_dual_unitary_nogo_and_exact_creutz_character_eb_symmetry() -> None:
    res = verify_round76_l4415_closures(check_lean_compile=True)
    assert res.passed_all_assertions is True
    assert res.zero_exploratory_imports is True
    assert res.nogo_ids_closed == ("NG-IV.129a", "NG-IV.129b")
    assert res.lean_compiled is True
    assert res.lean_propext_only is True
    assert res.lean_zero_warnings is True
    assert res.lean_axiom_print_count >= 60

    # Pillar 1: NG-IV.129a & Choi-Jamiolkowski / OS bridge
    assert res.p1_sympy_du_exact is True
    assert res.p1_sympy_z3_char_exact is True
    assert res.p1_du_unit_err < 1e-14
    assert res.p1_du_dual_err < 1e-14
    assert res.p1_du_max_interior < 1e-13
    assert res.p1_du_auto_max < 1e-13
    assert res.p1_du_max_lightray > 0.50
    assert res.p1_sub_unit_err < 1e-14
    assert res.p1_sub_dual_err > 1.5
    assert res.p1_sub_max_interior > 0.30
    assert res.p1_sub_auto_min > 0.20
    assert res.p1_cj_k2_causal_err < 1e-14
    assert res.p1_cj_k4_causal_err < 1e-14
    assert res.p1_cj_k2_kms_diff > 1.0
    assert res.p1_cj_k4_kms_diff > 1.0

    # Pillar 2: Exact Creutz E <-> B symmetry vs NG-IV.129b Gaussian KS breaking
    assert res.p2_min_bessel_u1 > 0.0
    assert res.p2_max_herm_rel < 1e-14
    assert res.p2_min_lam > 1e-5
    assert res.p2_max_unit_err < 1e-12
    assert res.p2_max_eb_creutz < 1e-13
    assert res.p2_min_eb_ks > 5e-4
    assert res.p2_max_eb_ks > 0.10
