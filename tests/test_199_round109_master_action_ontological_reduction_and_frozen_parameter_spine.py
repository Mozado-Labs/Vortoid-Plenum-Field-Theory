"""Targeted pytest verification suite for L6.0.4 & L6.0.4a_NOGO
(Round 109, Step 2 / Master Action 19->5 Ontological Reduction & Frozen L0->L8 Spine, Core Lean 4 §91):
Programmatic 19 = 6 + 2 + 5 + 6 Field Registry Audit, 4D p-Form Wave DOFs, 16x16 Pati-Salam Q_em
Cartan Embedding, Naive Additive Overcounting (+39 DOFs = NG-IV.161a), Exact 24-Component Palatini /
10-Vector S^9 HS / Radial Helmholtz BVP / 52->8+44 Bloch KD Schur Eliminations, Frozen Coupled
L0->L8 Spine (x_eq*, t_cross*, Pi_1, Pi_2, Z_core, alpha_{G,EW}, y_DE) + NG-IV.161b Cross-Sector Drift,
and Single-SI-Anchor (L6.0.1_EFT) Unified Readout.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round109_master_action_ontological_reduction_and_frozen_parameter_spine import (
    verify_l604_fast_smoke,
    verify_l604_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC91_THEOREM = (
    "master_action_ontological_reduction_and_frozen_parameter_spine_closure"
)
_L604_ID = (
    "L6.0.4_MASTER_ACTION_19_TO_5_ONTOLOGICAL_REDUCTION_AND_FROZEN_L0_TO_L8_PARAMETER_SPINE_CLOSURE"
)
_L604_NOGO_ID = (
    "L6.0.4a_NOGO_NAIVE_19FIELD_ADDITIVE_ACTION_OVERCOUNTING_AND_CROSS_SECTOR_XEQ_SPINE_DRIFT"
)


def test_round109_fast_algebraic_and_lean4_smoke() -> None:
    """Pure-BU smoke check for AST dual-track quarantine, Lean 4 §91 presence, P1, and ProofDAG status."""
    res = verify_l604_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []

    lc = res["lean4_sec91"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 93

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["registry_total_fields"] == 19
    assert p1["ontology_class_counts"] == {
        "uv_generating": 6,
        "ir_projection": 2,
        "auxiliary_constraint": 5,
        "composite_collective": 6,
    }
    assert p1["reduction_acyclic_1step"] is True
    assert p1["retired_fields_clean"] is True
    assert p1["p_form_4d_wave_dofs"] == {1: 2, 2: 1, 3: 0}
    assert p1["ps_q_em_cartan_residual_zero"] is True
    assert p1["ps_q_em_su3_commutes"] is True
    assert p1["ps_charges_exact"] is True
    assert p1["ng161a_spurious_overcount"] == 39

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L604_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L604_NOGO_ID].effective_status == "NOGO_MILESTONE"


def test_round109_master_action_19_to_5_reduction_and_frozen_l0_to_l8_spine_closure() -> None:
    """Full 4-pillar Step 2 closure verification + live Core Lean 4 §91 kernel & Tier-1 audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l604_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["ng161a_spurious_overcount"] == 39

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["palatini_kin_rank"] == 0
    assert p2["palatini_24_matrix_rank"] == 24
    assert p2["palatini_fierz_exact"] is True
    assert p2["hs_s9_kin_rank"] == 0
    assert p2["hs_s9_elimination_exact"] is True
    assert p2["aux_helmholtz_kin_rank"] == 0
    assert p2["stueckelberg_unitary_exact"] is True
    assert p2["helmholtz_p_order"] >= 1.98
    assert p2["helmholtz_green_rel_err"] < 3.0e-4
    assert p2["tvor_counts"] == (2, 14, 24, 12)
    assert p2["kd_zero_modes"] == 8
    assert p2["kd_optical_modes"] == 44
    assert p2["kd_optical_gap"] > 0.45
    assert 0.98 <= p2["kd_haa_linear_order"] <= 1.02
    assert p2["kd_schur_quad_order_1"] >= 1.98
    assert p2["kd_schur_quad_order_2"] >= 1.98

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert abs(p3["c_ind_goldstone"] - 1.0 / 6.0) < 1e-14
    assert p3["p_bz"] >= 1.98
    assert p3["p_coupled"] >= 1.98
    assert 1.370 < p3["x_eq_star"] < 1.378
    assert p3["p_rk4"] >= 3.95
    assert p3["rk4_err_last"] < 1e-8
    assert 9.060 < p3["t_cross_star"] < 9.065
    assert p3["pi2_bare_jump_rel"] > 0.50
    assert p3["pi2_mixed_drift_rel"] > 0.054
    assert 0.026 < p3["drift_lin_bare_vs_star"] < 0.028
    assert 0.054 < p3["drift_quad_bare_vs_star"] < 0.056
    assert p3["jacobian_8x8_lower_triangular"] is True
    assert p3["si_gauge_invariance_exact"] is True
    assert p3["de_grav_invariance_exact"] is True

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert 8.8e18 < p4["e_uv_star_gev"] < 9.0e18
    assert 1.02e15 < p4["m_ps_star_gev"] < 1.04e15
    assert p4["in_few_band"] is True
    assert 1595.0 < p4["f_ew_star_gev"] < 1620.0
    assert 0.020 < p4["xi_star"] < 0.030

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC91_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 29
    assert tier.tier2_count == 64
