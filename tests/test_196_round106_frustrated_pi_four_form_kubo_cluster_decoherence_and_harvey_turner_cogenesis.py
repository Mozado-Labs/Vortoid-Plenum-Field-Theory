"""Targeted pytest verification suite for L8.1.22 & L8.1.22a_NOGO
(Round 106, F-03 Closure, Core Lean 4 §88):
Frustrated theta_4F = pi 4-Form Ground State vs theta_4F = 0 Schwinger Decay (NG-IV.158a),
Unified Kubo Thermal + Dynamical Cluster Decoherence (S_Kubo), and Pati-Salam Delta_R
Harvey-Turner Topological Co-Genesis (NG-IV.158b).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round106_frustrated_pi_four_form_kubo_cluster_decoherence_and_harvey_turner_cogenesis import (
    verify_l8122_fast_smoke,
    verify_l8122_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC88_THEOREM = (
    "frustrated_pi_four_form_ground_state_kubo_cluster_decoherence_and_harvey_turner_cogenesis"
)
_L8122_ID = (
    "L8.1.22_FRUSTRATED_PI_FOUR_FORM_GROUND_STATE_KUBO_CLUSTER_DECOHERENCE_AND_DELTA_R_HARVEY_TURNER_COGENESIS_CLOSURE"
)
_L8122_NOGO_ID = (
    "L8.1.22a_NOGO_THETA_ZERO_FOUR_FORM_SCHWINGER_DECAY_AND_UNASSISTED_BARYONIC_SPHALERON_DARK_MATTER_OVERCLOSURE"
)


def test_round106_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §88 presence, and ProofDAG status."""
    res = verify_l8122_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 5

    lc = res["lean4_sec88"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 90

    assert res["pillar1"]["passed"] is True
    assert res["pillar2"]["passed"] is True
    assert res["pillar3"]["passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L8122_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L8122_NOGO_ID].effective_status == "NOGO_MILESTONE"


@pytest.mark.slow
def test_round106_l8122_full_3grid_four_form_kubo_and_cogenesis_closure() -> None:
    """Full 4-pillar verification + live Lean 4 §88 kernel axiom check for L8.1.22*."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l8122_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["sym_theta0_min_zero_ok"] is True
    assert p1["sym_pi_degenerate_positive_ok"] is True
    assert p1["pi_ground_state_quanta"] == [-1, 0]

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["sym_isotropy_ok"] is True
    assert p2["sym_kubo_limits_ok"] is True
    assert p2["p_quad"] >= 3.80
    assert p2["s_cold_dimless"] > 0.999
    assert p2["s_hot_dimless"] < 0.06

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["sym_ht_exact_ok"] is True
    assert p3["ratio_unbroken_str"] == "28/79"
    assert p3["ratio_broken_str"] == "12/37"

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert abs(p4["lambda_de_rel_err"]) < 0.025
    assert p4["s_kubo_cold_disk"] > 0.999
    assert p4["s_kubo_a1795"] < 0.06
    assert p4["omega_c_h2_nogo_unassisted"] > 0.30
    lo_dm, hi_dm = p4["omega_c_h2_delta_r_band"]
    assert lo_dm <= p4["omega_c_h2_planck"] <= hi_dm

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC88_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 26
    assert tier.tier2_count == 64
