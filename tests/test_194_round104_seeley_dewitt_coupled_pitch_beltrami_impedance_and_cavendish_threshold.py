"""Targeted pytest verification suite for L1.1.11 & L1.1.11a_NOGO
(Round 104, F-04 Closure, Core Lean 4 §86):
4D Seeley-DeWitt Goldstone Shift-Symmetry Selection, Coupled 2D_4^* Richardson FSI Pitch &
Dual Beltrami Impedance Contraction, and Joint Polarization-Scheme / Gauge-Threshold
< 1% Forward Cavendish G Obstruction (NG-IV.156a).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round104_seeley_dewitt_coupled_pitch_beltrami_impedance_and_cavendish_threshold import (
    verify_l1111_fast_smoke,
    verify_l1111_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC86_THEOREM = (
    "seeley_dewitt_goldstone_polarization_pitch_and_twoloop_cavendish_threshold"
)
_L1111_ID = (
    "L1.1.11_SEELEY_DEWITT_GOLDSTONE_FSI_PITCH_AND_DUAL_BELTRAMI_IMPEDANCE_RECONCILIATION"
)
_L1111_NOGO_ID = (
    "L1.1.11a_NOGO_ONE_LOOP_POLARIZATION_SCHEME_AND_GAUGE_THRESHOLD_SUBPERCENT_G_OBSTRUCTION"
)


def test_round104_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §86 presence, and ProofDAG status."""
    res = verify_l1111_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 8

    lc = res["lean4_sec86"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 88

    assert res["pillar1"]["passed"] is True
    assert res["pillar2"]["passed"] is True
    assert res["pillar3"]["passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L1111_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L1111_NOGO_ID].effective_status == "NOGO_MILESTONE"


@pytest.mark.slow
def test_round104_l1111_full_3grid_seeley_dewitt_impedance_and_cavendish_closure() -> None:
    """Full 4-pillar 3-grid closure + live Lean 4 §86 kernel axiom check for L1.1.11*."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l1111_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["xi_goldstone_locked"] == 0
    assert abs(p1["c_ind_goldstone"] - 1.0 / 6.0) < 1.0e-12
    assert abs(p1["c_ind_4mode"] - 2.0 / 3.0) < 1.0e-12

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["p_bz"] >= 1.98
    assert p2["p_gold_3grid"] >= 1.98
    assert 1.370 < p2["x_gold_rich"] < 1.378
    assert 1.248 < p2["x_4pol_rich"] < 1.256
    assert p2["gap_gold_u2"] < 0.016
    assert p2["contraction_ratio_u2"] > 4.4
    assert p2["gap_4pol_umag"] < 0.028
    assert p2["umag_bracketed_3_4"] is True

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["sym_x_res"] == 0
    assert p3["sym_tc_res"] == 0
    assert p3["dx_ceiling_1pct_ppm"] < 96.0
    assert p3["da_ceiling_1pct"] < 0.005
    assert p3["p_rk4"] >= 3.8
    assert p3["rk4_max_err"] < 1.0e-12
    assert p3["amp_pol_scheme_spread"] > 1.5e4

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["dx_ceiling_codata_ppm"] < 0.23
    assert p4["da_ceiling_codata"] < 1.0e-5

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC86_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 24
    assert tier.tier2_count == 64
