"""Targeted pytest verification suite for L4.4.17 / L4.4.17a_NOGO & L7.3.14 / L7.3.14a_NOGO
(Round 99, M-02b, Core Lean 4 §81):
4-Regulator OS Link-vs-Site Audit, 3-Grid Continuum Universality, Extensive Nyquist Clocks,
and Two-Interface Redheffer Star-Product KMS-Voronoi Echo Cavity.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round99_os_regulator_universality_and_redheffer_echo_cavity import (
    verify_l4417_l7314_fast_smoke,
    verify_l4417_l7314_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC81_THEOREM = (
    "four_regulator_os_symanzik_decay_extensive_nyquist_and_redheffer_star_passivity"
)
_L4417_ID = (
    "L4.4.17_FOUR_REGULATOR_OS_UNIVERSALITY_EXTENSIVE_NYQUIST_AND_REDHEFFER_ECHO_CAVITY_CLOSURE"
)
_L4417_NOGO_ID = (
    "L4.4.17a_NOGO_MULTI_TICK_SITE_OS_VIOLATION_AND_NAIVE_ECHO_PRODUCT_UNDERPREDICTION"
)
_L7314_ID = (
    "L7.3.14_FOUR_REGULATOR_OS_AND_REDHEFFER_KMS_VORONOI_ECHO_CAVITY_CLOSURE"
)
_L7314_NOGO_ID = (
    "L7.3.14a_NOGO_NAIVE_PRODUCT_ECHO_UNDERPREDICTION_AND_CAVITY_BARRIER_BYPASS"
)


def test_round99_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) pure-BU smoke check for AST quarantine, Lean §81 presence, and ProofDAG status."""
    res = verify_l4417_l7314_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["emp_leak_hits"] == []

    lc = res["lean_sec81"]
    assert lc["present"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 83

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L4417_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L4417_NOGO_ID].effective_status == "NOGO_MILESTONE"
    assert eval_map[_L7314_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L7314_NOGO_ID].effective_status == "NOGO_MILESTONE"
    assert eval_map["L7.3.13b_EFT_SATURATION_CALIBRATED_RHF_EOS_ECHO_AND_A7_BBN_CONFRONTATION"].effective_status == "CONDITIONAL_EFT"


@pytest.mark.slow
def test_round99_l4417_l7314_full_os_universality_and_redheffer_echo_closure() -> None:
    """Full Pillars 1, 2 & quarantined 4 closure + live Lean 4 §81 kernel axiom check."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l4417_l7314_full_closure(quick=False)
    assert res["all_passed"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["z4_link_os_passes_of_24"] == 24
    assert p1["tri2d4_link_os_passes_of_24"] == 24
    assert p1["symanzik_rhombus_min_hankel_eig"] < -5.0e-4
    assert p1["t48_site_min_hankel_eig"] < -1.0e-3
    assert 1.95 <= p1["p_z4_order"] <= 2.08
    assert 3.80 <= p1["p_symanzik_order"] <= 4.15
    assert 1.95 <= p1["p_regulator_universality_diff"] <= 2.08
    assert p1["regulator_diff_at_48"] < 5.0e-4

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["sympy_unitarity_res"] == 0
    assert p2["sympy_passivity_res"] == 0
    assert p2["max_rcav_abs"] <= 1.0 + 1.0e-13
    assert p2["fft_grids"] == [1024, 2048, 4096]
    assert p2["fft_drift_2048_4096"] < 1.0e-6
    assert 11.585 < p2["ratio_cw_exact"] < 11.586
    assert abs(p2["ratio_fft_4096"] - p2["ratio_cw_exact"]) / p2["ratio_cw_exact"] < 0.03

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["snr_naive_o4"] < 0.50
    assert 1.5 < p4["snr_redheffer_o4"] < 3.0
    assert p4["snr_redheffer_3g"] > 40.0

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC81_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 19
    assert tier.tier2_count == 64
