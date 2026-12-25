"""Targeted pytest verification suite for L8.1.24 & L8.1.24a_NOGO
(Round 110, Step 3 / Unified Three-Scale Zero-Parameter Master Dielectric Susceptibility
Operator & Six-Regime Closure, Core Lean 4 §92):
Single zero-switch, zero-L_LSS, baryon-sourced bandpass operator across Cassini (10 AU), Gaia DR3
(15 kAU), SPARC RAR/BTFR (2-30 kpc), Abell 1795 cluster (S_Kubo), EH98 BAO / BOSS-eBOSS / S_8
LSS, and low-l ISW, plus NG-IV.162a (global 10 Mpc galactic disk annihilation) and NG-IV.162b
(total-matter dielectric S_8 overshoot).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round110_unified_three_scale_master_dielectric_operator_and_six_regime_closure import (
    verify_l8124_fast_smoke,
    verify_l8124_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

pytestmark = pytest.mark.slow

_LEAN4_SEC92_THEOREM = (
    "unified_three_scale_master_dielectric_bandpass_sum_rules_and_six_regime_closure"
)
_L8124_ID = (
    "L8.1.24_UNIFIED_THREE_SCALE_ZERO_PARAMETER_MASTER_DIELECTRIC_SUSCEPTIBILITY_OPERATOR_AND_SIX_REGIME_CLOSURE"
)
_L8124_NOGO_ID = (
    "L8.1.24a_NOGO_GLOBAL_10MPC_LSS_LOWPASS_GALACTIC_DISK_ANNIHILATION_AND_TOTAL_MATTER_DIELECTRIC_OVERCOUNT"
)


def test_round110_fast_algebraic_and_lean4_smoke() -> None:
    """Pure-BU smoke check for AST dual-track quarantine, Lean 4 §92 presence, P1-P3, and ProofDAG status."""
    res = verify_l8124_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []
    assert qa["pure_bu_functions_audited"] >= 10

    lc = res["lean4_sec92"]
    assert lc["passed"] is True
    assert lc["zero_sorry"] is True
    assert lc["n_print_axioms"] >= 94

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["sum_w_zero"] is True
    assert p1["sum_w_invL2_zero"] is True
    assert p1["res_1h_zero"] is True
    assert p1["res_2h_zero"] is True
    assert p1["res_3h_zero"] is True
    assert p1["origin_coeffs_r012_zero"] is True
    assert p1["c3_exact_ok"] is True
    assert p1["c3_ir_limit_ok"] is True
    assert p1["rank_h_aux_3"] == 0
    assert p1["rank_h_red"] == 2
    assert p1["ng162a_gal_suppression"] < 1.0e-5

    assert res["pillar2"]["passed"] is True
    assert res["pillar3"]["passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eval_map = dag.evaluate_all()
    assert eval_map[_L8124_ID].effective_status == "CERTIFIED_BU"
    assert eval_map[_L8124_NOGO_ID].effective_status == "NOGO_MILESTONE"


def test_round110_l8124_unified_three_scale_master_dielectric_six_regime_closure() -> None:
    """Full 4-pillar Step 3 verification + live Core Lean 4 §92 kernel & Tier-1 audit."""
    from pft5.core_lean4_formal_proofs import (
        _run_lean4_kernel_verification,
        verify_lean4_full_corpus_tier_audit,
    )

    res = verify_l8124_full_closure(quick=False)
    assert res["all_passed"] is True

    assert res["pillar1"]["passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert 1.95 <= p2["p_order_12"] <= 2.05
    assert 1.95 <= p2["p_order_23"] <= 2.05
    assert p2["fine_rel_err"] < 5.0e-5
    assert p2["rel_tiny_cubic"] < 1.0e-3
    assert p2["naive_cancellation_rel_err"] > 100.0

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert 3.90 <= p3["p_rk4"] <= 4.10
    assert 0.90 < p3["rel_rms_baryon_master"] < 1.00
    assert p3["rel_rms_total_matter_nogo"] > 1.05
    assert p3["p_isw"] >= 3.80
    assert p3["isw_cv_ratio_dimless"] < 0.05

    p4 = res["pillar4_quarantined"]
    assert p4["passed"] is True
    assert p4["dg_10au_si"] < 1.0e-13
    assert p4["q2_proxy_e27"] < 1.0e-4
    assert p4["dh_pull"] < 1.0
    assert p4["dv_wb_pct"] < 1.0e-5
    assert abs(p4["banik_sigma"]) < 0.5
    assert p4["sparc_10kpc_f_master"] > 0.9999
    assert p4["sparc_30kpc_rel_dev_mond"] < 1.0e-3
    assert p4["rel_btfr_30kpc"] < 0.02
    assert p4["ng162a_llss_10kpc_suppression"] < 1.0e-5
    assert 1.5 < p4["kt_crit_kev"] < 2.2
    assert p4["s_kubo_a1795"] < 0.06
    assert 147.0 < p4["r_drag_eh98_mpc"] < 154.0
    assert 1.50 < p4["r_ws_mpc"] < 1.65
    assert 3.90 <= p4["p_rk4_eh98"] <= 4.10
    assert 0.759 <= p4["s8_vpft_unified_zero_llss"] <= 0.832
    assert p4["s8_total_matter_nogo"] > 0.832
    assert p4["fsig8_chi2_dof"] < 1.6
    assert p4["max_boss_pull"] < 2.0
    assert p4["bao_peak_rel_shift"] < 0.005
    assert p4["isw_l2_cv_sigma"] < 0.05

    kres = _run_lean4_kernel_verification()
    assert kres["returncode"] == 0
    axs = kres["axiom_map"][_LEAN4_SEC92_THEOREM]
    assert set(axs).issubset({"propext", "Quot.sound"})

    tier = verify_lean4_full_corpus_tier_audit()
    assert tier.compiler_returncode == 0
    assert tier.zero_sorry_verified is True
    assert tier.allowed_axioms_only is True
    assert tier.tier1_count >= 30
    assert tier.tier2_count == 64
    assert tier.tier1_count + tier.tier2_count == tier.total_axiom_targets
