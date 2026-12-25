"""Tests for Pillar 117: Sweep Engine v1.12 Upgrades & Round 26 Closures
(L6.2.10 Adler Trace Dynamics NG-IV.70 & Barandes Indivisible Stochastic Processes NG-IV.71)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round26_adler_trace_and_barandes_indivisible_closures import (
    verify_adler_trace_dynamics_and_barandes_indivisible_stochastic_audit,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_12_bank_and_round25_memory() -> None:
    """Verify v1.12 bank (65+ ops, 58+ invariants), R24-25 memory exclusion, and 2 novel v1.12 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 65
    assert len(bank.invariants) >= 58

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=25,
    )
    assert rep_novel["n_known_hits"] == 0
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r24_25_k in (
        "SEAM_IDLER_UNITARY_GAP_PROTECTION",
        "TVOR_HANDLE_DEFECT_HARMONIC_ZERO_MODE",
    ):
        assert r24_25_k not in kernels
    for r26_k in (
        "ADLER_MILLARD_GV_CONSERVATION_AND_TRACELESSNESS",
        "BARANDES_TVOR_UNISTOCHASTIC_INDIVISIBILITY",
    ):
        assert r26_k in kernels


@pytest.mark.slow
def test_l6210_adler_trace_dynamics_and_barandes_indivisible_stochastic_audit() -> None:
    """Verify L6.2.10 & NG-IV.70..71: Adler trace dynamics on G_V/T_Kel/T_Vor and Barandes indivisible stochastic coarse-graining."""
    res = verify_adler_trace_dynamics_and_barandes_indivisible_stochastic_audit()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.70", "NG-IV.71")

    # A1: exact trace algebra & Adler-Millard conservation
    assert 1.95 <= res.a1_sv_order_p12 <= 2.05
    assert 1.95 <= res.a1_sv_order_p23 <= 2.05
    assert res.a1_max_adler_drift < 1.0e-13

    # A2: bosonic Gaussian dispersion no-go & fermionic Berezin contrast
    assert res.a2_threshold_roots == ("1/2",)
    assert res.a2_expect_comm_res == 0
    assert res.a2_bosonic_ward_res == 0
    assert res.a2_fermionic_ward_res == 0
    assert res.a2_uv_anomaly_at_nB_eq_nF == 0
    assert res.a2_cB_equals_cF_holds is False
    assert res.a2_gauss_hermite_max_err < 1.0e-14

    # A3: Wedderburn-Artin & positive-ensemble Bell / Renou dichotomy
    assert abs(res.a3_lp_max_S - 2.0) < 1.0e-9
    assert res.a3_lp_N_minus < 1.0e-12
    assert res.a3_mc_abs_S_indep <= 2.0
    assert res.a3_diag_model_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.a3_diag_1src_S_err < 1.0e-14
    assert abs(res.a3_renou_T_indep - 4.0 * math.sqrt(2.0)) < 1.0e-13
    assert res.a3_renou_T_indep < 7.6605
    assert abs(res.a3_renou_T_global - 6.0 * math.sqrt(2.0)) < 1.0e-13

    # B1: Mori-Zwanzig indivisibility
    assert 3.95 <= res.b1_rk4_order_p1 <= 4.05
    assert 3.95 <= res.b1_rk4_order_p2 <= 4.05
    assert res.b1_rk4_finest_err < 1.0e-9
    assert res.b1_ck_l1 > 1.0e-3
    assert res.b1_divider_min < -1.0e-4

    # B2: Perron-Frobenius & Jarlskog on coarse-grained G_V chain
    assert res.b2_pf_global_min > 0.0
    assert res.b2_pf_zero_count == 0
    assert res.b2_gv_bistochastic is True
    assert res.b2_gv_min_4j2 < -0.01
    assert res.b2_tvor14_model_role == "DIAGNOSTIC_COMPARISON_MODEL"

    # B3: spacelike Bell factorization of indivisible baths
    assert res.b3_max_abs_S <= 2.0
    assert res.b3_max_signaling < 1.0e-14
    assert res.b3_max_N_minus < 1.0e-12
    assert res.b3_cross_wing_dP > 0.10
    assert res.b3_singlet_model_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.b3_singlet_S_err < 1.0e-14
    assert abs(res.b3_singlet_N_minus - (math.sqrt(2.0) - 1.0) / 2.0) < 1.0e-12

    assert res.opbank_passed is True
