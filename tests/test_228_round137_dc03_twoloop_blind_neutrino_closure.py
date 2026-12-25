"""Tests for Round 137 (`DC-03` / `L5.2.31` & `L5.2.31a_NOGO`): Complete 2-Loop
Weinberg-Operator Sequential Seesaw RG, Rephasing-Invariant Majorana Phases
`(alpha_21, alpha_31)`, Exact Complex `m_bb`, and Blind Neutrino Predictions Closure.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round137_dc03_twoloop_blind_neutrino_closure import (
    verify_l5231_fast_smoke,
    verify_l5231_twoloop_blind_neutrino_closure,
)

pytestmark = pytest.mark.slow


def test_round137_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l5231_fast_smoke()
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["init_lazy_quarantine_clean"] is True
    assert res["guard0_quarantine"]["pure_bu_functions_audited"] >= 14
    assert res["guard0_quarantine"]["benchmark_leaks_in_pure_bu"] == []
    assert res["guard0_quarantine"]["empirical_literal_leaks_in_pure_bu"] == []

    assert res["lean_presence"]["lean_presence_passed"] is True
    assert res["lean_presence"]["sec119_header_present"] is True
    assert res["lean_presence"]["sec119_theorem_present"] is True
    assert res["lean_presence"]["sec119_in_print_axioms"] is True
    assert res["lean_presence"]["zero_sorry"] is True
    assert res["lean_presence"]["n_print_axioms"] >= 127
    assert res["lean_presence"]["tier1_count"] >= 63
    assert res["lean_presence"]["tier2_count"] == 64

    assert res["pillar1_symbolic"]["all_zero_residual"] is True
    assert res["pillar1_symbolic"]["n_passed"] == 7
    assert res["pillar2_pure_bu_rg"]["pillar2_passed"] is True
    assert res["pillar3_nogo"]["pillar3_passed"] is True
    assert res["all_passed"] is True


def test_round137_l5231_dc03_full_twoloop_blind_neutrino_closure() -> None:
    from pft5.proof_dag_engine import ProofDAG

    res = verify_l5231_twoloop_blind_neutrino_closure(quick=False)
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["lean_presence"]["lean_presence_passed"] is True

    p1 = res["pillar1_symbolic"]
    assert p1["all_zero_residual"] is True
    assert p1["n_passed"] == 7
    assert p1["cos_2delta_bev_exact"] == "-19/27"
    assert p1["sin_2delta_bev_exact"] == "4*sqrt(23)/27"
    assert p1["tree_mbb_min_coeff_exact"] == "368/6561"

    p2 = res["pillar2_pure_bu_rg"]
    assert p2["pillar2_passed"] is True
    assert p2["u3_qln_covariance_err"] < 1.0e-14
    assert p2["u3_l_observable_invariance_err"] < 1.0e-13
    assert 3.85 <= p2["p_rk4_k3"] <= 4.15
    assert 3.85 <= p2["p_rk4_sum"] <= 4.15
    assert 3.85 <= p2["p_rk4_mbb"] <= 4.15
    assert p2["mbb_id_err_rel"] < 1.0e-13
    assert p2["majorana_inv_err"] < 1.0e-14
    assert p2["takagi_err"] < 1.0e-14
    rk = p2["rank_increasing"]
    assert rk["m1_over_m3_1loop"] < 1.0e-14
    assert rk["m1_over_m3_2loop"] > 1.0e-7
    assert rk["m1_over_m3_2loop"] / max(rk["m1_over_m3_1loop"], 1.0e-30) > 1.0e8

    p3 = res["pillar3_nogo"]
    assert p3["pillar3_passed"] is True
    assert p3["ng_189a_ok"] is True
    assert p3["ng_189b_ok"] is True
    assert p3["s23_sq_2l"] > 0.57
    assert p3["mbb_over_k3_2l"] > p3["mbb_analytic_floor_over_k3"]
    assert p3["mbb_over_k3_2l"] > 2.0 * p3["mbb_destructive_min_over_k3"]
    assert abs(p3["shift_1l_to_2l_sum_pct"]) > 0.9
    assert abs(p3["shift_1l_to_2l_mbb_pct"]) > 0.9
    assert p3["shift_1sc_to_seq_k1_pct"] > 1.5
    assert p3["shift_1sc_to_seq_mbb_pct"] > 1.0

    p4 = res["pillar4_blind_neutrinos"]
    assert p4["pillar4_passed"] is True
    assert p4["r93_1loop_match_rel_err"] < 1.0e-9
    assert 3.85 <= p4["p_rk4_m3"] <= 4.15
    assert 3.85 <= p4["p_rk4_mbb"] <= 4.15

    star = p4["star_2l"]
    assert 0.85 < star["m_nu_mev"][0] < 0.93
    assert 8.6 < star["m_nu_mev"][1] < 9.2
    assert 50.0 < star["m_nu_mev"][2] < 52.0
    assert 59.5 < star["sum_mnu_mev"] < 62.0
    assert 2.60 < star["mbb_direct_mev"] < 2.80
    assert star["mbb_id_err_mev"] < 1.0e-12
    assert star["pmns"]["majorana_inv_err"] < 1.0e-14
    assert 290.5 < star["pmns"]["delta_cp_deg"] < 291.2
    assert 0.0 < star["pmns"]["alpha21_deg"] < 0.01
    assert 356.0 < star["pmns"]["alpha31_deg"] < 357.0
    assert 134.5 < star["pmns"]["alpha31_minus_2d_deg"] < 135.0
    assert 0.57 < star["pmns"]["s23_sq"] < 0.585

    ricc = p4["riccati_2l"]
    bench = p4["bench_2l"]
    fit = p4["fit_ic19_2l"]
    assert ricc["mbb_id_err_mev"] < 1.0e-12
    assert bench["mbb_id_err_mev"] < 1.0e-12
    assert fit["mbb_id_err_mev"] < 1.0e-12
    assert 1.00e15 < fit["m_ps_gev"] < 1.10e15
    assert bench["sum_mnu_ev"] < 0.072
    assert bench["m_beta_mev"] < 450.0
    assert bench["mbb_direct_mev"] < 28.0
    assert ricc["mbb_direct_mev"] > 1.5
    assert p4["encloses_ic19_dm31"] is True
    assert p4["encloses_ic24_dm31"] is True
    assert p4["encloses_dm21"] is True
    assert p4["msw_l5230_max_rel_diff"] < 5.0e-3
    assert p4["all_bounds_ok"] is True
    assert p4["zero_retired_fields"] is True
    assert p4["m01_m05_untouched_open"] is True
    assert abs(p4["shift_1l_to_2l_sum_pct"]) > 3.5
    assert abs(p4["shift_1l_to_2l_mbb_pct"]) > 3.5
    assert res["all_passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    nogo_id = (
        "L5.2.31a_NOGO_INVERTED_ORDERING_LOWER_OCTANT_MBB_CANCELLATION_"
        "AND_SINGLE_SCALE_1LOOP_SEESAW_BIAS_NOGO"
    )
    core_id = (
        "L5.2.31_TWOLOOP_WEINBERG_SEQUENTIAL_SEESAW_MAJORANA_PHASES_"
        "AND_BLIND_NEUTRINO_CLOSURE"
    )
    assert nogo_id in dag.nodes
    assert core_id in dag.nodes
