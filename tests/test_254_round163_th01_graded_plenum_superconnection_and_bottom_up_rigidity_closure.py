"""Round 163 (TH-01) pytest suite for L0.0.9 / L0.0.9a_NOGO, L5.2.24b_EFT cl. 24 & L8.1.19b_EFT cl. 10."""
from __future__ import annotations

import math

import pytest

from pft5.dag_round163_th01_graded_plenum_superconnection_and_bottom_up_rigidity_closure import (
    verify_round163_fast_smoke,
    verify_round163_full,
)

pytestmark = pytest.mark.slow


def test_round163_fast_smoke_guard0_lean4_and_pillar1() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §145 (#153), and 7/7 exact SymPy proofs."""
    res = verify_round163_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] >= 12
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec145"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 153
    assert ln["sec145_banner"] is True
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_passed"] == 7 and p1["n_total"] == 7
    assert p1["uv_polarizations_total"] == 77
    assert p1["palatini_r2_kinetic"] == 0
    assert p1["palatini_d2u_at_0"] == 0


def test_round163_l009_graded_superconnection_su4_fs_palatini_and_riccati_rigidity() -> None:
    """Verify full TH-01 closure: Pillars 1-3 pure-BU (L0.0.9/a_NOGO) and Pillar 4 quarantined."""
    res = verify_round163_full(compile_lean=True)
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    ba, bb, bc = p2["block_a"], p2["block_b"], p2["block_c"]

    assert ba["registry_total"] == 19
    assert ba["super_jacobi_err"] < 1.0e-13
    assert ba["n_su4_irreps_checked"] == 64
    assert ba["n_real_fs_plus1"] == 16
    assert ba["n_complex_fs_0"] == 48
    assert ba["n_pseudoreal_fs_minus1"] == 0
    assert ba["fs_err_3grid"][-1] < 1.0e-12

    assert bb["p_met_rk4"] >= 3.8
    assert bb["pal_to_met_ratio"] < 2.0e-3
    assert abs(bb["w_osc_metric_3grid"][-1]) < 0.015
    assert math.isclose(bb["w_osc_palatini_3grid"][-1], 1.0 / 3.0, abs_tol=0.002)
    assert bb["p_w_met_rk4"] >= 3.7 and bb["p_w_pal_rk4"] >= 3.7

    assert bc["p_ricc_r62"] >= 3.8 and bc["p_ricc_bj"] >= 3.8
    assert 0.125 < bc["delta_tc_bj_minus_r62"] < 0.133
    assert 0.58 < bc["f_ew_ratio_bj_over_r62"] < 0.62
    assert 0.34 < bc["lam_de_ratio_bj_over_r62"] < 0.38
    assert bc["p_growth_rk4"] >= 3.8 and bc["growth_supp_ratio"] < 0.90

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng_iv_215a_composite_ghost_and_su4_pseudoreal_void_nogo"] is True
    assert p3["ng_iv_215b_palatini_nullity_dielectric_lock_and_port_riccati_collapse_nogo"] is True


def test_round163_quarantined_confrontations_and_lean_corpus_integrity() -> None:
    """Verify quarantined Pillar 4 empirical exclusions, M-01..M-05 open, and Lean 4 #153."""
    res = verify_round163_full(compile_lean=True)
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["clauses"] == {"L5.2.24b_EFT": 24, "L8.1.19b_EFT": 10}
    assert p4["a_uv_ind_shamir_ghost"] < -0.25
    assert p4["palatini_quartic_ns_act_pull"] < -3.0
    assert p4["ew_riccati_bj_port"]["as_pull"] < -4.0
    assert p4["ew_riccati_bj_port"]["f_ew_2l_gev"] < 960.0
    assert p4["ew_riccati_bj_port"]["lam_de_mev"] < 0.85
    assert abs(p4["ew_riccati_r62"]["as_pull"]) < 1.0
    assert abs(p4["ew_riccati_r62"]["mw_pull"]) < 1.0
    assert p4["m01_m05_untouched_open"] is True
    assert p4["zero_retired_fields"] is True
    assert p4["lean_compile_ok"] is True
    assert p4["lean_counts"]["total_axiom_targets"] >= 153
    assert p4["lean_counts"]["tier1_count"] >= 89
    assert p4["lean_counts"]["tier2_count"] == 64
