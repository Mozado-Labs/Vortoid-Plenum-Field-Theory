"""Round 164 (TH-02) pytest suite for L0.0.10 / L0.0.10a_NOGO & L5.2.24b_EFT cl. 25."""
from __future__ import annotations

import math

import pytest

from pft5.dag_round164_th02_brst_bv_lsz_callan_symanzik_weinberg_witten_coleman_mandula_and_mermin_wagner_closure import (
    verify_round164_fast_smoke,
    verify_round164_full,
)

pytestmark = pytest.mark.slow


def test_round164_fast_smoke_guard0_lean4_and_pillar1() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §146 (#154), and 7/7 exact SymPy proofs."""
    res = verify_round164_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] >= 14
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec146"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 154
    assert ln["sec146_banner"] is True
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_passed"] == 7 and p1["n_total"] == 7
    assert all(p1["checks"].values())
    for key in (
        "p1_1_brst_bv_nilpotency",
        "p1_2_slavnov_taylor_ward",
        "p1_3_lsz_kallen_cutkosky",
        "p1_4_callan_symanzik_pde",
        "p1_5_weinberg_witten_tegr_bypass",
        "p1_6_coleman_mandula_direct_sum",
        "p1_7_mermin_wagner_integrals",
    ):
        assert p1["checks"][key] is True
    assert abs(p1["gluon_only_st_int"] - (-0.25)) < 1.0e-12
    assert p1["uv_polarizations_total"] == 77
    assert p1["cm_bosonic_dim"] == 31


def test_round164_l0010_master_equations_brst_lsz_cs_ww_cm_and_mw() -> None:
    """Verify full TH-02 closure across pure-BU Pillars 1-3 (L0.0.10 / L0.0.10a_NOGO)."""
    res = verify_round164_full(compile_lean=False)
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    ba, bb, bc = p2["block_a"], p2["block_b"], p2["block_c"]

    assert ba["q2_sq_norm"] < 1.0e-14
    assert ba["betti_su2"] == [1, 0, 0, 1]
    assert ba["q2_bad_sq_norm"] > 0.5
    assert ba["q3_sq_norm"] < 1.0e-14
    assert ba["betti_su3"] == [1, 0, 0, 1, 0, 1, 0, 0, 1]
    assert ba["p_haar_12"] > 3.9 and ba["p_haar_23"] > 3.9
    assert ba["wilson_haar_bessel_err"] < 1.0e-13
    assert ba["gribov_n_copies"] == 4
    assert ba["neuberger_signed_sum"] == 0
    assert ba["gribov_bias_rel"] > 0.20

    assert bb["p_disp_12"] > 3.9 and bb["p_disp_23"] > 3.9
    assert bb["disp_errs_3grid"][-1] < 1.0e-9
    assert bb["kk_spacelike_err"] < 1.0e-15
    assert bb["kk_uhp_err"] < 1.0e-11
    assert bb["max_kk_boundary_err"] < 1.0e-13
    assert bb["max_optical_err"] < 1.0e-14
    assert bb["max_s_matrix_unit_err"] < 1.0e-14
    assert 0.0 < bb["lsz_z_exact"] < 1.0
    assert bb["p_lsz_12"] > 3.9 and bb["p_lsz_23"] > 3.9

    assert bc["p_cs_12"] > 3.95 and bc["p_cs_23"] > 3.95
    assert bc["cs_inv_drift_fine"] < 1.0e-11
    assert bc["w1_max_err"] < 1.0e-13
    assert bc["w2_slope_rel_err"] < 1.0e-3
    assert math.isclose(bc["w2_slope_exact"], 1.0 / (2.0 * math.pi), rel_tol=1.0e-12)
    assert bc["m2_order_ratio_64_vs_8"] < 0.30
    assert 0.98 < bc["p_mw3_12"] < 1.02 and 0.98 < bc["p_mw3_23"] < 1.02
    assert bc["w3_extrap_err"] < 2.0e-4

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng_iv_216a_ghost_free_st_and_gribov_neuberger_nogo"] is True
    assert p3["ng_iv_216b_ww_cm_and_2d_mermin_wagner_nogo"] is True


def test_round164_quarantined_confrontations_and_lean_corpus_integrity() -> None:
    """Verify quarantined Pillar 4 empirical confrontations, M-01..M-05 open, and Lean 4 #154."""
    res = verify_round164_full(compile_lean=True)
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["clauses"] == {"L5.2.24b_EFT": 25}
    assert abs(p4["lep_z_peak_unitarity"]["pull_sigma"]) < 0.6
    assert p4["lep_z_peak_unitarity"]["nonunit_foil_pull_sigma"] < -400.0
    assert abs(p4["qcd_2l_callan_symanzik_mb"]["pull_sigma"]) < 1.0
    assert p4["qcd_2l_callan_symanzik_mb"]["frozen_foil_pull_sigma"] > 15.0
    assert p4["weinberg_witten_spectrum"]["massless_spin2_bound_states"] == 0
    assert p4["m01_m05_untouched_open"] is True
    assert p4["zero_retired_fields"] is True
    assert p4["lean_compile_ok"] is True
    assert p4["lean_counts"]["total_axiom_targets"] >= 154
    assert p4["lean_counts"]["tier1_count"] >= 90
    assert p4["lean_counts"]["tier2_count"] == 64
