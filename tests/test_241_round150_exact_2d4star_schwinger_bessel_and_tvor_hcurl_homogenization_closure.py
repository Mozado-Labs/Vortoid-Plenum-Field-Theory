"""Pytest suite for Round 150 (L1.1.12 / L1.1.12a_NOGO, Pathways A & B):
Exact Infinite-Volume 2D_4^* Schwinger-Bessel Series + B_4 Weyl-Orbit 2-Loop Sunsets,
T_Vor p/h-Refined H^1/H(curl)/Dual-H^1 Variational Sandwiches (Exact Analytic u_rms +
Upgraded GL Quadrature), & Transparent Round 50 -> Round 62 -> Round 100 a_UV Provenance Audit.
"""
from __future__ import annotations

import pytest

from pft5.dag_round150_exact_2d4star_schwinger_bessel_and_tvor_hcurl_homogenization_closure import (
    verify_round150_fast_smoke,
    verify_round150_full,
)

pytestmark = pytest.mark.slow


def test_round150_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_round150_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 29
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec132"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 140
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 6
    assert all(p1["res_flags"])
    assert p1["n_zeros"] == 8
    assert abs(p1["c1_tau"] - 1.0) < 1.0e-15
    assert abs(p1["c2_tau"] - 4.0 / 3.0) < 1.0e-15
    assert abs(p1["c3_tau"] - 83.0 / 36.0) < 1.0e-15


def test_round150_l1112_full_2d4star_schwinger_bessel_and_tvor_hcurl_homogenization_closure() -> None:
    res = verify_round150_full()
    assert res["all_passed"] is True

    # Pillar 2 Block A: Pathway B exact infinite-volume 2D_4^* integrals
    p2 = res["pillar2"]
    assert p2["passed"] is True
    ba = p2["block_a_pathway_b"]
    assert ba["ok"] is True
    assert ba["overlap_rel"]["36"] < 1.0e-7
    assert ba["i1_cut_diff"] < 1.0e-11
    assert abs(ba["i1_inf"] - 0.195487412109142) < 1.0e-11
    assert abs(ba["i1_m025"] - 0.183112333094098) < 1.0e-12
    assert abs(ba["j_m025"] - 0.006221359091868) < 1.0e-10
    assert ba["max_lap_res"] < 1.0e-7
    assert ba["n_orbits_256"] == 274
    assert abs(ba["j_sun0"] - 0.007692533586) < 1.0e-8
    assert abs(ba["j_deriv2"] - 0.006755576084) < 1.0e-8
    assert abs(ba["x_eq_1l_inf"] - 1.373582941056) < 1.0e-10
    assert abs(ba["x_eq_2l_gold"] - 1.373573138075) < 1.0e-10

    # Pillar 2 Block B: Pathway A T=12 p=1..8 & Nedelec N1_1/N1_2/N2_2
    bb = p2["block_b_pathway_a_pref"]
    assert bb["ok"] is True
    assert bb["monotone_u2"] is True
    assert bb["monotone_um"] is True
    assert bb["max_iso_err"] < 1.0e-12
    assert bb["n22_ndof"] == 150
    assert bb["n22_rank"] == 108
    assert -0.045 < bb["shift_p4_p8_u2"] < -0.042

    # Pillar 2 Block C: Bey 1-to-8 uniform h-refinement L=0..3 with exact analytic u_rms
    bc = p2["block_c_pathway_a_href"]
    assert bc["ok"] is True
    assert bc["levels"]["0"]["raw_u2_err"] < 1.0e-12
    assert bc["levels"]["1"]["raw_u2_err"] < 1.0e-12
    assert bc["levels"]["2"]["raw_u2_err"] < 1.0e-12
    assert bc["levels"]["3"]["raw_u2_err"] < 1.0e-6
    assert bc["max_u2_err"] < 1.0e-6
    assert bc["eps_gauge_diff_l2"] < 1.0e-8
    u2_lo, u2_hi = bc["sc_u2_sandwich"]
    um_lo, um_hi = bc["sc_umag_sandwich"]
    assert 0.35 < u2_lo < bc["sc_u2_mid"] < u2_hi < 0.65
    assert 0.72 < um_lo < bc["sc_umag_mid"] < um_hi < 0.90

    # Pillar 3: Sharp no-go milestones NG-IV.202a/b & read-only provenance audit
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng202a_passed"] is True
    assert p3["ng202a_p4_p8_drop_pct"] > 4.0
    assert p3["ng202a_ym_drop_frac"] > 0.20
    prov = p3["provenance"]
    assert prov["r50_mid_formula_ok"] is True
    assert prov["r100_hi_formula_ok"] is True
    assert prov["r62_u2_matches_r50_mid_rel"] < 2.0e-7
    assert prov["mislabel_shift_rel"] > 0.01
    assert p3["ng202b_passed"] is True
    assert p3["rel_err_n8"] > p3["rel_err_n12"] > p3["rel_err_n16"] > 1.0e-2

    # Pillar 4 (quarantined in L5.2.24b_EFT clause 12): DC-05 diff & naive sqrt(sg*sc) falsification
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT"
    assert p4["clause"] == 12
    diffs = p4["dc05_diffs"]
    assert abs(diffs["i1_inf"]) < 1.0e-10
    assert abs(diffs["i1_m025"]) < 1.0e-13
    assert abs(diffs["j_m025"]) < 1.0e-9
    assert abs(diffs["j_sun0_rel_fix"] - 1.170e-4) < 5.0e-6
    assert abs(diffs["j_deriv2_rel"]) < 2.0e-6
    assert abs(diffs["x_eq_2l_gold"]) < 1.0e-10
    ym_u2 = p4["readouts"]["naive_ym_u2_mid"]
    assert abs(ym_u2["aem0_err_pct"]) > 10.0
    assert ym_u2["as_mz"] > 0.25
    assert abs(ym_u2["mw_pull"]) > 7.0
    assert ym_u2["f_ew_2l_gev"] > 1.0e6
