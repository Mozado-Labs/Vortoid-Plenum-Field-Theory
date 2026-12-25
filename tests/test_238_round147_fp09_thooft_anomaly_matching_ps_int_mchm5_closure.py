"""VPFT Round 147 (`FP-09` / `L5.2.34` & `L5.2.34a_NOGO`, Core Lean 4 §129) test suite.

Covers strict C-01 dual-track AST quarantine (pure-BU Pillars 1-3, quarantined Pillar 4 in
L5.2.24b_EFT clause 11), 7 zero-residual SymPy proofs, explicit Hermitian matrix-generator
cubic/mixed anomaly traces across all 5 Weyl Hilbert spaces (141, 81, 78, 75, 45), explicit
10-gen so(5) vs. 8-gen su(3) d_abc audit, 3-grid 2D Simpson 4D AVV triangle quadrature and
Appelquist-Carazzone decoupling, NG-IV.199a/b no-go milestones, quarantined PrimEx-II / LEP /
PDG bounds, and Core Lean 4 §129.
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round147_fp09_thooft_anomaly_matching_ps_int_mchm5_closure import (
    verify_fp09_fast_smoke,
    verify_fp09_full,
)

pytestmark = pytest.mark.slow


def test_round147_fp09_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_fp09_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] >= 11
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["pillar4_literal_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    lean = res["lean4_sec129"]
    assert lean["passed"] is True
    assert lean["sec129_header_present"] is True
    assert lean["decl_present"] is True
    assert lean["print_axioms_present"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_sorry_raw_sec129"] is True
    assert lean["zero_mathlib"] is True
    assert lean["zero_classical_choice"] is True
    assert lean["n_print_axioms"] >= 137

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert all(p1["details"].values())


def test_round147_l5234_fp09_full_thooft_anomaly_matching_closure() -> None:
    res = verify_fp09_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["matrix_ok"] is True
    assert p2["scale_dims"] == {
        "UV_PS_BRANCHED": 141,
        "INT_ABOVE_MR": 81,
        "INT_BELOW_MR": 78,
        "MCHM5": 75,
        "SM": 45,
    }
    assert p2["scale_i_l"] == {
        "UV_PS_BRANCHED": 30,
        "INT_ABOVE_MR": 28,
        "INT_BELOW_MR": 28,
        "MCHM5": 24,
        "SM": 12,
    }
    assert p2["max_gauge_err"] < 1.0e-13
    assert p2["global_match_err"] < 1.0e-13
    assert p2["witten_all_even"] is True
    assert math.isclose(p2["global_table"]["UV_PS_BRANCHED"]["B_22"], 1.5, abs_tol=1.0e-13)
    assert math.isclose(p2["global_table"]["UV_PS_BRANCHED"]["L_22"], 1.5, abs_tol=1.0e-13)
    assert math.isclose(p2["global_table"]["UV_PS_BRANCHED"]["FL_3"], 8.0, abs_tol=1.0e-13)
    assert math.isclose(p2["global_table"]["UV_PS_BRANCHED"]["FR_3"], -8.0, abs_tol=1.0e-13)
    assert math.isclose(p2["global_table"]["SM"]["UR_3"], -3.0, abs_tol=1.0e-13)
    assert math.isclose(p2["global_table"]["SM"]["DR_3"], -3.0, abs_tol=1.0e-13)
    assert math.isclose(p2["global_table"]["SM"]["ER_3"], -1.0, abs_tol=1.0e-13)

    assert p2["lie_ok"] is True
    assert p2["so5_max_d"] < 1.0e-15
    assert math.isclose(p2["d_su3_sq"], 40.0 / 3.0, rel_tol=1.0e-13)

    assert p2["avv_ok"] is True
    assert 3.9 < p2["p_avv_quad"] < 4.1
    assert p2["avv_quad_err"] < 1.0e-10
    assert 1.95 < p2["p_decouple"] < 2.05
    assert p2["dec_coeff_err"] < 1.0e-3

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng199a_passed"] is True
    assert p3["ng199b_passed"] is True
    assert math.isclose(p3["ng199a_bl3_no_nur"], -3.0, abs_tol=1.0e-13)
    assert p3["ng199a_df_no_nur"] == 13
    assert p3["ng199a_unpaired_22y"] == 0.5
    assert p3["ng199a_chiral5_333"] == 5.0
    assert math.isclose(p3["ng199a_chiral5_33y"], 10.0 / 3.0, abs_tol=1.0e-13)
    assert p3["ng199a_even_nc_odd"] is True
    assert p3["ng199b_min_nf3_gap"] == 3
    assert all(dev > 0.55 for dev in p3["ng199b_wrong_nc_devs"].values())
    assert p3["ng199b_so5_zero_wzw"] is True

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT"
    assert p4["clause"] == 11
    assert abs(p4["pull_primex2"]) < 1.0
    assert abs(p4["pull_nc1"]) > 50.0
    assert abs(p4["pull_nc4"]) > 45.0
    assert abs(p4["pull_lep_ng3"]) < 2.5
    assert abs(p4["pull_lep_ng2"]) > 100.0
    assert abs(p4["pull_lep_ng4"]) > 100.0
    assert math.isclose(p4["r_had_5f"], 11.0 / 3.0, rel_tol=1.0e-12)
    assert abs(p4["pull_r_had"]) < 0.5
