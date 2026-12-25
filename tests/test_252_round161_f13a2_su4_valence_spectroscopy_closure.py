"""Round 161 (F-13a-2) pytest suite for L5.2.38 / L5.2.38a_NOGO & L5.2.24b_EFT cl. 22."""
from __future__ import annotations

import math

import pytest

from pft5.dag_round161_f13a2_su4_valence_spectroscopy_closure import (
    verify_round161_fast_smoke,
    verify_round161_full,
)

pytestmark = pytest.mark.slow


def test_round161_fast_smoke_guard0_lean4_and_pillar1() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §143 (#151), and 7/7 exact SymPy proofs."""
    res = verify_round161_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 7
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec143"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 151
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_passed"] == 7 and p1["n_total"] == 7
    assert math.isclose(p1["w_doubler_min_2d4star"], 4.0, abs_tol=1.0e-14)
    assert math.isclose(p1["w_doubler_max_trim_2d4star"], 16.0 / 3.0, abs_tol=1.0e-14)
    assert p1["free_traces"] == {"B5_12": 4, "B10_32": 8}


def test_round161_l5238_full_su4_valence_spectroscopy_and_shamir_closure() -> None:
    """Verify full F-13a-2 closure: pure-BU Pillars 1-3 (L5.2.38/a_NOGO) and quarantined Pillar 4 (cl. 22)."""
    res = verify_round161_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["n_bu_gates_passed"] == 12 and p2["n_bu_gates_total"] == 12
    assert p2["cpu_selftest"]["ortho6_err"] < 1.0e-14
    assert p2["cpu_selftest"]["hom6_err"] < 1.0e-14

    ba = p2["block_a_summary"]
    assert abs(ba["sigma6_over_sigma4_16"] - 4.0 / 3.0) < 0.005
    assert ba["sigma4_fv_drift_12_vs_16"] < 0.04
    assert ba["poly4_abs_16"] < 0.01

    bb = p2["block_b_summary"]
    assert 1.05 < bb["M_V6_over_M_V4_16"] < 1.12
    assert 1.30 < bb["f6_over_f4_16"] < 1.40
    assert bb["R_AV6_16"] > bb["R_AV4_16"] > 1.60

    bc = p2["block_c_summary"]
    assert 1.75 < bc["M_5F_over_mV4_16"] < 2.00
    assert 1.70 < bc["M_10F_over_mV4_16"] < 1.95
    assert bc["M_32F_over_mV4_16"] > bc["M_5F_over_mV4_16"]
    assert 0.94 < bc["M_10F_over_M_5F_16"] < 1.01
    assert bc["z_b_over_F4_3_bare_16"] > 2.0

    bd = p2["block_d_summary"]
    assert bd["m_res_8"][2] < bd["m_res_8"][1] < bd["m_res_8"][0]
    assert bd["m_res_8_suppression_4_to_12"] > 900.0
    assert bd["m_res_12"][2] < bd["m_res_12"][1] < bd["m_res_12"][0]
    assert bd["m_res_12_suppression_vs_wilson_mcrit"] > 900.0
    assert bd["wilson16_vs_shamir12_M10_over_M5_pct"] < 1.0

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng213a_passed"] is True and p3["ng213b_passed"] is True
    assert p3["ng213a_unproj_parity_shift_12_pct"] > 15.0
    assert p3["f13_exascale_preserved"] is True

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT" and p4["clause"] == 22
    assert p4["f07_gates_ok"] is True
    assert abs(p4["vs_r160_pct"]["f6_over_f4_vs_MT"]) < 0.5
    assert p4["above_dc04_floor"] is True and p4["above_hllhc_single_reach"] is True


def test_round161_shamir_sextet_casimir_and_provenance_integrity() -> None:
    """Spot-check 5D Shamir sextet m_res Casimir scaling, hyperfine hierarchy, and Drive/SHA-256 provenance."""
    res = verify_round161_full()
    p2 = res["pillar2"]
    bd = p2["block_d_summary"]
    assert 1.25 < bd["shamir_12_Ls8_m_res_6_over_4"] < 1.45
    assert bd["shamir_12_Ls8_hyperfine_6"] > bd["shamir_12_Ls8_hyperfine_4"]
    assert bd["shamir_12_Ls8_M_32F_over_mV4"] > bd["shamir_12_Ls8_M_5F_over_mV4"] > bd["shamir_12_Ls8_M_10F_over_mV4"]

    dp = p2["drive_provenance"]
    assert dp["job_folder_id"] == "1JpnygnZUkMzVDCoZQTduHogskIH1MfUt"
    assert dp["checkpoint_npz_file_id"] == "1nXH9ZrIxIYrwrTXODf-GL1NekRuTur0H"
    assert dp["summary_json_file_id"] == "1Qru5pZkEs1f0P7nYPKK42yuh0szxynCn"
    assert p2["checkpoint_sha256"] == "da63f59333cd58c86cd76113dcb961017e58bba013d79063eda2399f4c14f80c"
