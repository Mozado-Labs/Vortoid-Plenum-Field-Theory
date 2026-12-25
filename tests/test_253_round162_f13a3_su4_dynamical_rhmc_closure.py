"""Round 162 (F-13a-3) pytest suite for L5.2.39 / L5.2.39a_NOGO & L5.2.24b_EFT cl. 23."""
from __future__ import annotations

import math

import pytest

from pft5.dag_round162_f13a3_su4_dynamical_rhmc_closure import (
    verify_round162_fast_smoke,
    verify_round162_full,
)

pytestmark = pytest.mark.slow


def test_round162_fast_smoke_guard0_lean4_and_pillar1() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §144 (#152), and 7/7 exact SymPy proofs."""
    res = verify_round162_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 7
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec144"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 152
    assert ln["sec144_banner"] is True
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_passed"] == 7 and p1["n_total"] == 7
    assert math.isclose(p1["b0_quenched"], 44.0 / 3.0, abs_tol=1.0e-14)
    assert math.isclose(p1["b0_dynamical"], 28.0 / 3.0, abs_tol=1.0e-14)
    assert math.isclose(p1["b1_dynamical"], 223.0 / 6.0, abs_tol=1.0e-14)
    assert p1["b1_bz_nf6_5"] < 0.0
    assert p1["n_clover_planes"] == 18
    assert p1["n_cartesian_planes"] == 6 and p1["n_diagonal_planes"] == 12


def test_round162_l5239_full_dynamical_su4_rhmc_and_spectroscopy_closure() -> None:
    """Verify full F-13a-3 closure: pure-BU Pillars 1-3 (L5.2.39/a_NOGO) and quarantined Pillar 4 (cl. 23)."""
    res = verify_round162_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["raw_gpu_status"] == "PASS"
    assert p2["raw_gpu_gates_passed"] == 12 and p2["raw_gpu_gates_total"] == 12
    assert p2["n_bu_gates_passed"] == 12 and p2["n_bu_gates_total"] == 12
    assert p2["cpu_selftest"]["ortho6_err"] < 1.0e-14
    assert p2["cpu_selftest"]["hom6_err"] < 1.0e-14
    assert p2["cpu_selftest"]["hht_p12_rel_err"] < 1.0e-7

    ba = p2["block_a_summary"]
    assert ba["bivector_isotropy_err"] == 0.0
    assert ba["lll_shifts"]["c_sw_+1"] == 0.0
    assert ba["cuda_vs_autograd_gf_err"] < 1.0e-14
    assert ba["gauge_force_rel_err"] < 1.0e-8
    assert ba["fermion_force_rel_err"] < 1.0e-8
    assert ba["omelyan_rev_h_err"] == 0.0
    assert 1.99 < ba["p_order_8_16"] < 2.01
    assert ba["euler_ratio_vs_om8"] > 1.0e5

    bb = p2["block_b_summary"]
    assert bb["delta_ptri_same_beta_870"] > 0.002
    assert bb["beta_dyn"] == 8.45
    assert bb["acc_dyn_12"] > 0.80
    assert abs(bb["sigma6_over_sigma4_dyn_12"] - 4.0 / 3.0) < 0.005
    assert bb["poly4_dyn_12"] < 0.01
    assert bb["chi_top_dyn_12"] > 0.0

    bc = p2["block_c_summary"]
    assert 1.33 < bc["f6_over_f4_dyn_12"] < 1.36
    assert 1.15 < bc["MV6_over_MV4_dyn_12"] < 1.20
    assert 1.50 < bc["R_AV4_dyn_12"] < 1.58
    assert 1.60 < bc["R_AV4_dyn_12_light"] < 1.65
    assert 1.90 < bc["M5F_over_mV4_dyn_12"] < 1.96
    assert 0.98 < bc["M10F_over_M5F_dyn_12"] < 0.995
    assert bc["M32_over_M10F_dyn_12"] > 1.0
    assert abs(bc["unquenching_shifts_12"]["rel_shift_f6_over_f4"]) < 0.005

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng214a_passed"] is True and p3["ng214b_passed"] is True
    assert p3["ng214a_p2_over_p12_error_ratio"] > 1.0e6
    assert p3["ng214b_mP4_over_mV4_dyn_12"] > 0.95
    assert p3["f13_exascale_preserved"] is True

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT" and p4["clause"] == 23
    assert abs(p4["vs_prior_pct"]["f6_over_f4_vs_F13a1_MT"]) < 1.0
    assert abs(p4["vs_prior_pct"]["f6_over_f4_vs_F13a2_16"]) < 1.0
    assert abs(p4["vs_prior_pct"]["RAV4_light_val_vs_F07_16"]) < 1.0
    assert p4["above_dc04_floor"] is True and p4["above_hllhc_single_reach"] is True


def test_round162_sea_screening_unquenching_and_provenance_integrity() -> None:
    """Spot-check sea-fermion screening, 8^4->12^4 FV control, and Drive/SHA-256 provenance."""
    res = verify_round162_full()
    p2 = res["pillar2"]
    bb = p2["block_b_summary"]
    bc = p2["block_c_summary"]
    assert bb["ptri_dyn_samebeta_8"] > bb["ptri_quench_8"]
    assert bc["fv_drift_8_to_12"]["rel_drift_f6_over_f4"] < 0.02
    assert bc["fv_drift_8_to_12"]["rel_drift_M10F_over_M5F"] < 0.015

    dp = p2["drive_provenance"]
    assert dp["job_folder_id"] == "1ehs9GXYon48F-9W05v_PT7MbM-C8SRR5"
    assert dp["checkpoint_npz_file_id"] == "1Z82M3Pxz5UL6OBcZlPOa8pYDGrQk-VKF"
    assert dp["summary_json_file_id"] == "154LAojv33f0amyzf8PqKBe2MpL5tiaSr"
    assert p2["checkpoint_sha256"] == "fbd746561ba0ad737515a8af18b21f48a881a9ba1a1aa130b2adb8308a73e73b"
