"""Round 160 (F-13a-1) pytest suite for L5.2.37 / L5.2.37a_NOGO & L5.2.24b_EFT cl. 21."""
from __future__ import annotations

import math

import pytest

from pft5.dag_round160_f13a1_su4_bse_faddeev_chimera_baryon_closure import (
    verify_round160_fast_smoke,
    verify_round160_full,
)

pytestmark = pytest.mark.slow


def test_round160_fast_smoke_guard0_lean4_and_pillar1() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §142 (#150), and 7/7 exact SymPy proofs."""
    res = verify_round160_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 10
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec142"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 150
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_passed"] == 7 and p1["n_total"] == 7
    ce = p1["color_exchange"]
    assert math.isclose(ce["c12"], 1.0, abs_tol=1.0e-14)
    assert math.isclose(ce["c21"], 1.0, abs_tol=1.0e-14)
    assert math.isclose(ce["c22"], -1.0, abs_tol=1.0e-14)
    assert ce["c11"] == 0.0


def test_round160_l5237_full_su4_bse_faddeev_chimera_baryon_closure() -> None:
    """Verify full F-13a-1 closure: pure-BU Pillars 1-3 (L5.2.37/a_NOGO) and quarantined Pillar 4 (cl. 21)."""
    res = verify_round160_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    mt24 = p2["block_a_mt_dse_3grid"]["24"]
    assert abs(mt24["lam_ps4_0"] - 1.0) < 1.0e-12
    assert abs(mt24["lam_ps6_0"] - 1.0) < 1.0e-12
    assert mt24["min_d_neg4"] > 2.0 and mt24["min_d_neg6"] > 5.0
    assert mt24["M6_over_M4"] > 1.20 and mt24["f6_over_f4"] > 1.30
    assert p2["block_a_drift_m4"] < 1.0e-6 and p2["block_a_drift_f64"] < 1.0e-5

    mt_bse = p2["block_b_mt_bse"]
    assert mt_bse["PS4_mass"] == 0.0
    assert abs(mt_bse["D6_lam0"] - 1.0 / 3.0) < 1.0e-12
    assert 0.56 < mt_bse["Qchi_lam0"] < 0.58
    assert mt_bse["Qchi_mass"] < mt_bse["D6_mass"]
    assert mt_bse["V6_mass"] > mt_bse["V4_mass"]
    assert mt_bse["D10s_bound"] is False and mt_bse["D10s_ray0"] < -0.19

    ci = p2["block_c_ci_base"]
    assert abs(ci["lam_ps4_0"] - 1.0) < 1.0e-12
    assert abs(ci["lam_d6_0"] - 1.0 / 3.0) < 1.0e-12
    assert 1.60 < ci["fv2_over_f2"] < 1.75
    assert 5.8 < ci["g_rho4"] < 6.4
    assert ci["M_32F"] > ci["M_5F"] > ci["M_10F"] > 0.0
    assert p2["block_c_ci_drift_m5"] < 1.0e-12 and p2["block_c_ci_drift_m10"] < 1.0e-12

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng212a_passed"] is True and p3["ng212b_passed"] is True
    assert p3["rav_bare_rl_vs_f07_pct"] < -20.0
    assert p3["ci_band_spread_zb_pct"] > 50.0
    assert p3["f13_exascale_preserved"] is True

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT" and p4["clause"] == 21
    assert p4["f07_gates_ok"] is True
    assert abs(p4["fv2_ci_vs_f07_pct"]) < 4.0
    assert p4["above_dc04_floor"] is True and p4["yt_achievable"] is True


def test_round160_su4_tumbling_cross_kernel_agreement_and_faddeev_hierarchy() -> None:
    """Spot-check R152 sextet tumbling window, MT-vs-CI cross-kernel consistency, and 5_F/10_F/3/2+ hierarchy."""
    res = verify_round160_full()
    p2 = res["pillar2"]
    tumb = p2["block_a_r152_tumbling"]
    assert tumb["alpha0_050_sig4"] < 1.0e-15
    assert tumb["alpha0_050_sig6"] > 0.003
    assert tumb["alpha0_095_sig6"] > 2.5 * tumb["alpha0_095_sig4"]

    xk = p2["cross_kernel_mt_vs_ci_pct"]
    assert xk["mV4_over_F4"] < 10.0
    assert xk["mD6_over_mV4"] < 10.0
    assert xk["mQchi_over_mV4"] < 10.0
    assert xk["f6_over_f4"] < 10.0

    ci = p2["block_c_ci_base"]
    assert 0.85 < ci["M_10F_over_M_5F"] < 0.93
    assert 1.25 < ci["M_32F_over_M_10F"] < 1.40
    assert 0.35 < ci["z_b_over_F4_3"] < 0.50

    sinv = p2["block_c_scale_invariance_2x"]
    assert sinv["max_rel_err"] < 1.0e-12
    assert sinv["z_b_over_F4_3_rel_err"] < 1.0e-12
    assert sinv["M_5F_over_F4_rel_err"] < 1.0e-12
    assert sinv["fv2_over_f2_rel_err"] < 1.0e-12
