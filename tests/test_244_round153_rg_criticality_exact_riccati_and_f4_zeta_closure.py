"""Pytest suite for Round 153 (L5.2.36 / L5.2.36a_NOGO, Pathway E):
Exact F_4 (2D_4^*) Unimodular Self-Duality, Hurwitz-Jacobi Epstein Zeta & Discrete
Spectral Zeta (-zeta'_{W_F4}(0) & gamma_E-Free s -> 2^- Pole Subtraction), Closed-Form
2L/3L PGJ SU(4)_c Riccati First Integrals, 1L/3L Gauge-Splitting Quasi-Invariants,
CBZ/KSZ Fixed-Point Audit, and First-Principles Luo-Wang-Xiao 2-Loop A_1/E_g Higgs
Stability Criticality (NG-IV.205a/b).
"""
from __future__ import annotations

import pytest

from pft5.dag_round153_rg_criticality_exact_riccati_and_f4_zeta_closure import (
    verify_round153_fast_smoke,
    verify_round153_full,
)

pytestmark = pytest.mark.slow


def test_round153_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_round153_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 21
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec135"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 143
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert p1["b3_su4_pgj"] == "-580849/432"
    assert p1["lwx_7_all_zero"] is True


def test_round153_l5236_full_rg_criticality_exact_riccati_and_f4_zeta_closure() -> None:
    res = verify_round153_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True

    # Block A: F_4 (2D_4^*) self-duality, Epstein zeta, & discrete spectral zeta
    ba = p2["block_a_f4_zeta"]
    assert ba["ok"] is True
    assert ba["shells_exact_1_12"] is True
    assert ba["shells_first6"] == [24, 24, 96, 24, 144, 96]
    assert ba["max_sd_err"] < 1.0e-30
    assert ba["max_jacobi_err"] < 1.0e-30
    assert ba["max_xi_fe_err"] < 1.0e-30
    assert abs(ba["c_kron_f4"] - 3.492144972723) < 1.0e-10
    assert abs(ba["zp0_f4"] + 2.090062839415) < 1.0e-10
    assert abs(ba["det_epstein_f4"] - 8.085423231607) < 1.0e-10
    assert abs(ba["det_lap_unit_t4_f4"] - 0.204806163019) < 1.0e-10
    assert abs(ba["log_det_2d4star_t36"] - 1.700608336498) < 1.0e-10
    assert ba["log_det_diff_28_36"] < 1.0e-12
    assert abs(ba["zeta_w_s2_exact"] - 6.710345923210) < 1.0e-8
    assert abs(ba["lam_a2_mom_dk"] - 28.650559208890) < 1.0e-7

    # Block B: Exact 2L & 3L PGJ SU(4)_c Riccati first integrals vs 3-grid RK4
    bb = p2["block_b_riccati"]
    assert bb["ok"] is True
    assert abs(bb["k_ricc"] - 1.141429892576) < 1.0e-10
    assert abs(bb["dt_2l_exact"] - 0.310670304725) < 1.0e-10
    assert bb["dt_2l_auv_spread"] < 1.0e-14
    for pt in bb["points"].values():
        assert pt["t2_err_256"] < 1.0e-10
        assert pt["t3_err_256"] < 1.0e-10
        assert pt["p_rk4_2l"] > 3.95
        assert pt["p_rk4_3l"] > 3.95
        assert pt["dt3_da_uv"] > 0.355

    # Block C: Dimensionless 2-loop A_1/E_g turnaround & CBZ/KSZ fixed-point audit
    bc = p2["block_c_turnaround_and_fp"]
    assert bc["ok"] is True
    assert bc["p_rk4_lam"] > 3.95
    assert bc["dimless_run_256"]["blam_mid_plus"] < 0.0
    assert bc["dimless_run_256"]["blam_int_end"] > 0.0
    assert bc["dimless_run_256"]["lift_over_sm"] > 0.008
    assert bc["ps_cbz_count"] == 0
    assert abs(bc["a3_cbz_int"] - 1.856807669) < 1.0e-8

    # Pillar 3: Sharp no-go milestones NG-IV.205a & NG-IV.205b
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng205a_passed"] is True
    assert p3["ng205b_passed"] is True
    assert p3["f4_none_in_dec_band"] is True
    assert p3["riccati_strictly_monotone"] is True
    assert p3["cbz_separation_ratio"] > 13.0
    assert p3["blam_zero_at_mid_bu"] < -1.0e-3
    assert p3["lam_min_from_zero_bu"] < -0.01

    # Pillar 4 (quarantined in L5.2.24b_EFT clause 15)
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT"
    assert p4["clause"] == 15
    assert abs(p4["d12_drift_pct"]) < 0.25
    assert abs(p4["d23_drift_pct"]) < 0.25
    assert p4["kissing_24_as_pull"] > 9.0
    assert p4["lam_mint0_min_abs_as_pull"] > 9.0
    assert p4["mpp_nominal_band"][0] < 24.637825 < p4["mpp_nominal_band"][1]
    assert p4["f_ew_over_m_int_r152"] < 1.0e-3
