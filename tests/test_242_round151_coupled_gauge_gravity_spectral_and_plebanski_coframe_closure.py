"""Pytest suite for Round 151 (L1.1.13 / L1.1.13a_NOGO, Pathway C):
Coupled Gauge-Gravity Seeley-DeWitt Spectral Ratio on Infinite-Volume 2D_4^*,
4D Cochain Witten Supertrace Annihilation, Asymptotic-Freedom Ghost-Sign No-Go,
Classical D=4 Weyl Decoupling & Exact eta_c Cancellation, and Plebanski-Tamm-Gordon
Curved Acoustic-Metric T_Vor Homogenization.
"""
from __future__ import annotations

import pytest

from pft5.dag_round151_coupled_gauge_gravity_spectral_and_plebanski_coframe_closure import (
    verify_round151_fast_smoke,
    verify_round151_full,
)

pytestmark = pytest.mark.slow


def test_round151_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_round151_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 28
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec133"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 141
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert abs(p1["b0_su4"] - 32.0 / 3.0) < 1.0e-15
    assert abs(p1["b0_su2"] - 10.0 / 3.0) < 1.0e-15
    assert abs(p1["b0_su4_dressed"] - 9.5) < 1.0e-15
    assert abs(p1["b0_su2l_dressed"] - 2.5) < 1.0e-15
    assert abs(p1["b0_su2r_dressed"] - 17.0 / 6.0) < 1.0e-15
    assert p1["c_ind_12_ps"] == -36


def test_round151_l1113_full_coupled_gauge_gravity_spectral_and_plebanski_coframe_closure() -> None:
    res = verify_round151_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True

    # Block A: Exact infinite-volume 2D_4^* a_1 vs a_2 matched & mixed cutoff ratios
    ba = p2["block_a_2d4star_a1_a2"]
    assert ba["ok"] is True
    assert abs(ba["i1_inf"] - 0.195487412109) < 1.0e-11
    assert ba["i1_tail_diff_36_52"] < 5.0e-12
    assert abs(ba["lam_a1_dk"] - 5.556089881073) < 1.0e-10
    assert abs(ba["clog_36"] - 5.710345923210) < 1.0e-8
    assert ba["clog_diff_28_36"] < 5.0e-8
    assert abs(ba["lam_a2_msbar_dk"] - 17.377442578104) < 1.0e-7
    assert abs(ba["lam_a2_pt_dk"] - 23.191383157512) < 1.0e-7
    assert abs(ba["lam_a2_mom_dk"] - 28.650559208890) < 1.0e-7
    assert abs(ba["ratio_msbar_mixed"] - 3.127638852154) < 1.0e-7
    assert abs(ba["ratio_pt_matched"] - 4.174047514335) < 1.0e-7
    assert abs(ba["ratio_mom_matched"] - 5.156604702615) < 1.0e-7
    assert abs(ba["i4_m1"] - 0.027547880628) < 1.0e-10
    assert ba["mu2_diffs"]["1e-02"] > ba["mu2_diffs"]["1e-03"] > ba["mu2_diffs"]["1e-04"]

    # Block B: Full bianisotropic Plebanski-Tamm-Gordon T_Vor 4-tier sandwich
    bb = p2["block_b_plebanski_tvor"]
    assert bb["ok"] is True
    assert bb["polar_bfs_conflicts"] == 0
    assert bb["polar_continuous_faces"] == 24
    assert abs(bb["mean_u2_t12"] - 1.0) < 1.0e-12
    assert abs(bb["ma_gold"] - 0.100884545541) < 1.0e-10
    assert bb["max_beta2"] < 0.035
    assert bb["tilted_1d_check"]["max_eig_err"] < 2.0e-3
    assert abs(bb["z_core_horn_2l"] - 0.785347057) < 1.0e-8
    assert abs(bb["a_uv_zcore_horn"] - 24.007000407) < 1.0e-6
    assert abs(bb["t12_base"]["8"] - 0.773890566) < 1.0e-8
    assert abs(bb["t12_dual"]["8"] - 0.780471556) < 1.0e-7
    assert abs(bb["t12_h0"]["8"] - 0.782065132) < 1.0e-8
    assert abs(bb["t12_dual"]["4"] - 0.812166748) < 1.0e-7
    assert bb["t12_base"]["8"] <= bb["t12_dual"]["8"] <= bb["t12_h0"]["8"]
    assert abs(bb["pure_pleb_t12_p8"]["dual_spd"] - 1.003436123) < 1.0e-7
    assert abs(bb["pure_pleb_t12_p8"]["h0_upper"] - 1.006900159) < 1.0e-8
    assert bb["t12_iso_max"] < 1.0e-13
    assert bb["t12_gme_max"] < 1.0e-13
    assert bb["t12_direct_f_max"] < 1.0e-12
    assert bb["gap_contraction_dual_p8"] > 2.3
    assert abs(bb["t12_gl10_shift_dual_pct"] - bb["t12_p8_shift_dual_pct"]) < 0.01

    bl = bb["bey_levels"]
    for lv in ("0", "1", "2"):
        assert bl[lv]["raw_u2_err"] < 1.0e-12
        assert bl[lv]["base"] <= bl[lv]["primal_n11"] + 1.0e-12 <= bl[lv]["dual_spd"] + 2.0e-12 <= bl[lv]["h0_upper"] + 3.0e-12
    assert abs(bl["0"]["base"] - 1.0) < 1.0e-12
    assert abs(bl["2"]["base"] - 0.792333916) < 1.0e-8
    assert abs(bl["2"]["primal_n11"] - 0.795564713) < 1.0e-7
    assert abs(bl["2"]["dual_spd"] - 0.799366973) < 1.0e-7
    assert abs(bl["2"]["h0_upper"] - 0.800799381) < 1.0e-8
    assert abs(bl["2"]["a_uv_mid"] - 24.377455) < 1.0e-4
    assert bl["2"]["pure_primal_n11"] > 1.0
    assert bl["2"]["pure_dual_spd"] > 1.0
    assert bl["0"]["h0_iso"] > bl["1"]["h0_iso"] > bl["2"]["h0_iso"]

    # Block C: 4D T_Vor x Z_2 104-cochain supertrace & bidirectional 2L (x_eq, a_UV) fixed point
    bc = p2["block_c_supertrace_and_fp"]
    assert bc["ok"] is True
    st = bc["supertrace_4d"]
    assert st["dims"] == [2, 16, 38, 36, 12]
    assert st["euler"] == 0
    assert st["nilpot"] < 1.0e-14
    assert max(abs(v) for v in st["str_vals"].values()) < 1.0e-13
    assert abs(bc["x_eq_fp"] - 1.373573030074) < 1.0e-9
    assert abs(bc["a_uv_fp_l2_pleb_mid"] - 24.377455306) < 1.0e-4
    assert bc["rho_pleb"] < 1.0e-8
    assert bc["rho_zcore"] < 1.0e-6

    # Pillar 3: Sharp no-go milestones NG-IV.203a & NG-IV.203b
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng203a_passed"] is True
    assert p3["ng203a_cc_shortfall_x"] > 38.0
    assert p3["ng203a_cc_jdoubled_shortfall_x"] > 19.0
    assert p3["ng203b_passed"] is True
    assert p3["ng203b_pure_pleb_dual_t12_p8"] > 1.0
    assert p3["ng203b_pure_pleb_bey_l2_primal"] > 1.0
    assert p3["ng203b_pure_pleb_bey_l2_dual"] > 1.0

    # Pillar 4 (quarantined in L5.2.24b_EFT clause 13)
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT"
    assert p4["clause"] == 13
    assert p4["shamir_ls12_vp_bound"] < 0.30
    assert p4["readouts"]["pure_plebanski_dual_p8"]["aem0_err_pct"] > 10.0
    assert p4["readouts"]["z_core_belt3d_2l"]["aem0_err_pct"] < -10.0
