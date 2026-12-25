"""Tests for Round 63 Campaign Z5: Variational 4D Simplicial Cartan-Regge Horizon
Evolution, Two-Way Harrison Einstein-Maxwell (`T_Vor` DEC + 48-Simplex ECR),
Multi-Wavevector 3D TT GW, & Diffeo-Invariant Coupled `S_ECR[e(l^2), h]` MC
(`L4.3.18` `CERTIFIED_BU`, `L4.3.0b_EFT` `[DEFERRED_UNSOLVED_MATH]`, & Graduated
`L4.3.9_OPEN_4D_CONVERGENCE` `CONDITIONAL_EFT`).
"""
from __future__ import annotations

import pytest

from pft5.dag_round63_variational_4d_simplicial_cartan_regge_horizon_harrison_electrovacuum_and_diffeo_mc import (
    run_round63_fast_smoke,
    run_round63_variational_4d_simplicial_cartan_regge_closures,
)


def test_round63_fast_algebraic_and_lean4_smoke() -> None:
    """Fast unmarked algebraic, Harrison FD, inside-horizon causal, & Lean 4 §45 smoke test (< 0.5s)."""
    out = run_round63_fast_smoke()
    assert out["passed_all_assertions"] is True
    assert out["lean_decl_present"] is True
    assert out["lean_zero_sorry"] is True
    assert out["lean_axioms_print_count"] >= 47
    assert out["harrison_em_res"] < 1e-6
    assert out["harrison_p_res"] < 1e-6
    assert out["harrison_lam_res"] < 1e-6
    assert out["inside_horizon_n_lor"] == 48
    assert out["inside_horizon_flips_3"] == 0
    assert out["inside_horizon_flips_2"] == 0


@pytest.mark.slow
def test_l4318_and_l439_variational_4d_simplicial_cartan_regge_closures() -> None:
    """Full 4-pillar pure-BU verification closing Panel A [A5]-[A8] & graduating Campaign Z5."""
    res = run_round63_variational_4d_simplicial_cartan_regge_closures()
    assert res["passed_all_assertions"] is True

    # Lean 4 §45 arithmetic/combinatorial witness check
    lean = res["lean"]
    assert lean["lean_decl_present"] is True
    assert lean["lean_zero_sorry"] is True
    assert lean["lean_axioms_print_count"] >= 47

    # Pillar 1 ([A8]): Variational 4D simplicial delta S_ECR/delta P = 0 Gowdy + 2 generic 3D TT GW wavevectors
    p1 = res["pillar1_variational_gowdy_and_3d_tt_gw"]
    assert p1["passed"] is True
    assert p1["palatini_max_grad"] < 1e-11
    assert p1["gowdy_schlafli_150_vs_390_diff"] < 1e-7
    assert p1["max_el_gowdy"] < 1e-7
    assert 1.80 <= p1["p_gowdy_p"] <= 2.15
    assert 1.85 <= p1["p_gowdy_lam"] <= 2.15
    assert p1["nogo_lin_lam_err"] > 0.05
    assert abs(p1["p_nogo_lin"]) < 0.05
    for kkey in ("gw3d_k_2_1_0", "gw3d_k_2_m1_3"):
        kd = p1[kkey]
        assert 1.90 <= kd["p_l2"] <= 2.15
        assert 1.85 <= kd["p_div"] <= 2.15
        assert kd["trace_max"] < 1e-13

    # Pillar 2 ([A7], NG-IV.118a): Mass-free horizon-crossing delta S_ECR/delta (r, E) = (0, 0)
    p2 = res["pillar2_variational_horizon_crossing_ecr"]
    assert p2["passed"] is True
    assert p2["r_in_check"] < 1.80
    assert p2["inside_schlafli_150_vs_390_diff"] < 1e-7
    assert p2["future_jacobian_cond"] < 5.0
    assert p2["min_r_init_strictly_outside_horizon"] > 2.02
    assert all(rv < 1.75 for rv in p2["r_end_inner_inside_horizon"])
    assert all(acc < -0.25 for acc in p2["r_ddot_inside_horizon_nogo118a"])
    assert p2["max_el_horizon"] < 1e-7
    assert 1.85 <= p2["p_r"] <= 2.15
    assert 1.85 <= p2["p_e"] <= 2.15
    assert 1.85 <= p2["p_det"] <= 2.15
    assert 1.85 <= p2["p_k"] <= 2.15
    assert p2["tvor48_inside_n_lor"] == 48
    assert p2["tvor48_inside_flips_3"] == 0
    assert p2["tvor48_inside_flips_2"] == 0

    # Pillar 3 ([A5], NG-IV.118c): Diffeo-invariant coupled S_ECR[e(l^2), h] 4D SO(4) MC
    p3 = res["pillar3_diffeo_invariant_coupled_ecr_mc"]
    assert p3["passed"] is True
    assert p3["k_fol_background_spring"] == 0.0
    assert p3["step_l_matched"] == p3["vols_mc"][2]["step_l"] == p3["nogo118c_bare_ghp_mc"]["step_l"]
    assert p3["step_h_fixed"] == p3["vols_mc"][2]["step_h"] == p3["mc_v2_beta32"]["step_h"]
    assert p3["intensive_r2_spread_v1_v2_v4"] < 1.15
    for nv in (1, 2, 4):
        gc = p3["gauge_checks"][nv]
        assert gc["diffeo_4v_err"] < 1e-13
        assert gc["r53_foliation_breaking"] > 0.05
        assert gc["curved_intrinsic_r2"] > 100.0
        assert gc["so4_6s_gauge_err"] < 1e-12
        vm = p3["vols_mc"][nv]
        assert vm["n_sweeps_burn_per_dof"] >= 12
        assert vm["local_delta_s_err"] < 1e-11
        assert 0.90 <= vm["vtot_ratio"] <= 1.15
        assert vm["vtot_ratio_se"] > 0.0
        assert vm["r2_per_v"] < 120.0 and vm["r2_per_v_se"] > 0.0
        assert abs(vm["cold_r2_per_v"] - vm["warm_r2_per_v"]) / vm["r2_per_v"] < 0.15
        assert abs(vm["r2_half1"] - vm["r2_half2"]) / vm["r2_per_v"] < 0.15
        assert vm["tors_norm_se"] > 0.0
        assert vm["min_v_rel"] > 0.50
    b32 = p3["mc_v2_beta32"]
    assert abs(b32["cold_r2_per_v"] - b32["warm_r2_per_v"]) / b32["r2_per_v"] < 0.18
    assert abs(b32["r2_half1"] - b32["r2_half2"]) / b32["r2_per_v"] < 0.18
    assert 0.45 <= p3["curv_rms_ratio_beta32_vs_8"] <= 0.56
    assert p3["tors_ratio_beta32_vs_8"] < 0.75
    assert p3["nogo118c_r2_explosion_ratio"] > 50.0
    assert p3["nogo118c_bare_ghp_mc"]["act_per_v"] < -100.0
    assert p3["nogo118c_bare_ghp_mc"]["min_v_rel"] < 0.10

    # Pillar 4 ([A6], NG-IV.118b): SymPy Harrison two-way T_Vor DEC Maxwell + 48-simplex ECR & multi-dir luminal
    p4 = res["pillar4_harrison_twoway_dec_ecr_and_luminal"]
    assert p4["passed"] is True
    assert p4["sym_harrison_4eq_ok"] is True
    assert abs(p4["tvor_star1_dy2_sum"] - 64.0) < 1e-12
    assert 1.95 <= p4["p_a_dec"] <= 2.05
    assert 1.95 <= p4["p_p_48"] <= 2.05
    assert 1.95 <= p4["p_lam_48"] <= 2.05
    assert p4["nogo118b_no_g2em_ratio"] > 100.0
    assert p4["nogo118b_no_em2g_p_ratio"] > 100.0
    assert p4["nogo118b_no_em2g_lam_ratio"] > 100.0
    for dname in ("100", "110", "111"):
        ld = p4["multidir_luminal"][dname]
        assert 1.95 <= ld["p_lum"] <= 2.05
        assert 0.0 < ld["min_diff"] < 1e-4
