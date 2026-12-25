"""Round 53 Pytest Suite — Campaign Z5 (`L4.3.9_OPEN_4D_CONVERGENCE` `CERTIFIED_BU`)."""
from __future__ import annotations

import pytest

from pft5.dag_round53_nonperturbative_4d_simplicial_cartan_regge_evolution_closures import (
    run_round53_fast_smoke,
    verify_l439_nonperturbative_4d_simplicial_cartan_regge_evolution_closures,
)


def test_round53_fast_algebraic_and_lean4_smoke() -> None:
    """Fast unmarked Lemaitre inside-horizon 48-simplex & offline Lean 4 §35 smoke check."""
    res = run_round53_fast_smoke()
    assert res["passed_all_assertions"] is True
    assert res["lean_decl_present"] is True
    assert res["lean_zero_sorry"] is True
    assert res["lean_axioms_print_count"] >= 37
    assert res["sym_lemaitre_ok"] is True
    assert res["inside_horizon_n_lor"] == 48
    assert res["inside_horizon_flips_3"] == 0
    assert res["inside_horizon_flips_2"] == 0


@pytest.mark.slow
def test_l439_nonperturbative_4d_simplicial_cartan_regge_evolution_closures() -> None:
    """Full 4-pillar pure-BU verification backing `L4.3.9_OPEN_4D_CONVERGENCE` (`CERTIFIED_BU`)."""
    res = verify_l439_nonperturbative_4d_simplicial_cartan_regge_evolution_closures()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axioms_print_count >= 37

    p1 = res.raw["pillar1_gowdy_ecr_and_3d_tt_gw"]
    p2 = res.raw["pillar2_lemaitre_schwarzschild_and_bounce"]
    p3 = res.raw["pillar3_nonperturbative_anticrumpling_mc"]
    p4 = res.raw["pillar4_bianchi_electrovacuum_and_fv_blowup"]

    # Pillar 1 & NG-IV.108a Part 1
    assert p1["sym_gowdy_ok"] is True
    assert p1["gowdy_abs_t_tegr"] > 0.03
    assert 1.95 <= res.p_gowdy_p <= 2.05
    assert 1.95 <= res.p_gowdy_lam <= 2.05
    assert 1.90 <= p1["p_gowdy_c0"] <= 2.10
    assert 1.90 <= p1["p_gowdy_cx"] <= 2.10
    assert res.nogo108a_lin_lam_err > 0.15
    assert abs(p1["p_nogo108a_lin"]) < 0.05
    assert p1["ecr_all_lor"] is True
    assert p1["ecr_max_tf"] < 1e-13
    assert 1.93 <= res.p_ecr_8_16 <= 2.05
    assert p1["ecr_off_shift_n16"] > 1e-3
    assert p1["max_3d_simplices_slab"] == 663552
    assert 1.95 <= res.p_3d_l2 <= 2.05
    assert 1.95 <= res.p_3d_linf <= 2.05
    assert p1["gw3d_div_max"] < 1e-12
    assert p1["gw3d_trace_max"] < 1e-14
    assert 1.90 <= p1["p_3d_gen_l2"] <= 2.15
    assert 1.85 <= p1["p_3d_gen_div"] <= 2.10
    assert p1["gw3d_gen_div"][2] < p1["gw3d_gen_div"][1] < p1["gw3d_gen_div"][0]
    assert p1["gw3d_gen_div"][2] < 0.10

    # Pillar 2 & NG-IV.108a Part 2
    assert p2["sym_lem_ok"] is True
    assert res.r_min_fin < 1.5 < 2.0 < res.r_max_fin
    assert p2["all_lor_ok"] is True
    assert p2["total_flips_3"] == 0
    assert p2["total_flips_2"] == 0
    assert p2["max_lem_simplices"] == 196608
    assert 1.92 <= res.p_coframe <= 2.08
    assert 1.92 <= res.p_det <= 2.08
    assert 1.92 <= res.p_kret <= 2.08
    assert res.nogo108a_stat_lor == 0
    assert p2["nogo108a_ct2_flips3"] >= 20
    assert p2["nogo108a_ct2_flips2"] >= 40
    assert 3.95 <= res.p_rk4_bounce <= 4.05
    assert res.bounce_v_min > 0.4132
    assert p2["bounce_max_de"] < 1e-12
    assert p2["bounce_n_lor"] == 48
    assert p2["classical_v_min"] < 1e-3

    # Pillar 3 & NG-IV.108b (volume-barrier kinematic simplex signature diagnostic, N_t=2 -> 4*N_x 4D vertices)
    for nx in (1, 2, 4):
        assert p3["vpft_vols"][nx]["n_verts"] == 4 * nx
        assert p3["vpft_vols"][nx]["min_lor_frac"] == 1.0
        assert p3["vpft_vols"][nx]["min_v"] > 0.55
        assert p3["vpft_vols"][nx]["mean_v_var"] < 0.05
        assert p3["vpft_vols"][nx]["mean_v_var_err"] > 0.0
    assert res.mc_min_v_nx4 > 0.55
    assert 0.35 < res.mc_hol_ratio_48_12 < 0.65
    assert res.nogo108b_min_v < 0.05
    assert p3["nogo108b_ctrl"]["mean_lor_frac"] < 0.85
    assert p3["nogo108b_ctrl"]["mean_v_var_err"] > 0.0
    assert res.nogo108b_var_blowup > 50.0

    # Pillar 4 & NG-IV.108c
    assert p4["n_edges_bianchi"] == 15
    assert p4["bianchi_tf_err"] < 1e-13
    assert p4["max_hinge_curv"] > 1e-2
    assert res.bianchi_max_err < 1e-10
    assert 1.95 <= res.p_ev_em <= 2.05
    assert 1.95 <= res.p_ev_grav <= 2.05
    assert 0.0 < p4["c_gw_em_diff"] < 1e-4
    assert 1.95 <= p4["p_c_gw_em_8_4"] <= 2.05
    assert 1.95 <= p4["p_c_gw_em_4_2"] <= 2.05
    assert 1.95 <= p4["p_c_gw_em"] <= 2.05
    assert p4["n_fv_spurious_neg"] >= 2
    assert p4["lam_fv_min"] < -0.05
    assert res.nogo108c_fv_blowup > 1e4
    assert p4["simp_final_norm"] < 2.0
    assert p4["simp_energy_rel"] < 5e-3
