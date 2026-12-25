"""Round 52 Pytest Suite — Campaign Z6 (`L4.4.9_OPEN_BOOST_CPS` `CERTIFIED_BU`)."""
from __future__ import annotations

import pytest

from pft5.dag_round52_dynamical_stroboscopic_b4_and_nonperturbative_boost_closures import (
    run_round52_fast_smoke,
    verify_l449_dynamical_stroboscopic_b4_and_nonperturbative_boost_closures,
)


def test_round52_fast_algebraic_and_lean4_smoke() -> None:
    """Fast unmarked bipartite Floquet / 4D B_4 R_01 & offline Lean 4 §34 smoke check (< 0.3s)."""
    res = run_round52_fast_smoke()
    assert res["passed_all_assertions"] is True
    assert res["lean_decl_present"] is True
    assert res["lean_zero_sorry"] is True
    assert res["lean_axioms_print_count"] >= 36
    assert res["sym_floquet_zero"] is True
    assert res["r01_gamma_err"] < 1e-14


@pytest.mark.slow
def test_l449_dynamical_stroboscopic_b4_and_nonperturbative_boost_closures() -> None:
    """Full 4-pillar pure-BU verification backing `L4.4.9_OPEN_BOOST_CPS` (`CERTIFIED_BU`)."""
    res = verify_l449_dynamical_stroboscopic_b4_and_nonperturbative_boost_closures()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axioms_print_count >= 36

    p1 = res.raw["pillar1_stroboscopic_sync_and_nogo107a"]
    p2 = res.raw["pillar2_full_spectrum_ctau1_min"]
    p3 = res.raw["pillar3_nonperturbative_b4_and_mc"]
    p4 = res.raw["pillar4_aether_and_boost_rg"]

    # Pillar 1 & NG-IV.107a
    assert p1["sym_all_zero"] is True
    assert p1["g_k_zero_mode"] == 0.0
    assert p1["sync_vols"][4]["r_stag_final"] > 0.992
    assert p1["sync_vols"][6]["r_stag_final"] > 0.992
    assert res.r_stag_l8 > 0.992
    assert p1["sync_vols"][8]["bulk_dil_final"] < 0.02
    assert 3.95 < res.p_rk4_pde < 4.05
    assert res.nogo107a_r_l8 < 0.15

    # Pillar 2 (3-lattice L in {4, 6, 8} matched-DOF c_tau=1 minimum & RK4 relaxation)
    assert p2["dewitt_trace_err"] < 1e-13
    assert p2["octant_sym_err_l4"] < 1e-11
    assert abs(p2["df_tot_l4"]) < 1e-9
    assert abs(p2["df_tot_l6"]) < 1e-9
    assert abs(p2["df_tot_l8"]) < 1e-9
    assert res.d2f_tot_l4 > 7.5
    assert res.d2f_tot_l6 > 8.0
    assert res.d2f_tot_l8 > 8.0
    assert res.d2f_naive_l4 < -10.0
    assert p2["d2f_naive_l6"] < -9.0
    assert p2["d2f_naive_l8"] < -9.0
    assert p2["min_off_unity_margin"] > 0.009
    assert 3.95 < res.p_rk4_mod < 4.05
    assert 0.0 < p2["residual_t25"] < 1e-15

    # Pillar 3 & NG-IV.107b
    assert p3["sg_r01_err"] < 1e-13
    assert p3["s_g5_comm_err"] < 1e-14
    assert p3["wilson_conj_err"] < 1e-13
    assert p3["wilson_logdet_err"] < 1e-11
    assert p3["shamir_dw_dim"] == 1296
    assert res.shamir_dw_conj_err < 1e-13
    assert p3["shamir_dw_logdet_err"] < 1e-11
    assert res.orbit_eb_cancel_err < 1e-14
    assert p3["orbit_ferm_cancel_err"] < 1e-13
    assert p3["mc_l4_iso"]["p_diff"] < 0.008
    assert p3["mc_l4_iso"]["p_diff_err"] > 0.0
    assert res.mc_l6_p_diff < 0.008
    assert res.mc_l6_p_diff_err > 0.0
    assert res.nogo107b_aniso_p_diff > 0.08
    assert p3["nogo107b_mc_l4_aniso"]["p_diff"] > 10.0 * p3["nogo107b_mc_l4_aniso"]["p_diff_err"]

    # Pillar 4 & NG-IV.107c
    assert p4["sym_aether_ok"] is True
    assert abs(p4["b_eff_pure_bu"] - (32.0 / 3.0)) < 1e-14
    assert 0.0 < res.max_aether_c < 3.0e-15
    assert p4["delta_ir_b4_d4"] == 0.0
    assert res.dim6_shift_me < 1e-45
    assert res.dim6_shift_1pev < 1e-27 < 1e-22
    assert 3.95 < p4["p_rk4_rg"] < 4.05
    assert res.nogo107c_ir_ng58 > 1e-2
    assert p4["nogo107c_ir_ng34"] > 1e-4
    assert p4["nogo107c_ir_ng91"] > 5e-4
