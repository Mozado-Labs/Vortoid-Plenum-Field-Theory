"""Tests for Round 54 Campaign Z2 (`L4.1.9_OPEN_NS_COLLAR` — Final Open Node Graduation).

Covers:
  - Fast unmarked smoke check of offline Lean 4 Section 36 (`[propext]` only),
    free-slip vs. solid-wall no-slip Kato/Womersley scaling, Arnold coercivity
    margin, Borda-Carnot loss factor, and `operator_bank.disphenoid_bipartite_port_4`.
  - Full 4-pillar `@pytest.mark.slow` verification of analytic & 3D turbulent
    moving-seam `Re_Gamma -> infinity` Navier-Stokes collar convergence and
    `NG-IV.109a/b/c` obstructions.
"""
from __future__ import annotations

import pytest

from pft5.dag_round54_turbulent_moving_seam_ns_collar_convergence_closures import (
    run_round54_fast_smoke,
    verify_l419_turbulent_moving_seam_ns_collar_convergence,
)


def test_round54_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked algebraic and offline Lean 4 §36 smoke test."""
    res = run_round54_fast_smoke()
    assert res["passed_all_assertions"] is True
    assert res["lean_decl_present"] is True
    assert res["lean_zero_sorry"] is True
    assert 0.995 < float(res["p_fs_smoke"]) < 1.005
    assert 0.24 < float(res["p_ns_smoke"]) < 0.26
    assert float(res["arnold_margin"]) > 0.50
    assert abs(float(res["bc_loss_quarter"]) - 0.5625) < 1.0e-15
    assert float(res["rt0_bank_err"]) < 1.0e-15


@pytest.mark.slow
def test_l419_turbulent_moving_seam_ns_collar_convergence_closures() -> None:
    """Full 4-pillar verification for Campaign Z2 (`L4.1.9_OPEN_NS_COLLAR`, `NG-IV.109a/b/c`)."""
    res = verify_l419_turbulent_moving_seam_ns_collar_convergence()
    assert res["passed_all_assertions"] is True

    # Pillar 1: Kato free-slip Voronoi midplane vs. NG-IV.109a solid-wall no-slip Prandtl
    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["sym_mirror_ok"] is True
    assert p1["sym_kato_scaling_ok"] is True
    assert 0.995 < float(p1["p_vel_free"]) < 1.005
    assert 1.99 < float(p1["p_react_free"]) < 2.01
    assert 0.995 < float(p1["p_diss_free"]) < 1.005
    assert float(p1["p_kato_free"]) > 3.95
    assert float(p1["kato_fs_10240"]) < 1.0e-12
    assert 0.24 < float(p1["p_vel_noslip"]) < 0.26
    assert 0.49 < float(p1["p_diss_noslip"]) < 0.53
    assert float(p1["err_ratio_noslip_over_free_10240"]) > 600.0
    assert float(p1["diss_ratio_noslip_over_free_10240"]) > 70.0
    assert 3.95 < float(p1["vort_ratio_10240_640"]) < 4.05
    assert 1.98 < float(p1["p_mesh_fd_fs_64_128"]) < 2.05
    assert 1.98 < float(p1["p_mesh_fd_fs"]) < 2.05
    assert 1.90 < float(p1["p_mesh_fd_ns_64_128"]) < 2.05
    assert 1.98 < float(p1["p_mesh_fd_ns"]) < 2.05

    # Pillar 2: 3-order 3D Taylor-Hood nonlinear NS disphenoid collar BVP (zero real Rayleigh drag) vs. NG-IV.109b
    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["sym_pillar2_ok"] is True
    assert float(p2["abs_err_half_p5"]) < 5.0e-5
    assert float(p2["drift_p4_p5"]) < 1.0e-4
    assert p2["bi_monotone_pos"] is True
    assert p2["steady_monotone_dec"] is True
    assert float(p2["min_steady_work_frac"]) > 0.05
    assert float(p2["p_re_g_1280_5120"]) > 0.96
    assert float(p2["max_newton_res"]) < 1.0e-10
    assert float(p2["max_skew_pow"]) < 1.0e-12
    assert float(p2["max_div_rel"]) < 2.0e-6
    assert abs(float(p2["bc_loss_frac"]) - 0.5625) < 1.0e-15

    # Pillar 3: 3-grid x multi-Re_Gamma Piola-ALE moving-seam 3D NS-to-Euler FSI DNS (equalized T=0.64) vs. NG-IV.109c
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["sym_pillar3_ok"] is True
    assert abs(float(p3["t_horizon_equalized"]) - 0.64) < 1.0e-15
    assert float(p3["p_u_re"]) > 0.99
    assert float(p3["p_imp_re"]) > 0.99
    assert float(p3["p_diss_re"]) > 0.99
    assert float(p3["ed_inf"]) == 0.0
    assert float(p3["max_e_err"]) < 1.0e-8
    assert float(p3["max_z_amp"]) < 1.35
    assert float(p3["h_ret_inf_16"]) > 0.90
    assert float(p3["imp_drift_24_32"]) < 1.0e-4
    assert float(p3["eta_drift_24_32"]) < 1.0e-3
    assert 0.62 < float(p3["eta_inf_32"]) < (2.0 / 3.0)
    assert float(p3["p_eta_re"]) > 0.98
    assert float(p3["unpinned_nb0"]) > 0.50
    assert float(p3["unpinned_h_ret"]) < float(p3["h_ret_inf_16"])
    assert float(p3["helicity_loss_ratio_ctrl_over_sig"]) > 3.5
    assert float(p3["diss_shock_640"]) > 0.09
    assert float(p3["p_diss_shock"]) < 0.10
    assert float(p3["p_diss_kort"]) > 0.95
    assert float(p3["shock_over_kort_ratio_640"]) > 15.0
    assert float(p3["bk_shock_drift_256_512"]) < 5.0e-3
    assert float(p3["bk_kort_drift_256_512"]) < 1.0e-12

    # Pillar 4: Non-affine 14-face Laguerre T1 facet momentum convergence & 12-cell T_Vor metric lock
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["sym_piola_ok"] is True
    assert int(p4["t1_crossings_16"]) >= 1
    assert float(p4["t1_ed_inf_16"]) == 0.0
    assert float(p4["t1_e_err_16"]) < 1.0e-9
    assert float(p4["t1_e_err_unsplit_8"]) > 1.0e-3
    assert float(p4["t1_min_nec_16"]) > 0.0
    assert float(p4["p_u_t1"]) > 0.98
    assert float(p4["p_impu_t1"]) > 0.98
    assert float(p4["p_impw_t1"]) > 0.98
    assert float(p4["t1_imp_drift_12_16"]) < 1.0e-3
    assert float(p4["loop_leak_inf"]) < 1.0e-13
    assert float(p4["iso_err_inf"]) < 1.0e-13
    assert 1.015 < float(p4["dk_over_lpl_inf"]) < 1.756
    assert float(p4["dk_shift_rel"]) < 0.02
