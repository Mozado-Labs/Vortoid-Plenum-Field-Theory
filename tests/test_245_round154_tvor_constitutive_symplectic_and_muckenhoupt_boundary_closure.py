"""Pytest suite for Round 154 (L1.1.14 / L1.1.14a_NOGO, UV-01):
Converged p_rem = 9 Disphenoid Beltrami Mode, 6-Point Stagnation-Saddle Muckenhoupt
A_2(R^3) & Frechet-Analyticity Classification, 3D Kelvin-Thomson Sub-Planck Maxwell
Wave-Speed No-Go, and Pure-BU Symplectic Core-Regime Boundary on T_Vor.
"""
from __future__ import annotations

import pytest

from pft5.dag_round154_tvor_constitutive_symplectic_and_muckenhoupt_boundary_closure import (
    verify_round154_fast_smoke,
    verify_round154_full,
)

pytestmark = pytest.mark.slow


def test_round154_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_round154_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 21
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec136"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 144
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert p1["duality_prod_coeff_d2"] == 0.0
    assert abs(p1["duality_prod_coeff_d3"] - 1.0 / 3.0) < 1.0e-15
    assert p1["port_iso_err"] < 1.0e-14


def test_round154_l1114_full_tvor_constitutive_symplectic_and_muckenhoupt_boundary_closure() -> None:
    res = verify_round154_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True

    # Block A: p_rem = 4..9 disphenoid Beltrami convergence & 6 stagnation saddles
    ba = p2["block_a_beltrami_and_saddles"]
    assert ba["ok"] is True
    c4, c9 = ba["convergence"]["4"], ba["convergence"]["9"]
    assert abs(c4["lam1"] - 4.6172443616) < 1.0e-8
    assert abs(c9["lam1"] - 4.5415360433) < 1.0e-8
    assert ba["lam_drift_8_9"] < 2.0e-5
    assert c4["bel_err"] > 0.30 and c9["bel_err"] < 0.02
    assert ba["bel_reduction_4_to_9"] > 18.0
    assert abs(c4["lz_abs"] - 1.6053801720) < 1.0e-8
    assert abs(c9["lz_abs"] - 1.5011526667) < 1.0e-8
    assert abs(c9["eta_h_b3d"] - 1.1362564904) < 1.0e-8
    assert ba["eta_h_contraction_4_to_9"] > 2.70
    assert abs(c9["a0_b3d"] - 28.9985060856) < 1.0e-6
    assert c9["mean_u2"] == pytest.approx(1.0, abs=1.0e-12)
    assert c9["p_tot_norm"] < 1.0e-13
    assert ba["s4_jacobian_sign_sum"] == 0
    assert len(ba["saddles"]) == 6
    for s in ba["saddles"].values():
        assert s["u_norm"] < 1.0e-11
        assert abs(s["trace"]) < 1.0e-13
        assert s["sv_min"] > 0.06
        assert abs(s["det"]) > 0.01

    # Block B: T=12 BLAS H^1, Plebanski, & Biot-Johnson port admittance
    bb = p2["block_b_tvor_homogenization"]
    assert bb["ok"] is True
    assert bb["polar_bfs_conflicts"] == 0
    assert bb["polar_continuous_faces"] == 24
    assert bb["iso_max_h1"] < 1.0e-13
    assert abs(bb["sg_u2_p8"]["4"] - 0.77626928) < 1.0e-6
    assert abs(bb["sg_u2_p8"]["9"] - 0.69051046) < 1.0e-6
    assert abs(bb["sg_um_p8"]["9"] - 0.87271292) < 1.0e-6
    assert bb["gl10_12_rel_u2"] < 5.0e-4
    assert bb["gl10_12_rel_um"] < 5.0e-4
    assert bb["shift_u2_4_to_9_pct"] < -11.0
    assert bb["pleb_u2_p6"]["base"] < bb["pleb_u2_p6"]["dual_spd"] < bb["pleb_u2_p6"]["h0_upper"]
    assert bb["pleb_um_p6"]["base"] < bb["pleb_um_p6"]["dual_spd"] < bb["pleb_um_p6"]["h0_upper"]
    assert abs(bb["pleb_u2_p6"]["dual_spd"] - 0.704025) < 1.0e-5
    assert abs(bb["pleb_um_p6"]["dual_spd"] - 0.883084) < 1.0e-5
    assert bb["pleb_u2_p6"]["direct_f_diff"] < 1.0e-13
    assert bb["pleb_um_p6"]["direct_f_diff"] < 1.0e-13
    assert bb["pleb_u2_p6"]["iso_max"] < 1.0e-13
    assert bb["pleb_um_p6"]["iso_max"] < 1.0e-13
    assert bb["pleb_u2_p6"]["gme_max"] < 1.0e-12
    assert bb["pleb_um_p6"]["gme_max"] < 1.0e-12
    assert abs(bb["biot_johnson_p9"]["sig_port_umag"] - 0.81793885) < 1.0e-6
    assert abs(bb["z_core_horn_2l"] - 0.78534706) < 1.0e-6
    assert abs(bb["a_uv_thin_horn_2l"] - 24.00700041) < 1.0e-5

    # Block C: Muckenhoupt A_2(R^3) sweep & 3D Kelvin-Thomson speed breach
    bc = p2["block_c_muckenhoupt_and_kt"]
    assert bc["ok"] is True
    gs = bc["gamma_sweep"]
    assert gs["1.0"]["reuss_gl10"] > 0.35
    assert gs["3.0"]["reuss_gl10"] < 1.0e-4
    assert gs["3.5"]["reuss_gl10"] < 1.0e-5
    assert gs["1.0"]["l2inv_gl10"] < 12.0
    assert gs["2.0"]["l2inv_gl10"] > 2000.0
    kt8 = bc["kelvin_thomson_conv"]["8"]
    assert abs(kt8["c_sub_um"] - 0.88584506) < 1.0e-5
    assert abs(kt8["c_sub_u2"] - 0.62215938) < 1.0e-5
    assert kt8["c_sub_um"] < 0.90 and kt8["c_sub_u2"] < 0.65

    # Pillar 3: NG-IV.206a/b & Pure-BU Symplectic Core-Regime Bracket
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng206a_passed"] is True
    assert p3["ng206b_passed"] is True
    assert p3["ng206a_u2_p9_below_zcore_pct"] < -12.0
    assert p3["ng206a_u2_pleb_p6_below_zcore_pct"] < -10.0
    assert abs(p3["a_uv_thin_horn_2l"] - 24.00700041) < 1.0e-5
    assert abs(p3["a_uv_diffuse_belt3d_um_gl10"] - 25.30737100) < 1.0e-5
    assert abs(p3["a_uv_bj_port_um_horn"] - 25.00024935) < 1.0e-5
    assert abs(p3["a_uv_diffuse_belt3d_um_pleb"] - 25.496100) < 1.0e-4
    assert p3["bracket_contraction_vs_r151_x"] > 4.40

    # Pillar 4: Quarantined L5.2.24b_EFT clause 16
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT"
    assert p4["clause"] == 16
    assert p4["encloses_3_of_3_and_mw_lt_1p5s"] is True
    assert p4["encloses_mw_pull_band"] is True
    assert p4["falsified_branches_ok"] is True
    assert p4["readouts"]["belt3d_u2_p9"]["aem0_err_pct"] < -9.0
    assert p4["readouts"]["horn_u2_p9"]["aem0_err_pct"] < -7.0
    assert p4["readouts"]["horn_um_p9"]["aem0_err_pct"] > 2.5
    assert abs(p4["readouts"]["diffuse_belt3d_um_p9"]["aem0_inv"] - 137.436) < 0.05


def test_round154_plebanski_tilted_1d_laminate_and_direct_f() -> None:
    """Analytical tilted 1D laminate benchmark exciting phi != 0 and psi_m != 0 simultaneously."""
    import math
    import numpy as np
    from numpy.polynomial.legendre import leggauss
    from pft5._round154_tvor_constitutive_symplectic_and_muckenhoupt_boundary_closure import (
        _build_h1_basis_cache_bu,
        _build_tvor_cells_bu,
        _solve_bianiso_plebanski_blas_bu,
        _tet_gl_d2_rule_bu,
    )

    aligned_cells, _ = _build_tvor_cells_bu()
    lq, wq = _tet_gl_d2_rule_bu(10)
    cache = _build_h1_basis_cache_bu(lq, aligned_cells, 6)
    vol_t1 = 64.0 / 12.0
    w_phys = wq * vol_t1

    # Custom tilted 1D laminate along k = (0, 1, 1) with spatially varying chi and b_g.
    # For cell-wise comparison, pass custom_b_g_cells and cell-dependent chi via per-cell check:
    # Note: _solve_bianiso_plebanski_blas_bu uses shared chi_q across cells, so use chi_q = 1
    # (pure magnetoelectric bianisotropic flow b_g != 0) which isolates the r_w / k_eh sign bug directly!
    custom_b_g: list[np.ndarray] = []
    for cid in range(12):
        xg = lq @ aligned_cells[cid]
        ph = 0.5 * math.pi * (xg[:, 1] + xg[:, 2])
        amp = 0.2 * np.sin(ph) / math.sqrt(3.0)
        custom_b_g.append(np.stack([amp, amp, -amp], axis=1))
    chi_ones = np.ones(len(lq), dtype=float)
    res = _solve_bianiso_plebanski_blas_bu(
        cache,
        [np.eye(3) for _ in range(12)],
        np.zeros((len(lq), 3)),
        chi_ones,
        w_phys,
        1.0,
        verify_direct_f=True,
        custom_b_g_cells=custom_b_g,
    )
    cache_p4 = _build_h1_basis_cache_bu(lq, aligned_cells, 4)
    res_p4 = _solve_bianiso_plebanski_blas_bu(
        cache_p4,
        [np.eye(3) for _ in range(12)],
        np.zeros((len(lq), 3)),
        chi_ones,
        w_phys,
        1.0,
        verify_direct_f=True,
        custom_b_g_cells=custom_b_g,
    )
    assert res["direct_f_diff"] < 1.0e-13
    assert res_p4["direct_f_diff"] < 1.0e-13
    xi, wi = leggauss(64)
    ss = math.pi * (xi + 1.0)
    ws = 0.5 * wi
    # Exact laminate eigenvalue for chi = 1, b_g = (amp, amp, -amp), k = (0, 1, 1)/sqrt(2):
    # (b_g . k = 0, so eps_eff along k is 1 / <(1 - |b|^2)>, perpendicular components are 1.0).
    eig_k_exact = 1.0 / float(np.sum(ws * (1.0 - (0.2 * np.sin(ss)) ** 2)))
    eigs_exact = np.array(sorted([1.0, 1.0, eig_k_exact]), dtype=float)
    err4 = float(np.max(np.abs(np.array([res_p4["eig0_dual"], res_p4["eig1_dual"], res_p4["eig2_dual"]]) - eigs_exact)))
    err6 = float(np.max(np.abs(np.array([res["eig0_dual"], res["eig1_dual"], res["eig2_dual"]]) - eigs_exact)))
    assert err6 < 6.0e-5
    assert err6 < 0.35 * err4

