"""Pytest suite test_155 — Round 65 (Wave 5 Pass 2):
Pure-BU partial bypasses & exact no-go boundaries for the remaining 3 OPEN (MATH)
postulates (#11 L3.2.0b_EFT, #13 L5.3.0b_EFT, #14 L4.3.0b_EFT), paired with
Core Lean 4 v4.28.0 Section 47 ([propext] only, 0 warnings, 0 sorry, 49 #print axioms).
"""
from __future__ import annotations

import pytest

from pft5.dag_round65_yang_mills_chiral_smg_and_simplicial_qg_math_postulate_boundaries import (
    run_round65_fast_smoke,
    run_round65_math_postulate_boundaries,
)


def test_round65_fast_algebraic_and_lean4_smoke() -> None:
    res = run_round65_fast_smoke()
    assert res["lean_theorem_present"] is True
    assert res["lean_print_axioms_present"] is True
    assert res["lean_print_axioms_count"] >= 49
    assert res["lean_has_sorry"] is False

    sym = res["sympy"]
    assert sym["weyl_count"] == 16
    assert sym["su2_doublet_count"] == 4
    assert sym["all_6_anomalies_zero"] is True
    assert sym["stelle_partial_fraction_res"] == 1
    assert sym["so4_radial_exact_pi_over_2"] is True
    assert sym["so13_identity_zero"] is True
    assert sym["so13_growth_ratio_10_over_2"] > 1.0e7
    assert sym["disp_series_zero_res"] is True
    assert 11.76 < sym["beta_uv_vpft"] < 11.77
    assert sym["xi_qcd_over_dk"] > 3.0e5


@pytest.mark.slow
def test_l320b_l530b_and_l430b_math_postulate_bypasses_and_nogo_boundaries() -> None:
    res = run_round65_math_postulate_boundaries()

    # --- Pillar 1 (#11 L3.2.0b_EFT): Osterwalder-Seiler strong coupling vs weak-coupling no-go ---
    p1 = res["pillar1_yang_mills"]
    assert p1["haar_moments"]["tr_abs_sq_err"] < 1e-14
    assert p1["haar_moments"]["tr_cube_err"] < 1e-14
    assert p1["haar_moments"]["re_tr_sq_err"] < 1e-14
    assert p1["haar_moments"]["re_tr_cube_err"] < 1e-14
    assert p1["u3_grid_drift_64_to_96"] < 1e-14
    assert p1["u3_series_err_beta005"] < 1e-9

    # Strict L^infty Kotecky-Preiss strong-coupling cluster disk KP_inf < 1 => analytic V=infty mass gap
    for row in p1["strong_coupling_disk"]:
        assert row["kp_inf"] < 1.0
        assert row["kp_closed_surface_series"] <= 0.25
        assert row["m_gap_os_lower_bound"] > 0.5
        assert row["sigma_leading"] > 6.0

    # Universal all-beta Wilson link OS reflection positivity
    for row in p1["os_link_positivity_all_beta"]:
        assert row["kernel_min_eval"] >= -1e-12
        assert row["gram_min_eval"] >= -1e-12
        assert row["gram_trace"] > 0.0

    # NG-IV.120c: Strong-to-weak coupling analytic continuation gap at confined & VPFT UV bare beta
    assert p1["weak_545_nogo"]["kp_inf"] > 4000.0
    assert p1["weak_uv_vpft_nogo"]["kp_inf"] > 80000.0
    assert p1["weak_uv_vpft_nogo"]["kp_l2"] > 500.0
    assert p1["xi_qcd_over_dk"] > 3.0e5

    # --- Pillar 2 (#13 L5.3.0b_EFT): Locally G_SM-gauge-invariant 4D/5D SMG entirety & NG-IV.120b ---
    p2 = res["pillar2_chiral_smg"]
    assert p2["all_6_anomalies_zero"] is True
    assert p2["weyl_count"] == 16
    assert p2["su2_doublet_count"] == 4
    assert p2["dense_skew_err_v4"] == 0.0
    assert p2["dense_had_formula_err_v4"] < 1e-12

    for row in p2["entirety_by_vol"]:
        # Mandatory local non-Abelian G_SM gauge invariance of |Pf|, arg(Pf), & 4D Wilson plaquette action
        assert row["gauge_la_err"] < 1e-11
        assert row["gauge_phase_err"] < 1e-12
        assert row["gauge_plaq_err"] < 1e-13
        assert row["wimmer_vs_slogdet_err"] < 1e-12
        # Mandatory pure-gauge zero-phase invariance across random inhomogeneous S^9 mirror fields
        assert row["pure_gauge_max_abs_arg"] < 1e-13
        assert row["pure_gauge_phase_var"] < 1e-26
        # Exact Hadamard bound & 5th-order Cauchy contour entirety
        assert row["max_pf_over_hadamard"] <= 1.0 + 1e-12
        assert row["rem5"] <= row["cauchy_bound5"]
        assert row["rem5"] < 1e-3
        assert row["abs_Z_eval"] > 1e-3

    # NG-IV.120b-i: 4D periodic Nielsen-Ninomiya 16-pole net chirality === 0
    for row in p2["nielsen_ninomiya_by_L"]:
        assert row["n_poles"] == 16
        assert row["n_pos"] == 8
        assert row["n_neg"] == 8
        assert row["net_chirality"] == 0

    # NG-IV.120b-ii: Rough non-Abelian SU(2) Wilson-Dirac kernel zero crossing & sign(H_W) jump
    ov = p2["overlap_zero_crossing"]
    assert ov["max_plaq_defect_s1"] > ov["neuberger_admissibility_bound"]
    assert ov["npos_jump"] >= 1
    assert ov["min_abs_eval_at_s_star"] < 1e-3
    assert ov["sign_hw_frob_jump"] >= 1.99

    # NG-IV.120b-iii: Genuine gauge-induced extensive complex chiral Pfaffian phase variance growth (V=4,8,12)
    pvars = [row["phase_var"] for row in p2["phase_var_by_vol"]]
    assert pvars[0] > 1e-7
    assert pvars[0] < pvars[1] < pvars[2]
    assert all(row["pure_gauge_phase_var"] < 1e-26 for row in p2["phase_var_by_vol"])
    assert all(row["abs_mean_phase"] < 1.0 - 1e-7 for row in p2["phase_var_by_vol"])

    # --- Pillar 3 (#14 L4.3.0b_EFT): Compactified Simplicial QG bound & NG-IV.120a ---
    p3 = res["pillar3_simplicial_qg"]
    for row in p3["compact_action_bounds_by_vol"]:
        assert row["s_analytic_lower_bound"] < 0.0
        assert row["margin_above_lower_bound"] > 0.0
        assert row["z_normalized_positive"] > 0.0

    # Bare GHP conformal unboundedness contrast
    ghp = p3["bare_ghp_unbounded_actions"]
    assert ghp[2] < 50.0 * ghp[1] < 0.0

    # Sub-Planckian simplicial graviton dispersion non-contamination (2nd order)
    assert abs(p3["dispersion_f64"]["p_order"] - 2.0) < 1e-3
    assert abs(p3["dispersion_tev_subplanck"]["p_order"] - 2.0) < 1e-6
    assert max(p3["dispersion_tev_subplanck"]["dv_over_c"]) < 1e-30

    # NG-IV.120a-i: Full 4D Euclidean 4^3 x N_t (N_t=32,64,128) OS reflection positivity (gamma=0) vs Stelle ghost (gamma>0)
    for row in p3["os_4d_zero_gamma_by_nt"]:
        assert row["min_eval"] >= -1e-14
    for row in p3["os_4d_gamma1p5_by_nt"]:
        assert row["min_eval"] < -0.05
    assert p3["os_4d_gamma1p5_nt64_to_128_drift"] < 1e-4
    assert p3["os_4d_gamma_sweep_nt128"][0]["min_eval"] >= -1e-14
    assert p3["os_4d_gamma_sweep_nt128"][1]["min_eval"] < -0.03
    assert p3["os_4d_gamma_sweep_nt128"][2]["min_eval"] < -0.07
    assert p3["os_4d_gamma_sweep_nt128"][3]["min_eval"] < -0.10
    assert (
        p3["os_4d_gamma_sweep_nt128"][3]["min_eval"]
        < p3["os_4d_gamma_sweep_nt128"][2]["min_eval"]
        < p3["os_4d_gamma_sweep_nt128"][1]["min_eval"]
        < 0.0
    )
    assert p3["os_4d_pperp_nonzero_gamma0"]["min_eval"] >= -1e-14
    assert p3["os_4d_pperp_nonzero_gamma1p5"]["min_eval"] < -1e-4

    # NG-IV.120a-ii: Compact SO(4) finite vs non-compact Lorentzian SO+(1,3) boost Haar divergence
    assert p3["stelle_partial_fraction_res"] == 1
    assert abs(p3["so4_radial_vol"] - 1.5707963267948966) < 1e-12
    assert p3["so13_growth_ratio_10_over_2"] > 1.0e7
