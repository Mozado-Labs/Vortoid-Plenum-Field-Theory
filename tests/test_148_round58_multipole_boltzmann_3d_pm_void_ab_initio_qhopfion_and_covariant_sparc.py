"""Tests for Round 58 (Wave 4 Campaign #4, M3: `L8.1.9` `CERTIFIED_BU`,
`IMP.COSMO.PLANCK_BACKGROUND_BBN_RATES_AND_SPARC_BENCHMARKS` `IMPORT_VALID_EFT`,
and `L8.9.2_OPEN_3D_VOID_COSMO` `CONDITIONAL_EFT` Graduation, closing 100% of
`TIER_M_EFT` and 100% of `L8_Cosmology`, `NG-IV.113a/b/c`, Core Lean 4 §40).
"""
from __future__ import annotations

import pytest

from pft5.dag_round58_multipole_boltzmann_3d_pm_void_ab_initio_qhopfion_and_covariant_sparc import (
    run_round58_fast_smoke,
    verify_l819_and_l892_round58_closure,
)


def test_round58_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) smoke test certifying Lean 4 §40 & exact SymPy variational/Boltzmann identities."""
    res = run_round58_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 42
    assert res.sym_ok is True
    assert res.ppn_1au_dev < 1.0e-15
    assert 1.0e-10 < res.g_star_si < 1.2e-10


@pytest.mark.slow
def test_l819_and_l892_multipole_boltzmann_3d_pm_void_qhopfion_and_sparc_closures() -> None:
    """Full Round 58 verification promoting L8.1.9 (CERTIFIED_BU) and graduating L8.9.2_OPEN_3D_VOID_COSMO."""
    res = verify_l819_and_l892_round58_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.113a", "NG-IV.113b", "NG-IV.113c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 42
    assert res.sym_ok is True
    assert res.ppn_1au_dev < 1.0e-15

    # Pillar 1 (Pure-BU L8.1.9 — 100% dimensionless): Coleman bifurcation (NG-IV.113a) + 3-grid 3D PDE
    assert res.p1_passed is True
    assert 1.231 < res.eb1_chiral_ratio < 1.234
    assert res.p_b1 > 1.85
    assert res.ng113a_pion_col_min > 3.0
    assert res.ng113a_ksrf_omega_col_min > 1.15
    assert res.ng113a_m17_col_min > 1.0
    assert res.qhopf_2vec_Q_H_err < 1e-12
    assert res.qhopf_2vec_drift_23 < 1e-4
    assert res.ratio_dm_b_m20 > res.ratio_dm_b_m24 > res.ratio_dm_b_2vec > res.ratio_dm_b_m30 > res.ratio_dm_b_m35 > 2.0
    assert 5.2 < res.ratio_dm_b_2vec < 5.9
    assert 1.70 < res.pde_3d_order_p < 2.25
    assert res.pde_3d_norm_err_48 < 1e-13
    assert res.pde_3d_dQ_48 < 1e-12
    assert res.pde_3d_dE_48 < 1e-4
    assert res.pde_3d_cap_spin > 0.90
    assert res.pde_3d_cap_zero < res.pde_3d_cap_spin - 0.03

    # Pillar 2 (Pure-BU L8.1.9 — 100% dimensionless): l_max=8 Boltzmann (NG-IV.113b) + 3-grid 3D CIC PM void
    assert res.p2_passed is True
    assert 1.80 < res.p_boltz_l8 < 2.20
    assert abs(res.boltz_sh_9_10 - 0.90) < 0.015
    assert res.boltz_l8_slip_max > 0.015
    assert res.boltz_l1_slip_max == 0.0
    assert res.boltz_l8_pol2_max > 5.0e-3
    assert len(res.boltz_l8_peaks) >= 3
    assert res.ng113b_silk_suppression > 2.0
    assert res.boltz_l8_zero_cdm_starvation > 5.0
    assert res.pm_lin_growth_rel_err < 0.02
    assert -0.95 < res.pm32_delta_void < -0.45
    assert res.pm32_delta_max > 2.0
    assert res.pm32_rho_min >= 0.0
    assert abs(res.pm32_delta_mean) < 1e-13
    assert res.pm_void_d23 < res.pm_void_d12
    assert res.pm_void_d23 < 1.2e-2
    assert res.pm_phi_d23 < res.pm_phi_d12
    assert 3.80 < res.p_sachs_pm < 4.25
    assert res.sachs_pm_det_D > 0.0
    assert res.sachs_pm_gamma_shear > 1.0e-4

    # Pillar 3 (CONDITIONAL_EFT L8.9.2): Out-of-sample forward relic + coupled Round-57 Skyrme-HLS A=7 BBN
    assert res.p3_passed is True
    assert 3.85 < res.p_relic < 4.20
    assert res.sym_anti_ratio < 1e-10
    assert res.omega_c_h2_rel_err < 0.08
    assert res.sigma_over_m_bullet < 0.1
    assert -1.5 < res.r57_be7_e32_mev < -0.5
    assert -2.5 < res.r57_li7_e32_mev < -1.5
    assert res.p_yp > 3.70
    assert res.p_dh > 3.70
    assert res.p_li > 3.40
    assert 0.242 < res.Y_p < 0.252
    assert 2.2e-5 < res.D_over_H < 2.9e-5
    assert 0.8e-5 < res.He3_over_H < 1.5e-5
    assert 3.8e-10 < res.Li7_over_H_std < 5.8e-10
    assert 0.5e-10 < res.Li7_over_H_r57_skyrme_hls < 2.0e-10

    # Pillar 4 (CONDITIONAL_EFT L8.9.2): Quasi-static 3D AQUAL 12-pt SPARC benchmark & NG-IV.113c
    assert res.p4_passed is True
    assert 1.80 < res.ngc2841_p < 2.50
    assert 1.80 < res.ngc3198_p < 2.50
    assert 1.80 < res.ddo154_p < 2.50
    assert res.min_bm_curl > 1.0e-3
    assert res.sparc_12pt_rms_dielec < 0.10
    assert res.ddo154_newt_outer_err > 0.50
    assert res.sparc_12pt_rms_newt > 3.0 * res.sparc_12pt_rms_dielec
    assert res.sparc_12pt_rms_double_count > 2.5 * res.sparc_12pt_rms_dielec
    assert res.ng113c_double_count_overshoot > 0.22
