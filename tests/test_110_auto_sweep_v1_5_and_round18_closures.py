"""Tests for Pillar 110: Sweep Engine v1.5 Upgrades & Round 18 Relativistic Love,
Stretched-Horizon QNM Echoes, 3D Void Ray-Tracing, Hopfion Unwinding, & A=7 BBN Closures
(L7.3.3, L7.3.4, L8.1.4, L8.1.5 + NG-IV.46, NG-IV.47, NG-IV.48)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round18_love_echoes_and_void_cosmo_closures import (
    verify_bps_skyrme_tov_fold_pulsation_and_tidal_curve,
    verify_buchert_3d_void_averaging_sachs_nogo_and_raytracing,
    verify_hinderer_love_bh_nullity_and_stretched_horizon_echoes,
    verify_kr_stiff_bbn_hopfion_unwinding_and_a7_wildermuth,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_5_bank_and_round17_memory() -> None:
    """Verify v1.5 bank (48+ ops, 41+ invariants), R17 memory exclusion, and 4 novel v1.5 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 48
    assert len(bank.invariants) >= 41

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=17,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 4
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r17_k in (
        "TKEL_BULK_3D_Z2_BOSONIZATION",
        "LATTICE4D_SU2_REAL_INDEX_FLOW",
        "PLENUM_ISRAEL_STEWART_GHOST_FREE",
        "RARITA_SCHWINGER_PT_SPIN32_DECOUPLING",
    ):
        assert r17_k not in kernels
    for r18_k in (
        "HINDERER_BH_ZERO_LOVE_WRONSKIAN",
        "REMNANT_UNITARY_CAVITY_ECHO_SMATRIX",
        "SACHS_FOCUSING_CONCAVITY_BOUND",
        "WILDERMUTH_7BE_7LI_SPIN_ORBIT_PROJECTOR",
    ):
        assert r18_k in kernels


@pytest.mark.slow
def test_l733_hinderer_love_bh_nullity_and_stretched_horizon_echoes() -> None:
    """Verify L7.3.3 & NG-IV.46: Hinderer l=2 BH nullity, exact 40/7 1PN, echo delay, & 3-grid RW PDE."""
    res = verify_hinderer_love_bh_nullity_and_stretched_horizon_echoes()
    assert res.passed_all_assertions is True
    assert res.ode_res_reg == 0 and res.ode_res_irr == 0
    assert res.abel_res == 0 and res.wronskian_res == 0
    assert res.h_reg_r_minus3_coeff == 0
    assert res.h_irr_r_minus3_coeff == "-1/5"
    assert res.k2_newt_res == 0 and res.k2_kelvin_exact == "3/4"
    assert res.incomp_1pn_sympy_res == 0
    assert res.op_bank_hinderer_max_err < 1e-15
    assert 3.95 <= res.p_rk4_incomp_y <= 4.05
    assert 3.95 <= res.p_rk4_incomp_k2 <= 4.05
    assert res.k2_incomp_0001_1pn_err < 2e-5
    assert 0.0 < res.k2_incomp_043 < 0.01
    assert abs(res.r_peak_over_m - 3.2807764064) < 1e-7
    assert res.dt_echo_sympy_res == 0
    assert abs(res.c_rw - 10.247324) < 1e-4
    assert 0.05 < res.dt_echo_30msun_s < 0.20
    assert 0.15 < res.dt_echo_62msun_s < 0.35
    assert res.op_bank_scatter_unitarity_err < 1e-15
    assert res.max_tortoise_inv_res < 1e-14
    assert res.max_rel_energy_drift < 1e-11
    assert res.causal_prompt_max_diff < 1e-14
    assert 1.95 <= res.p_rw_wave <= 2.05
    assert res.n_echoes_detected >= 2
    assert res.echo1_shift_rel_err < 0.02
    assert res.echo_spacing_slope_rel_err < 0.05


@pytest.mark.slow
def test_l734_bps_skyrme_tov_fold_pulsation_and_tidal_curve() -> None:
    """Verify L7.3.4: 3-grid RK4 CSS BPS-Skyrme TOV/Love, hadronic fold, & Chandrasekhar SL turning point."""
    res = verify_bps_skyrme_tov_fold_pulsation_and_tidal_curve()
    assert res.passed_all_assertions is True
    assert 3.95 <= res.p_rk4_m <= 4.05
    assert 3.95 <= res.p_rk4_r <= 4.05
    assert 3.95 <= res.p_rk4_k2 <= 4.05
    assert 3.95 <= res.p_rk4_lambda <= 4.05
    assert res.m_max_cs1_msun > 2.08 and res.m_max_cs06_msun > 2.08
    assert res.c_max_cs1 < 0.36 and res.c_max_cs06 < 0.36
    assert res.lambda_max_cs1 > 2.0 and res.lambda_max_cs06 > 5.0
    assert 250.0 < res.lambda_14_cs1 < 800.0
    assert 250.0 < res.lambda_14_cs06 < 800.0
    assert res.q_sl_sym_res == 0
    assert 1.95 <= res.p_sl <= 2.05
    assert abs(res.omega0_sq_at_fold) < 1e-3
    assert res.turning_point_rel_err < 5e-3


@pytest.mark.slow
def test_l814_buchert_3d_void_averaging_sachs_nogo_and_raytracing() -> None:
    """Verify L8.1.4 & NG-IV.47: Buchert T^3 Q===0, Milne SEC/Copernican ceiling, & 3-grid Sachs ray-tracing."""
    res = verify_buchert_3d_void_averaging_sachs_nogo_and_raytracing()
    assert res.passed_all_assertions is True
    assert res.buchert_integrability_sympy_res == 0
    assert res.buchert_total_div_sympy_res == 0
    assert res.q_t3_max_abs_3grid < 1e-14
    assert res.q_void_32 * res.q_overdense_32 < 0.0
    assert res.weighted_cancel_32 < 1e-14
    assert res.opbank_sachs_max_err < 1e-15
    assert res.milne_dl_sympy_res == 0
    assert res.homogeneous_frw_sachs_sympy_res == 0
    assert res.gl_64_96_dl_max_drift < 1e-14
    assert res.dmu_z05_vs_milne_mag > 0.11
    assert res.dmu_z06_vs_milne_mag > 0.10
    assert res.dmu_z06_vs_eds_mag > 0.28
    assert 3.95 <= res.raytrace_p_rk4 <= 4.05
    assert res.raytrace_spatial_drift_16_32 < 1e-11
    assert res.raytrace_flux_cons_err < 5e-3
    assert res.raytrace_dl_bias_rel < 1e-2


@pytest.mark.slow
def test_l815_kr_stiff_bbn_hopfion_unwinding_relic_and_a7_wildermuth() -> None:
    """Verify L8.1.5 & NG-IV.48: KR stiff BBN, bare S^3 Hopfion unwinding, Lee-Weinberg/GK, & A=7 BBN."""
    res = verify_kr_stiff_bbn_hopfion_unwinding_and_a7_wildermuth()
    assert res.passed_all_assertions is True
    assert res.kr_ratio_sympy_res == 0
    assert res.kr_dneff_high_1e9gev_cons < 1e-22
    assert res.kr_dneff_low_15mev_cons_same_g < 0.17
    assert res.hopf_b0_sympy_res == 0
    assert res.hopf_e2_scale_sympy_res == 0
    assert res.hopf_e4_scale_sympy_res == 0
    assert res.hopf_de_dalpha_sympy_res == 0
    assert res.hopf_24cube_q_h_box > 0.90
    assert abs(res.hopf_exact_s3_q_h - 1.0) < 1e-14
    assert res.hopf_24cube_max_b0 < 1e-14
    assert res.hopf_24cube_max_e2_scale_err < 1e-14
    assert res.hopf_24cube_max_e4_scale_err < 1e-14
    assert 3.95 <= res.lw_p_rk4 <= 4.05
    assert 0.10 <= res.lw_omega_dm_h2_ref <= 0.14
    assert 80.0 <= res.gk_m_max_tev <= 150.0
    assert res.wildermuth_ls_eval_err < 1e-15
    assert res.wildermuth_ls_minpoly_err < 1e-15
    assert abs(res.wildermuth_ls_split - 1.5) < 1e-15
    assert res.gamow_max_gl_64_96_drift < 1e-13
    assert 1.00 <= res.gamow_ratio_t9_05 <= 1.08
    assert 9.5 < res.saha_factor_minus_01mev < 11.0
