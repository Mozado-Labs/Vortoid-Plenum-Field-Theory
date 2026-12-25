"""Tests for Pillar 120: Round 30 Breathing Vortoids & Extra-Dimensional Interstitial Flow
(`L2.2.8` and `L6.2.14` + `NG-IV.81`, `NG-IV.82`, & Lean 4 §12).
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round30_breathing_interstitial_conduit_and_fisher_closures import (
    run_round30_fast_smoke,
    verify_l228_breathing_bjerknes_peierls_jlock_and_floquet_discretizer,
    verify_l6214_interstitial_conduit_dtn_and_fisher_madelung_audit,
)


def test_round30_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §12, Peierls CMB bound, & Mermin-GHZ."""
    res = run_round30_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.log10_p_flip_cmb < -1e24
    assert res.m3_cl_max == 2


@pytest.mark.slow
def test_l228_breathing_bjerknes_peierls_jlock_and_floquet_discretizer() -> None:
    """Verify L2.2.8: Bjerknes 1/R monopole vs dipole/Yukawa/4D-KK, 3D Peierls cosmic J-lock, & 2*Omega_0 discretizer."""
    res = verify_l228_breathing_bjerknes_peierls_jlock_and_floquet_discretizer()
    assert res.passed_all_assertions is True
    assert res.sym_range_all_zero is True
    assert res.fft_drift_48_64 < 1e-6
    assert -1.04 < res.slope_mono < -0.96
    assert -3.08 < res.slope_dip < -2.92
    assert abs(res.slope_yuk + 0.5) < 0.02 and res.r2_yuk > 0.9999
    assert -2.02 < res.slope_kk_short < -1.95
    assert -1.01 < res.slope_kk_long < -0.99
    assert res.kk_exc_r3 < 1e-7
    assert res.log10_p_flip_cmb < -1e24
    assert res.m_abs_T1 > 0.999 and res.m_abs_T2 > 0.990
    assert res.diagnostic_renou_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.T_renou_T2 > 8.45 > 7.6605
    assert res.m_abs_T10 < 0.20 and res.T_renou_T10 < 6.0 < 7.6605
    assert res.stokes_su2_pb_zero is True
    assert 3.95 < res.p_rk4_param < 4.05
    assert 0.35 < res.frac_pos < 0.65 and res.mean_pos > 0.3
    assert res.z2_sym_err < 1e-4 and res.bimodal_sep > 0.99


@pytest.mark.slow
def test_l6214_interstitial_conduit_dtn_and_fisher_madelung_audit() -> None:
    """Verify L6.2.14, NG-IV.81, NG-IV.82, & Lean 4 §12: extra-dim R^0 conduit vs 3-way barrier,
    3-body DtN bundle, Hall-Reginatto N=2 Schrodinger derivation, & spatial vs config-space Fisher."""
    res = verify_l6214_interstitial_conduit_dtn_and_fisher_madelung_audit()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.81", "NG-IV.82")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert abs(res.tb_S_mc - 2.0 * math.sqrt(2.0)) < 0.03
    assert res.tb_eq_sig_err < 1e-13
    assert res.ng81a_bias_ftl_sig_075 > 0.05
    assert res.ng81a_lin_ratio_err < 1e-12
    assert 1.95 < res.ng81b_wave_p < 2.05
    assert res.ng81b_early_amp < 1e-8 and res.ng81b_late_amp > 0.99
    assert res.ng81b_S_sim <= 2.02
    assert res.ng81c_m3_cl == 2
    assert res.diagnostic_ghz_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert abs(res.ng81c_m3_qm - 4.0) < 1e-14
    assert res.dtn_sym_zero is True
    assert res.dtn_cap_3core < res.dtn_cap_2core and res.dtn_screen_shift > 0.15
    assert res.hr_schrodinger_sym_zero is True
    assert 1.95 < res.ng82_cn_p < 2.05
    assert res.ng82_cn_unitarity_err < 1e-13
    assert res.ng82_cn_nosig_err < 1e-13
    assert abs(res.ng82_S_config_fisher - 2.0 * math.sqrt(2.0)) < 1e-13
