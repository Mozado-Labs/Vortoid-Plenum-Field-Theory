"""Tests for Pillar 131: Round 41 Closure — Graduating `L1.1.9_OPEN_NUCLEATION`
(`NG-IV.96a/b/c`, Lean 4 §23):
Ab Initio Biot-Savart Osmotic + Hoppe-KKS Scale Selection & 3-Grid 3D Compressible
Navier-Stokes-Madelung BCC Crystallization DNS (Zero Free Gradient Stiffness kappa_q).
"""
from __future__ import annotations

import pytest

from pft5.dag_round41_ab_initio_compressible_ns_madelung_nucleation_closures import (
    run_round41_fast_smoke,
    verify_l119_ab_initio_compressible_ns_madelung_nucleation_closure,
)


def test_round41_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §23 and parameter-free window bounds."""
    res = run_round41_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.window_ordered is True
    assert 1.06 < res.x_hardcore < 1.07
    assert 1.39 < res.x_fuzzy0 < 1.40
    assert res.x_sonic > 5.44


@pytest.mark.slow
def test_l119_ab_initio_compressible_ns_madelung_nucleation_closure() -> None:
    """Verify graduated L1.1.9_OPEN_NUCLEATION, NG-IV.96a/b/c, & Lean 4 §23 across all 3 pillars."""
    res = verify_l119_ab_initio_compressible_ns_madelung_nucleation_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.96",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    # Pillar 1: Zero-kappa_q Biot-Savart osmotic k_* lock, BPS sheet tension, & NG-IV.96a
    assert res.osm_cap_identity_ok is True
    assert res.k_star_formula_ok is True
    assert res.k_star_exact_bcc_ok is True
    assert res.ng96a_uv_slope_ok is True
    assert res.bps_square_ok is True
    assert res.bps_ode_res_zero is True
    assert res.sigma_bps_ok is True
    assert res.sigma_quad_err < 1e-12
    assert res.ng96a_uv_over_bcc_d0 > 1.5
    assert res.osmotic_uv_over_bcc_d1 < 0.7
    assert res.osmotic_uv_bounded_d1 <= 1.0 + 1e-12
    # Pillar 2: NG-IV.96b supersonic overshoot & 7th-degree Hoppe-Osmotic-4Form zero-P_0 lock
    assert res.ng96b_eq_ok is True
    assert res.ng96b_ma_min > 2.9
    assert res.nec_zero is True
    assert res.poly7_ok is True
    assert res.hess_eq_ok is True
    assert res.fuzzy_hoppe_third_ok is True
    assert res.hardcore_sym_ok is True
    assert res.x_hardcore < 1.2413 < res.x_eq_0 < res.x_eq_full < 1.7561
    assert res.ma_eq_full < 0.1
    assert res.spinodal_violations == 0
    assert res.min_global_hess > 0.5
    assert 3.95 < res.p_rk4_7th < 4.05
    assert res.capture_err_7th < 1e-12
    assert res.max_p_res_7th < 1e-12
    assert res.max_dF_7th <= 1e-15
    # Pillar 3: 3-grid (16^3, 24^3, 32^3) 3D compressible NS-Madelung BCC DNS & NG-IV.96c
    assert res.Ef_32 < -0.05
    assert res.drift_16_24 < 1e-5
    assert res.drift_24_32 < 1e-8
    assert res.max_mass_err < 1e-14
    assert res.rho_min_32 > 0.50
    assert res.bcc_bragg_32 > 0.90
    assert res.sc_bragg_32 < 1e-3
    assert res.fcc_bragg_32 < 1e-3
    assert res.h_tot_init_32 < 1e-15
    assert res.skew_bcc_16 > 0.15
    assert abs(res.skew_sym_16) < 0.30 * res.skew_bcc_16
    assert res.Ef_32 < res.Ef_sym_16
    assert res.gv_cm_diff < 1e-15
    assert res.bps_seg_penalty > 100.0
