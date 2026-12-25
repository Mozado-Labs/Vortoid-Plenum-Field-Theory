"""Tests for Round 47: Campaign M3 — Promotion of `L8.1.7` (`CERTIFIED_BU`: Unconstrained
3D Cartesian `S^3` Q-Hopfion Geodesic PDE Stability & Relativistic Einstein-Boltzmann +
2x2 Non-Zero-Shear Sachs / ISW / RSD Closure), Graduation of `L8.9.2_OPEN_3D_VOID_COSMO`,
`NG-IV.102a/b/c`, & Core Lean 4 §29 (Closing 100% of Tier S and Tier M).
"""
from __future__ import annotations

import pytest

from pft5.dag_round47_3d_qhopfion_boltzmann_shear_bbn_and_sparc_closures import (
    run_round47_fast_smoke,
    verify_l817_and_l892_3d_qhopfion_boltzmann_shear_bbn_and_sparc_closure,
)


def test_round47_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) smoke test certifying Lean 4 §29 & SymPy Sachs/co-genesis/RAR/PPN identities."""
    res = run_round47_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 31
    assert res.sym_ok is True
    assert res.ppn_1au_dev < 1.0e-14
    assert 5.0 < res.m_hopf_star_gev < 5.1


@pytest.mark.slow
def test_l817_and_l892_3d_qhopfion_boltzmann_shear_bbn_and_sparc_closures() -> None:
    """Full Round 47 verification promoting L8.1.7 (CERTIFIED_BU) and graduating L8.9.2_OPEN_3D_VOID_COSMO."""
    res = verify_l817_and_l892_3d_qhopfion_boltzmann_shear_bbn_and_sparc_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.102a", "NG-IV.102b", "NG-IV.102c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 31
    assert res.sym_ok is True
    assert res.ppn_1au_dev < 1.0e-14

    # Pillar 1: Relativistic Einstein-Boltzmann + 2x2 non-zero-shear Sachs/ISW/RSD vs NG-IV.102a
    assert res.p1_passed is True
    assert 3.85 < res.p_boltz < 4.20
    assert 143.5 < res.r_s_mpc < 145.5
    assert 1.035 < res.theta_star_100 < 1.046
    assert res.odd_even_ok is True
    assert res.well_starvation_ratio > 25.0
    assert 3.85 < res.p_fs8 < 4.20
    assert 3.85 < res.p_sachs < 4.20
    assert 0.46 < res.fs8_05 < 0.49
    assert res.gamma_shear > 5.0e-4
    assert abs(res.isw_val) > 1.0e-6
    assert abs(res.dz_pec) > 1.0e-4

    # Pillar 2: Unconstrained 3D Cartesian S^3 Q-Hopfion PDE + Bipartite Co-Genesis vs NG-IV.102b
    assert res.p2_passed is True
    assert res.qhopf_norm_err_24 < 1e-13
    assert res.qhopf_dQ_24 < 1e-12
    assert res.qhopf_dE_24 < 5e-4
    assert res.routh_drift_24_32 < res.routh_drift_16_24
    assert res.pde_drift_20_24 < res.pde_drift_16_20
    assert res.pde_drift_20_24 < 2e-3
    assert res.qhopf_cap_ratio_spin > 0.70
    assert res.qhopf_coleman_ratio < 1.0
    assert res.qhopf_cap_ratio_nogo < 0.55 * res.qhopf_cap_ratio_spin
    assert 3.85 < res.p_relic < 4.20
    assert res.sym_anti_ratio < 1e-6
    assert abs(res.freezeout_completeness - 1.0) < 1e-6
    assert abs(res.m_hopf_inferred_target_gev - res.m_hopf_star_gev) < 1e-12
    assert abs(res.omega_c_h2 - 0.1200) < 5e-4
    assert res.sigma_over_m_bullet < 0.1

    # Pillar 3: 3-Grid IRK4 Coupled Primordial BBN Network (A <= 7) & L3.2.5 Cluster Audit
    assert res.p3_passed is True
    assert res.p_yp > 3.70
    assert res.p_dh > 3.70
    assert res.p_li > 3.40
    assert 0.242 < res.Y_p < 0.252
    assert 2.2e-5 < res.D_over_H < 2.9e-5
    assert 0.8e-5 < res.He3_over_H < 1.5e-5
    assert 3.8e-10 < res.Li7_over_H_std < 5.8e-10
    assert 1.0e-10 < res.Li7_over_H_cluster_shift < 2.4e-10

    # Pillar 4: Vectorized 3-Grid 2D Axisymmetric (R, z) Nonlinear SPARC BVP vs NG-IV.102c
    assert res.p4_passed is True
    assert 1.85 < res.ngc2841_p < 2.45
    assert 1.85 < res.ngc3198_p < 2.45
    assert 1.85 < res.ddo154_p < 2.45
    assert res.ngc2841_v96 > res.ngc2841_newt
    assert res.ngc3198_v96 > 1.40 * res.ngc3198_newt
    assert res.ddo154_boost > 4.0
    assert res.rar_max_dex < 0.06
    assert res.min_bm_curl > 1.0e-3
    assert res.planck_decades_miss > 60.0
    assert res.grain_decades_miss > 30.0
