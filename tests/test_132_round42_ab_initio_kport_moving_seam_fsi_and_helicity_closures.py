"""Tests for Pillar 132: Round 42 Closure — Graduating `L2.2.9_OPEN_KPORT`
(`NG-IV.97a/b/c`, Lean 4 §24):
Ab Initio Nucleation-to-Disphenoid Swirl & Helicity Lock (`mu_* d_K = pi/sqrt(2)`),
Two-Way Piola-ALE Moving-Seam 3D Navier-Stokes Wall-Pinning FSI DNS (`< 1%` Mesh Error),
& 12-Cell Bipartite Barotropic-Beltrami `K_port` Homogenization.
"""
from __future__ import annotations

import pytest

from pft5.dag_round42_ab_initio_kport_moving_seam_fsi_and_helicity_closures import (
    run_round42_fast_smoke,
    verify_l229_ab_initio_kport_moving_seam_fsi_and_helicity_closure,
)


def test_round42_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §24 and ab initio swirl/RT_0 invariants."""
    res = run_round42_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.arnold_ratio < 0.50
    assert res.arnold_margin > 0.50
    assert res.horn_vol_err < 1e-15
    assert res.rt0_bank_err < 1e-15


@pytest.mark.slow
def test_l229_ab_initio_kport_moving_seam_fsi_and_helicity_closure() -> None:
    """Verify graduated L2.2.9_OPEN_KPORT, NG-IV.97a/b/c, & Lean 4 §24 across all 3 pillars."""
    res = verify_l229_ab_initio_kport_moving_seam_fsi_and_helicity_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.97",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    # Pillar 1: Ab initio mu_* d_K = pi/sqrt(2), NG-IV.97a, & converged h_cell / eta_K^rot
    assert res.hopf_circ_hel_ok is True
    assert res.ng97a_sympy_ok is True
    assert res.woltjer_enst_ok is True
    assert res.near_degen_gap < 0.01
    assert res.eta_tw_unreg_p10 < -10.0
    assert res.ng97a_bfgs_rel_err < 1e-6
    assert res.lmin_arnold_p10 > 0.50
    assert 1.68 < res.eta_rot_p10 < 1.69
    assert 0.58 < res.stiff_rot_p10 < 0.60
    assert res.drift_eta_rot_9_10 < 1e-3
    assert res.drift_hc_belt_8_10 < 1e-3
    assert res.drift_hc_poly_8_10 < 0.01
    assert res.h_tot_bip_err < 1e-13
    # Pillar 2: 3-grid (16^3, 24^3, 32^3) two-way Piola-ALE moving-seam 3D NS FSI & NG-IV.97b
    assert res.coxeter_sympy_ok is True
    assert res.piola_ale_sympy_ok is True
    assert res.bevel_leak_32 < 1e-13
    assert res.nb0_32 > 0.35
    assert res.z_amp_32 > 1.04
    assert res.h_ret_pinned_32 > 0.70
    assert res.h_ret_drift_24_32 < 0.01
    assert res.h_ret_unpinned_16 < 0.15
    assert res.e_err_2way_32 < 1e-9
    assert res.e_err_1way_16 > 1e-4
    assert res.div_rel_32 < 1e-9
    assert res.max_s_pinned_32 < 0.08
    assert res.max_s_zerok_16 > 0.14
    assert res.lam_drift_24_32 < 1e-3
    assert 0.50 < res.eta_fsi_32 < 2.0 / 3.0
    assert res.eta_fsi_drift_24_32 < 0.005
    # Pillar 3: Coupled 12-cell bipartite barotropic-Beltrami homogenization & NG-IV.97c
    assert 0.95 < res.eta_bern_rich < 0.98
    assert res.eta_bern_drift_24_32 < 0.005
    assert res.bern_oh_iso_err < 1e-13
    assert 0.55 < res.eta_stiff_tot < 0.60
    assert res.kint_bip_err < 1e-13
    assert res.keff_bip_err < 1e-13
    assert res.kint_uni_norm > 0.05
    assert res.uni_softening_rel < -1.0e-3
    assert res.c2_rich_err < 1e-5
    assert res.c2_aniso < 1e-6
    assert res.planck_bridge_sympy_ok is True
    assert res.fsi_vs_homog_rel_gap < 0.12
