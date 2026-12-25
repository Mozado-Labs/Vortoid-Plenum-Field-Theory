"""Tests for Pillar 126: Round 36 Pillar A (`L0.4.10`, `NG-IV.88`: Anisotropic 44-Band
3D BZ Umklapp tau_R & Two-Way Piola Moving-Seam Collar FSI NEC DNS) and Pillar B
(`L6.2.20`, `NG-IV.89`: Time-Symmetric Two-Sheeted Stationary-Action BVP & Parseval
Quadratic Exponent Uniqueness), backed by Lean 4 §18.
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round36_umklapp_moving_seam_fsi_and_twosheet_bvp_closures import (
    run_round36_fast_smoke,
    verify_l0410_anisotropic_umklapp_and_moving_seam_fsi_closure,
    verify_l6220_twosheet_stationary_action_bvp_closure,
)


def test_round36_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §18, 4-form vertices, & Parseval defect."""
    res = run_round36_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert abs(res.g3_4form - (-2.0 / 9.0)) < 1e-15
    assert abs(res.g4_4form - (10.0 / 27.0)) < 1e-15
    assert res.pyth_quartic_defect == 288
    assert abs(res.u_c_t1 - 0.24060591252980174) < 1e-12


@pytest.mark.slow
def test_l0410_anisotropic_umklapp_and_moving_seam_fsi_closure() -> None:
    """Verify L0.4.10, NG-IV.88a/b, & Lean 4 §18: 44-band BZ Umklapp + 1<->2 optical tau_R
    and 3-grid 12^3/16^3/24^3 two-way Piola moving-seam turbulent collar FSI NEC DNS."""
    res = verify_l0410_anisotropic_umklapp_and_moving_seam_fsi_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.88",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sym_part1_zero is True
    assert res.zeros_gamma == (1, 3, 3, 1) and res.n_acoustic_gamma == 8
    assert abs(res.opt_gap_gamma - math.sqrt(2.0 / 3.0)) < 1e-13
    assert abs(res.opt_ratio_gamma - 3.0) < 1e-13
    assert res.max_oh_spec_err < 1e-13 and res.aniso_disp_100_111 > 5e-4
    assert res.gamma_norm_p_8 == 0.0 and res.gamma_umk_8 > 0.0 and res.gamma_split_8 > 0.0
    assert res.drift_split_68 < 0.08 and res.drift_umk_68 < 0.08
    assert res.aniso_tau_100_111_8 > 1e-3
    assert res.oh_rate_err_8 < 1e-13 and res.oh_tensor_iso_err_8 < 1e-13
    assert res.c_IS_sq_z2 < 1.0 / 3.0 and res.log10_gamma_cmb_over_H0 < -1e20
    assert res.nb0_24 > 0.80 and res.z_amp_24 > 1.08
    assert res.dE_2way_24 < 1e-10 and res.dE_1way_12 > 1e-3
    assert res.ekin_diff_16_24 < res.ekin_diff_12_16 and res.ekin_diff_16_24 < 1e-3
    assert res.s_diff_16_24 < 1e-4 and res.max_abs_s_24 < res.u_c_t1
    assert res.min_nec_24 >= 0.0 and res.final_nec_24 > 0.05
    assert res.no_kort_max_abs_s > res.u_c_t1 > res.with_kort_max_abs_s


@pytest.mark.slow
def test_l6220_twosheet_stationary_action_bvp_closure() -> None:
    """Verify L6.2.20, NG-IV.89a/b/c, & Lean 4 §18: variational coherent nu != mu cross-sheet
    gluing, Parseval p=1 quadratic no-signaling uniqueness, and 3-grid 1+1D Stern-Gerlach BVP."""
    res = verify_l6220_twosheet_stationary_action_bvp_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.89",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sym_part1_zero is True
    assert abs(res.p2_analytic_span - 0.125) < 1e-15
    assert 1.98 < res.p_sg_bvp < 2.02
    assert res.twosheet_bvp_chsh > 2.825
    assert res.diag_bvp_chsh < 1.42
    assert res.slab_conservation_err < 1e-13
    assert res.twosheet_bvp_max_sig < 1e-13
    assert res.retro_adapt_sig > 0.04
    assert res.quartic_port_sig > 0.12
