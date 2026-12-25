"""Tests for Pillar 119: Round 29 Interstitial Space & Fluid Motion Closures
(`L2.2.6` + `NG-IV.78`, `L2.2.7` + `NG-IV.79`, and `L6.2.13` + `NG-IV.80` + Lean 4 §11).
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round29_interstitial_hydro_t1_and_bksf_hoppe_closures import (
    run_round29_fast_smoke,
    verify_l226_interstitial_pore_fsi_cavitation_and_roller_bearing,
    verify_l227_t1_saddle_jumps_and_squeeze_film_backflow,
    verify_l6213_bksf_hoppe_bosonization_and_clifford_spinar,
)


def test_round29_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §11 + exact Horn/T1/Clifford invariants."""
    res = run_round29_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert abs(res.phi_int_horn - 0.7369708) < 1e-6
    assert res.t1_golden_res < 1e-14
    assert res.cliff_err < 1e-14
    assert res.N_logical_bksf > 2.9e182


@pytest.mark.slow
def test_l226_interstitial_pore_fsi_cavitation_and_roller_bearing() -> None:
    """Verify L2.2.6 & NG-IV.78: 3D interstitial pore percolation/tortuosity, KH blow-up vs
    L0.4.3 Bernoulli 4-form interfacial tension, Stuart cat's-eye, & 44-band optical Bose tau_R(T)."""
    res = verify_l226_interstitial_pore_fsi_cavitation_and_roller_bearing()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.78",)
    assert abs(res.phi_horn - 0.2630292) < 1e-6
    assert abs(res.phi_int_horn - 0.7369708) < 1e-6
    assert abs(res.phi_int_l211 - 0.8284083) < 1e-6
    assert abs(res.d_cusp_exact - (2.0 - math.sqrt(2.0))) < 1e-14
    assert res.all_single_percolating is True
    assert res.pore_oh_err < 1e-12
    assert res.pore_drift_24_32 < 0.015
    assert res.pore_tau_32 > 1.0 and res.pore_tau_sharp32 > 1.0
    assert res.fsi_sym_all_zero is True
    assert 1.95 < res.bvp_p < 2.05
    assert res.cav_margin > 1.5
    assert res.lin_parseval_err < 1e-4
    assert res.kh_m3_over_m1 > 10.0
    assert res.We_stable < 2.0 * math.pi
    assert 3.95 < res.p_rk4_sheet < 4.05
    assert res.sheet_dE < 1e-8
    assert res.stuart_sym_zero is True
    assert res.bose_quad_drift < 1e-10
    assert 1.0 < res.bose_exp_slope < 1.35
    assert res.cmb_log10_freezeout < -1e23
    assert res.landau_err_z5 < 1e-13
    assert res.zeta_over_w_tauR_z5 > 0.0
    assert res.c_IS2_z5 < 1.0 / 3.0
    assert res.nr_2term_rel_err_z30 < 2e-2


@pytest.mark.slow
def test_l227_t1_saddle_jumps_and_squeeze_film_backflow() -> None:
    """Verify L2.2.7 & NG-IV.79: 3D strained Kelvin T1 swap, Kramers jumps, classical T1 Bell LP
    no-go vs DIAGNOSTIC J_xy, 4-grid squeeze-film added mass, R^-3 dipole inductance, & Magnus holonomy."""
    res = verify_l227_t1_saddle_jumps_and_squeeze_film_backflow()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.79",)
    assert res.t1_vol_err < 1e-13
    assert res.t1_area_err < 1e-12
    assert res.t1_delta_A > 0.04
    assert 3.95 < res.t1_rk4_p < 4.05
    assert 0.85 < res.t1_kramers_slope < 1.15
    assert res.t1_kramers_r2 > 0.99
    assert res.ng79_classical_S <= 2.0 + 1e-12
    assert res.ng79_classical_Nneg < 1e-12
    assert res.ng79_classical_sig < 1e-14
    assert res.diagnostic_jxy_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert abs(res.diagnostic_jxy_S - 2.0 * math.sqrt(2.0)) < 1e-13
    assert res.m_add_oh_err < 1e-12
    assert res.m_add_drift_32_40 < 0.02
    assert 1.7 < res.m_add_p < 2.4
    assert res.m_add_rich_err < 0.005
    assert -3.08 < res.dipole_slope < -2.92
    assert abs(res.dipole_lt_ratio + 2.0) < 0.05
    assert res.holonomy_err_256 < 1e-10


@pytest.mark.slow
def test_l6213_bksf_hoppe_bosonization_and_clifford_spinar() -> None:
    """Verify L6.2.13, NG-IV.80, & Lean 4 §11: zero-Grassmann K_4 BKSF-Hoppe tension cancellation,
    NG-IV.80 Perron-Frobenius obstruction, & SO(3) x U(4) Clifford-Jordan 18 -> 0 Floquet stabilization."""
    res = verify_l6213_bksf_hoppe_bosonization_and_clifford_spinar()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.80",)
    assert res.bksf_hilbert_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.k4_car_err < 1e-13
    assert res.k4_bianchi_err < 1e-13
    assert res.bksf_spec_err < 1e-13
    assert res.max_zpe_err < 1e-13
    assert res.max_tension_err < 1e-13
    assert res.N_max_fund == 606
    assert res.N_logical_bksf > 2.9e182
    assert abs(res.ng80_cl_anticomm_min - 16.0) < 1e-12
    assert res.ng80_pf_min_entry > 0.10
    assert res.ng80_bksf_min_real_amp < -0.10
    assert res.cliff_grad_err < 1e-9
    assert res.cliff_orbit_V_err < 1e-14
    assert res.cliff_orbit_F_err < 1e-14
    assert res.cliff_so3_u4_err < 1e-14
    assert 1.95 < res.cliff_sv_p < 2.05
    assert res.cliff_max_dC < 1e-13
    assert res.base_n_unstable == 18 and res.base_max_mod > 50.0 and res.base_det_err < 1e-6
    assert res.stab_n_unstable == 0 and abs(res.stab_max_mod - 1.0) < 1e-5 and res.stab_det_err < 1e-8
    assert res.r2_drift_50 < 1e-3 and res.dC_50 < 1e-12
