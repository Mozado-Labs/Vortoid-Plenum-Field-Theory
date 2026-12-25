"""Tests for Pillar 121: Round 31 Repaired Wall 4 Curved-TEGR + Hoppe-Adler / BKSF Consistency
(`L6.2.15`, `NG-IV.83`, & Lean 4 §13).
"""
from __future__ import annotations

import pytest

from pft5.dag_round31_curved_tegr_hoppe_wall4_and_wep_closures import (
    run_round31_fast_smoke,
    verify_l6215_curved_tegr_hoppe_wall4_and_wep_closure,
)


def test_round31_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §13, Hurwitz d=3/9 kernel, & Vortoid wall."""
    res = run_round31_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.hurwitz_2c2_d3 == 6 and res.hurwitz_2c2_d9 == 0
    assert abs(res.r_crit_over_dK - 1.341987) < 1e-4
    assert res.dE_tidal_1m_eV < 1e-99


@pytest.mark.slow
def test_l6215_curved_tegr_hoppe_wall4_and_wep_closure() -> None:
    """Verify L6.2.15, NG-IV.83, & Lean 4 §13: zero 1-loop 1/r double-counting, repaired curved-ADM
    + shift MEP (dC/dt === 0, RK4 p=4.00), Spinar WEP (eta === 0), & unequal-lapse midpoint zero tension."""
    res = verify_l6215_curved_tegr_hoppe_wall4_and_wep_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.83",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sym_w41_zero is True
    assert res.quad_drift_32_64 < 1e-14
    assert res.c1_rich_err < 1e-10 and res.c3_rich_err < 1e-8
    assert res.diagnostic_bksf_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.bksf_spec_err < 1e-15 and res.bksf_trace_err < 1e-15
    assert abs(res.r_crit_over_dK - 1.341987) < 1e-4
    assert res.atomic_1A_shift < 1e-50
    assert res.g2_shift_single < 1e-44 and res.g2_shift_pair < 1e-44
    assert res.sym_w42_zero is True
    assert res.ng83a_fixed_lapse_dC > 0.05
    assert res.ng83b_naive_im_H > 1e-2 and res.ng83b_naive_nonherm_vel > 1e-2
    assert res.rep_im_H < 1e-15 and res.fd_grad_err < 1e-10
    assert res.uk_inv_err < 1e-14 and res.inst_dC_err < 1e-14
    assert 3.95 < res.p_rk4_curved_adm < 4.05
    assert res.rk4_dC_400 < 1e-13 and res.rk4_dH_400 < 1e-13
    assert res.sym_wep_zero is True
    assert res.spinar_wep_cov_err < 1e-15 and res.ng83c_wep_wrong_err > 0.20
    assert res.empty_vac_energy < 1e-30
    assert res.sym_w43_zero is True
    assert res.dyn_N_midpoint_err < 1e-12 and res.dyn_N_w_shift < 1e-14
    assert res.trap_trans_break > 1.0 and res.trap_d2_dw2 > 0.5
    assert res.dE_tidal_1m_eV < 1e-99 and abs(res.tidal_slope + 1.0) < 1e-12
    assert 4.0e-11 < res.dPhi_over_c2_leo < 6.0e-11
    assert 1.0e-3 < res.dphi_bell_leo < 2.0e-3
