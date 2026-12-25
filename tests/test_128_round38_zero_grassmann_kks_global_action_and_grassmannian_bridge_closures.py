"""Tests for Pillar 128: Round 38 Closure (`L6.2.21`, `NG-IV.93a/b/c`, Lean 4 §20):
Zero-Grassmann KKS Global Action, Forbidden Classical Diagonal Theorem, 4-Vortoid Local
Gauss Saturation & 1/r^2 Centrifugal Barrier, 3-Grid Gauged RK4 Evolution, & Grassmannian
Gr(N, 2N) Plucker LLL Superexchange Bridge.
"""
from __future__ import annotations

import pytest

from pft5.dag_round38_zero_grassmann_kks_global_action_and_grassmannian_bridge_closures import (
    run_round38_fast_smoke,
    verify_l6221_zero_grassmann_kks_global_action_and_grassmannian_bridge_closure,
)


def test_round38_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §20 and Plucker/Fine invariants."""
    res = run_round38_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.gr24_dim == 6 and res.gr36_dim == 20
    assert res.gr24_qubit_dim == 4 and res.gr36_qubit_dim == 8
    assert abs(res.fine_lp_bound - 2.0) < 1e-12


@pytest.mark.slow
def test_l6221_zero_grassmann_kks_global_action_and_grassmannian_bridge_closure() -> None:
    """Verify L6.2.21, NG-IV.93a/b/c, & Lean 4 §20 across all 4 analytic + numeric pillars."""
    res = verify_l6221_zero_grassmann_kks_global_action_and_grassmannian_bridge_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.93",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.kks_inf_gauge_zero is True and res.max_haar_gauge_err < 1e-14
    assert res.ha1_gauss_identity_zero is True and res.diag_entries_zero is True
    assert res.floor_violations_50 == 0 and res.min_floor_ratio_50 >= 1.0 - 1e-12
    assert res.ng93b_gauss_ok is True and res.ng93b_linear_tension_ok is True
    assert res.local_4_gauss_ok is True and res.dE_4_dr_zero is True and res.bksf_net_zero is True
    assert res.ha2_centrifugal_zero is True
    assert abs(res.ng93b_E2_at_r50 - 50.0) < 1e-12 and abs(res.local4_E4_at_r50_d1 - 2.0) < 1e-12
    assert 3.95 < res.p_rk4 < 4.05
    assert res.max_gauss_err < 2e-12 and res.max_unit_err < 1e-13
    assert res.gauge_inv_trace_err < 1e-12 and res.min_floor_ratio_dyn >= 1.0 - 1e-12
    assert res.plucker_dims == (6, 20, 70) and res.qubit_dims == (4, 8, 16)
    assert res.pure_superexchange_gap_001 > 0.0
    assert res.leak_001 < 3e-5 and res.chsh_001 > 2.8283
    assert res.p_leak > 1.995 and res.p_chsh > 1.995
    assert abs(res.ghz_m3_gr36 - 4.0) < 1e-14
    assert abs(res.fine_lp_max_chsh - 2.0) < 1e-12 and res.mc_cl_chsh <= 2.0
