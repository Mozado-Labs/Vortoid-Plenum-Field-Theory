"""Tests for Pillar 122: Round 32 Large-K Hoppe Crystal Elasticity -> (1,2,-4) TEGR &
Strong-Curvature DeWitt Matrix Operator Ordering (`L6.2.16`, `NG-IV.84`, & Lean 4 §14).
"""
from __future__ import annotations

import pytest

from pft5.dag_round32_large_k_hoppe_tegr_and_dewitt_closures import (
    run_round32_fast_smoke,
    verify_l6216_large_k_hoppe_tegr_and_dewitt_closure,
)


def test_round32_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §14, Sakharov link deficit, & port ratio."""
    res = run_round32_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sakharov_link_pair == -4 and res.sakharov_6field == 4
    assert abs(res.port_ratio_12413 - 0.490460) < 1e-4


@pytest.mark.slow
def test_l6216_large_k_hoppe_tegr_and_dewitt_closure() -> None:
    """Verify L6.2.16, NG-IV.84, & Lean 4 §14: diagonal/Cauchy/Sakharov link no-gos,
    S_K + SO(3) (1,2,-4) TEGR lock & 3-grid coframe p=2.00, DeWitt warped SL p=2.00 vs Jordan
    bias, and strong-curvature U(K)-covariant DeWitt matrix RK4 p=4.00 (dC < 1e-13)."""
    res = verify_l6216_large_k_hoppe_tegr_and_dewitt_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.84",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.diag_comm_norm == 0.0
    assert res.sym_cauchy_and_inertia_zero is True
    assert res.spring_n_neg == 0 and res.tegr_3d_n_neg == 1
    assert abs(res.a1_link_pair_coeff + 2.0 / 3.0) < 1e-15
    assert abs(res.a1_6field_2m_coeff - 2.0 / 3.0) < 1e-15
    assert abs(res.a1_6field_4m_coeff - 4.0 / 3.0) < 1e-15
    assert res.sym_tegr_bridge_zero is True
    assert res.rank_passive == 6 and res.rank_tegr == 3
    assert abs(res.port_ratio_12413 - 0.490460) < 1e-4
    assert 1.98 < res.coframe_p_order < 2.02 and res.coframe_err_32 < 1e-3
    assert res.sym_dewitt_zero is True
    assert 1.97 < res.dw_p_order < 2.03 and res.dw_rich_err < 1e-6
    assert res.ng84c_jordan_bias_256 > 0.15
    assert res.dw_im_H < 1e-15 and res.fd_grad_err < 1e-10
    assert res.uk_inv_err < 1e-14 and res.perm_inv_err < 1e-15
    assert res.inst_dC_err < 1e-14
    assert 3.95 < res.p_rk4_dw < 4.05
    assert res.rk4_dC_400 < 1e-13 and res.rk4_dH_400 < 1e-13
