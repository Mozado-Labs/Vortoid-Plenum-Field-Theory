"""Tests for Round 44: VPFT-0 Normalized Symmetric-Monoidal Unitary Functor
(`L0.0.2_VPFT0_FINITE_UNITARY_GLUING_AXIOM`), `NG-IV.99a/b/c`, & Graduation of
`L6.9.1_OPEN_BORN_BELL` (`CERTIFIED_BU`, Lean 4 §26).
"""
from __future__ import annotations

import math

import pytest

from pft5.dag_round44_vpft0_functorial_axiom_and_born_bell_closures import (
    run_round44_fast_smoke,
    verify_l691_vpft0_functorial_axiom_and_born_bell_closure,
)


def test_round44_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) smoke test certifying Lean 4 §26 & Pillar 1 SymPy identities."""
    res = run_round44_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 28
    assert res.p1_passed is True
    assert res.d3_unique_ok is True
    assert res.chern_ok is True
    assert res.k1_bipartite_ok is True


@pytest.mark.slow
def test_l691_vpft0_functorial_axiom_and_born_bell_graduation_closure() -> None:
    """Full Round 44 verification certifying L0.0.2 (VPFT-0), NG-IV.99a/b/c, & L6.9.1 graduation."""
    res = verify_l691_vpft0_functorial_axiom_and_born_bell_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.99a", "NG-IV.99b", "NG-IV.99c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 28

    # Pillar 1: U(1) gluing, d=3 wall lock, & S^2_{mn} Weil-Dirac Chern integrality
    assert res.p1_passed is True
    assert res.unitary_forces_nu_zero is True
    assert res.stokes_closure_ok is True
    assert res.d3_unique_ok is True
    assert res.chern_ok is True
    assert res.k1_bipartite_ok is True
    assert res.odd_k_solutions == 0

    # Pillar 2: Matsubara super-partition unity, V^{7/3} vs V^1, & NG-IV.99a/b/c
    assert res.p2_passed is True
    assert res.p2_sym_ok is True
    assert 2.31 < res.p_all_8_10 < 2.36
    assert abs(res.p_nn_8_10 - 1.0) < 1e-14
    assert res.nn_density_spread < 1e-13
    assert res.p_rk4_smooth > 3.98
    assert res.p_rk4_cusp < 2.5
    assert res.ct_r0_shift > 0.5
    assert res.ct_r005_static > 8.0
    assert abs(res.susy_r0_static) < 1e-10
    assert res.susy_dyn_drift < 1e-4

    # Pillar 3: S^2/Gr(M,2M) Plucker projection, 3-grid AFS Bell evolution, & stationary phase
    assert res.p3_passed is True
    assert res.liouville_id_err < 1e-14
    assert res.berezin_sym_err < 1e-14
    assert abs(res.ghz_m3 - 4.0) < 1e-14
    assert res.ghz_1body_err < 1e-14
    assert res.chsh_init <= 2.0 + 1e-12
    assert abs(res.chsh_exact - 2.0 * math.sqrt(2.0)) < 1e-14
    assert res.afs_err_128 < res.afs_err_64 < res.afs_err_32
    assert 0.95 < res.p_afs_32_64 < 1.10
    assert 0.95 < res.p_afs_64_128 < 1.10
    assert res.afs_chsh_128 > 2.82
    assert res.afs_sig_128 < 1e-14
    assert res.sp_err_128 < res.sp_err_64 < res.sp_err_32 < res.sp_err_16
    assert 0.95 < res.p_sp_32_64 < 1.05
    assert 0.95 < res.p_sp_64_128 < 1.05
    assert res.sp_err_128 < 1e-2
