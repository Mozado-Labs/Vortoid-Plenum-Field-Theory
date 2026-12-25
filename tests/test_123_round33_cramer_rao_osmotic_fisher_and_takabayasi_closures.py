"""Tests for Pillar 123: Round 33 Cramér-Rao / Biot-Savart Osmotic Fisher Lock,
Single-Substrate BCC Madelung Bijection (R27-2), & Takabayasi-Liouville Classical Boundary
(`L6.2.17`, `NG-IV.85`, & Lean 4 §15).
"""
from __future__ import annotations

import pytest

from pft5.dag_round33_cramer_rao_osmotic_fisher_and_takabayasi_closures import (
    run_round33_fast_smoke,
    verify_l6217_cramer_rao_osmotic_fisher_and_takabayasi_closure,
)


def test_round33_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §15, BCC DoF bijection, & Takabayasi nodal witness."""
    res = run_round33_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.dof_psi_128 == 254 and res.dof_madelung_128 == 254
    assert res.n2_unit_defect == 2
    assert abs(res.tak_eig_eps1 + 3.0) < 1e-15
    assert abs(res.tak_eig_eps01 + 399.0) < 1e-12


@pytest.mark.slow
def test_l6217_cramer_rao_osmotic_fisher_and_takabayasi_closure() -> None:
    """Verify L6.2.17, NG-IV.85, R27-2, & Lean 4 §15: Biot-Savart D_VPFT = Gamma_0/(4 pi),
    Cramer-Rao/additivity/universality, 128-site BCC Madelung bijection & 3-grid p=2.00 Fisher
    convergence, NG-IV.85a/b/c classical obstructions, and DIAGNOSTIC_COMPARISON_MODEL 3-grid
    local collision entanglement (p=1.98, 1-Tr(rho_A^2)=0.34, post-sep no-signaling < 1e-14)."""
    res = verify_l6217_cramer_rao_osmotic_fisher_and_takabayasi_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.85",)
    assert res.diagnostic_models_used == ("2D_FD2_STRANG_LOCAL_COLLISION_ENTANGLEMENT_BENCHMARK",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.sym_part1_zero is True
    assert res.n2_unit_defect == 2
    assert res.n_sites == 128 and res.n_edges == 512 and res.n_chords == 385
    assert res.dof_psi == 254 and res.dof_madelung == 254
    assert res.bcc_split_err < 1e-14
    assert res.bcc_chord_err < 1e-14
    assert res.bcc_recon_err < 1e-14
    assert 1.99 < res.p_fisher_bcc < 2.01 and res.fisher_err_256 < 5e-5
    assert res.sym_part2_zero is True
    assert res.ng85a_d12_p2_shift > 1e-2 and res.ng85a_d12_var_shift > 1e-2
    assert res.ng85a_d0_p2_shift < 1e-15 and res.ng85a_d0_var_shift < 1e-15
    assert res.ng85b_uv_growth_k16 > 1e5
    assert abs(res.tak_eig_eps1 + 3.0) < 1e-15 and abs(res.tak_eig_eps01 + 399.0) < 1e-12
    assert res.cl_jeans_min_eig > 0.3
    assert 1.97 < res.p_collision < 2.03 and res.collision_e2 < 1e-2
    assert res.unitarity_err < 1e-13
    assert abs(res.purity_0 - 1.0) < 1e-14 and res.wing_curv_0 < 1e-12
    assert res.entanglement_1_minus_purity > 0.30 and res.wing_curv_T > 2.0
    assert res.post_sep_nosig_err < 1e-14
