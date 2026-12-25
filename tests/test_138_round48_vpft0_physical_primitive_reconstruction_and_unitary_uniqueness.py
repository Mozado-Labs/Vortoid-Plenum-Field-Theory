"""Tests for Round 48: Physical Primitive Reconstruction of `VPFT-0` (`L0.0.2` Adjusted
+ `L0.0.3_VPFT0_UNITARY_COMPLEX_RECONSTRUCTION_FROM_REVERSIBILITY_AND_LOCAL_TOMOGRAPHY`
`CERTIFIED_BU`), `NG-IV.103a/b/c`, & Core Lean 4 §30.
"""
from __future__ import annotations

import math
import pytest

from pft5.dag_round48_vpft0_physical_primitive_reconstruction_and_unitary_uniqueness import (
    verify_round48_fast_smoke,
    verify_round48_vpft0_physical_primitive_reconstruction,
)


def test_round48_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) smoke test certifying Lean 4 §30, simplex/JvNW identities, & real-R^16 CHSH."""
    res = verify_round48_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 32
    assert res.sym_ok is True
    assert res.sym_master_functor_bridge_ok is True
    assert res.monoidal_bridge_err < 1.0e-14
    assert res.ghost_local_diff < 1.0e-15
    assert abs(res.ghost_trace_dist - 1.0) < 1.0e-14
    assert abs(res.chsh_explicit - 2.0 * math.sqrt(2.0)) < 1.0e-14
    assert res.chsh_err < 1.0e-14


@pytest.mark.slow
def test_l003_vpft0_physical_primitive_reconstruction_and_unitary_uniqueness_closure() -> None:
    """Full Round 48 4-pillar verification certifying adjusted L0.0.2 & L0.0.3 (CERTIFIED_BU)."""
    res = verify_round48_vpft0_physical_primitive_reconstruction()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.103a", "NG-IV.103b", "NG-IV.103c")
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axiom_print_count >= 32
    assert res.sym_ok is True
    assert res.sym_master_functor_bridge_ok is True
    assert res.monoidal_bridge_err < 1.0e-14

    # Pillar 1 (NG-IV.103a: Classical simplex connected-automorphism freezing & purity contraction)
    assert res.p1_passed is True
    assert res.p1_rev_dims_all_zero is True
    assert res.p1_max_vertex_purity_rate <= -1.999999
    assert res.p1_max_step_purity < 0.80
    assert res.p1_cuboctahedron_max_step_purity < 0.80
    assert res.p1_sodalite_max_step_purity < 0.80

    # Pillar 2 (NG-IV.103b: JvNW/Hurwitz tomographic uniqueness & explicit real-QM ghost)
    assert res.p2_passed is True
    assert res.p2_ghost_local_diff < 1.0e-15
    assert abs(res.p2_ghost_trace_dist - 1.0) < 1.0e-14
    assert res.p2_oct_norm_err < 1.0e-13
    assert abs(res.p2_oct_assoc_norm - 2.0) < 1.0e-14
    assert res.p2_max_complex_gram_err < 1.0e-13
    assert res.p2_complex_rank_2x2 == 16
    assert res.p2_complex_rank_3x3 == 81

    # Pillar 3 (NG-IV.103c: Generalized Bloch-ball B^D collapse vs D=3 Levi-Civita su(4) closure)
    assert res.p3_passed is True
    assert res.p3_max_tang_err < 1.0e-14
    assert res.p3_min_non3_leak > 1.15
    assert res.p3_d4_sd_leak > 4.0
    assert res.p3_d7_leak > 1.70
    assert res.p3_max_bch_prob_non3 < -0.025
    assert res.p3_d3_su4_rank == 15
    assert res.p3_d3_su4_closure_leak < 1.0e-14

    # Pillar 4 (Real-R^16 Tsirelson CHSH, Wigner-Bargmann-Stone U(1), & 4-primitive independence)
    assert res.p4_passed is True
    assert res.p4_norm0_err < 1.0e-14
    assert res.p4_purity_err < 1.0e-14
    assert res.p4_marg_err < 1.0e-14
    assert res.p4_min_joint_prob >= -1.0e-14
    assert abs(res.p4_chsh_horodecki - 2.0 * math.sqrt(2.0)) < 1.0e-14
    assert abs(res.p4_chsh_explicit - 2.0 * math.sqrt(2.0)) < 1.0e-14
    assert res.p4_chsh_err < 1.0e-14
    assert 0.99 < res.p4_stone_dt_order < 1.01
    assert res.p4_nc_ray_prob_err < 1.0e-14
    assert res.p4_independence_ok is True
    assert res.p4_countermodel_count == 6
