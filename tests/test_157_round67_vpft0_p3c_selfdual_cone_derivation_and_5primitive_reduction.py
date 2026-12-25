"""Wave 7 / Round 67 Pytest Suite: Deriving VPFT-0 `(P3c)` Cone Self-Duality,
No-Restriction Effect Completeness, & Subspace Equivalence from 5 Physical
Primitives `{P1, P2, P3a, P3b, P4}` (`L0.0.4` `CERTIFIED_BU`, `NG-IV.122a/b/c`,
Core Lean 4 §49).
"""
from __future__ import annotations

import pytest

from pft5.dag_round67_vpft0_p3c_selfdual_cone_derivation_and_5primitive_reduction import (
    audit_round67_fast_smoke,
    audit_round67_vpft0_p3c_derivation_and_5primitive_closure,
)


def test_round67_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) algebraic smoke check for L0.0.4 + Lean 4 §49 structural lock."""
    res = audit_round67_fast_smoke()
    assert res.passed_all_assertions
    assert res.primitive_count == 5
    assert res.countermodel_count == 5
    assert res.independence_matrix_ok
    assert res.sym_pin_ok
    assert res.max_haar_inv_err < 1e-13
    assert res.max_dual_cone_err < 1e-13
    assert res.b3_max_face_dim == 0
    assert res.rp2_dim_minus == 2
    assert res.cp2_dim_minus == 3
    assert res.lean_decl_present
    assert res.lean_zero_sorry
    assert res.lean_axiom_print_count >= 51


@pytest.mark.slow
def test_l004_vpft0_p3c_selfdual_cone_derivation_and_5primitive_reduction_closure() -> None:
    """Full 4-pillar Wave 7 / Round 67 closure + offline Lean 4 v4.28.0 compile check."""
    res = audit_round67_vpft0_p3c_derivation_and_5primitive_closure(
        check_lean_compile=True
    )
    assert res.passed_all_assertions
    assert res.nogo_ids_closed == ("NG-IV.122a", "NG-IV.122b", "NG-IV.122c")
    assert res.primitive_count == 5
    assert res.countermodel_count == 5
    assert res.independence_matrix_ok

    # Pillar 1: Weyl-Haar + antipodal pinning => self-dual effect cone vs NG-IV.122a
    assert res.p1_sym_pin_ok
    assert res.p1_max_haar_inv_err < 1e-13
    assert res.p1_max_sphere_disp < 1e-13
    assert res.p1_max_dual_cone_err < 1e-13
    assert res.p1_sq_selfdual_violation < -0.99
    assert res.p1_boxworld_no_spd_selfdual_ok
    assert res.p1_l4_satisfies_p2_and_non_selfdual_ok
    assert abs(res.p1_polar_p_max - 0.80) < 1e-12
    assert abs(res.p1_restricted_cov_violation - 0.20) < 1e-14

    # Pillar 2: NG-IV.122b simultaneous-encoding & proper-orbit foils vs B^3
    assert res.p2_central_sym_cap_two_sym_ok
    assert res.p2_cyl_dim_plus == 2
    assert res.p2_cyl_incompatible_2bit_ok
    assert res.p2_t2_dim_plus == 2
    assert res.p2_t2_incompatible_2bit_ok
    assert res.p2_rp2_dim_minus == 2
    assert res.p2_cp2_dim_minus == 3
    assert res.p2_b3_max_face_dim == 0
    assert res.p2_b3_max_hs_err < 1e-14

    # Pillar 3: Pairwise su(4) -> su(2^n), Herm_+(C^K) self-duality, Subspace Equivalence vs NG-IV.122c
    assert res.p3_su_ranks == {2: 3, 4: 15, 8: 63}
    assert res.p3_max_lie_closure_res < 1e-12
    assert res.p3_max_rayleigh_err < 1e-13
    assert res.p3_max_kv_homog_err < 1e-13
    for m_rank in (2, 3, 4, 5, 6, 7):
        assert res.p3_subspace_face_dims[m_rank] == m_rank * m_rank
        assert res.p3_subspace_stab_ranks[m_rank] == m_rank * m_rank - 1
    assert res.p3_max_subspace_iso_err < 1e-13
    assert res.p3_sep_span_rank == 16
    assert abs(res.p3_singlet_swap_val - (-1.0)) < 1e-14
    assert res.p3_local_sep_aut_dim == 6

    # Pillar 4: 5x5 independence + live Lean 4 §49 [propext]-only compilation
    assert res.p4_rebit_dim_excess == 1
    assert res.p4_rebit_local_diff < 1e-15
    assert abs(res.p4_rebit_trace_dist - 1.0) < 1e-14
    assert res.p4_vac_amplitude < 0.01
    assert res.lean_decl_present
    assert res.lean_zero_sorry
    assert res.lean_axiom_print_count >= 51
    assert res.lean_compiled
    assert res.lean_propext_only
