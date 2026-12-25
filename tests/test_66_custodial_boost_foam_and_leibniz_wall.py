"""Tests for Pillar 66 (Milestone 24): Dynamical 4-Supercharge / 4D Simplicial Foam
Custodial Boost versus Lattice Leibniz Obstruction (`EXP.UV.CUSTODIAL_BOOST_FOAM_AND_LEIBNIZ_WALL`).
"""

from __future__ import annotations

import math

import pytest

from pft5.custodial_boost_foam_and_leibniz_wall import (
    verify_4d_f4_24cell_hyperdisphenoid_wick_lock_and_scorecard,
    verify_leibniz_ward_slac_and_overlap_obstructions,
    verify_rg_ir_attractor_insufficiency_and_twisted_orbifold_4susy,
    verify_simplicial_ecr_spinor_boost_invariance_and_causal_sprinkling_wall,
)


def test_leibniz_ward_slac_and_overlap_obstructions() -> None:
    res = verify_leibniz_ward_slac_and_overlap_obstructions()
    for radius in (1, 2, 3, 4, 6):
        assert res.symanzik_deriv_zero_err[radius] < 1e-13
        assert res.symanzik_l2_orthogonality_err[radius] < 1e-12
        assert res.symanzik_max_leibniz_defect[radius] > 2.0
    assert res.minimax_r4_ir_leibniz_defect >= 1.0 > 0.5
    assert res.slac_localization_moment_by_n[256] == 256.0
    assert res.slac_interior_defect_n512 < 0.05
    assert abs(res.slac_umklapp_jump_n512 - 2.0 * math.pi) < 0.15
    assert res.ward_continuum_max_residual < 1e-14
    assert res.ward_nonlocked_c_gamma_sq < 0.99
    assert res.dec_3d_ward_discrete_residual < 1e-14
    assert res.overlap_gw_max_residual < 1e-13
    assert res.overlap_1loop_delta_c_over_c > 2.0e-4 > res.experimental_cps_limit


@pytest.mark.slow
def test_simplicial_ecr_spinor_boost_invariance_and_causal_sprinkling_wall() -> None:
    res = verify_simplicial_ecr_spinor_boost_invariance_and_causal_sprinkling_wall()
    assert res.n_simplices == 10
    assert res.n_random_gauges == 10
    assert res.clifford_anticomm_err < 1e-14
    assert res.spinor_metric_equivariance_err < 1e-13
    assert res.vector_lorentz_equivariance_err < 1e-13
    assert res.max_ecr_boost_err < 1e-13
    assert res.max_dirac_boost_err < 1e-13
    assert res.max_scalar_boost_err < 1e-13
    assert res.max_total_action_boost_err < 1e-13
    assert res.sprinkling_mean_degree[-1] > 1.0e6
    assert abs(res.sprinkling_loglog_slope - 2.0) < 0.05
    assert abs(res.sprinkling_mc_degree_tcut40 - res.sprinkling_mean_degree[1]) / res.sprinkling_mean_degree[1] < 0.15


@pytest.mark.slow
def test_rg_ir_attractor_insufficiency_and_twisted_orbifold_4susy() -> None:
    res = verify_rg_ir_attractor_insufficiency_and_twisted_orbifold_4susy()
    assert 0.80 < res.rg_qed_ir_factor < 0.92
    assert 0.01 < res.rg_sm_lr_ir_factor < 0.10
    assert res.rg_gamma_crit > 1.2
    assert res.orbifold_max_q_sq_err < 1e-15
    assert res.orbifold_leibniz_defect_required == 0.0
    assert res.orbifold_a3_star_isotropy_err < 1e-15
    assert res.orbifold_a4_star_isotropy_err < 1e-15
    assert 4.0 < res.ms_star_pure3d_tev < 5.5
    assert 1.5e9 < res.m_ext_max_gev < 3.0e9
    assert res.soft_broken_4susy_cps_bound < 1.0e-30


@pytest.mark.slow
def test_4d_f4_24cell_hyperdisphenoid_wick_lock_and_scorecard() -> None:
    res = verify_4d_f4_24cell_hyperdisphenoid_wick_lock_and_scorecard()
    assert res.total_d4_neighbors == 24
    assert res.spatial_kelvin_bevels == 12
    assert res.null_45deg_steps == 12
    assert res.rank2_isotropy_err < 1e-15
    assert res.rank4_isotropy_err < 1e-15
    assert res.o_p6_liv_18tev < 1.0e-58
    assert res.bz4d_1loop_cps_err < 1e-15
    assert res.bz4d_aether_ctheta_err < 1e-15
    assert res.os_transfer_ir_b0 == 3.0
    assert abs(res.os_transfer_pi_half - 2.0) < 1e-14
    assert res.os_transfer_bz_corner == -3.0
    assert len(res.scorecard_models) == 6
    assert len(res.scorecard_criteria) == 6
    assert res.u5_uv_gates_passed == 5
    assert res.u6_uv_gates_passed == 5
    assert res.u6_total_gates_passed == 5
