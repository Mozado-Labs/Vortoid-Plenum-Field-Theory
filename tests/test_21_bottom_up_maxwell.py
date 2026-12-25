"""Tests for bottom-up emergence of U(1) gauge symmetry and Maxwell electrodynamics from G_P."""

from __future__ import annotations

import sympy as sp

from pft5.bottom_up_maxwell import prove_bottom_up_u1_maxwell_from_port_complex


def test_bottom_up_u1_maxwell_from_48_route_port_complex() -> None:
    res = prove_bottom_up_u1_maxwell_from_port_complex()
    R, r, h, c_op, r_sep = sp.symbols("R r h c_op r_sep", positive=True)
    q1, q2 = sp.symbols("q_1 q_2", real=True)

    assert res.n_ports == 24
    assert res.n_routes == 48
    assert res.n_faces == 12
    assert res.d1_d0_max_abs == 0
    assert res.d1_d0_bloch_max_err < 1e-14

    assert res.stokes_transverse_error_sym == 0
    assert sp.simplify(res.stokes_area_magnitude_sym - 2 * (R + r / sp.sqrt(2)) ** 2) == 0
    assert res.stokes_vector_alignment_err < 1e-13
    assert res.route_second_moment_err_sym == 0
    assert sp.simplify(res.emergent_c_em_sym - c_op) == 0

    assert res.bloch_longitudinal_max_eigenvalue < 1e-12
    for v_sq in res.bloch_transverse_speed_sq_by_dir.values():
        assert abs(v_sq - 1.0) < 1e-6
    assert res.bloch_transverse_anisotropy < 1e-7

    # Coulomb inverse-square law sign check
    assert sp.simplify(res.coulomb_force_expr - q1 * q2 / (4 * sp.pi * res.effective_permittivity_sym * r_sep**2)) == 0
