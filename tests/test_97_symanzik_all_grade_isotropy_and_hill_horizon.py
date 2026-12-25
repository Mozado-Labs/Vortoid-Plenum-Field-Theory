"""Suite 97 (Milestone 56): All-Grade Lightcone Product Law, Rescaled r_1 = 2 Symanzik
Single-Lightcone All-Grade Spherical Isotropy on T_Vor, Zero-Slip Chiral Eigenmodes &
Dirac Decoupling, Nonlinear Schwarzschild Horizon Hill Pinch-Off, and Hayashi-Shirafuji Plane.
"""

from __future__ import annotations

from pft5.symanzik_all_grade_isotropy_and_hill_horizon import (
    verify_all_grade_lightcone_product_and_symanzik_isotropy,
    verify_hayashi_shirafuji_schwarzschild_plane_intersection,
    verify_nonlinear_schwarzschild_hill_pinchoff_and_core_peak,
    verify_zero_slip_chiral_laplacian_eigenmodes_and_dirac_decoupling,
)


def test_all_grade_lightcone_product_and_symanzik_isotropy() -> None:
    res = verify_all_grade_lightcone_product_and_symanzik_isotropy()
    assert res.sympy_lightcone_product_residual == 0
    assert res.max_grade_speed_law_err < 1e-5
    assert res.max_mckean_singer_det_err < 1e-12
    assert res.symanzik_hodge_stars == (24.0, 0.5, 1.0, 0.1875, 0.140625)
    assert res.symanzik_optical_gap_err < 1e-12
    assert res.symanzik_clifford_err < 1e-12
    assert res.symanzik_delta1_sixfold_degeneracy_ok is True
    assert res.symanzik_ray_singer_err_from_4096_over_9 < 1e-9
    assert res.symanzik_max_c_f_sq_err < 1e-6
    assert res.symanzik_max_zeta4_isotropy_err < 5e-5
    assert res.symanzik_r3_anisotropy_spread > 0.1


def test_zero_slip_chiral_laplacian_eigenmodes_and_dirac_decoupling() -> None:
    res = verify_zero_slip_chiral_laplacian_eigenmodes_and_dirac_decoupling()
    assert (res.st_eigenvalue, res.sp_eigenvalue, res.hv_eigenvalue) == (4.0, 4.0, 8.0)
    assert res.max_laplacian_eigen_err < 1e-14
    assert res.zero_sums_ok is True
    assert res.r3_dirac_decoupling_max_err < 1e-14
    assert res.r2_dirac_decoupling_max_err < 1e-14


def test_nonlinear_schwarzschild_hill_pinchoff_and_core_peak() -> None:
    res = verify_nonlinear_schwarzschild_hill_pinchoff_and_core_peak()
    assert res.sympy_flat_limit_residuals == (0, 0)
    assert res.sympy_horizon_R_prop_residual == 0
    assert res.sympy_horizon_r_prop_ratio_residual == 0
    assert res.sympy_horizon_r_coord_ratio_residual == 0
    assert res.sympy_horizon_vcore_residual == 0
    assert res.sympy_peak_dV_du_residual == 0
    assert res.sympy_peak_ratio_R_over_r_residual == 0
    assert res.sympy_peak_lapse_residual == 0
    assert res.sympy_peak_r_schw_over_2m_residual == 0
    assert abs(res.r_schw_over_2m_peak_numeric - (2.0 + 2.0**0.5)) < 1e-12


def test_hayashi_shirafuji_schwarzschild_plane_intersection() -> None:
    res = verify_hayashi_shirafuji_schwarzschild_plane_intersection()
    assert res.sympy_el_n_factor_residual == 0
    assert res.sympy_el_psi_factor_residual == 0
    assert res.sympy_plane_vanishing_residuals == (0, 0)
    assert res.sympy_intersection_c2_residual == 0
    assert res.sympy_intersection_c3_residual == 0
