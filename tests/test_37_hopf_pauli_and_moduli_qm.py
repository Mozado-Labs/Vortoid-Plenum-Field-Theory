"""Tests for Pillar 37: Hopf-Takabayasi spinor linearization, Wallstrom lock, moduli QM, and Dirac-Kahler cochains."""

from __future__ import annotations

import math

import sympy as sp

from pft5.hopf_pauli_and_moduli_qm import (
    analyze_stochastic_kelvin_bath_and_born_equilibration,
    prove_discrete_dirac_kahler_and_compact_haar_partition,
    prove_hopf_takabayasi_pauli_and_wallstrom_lock,
    prove_rasetti_regge_symplectic_and_moduli_entanglement,
)


def test_hopf_takabayasi_pauli_and_wallstrom_lock() -> None:
    res = prove_hopf_takabayasi_pauli_and_wallstrom_lock()
    assert res.hurwitz_fierz_hopf_polynomial_residual == 0
    assert res.spin_norm_polynomial_residual == 0
    assert res.madelung_fisher_kinetic_residual == 0
    assert res.hopf_potential_euler_residual == 0
    assert res.mermin_ho_curl_residual == 0
    assert res.wallstrom_max_loop_error < 1e-10
    for q_sk in (1, 2, -1):
        assert abs(res.wallstrom_loop_integrals_over_2pi[q_sk] - q_sk) < 1e-10
        assert abs(res.wallstrom_skyrmion_disk_integrals[q_sk] - q_sk) < 5e-2
    assert res.pde_grid_points == 64
    assert res.pde_max_spinor_diff < 1e-13
    assert res.pde_max_density_diff < 1e-12
    assert res.pde_max_spin_diff < 1e-12
    assert res.pde_max_s3_norm_drift < 1e-12


def test_rasetti_regge_symplectic_and_moduli_entanglement() -> None:
    res = prove_rasetti_regge_symplectic_and_moduli_entanglement()
    assert res.rasetti_regge_conjugate_differential_residual == 0
    assert res.voronoi_cell_volume_coeff == sp.Rational(16, 3)
    assert sp.simplify(res.horn_axial_eta_hbar_exact - 2 * sp.pi * (3 - 2 * sp.sqrt(2))) == 0
    assert abs(res.horn_axial_eta_hbar_float - 1.0780241689052945) < 1e-12
    assert res.radial_baryon_moduli_integral_over_pi == sp.Rational(3, 8)
    assert sp.simplify(res.q1_z_rotation_kahler_inertia - 1 / (4 * sp.pi**2)) == 0
    assert sp.simplify(res.q2_coincidence_kahler_metric_g_ww - 1 / sp.pi**2) == 0
    assert res.q2_lam_over_cc_ratio_max_err < 1e-12
    for c_val in (0.5, 1.0, 2.0):
        g_cc, g_ll = res.q2_quadrature_g_cc_and_g_lam[c_val]
        assert g_cc > 0.0 and g_ll > 0.0
    assert abs(res.m2_singlet_exchange_eigenvalue + 1.0) < 1e-13
    assert res.m2_singlet_energy < min(res.m2_triplet_energies)
    assert sp.simplify(res.m2_chsh_value_sym - 2 * sp.sqrt(2)) == 0
    assert res.m2_no_signaling_marginal == sp.Rational(1, 2)


def test_discrete_dirac_kahler_and_compact_haar_partition() -> None:
    res = prove_discrete_dirac_kahler_and_compact_haar_partition()
    assert res.gp_complex_dim == 84
    assert res.gp_max_d1_d0_err < 1e-14
    assert res.gp_max_skew_adjoint_err < 1e-14
    assert res.gp_max_dk_square_hodge_err < 1e-14
    assert res.vor_cell_counts == (2, 14, 24, 12)
    assert res.vor_euler_characteristic == 0
    assert res.vor_betti_numbers == (1, 3, 3, 1)
    assert res.vor_max_d1_d0_err < 1e-14
    assert res.vor_max_d2_d1_err < 1e-14
    assert res.vor_max_dk_square_hodge_err < 1e-14
    assert res.s3_haar_normalization_err < 1e-13
    assert res.u1_lorentzian_bessel_err < 1e-12
    assert res.u1_euclidean_bessel_err < 1e-12


def test_stochastic_kelvin_bath_and_born_equilibration() -> None:
    res = analyze_stochastic_kelvin_bath_and_born_equilibration()
    assert res.nelson_fisher_energy_residual == 0
    assert res.matched_diffusivity_coeff == sp.Rational(1, 2)
    assert res.fine_mass_conservation_err < 5e-3
    assert res.coarse_h_initial > 0.0
    assert res.coarse_h_final > 0.0
    assert res.coarse_h_decreased_monotonically is True
    assert res.coarse_h_reduction_ratio < 0.5
