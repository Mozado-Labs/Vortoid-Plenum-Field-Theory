"""Tests for Pillar 34: Analytic bevel handedness, O(3) CPT equality, conformal shear, photon UV birefringence, and core-bounce stability."""

from __future__ import annotations

import pytest
import sympy as sp

pytestmark = pytest.mark.slow

from pft5.audit_closures_and_photon_uv import (
    prove_analytic_bevel_handedness_and_o3_cpt,
    prove_conformal_shear_incompressibility_and_covariant_soliton,
    prove_isotropic_scalar_and_photon_uv_birefringence,
    prove_tolman_whittaker_and_core_bounce_radial_stability,
)


def test_analytic_bevel_handedness_and_o3_cpt() -> None:
    res = prove_analytic_bevel_handedness_and_o3_cpt()
    assert res.analytic_toroidal_mismatches == 0
    assert res.analytic_poloidal_mismatches == 0
    assert res.edge_sign_identity_holds_all_24 is True
    assert res.alternating_handedness_holds_all_24 is True
    assert res.cell_handedness_sum == 0
    assert abs(res.oriented_port_helicity_sum) < 1e-13
    assert res.o3_pitch_q_plus_residual == 0
    assert res.o3_pitch_q_minus_residual == 0
    assert res.cpt_antimatter_mass_diff == 0
    assert res.flow_reversal_eta_em_diff == 0
    assert res.cpt_charge_conjugate_eta_em_sum == 0


def test_conformal_shear_incompressibility_and_covariant_soliton() -> None:
    res = prove_conformal_shear_incompressibility_and_covariant_soliton()
    assert res.shear_volume_conservation_residual == 0
    assert res.proper_parcel_density_invariance == 1
    assert res.shear_wave_speed_ratio == 0
    assert res.comoving_triad_orthonormality_ok is True
    assert res.comoving_covariant_pitch_boosted_residual == 0
    ell_d, F_sol, c_op = sp.symbols("ell_d F_sol c_op", positive=True)
    expected_lam6 = F_sol**2 * ell_d**3 / (4 * sp.pi**2 * c_op**2)
    assert sp.simplify(res.sextic_rotor_inertia_expr - expected_lam6) == 0
    assert sp.simplify(res.sextic_eta_rot_baseline - 1 / (4 * sp.pi**4)) == 0


def test_isotropic_scalar_and_photon_uv_birefringence() -> None:
    res = prove_isotropic_scalar_and_photon_uv_birefringence()
    assert res.scalar_zeta4_100_analytic == sp.Rational(1, 9)
    assert res.scalar_zeta4_111_analytic == sp.Rational(1, 9)
    assert res.scalar_eigenmode_lambda6_check is True
    assert res.em_max_inversion_asymmetry < 1e-13
    assert res.em_birefringence_by_dir["100"] < 1e-9
    assert res.em_birefringence_by_dir["111"] < 1e-9
    assert 0.080 < res.em_zeta4_max < 0.086
    assert 0.075 < res.em_delta_zeta4_max < 0.080
    assert 9.0e-28 < res.lhaaso_photon_dk_bound_m < 9.8e-28
    assert 5.0e-32 < res.mev_grb_birefringence_dk_scale_m < 1.2e-31


def test_tolman_whittaker_and_core_bounce_radial_stability() -> None:
    res = prove_tolman_whittaker_and_core_bounce_radial_stability()
    assert res.tolman_whittaker_origin_identity_residual == 0
    assert res.central_lapses[-1] > 1.0
    assert all(b > 0.0 for b in res.binding_energies)
    assert res.all_branches_radially_stable is True
    assert min(res.min_adm_radial_eigenvalues) > 2.5
