"""Tests for Module 31: Closed-form BPS nucleon radii/magnetic ratio & Dirac Hydrogen Z>137 regularity."""

import sympy as sp

from pft5.nucleon_observables_and_dirac_hydrogen import (
    prove_bps_nucleon_radii_and_magnetic_ratio,
    prove_dirac_hydrogen_fine_structure_and_origin_regularity,
)


def test_bps_nucleon_radii_and_magnetic_ratio():
    res = prove_bps_nucleon_radii_and_magnetic_ratio()
    w4, eta_rot = sp.symbols("w_4 eta_rot", positive=True)
    assert res.isoscalar_r2_over_ell2 == 3
    assert res.sextic_isovector_r2_over_ell2 == 1
    assert res.sextic_neutron_r2_over_ell2 == 1
    assert res.quartic_isovector_r2_over_ell2 == 5
    assert sp.simplify(res.mixed_proton_r2_sym - (2 + 2 * w4)) == 0
    assert sp.simplify(res.mixed_neutron_r2_sym - (1 - 2 * w4)) == 0
    assert 0.70 < res.w4_for_pdg_neutron_ratio < 0.85
    assert sp.simplify(res.x_m_virial_expr - sp.Rational(7, 12) / (sp.pi**4 * eta_rot)) == 0
    assert abs(res.eta_rot_for_skyrme_3_2 - 35.0 / (12.0 * 3.141592653589793**4)) < 1e-12
    assert 0.25 < res.bare_core_proton_radius_fm < 0.45


def test_dirac_hydrogen_fine_structure_and_origin_regularity():
    res = prove_dirac_hydrogen_fine_structure_and_origin_regularity()
    kap = sp.Symbol("kappa", real=True)
    assert set(res.vpft_indicial_roots) == {-kap, kap}
    assert res.vpft_1s_density_power == 0
    assert res.superheavy_z150_coulomb_imaginary is True
    assert res.superheavy_z150_vpft_real_regular is True
    assert res.fine_structure_rel_diff < 0.003
