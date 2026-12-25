"""Tests for Pillar 1: Base continuum action audit and PFT 5.0 fluid-vortex refactor."""

from __future__ import annotations

import math

import sympy as sp

from pft5.base_action import (
    verify_legacy_five_field_obstructions,
    verify_model_b1_sdiff_fluid_plenum,
    verify_model_b2_s3_hopf_vortex,
    verify_operational_lorentz_contraction,
)


def test_legacy_five_field_obstructions() -> None:
    res = verify_legacy_five_field_obstructions()
    sigma_e, ell = sp.symbols("sigma_e ell", positive=True)
    r, t = sp.symbols("r t", positive=True, real=True)
    Omega = sp.Function("Omega")(r)

    # 1. Irremovable vacuum enthalpy prestress rho_e + p_e = sigma_e * ell^2 > 0
    assert sp.simplify(res.vacuum_enthalpy_sum - sigma_e * ell**2) == 0

    # 2. Steady differential vortex is incompressible (det DX = 1) yet winds up shear as t^2
    assert res.vortex_det_grad_x == 1
    assert sp.simplify(res.vortex_frobenius_norm_sq - (3 + r**2 * sp.diff(Omega, r) ** 2 * t**2)) == 0

    # 3. Undensitized potential -U fails g_op boost covariance whenever 4*alpha + beta != 0
    assert res.boost_potential_defect != 0


def test_model_b1_sdiff_fluid_and_relaxed_masslessness() -> None:
    res = verify_model_b1_sdiff_fluid_plenum()
    m_pl, K_n, c_star = sp.symbols("m_pl K_n c_star", positive=True)

    assert res.sdiff_invariant is True
    assert res.vacuum_energy_density == 0
    assert res.vacuum_pressure == 0
    assert res.vacuum_alpha_gradient == 0
    assert res.vacuum_beta_gradient == 0
    # Null-enthalpy condensate leaves alpha strictly unscreened (zero static mass)
    assert res.stiff_condensate_static_alpha_mass == 0
    # Nonzero fluid density m_pl induces exact physical Jeans screening (m_pl*c_*^2)^2 / K_n
    assert sp.simplify(res.barotropic_jeans_mass_sq - (m_pl * c_star**2) ** 2 / K_n) == 0
    assert sp.simplify(res.fluid_kinetic_coeff - m_pl) == 0
    assert sp.simplify(res.sound_speed_sq - K_n / m_pl) == 0


def test_operational_lorentz_contraction() -> None:
    res = verify_operational_lorentz_contraction()
    assert res.kinetic_invariant_residual == 0
    assert res.potential_invariant_residual == 0

    alpha0, beta0, c_star, v = sp.symbols("alpha0 beta0 c_star v", real=True)
    expected_inv_gamma = sp.sqrt(1 - v**2 / (c_star * sp.exp(beta0)) ** 2)
    assert sp.simplify(res.boosted_x_width_ratio - expected_inv_gamma) == 0


def test_model_b2_s3_hopf_vortex_helicity() -> None:
    res = verify_model_b2_s3_hopf_vortex()
    assert res.divergence_of_B == 0
    # Horn-like 50% toroidal / 50% poloidal vorticity split on the 45-deg port meridian
    assert res.port_toroidal_over_poloidal_vorticity == 1
    assert abs(res.total_helicity - 4.0 * math.pi**2) < 1e-13
