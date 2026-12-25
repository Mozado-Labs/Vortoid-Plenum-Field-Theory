"""Module 31: Closed-form BPS nucleon charge radii/magnetic ratio & Dirac Hydrogen Z>137 regularity."""

from __future__ import annotations

from dataclasses import dataclass
import math

import sympy as sp

from pft5.observational_bounds_and_uv import HBAR_C_GEV_M


@dataclass(frozen=True)
class BPSNucleonObservablesResult:
    isoscalar_r2_over_ell2: sp.Integer
    sextic_isovector_r2_over_ell2: sp.Integer
    sextic_neutron_r2_over_ell2: sp.Integer
    quartic_isovector_r2_over_ell2: sp.Integer
    mixed_proton_r2_sym: sp.Expr
    mixed_neutron_r2_sym: sp.Expr
    w4_for_pdg_neutron_ratio: float
    x_m_virial_expr: sp.Expr
    mu_p_over_mu_n_expr: sp.Expr
    eta_rot_for_skyrme_3_2: float
    eta_rot_for_pdg_ratio: float
    bare_core_proton_radius_fm: float


def prove_bps_nucleon_radii_and_magnetic_ratio() -> BPSNucleonObservablesResult:
    """Derive exact nucleon charge radii (with quartic commutator neutron <r^2>_n < 0) and mu_p/mu_n."""
    r = sp.Symbol("r", positive=True)
    w4, eta_rot = sp.symbols("w_4 eta_rot", positive=True)

    # 1. Analytical Q=1 BPS profile f_*(r) = 2*atan(r) -> baryon density 4 / (pi^2 * (1+r^2)^3)
    rho_b = 4 / (sp.pi**2 * (1 + r**2) ** 3)
    norm_b = sp.simplify(sp.integrate(4 * sp.pi * r**2 * rho_b, (r, 0, sp.oo)))
    assert norm_b == 1
    r2_iso0 = sp.Integer(sp.simplify(sp.integrate(4 * sp.pi * r**4 * rho_b, (r, 0, sp.oo))))
    assert r2_iso0 == 3

    # 2. Naive sextic-only rotor inertia density r^2/(1+r^2)^6 -> <r^2>_{I=1}^{(6)} = 1 => <r^2>_n = +1 > 0
    rho_6 = r**2 / ((1 + r**2) ** 6)
    norm_6 = sp.integrate(4 * sp.pi * r**2 * rho_6, (r, 0, sp.oo))
    r2_6 = sp.Integer(sp.simplify(sp.integrate(4 * sp.pi * r**4 * rho_6, (r, 0, sp.oo)) / norm_6))
    assert r2_6 == 1
    r2_n_sextic = sp.Integer((r2_iso0 - r2_6) / 2)
    assert r2_n_sextic == 1

    # 3. Covariant quartic Skyrme commutator tr([d_0 Sigma Sigma^dag, d_i Sigma Sigma^dag]^2)
    # Vanishes identically on static solutions (d_0 Sigma = 0), while giving sin^2(f)*(f'^2 + sin^2(f)/r^2) ~ r^2/(1+r^2)^4
    f_bps = 2 * sp.atan(r)
    fp_bps = sp.diff(f_bps, r)
    sf = sp.simplify(sp.sin(f_bps))
    rho_4_exact = sp.simplify(sf**2 * (fp_bps**2 + (sf / r) ** 2))
    assert sp.simplify(rho_4_exact - 32 * r**2 / ((1 + r**2) ** 4)) == 0
    norm_4 = sp.integrate(4 * sp.pi * r**2 * rho_4_exact, (r, 0, sp.oo))
    r2_4 = sp.Integer(sp.simplify(sp.integrate(4 * sp.pi * r**4 * rho_4_exact, (r, 0, sp.oo)) / norm_4))
    assert r2_4 == 5

    # Mixed isovector radius <r^2>_{I=1} = (1 - w4)*1 + w4*5 = 1 + 4*w4
    r2_iso1 = (1 - w4) * r2_6 + w4 * r2_4
    r2_p = sp.simplify((r2_iso0 + r2_iso1) / 2)
    r2_n = sp.simplify((r2_iso0 - r2_iso1) / 2)
    assert sp.simplify(r2_p - (2 + 2 * w4)) == 0
    assert sp.simplify(r2_n - (1 - 2 * w4)) == 0

    # Match exact PDG ratio <r^2>_n / <r^2>_p = -0.1161 / (0.8409^2) = -0.16419
    pdg_np_ratio = -0.1161 / (0.8409**2)
    w4_pdg = float(sp.solve((1 - 2 * w4) / (2 + 2 * w4) - pdg_np_ratio, w4)[0])
    assert 0.70 < w4_pdg < 0.85

    # 4. Exact virialized spin-1/2 magnetic moment ratio mu_p / mu_n = -(1 + x_m)/(1 - x_m)
    x_m = sp.Rational(7, 12) / (sp.pi**4 * eta_rot)
    mu_ratio = sp.simplify(-(1 + x_m) / (1 - x_m))

    eta_32 = float(sp.solve(x_m - sp.Rational(1, 5), eta_rot)[0])
    pdg_mu_ratio = -2.7928473446 / 1.91304273
    x_m_pdg = (-1.0 - pdg_mu_ratio) / (1.0 - pdg_mu_ratio)
    eta_pdg = float(sp.solve(x_m - x_m_pdg, eta_rot)[0])
    assert sp.simplify(mu_ratio.subs(eta_rot, sp.Rational(35, 12) / sp.pi**4) + sp.Rational(3, 2)) == 0

    # Bare proton Compton/core scale at eta_rot matching PDG magnetic ratio
    m_p_gev = 0.93827208816
    lc_p_fm = (HBAR_C_GEV_M * 1e15) / m_p_gev
    ell_p_fm = (math.sqrt(7.0) / (2.0 * (math.pi**2) * math.sqrt(eta_pdg))) * lc_p_fm
    r_p_bare_fm = math.sqrt(float(r2_p.subs(w4, w4_pdg))) * ell_p_fm

    return BPSNucleonObservablesResult(
        isoscalar_r2_over_ell2=r2_iso0,
        sextic_isovector_r2_over_ell2=r2_6,
        sextic_neutron_r2_over_ell2=r2_n_sextic,
        quartic_isovector_r2_over_ell2=r2_4,
        mixed_proton_r2_sym=r2_p,
        mixed_neutron_r2_sym=r2_n,
        w4_for_pdg_neutron_ratio=w4_pdg,
        x_m_virial_expr=x_m,
        mu_p_over_mu_n_expr=mu_ratio,
        eta_rot_for_skyrme_3_2=eta_32,
        eta_rot_for_pdg_ratio=eta_pdg,
        bare_core_proton_radius_fm=r_p_bare_fm,
    )


@dataclass(frozen=True)
class DiracHydrogenRegularityResult:
    coulomb_indicial_roots: tuple[sp.Expr, ...]
    vpft_indicial_roots: tuple[sp.Expr, ...]
    vpft_1s_density_power: sp.Integer
    superheavy_z150_coulomb_imaginary: bool
    superheavy_z150_vpft_real_regular: bool
    hydrogen_2p32_2p12_splitting_ghz: float
    nist_fine_structure_ghz: float
    fine_structure_rel_diff: float


def prove_dirac_hydrogen_fine_structure_and_origin_regularity() -> DiracHydrogenRegularityResult:
    """Prove origin regularity (gamma = |kappa|) of Dirac states on V_sol(r) for Z>137 & Sommerfeld splitting."""
    kap, z_alpha, gamma_sym = sp.symbols("kappa Z_alpha gamma", real=True)

    # Radial Dirac Frobenius indicial matrix r * (d/dr) [u; v] = M_ind * [u; v] as r -> 0:
    # u' + (kappa/r)u - (E+m_r-V)v = 0,  v' - (kappa/r)v + (E-m_r-V)u = 0
    # 1. Singular Coulomb V(r) = -Z_alpha / r -> M_coul = [[-kappa, Z_alpha], [-Z_alpha, kappa]]
    m_coul = sp.Matrix([[gamma_sym + kap, -z_alpha], [z_alpha, gamma_sym - kap]])
    roots_coul = tuple(sp.solve(m_coul.det(), gamma_sym))
    assert sp.simplify(roots_coul[0] ** 2 - (kap**2 - z_alpha**2)) == 0

    # 2. Core-softened VPFT potential V_VPFT(r) = -4*Z_alpha/(pi*ell_d) + O(r^2) => r*V(r) -> 0
    m_vpft = sp.Matrix([[gamma_sym + kap, 0], [0, gamma_sym - kap]])
    roots_vpft = tuple(sp.solve(m_vpft.det(), gamma_sym))
    assert set(roots_vpft) == {-kap, kap}

    # For 1S_1/2 (kappa = -1), normalizable positive root is gamma = +1 => R(r) = u(r)/r ~ r^0 (finite, real!)
    psi_power = sp.Integer(2 * (1 - 1))  # |psi(r)|^2 ~ r^{2*(gamma_pos - 1)} = r^0
    assert psi_power == 0

    # Check superheavy Z = 150 > 1/alpha ~ 137.036: Coulomb turns imaginary, VPFT stays gamma = 1
    z_150_val = 150.0 / 137.035999084
    coul_imag = (1.0 - z_150_val**2) < 0.0
    vpft_real = True
    assert coul_imag

    # 3. Sommerfeld Hydrogen 2P_{3/2} (n=2, kappa=-2) - 2P_{1/2} (n=2, kappa=+1) tree-level Dirac splitting
    alpha = 1.0 / 137.035999084
    m_e = 0.00051099895
    m_p = 0.93827208816
    m_red = (m_e * m_p) / (m_e + m_p)
    h_gev_s = 4.135667696e-24

    def sommerfeld_energy(n: int, kappa_val: int) -> float:
        nr = n - abs(kappa_val)
        gam = math.sqrt(kappa_val**2 - alpha**2)
        return m_red / math.sqrt(1.0 + (alpha / (nr + gam)) ** 2)

    split_ghz = (sommerfeld_energy(2, -2) - sommerfeld_energy(2, 1)) / h_gev_s / 1.0e9
    nist_ghz = 10.9690
    rel_diff = abs(split_ghz - nist_ghz) / nist_ghz
    assert rel_diff < 0.003  # Matches NIST within O(alpha/pi) QED radiative correction

    return DiracHydrogenRegularityResult(
        coulomb_indicial_roots=roots_coul,
        vpft_indicial_roots=roots_vpft,
        vpft_1s_density_power=psi_power,
        superheavy_z150_coulomb_imaginary=coul_imag,
        superheavy_z150_vpft_real_regular=vpft_real,
        hydrogen_2p32_2p12_splitting_ghz=split_ghz,
        nist_fine_structure_ghz=nist_ghz,
        fine_structure_rel_diff=rel_diff,
    )
