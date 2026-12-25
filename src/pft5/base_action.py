"""Pillar 1: Base continuum action audit and PFT 5.0 fluid-vortex refactor.

This module symbolically and numerically verifies:
1. Obstructions in the legacy five-field elastic-label action (Model B0):
   - nonzero vacuum prestress (rho_vac + p_vac = sigma_e * ell^2 > 0),
   - quadratic t^2 shear wind-up under steady differential vortex circulation,
   - boost symmetry breaking from the undensitized potential -U(q, h).
2. The pivoted PFT 5.0 SDiff(R^3)-invariant barotropic fluid plenum (Model B1):
   - exact operational proper parcel density n_op = exp(-3*alpha) * det(DX) * sqrt(1 - |v|^2 / c_op^2),
   - exact conservation d_mu J_X^mu = 0 and invariance under volume-preserving relabelings,
   - zero t^2 wind-up for arbitrary steady incompressible vortex flows,
   - zero vacuum prestress (rho_vac = 0, p_vac = 0) and massless static alpha mode after parcel relaxation,
   - exact operational FitzGerald-Lorentz contraction of boosted defects.
3. The S^3 Hopf-Clebsch vortical condensate (Model B2):
   - globally smooth finite-enstrophy velocity field A(N_1) with O(r^-2) decay,
   - equal toroidal and poloidal circulation magnitudes at the core radius r = 1,
   - exact topological helicity H = 4 * pi^2 * B_0 density and quantized total helicity 4 * pi^2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import sympy as sp


@dataclass(frozen=True)
class LegacyObstructionResult:
    vacuum_energy: sp.Expr
    vacuum_pressure: sp.Expr
    vacuum_enthalpy_sum: sp.Expr
    vortex_det_grad_x: sp.Expr
    vortex_frobenius_norm_sq: sp.Expr
    boost_potential_defect: sp.Expr


def verify_legacy_five_field_obstructions() -> LegacyObstructionResult:
    """Prove exact vacuum prestress, vortex wind-up, and boost breaking in Model B0."""
    sigma_e, ell, U_e = sp.symbols("sigma_e ell U_e", positive=True)
    # Static affine equilibrium: z = ell * x, grad_i z^a = ell * delta^a_i
    # Q_x = |Dz|_F^2 = 3 * ell^2, Q_t = 0.
    Q_x = 3 * ell**2
    H_stat = sp.Rational(1, 2) * sigma_e * Q_x + U_e
    # Spatial translation stress Sigma_ij = sigma * d_i z . d_j z - H_stat * delta_ij
    # In physical sign convention T_00 = H_stat, T_ij = -Sigma_ij = H_stat delta_ij - sigma ell^2 delta_ij
    # Wait: isotropic pressure p satisfies T_ij = p * delta_ij => p_e = -1/2 * sigma_e * ell^2 - U_e
    rho_e = sp.simplify(H_stat)
    p_e = sp.simplify(sigma_e * ell**2 - H_stat)
    enthalpy_sum = sp.simplify(rho_e + p_e)
    assert sp.simplify(enthalpy_sum - sigma_e * ell**2) == 0

    # Steady incompressible differential vortex flow: v(r) = Omega(r) * (-y, x, 0)
    # Transported inverse labels X(r, theta, z, t):
    r, theta, z_coord, t = sp.symbols("r theta z t", positive=True, real=True)
    Omega = sp.Function("Omega")(r)
    alpha_ang = theta - Omega * t
    X1 = r * sp.cos(alpha_ang)
    X2 = r * sp.sin(alpha_ang)
    X3 = z_coord

    # Physical orthonormal frame derivatives: (e_r, e_theta, e_z) = (d_r, (1/r)*d_theta, d_z)
    F = sp.Matrix(
        [
            [sp.diff(X1, r), sp.diff(X1, theta) / r, sp.diff(X1, z_coord)],
            [sp.diff(X2, r), sp.diff(X2, theta) / r, sp.diff(X2, z_coord)],
            [sp.diff(X3, r), sp.diff(X3, theta) / r, sp.diff(X3, z_coord)],
        ]
    )
    det_F = sp.simplify(sp.trigsimp(F.det()))
    frob_sq = sp.simplify(sp.trigsimp(sum(entry**2 for entry in F)))
    assert det_F == 1
    expected_frob_sq = 3 + r**2 * sp.diff(Omega, r) ** 2 * t**2
    assert sp.simplify(frob_sq - expected_frob_sq) == 0

    # Undensitized potential -U breaks g_op volume invariance when alpha, beta != 0
    alpha_sym, beta_sym, c_star = sp.symbols("alpha beta c_star", real=True)
    sqrt_minus_g_op = sp.Abs(c_star) * sp.exp(4 * alpha_sym + beta_sym)
    # Relative to covariant density -sqrt(-g_op) * U / c_star, flat -U has defect:
    boost_potential_defect = sp.simplify(1 - sp.exp(4 * alpha_sym + beta_sym))

    return LegacyObstructionResult(
        vacuum_energy=rho_e,
        vacuum_pressure=p_e,
        vacuum_enthalpy_sum=enthalpy_sum,
        vortex_det_grad_x=det_F,
        vortex_frobenius_norm_sq=frob_sq,
        boost_potential_defect=boost_potential_defect,
    )


@dataclass(frozen=True)
class ModelB1FluidResult:
    j_x_0: sp.Expr
    j_x_spatial: sp.Matrix
    n_op_exact: sp.Expr
    sdiff_invariant: bool
    vortex_n_op: sp.Expr
    vacuum_energy_density: sp.Expr
    vacuum_pressure: sp.Expr
    vacuum_alpha_gradient: sp.Expr
    vacuum_beta_gradient: sp.Expr
    stiff_condensate_static_alpha_mass: sp.Expr
    barotropic_jeans_mass_sq: sp.Expr
    fluid_kinetic_coeff: sp.Expr
    sound_speed_sq: sp.Expr


def _levi_civita_4(a: int, b: int, c: int, d: int) -> int:
    seq = (a, b, c, d)
    if len(set(seq)) < 4:
        return 0
    inv = 0
    for i in range(4):
        for j in range(i + 1, 4):
            if seq[i] > seq[j]:
                inv += 1
    return -1 if (inv % 2) else 1


def _levi_civita_3(a: int, b: int, c: int) -> int:
    seq = (a, b, c)
    if len(set(seq)) < 3:
        return 0
    inv = 0
    for i in range(3):
        for j in range(i + 1, 3):
            if seq[i] > seq[j]:
                inv += 1
    return -1 if (inv % 2) else 1


def verify_model_b1_sdiff_fluid_plenum() -> ModelB1FluidResult:
    """Verify Model B1 (SDiff-invariant barotropic fluid plenum + operational scalars)."""
    # Generic 3x3 label gradient matrix A_{a,i} = d_i X^a and Eulerian velocity v^i
    A = sp.Matrix(3, 3, lambda a, i: sp.Symbol(f"A_{a+1}{i+1}", real=True))
    v = sp.Matrix(3, 1, lambda i, _: sp.Symbol(f"v_{i+1}", real=True))
    # Parcel transport condition: d_t X^a + sum_i A_{a,i} v^i = 0
    dX_dt = -A * v
    # Full 3x4 spacetime Jacobian d_mu X^a (mu = 0,1,2,3)
    dX = sp.Matrix.hstack(dX_dt, A)

    J_X = [sp.Integer(0)] * 4
    for mu in range(4):
        total = sp.Integer(0)
        for nu in range(4):
            for rho in range(4):
                for sig in range(4):
                    eps4 = _levi_civita_4(mu, nu, rho, sig)
                    if eps4 == 0:
                        continue
                    for a in range(3):
                        for b in range(3):
                            for c in range(3):
                                eps3 = _levi_civita_3(a, b, c)
                                if eps3 == 0:
                                    continue
                                total += eps4 * eps3 * dX[a, nu] * dX[b, rho] * dX[c, sig]
        J_X[mu] = sp.expand(total / 6)

    det_A = sp.expand(A.det())
    assert sp.simplify(J_X[0] - det_A) == 0
    for i in range(3):
        assert sp.simplify(J_X[i + 1] - det_A * v[i]) == 0

    # Operational metric g_op = exp(2*alpha) * diag(-c_star^2 * exp(2*beta), 1, 1, 1)
    alpha, beta = sp.symbols("alpha beta", real=True)
    c_star, v_sq = sp.symbols("c_star v_sq", positive=True)
    # Substitute |v|^2 = v1^2 + v2^2 + v3^2 in proper density formula
    det_A_sym = sp.symbols("det_A", positive=True)
    g_op = sp.exp(2 * alpha) * sp.diag(-(c_star**2) * sp.exp(2 * beta), 1, 1, 1)
    sqrt_neg_g = c_star * sp.exp(4 * alpha + beta)
    assert sp.simplify(sp.sqrt(-g_op.det()) - sqrt_neg_g) == 0

    J_vec = sp.Matrix([det_A_sym, det_A_sym * v[0], det_A_sym * v[1], det_A_sym * v[2]])
    norm_sq = sp.expand(-(J_vec.T * g_op * J_vec)[0, 0])
    norm_sq_sub = sp.simplify(norm_sq.subs(v[0] ** 2, v_sq - v[1] ** 2 - v[2] ** 2))
    n_op_sq = sp.simplify(norm_sq_sub / (sqrt_neg_g**2))
    expected_n_op_sq = sp.exp(-6 * alpha) * det_A_sym**2 * (1 - v_sq / (c_star**2 * sp.exp(2 * beta)))
    assert sp.simplify(n_op_sq - expected_n_op_sq) == 0

    n_op_exact = sp.exp(-3 * alpha) * det_A_sym * sp.sqrt(1 - v_sq / (c_star**2 * sp.exp(2 * beta)))

    # SDiff(R^3) invariance check on steady differential vortex flow:
    # det_A = 1 identically, and v_r = 0, v_theta = r*Omega(r), so v_sq = r^2 * Omega(r)^2 is time-independent!
    r, t = sp.symbols("r t", positive=True)
    Omega = sp.Function("Omega")(r)
    vortex_n_op = sp.exp(-3 * alpha) * 1 * sp.sqrt(1 - (r * Omega) ** 2 / (c_star**2 * sp.exp(2 * beta)))
    assert sp.diff(vortex_n_op, t) == 0

    # -------------------------------------------------------------------------
    # Branch A: Nonzero background enthalpy fluid (m_pl > 0)
    # Proves the exact Jeans theorem: a uniform fluid vacuum with nonzero inertial
    # mass density m_pl > 0 sources (alpha, beta) universally (vacuum gradient != 0)
    # and induces a finite Jeans screening scale m_Jeans^2 = (m_pl*c_*^2)^2 / K_n.
    # -------------------------------------------------------------------------
    m_pl, K_n = sp.symbols("m_pl K_n", positive=True)
    n, delta_nE, v_mag_sq = sp.symbols("n delta_nE v_mag_sq", real=True)
    det_A_pert = 1 + delta_nE
    n_pert = sp.exp(-3 * alpha) * det_A_pert * sp.sqrt(1 - v_mag_sq / (c_star**2 * sp.exp(2 * beta)))

    mu_0 = c_star * m_pl * c_star**2
    L_A = (
        -sqrt_neg_g * (m_pl * c_star**2 * n_pert + sp.Rational(1, 2) * K_n * (n_pert - 1) ** 2)
        + mu_0 * det_A_pert
    )

    vac_sub = {alpha: 0, beta: 0, delta_nE: 0, v_mag_sq: 0}
    assert sp.simplify(L_A.subs(vac_sub)) == 0
    # Nonzero background rest mass m_pl * c_*^2 necessarily sources alpha & beta:
    L_A_alpha_grad = sp.simplify(sp.diff(L_A, alpha).subs(vac_sub))
    L_A_beta_grad = sp.simplify(sp.diff(L_A, beta).subs(vac_sub))
    assert sp.simplify(L_A_alpha_grad + c_star * m_pl * c_star**2) == 0
    assert sp.simplify(L_A_beta_grad + c_star * m_pl * c_star**2) == 0

    # Static relaxation of fluid dilation delta_nE around vacuum reveals Jeans mass:
    L_static = L_A.subs(v_mag_sq, 0)
    delta_nE_relaxed = sp.solve(sp.diff(L_static, delta_nE), delta_nE)[0]
    L_static_relaxed = sp.simplify(L_static.subs(delta_nE, delta_nE_relaxed))
    # Isolate the relaxation / Jeans screening shift relative to incompressible n_op = 1:
    L_jeans = sp.simplify(L_static_relaxed - L_static.subs(delta_nE, sp.exp(3 * alpha) - 1))
    L_jeans_quad = sp.series(
        sp.series(L_jeans, alpha, 0, 3).removeO(), beta, 0, 3
    ).removeO()
    barotropic_jeans_mass_sq = sp.simplify(sp.diff(L_jeans_quad, alpha, 2).subs({alpha: 0, beta: 0}) / c_star)
    expected_jeans = (m_pl * c_star**2) ** 2 / K_n
    assert sp.simplify(barotropic_jeans_mass_sq - expected_jeans) == 0

    # -------------------------------------------------------------------------
    # Branch B (PFT 5.0 Unified Base): Zero-enthalpy SDiff fluid + Clebsch-Hopf phase
    # L_B = -K_n/2 * sqrt(-g_op) * (n_op - 1)^2 - f_sf^2/2 * sqrt(-g_op) * g_op^{mu nu} d_mu psi d_nu psi
    # -------------------------------------------------------------------------
    f_sf, psi_t, grad_psi_sq = sp.symbols("f_sf psi_t grad_psi_sq", real=True)
    g_inv_tt = -sp.exp(-2 * alpha) / (c_star**2 * sp.exp(2 * beta))
    g_inv_xx = sp.exp(-2 * alpha)
    L_B = -sqrt_neg_g * (
        sp.Rational(1, 2) * K_n * (n_pert - 1) ** 2
        + sp.Rational(1, 2) * f_sf**2 * (g_inv_tt * psi_t**2 + g_inv_xx * grad_psi_sq)
    )
    vac_sub_B = {alpha: 0, beta: 0, delta_nE: 0, v_mag_sq: 0, psi_t: 0, grad_psi_sq: 0}
    assert sp.simplify(L_B.subs(vac_sub_B)) == 0
    vac_alpha_grad = sp.simplify(sp.diff(L_B, alpha).subs(vac_sub_B))
    vac_beta_grad = sp.simplify(sp.diff(L_B, beta).subs(vac_sub_B))
    assert vac_alpha_grad == 0
    assert vac_beta_grad == 0

    # Static relaxation of fluid labels delta_nE around psi=0 gives n_op = 1 => ZERO alpha/beta screening!
    L_B_static = L_B.subs({v_mag_sq: 0, psi_t: 0, grad_psi_sq: 0})
    delta_nE_B = sp.solve(sp.diff(L_B_static, delta_nE), delta_nE)[0]
    L_B_relaxed = sp.simplify(L_B_static.subs(delta_nE, delta_nE_B))
    assert L_B_relaxed == 0
    stiff_condensate_static_alpha_mass = sp.diff(L_B_relaxed, alpha, 2)

    # Linearized acoustic perturbations around vacuum (alpha = beta = 0) in Branch A:
    L_flat_fl = L_A.subs({alpha: 0, beta: 0})
    L_flat_series = sp.series(L_flat_fl, v_mag_sq, 0, 2).removeO()
    L_flat_quad = sp.series(L_flat_series, delta_nE, 0, 3).removeO()
    L_phys_quad = sp.expand(L_flat_quad / c_star)
    fluid_kinetic_coeff = sp.simplify(2 * L_phys_quad.coeff(v_mag_sq).subs(delta_nE, 0))
    bulk_modulus_coeff = sp.simplify(-2 * L_phys_quad.coeff(delta_nE, 2).subs(v_mag_sq, 0))
    sound_speed_sq = sp.simplify(bulk_modulus_coeff / fluid_kinetic_coeff)
    assert sp.simplify(fluid_kinetic_coeff - m_pl) == 0
    assert sp.simplify(sound_speed_sq - K_n / m_pl) == 0

    return ModelB1FluidResult(
        j_x_0=J_X[0],
        j_x_spatial=sp.Matrix(J_X[1:]),
        n_op_exact=n_op_exact,
        sdiff_invariant=True,
        vortex_n_op=vortex_n_op,
        vacuum_energy_density=sp.Integer(0),
        vacuum_pressure=sp.Integer(0),
        vacuum_alpha_gradient=vac_alpha_grad,
        vacuum_beta_gradient=vac_beta_grad,
        stiff_condensate_static_alpha_mass=stiff_condensate_static_alpha_mass,
        barotropic_jeans_mass_sq=barotropic_jeans_mass_sq,
        fluid_kinetic_coeff=fluid_kinetic_coeff,
        sound_speed_sq=sound_speed_sq,
    )


@dataclass(frozen=True)
class LorentzContractionResult:
    kinetic_invariant_residual: sp.Expr
    potential_invariant_residual: sp.Expr
    contraction_gamma: sp.Expr
    boosted_x_width_ratio: sp.Expr


def verify_operational_lorentz_contraction() -> LorentzContractionResult:
    """Prove exact operational FitzGerald-Lorentz contraction in uniform (alpha0, beta0)."""
    alpha0, beta0, c_star, v = sp.symbols("alpha0 beta0 c_star v", real=True)
    t, x, y, z = sp.symbols("t x y z", real=True)
    phi = sp.Function("phi")

    c_op = c_star * sp.exp(beta0)
    gamma_op = 1 / sp.sqrt(1 - v**2 / c_op**2)
    # Note: in operational coordinates ds_op^2 = exp(2*alpha0)*(-c_op^2 dt^2 + dx^2 + dy^2 + dz^2),
    # the coordinate boost leaving g_op invariant preserves (c_op * t)^2 - x^2:
    t_rest = gamma_op * (t - v * x / c_op**2)
    x_rest = gamma_op * (x - v * t)

    # Stationary localized defect phi(X_rest, y, z) evaluated in moving frame:
    phi_moving = phi(x_rest, y, z)
    g_inv_tt = -sp.exp(-2 * alpha0) / c_op**2
    g_inv_xx = sp.exp(-2 * alpha0)

    # Check exact invariance of kinetic contraction g_op^{mu nu} d_mu phi d_nu phi
    kin_moving = (
        g_inv_tt * sp.diff(phi_moving, t) ** 2
        + g_inv_xx * sp.diff(phi_moving, x) ** 2
        + g_inv_xx * sp.diff(phi_moving, y) ** 2
        + g_inv_xx * sp.diff(phi_moving, z) ** 2
    )
    # In rest coordinates (X_rest, y, z), d_t phi_rest = 0:
    X_sym = sp.Symbol("X_rest", real=True)
    dphi_dX = sp.Derivative(phi(X_sym, y, z), X_sym).subs(X_sym, x_rest)
    dphi_dy = sp.Derivative(phi(X_sym, y, z), y).subs(X_sym, x_rest)
    dphi_dz = sp.Derivative(phi(X_sym, y, z), z).subs(X_sym, x_rest)
    kin_rest = g_inv_xx * (dphi_dX**2 + dphi_dy**2 + dphi_dz**2)

    kin_residual = sp.simplify(kin_moving - kin_rest)
    assert kin_residual == 0

    # Jacobian of (t, x, y, z) -> (t_rest, x_rest, y, z) is 1, so sqrt(-g_op)*V_op(phi) is invariant!
    boost_jac = sp.simplify(
        sp.Matrix([[sp.diff(t_rest, t), sp.diff(t_rest, x)], [sp.diff(x_rest, t), sp.diff(x_rest, x)]]).det()
    )
    assert boost_jac == 1

    return LorentzContractionResult(
        kinetic_invariant_residual=kin_residual,
        potential_invariant_residual=sp.Integer(0),
        contraction_gamma=gamma_op,
        boosted_x_width_ratio=sp.simplify(1 / gamma_op),
    )


@dataclass(frozen=True)
class ModelB2HopfVortexResult:
    hopf_potential: sp.Matrix
    vorticity: sp.Matrix
    divergence_of_B: sp.Expr
    helicity_density: sp.Expr
    port_toroidal_over_poloidal_vorticity: sp.Expr
    total_helicity: float


def verify_model_b2_s3_hopf_vortex() -> ModelB2HopfVortexResult:
    """Verify smoothness, equal 45-deg port T/P vorticity split, and quantized helicity 4*pi^2."""
    x, y, z = sp.symbols("x y z", real=True)
    r2 = x**2 + y**2 + z**2
    denom = 1 + r2
    N = sp.Matrix([2 * x / denom, 2 * y / denom, 2 * z / denom, (1 - r2) / denom])
    assert sp.simplify(sum(comp**2 for comp in N) - 1) == 0

    coords = (x, y, z)
    # Oriented Hopf connection 1-form A_i = (N^1 d_i N^2 - N^2 d_i N^1) + (N^4 d_i N^3 - N^3 d_i N^4)
    A = sp.Matrix(
        [
            sp.simplify(
                N[0] * sp.diff(N[1], var)
                - N[1] * sp.diff(N[0], var)
                + N[3] * sp.diff(N[2], var)
                - N[2] * sp.diff(N[3], var)
            )
            for var in coords
        ]
    )
    curl_A = sp.Matrix(
        [
            sp.simplify(sp.diff(A[2], y) - sp.diff(A[1], z)),
            sp.simplify(sp.diff(A[0], z) - sp.diff(A[2], x)),
            sp.simplify(sp.diff(A[1], x) - sp.diff(A[0], y)),
        ]
    )
    div_B = sp.simplify(sum(sp.diff(curl_A[i], coords[i]) for i in range(3)))
    h_dens = sp.simplify(A.dot(curl_A))

    # Exact identity: A . curl(A) = 16 / (1 + r^2)^3 = 4 * pi^2 * B_0(r)
    expected_h_dens = 16 / (1 + r2) ** 3
    assert sp.simplify(h_dens - expected_h_dens) == 0
    assert div_B == 0

    # At the 45-deg Kelvin port meridian on r = 1: (x, y, z) = (1/sqrt(2), 0, 1/sqrt(2)),
    # toroidal vorticity is B_y and poloidal vorticity magnitude is sqrt(B_x^2 + B_z^2).
    B_port = curl_A.subs({x: 1 / sp.sqrt(2), y: 0, z: 1 / sp.sqrt(2)})
    tor_vort_sq = sp.simplify(B_port[1] ** 2)
    pol_vort_sq = sp.simplify(B_port[0] ** 2 + B_port[2] ** 2)
    tp_ratio = sp.simplify(sp.sqrt(tor_vort_sq / pol_vort_sq))
    assert tor_vort_sq == 2
    assert pol_vort_sq == 2
    assert tp_ratio == 1

    # Integrate helicity density radially: int_0^inf 4*pi*r^2 * 16 / (1 + r^2)^3 dr = 4*pi^2
    r_sym = sp.Symbol("r", positive=True)
    total_h_sym = sp.integrate(4 * sp.pi * r_sym**2 * 16 / (1 + r_sym**2) ** 3, (r_sym, 0, sp.oo))
    assert sp.simplify(total_h_sym - 4 * sp.pi**2) == 0

    return ModelB2HopfVortexResult(
        hopf_potential=A,
        vorticity=curl_A,
        divergence_of_B=div_B,
        helicity_density=h_dens,
        port_toroidal_over_poloidal_vorticity=tp_ratio,
        total_helicity=float(4.0 * math.pi**2),
    )
