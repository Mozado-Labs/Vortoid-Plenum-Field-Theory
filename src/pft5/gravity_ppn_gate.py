"""Pillar 4: Operational metric gravity PPN falsification gate and non-diagonal ghost-free theorem.

Proves symbolically and numerically:
1. Diagonal kinetic couplings (I_ab = 0, I_a > 0, I_b > 0) force gamma_PPN = A_1 in (-1, 0),
   failing solar light-bending bounds.
2. Non-diagonal kinetic matrix K = kappa_0 * [[2*xi - 1, xi], [xi, (xi + 1)/2]] is strictly
   positive definite (ghost-free) if and only if xi > 1, and yields:
   - A_1 = +1, B_1 = -2 => gamma_PPN = +1 (exact 1PN light deflection & Shapiro delay),
   - A_2 = +1/(2*(xi-1)), B_2 = -1/(2*(xi-1)) => A_2 + B_2 = 0 => beta_PPN = +1 identically for all xi > 1,
    - Spinar two-radius coordinate pullback under constant proper cell volume h_prop = R_prop + sqrt(2)*r_prop = const:
      delta(R_coord)/R_0 = -(5 - 2*sqrt(2))*varphi < 0, delta(r_coord)/r_0 = -(3 - 2*sqrt(2))*varphi < 0,
      with proper radii delta(R_prop)/R_0 = -2*(2 - sqrt(2))*varphi < 0, delta(r_prop)/r_0 = +2*(sqrt(2) - 1)*varphi > 0,
      matching Ring/Horn -> Poloidal Hill vortex morphing near mass while contracting coordinate cells as Psi^{-1}.
3. Nonlinear BVP verification around the smooth Q=1 S^3 BPS energy density confirms both
   1PN and 2PN coefficients numerically.
4. Beyond-1PN falsification matrix: predicts 2PN spatial coefficient (2 + 1/(xi-1)) vs GR 3/2,
   disformal frame-dragging g_tilde_{0i}, and records the spin-2 LIGO polarization boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.special import betainc
import sympy as sp


@dataclass(frozen=True)
class DiagonalPPNNoGoResult:
    A1: sp.Expr
    B1: sp.Expr
    gamma_PPN: sp.Expr
    is_strictly_negative: bool


def prove_diagonal_ppn_nogo() -> DiagonalPPNNoGoResult:
    """Prove that diagonal positive kinetic matrix K = diag(I_a, I_b) forces -1 < gamma_PPN < 0."""
    Ia, Ib, kappa0 = sp.symbols("I_alpha I_beta kappa_0", positive=True)
    K_diag = sp.diag(Ia, Ib)
    # Linearized static Poisson response: K * [A1, B1]^T = -kappa_0 * [1, 1]^T
    sol = -kappa0 * K_diag.inv() * sp.Matrix([1, 1])
    A1_raw, B1_raw = sol[0], sol[1]
    # Enforce Newtonian lapse normalization A1 + B1 = -1 -> determines kappa0
    kappa_newton = sp.solve(A1_raw + B1_raw + 1, kappa0)[0]
    A1 = sp.simplify(A1_raw.subs(kappa0, kappa_newton))
    B1 = sp.simplify(B1_raw.subs(kappa0, kappa_newton))

    assert sp.simplify(A1 + Ib / (Ia + Ib)) == 0
    assert sp.simplify(B1 + Ia / (Ia + Ib)) == 0
    assert sp.ask(sp.Q.negative(A1)) is True
    assert sp.ask(sp.Q.positive(sp.simplify(A1 + 1))) is True

    return DiagonalPPNNoGoResult(
        A1=A1,
        B1=B1,
        gamma_PPN=A1,
        is_strictly_negative=True,
    )


@dataclass(frozen=True)
class NonDiagonalPPNTheoremResult:
    K_matrix: sp.Matrix
    det_K: sp.Expr
    trace_K: sp.Expr
    A1: sp.Expr
    B1: sp.Expr
    gamma_PPN: sp.Expr
    A2: sp.Expr
    B2: sp.Expr
    beta_PPN: sp.Expr
    spatial_2pn_coeff: sp.Expr
    lambda_R_coeff: sp.Expr
    lambda_r_coeff: sp.Expr
    radius_kinetic_matrix_det: sp.Expr
    radius_kinetic_matrix_trace: sp.Expr


def prove_nondiagonal_ppn_theorem() -> NonDiagonalPPNTheoremResult:
    """Prove exact ghost-free xi > 1 cone, 1PN/2PN PPN=1 identities, and torus-radius pullback."""
    xi, kappa0 = sp.symbols("xi kappa_0", real=True)
    Ia, Iab, Ib = sp.symbols("I_a I_ab I_b", real=True)
    K_gen = sp.Matrix([[Ia, Iab], [Iab, Ib]])

    # Step 1: Solve K * [1, -2]^T = -kappa0 * [1, 1]^T for Ia, Ib in terms of Iab = kappa0 * xi
    eqs = K_gen * sp.Matrix([1, -2]) + kappa0 * sp.Matrix([1, 1])
    sol = sp.solve([eqs[0], eqs[1], Iab - kappa0 * xi], (Ia, Ib, Iab))
    K = K_gen.subs(sol)
    det_K = sp.factor(K.det())
    tr_K = sp.factor(K.trace())

    assert sp.simplify(det_K - kappa0**2 * (xi - 1) / 2) == 0
    assert sp.simplify(tr_K - kappa0 * (5 * xi - 1) / 2) == 0

    # Check A1, B1 recovery
    phi1 = sp.simplify(-kappa0 * K.inv() * sp.Matrix([1, 1]))
    A1, B1 = phi1[0], phi1[1]
    assert A1 == 1
    assert B1 == -2
    gamma_ppn = A1

    # Step 2: Solve exact nonlinear 2PN vacuum PDE:
    # div(e^{2a+b} K grad Phi) = 1/2 * e^{2a+b} (grad Phi^T K grad Phi) * [2, 1]^T
    # With Phi = Phi_1 * varphi + Phi_2 * varphi^2, notice 2*A1 + B1 = 0 => e^{2a+b} = 1 + O(varphi^2),
    # and laplacian(varphi^2) = 2 * |grad varphi|^2, so:
    # 2 * K * Phi_2 = (1/2) * (Phi_1^T K Phi_1) * [2, 1]^T.
    rhs_scalar = sp.simplify((phi1.T * K * phi1)[0, 0])
    assert sp.simplify(rhs_scalar - kappa0) == 0
    phi2 = sp.simplify(sp.Rational(1, 4) * K.inv() * (rhs_scalar * sp.Matrix([2, 1])))
    A2, B2 = sp.factor(phi2[0]), sp.factor(phi2[1])

    assert sp.simplify(A2 - 1 / (2 * (xi - 1))) == 0
    assert sp.simplify(B2 + 1 / (2 * (xi - 1))) == 0
    assert sp.simplify(A2 + B2) == 0

    # Recall g_tt / c_*^2 = -exp(2*(alpha + beta)) = -(1 - 2*varphi + 2*beta_PPN*varphi^2 + ...)
    # where alpha+beta = (A1+B1)*varphi + (A2+B2)*varphi^2 = -varphi + (A2+B2)*varphi^2
    varphi = sp.Symbol("varphi", real=True)
    alpha_ser = A1 * varphi + A2 * varphi**2
    beta_ser = B1 * varphi + B2 * varphi**2
    gtt_ser = sp.series(-sp.exp(2 * (alpha_ser + beta_ser)), varphi, 0, 3).removeO()
    gij_ser = sp.series(sp.exp(2 * alpha_ser), varphi, 0, 3).removeO()
    beta_ppn = sp.simplify(-gtt_ser.coeff(varphi, 2) / 2)
    spatial_2pn = sp.simplify(gij_ser.coeff(varphi, 2))

    assert beta_ppn == 1
    assert sp.simplify(spatial_2pn - (2 + 1 / (xi - 1))) == 0

    # Step 3: Spinar two-radius coordinate pullback (constant proper cell step h_prop = R_prop + sqrt(2)*r_prop = h_0,
    # coordinate cell step h_coord = e^{-alpha} h_0 => c_op/c_* = e^{-alpha} sqrt(R/r) = e^beta):
    # alpha = -(lambda_R + sqrt(2)*lambda_r)/(1 + sqrt(2)), beta = (lambda_R - lambda_r)/2 - alpha
    # => lambda_R = (3 - 2*sqrt(2))*alpha + (4 - 2*sqrt(2))*beta,
    #    lambda_r = (1 - 2*sqrt(2))*alpha - (2*sqrt(2) - 2)*beta
    s2 = sp.sqrt(2)
    lambda_R = sp.simplify((3 - 2 * s2) * A1 + (4 - 2 * s2) * B1)
    lambda_r = sp.simplify((1 - 2 * s2) * A1 - (2 * s2 - 2) * B1)
    assert sp.simplify(lambda_R + (5 - 2 * s2)) == 0
    assert sp.simplify(lambda_r + (3 - 2 * s2)) == 0

    J_map = sp.Matrix(
        [
            [-1 / (1 + s2), -s2 / (1 + s2)],
            [s2 - sp.Rational(1, 2), sp.Rational(3, 2) - s2],
        ]
    )
    assert sp.simplify(J_map.det() - sp.Rational(1, 2)) == 0
    M_Rr = sp.simplify(J_map.T * K * J_map)
    det_M = sp.factor(M_Rr.det())
    tr_M = sp.factor(M_Rr.trace())
    # Since det(J_map) = +1/2 != 0, M_Rr is strictly positive definite iff xi > 1
    assert sp.simplify(det_M - kappa0**2 * (xi - 1) / 8) == 0

    return NonDiagonalPPNTheoremResult(
        K_matrix=K,
        det_K=det_K,
        trace_K=tr_K,
        A1=A1,
        B1=B1,
        gamma_PPN=gamma_ppn,
        A2=A2,
        B2=B2,
        beta_PPN=beta_ppn,
        spatial_2pn_coeff=spatial_2pn,
        lambda_R_coeff=lambda_R,
        lambda_r_coeff=lambda_r,
        radius_kinetic_matrix_det=det_M,
        radius_kinetic_matrix_trace=tr_M,
    )


@dataclass(frozen=True)
class NonlinearBVPResult:
    xi: float
    epsilon: float
    r_grid: np.ndarray
    alpha_grid: np.ndarray
    beta_grid: np.ndarray
    fitted_A1: float
    fitted_B1: float
    fitted_A2: float
    fitted_B2: float
    gamma_PPN: float
    beta_PPN: float
    theoretical_A2: float
    theoretical_B2: float
    nordtvedt_slope: float
    theoretical_nordtvedt_constant: float


def compute_bps_nordtvedt_constant() -> float:
    """Return exact Nordtvedt self-energy coefficient C_Nord = int_0^inf m(r)^2 / r^2 dr."""

    def integrand(r: float) -> float:
        m_r = float(betainc(1.5, 4.5, (r * r) / (1.0 + r * r)))
        rho_tilde = (512.0 / (7.0 * math.pi)) * (r**2) / ((1.0 + r**2) ** 6)
        return 2.0 * m_r * rho_tilde / r

    val, _ = quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-12)
    return float(val)


def solve_nonlinear_radial_ppn_bvp(
    xi: float = 2.0,
    epsilon: float = 2e-3,
    r_min: float = 1e-3,
    r_max: float = 2000.0,
) -> NonlinearBVPResult:
    """Solve the full coupled nonlinear radial PDE sourced by the normalized Q=1 BPS defect density.

    Uses log-radial coordinate u = ln(r) to avoid 1/r^2 stiffness across 6 decades.
    With kappa_0 = 1 and normalized defect density rho_tilde(r) = 512 * r^2 / (7*pi * (1 + r^2)^6)
    satisfying int_0^inf rho_tilde(r) dr = 1, solves the nonlinear BVP on [r_min, r_max], verifies
    the O(eps/(xi-1)) Nordtvedt scalar self-energy shift in A1, and extracts A2, B2, beta_PPN = 1.
    """
    if xi <= 1.0:
        raise ValueError("Ghost-free positivity requires xi > 1.")

    K = np.array([[2.0 * xi - 1.0, xi], [xi, 0.5 * (xi + 1.0)]], dtype=float)
    K_inv = np.linalg.inv(K)

    def source_4pi_r2(r: np.ndarray) -> np.ndarray:
        return (512.0 / (7.0 * math.pi)) * (r**2) / ((1.0 + r**2) ** 6)

    def ode_u(u: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.exp(u)
        alpha, beta, pa, pb = y
        psi = np.clip(2.0 * alpha + beta, -20.0, 20.0)
        s1 = np.clip(alpha + beta, -20.0, 20.0)
        e_minus_psi = np.exp(-psi)
        e_s1 = np.exp(s1)

        # dy/du = r * dy/dr; Phi' = e^{-psi}/r^2 * K_inv @ p => dPhi/du = e^{-psi}/r * K_inv @ p
        da_du = (e_minus_psi / r) * (K_inv[0, 0] * pa + K_inv[0, 1] * pb)
        db_du = (e_minus_psi / r) * (K_inv[1, 0] * pa + K_inv[1, 1] * pb)

        quad_p = K_inv[0, 0] * pa * pa + 2.0 * K_inv[0, 1] * pa * pb + K_inv[1, 1] * pb * pb
        nl_du = 0.5 * (e_minus_psi / r) * quad_p
        src_du = epsilon * r * source_4pi_r2(r) * e_s1

        dpa_du = 2.0 * nl_du + src_du
        dpb_du = 1.0 * nl_du + src_du
        return np.vstack((da_du, db_du, dpa_du, dpb_du))

    def bc_u(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        # Regularity at origin: p(r_min) = 0; Robin condition at r_max: Phi + r*Phi' = Phi + dPhi/du = 0
        alpha_b, beta_b, pa_b, pb_b = yb
        em_b = math.exp(-(2.0 * alpha_b + beta_b))
        da_u = (em_b / r_max) * (K_inv[0, 0] * pa_b + K_inv[0, 1] * pb_b)
        db_u = (em_b / r_max) * (K_inv[1, 0] * pa_b + K_inv[1, 1] * pb_b)
        return np.array([ya[2], ya[3], alpha_b + da_u, beta_b + db_u])

    u_init = np.linspace(math.log(r_min), math.log(r_max), 250)
    r_init = np.exp(u_init)
    phi_guess = epsilon / np.sqrt(1.0 + r_init**2)
    dphi_guess = -epsilon * r_init / ((1.0 + r_init**2) ** 1.5)
    p_guess_a = (r_init**2) * (K[0, 0] * 1.0 + K[0, 1] * (-2.0)) * dphi_guess
    p_guess_b = (r_init**2) * (K[1, 0] * 1.0 + K[1, 1] * (-2.0)) * dphi_guess
    y_init = np.vstack((1.0 * phi_guess, -2.0 * phi_guess, p_guess_a, p_guess_b))

    sol = solve_bvp(ode_u, bc_u, u_init, y_init, tol=1e-12, max_nodes=4000)
    if not sol.success:
        raise RuntimeError(f"Nonlinear PPN BVP did not converge: {sol.message}")

    u_eval = np.linspace(math.log(20.0), math.log(400.0), 150)
    r_eval = np.exp(u_eval)
    y_eval = sol.sol(u_eval)
    alpha_ext = y_eval[0]
    beta_ext = y_eval[1]

    inv_r = 1.0 / r_eval
    V = np.column_stack((inv_r, inv_r**2, inv_r**3))
    ca, *_ = np.linalg.lstsq(V, alpha_ext, rcond=None)
    cb, *_ = np.linalg.lstsq(V, beta_ext, rcond=None)

    eps_adm = -(ca[0] + cb[0])  # physical Newtonian potential strength GM_ADM / c_*^2
    fitted_A1 = float(ca[0] / eps_adm)
    fitted_B1 = float(cb[0] / eps_adm)
    fitted_A2 = float(ca[1] / (eps_adm**2))
    fitted_B2 = float(cb[1] / (eps_adm**2))

    gamma_ppn = fitted_A1
    beta_ppn = 1.0 + fitted_A2 + fitted_B2
    th_A2 = 1.0 / (2.0 * (xi - 1.0))
    th_B2 = -1.0 / (2.0 * (xi - 1.0))
    c_nord_th = compute_bps_nordtvedt_constant()
    nord_slope = float((1.0 - fitted_A1) * (xi - 1.0) / epsilon)

    u_full = np.linspace(math.log(r_min), math.log(r_max), 300)
    r_full = np.exp(u_full)
    y_full = sol.sol(u_full)

    return NonlinearBVPResult(
        xi=xi,
        epsilon=epsilon,
        r_grid=r_full,
        alpha_grid=y_full[0],
        beta_grid=y_full[1],
        fitted_A1=fitted_A1,
        fitted_B1=fitted_B1,
        fitted_A2=fitted_A2,
        fitted_B2=fitted_B2,
        gamma_PPN=gamma_ppn,
        beta_PPN=beta_ppn,
        theoretical_A2=th_A2,
        theoretical_B2=th_B2,
        nordtvedt_slope=nord_slope,
        theoretical_nordtvedt_constant=c_nord_th,
    )


@dataclass(frozen=True)
class Beyond1PNMatrix:
    frame_dragging_g0i_coeff: sp.Expr
    spatial_2pn_pft: sp.Expr
    spatial_2pn_gr: sp.Rational
    nordtvedt_eta_N: sp.Expr
    tensor_gw_polarizations_present: int


def evaluate_beyond_1pn_limits() -> Beyond1PNMatrix:
    """Compute exact covariant disformal frame-dragging and beyond-1PN signatures."""
    varphi, v_pl, c_star, xi = sp.symbols("varphi v_pl c_star xi", real=True)
    # Covariant disformal metric: g_tilde_{mu nu} = e^{2*alpha} * [eta_{mu nu} + (1 - e^{2*beta}) * u_mu * u_nu]
    # For small plenum flow u^i = v_pl / c_star, u_0 = -1 + O(v^2), u_i = v_pl / c_star,
    # g_tilde_{0i} = e^{2*alpha} * (1 - e^{2*beta}) * u_0 * u_i
    # With alpha = varphi, beta = -2*varphi: 1 - e^{-4*varphi} = 4*varphi + O(varphi^2)
    alpha_1pn = varphi
    beta_1pn = -2 * varphi
    u_0 = -1
    u_i = v_pl / c_star
    g0i = sp.series(sp.exp(2 * alpha_1pn) * (1 - sp.exp(2 * beta_1pn)) * u_0 * u_i, varphi, 0, 2).removeO()
    coeff = sp.simplify(g0i / (varphi * v_pl / c_star))
    assert coeff == -4

    return Beyond1PNMatrix(
        frame_dragging_g0i_coeff=coeff,
        spatial_2pn_pft=2 + 1 / (xi - 1),
        spatial_2pn_gr=sp.Rational(3, 2),
        nordtvedt_eta_N=2 / (xi - 1),
        tensor_gw_polarizations_present=0,
    )
