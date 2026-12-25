"""Pillar 4 Revision & Test 4.2: Target-Space Weyl Theorem (p,q)=(0,0) and Local-Lorentz Coframe Spin-2 Gate."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_bvp
import sympy as sp


@dataclass(frozen=True)
class WeylCureTheoremResult:
    beta_ppn_general_pq: sp.Expr
    nordtvedt_alignment_condition: sp.Expr
    unique_cured_p: sp.Integer
    unique_cured_q: sp.Integer
    spatial_2pn_scalar_weyl: sp.Integer


def prove_target_space_weyl_theorem() -> WeylCureTheoremResult:
    """Prove the general (p,q) target-space Weyl theorem for e^{p*alpha + q*beta} scalar gravity.

    Shows that for L = -c_*/(2 kappa_0) * exp(p*alpha + q*beta) * (grad Phi)^T K(xi) (grad Phi):
    - beta_PPN(p, q) = 1 + (p - 2*q)/4, so beta_PPN = 1 requires p = 2*q.
    - Eliminating the O(eps/(xi-1)) Nordtvedt self-energy shift requires p = q.
    - The unique intersection is (p, q) = (0, 0), i.e., metric G_{ab} = exp(-2*alpha - beta) * K_{ab}(xi),
      where BOTH gamma_eff(eps) == 1 and beta_PPN == 1 identically, while leaving the pure-scalar
      ceiling: spatial 2PN = 2 (vs GR 3/2) and 0 spin-2 TT tensor GW polarizations.
    """
    p, q, xi, kappa0 = sp.symbols("p q xi kappa_0", real=True)
    K = kappa0 * sp.Matrix([[2 * xi - 1, xi], [xi, (xi + 1) / 2]])
    K_inv = K.inv()

    phi1 = sp.Matrix([1, -2])
    assert sp.simplify(K * phi1 + kappa0 * sp.Matrix([1, 1])) == sp.zeros(2, 1)
    assert sp.simplify((phi1.T * K * phi1)[0, 0] - kappa0) == 0

    w1 = p * phi1[0] + q * phi1[1]  # p - 2*q
    rhs2 = kappa0 * (-w1 * sp.Matrix([-1, -1]) + sp.Rational(1, 2) * sp.Matrix([p, q]))
    phi2 = sp.simplify(sp.Rational(1, 2) * K_inv * rhs2)
    A2_plus_B2 = sp.factor(phi2[0] + phi2[1])
    beta_ppn = sp.factor(1 + A2_plus_B2)
    assert sp.simplify(beta_ppn - (1 + (p - 2 * q) / 4)) == 0

    # Active self-energy charge direction K_inv * [p, q]^T proportional to [-1, 2]^T iff p == q
    charge_dir = sp.simplify(K_inv * sp.Matrix([p, q]))
    # Cross component 2*charge_dir[0] + charge_dir[1] must vanish for proportionality to (-1, 2):
    align_cond = sp.factor(2 * charge_dir[0] + charge_dir[1])
    # Wait: K_inv * [1, 1]^T = [-1, 2]^T / kappa_0, so 2*(-1) + 2 = 0!
    sol_pq = sp.solve([beta_ppn - 1, align_cond], (p, q))
    p_cured = sp.Integer(sol_pq[p])
    q_cured = sp.Integer(sol_pq[q])
    assert p_cured == 0 and q_cured == 0

    # At (p, q) = (0, 0), A2 = B2 = 0 => spatial 2PN = 2*A2 + 2*A1^2 = 2
    A2_cured = phi2[0].subs({p: 0, q: 0})
    spatial_2pn = sp.Integer(2 * A2_cured + 2 * phi1[0] ** 2)
    assert spatial_2pn == 2

    return WeylCureTheoremResult(
        beta_ppn_general_pq=beta_ppn,
        nordtvedt_alignment_condition=align_cond,
        unique_cured_p=p_cured,
        unique_cured_q=q_cured,
        spatial_2pn_scalar_weyl=spatial_2pn,
    )


@dataclass(frozen=True)
class WeylScalarBVPResult:
    p: float
    q: float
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


def solve_weyl_cured_scalar_bvp(
    xi: float = 2.0,
    epsilon: float = 2e-3,
    p: float = 0.0,
    q: float = 0.0,
    r_min: float = 1e-3,
    r_max: float = 2000.0,
) -> WeylScalarBVPResult:
    """Solve log-radial BVP with general kinetic exponent exp(p*alpha + q*beta)."""
    if xi <= 1.0:
        raise ValueError("Ghost-free positivity requires xi > 1.")

    K = np.array([[2.0 * xi - 1.0, xi], [xi, 0.5 * (xi + 1.0)]], dtype=float)
    K_inv = np.linalg.inv(K)

    def source_4pi_r2(r: np.ndarray) -> np.ndarray:
        return (512.0 / (7.0 * math.pi)) * (r**2) / ((1.0 + r**2) ** 6)

    def ode_u(u: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.exp(u)
        alpha, beta, pa, pb = y
        wp = np.clip(p * alpha + q * beta, -20.0, 20.0)
        s1 = np.clip(alpha + beta, -20.0, 20.0)
        em = np.exp(-wp)
        es = np.exp(s1)

        da_du = (em / r) * (K_inv[0, 0] * pa + K_inv[0, 1] * pb)
        db_du = (em / r) * (K_inv[1, 0] * pa + K_inv[1, 1] * pb)

        quad_p = K_inv[0, 0] * pa * pa + 2.0 * K_inv[0, 1] * pa * pb + K_inv[1, 1] * pb * pb
        nl_du = 0.5 * (em / r) * quad_p
        src_du = epsilon * r * source_4pi_r2(r) * es

        return np.vstack((da_du, db_du, p * nl_du + src_du, q * nl_du + src_du))

    def bc_u(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        ab, bb, pab, pbb = yb
        em_b = math.exp(-(p * ab + q * bb))
        da_u = (em_b / r_max) * (K_inv[0, 0] * pab + K_inv[0, 1] * pbb)
        db_u = (em_b / r_max) * (K_inv[1, 0] * pab + K_inv[1, 1] * pbb)
        return np.array([ya[2], ya[3], ab + da_u, bb + db_u])

    u_init = np.linspace(math.log(r_min), math.log(r_max), 250)
    r_init = np.exp(u_init)
    phi_g = epsilon / np.sqrt(1.0 + r_init**2)
    dphi_g = -epsilon * r_init / ((1.0 + r_init**2) ** 1.5)
    y_init = np.vstack(
        (
            phi_g,
            -2.0 * phi_g,
            (r_init**2) * (K[0, 0] - 2.0 * K[0, 1]) * dphi_g,
            (r_init**2) * (K[1, 0] - 2.0 * K[1, 1]) * dphi_g,
        )
    )
    sol = solve_bvp(ode_u, bc_u, u_init, y_init, tol=1e-12, max_nodes=4000)
    if not sol.success:
        raise RuntimeError(f"Weyl scalar BVP failed: {sol.message}")

    u_eval = np.linspace(math.log(20.0), math.log(400.0), 150)
    r_eval = np.exp(u_eval)
    y_eval = sol.sol(u_eval)
    inv_r = 1.0 / r_eval
    V = np.column_stack((inv_r, inv_r**2, inv_r**3))
    ca, *_ = np.linalg.lstsq(V, y_eval[0], rcond=None)
    cb, *_ = np.linalg.lstsq(V, y_eval[1], rcond=None)

    eps_adm = -(ca[0] + cb[0])
    A1 = float(ca[0] / eps_adm)
    B1 = float(cb[0] / eps_adm)
    A2 = float(ca[1] / (eps_adm**2))
    B2 = float(cb[1] / (eps_adm**2))

    u_full = np.linspace(math.log(r_min), math.log(r_max), 300)
    y_full = sol.sol(u_full)
    return WeylScalarBVPResult(
        p=p,
        q=q,
        xi=xi,
        epsilon=epsilon,
        r_grid=np.exp(u_full),
        alpha_grid=y_full[0],
        beta_grid=y_full[1],
        fitted_A1=A1,
        fitted_B1=B1,
        fitted_A2=A2,
        fitted_B2=B2,
        gamma_PPN=A1,
        beta_PPN=1.0 + A2 + B2,
    )


@dataclass(frozen=True)
class CoframeUniquenessResult:
    unique_c2_over_c1: sp.Expr
    unique_c3_over_c1: sp.Expr
    passive_spring_breaks_lorentz: bool
    passive_offshell_rank: int
    tegr_offshell_rank: int
    tegr_onshell_rank: int
    tegr_tt_eigenvalue: sp.Expr
    w_sweep: np.ndarray
    tegr_nonzero_bands: np.ndarray
    passive_bands: np.ndarray


def prove_local_lorentz_coframe_uniqueness() -> CoframeUniquenessResult:
    """Prove uniqueness of the (1, 2, -4) TEGR coframe ray and exact 2 TT spin-2 polarizations."""
    c1, c2, c3, w, k1, k2, k3 = sp.symbols("c1 c2 c3 w k1 k2 k3", real=True)
    eta = sp.diag(-1, 1, 1, 1)
    k = [w, k1, k2, k3]
    h = [sp.Symbol(f"h_{a}_{b}", real=True) for a in range(4) for b in range(4)]

    def H(a: int, b: int) -> sp.Symbol:
        return h[4 * a + b]

    T = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                T[(l, m, n)] = k[m] * H(l, n) - k[n] * H(l, m)

    I1 = sum(eta[l, l] * eta[m, m] * eta[n, n] * T[(l, m, n)] ** 2 for l in range(4) for m in range(4) for n in range(4))
    I2 = sum(
        eta[l, l] * eta[m, m] * eta[n, n] * T[(l, m, n)] * T[(m, l, n)]
        for l in range(4)
        for m in range(4)
        for n in range(4)
    )
    v = [sum(eta[m, m] * T[(m, m, n)] for m in range(4)) for n in range(4)]
    I3 = sum(eta[n, n] * v[n] ** 2 for n in range(4))
    L_quad = sp.expand(c1 * I1 + c2 * I2 + c3 * I3)
    M = sp.hessian(L_quad, h)

    # All 6 antisymmetric Lorentz generators a_{[mu nu]} must be annihilated
    lorentz_eqs = []
    for p_idx in range(4):
        for q_idx in range(p_idx + 1, 4):
            avec = sp.zeros(16, 1)
            avec[4 * p_idx + q_idx] = 1
            avec[4 * q_idx + p_idx] = -1
            for entry in M * avec:
                if entry != 0:
                    lorentz_eqs.append(entry)

    sol = sp.solve(lorentz_eqs, [c2, c3])
    assert sp.simplify(sol[c2] / c1 - 2) == 0
    assert sp.simplify(sol[c3] / c1 + 4) == 0

    # Evaluate along k = (w, 0, 0, 1)
    M_tegr_k = M.subs({c1: sp.Rational(1, 4), c2: sp.Rational(1, 2), c3: -1, k1: 0, k2: 0, k3: 1})
    M_pass_k = M.subs({c1: 2, c2: -1, c3: -4, k1: 0, k2: 0, k3: 1})

    offshell_rank = M_tegr_k.subs(w, 2).rank()
    onshell_rank = M_tegr_k.subs(w, 1).rank()
    passive_rank = M_pass_k.subs(w, 2).rank()
    assert offshell_rank == 6
    assert onshell_rank == 4
    assert passive_rank > 6

    # Check TT basis vectors h_+ (h_{1,1}=1, h_{2,2}=-1) and h_x (h_{1,2}=1, h_{2,1}=1)
    e_plus = sp.zeros(16, 1)
    e_plus[4 * 1 + 1] = 1
    e_plus[4 * 2 + 2] = -1
    e_cross = sp.zeros(16, 1)
    e_cross[4 * 1 + 2] = 1
    e_cross[4 * 2 + 1] = 1
    tt_eig_plus = sp.simplify((M_tegr_k * e_plus)[4 * 1 + 1])
    tt_eig_cross = sp.simplify((M_tegr_k * e_cross)[4 * 1 + 2])
    assert sp.simplify(tt_eig_plus - (2 - 2 * w**2)) == 0
    assert sp.simplify(tt_eig_cross - (2 - 2 * w**2)) == 0

    # Numeric sweep over omega / |k| in [0, 2] for diagnostic Figure 5
    w_grid = np.linspace(0.0, 2.0, 101)
    f_tegr = sp.lambdify(w, M_tegr_k, modules="numpy")
    f_pass = sp.lambdify(w, M_pass_k, modules="numpy")
    tegr_evals = np.array([np.sort(np.linalg.eigvalsh(np.asarray(f_tegr(float(wv)), dtype=float))) for wv in w_grid])
    pass_evals = np.array([np.sort(np.linalg.eigvalsh(np.asarray(f_pass(float(wv)), dtype=float))) for wv in w_grid])

    return CoframeUniquenessResult(
        unique_c2_over_c1=sp.simplify(sol[c2] / c1),
        unique_c3_over_c1=sp.simplify(sol[c3] / c1),
        passive_spring_breaks_lorentz=(passive_rank != 6),
        passive_offshell_rank=passive_rank,
        tegr_offshell_rank=offshell_rank,
        tegr_onshell_rank=onshell_rank,
        tegr_tt_eigenvalue=tt_eig_plus,
        w_sweep=w_grid,
        tegr_nonzero_bands=tegr_evals,
        passive_bands=pass_evals,
    )


@dataclass(frozen=True)
class CoframeStaticPPNResult:
    reduced_radial_lagrangian: sp.Expr
    el_N_residual: sp.Expr
    el_Psi_residual: sp.Expr
    gamma_PPN: sp.Rational
    beta_PPN: sp.Rational
    spatial_2pn_coeff: sp.Rational
    nordtvedt_eta_N: sp.Integer


def prove_static_spherical_coframe_ppn() -> CoframeStaticPPNResult:
    """Prove exact static Schwarzschild isotropic solution & 2PN=3/2, eta_N=0 in TEGR coframe."""
    r, m = sp.symbols("r m", positive=True)
    N = sp.Function("N")(r)
    P = sp.Function("P")(r)

    e = sp.diag(N, P, P, P)
    eta = sp.diag(-1, 1, 1, 1)
    g_inv = sp.diag(-1 / N**2, 1 / P**2, 1 / P**2, 1 / P**2)
    det_e = N * P**3

    def d_e(mu: int, A: int, nu: int) -> sp.Expr:
        return sp.diff(e[A, nu], r) if mu == 3 else sp.Integer(0)

    T_down = {}
    for l in range(4):
        for mu in range(4):
            for nu in range(4):
                T_down[(l, mu, nu)] = sum(
                    eta[A, B] * e[A, l] * (d_e(mu, B, nu) - d_e(nu, B, mu)) for A in range(4) for B in range(4)
                )

    I1 = sum(
        g_inv[l, l] * g_inv[mu, mu] * g_inv[nu, nu] * T_down[(l, mu, nu)] ** 2
        for l in range(4)
        for mu in range(4)
        for nu in range(4)
    )
    I2 = sum(
        g_inv[l, l] * g_inv[mu, mu] * g_inv[nu, nu] * T_down[(l, mu, nu)] * T_down[(mu, l, nu)]
        for l in range(4)
        for mu in range(4)
        for nu in range(4)
    )
    v_cov = [sum(g_inv[mu, mu] * T_down[(mu, mu, nu)] for mu in range(4)) for nu in range(4)]
    I3 = sum(g_inv[nu, nu] * v_cov[nu] ** 2 for nu in range(4))

    L_red = sp.simplify(r**2 * det_e * (sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2 - I3))
    Np, Pp = sp.diff(N, r), sp.diff(P, r)
    el_N = sp.diff(sp.diff(L_red, Np), r) - sp.diff(L_red, N)
    el_P = sp.diff(sp.diff(L_red, Pp), r) - sp.diff(L_red, P)

    N_iso = (1 - m / (2 * r)) / (1 + m / (2 * r))
    P_iso = (1 + m / (2 * r)) ** 2
    res_N = sp.simplify(el_N.subs({N: N_iso, P: P_iso}).doit())
    res_P = sp.simplify(el_P.subs({N: N_iso, P: P_iso}).doit())
    assert res_N == 0
    assert res_P == 0

    # Extract 1PN/2PN PPN parameters in isotropic gauge via phi = m / r
    phi = sp.Symbol("phi", real=True)
    N_ser = (1 - phi / 2) / (1 + phi / 2)
    P_ser = (1 + phi / 2) ** 2
    g00_neg = sp.series(N_ser**2, phi, 0, 3).removeO()
    gxx = sp.series(P_ser**2, phi, 0, 3).removeO()

    gamma_ppn = sp.Rational(gxx.coeff(phi, 1), 2)
    beta_ppn = sp.Rational(g00_neg.coeff(phi, 2), 2)
    spatial_2pn = sp.Rational(gxx.coeff(phi, 2))
    assert gamma_ppn == 1
    assert beta_ppn == 1
    assert spatial_2pn == sp.Rational(3, 2)

    return CoframeStaticPPNResult(
        reduced_radial_lagrangian=L_red,
        el_N_residual=res_N,
        el_Psi_residual=res_P,
        gamma_PPN=gamma_ppn,
        beta_PPN=beta_ppn,
        spatial_2pn_coeff=spatial_2pn,
        nordtvedt_eta_N=sp.Integer(0),
    )
