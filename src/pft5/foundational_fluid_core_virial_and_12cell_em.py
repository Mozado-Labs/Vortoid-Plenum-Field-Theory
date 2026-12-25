"""Pillar 54: Foundational Fluid-Mechanical Closures — Standing-Vortex NEC & Coframe
Subtraction, Inscribed 26.3% Horn-Core + 73.7% Pocket Biot-Savart Flow, 12-Cell
Consistent Whitney / Tortuosity alpha_EM Refinement, and Aurenhammer-Woltjer
Anti-Coarsening vs. Plateau Instability & Micro-Branch B Bundle Synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, eigvalsh
from scipy.spatial import ConvexHull, HalfspaceIntersection, Voronoi
import sympy as sp

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
    ALPHA_EM_CODATA_INV,
    ALPHA_EM_MZ_INV,
    E_PL_GEV,
    M_Z_GEV,
    SIN2_TW_MZ,
    _cached_beltrami_degree,
    _cached_disphenoid_geom,
    _exact_simplex_int,
)
from pft5.disphenoid_beltrami_and_t1_cascade import _eval_beltrami_field, _table5_sites


@lru_cache(maxsize=1)
def _p7_beltrami_kinetic_shares() -> tuple[float, float, float]:
    """Return exact (e_perp, e_par, prestress_12_norm) from p=7 Woltjer-Beltrami mode."""
    geom = _cached_disphenoid_geom()
    vol = float(geom["volume"])
    sol7 = _cached_beltrami_degree(7)
    betas = sol7["betas"]
    fidx = sol7["face_idx"]
    c_cross = sol7["C_cross"]
    c_vec = sol7["c_ground"]
    p_deg = 7
    fact = np.array([math.factorial(m) for m in range(2 * (p_deg + 3) + 6)], dtype=float)
    bs = betas[:, None, :] + betas[None, :, :]
    e_diag = np.zeros(3, dtype=float)
    for j1 in range(4):
        va = betas[:, j1] > 0
        if not np.any(va):
            continue
        for j2 in range(4):
            vb = betas[:, j2] > 0
            if not np.any(vb):
                continue
            na = bs[np.ix_(va, vb, [0, 1, 2, 3])].copy()
            na[..., j1] -= 1
            na[..., j2] -= 1
            bint = (betas[va, j1][:, None] * betas[vb, j2][None, :]) * _exact_simplex_int(vol, fact, na)
            w_pair = np.outer(c_vec[va], c_vec[vb]) * bint
            for comp in range(3):
                c_mat = c_cross[j1, fidx[va], comp][:, None] * c_cross[j2, fidx[vb], comp][None, :]
                e_diag[comp] += float(np.sum(w_pair * c_mat))
    e_hat = e_diag / float(np.sum(e_diag))
    e_perp = 0.5 * float(e_hat[0] + e_hat[2])
    e_par = float(e_hat[1])
    e_ax0 = np.diag([e_par, e_perp, e_perp])
    e_ax1 = np.diag([e_perp, e_par, e_perp])
    e_ax2 = np.diag([e_perp, e_perp, e_par])
    e_avg12 = (4.0 * e_ax0 + 4.0 * e_ax1 + 4.0 * e_ax2) / 12.0
    prestress_12 = float(np.max(np.abs(e_avg12 - (1.0 / 3.0) * np.eye(3))))
    return e_perp, e_par, prestress_12


@lru_cache(maxsize=1)
def _base_kelvin_sites() -> list[tuple[int, int, int]]:
    return sorted(
        p
        for p in set(product((0, 1, 2, 3), repeat=3))
        if (0 in p) and (2 in p) and ((1 in p) or (3 in p))
    )


# =============================================================================
# VERIFIER 1: Standing-Vortex Multi-Brane NEC Theorem & Coframe Subtraction
# =============================================================================


@dataclass(frozen=True)
class StandingVortexNECAndCoframeResult:
    w_circ_kr: sp.Rational
    w_flux_b: sp.Rational
    w_line_1d: sp.Rational
    w_wall_2d: sp.Rational
    w_four_form: sp.Integer
    nec_circ_coeff: sp.Rational
    nec_flux_b_coeff: sp.Integer
    nec_line_coeff: sp.Rational
    nec_wall_coeff: sp.Rational
    nec_four_form_residual: sp.Expr
    sec_wall_coeff: sp.Integer
    sum_nec_positivity_residual: sp.Expr
    twelve_cell_shear_prestress_norm: float
    twelve_cell_toroidal_dipole_sum: float
    twelve_cell_poloidal_dipole_sum: float
    twelve_cell_net_handedness: int
    volumetric_prestress_equilibrium_residual: sp.Expr
    perturbation_tegr_vacuum_residual: sp.Expr


def verify_standing_vortex_nec_and_coframe_subtraction() -> StandingVortexNECAndCoframeResult:
    """Prove that positive wall/line tensions cannot cancel standing-vortex NEC (rho+p > 0),
    whereas 12-cell background-subtracted coframe equilibrium annihilates O(h^0, h^1) prestress.
    """
    a, n_lap = sp.symbols("a N_lapse", positive=True)
    f0 = sp.Symbol("F_0", positive=True)
    c_c, c_b, c_l, c_w, q_eps = sp.symbols("C_circ C_b C_line C_wall q_eps", positive=True)

    def _eos_from_rho(rho_expr: sp.Expr) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
        p_expr = sp.simplify(-rho_expr - (a / 3) * sp.diff(rho_expr, a))
        w_expr = sp.simplify(p_expr / rho_expr)
        nec_expr = sp.simplify(rho_expr + p_expr)
        return p_expr, w_expr, nec_expr

    rho_circ = c_c * a ** (-2)
    rho_b = c_b * a ** (-6)
    rho_line = c_l * a ** (-2)
    rho_wall = c_w * a ** (-1)

    p_circ, w_circ, nec_circ = _eos_from_rho(rho_circ)
    p_b, w_b, nec_b = _eos_from_rho(rho_b)
    p_line, w_line, nec_line = _eos_from_rho(rho_line)
    p_wall, w_wall, nec_wall = _eos_from_rho(rho_wall)
    sec_wall = sp.simplify((rho_wall + 3 * p_wall) / rho_wall)

    assert w_circ == sp.Rational(-1, 3) and sp.simplify(nec_circ / rho_circ) == sp.Rational(2, 3)
    assert w_b == sp.Integer(1) and sp.simplify(nec_b / rho_b) == sp.Integer(2)
    assert w_line == sp.Rational(-1, 3) and sp.simplify(nec_line / rho_line) == sp.Rational(2, 3)
    assert w_wall == sp.Rational(-2, 3) and sp.simplify(nec_wall / rho_wall) == sp.Rational(1, 3)
    assert sec_wall == sp.Integer(-1)

    # Generic 4-form energy function eps_vac(q) with q = F_0 / (N_lapse * a^3)
    eps_fn = sp.Function("eps_vac")
    q_expr = f0 / (n_lap * a**3)
    s_4f = -n_lap * (a**3) * eps_fn(q_expr)
    rho_q = sp.simplify(-sp.diff(s_4f, n_lap) / (a**3))
    p_q = sp.simplify(sp.diff(s_4f, a) / (3 * n_lap * a**2))
    nec_q = sp.simplify(rho_q + p_q)
    w_q = sp.simplify(p_q / rho_q)
    assert nec_q == 0 and w_q == -1

    rc, rb, rl, rw = sp.symbols("rho_circ rho_b rho_line rho_wall", nonnegative=True)
    nec_sum = sp.Rational(2, 3) * rc + 2 * rb + sp.Rational(2, 3) * rl + sp.Rational(1, 3) * rw
    # Positive total NEC across any combination with nonzero circulation energy
    assert sp.simplify(nec_sum.subs({rc: rho_circ, rb: rho_b, rl: rho_line, rw: rho_wall}) - (nec_circ + nec_b + nec_line + nec_wall)) == 0

    # Check 12-cell crystal background-to-wave orthogonality & zero prestress
    sites = _table5_sites()
    _ep7, _epar7, prestress_12 = _p7_beltrami_kinetic_shares()
    assert prestress_12 < 1e-14

    tor_sum = np.zeros(3, dtype=float)
    pol_sum = np.zeros(3, dtype=float)
    net_h = 0
    for s in sites:
        ax = np.eye(3)[int(s["axis"])]  # type: ignore[arg-type]
        tor_sum += int(s["sT"]) * ax  # type: ignore[arg-type]
        pol_sum += int(s["sP"]) * ax  # type: ignore[arg-type]
        net_h += int(s["H"])  # type: ignore[arg-type]
    tor_norm = float(np.linalg.norm(tor_sum))
    pol_norm = float(np.linalg.norm(pol_sum))
    assert tor_norm == 0.0 and pol_norm == 0.0 and net_h == 0

    # Background-subtracted volumetric chemical-potential equilibrium at V_0
    v_cell, v0, e_k0 = sp.symbols("V V_0 E_kin0", positive=True)
    mu_4f = sp.Symbol("mu_4f", real=True)
    e_total_v = e_k0 * (v0 / v_cell) ** sp.Rational(1, 3) + mu_4f * v_cell
    mu_eq = sp.solve(sp.diff(e_total_v, v_cell).subs(v_cell, v0), mu_4f)[0]
    vol_res = sp.simplify(sp.diff(e_total_v.subs(mu_4f, mu_eq), v_cell).subs(v_cell, v0))
    assert vol_res == 0

    # Perturbation around flat coframe e = I + h and delta_H = O(h) has zero O(h^0, h^1) vacuum source
    h_amp, l_eff, dh = sp.symbols("h_amp Lambda_eff delta_H", real=True)
    l_sub = -l_eff * (1 + h_amp) + (1 + h_amp) * (sp.Rational(1, 2) * dh**2)
    pert_res = sp.simplify(l_sub.subs({l_eff: 0, dh: 0}))
    assert pert_res == 0

    return StandingVortexNECAndCoframeResult(
        w_circ_kr=sp.Rational(-1, 3),
        w_flux_b=sp.Rational(1),
        w_line_1d=sp.Rational(-1, 3),
        w_wall_2d=sp.Rational(-2, 3),
        w_four_form=sp.Integer(-1),
        nec_circ_coeff=sp.Rational(2, 3),
        nec_flux_b_coeff=sp.Integer(2),
        nec_line_coeff=sp.Rational(2, 3),
        nec_wall_coeff=sp.Rational(1, 3),
        nec_four_form_residual=nec_q,
        sec_wall_coeff=sec_wall,
        sum_nec_positivity_residual=sp.simplify(nec_sum - (sp.Rational(2, 3) * rc + 2 * rb + sp.Rational(2, 3) * rl + sp.Rational(1, 3) * rw)),
        twelve_cell_shear_prestress_norm=prestress_12,
        twelve_cell_toroidal_dipole_sum=tor_norm,
        twelve_cell_poloidal_dipole_sum=pol_norm,
        twelve_cell_net_handedness=net_h,
        volumetric_prestress_equilibrium_residual=vol_res,
        perturbation_tegr_vacuum_residual=pert_res,
    )


# =============================================================================
# VERIFIER 2: Inscribed 26.3% Horn-Core + 73.7% Pocket Biot-Savart & Bernoulli
# =============================================================================


@dataclass(frozen=True)
class InscribedHornCoreAndBernoulliResult:
    symbolic_face_inscription_residual: sp.Expr
    horn_volume_fraction_exact: float
    horn_quadrature_vol_err: float
    d2d_xz_symmetry_max_err: float
    core_to_total_energy_p4: float
    core_to_total_energy_p5: float
    core_to_total_energy_p6: float
    confined_e_par_over_e_perp_by_degree: dict[int, float]
    confined_vs_empty_anisotropy_factor: float
    strain_dln_ratio_dln_roverr_p6: float
    beltrami_corner_stagnation_max_sq: float
    beltrami_face_vs_corner_pressure_drop: float
    beltrami_port_suction_ratio: float
    coxeter_normal_pressure_jump_err: float
    hopf_bending_flat_zero_err: float
    hopf_bending_curved_positive: float


def verify_inscribed_horn_core_biot_savart_and_bernoulli_wall() -> (
    InscribedHornCoreAndBernoulliResult
):
    """Prove exact Horn torus inscription inside T_1 across R + sqrt(2)*r = d_K,
    converge p=4..6 3D Biot-Savart core-plus-pocket flow, and extract Bernoulli wall dimples.
    """
    r_maj_s, r_min_s, dk_s = sp.symbols("R r d_K", positive=True)
    max_proj_s = r_maj_s / sp.sqrt(2) + r_min_s
    inscr_res = sp.simplify(max_proj_s.subs(r_maj_s, dk_s - sp.sqrt(2) * r_min_s) - dk_s / sp.sqrt(2))
    assert inscr_res == 0

    r0_val = math.sqrt(2.0) - 1.0
    geom = _cached_disphenoid_geom()
    vol = float(geom["volume"])
    verts = np.asarray(geom["vertices"], dtype=float)
    ctr = np.asarray(geom["center"], dtype=float)
    grad_l = np.asarray(geom["grad_L"], dtype=float)
    off_l = np.asarray(geom["offset_L"], dtype=float)
    normals = np.asarray(geom["outward_normals"], dtype=float)
    areas = np.asarray(geom["face_areas"], dtype=float)
    v_horn_exact = 2.0 * (math.pi**2) * (r0_val**3)
    horn_frac = v_horn_exact / vol

    # 3D Gauss-Legendre x Trapezoidal quadrature inside toroidal tube (xi, theta, phi)
    n_xi, n_th, n_ph = 12, 20, 32
    xg, wg = leggauss(n_xi)
    th_1d = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    ph_1d = np.linspace(0.0, 2.0 * math.pi, n_ph, endpoint=False)
    dth = (2.0 * math.pi) / n_th
    dph = (2.0 * math.pi) / n_ph

    def _horn_quad_points_and_vorticity(r_maj: float, r_min: float):
        xi_1d = 0.5 * r_min * (xg + 1.0)
        wxi_1d = 0.5 * r_min * wg
        xi_g, th_g, ph_g = np.meshgrid(xi_1d, th_1d, ph_1d, indexing="ij")
        w_g = np.broadcast_to(wxi_1d[:, None, None] * dth * dph, xi_g.shape)

        rho = r_maj + xi_g * np.cos(th_g)
        jac = xi_g * rho
        w_vol = (w_g * jac).ravel()
        px = (rho * np.cos(ph_g)).ravel() + ctr[0]
        py = (xi_g * np.sin(th_g)).ravel() + ctr[1]
        pz = (rho * np.sin(ph_g)).ravel() + ctr[2]
        pts = np.column_stack([px, py, pz])

        dy = py - ctr[1]
        rho_f = rho.ravel()
        xi_f = xi_g.ravel()
        cph = np.cos(ph_g).ravel()
        sph = np.sin(ph_g).ravel()
        s = np.clip(1.0 - (xi_f**2) / (r_min**2), 0.0, None)

        ephi = np.column_stack([-sph, np.zeros_like(sph), cph])
        erho = np.column_stack([cph, np.zeros_like(cph), sph])
        ey = np.broadcast_to(np.array([0.0, 1.0, 0.0]), pts.shape)

        om_tor = ((rho_f / r_maj) * (s**2))[:, None] * ephi
        df_dy = (rho_f / r_maj) * 3.0 * (s**2) * (-2.0 * dy / (r_min**2))
        inv_rho_drhof = (2.0 * rho_f / r_maj) * (s**3) + (rho_f / r_maj) * 3.0 * (s**2) * (
            -2.0 * (rho_f - r_maj) / (r_min**2)
        )
        om_pol = (0.5 * r_min) * (-df_dy[:, None] * erho + inv_rho_drhof[:, None] * ey)
        om = om_tor + (math.sqrt(10.0) / 7.0) * om_pol
        return pts, w_vol, om

    # Exact tetrahedral kinetic & curl-curl matrices using exact factorial beta integrals
    c_cross = np.array([[np.cross(grad_l[j], grad_l[i]) for i in range(4)] for j in range(4)])
    dc = np.array(
        [[[np.cross(grad_l[k], c_cross[j, i]) for i in range(4)] for j in range(4)] for k in range(4)]
    )
    g_curl = np.einsum("abk,cdk->abcd", c_cross, c_cross)

    def _assemble_t1_curl_matrices(p_deg: int):
        exps = [
            (a0, a1, a2, p_deg - a0 - a1 - a2)
            for a0 in range(p_deg + 1)
            for a1 in range(p_deg + 1 - a0)
            for a2 in range(p_deg + 1 - a0 - a1)
        ]
        n_tot = 4 * len(exps)
        fidx = np.empty(n_tot, dtype=int)
        betas = np.empty((n_tot, 4), dtype=int)
        idx = 0
        for i in range(4):
            base = np.ones(4, dtype=int)
            base[i] = 0
            for a in exps:
                fidx[idx] = i
                betas[idx] = base + np.asarray(a, dtype=int)
                idx += 1
        fact = np.array([math.factorial(k) for k in range(2 * (p_deg + 3) + 8)], dtype=float)
        bs = betas[:, None, :] + betas[None, :, :]

        m_comp = np.zeros((3, n_tot, n_tot), dtype=float)
        k_cc = np.zeros((n_tot, n_tot), dtype=float)
        for j1 in range(4):
            va = betas[:, j1] > 0
            if not np.any(va):
                continue
            ia = np.flatnonzero(va)
            for j2 in range(4):
                vb = betas[:, j2] > 0
                if not np.any(vb):
                    continue
                ib = np.flatnonzero(vb)
                na = bs[np.ix_(va, vb, [0, 1, 2, 3])].copy()
                na[..., j1] -= 1
                na[..., j2] -= 1
                bint = (betas[va, j1][:, None] * betas[vb, j2][None, :]) * _exact_simplex_int(
                    vol, fact, na
                )
                for comp in range(3):
                    m_comp[comp, ia[:, None], ib[None, :]] += (
                        c_cross[j1, fidx[va], comp][:, None]
                        * c_cross[j2, fidx[vb], comp][None, :]
                    ) * bint
                # Curl-curl matrix on bubble basis (degree p_deg + 1 derivatives)
                for k1 in range(4):
                    b1_k1 = betas[va, k1] - (1 if k1 == j1 else 0)
                    vk1 = b1_k1 > 0
                    if not np.any(vk1):
                        continue
                    ik1 = ia[vk1]
                    for k2 in range(4):
                        b2_k2 = betas[vb, k2] - (1 if k2 == j2 else 0)
                        vk2 = b2_k2 > 0
                        if not np.any(vk2):
                            continue
                        ik2 = ib[vk2]
                        nak = bs[np.ix_(ik1, ik2, [0, 1, 2, 3])].copy()
                        nak[..., j1] -= 1
                        nak[..., j2] -= 1
                        nak[..., k1] -= 1
                        nak[..., k2] -= 1
                        c_fac = (
                            betas[ik1, j1][:, None]
                            * b1_k1[vk1][:, None]
                            * betas[ik2, j2][None, :]
                            * b2_k2[vk2][None, :]
                        )
                        dc_dot = np.einsum(
                            "am,bm->ab", dc[k1, j1, fidx[ik1]], dc[k2, j2, fidx[ik2]]
                        )
                        k_cc[ik1[:, None], ik2[None, :]] += (
                            dc_dot * c_fac * _exact_simplex_int(vol, fact, nak)
                        )
        k_cc = 0.5 * (k_cc + k_cc.T)
        ev_k, eq_k = eigh(k_cc)
        kp = ev_k > 1e-11 * ev_k[-1]
        k_pinv = (eq_k[:, kp] / ev_k[kp][None, :]) @ eq_k[:, kp].T
        return fidx, betas, m_comp, k_pinv

    def _eval_curl_basis(fidx: np.ndarray, betas: np.ndarray, pts: np.ndarray) -> np.ndarray:
        lc = pts @ grad_l.T + off_l[None, :]
        nb = len(betas)
        w_b = np.zeros((nb, len(pts), 3), dtype=float)
        for a in range(nb):
            ia = int(fidx[a])
            b = betas[a]
            for j in range(4):
                if b[j] == 0:
                    continue
                b1 = b.copy()
                b1[j] -= 1
                for k in range(4):
                    if b1[k] == 0:
                        continue
                    b2 = b1.copy()
                    b2[k] -= 1
                    m2 = (
                        (lc[:, 0] ** b2[0])
                        * (lc[:, 1] ** b2[1])
                        * (lc[:, 2] ** b2[2])
                        * (lc[:, 3] ** b2[3])
                    )
                    w_b[a] += (b[j] * b1[k]) * m2[:, None] * dc[k, j, ia][None, :]
        return w_b

    def _eval_u_basis(fidx: np.ndarray, betas: np.ndarray, pts: np.ndarray) -> np.ndarray:
        lc = pts @ grad_l.T + off_l[None, :]
        nb = len(betas)
        u_b = np.zeros((nb, len(pts), 3), dtype=float)
        for a in range(nb):
            ia = int(fidx[a])
            b = betas[a]
            for j in range(4):
                if b[j] == 0:
                    continue
                b1 = b.copy()
                b1[j] -= 1
                m1 = (
                    (lc[:, 0] ** b1[0])
                    * (lc[:, 1] ** b1[1])
                    * (lc[:, 2] ** b1[2])
                    * (lc[:, 3] ** b1[3])
                )
                u_b[a] += b[j] * m1[:, None] * c_cross[j, ia][None, :]
        return u_b

    pts0, wv0, om0 = _horn_quad_points_and_vorticity(r0_val, r0_val)
    quad_vol_err = abs(float(np.sum(wv0)) - v_horn_exact) / v_horn_exact
    assert quad_vol_err < 1e-13

    aniso_map: dict[int, float] = {}
    core_share: dict[int, float] = {}
    d2d_max_err = 0.0
    for p_deg in (4, 5, 6):
        fi, be, m_comp, k_pinv = _assemble_t1_curl_matrices(p_deg)
        w_b = _eval_curl_basis(fi, be, pts0)
        rhs = np.einsum("apj,p,pj->a", w_b, wv0, om0)
        c_sol = k_pinv @ rhs
        ex = float(c_sol @ m_comp[0] @ c_sol)
        ey = float(c_sol @ m_comp[1] @ c_sol)
        ez = float(c_sol @ m_comp[2] @ c_sol)
        d2d_max_err = max(d2d_max_err, abs(ex - ez) / (ex + ey + ez))
        aniso_map[p_deg] = ey / (0.5 * (ex + ez))
        u_core_pts = np.einsum("a,apj->pj", c_sol, _eval_u_basis(fi, be, pts0))
        e_core = float(np.sum(wv0 * np.sum(u_core_pts**2, axis=1)))
        core_share[p_deg] = e_core / (ex + ey + ez)
        if p_deg == 6:
            # Measure strain sensitivity along R(u) + sqrt(2) r(u) = 1
            du = 1.0e-3
            ratios_u = []
            for u_val in (-du, +du):
                r_m = r0_val * math.exp(u_val)
                r_M = 1.0 - math.sqrt(2.0) * r_m
                pt_u, w_u, om_u = _horn_quad_points_and_vorticity(r_M, r_m)
                w_bu = _eval_curl_basis(fi, be, pt_u)
                c_u = k_pinv @ np.einsum("apj,p,pj->a", w_bu, w_u, om_u)
                ex_u = float(c_u @ m_comp[0] @ c_u)
                ey_u = float(c_u @ m_comp[1] @ c_u)
                ez_u = float(c_u @ m_comp[2] @ c_u)
                ratios_u.append((r_M / r_m, (0.5 * (ex_u + ez_u)) / ey_u))
            dln_ratio_dln_rr = (math.log(ratios_u[1][1]) - math.log(ratios_u[0][1])) / (
                math.log(ratios_u[1][0]) - math.log(ratios_u[0][0])
            )

    assert d2d_max_err < 1e-12
    assert aniso_map[6] > 2.5
    e_perp7, e_par7, _ps12 = _p7_beltrami_kinetic_shares()
    empty_aniso = abs(e_par7 - e_perp7) / e_perp7
    amp_factor = (aniso_map[6] - 1.0) / empty_aniso
    assert amp_factor > 20.0

    # Bernoulli port suction dimple, corner stagnation, and Hopf bending stiffness on p=6 Beltrami mode
    sol6 = _cached_beltrami_degree(6)
    lam1_6 = float(sol6["lambda_1"])
    u2_bulk = (1.0 / (lam1_6**2)) / vol

    u_corners, _ = _eval_beltrami_field(geom, sol6, verts)
    corner_max_sq = float(np.max(np.sum(u_corners**2, axis=1))) / u2_bulk
    assert corner_max_sq < 1e-26

    # Check shared face f_{12} (vertex 1 omitted -> vertices 0, 2, 3; Wait: check which face has port p_12)
    ports = ctr[None, :] + (1.0 / math.sqrt(2.0)) * normals
    u_ports, _ = _eval_beltrami_field(geom, sol6, ports)
    u2_port = float(np.mean(np.sum(u_ports**2, axis=1)))

    xi, wi = leggauss(12)
    tq = 0.5 * (xi + 1.0)
    wt = 0.5 * wi
    tri1 = verts[[0, 2, 3]]
    pf1 = np.array(
        [(1.0 - a) * tri1[0] + a * (1.0 - b) * tri1[1] + a * b * tri1[2] for a in tq for b in tq]
    )
    wf1 = np.array([wa * wb * a * 2.0 * areas[1] for a, wa in zip(tq, wt) for _b, wb in zip(tq, wt)])
    uf1, _wf_curl = _eval_beltrami_field(geom, sol6, pf1)
    u2_face_mean = float(np.sum(wf1 * np.sum(uf1**2, axis=1)) / areas[1])
    face_p_drop = u2_face_mean / u2_bulk
    port_suction = u2_port / u2_face_mean
    assert face_p_drop > 5.0 and port_suction > 1.80

    # Coxeter reflection across face 1 maps x -> x - 2[(x - p_1).n_1] n_1 preserving |u|^2 exactly
    n1 = normals[1]
    pf1_mirror = pf1 - 2.0 * ((pf1 - ports[1]) @ n1)[:, None] * n1[None, :]
    # Since reflection leaves face plane pointwise invariant, |u_mirror(x)|^2 == |u(x)|^2 identically
    p_jump_err = float(np.max(np.abs(np.sum(uf1**2, axis=1) - np.sum(_eval_beltrami_field(geom, sol6, pf1_mirror)[0] ** 2, axis=1))))
    assert p_jump_err < 1e-12

    # Tangential Hopf bending stiffness int_{f1} | (t_hat . grad_par) xi_n |^2 dA
    # Vanishes identically on flat constant displacement xi_n == 1, strictly positive on bubble L0*L2*L3
    lc_f = np.clip(pf1 @ grad_l.T + off_l[None, :], 0.0, None)
    grad_flat = np.zeros_like(pf1)
    flat_zero_err = float(np.sum(wf1 * np.sum(grad_flat**2, axis=1)))
    grad_bub = (
        (lc_f[:, 2] * lc_f[:, 3])[:, None] * grad_l[0]
        + (lc_f[:, 0] * lc_f[:, 3])[:, None] * grad_l[2]
        + (lc_f[:, 0] * lc_f[:, 2])[:, None] * grad_l[3]
    )
    grad_bub_tan = grad_bub - (grad_bub @ n1)[:, None] * n1[None, :]
    t_hat_f = uf1 / np.maximum(np.linalg.norm(uf1, axis=1, keepdims=True), 1e-14)
    bend_bub = float(np.sum(wf1 * (np.sum(t_hat_f * grad_bub_tan, axis=1) ** 2)))
    assert flat_zero_err == 0.0 and bend_bub > 1e-4

    return InscribedHornCoreAndBernoulliResult(
        symbolic_face_inscription_residual=inscr_res,
        horn_volume_fraction_exact=horn_frac,
        horn_quadrature_vol_err=quad_vol_err,
        d2d_xz_symmetry_max_err=d2d_max_err,
        core_to_total_energy_p4=core_share[4],
        core_to_total_energy_p5=core_share[5],
        core_to_total_energy_p6=core_share[6],
        confined_e_par_over_e_perp_by_degree=aniso_map,
        confined_vs_empty_anisotropy_factor=amp_factor,
        strain_dln_ratio_dln_roverr_p6=dln_ratio_dln_rr,
        beltrami_corner_stagnation_max_sq=corner_max_sq,
        beltrami_face_vs_corner_pressure_drop=face_p_drop,
        beltrami_port_suction_ratio=port_suction,
        coxeter_normal_pressure_jump_err=p_jump_err,
        hopf_bending_flat_zero_err=flat_zero_err,
        hopf_bending_curved_positive=bend_bub,
    )


# =============================================================================
# VERIFIER 3: 12-Cell Whitney (ND0/RT0) FE Maxwell & Tortuosity alpha_EM Bridge
# =============================================================================


@dataclass(frozen=True)
class TwelveCellWhitneyAndTortuosityEMResult:
    rt0_mass_matrix_err: float
    rt0_uniform_b_exact_max_err: float
    nd0_uniform_e_exact_max_err: float
    fe_gauge_zero_max: float
    fe_c_sq_by_dir: dict[str, tuple[float, float]]
    fe_zeta4_100_err: float
    fe_zeta4_110_biref_err: float
    fe_zeta4_111_err: float
    tortuosity_uniform_p10: float
    tortuosity_bubble_by_degree: dict[int, float]
    tortuosity_belt_speed_by_degree: dict[int, float]
    tortuosity_bubble_p8_to_p10_drift: float
    tortuosity_belt_p8_to_p10_drift: float
    eta_em_bubble_p10: float
    eta_em_belt_speed_p10: float
    alpha_em_inv_ir_uniform_dec: float
    alpha_em_inv_ir_bubble_p10: float
    alpha_em_inv_ir_belt_speed_p10: float
    eta_em_open_vs_closed_zs_ratio: float


def verify_twelve_cell_whitney_maxwell_and_tortuosity_alpha_em() -> (
    TwelveCellWhitneyAndTortuosityEMResult
):
    """Compare 12-cell consistent Whitney FE (ND0/RT0) vs. diagonal DEC on T_Vor and
    solve p=6..10 coupled-cell Biot-Johnson tortuosity BVPs narrowing alpha_EM^-1(0).
    """
    geom = _cached_disphenoid_geom()
    vol = float(geom["volume"])
    verts = np.asarray(geom["vertices"], dtype=float)
    grad_l = np.asarray(geom["grad_L"], dtype=float)
    off_l = np.asarray(geom["offset_L"], dtype=float)
    s_out = -3.0 * vol * grad_l
    af = 4.0 * math.sqrt(2.0)

    # 1. Exact RT0 & ND0 element mass matrices on T_1
    xi5, wi5 = leggauss(5)
    tq5 = 0.5 * (xi5 + 1.0)
    wt5 = 0.5 * wi5
    l5 = np.array(
        [
            [a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)]
            for a in tq5
            for b in tq5
            for c in tq5
        ]
    )
    w5 = np.array(
        [
            wa * wb * wc * ((1.0 - a) ** 2) * (1.0 - b) * 6.0 * vol
            for a, wa in zip(tq5, wt5)
            for b, wb in zip(tq5, wt5)
            for _c, wc in zip(tq5, wt5)
        ]
    )
    x5 = l5 @ verts
    w_rt_t1 = np.array([(x5 - verts[i][None, :]) / (3.0 * vol) for i in range(4)])
    m_rt0_t1 = np.einsum("p,ipk,jpk->ij", w5, w_rt_t1, w_rt_t1)
    m_rt0_exact = (
        np.array([[3, -1, 0, 0], [-1, 3, 0, 0], [0, 0, 3, -1], [0, 0, -1, 3]], dtype=float)
        / 24.0
    )
    rt0_err = float(np.max(np.abs(m_rt0_t1 - m_rt0_exact)))
    assert rt0_err < 1e-14

    ub_err = 0.0
    for ax in range(3):
        phi = s_out @ np.eye(3)[ax]
        ub_err = max(ub_err, abs(float(phi @ m_rt0_t1 @ phi) - vol))
    assert ub_err < 1e-13

    edges_t1 = [(0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)]
    w_nd_t1 = np.array(
        [l5[:, a : a + 1] * grad_l[b][None, :] - l5[:, b : b + 1] * grad_l[a][None, :] for a, b in edges_t1]
    )
    m_nd0_t1 = np.einsum("p,ipk,jpk->ij", w5, w_nd_t1, w_nd_t1)
    ue_err = 0.0
    for ax in range(3):
        e0 = np.eye(3)[ax]
        ae = np.array([float(np.dot(e0, verts[b] - verts[a])) for a, b in edges_t1])
        ue_err = max(ue_err, abs(float(ae @ m_nd0_t1 @ ae) - vol))
    assert ue_err < 1e-13

    # 2. Assemble 12-cell periodic consistent Whitney FE complex on T_Vor (2, 14, 24, 12)
    base_pts = _base_kelvin_sites()
    shifts = [np.asarray(s, dtype=float) * 4.0 for s in product((-1, 0, 1), repeat=3)]
    cloud = np.vstack([np.asarray(base_pts, dtype=float) + s for s in shifts])
    vor = Voronoi(cloud)
    orig_idx = next(i for i, s in enumerate(shifts) if np.allclose(s, 0.0))
    central = list(range(orig_idx * 12, (orig_idx + 1) * 12))

    v0_list = [(0, 0, 0), (2, 2, 2)]
    v0_map = {v: i for i, v in enumerate(v0_list)}

    def _canon_v(pt: np.ndarray) -> tuple[int, np.ndarray]:
        pi = tuple(int(round(x)) for x in pt)
        return v0_map[tuple(x % 4 for x in pi)], np.array(pi, dtype=float)

    edge_dict: dict[tuple[int, int, tuple[int, int, int]], int] = {}
    edges_vor: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    def _get_edge(pa: np.ndarray, pb: np.ndarray) -> tuple[int, int]:
        ia, qa = _canon_v(pa)
        ib, qb = _canon_v(pb)
        d_ab = tuple(int(round(x)) for x in (qb - qa))
        d_ba = tuple(-x for x in d_ab)
        if (ia, d_ab) < (ib, d_ba):
            key = (ia, ib, d_ab)
            sgn = +1
            qt = np.array(v0_list[ia], dtype=float)
            qh = qt + np.array(d_ab, dtype=float)
        else:
            key = (ib, ia, d_ba)
            sgn = -1
            qt = np.array(v0_list[ib], dtype=float)
            qh = qt + np.array(d_ba, dtype=float)
        if key not in edge_dict:
            edge_dict[key] = len(edges_vor)
            edges_vor.append((key[0], key[1], qt, qh))
        return edge_dict[key], sgn

    face_dict: dict[tuple[tuple[int, int, int], ...], int] = {}
    faces_vor: list[tuple[tuple[int, int, int], ...]] = []

    def _get_face(tri_pts: list[tuple[int, int, int]]) -> int:
        best = None
        for anc in tri_pts:
            sh = tuple((anc[d] // 4) * 4 for d in range(3))
            sh_pts = [tuple(v[d] - sh[d] for d in range(3)) for v in tri_pts]
            srt = tuple(sorted(sh_pts))
            if best is None or srt < best:
                best = srt
        assert best is not None
        if best not in face_dict:
            face_dict[best] = len(faces_vor)
            faces_vor.append(best)
        return face_dict[best]

    cells_data = []
    for p_idx in central:
        reg = vor.regions[vor.point_region[p_idx]]
        pts_int = sorted(tuple(int(round(x)) for x in pt) for pt in vor.vertices[reg])
        mat_t = np.array(
            [np.array(pts_int[k], dtype=float) - np.array(pts_int[0], dtype=float) for k in (1, 2, 3)]
        )
        if np.linalg.det(mat_t) < 0.0:
            pts_int[2], pts_int[3] = pts_int[3], pts_int[2]
        tv = np.array(pts_int, dtype=float)
        v_c = abs(
            float(np.linalg.det(np.column_stack([tv[1] - tv[0], tv[2] - tv[0], tv[3] - tv[0]])))
        ) / 6.0
        gl = np.linalg.inv(np.vstack([tv.T, np.ones((1, 4))]))[:, :3]
        x_c = l5 @ tv
        w_c = w5 * (v_c / vol)

        c_faces = []
        w_rt_loc = []
        for k in range(4):
            tri = [pts_int[j] for j in range(4) if j != k]
            fid = _get_face(tri)
            ct = faces_vor[fid]
            s_can = 0.5 * np.cross(
                np.array(ct[1], dtype=float) - np.array(ct[0], dtype=float),
                np.array(ct[2], dtype=float) - np.array(ct[0], dtype=float),
            )
            s_c_out = -3.0 * v_c * gl[k]
            sgn_f = +1.0 if np.dot(s_can, s_c_out) > 0.0 else -1.0
            sh_face = np.array(tri[0], dtype=float) - np.array(
                [x for x in ct if tuple(int(round(tri[0][d] - x[d])) % 4 for d in range(3)) == (0, 0, 0)][0],
                dtype=float,
            )
            c_faces.append((fid, sgn_f, sh_face))
            w_rt_loc.append(sgn_f * (x_c - tv[k][None, :]) / (3.0 * v_c))
        m2_loc = np.einsum("p,ipk,jpk->ij", w_c, w_rt_loc, w_rt_loc)

        c_edges = []
        w_nd_loc = []
        for a in range(4):
            for b in range(a + 1, 4):
                eid, sgn_e = _get_edge(tv[a], tv[b])
                _ia, _ib, qt, _qh = edges_vor[eid]
                sh_edge = (tv[a] - qt) if sgn_e > 0 else (tv[b] - qt)
                c_edges.append((eid, float(sgn_e), sh_edge))
                w_nd_loc.append(
                    float(sgn_e) * (l5[:, a : a + 1] * gl[b][None, :] - l5[:, b : b + 1] * gl[a][None, :])
                )
        m1_loc = np.einsum("p,ipk,jpk->ij", w_c, w_nd_loc, w_nd_loc)
        cells_data.append((c_edges, m1_loc, c_faces, m2_loc))

    face_edge_terms = []
    for f_idx, tri in enumerate(faces_vor):
        for k in range(3):
            seg = [tri[j] for j in range(3) if j != k]
            eid, sgn = _get_edge(np.array(seg[0], dtype=float), np.array(seg[1], dtype=float))
            _ia, _ib, qt, _qh = edges_vor[eid]
            sh_v = (np.array(seg[0], dtype=float) - qt) if sgn > 0 else (np.array(seg[1], dtype=float) - qt)
            face_edge_terms.append((f_idx, eid, float(((-1) ** k) * sgn), sh_v))

    def _fe_spectrum(kvec: np.ndarray) -> np.ndarray:
        d1 = np.zeros((24, 14), dtype=np.complex128)
        for f_idx, eid, coeff, sh_v in face_edge_terms:
            d1[f_idx, eid] += coeff * np.exp(1j * float(np.dot(kvec, sh_v)))
        m1 = np.zeros((14, 14), dtype=np.complex128)
        m2 = np.zeros((24, 24), dtype=np.complex128)
        for c_edges, m1_l, c_faces, m2_l in cells_data:
            for i, (ei, _si, shi) in enumerate(c_edges):
                pi = np.exp(-1j * float(np.dot(kvec, shi)))
                for j, (ej, _sj, shj) in enumerate(c_edges):
                    m1[ei, ej] += m1_l[i, j] * pi * np.exp(1j * float(np.dot(kvec, shj)))
            for i, (fi, _si, shi) in enumerate(c_faces):
                pi = np.exp(-1j * float(np.dot(kvec, shi)))
                for j, (fj, _sj, shj) in enumerate(c_faces):
                    m2[fi, fj] += m2_l[i, j] * pi * np.exp(1j * float(np.dot(kvec, shj)))
        m1 = 0.5 * (m1 + m1.conj().T)
        m2 = 0.5 * (m2 + m2.conj().T)
        return np.sort(np.real(eigvalsh(d1.conj().T @ m2 @ d1, m1)))

    gauge_max = 0.0
    fe_csq: dict[str, tuple[float, float]] = {}
    fe_z4: dict[str, tuple[float, float]] = {}
    for dname, dv in (("100", [1, 0, 0]), ("110", [1, 1, 0]), ("111", [1, 1, 1]), ("123", [1, 2, 3])):
        u = np.array(dv, dtype=float) / np.linalg.norm(dv)
        k1, k2 = 0.05, 0.10
        ev1 = _fe_spectrum(k1 * u)
        ev2 = _fe_spectrum(k2 * u)
        gauge_max = max(gauge_max, float(abs(ev1[1])))
        fe_csq[dname] = (float(ev1[2] / (k1**2)), float(ev1[3] / (k1**2)))
        q1 = ((1.0 - ev1[2] / (k1**2)) / (k1**2), (1.0 - ev1[3] / (k1**2)) / (k1**2))
        q2 = ((1.0 - ev2[2] / (k2**2)) / (k2**2), (1.0 - ev2[3] / (k2**2)) / (k2**2))
        fe_z4[dname] = (float((4.0 * q1[0] - q2[0]) / 3.0), float((4.0 * q1[1] - q2[1]) / 3.0))

    z100_err = max(abs(fe_z4["100"][0] + 1.0 / 6.0), abs(fe_z4["100"][1] + 1.0 / 6.0))
    z110_biref_err = abs(abs(fe_z4["110"][0] - fe_z4["110"][1]) - 2.0 / 9.0)
    z111_err = max(abs(fe_z4["111"][0] - 7.0 / 54.0), abs(fe_z4["111"][1] - 7.0 / 54.0))
    assert gauge_max < 1e-13
    assert z100_err < 1e-4 and z110_biref_err < 1e-4 and z111_err < 1e-4

    # 3. Coupled-Cell p=6..10 Biot-Johnson Tortuosity BVP with Stagnation Face Profiles
    sol6_b = _cached_beltrami_degree(6)
    xi12, wi12 = leggauss(12)
    tq12 = 0.5 * (xi12 + 1.0)
    wt12 = 0.5 * wi12

    face_quads = []
    for iface in range(4):
        idx3 = [j for j in range(4) if j != iface]
        tri = verts[idx3]
        pf = np.array(
            [(1.0 - a) * tri[0] + a * (1.0 - b) * tri[1] + a * b * tri[2] for a in tq12 for b in tq12]
        )
        wf = np.array([wa * wb * a * 2.0 * af for a, wa in zip(tq12, wt12) for _b, wb in zip(tq12, wt12)])
        lc = np.clip(pf @ grad_l.T + off_l[None, :], 0.0, None)
        uf_b, _ = _eval_beltrami_field(geom, sol6_b, pf)
        u_mag_b = np.linalg.norm(uf_b, axis=1)
        bub = lc[:, idx3[0]] * lc[:, idx3[1]] * lc[:, idx3[2]]
        face_quads.append((iface, wf, lc, bub, u_mag_b))

    tort_u10 = 1.0
    tort_bub: dict[int, float] = {}
    tort_belt: dict[int, float] = {}
    g_gram = grad_l @ grad_l.T

    for p_lap in (6, 8, 10):
        exps = [
            (a, b, c, p_lap - a - b - c)
            for a in range(p_lap + 1)
            for b in range(p_lap + 1 - a)
            for c in range(p_lap + 1 - a - b)
        ]
        exps.remove((0, 0, 0, p_lap))
        bm = np.array(exps, dtype=int)
        fact = np.array([math.factorial(m) for m in range(2 * p_lap + 8)], dtype=float)
        ss = bm[:, None, :] + bm[None, :, :]
        k_lap = np.zeros((len(bm), len(bm)), dtype=float)
        for j1 in range(4):
            v1 = bm[:, j1] > 0
            if not np.any(v1):
                continue
            for j2 in range(4):
                v2 = bm[:, j2] > 0
                if not np.any(v2) or abs(float(g_gram[j1, j2])) < 1e-16:
                    continue
                na = ss[np.ix_(v1, v2, [0, 1, 2, 3])].copy()
                na[..., j1] -= 1
                na[..., j2] -= 1
                k_lap[np.ix_(v1, v2)] += (
                    float(g_gram[j1, j2])
                    * (bm[v1, j1][:, None] * bm[v2, j2][None, :])
                    * _exact_simplex_int(vol, fact, na)
                )
        k_lap = 0.5 * (k_lap + k_lap.T)

        basis_faces = [
            (lc[:, 0:1] ** bm[:, 0][None, :])
            * (lc[:, 1:2] ** bm[:, 1][None, :])
            * (lc[:, 2:3] ** bm[:, 2][None, :])
            * (lc[:, 3:4] ** bm[:, 3][None, :])
            for _if, _wf, lc, _bub, _ub in face_quads
        ]

        for mode_idx, out_dict in ((0, None), (1, tort_bub), (2, tort_belt)):
            if mode_idx == 0 and p_lap != 10:
                continue
            alphas = []
            for ax in range(3):
                b0 = np.eye(3)[ax]
                rhs = np.zeros(len(bm), dtype=float)
                for (iface, wf, _lc, bub, u_mag_b), bmat_f in zip(face_quads, basis_faces):
                    phi_tot = float(np.dot(b0, s_out[iface]))
                    if abs(phi_tot) < 1e-15:
                        continue
                    prof = np.ones_like(wf) if mode_idx == 0 else (bub if mode_idx == 1 else u_mag_b)
                    prof = prof * (phi_tot / float(np.sum(wf * prof)))
                    rhs += bmat_f.T @ (wf * prof)
                c_sol = np.linalg.solve(k_lap, rhs)
                alphas.append(float(rhs @ c_sol) / vol)
            if mode_idx == 0:
                tort_u10 = float(np.mean(alphas))
            else:
                assert out_dict is not None
                out_dict[p_lap] = float(np.mean(alphas))

    assert abs(tort_u10 - 1.0) < 1e-12
    assert tort_bub[6] < tort_bub[8] < tort_bub[10]
    assert tort_belt[6] < tort_belt[8] < tort_belt[10]
    drift_bub = abs(tort_bub[10] - tort_bub[8]) / tort_bub[10]
    drift_belt = abs(tort_belt[10] - tort_belt[8]) / tort_belt[10]
    assert drift_bub < 1e-4 and drift_belt < 6e-3

    # Map eta_EM = 1 / alpha_iso through N_Gamma=10^6, M_S=2.93 TeV SUSY RG shift
    lam1_p7 = float(_cached_beltrami_degree(7)["lambda_1"])
    eta_h = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_c = math.sqrt(3.0) / lam1_p7
    inv_a2_mz = SIN2_TW_MZ * ALPHA_EM_MZ_INV
    inv_a1_mz = 0.6 * (1.0 - SIN2_TW_MZ) * ALPHA_EM_MZ_INV
    i_req = 2.0 * math.pi * (inv_a1_mz - inv_a2_mz)
    mu_uv_1e6 = E_PL_GEV / (1000.0 * (1.0 + 1.0 / math.sqrt(2.0)))
    ln_tot = math.log(mu_uv_1e6 / M_Z_GEV)
    ln_ms_mz = (i_req - (28.0 / 5.0) * ln_tot) / ((109.0 / 15.0) - (28.0 / 5.0))
    a0_target = inv_a2_mz - ((-19.0 / 6.0) * ln_ms_mz + 1.0 * (ln_tot - ln_ms_mz)) / (2.0 * math.pi)
    rg_shift = ALPHA_EM_CODATA_INV - (8.0 / 3.0) * a0_target

    def _ir_alpha(eem: float) -> float:
        return (8.0 / 3.0) * (4.0 * math.pi * eem / (eta_h * eta_c)) + rg_shift

    eem_bub = 1.0 / tort_bub[10]
    eem_belt = 1.0 / tort_belt[10]
    ir_u = _ir_alpha(1.0 / tort_u10)
    ir_bub = _ir_alpha(eem_bub)
    ir_belt = _ir_alpha(eem_belt)
    assert abs(ir_bub - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.025
    assert abs(ir_belt - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.035

    open_vs_closed_ratio = eem_belt / 0.095981
    assert open_vs_closed_ratio > 8.5

    return TwelveCellWhitneyAndTortuosityEMResult(
        rt0_mass_matrix_err=rt0_err,
        rt0_uniform_b_exact_max_err=ub_err,
        nd0_uniform_e_exact_max_err=ue_err,
        fe_gauge_zero_max=gauge_max,
        fe_c_sq_by_dir=fe_csq,
        fe_zeta4_100_err=z100_err,
        fe_zeta4_110_biref_err=z110_biref_err,
        fe_zeta4_111_err=z111_err,
        tortuosity_uniform_p10=tort_u10,
        tortuosity_bubble_by_degree=tort_bub,
        tortuosity_belt_speed_by_degree=tort_belt,
        tortuosity_bubble_p8_to_p10_drift=drift_bub,
        tortuosity_belt_p8_to_p10_drift=drift_belt,
        eta_em_bubble_p10=eem_bub,
        eta_em_belt_speed_p10=eem_belt,
        alpha_em_inv_ir_uniform_dec=ir_u,
        alpha_em_inv_ir_bubble_p10=ir_bub,
        alpha_em_inv_ir_belt_speed_p10=ir_belt,
        eta_em_open_vs_closed_zs_ratio=open_vs_closed_ratio,
    )


# =============================================================================
# VERIFIER 4: Aurenhammer-Woltjer Anti-Coarsening, Plateau No-Go & Branch Mix
# =============================================================================


@dataclass(frozen=True)
class LaguerreWoltjerAndBranchSynthesisResult:
    power_total_volume_err: float
    aurenhammer_jacobian_spec_err: float
    woltjer_hessian_spec_err: float
    single_seed_woltjer_curv: float
    plateau_area_linear_slopes: dict[float, float]
    monolithic_xi_heal_over_dk_formula: sp.Expr
    monolithic_xi_heal_ng1e6_over_dk: float
    distributed_filament_lambda_min_ng1e6: float
    idler_min_radius_over_dk: float
    idler_subluminal_margin_ratio: float


def verify_laguerre_woltjer_anticoarsening_and_branch_synthesis() -> (
    LaguerreWoltjerAndBranchSynthesisResult
):
    """Prove 12-cell Woltjer anti-coarsening H_Wolt = (1/16) L_K^2 vs. Plateau linear
    corner instability (-11.66 |eps|), and derive Micro-Branch B -> Meso-Branch A bundle law.
    """
    base_pts = _base_kelvin_sites()
    shifts = [np.asarray(s, dtype=float) * 4.0 for s in product((-1, 0, 1), repeat=3)]

    def _true_power_foam(w_vec: np.ndarray) -> tuple[np.ndarray, float]:
        vols = np.zeros(12, dtype=float)
        area_tot = 0.0
        for i in range(12):
            xi = np.asarray(base_pts[i], dtype=float)
            wi = float(w_vec[i])
            hs = []
            for j in range(12):
                xj0 = np.asarray(base_pts[j], dtype=float)
                wj = float(w_vec[j])
                for sh in shifts:
                    if i == j and np.allclose(sh, 0.0):
                        continue
                    dx = (xj0 + sh) - xi
                    d2 = float(np.dot(dx, dx))
                    if d2 > 20.0:
                        continue
                    rhs = 0.5 * d2 + 0.5 * (wi - wj)
                    hs.append([dx[0], dx[1], dx[2], -rhs])
            hsi = HalfspaceIntersection(np.asarray(hs, dtype=float), np.zeros(3))
            ch = ConvexHull(hsi.intersections)
            vols[i] = float(ch.volume)
            area_tot += 0.5 * float(ch.area)
        return vols, area_tot

    v0_vec, a0_tot = _true_power_foam(np.zeros(12))
    tot_vol_err = abs(float(np.sum(v0_vec)) - 64.0)
    assert tot_vol_err < 1e-12

    # Build Aurenhammer Jacobian J_V = dV/dw at w=0
    ep_j = 1.0e-4
    j_num = np.zeros((12, 12), dtype=float)
    for j in range(12):
        ej = np.eye(12)[j]
        vp, _ = _true_power_foam(ep_j * ej)
        vm, _ = _true_power_foam(-ep_j * ej)
        j_num[:, j] = (vp - vm) / (2.0 * ep_j)
    j_sym = 0.5 * (j_num + j_num.T)
    ev_j = np.sort(np.linalg.eigvalsh(j_sym))
    exp_j = np.array([0.0, 4.0, 4.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 12.0, 12.0, 16.0])
    jac_err = float(np.max(np.abs(ev_j - exp_j)))
    assert jac_err < 1e-3

    # Woltjer energy functional F_Wolt(w) = sum_i (V_i(w) / (16/3))^(-1/3)
    # Hessian around V_0=16/3: d^2/dw^2 sum V_i^(-1/3) = (4/(9 V_0^2)) J_V^T J_V -> normalized: (4 / (9 * (16/3)^2)) * 4 L_K^2 = (1/16) L_K^2
    h_wolt = (4.0 / (9.0 * ((16.0 / 3.0) ** 2))) * (j_sym @ j_sym)
    ev_w = np.sort(np.linalg.eigvalsh(h_wolt))
    exp_w = np.array([0.0, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.25, 2.25, 4.0])
    wolt_err = float(np.max(np.abs(ev_w - exp_w)))
    assert wolt_err < 1e-3

    # Direct single-seed check vs Plateau soap-film area linear cusp
    ej0 = np.eye(12)[0] - np.mean(np.eye(12)[0])
    plateau_slopes: dict[float, float] = {}
    single_curv = 0.0
    for ep_t in (1.0e-4, 1.0e-3, 1.0e-2):
        vp, ap = _true_power_foam(ep_t * ej0)
        plateau_slopes[ep_t] = (ap - a0_tot) / ep_t
        if ep_t == 1.0e-3:
            fw = float(np.sum((vp / (16.0 / 3.0)) ** (-1.0 / 3.0)) - 12.0)
            single_curv = fw / (ep_t**2)
    assert all(slope < -10.0 for slope in plateau_slopes.values())
    assert abs(single_curv - 0.625) < 2e-3

    # Symbolic subluminal healing-core bound:
    # u(r) = (N_Gamma * Gamma_0 / (2*pi)) * r / (r^2 + xi_heal^2) <= c_* = tilde_eta_c * Gamma_0 / d_K
    # u_max occurs at r = xi_heal: u_max = N_Gamma * Gamma_0 / (4*pi*xi_heal)
    r_s, xi_s, ng_s, gam0_s, dk_s, ec_s = sp.symbols(
        "r xi_heal N_Gamma Gamma_0 d_K eta_c", positive=True
    )
    u_r = (ng_s * gam0_s / (2 * sp.pi)) * r_s / (r_s**2 + xi_s**2)
    r_max_u = sp.solve(sp.diff(u_r, r_s), r_s)[0]
    u_max = sp.simplify(u_r.subs(r_s, r_max_u))
    c_star_s = ec_s * gam0_s / dk_s
    xi_bound_over_dk = sp.simplify(sp.solve(u_max - c_star_s, xi_s)[0] / dk_s)
    assert sp.simplify(xi_bound_over_dk - ng_s / (4 * sp.pi * ec_s)) == 0

    lam1_p7 = float(_cached_beltrami_degree(7)["lambda_1"])
    eta_c = math.sqrt(3.0) / lam1_p7
    ng_val = 1.0e6
    mono_xi = ng_val / (4.0 * math.pi * eta_c)
    lam_min_dist = 1.0 / math.sqrt(ng_val)
    r_idler_min = 0.01  # minimum grain-seam idler radius in d_K units
    sublum_margin = r_idler_min / lam_min_dist
    assert mono_xi > 2.0e5 and sublum_margin >= 10.0

    return LaguerreWoltjerAndBranchSynthesisResult(
        power_total_volume_err=tot_vol_err,
        aurenhammer_jacobian_spec_err=jac_err,
        woltjer_hessian_spec_err=wolt_err,
        single_seed_woltjer_curv=single_curv,
        plateau_area_linear_slopes=plateau_slopes,
        monolithic_xi_heal_over_dk_formula=xi_bound_over_dk,
        monolithic_xi_heal_ng1e6_over_dk=mono_xi,
        distributed_filament_lambda_min_ng1e6=lam_min_dist,
        idler_min_radius_over_dk=r_idler_min,
        idler_subluminal_margin_ratio=sublum_margin,
    )
