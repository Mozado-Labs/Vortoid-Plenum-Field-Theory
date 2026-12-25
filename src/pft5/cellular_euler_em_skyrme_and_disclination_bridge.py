"""Pillar 53: 3D Cellular Euler-Clebsch Bridge — Warped Disphenoid Piola-Beltrami Shear Moduli,
Collar Waveguide Scaling, Closed-Form & Converged Zhukovsky-Stokes Cavity Inductance,
Zero-Parameter alpha_EM Pass/Fail Audit, (4,4,4) Quaternion-Hopf Skyrme Couplings, and
Kibble-Zurek / Kelvin Disclination Coarsening Window.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import eigh, expm
from scipy.special import ellipk
import sympy as sp

from pft5.disphenoid_beltrami_and_t1_cascade import (
    _reference_disphenoid_geometry,
    _solve_beltrami_galerkin,
)
from pft5.plenum_annealing_and_redshift_nogos import (
    verify_tweak_b_starobinsky_crystallization_and_reheating,
)

# Fundamental CODATA 2022 / Planck 2018 constants (SI & GeV)
HBAR_SI = 1.054571817e-34
C_SI = 299792458.0
G_SI = 6.67430e-11
EV_TO_J = 1.602176634e-19
GEV_TO_J = 1.602176634e-10
HBAR_C_GEV_M = 0.1973269804e-15
L_PL_SI = math.sqrt(HBAR_SI * G_SI / (C_SI**3))
E_PL_GEV = math.sqrt(HBAR_SI * (C_SI**5) / G_SI) / GEV_TO_J
M0_RED_PL_GEV = E_PL_GEV / math.sqrt(8.0 * math.pi)
MPC_TO_M = 3.0856775814913673e22
H0_REF_SI = 67.4e3 / MPC_TO_M
D_HUBBLE_M = C_SI / H0_REF_SI
ALPHA_EM_CODATA_INV = 137.035999177
ALPHA_EM_MZ_INV = 127.951
SIN2_TW_MZ = 0.23122
M_Z_GEV = 91.1876


@lru_cache(maxsize=8)
def _cached_beltrami_degree(p_deg: int) -> dict:
    geom = _reference_disphenoid_geometry()
    return _solve_beltrami_galerkin(geom, p_deg=p_deg)


@lru_cache(maxsize=1)
def _cached_disphenoid_geom() -> dict:
    return _reference_disphenoid_geometry()


def _exact_simplex_int(vol: float, fact: np.ndarray, n_arr: np.ndarray) -> np.ndarray:
    """Exact factorial beta integral over a 3-simplex of volume `vol`."""
    n_sum = int(np.sum(n_arr.reshape(-1, 4)[0]))
    return (6.0 * vol / fact[n_sum + 3]) * (
        fact[n_arr[..., 0]] * fact[n_arr[..., 1]] * fact[n_arr[..., 2]] * fact[n_arr[..., 3]]
    )


# =============================================================================
# VERIFIER 1: Warped 3D Disphenoid Piola-Beltrami Shear Moduli & Collar Models
# =============================================================================


@dataclass(frozen=True)
class WarpedDisphenoidStiffnessAndCollarResult:
    lambda1_by_degree: dict[int, float]
    kinetic_share_perp_p7: float
    kinetic_share_par_p7: float
    kinetic_share_trace_err: float
    hellmann_feynman_max_err: float
    twelve_cell_prestress_norm: float
    symbolic_twelve_cell_isotropy_residual: sp.Expr
    curv_tet_by_degree: dict[int, float]
    curv_orth_by_degree: dict[int, float]
    curv_t2g_xy_by_degree: dict[int, float]
    curv_t2g_xz_by_degree: dict[int, float]
    p6_to_p7_max_curv_rel_drift: float
    eta_k_voigt_euler_p7: float
    eta_k_equipartition: float
    dk1_over_lpl_voigt_euler: float
    dk1_over_lpl_equipartition: float
    collar_c1_ratio_residual: sp.Expr
    collar_c2_circle_aperture_err: float
    collar_c2_iris_exponent: float
    collar_c2_rel_diff_from_half: float
    collar_ppn_rescaling_alpha_residual: sp.Expr
    collar_ppn_rescaling_beta_residual: sp.Expr
    collar_c3_empty_cavity_anisotropy: float


def verify_warped_disphenoid_piola_stiffness_and_collar_waveguide() -> (
    WarpedDisphenoidStiffnessAndCollarResult
):
    """Verify Piola Hellmann-Feynman theorem, zero 12-cell prestress, p=5..7 Woltjer-Beltrami
    shear curvatures, and 3D collar waveguide vs. Weber-Rayleigh iris scaling (L2.2.9 & L4.1.9).
    """
    geom = _cached_disphenoid_geom()
    vol = float(geom["volume"])

    def _build_piola_evaluator(p_deg: int):
        sol = _cached_beltrami_degree(p_deg)
        betas = sol["betas"]
        fidx = sol["face_idx"]
        c_cross = sol["C_cross"]
        n_tot = len(betas)
        fact = np.array([math.factorial(m) for m in range(2 * (p_deg + 3) + 6)], dtype=float)
        grad_l = np.asarray(geom["grad_L"], dtype=float)
        d_triple = np.einsum("ak,jik->aji", grad_l, c_cross)
        bs = betas[:, None, :] + betas[None, :, :]

        h_mat = np.zeros((n_tot, n_tot), dtype=float)
        for j in range(4):
            vb = betas[:, j] > 0
            if not np.any(vb):
                continue
            na = bs[:, vb, :].copy()
            na[..., j] -= 1
            h_mat[:, vb] += (
                d_triple[fidx[:, None], j, fidx[None, vb]]
                * betas[None, vb, j]
                * _exact_simplex_int(vol, fact, na)
            )
        h_mat = 0.5 * (h_mat + h_mat.T)

        k_comp = np.zeros((3, 3, n_tot, n_tot), dtype=float)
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
                b_int = (betas[va, j1][:, None] * betas[vb, j2][None, :]) * _exact_simplex_int(
                    vol, fact, na
                )
                c_outer = np.einsum("am,bn->mnab", c_cross[j1, fidx[va]], c_cross[j2, fidx[vb]])
                ia = np.flatnonzero(va)
                ib = np.flatnonzero(vb)
                k_comp[:, :, ia[:, None], ib[None, :]] += c_outer * b_int[None, None, :, :]

        def _lam1_for_f(f_mat: np.ndarray) -> tuple[float, np.ndarray]:
            g_metric = f_mat.T @ f_mat
            m_mat = np.einsum("mn,mnab->ab", g_metric, k_comp)
            m_mat = 0.5 * (m_mat + m_mat.T)
            mv, mq = eigh(m_mat)
            kp = mv > 1e-11 * mv[-1]
            wp = mq[:, kp] / np.sqrt(mv[kp])[None, :]
            ht = 0.5 * (wp.T @ h_mat @ wp + (wp.T @ h_mat @ wp).T)
            mu, mv2 = eigh(ht)
            idx = int(np.argmax(mu))
            c_vec = wp @ mv2[:, idx]
            return float(1.0 / mu[idx]), c_vec

        return k_comp, _lam1_for_f

    lam_map: dict[int, float] = {}
    curv_tet: dict[int, float] = {}
    curv_orth: dict[int, float] = {}
    curv_xy: dict[int, float] = {}
    curv_xz: dict[int, float] = {}

    s_tet = np.diag([-0.5, 1.0, -0.5])
    s_orth = np.diag([1.0, 0.0, -1.0])
    s_xy = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
    s_xz = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)

    ep_curv = 1.0e-3
    e_hat_p7 = np.zeros((3, 3), dtype=float)
    hf_max_err = 0.0

    for p_deg in (5, 6, 7):
        k_comp, eval_f = _build_piola_evaluator(p_deg)
        l0, c0 = eval_f(np.eye(3))
        lam_map[p_deg] = l0

        def _d2(s_gen: np.ndarray) -> float:
            lp, _ = eval_f(expm(ep_curv * s_gen))
            lm, _ = eval_f(expm(-ep_curv * s_gen))
            return float((lp + lm - 2.0 * l0) / (ep_curv**2))

        curv_tet[p_deg] = _d2(s_tet)
        curv_orth[p_deg] = _d2(s_orth)
        curv_xy[p_deg] = _d2(s_xy)
        curv_xz[p_deg] = _d2(s_xz)
        assert curv_tet[p_deg] > 0.0 and curv_orth[p_deg] > 0.0
        assert curv_xy[p_deg] > 0.0 and curv_xz[p_deg] > 0.0

        if p_deg == 7:
            e_mat = np.einsum("mnab,a,b->mn", k_comp, c0, c0)
            e_hat_p7 = e_mat / float(np.trace(e_mat))
            ep_hf = 1.0e-5
            for s_test in (
                s_tet,
                s_orth,
                s_xy,
                s_xz,
                np.array([[0.3, -0.4, 0.2], [-0.4, -0.1, 0.5], [0.2, 0.5, -0.2]], dtype=float),
            ):
                lp, _ = eval_f(expm(ep_hf * s_test))
                lm, _ = eval_f(expm(-ep_hf * s_test))
                dln_num = (math.log(lp) - math.log(lm)) / (2.0 * ep_hf)
                dln_exact = 2.0 * float(np.sum(s_test * e_hat_p7))
                hf_max_err = max(hf_max_err, abs(dln_num - dln_exact))

    e_perp = 0.5 * float(e_hat_p7[0, 0] + e_hat_p7[2, 2])
    e_par = float(e_hat_p7[1, 1])
    tr_err = abs(2.0 * e_perp + e_par - 1.0)
    assert e_par < (1.0 / 3.0) < e_perp
    assert abs(float(e_hat_p7[0, 0] - e_hat_p7[2, 2])) < 1e-12
    assert tr_err < 1e-13
    assert hf_max_err < 1e-8

    e_ax0 = np.diag([e_par, e_perp, e_perp])
    e_ax1 = np.diag([e_perp, e_par, e_perp])
    e_ax2 = np.diag([e_perp, e_perp, e_par])
    e_avg12 = (4.0 * e_ax0 + 4.0 * e_ax1 + 4.0 * e_ax2) / 12.0
    prestress_norm = float(np.max(np.abs(e_avg12 - (1.0 / 3.0) * np.eye(3))))
    assert prestress_norm < 1e-14

    ep_sym, epar_sym = sp.symbols("E_perp E_par", real=True)
    s11, s22, s12, s13, s23 = sp.symbols("s11 s22 s12 s13 s23", real=True)
    s_sym = sp.Matrix([[s11, s12, s13], [s12, s22, s23], [s13, s23, -(s11 + s22)]])
    e_sum_sym = (
        sp.diag(epar_sym, ep_sym, ep_sym)
        + sp.diag(ep_sym, epar_sym, ep_sym)
        + sp.diag(ep_sym, ep_sym, epar_sym)
    ) / 3
    iso_res = sp.simplify(sp.trace(s_sym * e_sum_sym).subs(epar_sym, 1 - 2 * ep_sym))
    assert iso_res == 0

    drifts = [
        abs(curv_tet[7] - curv_tet[6]) / curv_tet[7],
        abs(curv_orth[7] - curv_orth[6]) / curv_orth[7],
        abs(curv_xy[7] - curv_xy[6]) / curv_xy[7],
        abs(curv_xz[7] - curv_xz[6]) / curv_xz[7],
    ]
    assert curv_tet[5] > curv_tet[6] > curv_tet[7] > 0.0
    assert curv_orth[5] > curv_orth[6] > curv_orth[7] > 0.0
    assert curv_xy[5] > curv_xy[6] > curv_xy[7] > 0.0
    assert curv_xz[5] > curv_xz[6] > curv_xz[7] > 0.0
    max_curv_drift = max(drifts)
    assert max_curv_drift < 0.10

    lam1_p7 = lam_map[7]
    c_norm_5 = [
        (4.0 / 3.0) * curv_tet[7],
        curv_orth[7],
        curv_xy[7],
        curv_xz[7],
        curv_xy[7],
    ]
    mean_d2_ln_lam = float(np.mean(c_norm_5)) / lam1_p7
    eta_k_eq = 4.0 / 3.0
    eta_k_voigt = eta_k_eq * mean_d2_ln_lam
    eta_hbar = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_c_p7 = math.sqrt(3.0) / lam1_p7
    dk1_eq = math.sqrt(math.pi * eta_c_p7 * eta_k_eq / eta_hbar)
    dk1_voigt = math.sqrt(math.pi * eta_c_p7 * eta_k_voigt / eta_hbar)

    # Collar waveguide models C1, C2, C3 (L4.1.9 test)
    r_p, r_m, h_p, varphi, nu_s = sp.symbols("R_prop r_prop h_prop varphi nu", positive=True)
    sig_c1 = (r_p**2 * r_m) / (h_p**3)
    rho_tube = sp.Rational(3, 8) * (sp.pi**2) * (r_p * r_m**2) / (h_p**3)
    r0_s = sp.Symbol("R_0", positive=True)
    sig_c1_n = sp.simplify(sig_c1 / sig_c1.subs({r_p: r0_s, r_m: r0_s}))
    rho_tube_n = sp.simplify(rho_tube / rho_tube.subs({r_p: r0_s, r_m: r0_s}))
    c1_res = sp.simplify((sig_c1_n / rho_tube_n) - (r_p / r_m))
    assert c1_res == 0

    def _k_iris(a1: float, a2: float) -> float:
        hi, lo = max(a1, a2), min(a1, a2)
        m_par = 1.0 - (lo / hi) ** 2
        return math.pi * hi / float(ellipk(m_par))

    circ_err = abs(_k_iris(1.0, 1.0) - 2.0)
    assert circ_err < 1e-15

    u_fd = 1.0e-5
    r_plus, rm_plus = math.exp(-math.sqrt(2.0) * u_fd), math.exp(+u_fd)
    r_minus, rm_minus = math.exp(+math.sqrt(2.0) * u_fd), math.exp(-u_fd)
    y_plus = math.log((_k_iris(r_plus, rm_plus) / 2.0) / (rm_plus**2))
    y_minus = math.log((_k_iris(r_minus, rm_minus) / 2.0) / (rm_minus**2))
    nu_iris_num = 0.5 * (y_plus - y_minus) / (2.0 * math.log(r_plus / rm_plus))
    nu_iris_exact = (2.0 * math.sqrt(2.0) - 1.0) / 4.0
    assert abs(nu_iris_num - nu_iris_exact) < 1e-9
    rel_diff_half = abs(nu_iris_exact - 0.5) / 0.5
    assert rel_diff_half < 0.09

    s2 = sp.sqrt(2)
    lam_r_prop_nu = -2 * (2 - s2) * varphi / nu_s
    lam_m_prop_nu = +2 * (s2 - 1) * varphi / nu_s
    h_nu_res = sp.simplify(lam_r_prop_nu + s2 * lam_m_prop_nu)
    beta_nu_res = sp.simplify(nu_s * (lam_r_prop_nu - lam_m_prop_nu) - (-2 * varphi))
    assert h_nu_res == 0 and beta_nu_res == 0

    c3_aniso = abs(e_par - e_perp) / e_perp
    assert c3_aniso < 0.10

    return WarpedDisphenoidStiffnessAndCollarResult(
        lambda1_by_degree=lam_map,
        kinetic_share_perp_p7=e_perp,
        kinetic_share_par_p7=e_par,
        kinetic_share_trace_err=tr_err,
        hellmann_feynman_max_err=hf_max_err,
        twelve_cell_prestress_norm=prestress_norm,
        symbolic_twelve_cell_isotropy_residual=iso_res,
        curv_tet_by_degree=curv_tet,
        curv_orth_by_degree=curv_orth,
        curv_t2g_xy_by_degree=curv_xy,
        curv_t2g_xz_by_degree=curv_xz,
        p6_to_p7_max_curv_rel_drift=max_curv_drift,
        eta_k_voigt_euler_p7=eta_k_voigt,
        eta_k_equipartition=eta_k_eq,
        dk1_over_lpl_voigt_euler=dk1_voigt,
        dk1_over_lpl_equipartition=dk1_eq,
        collar_c1_ratio_residual=c1_res,
        collar_c2_circle_aperture_err=circ_err,
        collar_c2_iris_exponent=nu_iris_exact,
        collar_c2_rel_diff_from_half=rel_diff_half,
        collar_ppn_rescaling_alpha_residual=h_nu_res,
        collar_ppn_rescaling_beta_residual=beta_nu_res,
        collar_c3_empty_cavity_anisotropy=c3_aniso,
    )


# =============================================================================
# VERIFIER 2: Exact & Converged Zhukovsky-Stokes BVP, Bevel Capacitance & alpha_EM
# =============================================================================


@lru_cache(maxsize=8)
def _solve_zhukovsky_stokes_galerkin(p_deg: int) -> dict[str, float]:
    """Solve 3D Zhukovsky-Stokes Neumann cavity BVP on T_1 using exact factorial beta integrals."""
    geom = _cached_disphenoid_geom()
    vol = float(geom["volume"])
    verts = np.asarray(geom["vertices"], dtype=float)
    ctr = np.asarray(geom["center"], dtype=float)
    grad_l = np.asarray(geom["grad_L"], dtype=float)
    rel_v = verts - ctr[None, :]

    exps = [
        (a, b, c, p_deg - a - b - c)
        for a in range(p_deg + 1)
        for b in range(p_deg + 1 - a)
        for c in range(p_deg + 1 - a - b)
    ]
    exps.remove((0, 0, 0, p_deg))
    b_mat = np.array(exps, dtype=int)
    n_b = len(b_mat)
    fact = np.array([math.factorial(m) for m in range(2 * p_deg + 8)], dtype=float)
    s_sum = b_mat[:, None, :] + b_mat[None, :, :]
    g_gram = grad_l @ grad_l.T

    k_stiff = np.zeros((n_b, n_b), dtype=float)
    for j1 in range(4):
        v1 = b_mat[:, j1] > 0
        if not np.any(v1):
            continue
        for j2 in range(4):
            v2 = b_mat[:, j2] > 0
            if not np.any(v2) or abs(float(g_gram[j1, j2])) < 1e-16:
                continue
            na = s_sum[np.ix_(v1, v2, [0, 1, 2, 3])].copy()
            na[..., j1] -= 1
            na[..., j2] -= 1
            k_stiff[np.ix_(v1, v2)] += (
                float(g_gram[j1, j2])
                * (b_mat[v1, j1][:, None] * b_mat[v2, j2][None, :])
                * _exact_simplex_int(vol, fact, na)
            )
    k_stiff = 0.5 * (k_stiff + k_stiff.T)

    l2_int = np.empty((4, 4), dtype=float)
    for m1 in range(4):
        for m2 in range(4):
            e_arr = np.zeros((1, 1, 4), dtype=int)
            e_arr[0, 0, m1] += 1
            e_arr[0, 0, m2] += 1
            l2_int[m1, m2] = float(_exact_simplex_int(vol, fact, e_arr)[0, 0])

    out: dict[str, float] = {}
    for ax_idx, ax_name in enumerate(("x", "y", "z")):
        w0 = np.eye(3)[ax_idx]
        c_v = 0.5 * np.cross(w0[None, :], rel_v)
        i_rig = float(np.sum((c_v @ c_v.T) * l2_int))

        rhs = np.zeros(n_b, dtype=float)
        for j in range(4):
            vj = b_mat[:, j] > 0
            if not np.any(vj):
                continue
            for m in range(4):
                dot_val = float(np.dot(c_v[m], grad_l[j]))
                if abs(dot_val) < 1e-16:
                    continue
                na = b_mat[vj].copy()
                na[:, j] -= 1
                na[:, m] += 1
                rhs[vj] += (
                    dot_val * b_mat[vj, j] * _exact_simplex_int(vol, fact, na[:, None, :])[:, 0]
                )

        c_sol = np.linalg.solve(k_stiff, rhs)
        i_zs = float(i_rig - np.dot(rhs, c_sol))
        out[f"I_rig_{ax_name}"] = i_rig
        out[f"I_zs_{ax_name}"] = i_zs
    return out


@dataclass(frozen=True)
class ZhukovskyCapacitanceAlphaEMResult:
    symbolic_zs_laplacian_residual: sp.Expr
    symbolic_zs_div_residual: sp.Expr
    symbolic_zs_curl_residual: sp.Matrix
    symbolic_zs_wall_flux_residuals: tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]
    exact_i_rig_par: sp.Rational
    exact_i_zs_par: sp.Rational
    galerkin_i_zs_y_err_p4: float
    i_zs_perp_by_degree: dict[int, float]
    i_zs_perp_p8_to_p10_rel_drift: float
    i_zs_iso_avg_p10: float
    i_zs_iso_over_vol: float
    barycentric_gram_max_err: float
    skew_axis_capacitance_over_eps0_dk: sp.Rational
    dec_route_capacitance_over_eps0_dk: sp.Expr
    symbolic_triple_cancellation_residual: sp.Expr
    alpha0_inv_uv_gut_target: float
    alpha_em_inv_uv_target: float
    scheme_a_alpha0_inv_uv: float
    scheme_a_alpha_em_inv_uv: float
    scheme_a_alpha_em_inv_ir: float
    scheme_b_eta_em: float
    scheme_b_alpha0_inv_uv: float
    scheme_b_alpha_em_inv_uv: float
    scheme_b_alpha_em_inv_ir: float
    scheme_ab_ir_midpoint: float
    scheme_c_josephson_alpha0_inv: float
    scheme_c_cavity_zs_alpha0_inv: float


def verify_zhukovsky_stokes_bevel_capacitance_and_alpha_em_bridge() -> (
    ZhukovskyCapacitanceAlphaEMResult
):
    """Prove exact cubic-harmonic axial Zhukovsky-Stokes theorem on T_1 (I_ZS,y = 32/45 d_K^5),
    converge transverse I_ZS,perp across p=4..10, and audit zero-parameter alpha_EM schemes.
    """
    tx, ty, tz, dk, wy = sp.symbols("tx ty tz d_K omega_y", real=True)
    phi_y = -wy * tx * ty * tz / (2 * dk)
    lap_res = sp.simplify(sp.diff(phi_y, tx, 2) + sp.diff(phi_y, ty, 2) + sp.diff(phi_y, tz, 2))
    assert lap_res == 0

    vx = wy * tz / 2 - sp.diff(phi_y, tx)
    vy = -sp.diff(phi_y, ty)
    vz = -wy * tx / 2 - sp.diff(phi_y, tz)
    div_res = sp.simplify(sp.diff(vx, tx) + sp.diff(vy, ty) + sp.diff(vz, tz))
    curl_vec = sp.Matrix(
        [
            sp.simplify(sp.diff(vz, ty) - sp.diff(vy, tz)),
            sp.simplify(sp.diff(vx, tz) - sp.diff(vz, tx) - wy),
            sp.simplify(sp.diff(vy, tx) - sp.diff(vx, ty)),
        ]
    )
    assert div_res == 0 and curl_vec == sp.zeros(3, 1)

    w1 = sp.simplify((-vx - vy).subs(ty, -dk - tx))
    w2 = sp.simplify((vx - vy).subs(ty, -dk + tx))
    w3 = sp.simplify((vy - vz).subs(ty, dk + tz))
    w4 = sp.simplify((vy + vz).subs(ty, dk - tz))
    assert w1 == 0 and w2 == 0 and w3 == 0 and w4 == 0

    v_sq_unit = (vx**2 + vy**2 + vz**2).subs({dk: 1, wy: 1})
    rig_sq_unit = sp.Rational(1, 4) * (tx**2 + tz**2)
    i_zs_exact = sp.Rational(
        sp.integrate(
            sp.integrate(
                sp.integrate(v_sq_unit, (tx, -(1 + ty), 1 + ty)), (tz, -(1 - ty), 1 - ty)
            ),
            (ty, -1, 1),
        )
    )
    i_rig_exact = sp.Rational(
        sp.integrate(
            sp.integrate(
                sp.integrate(rig_sq_unit, (tx, -(1 + ty), 1 + ty)), (tz, -(1 - ty), 1 - ty)
            ),
            (ty, -1, 1),
        )
    )
    assert i_rig_exact == sp.Rational(16, 15)
    assert i_zs_exact == sp.Rational(32, 45)
    assert i_zs_exact / i_rig_exact == sp.Rational(2, 3)

    i_perp_map: dict[int, float] = {}
    y_err_p4 = 0.0
    for p_deg in (4, 6, 8, 10):
        zs = _solve_zhukovsky_stokes_galerkin(p_deg)
        assert abs(zs["I_zs_x"] - zs["I_zs_z"]) < 1e-13
        i_perp_map[p_deg] = zs["I_zs_x"]
        if p_deg == 4:
            y_err_p4 = abs(zs["I_zs_y"] - float(i_zs_exact))
    assert y_err_p4 < 1e-14
    assert i_perp_map[4] > i_perp_map[6] > i_perp_map[8] > i_perp_map[10]
    drift_8_10 = abs(i_perp_map[8] - i_perp_map[10]) / i_perp_map[10]
    assert drift_8_10 < 5.0e-5

    vol = 16.0 / 3.0
    i_zs_iso = (2.0 * i_perp_map[10] + float(i_zs_exact)) / 3.0
    i_zs_over_vol = i_zs_iso / vol

    geom = _cached_disphenoid_geom()
    gl = np.asarray(geom["grad_L"], dtype=float)
    gram_expected = (
        np.array([[2, 0, -1, -1], [0, 2, -1, -1], [-1, -1, 2, 0], [-1, -1, 0, 2]], dtype=float)
        / 16.0
    )
    gram_err = float(np.max(np.abs(gl @ gl.T - gram_expected)))
    assert gram_err < 1e-15

    c_axis_over_eps_dk = sp.Rational(16, 3) * sp.Rational(1, 4)
    assert c_axis_over_eps_dk == sp.Rational(4, 3)
    c_rt_dec = sp.simplify(4 * (sp.sqrt(2) - 1) / (11 * sp.sqrt(2) - 15))
    assert sp.simplify(c_rt_dec - 4 * (7 + 4 * sp.sqrt(2)) / 17) == 0

    rho0_s, gam0_s, dk_s, eh_s, ec_s, eem_s, b_mag_s = sp.symbols(
        "rho_0 Gamma_0 d_K eta_hbar eta_c eta_EM B_phase", positive=True
    )
    hbar_s = eh_s * rho0_s * (dk_s**3) * gam0_s
    c_s = ec_s * gam0_s / dk_s
    u_mag_fluid = sp.Rational(1, 2) * eem_s * rho0_s * (gam0_s**2) * (dk_s**2) * (b_mag_s**2)
    alpha_inv_sym = sp.simplify((8 * sp.pi / (hbar_s * c_s)) * (u_mag_fluid / (b_mag_s**2)))
    triple_cancel_res = sp.simplify(alpha_inv_sym - 4 * sp.pi * eem_s / (eh_s * ec_s))
    assert triple_cancel_res == 0

    lam1_p7 = float(_cached_beltrami_degree(7)["lambda_1"])
    eta_h = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_c = math.sqrt(3.0) / lam1_p7
    eta_k = 4.0 / 3.0

    inv_a2_mz = SIN2_TW_MZ * ALPHA_EM_MZ_INV
    inv_a1_mz = 0.6 * (1.0 - SIN2_TW_MZ) * ALPHA_EM_MZ_INV
    i_req = 2.0 * math.pi * (inv_a1_mz - inv_a2_mz)
    mu_uv_1e6 = E_PL_GEV / (1000.0 * (1.0 + 1.0 / math.sqrt(2.0)))
    ln_tot = math.log(mu_uv_1e6 / M_Z_GEV)
    ln_ms_mz = (i_req - (28.0 / 5.0) * ln_tot) / ((109.0 / 15.0) - (28.0 / 5.0))
    alpha0_uv_target = inv_a2_mz - ((-19.0 / 6.0) * ln_ms_mz + 1.0 * (ln_tot - ln_ms_mz)) / (
        2.0 * math.pi
    )
    alpha_em_uv_target = (8.0 / 3.0) * alpha0_uv_target
    rg_shift_uv_to_ir = (ALPHA_EM_MZ_INV - alpha_em_uv_target) + (
        ALPHA_EM_CODATA_INV - ALPHA_EM_MZ_INV
    )

    a0_a = (4.0 * math.pi) / (eta_h * eta_c)
    aem_uv_a = (8.0 / 3.0) * a0_a
    aem_ir_a = aem_uv_a + rg_shift_uv_to_ir

    eta_em_b = 4.0 * eta_k * (eta_c**2)
    a0_b = (4.0 * math.pi * eta_em_b) / (eta_h * eta_c)
    aem_uv_b = (8.0 / 3.0) * a0_b
    aem_ir_b = aem_uv_b + rg_shift_uv_to_ir
    ir_mid = 0.5 * (aem_ir_a + aem_ir_b)

    assert aem_ir_b < ALPHA_EM_CODATA_INV < aem_ir_a
    assert abs(ir_mid - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.01

    a0_c_jos = a0_a / (4.0 * (math.pi**2))
    a0_c_zs = (4.0 * math.pi * i_zs_over_vol) / (eta_h * eta_c)
    assert 0.5 < a0_c_jos < 1.5 and 2.0 < a0_c_zs < 4.0

    return ZhukovskyCapacitanceAlphaEMResult(
        symbolic_zs_laplacian_residual=lap_res,
        symbolic_zs_div_residual=div_res,
        symbolic_zs_curl_residual=curl_vec,
        symbolic_zs_wall_flux_residuals=(w1, w2, w3, w4),
        exact_i_rig_par=i_rig_exact,
        exact_i_zs_par=i_zs_exact,
        galerkin_i_zs_y_err_p4=y_err_p4,
        i_zs_perp_by_degree=i_perp_map,
        i_zs_perp_p8_to_p10_rel_drift=drift_8_10,
        i_zs_iso_avg_p10=i_zs_iso,
        i_zs_iso_over_vol=i_zs_over_vol,
        barycentric_gram_max_err=gram_err,
        skew_axis_capacitance_over_eps0_dk=c_axis_over_eps_dk,
        dec_route_capacitance_over_eps0_dk=c_rt_dec,
        symbolic_triple_cancellation_residual=triple_cancel_res,
        alpha0_inv_uv_gut_target=alpha0_uv_target,
        alpha_em_inv_uv_target=alpha_em_uv_target,
        scheme_a_alpha0_inv_uv=a0_a,
        scheme_a_alpha_em_inv_uv=aem_uv_a,
        scheme_a_alpha_em_inv_ir=aem_ir_a,
        scheme_b_eta_em=eta_em_b,
        scheme_b_alpha0_inv_uv=a0_b,
        scheme_b_alpha_em_inv_uv=aem_uv_b,
        scheme_b_alpha_em_inv_ir=aem_ir_b,
        scheme_ab_ir_midpoint=ir_mid,
        scheme_c_josephson_alpha0_inv=a0_c_jos,
        scheme_c_cavity_zs_alpha0_inv=a0_c_zs,
    )


# =============================================================================
# VERIFIER 3: (4,4,4) Quaternion-Hopf SO(4) Skyrme Couplings & Nucleon BVP
# =============================================================================


@dataclass(frozen=True)
class CellularSkyrmeCouplingsAndNucleonResult:
    quaternion_hopf_so4_residual: sp.Expr
    symbolic_eta6_cancellation_residual: sp.Expr
    a2_bevel: float
    a4_zhukovsky: float
    a6_winding: float
    eta6_derived: float
    bvp_3grid_f1_max_drift: float
    bvp_derrick_virial_rel_err: float
    bvp_sec_min_val: float
    lambda_rot_2: float
    lambda_rot_4: float
    lambda_rot_6: float
    w4_rot_fraction: float
    isoscalar_r2_b: float
    isovector_r2_iso1: float
    proton_r2_skyrme: float
    neutron_r2_skyrme: float
    neutron_to_proton_r2_ratio: float


def verify_quaternion_hopf_skyrme_couplings_and_nucleon_bvp() -> (
    CellularSkyrmeCouplingsAndNucleonResult
):
    """Prove exact (4,4,4) quaternion-Hopf -> SO(4) Skyrme commutator identity, derive parameter-free
    eta_6 = 1.3602, and verify negative neutron <r^2>_n < 0 on the 3-grid converged mu_V=0 BVP.
    """
    u1, u2, u3, u4 = sp.symbols("u1 u2 u3 u4", real=True)
    v1, v2, v3, v4 = sp.symbols("v1 v2 v3 v4", real=True)
    u_vec = sp.Matrix([u1, u2, u3, u4])
    v_vec = sp.Matrix([v1, v2, v3, v4])

    j1 = sp.Matrix([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]])
    j2 = sp.Matrix([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]])
    j3 = sp.Matrix([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]])

    lhs_hopf = 2 * sum(((u_vec.T * jm * v_vec)[0, 0]) ** 2 for jm in (j1, j2, j3))
    rhs_skyrme = sum(
        (u_vec[a] * v_vec[b] - u_vec[b] * v_vec[a]) ** 2 for a in range(4) for b in range(4)
    )
    so4_res = sp.expand(lhs_hopf - rhs_skyrme)
    assert so4_res == 0

    rho0_s, gam_s, dk_s, a2_s, a4_s, a6_s = sp.symbols(
        "rho_0 Gamma_sol d_K a_2 a_4 a_6", positive=True
    )
    fpi2_s = a2_s * rho0_s * (gam_s**2)
    es_inv2_s = a4_s * rho0_s * (gam_s**2) * (dk_s**2)
    lam62_s = a6_s * rho0_s * (gam_s**2) * (dk_s**4)
    eta6_sym = sp.simplify(lam62_s * fpi2_s / (es_inv2_s**2))
    eta6_cancel_res = sp.simplify(eta6_sym - (a6_s * a2_s) / (a4_s**2))
    assert eta6_cancel_res == 0

    lam1_p7 = float(_cached_beltrami_degree(7)["lambda_1"])
    eta_c = math.sqrt(3.0) / lam1_p7
    eta_k = 4.0 / 3.0
    vol_d = 16.0 / 3.0
    zs_p10 = _solve_zhukovsky_stokes_galerkin(10)
    i_zs_iso = (2.0 * zs_p10["I_zs_x"] + (32.0 / 45.0)) / 3.0

    a2_val = 0.25 * eta_k * (eta_c**2)
    a4_val = 4.0 * (i_zs_iso / vol_d)
    a6_val = (vol_d**2) * (eta_c**2)
    eta6_val = (a6_val * a2_val) / (a4_val**2)
    assert 1.30 < eta6_val < 1.42

    r_s, f_s, fp_s = sp.symbols("r f fp", real=True)
    sf_s = sp.sin(f_s)
    rho_tot_s = (
        eta6_val * (fp_s**2 * sf_s**4) / (8 * sp.pi**4 * r_s**4)
        + sp.Rational(1, 2) * (2 * fp_s**2 * sf_s**2 / r_s**2 + sf_s**4 / r_s**4)
        + sp.Rational(1, 2) * (fp_s**2 + 2 * sf_s**2 / r_s**2)
    )
    l_rad_s = -(r_s**2) * rho_tot_s
    a_kin_s = eta6_val * sf_s**4 / (4 * sp.pi**4 * r_s**4) + 2 * sf_s**2 / r_s**2 + 1
    dl_df_fn = sp.lambdify((r_s, f_s, fp_s), sp.diff(l_rad_s, f_s), modules="numpy")
    a_kin_fn = sp.lambdify((r_s, f_s), a_kin_s, modules="numpy")

    r_min, r_max = 1.0e-3, 300.0
    s_min, s_max = math.log(r_min), math.log(r_max)

    def _ode(sv: np.ndarray, y: np.ndarray) -> np.ndarray:
        rv = np.exp(sv)
        fv, pv = y[0], y[1]
        af = a_kin_fn(rv, fv)
        fpv = -pv / ((rv**2) * af)
        return np.vstack([rv * fpv, rv * dl_df_fn(rv, fv, fpv)])

    def _bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        fp_a = -ya[1] / ((r_min**2) * a_kin_fn(r_min, ya[0]))
        fp_b = -yb[1] / ((r_max**2) * a_kin_fn(r_max, yb[0]))
        return np.array([ya[0] - r_min * fp_a, (yb[0] - math.pi) + 0.5 * r_max * fp_b])

    f1_vals: list[float] = []
    sol_best = None
    for n_grid in (140, 280, 560):
        s0 = np.linspace(s_min, s_max, n_grid)
        r0 = np.exp(s0)
        f0 = 2.0 * np.arctan(r0)
        fp0 = 2.0 / (1.0 + r0**2)
        p0 = -(r0**2) * a_kin_fn(r0, f0) * fp0
        sol = solve_bvp(_ode, _bc, s0, np.vstack([f0, p0]), tol=1e-9, max_nodes=8000)
        assert sol.success
        f1_vals.append(float(sol.sol(np.array([0.0]))[0][0]))
        sol_best = sol

    assert sol_best is not None
    f1_drift = max(abs(f1_vals[0] - f1_vals[2]), abs(f1_vals[1] - f1_vals[2]))
    assert f1_drift < 1.0e-6

    sg = np.linspace(s_min, s_max, 2400)
    rg = np.exp(sg)
    fv, pv = sol_best.sol(sg)
    fpv = -pv / ((rg**2) * a_kin_fn(rg, fv))
    sfv = np.sin(fv)

    rho6 = eta6_val * (fpv**2) * (sfv**4) / (8.0 * (math.pi**4) * (rg**4))
    rho4 = 0.5 * (2.0 * (fpv**2) * (sfv**2) / (rg**2) + (sfv**4) / (rg**4))
    rho2 = 0.5 * (fpv**2 + 2.0 * (sfv**2) / (rg**2))
    sec_min = float(np.min(4.0 * rho6 + 2.0 * rho4))
    assert sec_min > 0.0

    e6 = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho6, sg))
    e4 = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho4, sg))
    e2 = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho2, sg))
    vir_err = abs(e2 - (e4 + 3.0 * e6)) / e2
    assert vir_err < 1.0e-6

    d_rot2 = sfv**2
    d_rot4 = (sfv**2) * (fpv**2 + (sfv**2) / (rg**2))
    d_rot6 = eta6_val * (sfv**4) * (fpv**2) / (4.0 * (math.pi**4) * (rg**2))
    lam_rot2 = float((2.0 / 3.0) * np.trapezoid(4.0 * math.pi * (rg**3) * d_rot2, sg))
    lam_rot4 = float((2.0 / 3.0) * np.trapezoid(4.0 * math.pi * (rg**3) * d_rot4, sg))
    lam_rot6 = float((2.0 / 3.0) * np.trapezoid(4.0 * math.pi * (rg**3) * d_rot6, sg))
    w4_frac = lam_rot4 / (lam_rot4 + lam_rot6)
    assert w4_frac > 0.85

    rho_b = (sfv**2) * fpv / (2.0 * (math.pi**2) * (rg**2))
    r2_b = float(np.trapezoid(4.0 * math.pi * (rg**5) * rho_b, sg))
    r2_4 = float(np.trapezoid(4.0 * math.pi * (rg**5) * d_rot4, sg)) / float(
        np.trapezoid(4.0 * math.pi * (rg**3) * d_rot4, sg)
    )
    r2_6 = float(np.trapezoid(4.0 * math.pi * (rg**5) * d_rot6, sg)) / float(
        np.trapezoid(4.0 * math.pi * (rg**3) * d_rot6, sg)
    )
    r2_iso1 = (1.0 - w4_frac) * r2_6 + w4_frac * r2_4
    r2_p = 0.5 * (r2_b + r2_iso1)
    r2_n = 0.5 * (r2_b - r2_iso1)
    np_ratio = r2_n / r2_p
    assert r2_n < 0.0 and -0.25 < np_ratio < -0.08

    return CellularSkyrmeCouplingsAndNucleonResult(
        quaternion_hopf_so4_residual=so4_res,
        symbolic_eta6_cancellation_residual=eta6_cancel_res,
        a2_bevel=a2_val,
        a4_zhukovsky=a4_val,
        a6_winding=a6_val,
        eta6_derived=eta6_val,
        bvp_3grid_f1_max_drift=f1_drift,
        bvp_derrick_virial_rel_err=vir_err,
        bvp_sec_min_val=sec_min,
        lambda_rot_2=lam_rot2,
        lambda_rot_4=lam_rot4,
        lambda_rot_6=lam_rot6,
        w4_rot_fraction=w4_frac,
        isoscalar_r2_b=r2_b,
        isovector_r2_iso1=r2_iso1,
        proton_r2_skyrme=r2_p,
        neutron_r2_skyrme=r2_n,
        neutron_to_proton_r2_ratio=np_ratio,
    )


# =============================================================================
# VERIFIER 4: Hydrodynamic Kibble-Zurek & Kelvin Disclination Coarsening Window
# =============================================================================


@dataclass(frozen=True)
class DisclinationKibbleZurekWindowResult:
    symbolic_frank_tension_pos: bool
    dk_ng1_m: float
    dk_ng1e6_m: float
    xi_holo_floor_t0_m: float
    xi_kz_init_m: float
    xi_kz_stretched_t0_m: float
    xi_kelvin_coarsened_ng1_t0_m: float
    xi_kelvin_coarsened_ng1e6_t0_m: float
    dphi_rms_10tev_ng1_kz_rad: float
    dphi_rms_100mev_ng1_kelvin_rad: float
    dphi_rms_100mev_ng1e6_kelvin_rad: float
    rayleigh_l_scat_10tev_ng1_over_dhub: float
    rayleigh_l_scat_10tev_ng1e6_over_dhub: float
    holo_margin_decades_kz: float


def verify_hydrodynamic_disclination_kibble_zurek_window() -> DisclinationKibbleZurekWindowResult:
    """Verify 1D Frank disclination tension, 2D idler seam coarsening D_seam = tilde_eta_c * Gamma_0,
    and Tweak B Kibble-Zurek / Kelvin coarsened xi_dom(t_0) against GRB, Rayleigh, and holographic bounds.
    """
    rho0_s, gam0_s, xi_s, dk_s = sp.symbols("rho_0 Gamma_0 xi_dom d_K", positive=True)
    t_frank = (sp.pi / 2) * rho0_s * (gam0_s**2) * sp.log(xi_s / dk_s)
    frank_pos = bool(sp.ask(sp.Q.positive(t_frank.subs(xi_s, 10 * dk_s))))
    assert frank_pos

    tb = verify_tweak_b_starobinsky_crystallization_and_reheating()
    m_phi_gev = tb.m_phi_gev_n55
    t_reh_gev = tb.t_reh_gev_n55
    t0_gev = 2.7255 * 8.617333262e-5 * 1.0e-9
    g_reh = 106.75
    gs_ratio = (g_reh / 3.9091) ** (1.0 / 3.0)
    a_stretch = gs_ratio * (t_reh_gev / t0_gev)

    h_reh_gev = math.sqrt((math.pi**2) * g_reh / 90.0) * (t_reh_gev**2) / M0_RED_PL_GEV
    t_reh_s = (HBAR_SI / GEV_TO_J) / (2.0 * h_reh_gev)

    lam1_p7 = float(_cached_beltrami_degree(7)["lambda_1"])
    eta_c = math.sqrt(3.0) / lam1_p7
    eta_k = 4.0 / 3.0
    eta_h = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))

    dk_1 = math.sqrt(math.pi * eta_c * eta_k / eta_h) * L_PL_SI
    dk_1e6 = dk_1 * 1.0e3

    l_phi_m = HBAR_C_GEV_M / m_phi_gev
    h_end_gev = 0.5 * m_phi_gev
    xi_kz_init = l_phi_m * ((m_phi_gev / h_end_gev) ** (1.0 / 3.0))
    xi_kz_t0 = xi_kz_init * a_stretch

    d_seam_1 = C_SI * dk_1
    d_seam_1e6 = C_SI * dk_1e6 / 1.0e6
    xi_kelv_1_reh = math.sqrt(xi_kz_init**2 + 2.0 * d_seam_1 * t_reh_s)
    xi_kelv_1e6_reh = math.sqrt(xi_kz_init**2 + 2.0 * d_seam_1e6 * t_reh_s)
    xi_kelv_1_t0 = xi_kelv_1_reh * a_stretch
    xi_kelv_1e6_t0 = xi_kelv_1e6_reh * a_stretch

    xi_holo_t0 = ((4.0 / 3.0) * D_HUBBLE_M * (L_PL_SI**2)) ** (1.0 / 3.0)
    d_1gpc = 1.0e3 * MPC_TO_M
    k_10tev = 1.0e4 / HBAR_C_GEV_M
    k_100mev = 0.1 / HBAR_C_GEV_M
    biref_vor = 1.0 / 12.0

    dphi_10tev_1_kz = (0.5 * biref_vor) * (k_10tev**3) * (dk_1**2) * math.sqrt(d_1gpc * xi_kz_t0)
    dphi_100mev_1_kelv = (
        (0.5 * biref_vor) * (k_100mev**3) * (dk_1**2) * math.sqrt(d_1gpc * xi_kelv_1_t0)
    )
    dphi_100mev_1e6_kelv = (
        (0.5 * biref_vor) * (k_100mev**3) * (dk_1e6**2) * math.sqrt(d_1gpc * xi_kelv_1e6_t0)
    )

    def _l_scat_over_dhub(dk_m: float, xi_m: float) -> float:
        dn_twist = (1.0 / 3.0) * ((dk_m / xi_m) ** 2)
        l_inv = (dn_twist**2) * (k_10tev**4) * (xi_m**3)
        return 1.0 / (l_inv * D_HUBBLE_M)

    l_rat_1 = _l_scat_over_dhub(dk_1, xi_kelv_1_t0)
    l_rat_1e6 = _l_scat_over_dhub(dk_1e6, xi_kelv_1e6_t0)
    holo_decades = math.log10(xi_kz_t0 / xi_holo_t0)

    assert dphi_10tev_1_kz < 1.0e-2
    assert dphi_100mev_1_kelv < 1.0e-12
    assert dphi_100mev_1e6_kelv < 1.0e-8
    assert l_rat_1 > 1.0e20 and l_rat_1e6 > 1.0e15
    assert holo_decades > 7.5

    return DisclinationKibbleZurekWindowResult(
        symbolic_frank_tension_pos=frank_pos,
        dk_ng1_m=dk_1,
        dk_ng1e6_m=dk_1e6,
        xi_holo_floor_t0_m=xi_holo_t0,
        xi_kz_init_m=xi_kz_init,
        xi_kz_stretched_t0_m=xi_kz_t0,
        xi_kelvin_coarsened_ng1_t0_m=xi_kelv_1_t0,
        xi_kelvin_coarsened_ng1e6_t0_m=xi_kelv_1e6_t0,
        dphi_rms_10tev_ng1_kz_rad=dphi_10tev_1_kz,
        dphi_rms_100mev_ng1_kelvin_rad=dphi_100mev_1_kelv,
        dphi_rms_100mev_ng1e6_kelvin_rad=dphi_100mev_1e6_kelv,
        rayleigh_l_scat_10tev_ng1_over_dhub=l_rat_1,
        rayleigh_l_scat_10tev_ng1e6_over_dhub=l_rat_1e6,
        holo_margin_decades_kz=holo_decades,
    )
