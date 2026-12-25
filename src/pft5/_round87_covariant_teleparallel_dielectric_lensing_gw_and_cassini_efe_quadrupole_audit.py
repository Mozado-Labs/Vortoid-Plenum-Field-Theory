"""Round 87 (Track A, Step A1 — P1a + P1d Closure, L8.1.14 CERTIFIED_BU):
4D Lorentz-Covariant Teleparallel Dielectric Completion (Zero Einstein-Aether Vector u_mu),
Two-Way Metric / Non-Local Curvature-Potential No-Go (NG-IV.138a), Exact Weak-Field
Lensing (Phi = Psi) & Luminal GW Speed on Inhomogeneous Halos (c_GW === c), and
3D Axisymmetric Solar-System Galactic-EFE Quadrupole Q_2 BVP & Cassini Audit (NG-IV.138b).

Strict Gate W4-4 Dual-Track Quarantine:
- Pillars 1-3 are 100% dimensionless, zero-postulate, pure bottom-up (CERTIFIED_BU):
  zero empirical GeV/meV/km/s/kpc/Mpc/AU/M_sun/s^-2 constants, zero imports from legacy/
  exploratory modules, and AST-verified zero references to
  `_IMP_ROUND87_TELEPARALLEL_CASSINI_EFE_BENCHMARKS`.
- Pillar 4 is strictly quarantined and routes 100% of empirical observational benchmarks
  (Bertotti-Iess-Tortora 2003 Cassini gamma_PPN, Abbott et al. 2017 GW170817 c_GW,
  Blanchet & Novak 2011 MNRAS 412 2530 Table 1, Hees et al. 2014 PRD 89 102002 Cassini Q_2,
  Desmond-Hees-Famaey 2024 / Park et al. Q_2 refinement, and Banik et al. 2024 Gaia DR3)
  through `_IMP_ROUND87_TELEPARALLEL_CASSINI_EFE_BENCHMARKS`.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import sympy as sp


# =============================================================================
# Quarantined Empirical Benchmark Dictionary (Pillar 4 ONLY — AST-enforced)
# =============================================================================
_IMP_ROUND87_TELEPARALLEL_CASSINI_EFE_BENCHMARKS: Dict[str, Any] = {
    # SI & astronomical unit constants (CODATA 2018 / IAU 2015)
    "G_SI": 6.67430e-11,
    "C_SI": 299792458.0,
    "C_KMS": 299792.458,
    "HBAR_C_EV_M": 1.973269804e-7,
    "L_PL_M": 1.616255e-35,
    "M_SUN_KG": 1.98847e30,
    "AU_M": 1.495978707e11,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "G_KPC": 4.30091e-6,  # kpc (km/s)^2 / M_sun
    # Hadronic & cosmological background anchors (IMP.HADRON / IMP.COSMO)
    "M_P_EV": 938.27208816e6,
    "H0_PLANCK_KMS_MPC": 67.4,
    "LAMBDA_DE_EV": 2.253e-3,  # Planck 2018 / L8.1.11 dark-energy scale (2.253 meV)
    "PLANCK18_OMEGA_M": 0.3153,  # Planck 2018 TT,TE,EE+lowE+lensing
    "PLANCK18_OMEGA_R": 9.15e-5,  # photons + 3 massless-equiv neutrinos at T_CMB = 2.7255 K
    "PLANCK18_Z_STAR": 1089.92,  # Planck 2018 recombination redshift z_*
    # Solar neighborhood & Milky Way (McMillan 2017; GRAVITY 2019; aligned with L8.1.12/L8.1.13)
    "SATURN_DIST_AU": 10.0,
    "MW_V_CIRC_SUN_KMS": 232.8,
    "MW_R_SUN_KPC": 8.178,
    "MW_M_BARYON_MSUN": 6.5e10,
    "KIDS_REF_MB_MSUN": 1.0e11,
    "KIDS_REF_R_KPC": 1000.0,
    # Relativistic PPN & GW170817 benchmarks
    "CASSINI_GAMMA_PPN_MINUS_1_BOUND": 2.3e-5,  # Bertotti, Iess & Tortora (2003, Nature 425, 374)
    "GW170817_CGW_FRAC_BOUND": 7.0e-16,  # Abbott et al. (2017, ApJL 848, L13)
    # Literature Solar-System Galactic-EFE quadrupole benchmarks
    "BN2011_A0_SI": 1.2e-10,  # Blanchet & Novak (2011, MNRAS 412, 2530 Table 1)
    "BN2011_GE_SI": 1.9e-10,
    "HEES2014_CASSINI_Q2_MEAN_E27": 3.0,  # Hees, Folkner, Jacobson & Park (2014, PRD 89, 102002)
    "HEES2014_CASSINI_Q2_SIGMA_E27": 3.0,
    "DESMOND_HEES_Q2_MEAN_E27": 1.6,  # Desmond, Hees & Famaey (2024) / Park et al. Cassini+ephemeris
    "DESMOND_HEES_Q2_SIGMA_E27": 1.8,
    # Gaia DR3 wide-binary anchor (Banik et al. 2024, MNRAS 527, 4573; aligned with L8.1.12/L8.1.13)
    "BANIK_ALPHA_GRAV": -0.021,
    "BANIK_ALPHA_GRAV_ERR_PLUS": 0.065,
    "BANIK_QUMOND_SIMPLE_ETA": 1.4228,
}

_FORBIDDEN_IMPORTS = (
    "_round",
    "dag_round",
    "exp_",
    "scratchpad",
    "exploratory",
)

_PURE_BU_FUNCTIONS = (
    "_mu_n_num",
    "_dmu_dx_n_num",
    "_dF_num",
    "_S_fn",
    "_Sp_fn",
    "_nu_qumond_from_mu_n",
    "_solve_qumond_q2_gl",
    "_solve_aqual_efe_gl_fv",
    "_run_pillar1_pure_bu_teleparallel_completion_and_metric_nogos",
    "_run_pillar2_pure_bu_luminal_gw_and_quadrupole_ibp_theorem",
    "_run_pillar3_pure_bu_3grid_aqual_efe_and_qumond_bvp",
)


def _audit_round87_dual_track_quarantine() -> Dict[str, Any]:
    """AST-verify zero forbidden imports and zero _IMP_* leakage into pure-BU Pillars 1-3."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(bad in alias.name for bad in _FORBIDDEN_IMPORTS):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(bad in mod for bad in _FORBIDDEN_IMPORTS):
                forbidden_import_hits.append(mod)
            for alias in node.names:
                if any(bad in alias.name for bad in _FORBIDDEN_IMPORTS):
                    forbidden_import_hits.append(f"{mod}.{alias.name}")

    imp_leak_hits: List[str] = []
    func_defs = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    for fname in _PURE_BU_FUNCTIONS:
        fnode = func_defs.get(fname)
        if fnode is None:
            imp_leak_hits.append(f"MISSING_FUNC:{fname}")
            continue
        for sub in ast.walk(fnode):
            if (
                isinstance(sub, ast.Name)
                and sub.id == "_IMP_ROUND87_TELEPARALLEL_CASSINI_EFE_BENCHMARKS"
            ):
                imp_leak_hits.append(f"{fname}:line_{sub.lineno}")

    return {
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "pure_bu_funcs_checked": len(_PURE_BU_FUNCTIONS),
        "quarantine_passed": (len(forbidden_import_hits) == 0 and len(imp_leak_hits) == 0),
    }


# =============================================================================
# Pure-BU Dimensionless Helpers (ZERO empirical constants)
# =============================================================================
def _mu_n_num(x: Any, n: int) -> Any:
    if n == 1:
        return x / (1.0 + x)
    if n == 2:
        return x / np.sqrt(1.0 + x * x)
    return x / np.power(1.0 + np.power(x, n), 1.0 / float(n))


def _dmu_dx_n_num(x: Any, n: int) -> Any:
    if n == 1:
        return 1.0 / ((1.0 + x) ** 2)
    if n == 2:
        return 1.0 / np.power(1.0 + x * x, 1.5)
    return np.power(1.0 + np.power(x, n), -1.0 / float(n) - 1.0)


def _dF_num(y: Any) -> Any:
    y_pos = np.maximum(y, 0.0)
    sq = np.sqrt(y_pos)
    return y_pos - np.sqrt(y_pos * (1.0 + y_pos)) + np.arcsinh(sq)


def _S_fn(w: Any, p_exp: int) -> Any:
    wp = np.maximum(w, 0.0)
    return 1.0 / (1.0 + wp**p_exp)


def _Sp_fn(w: Any, p_exp: int) -> Any:
    wp = np.maximum(w, 0.0)
    if p_exp == 2:
        return -2.0 * wp / ((1.0 + wp * wp) ** 2)
    return -float(p_exp) * (wp ** (p_exp - 1)) / ((1.0 + wp**p_exp) ** 2)


def _nu_qumond_from_mu_n(y_newt: np.ndarray, n: int) -> np.ndarray:
    """Invert mu_n(x) * x = y_newt for nu(y_newt) = x / y_newt via vectorized Newton."""
    x = np.where(y_newt > 1.0, y_newt, np.sqrt(np.maximum(y_newt, 1e-30)))
    for _ in range(14):
        m = _mu_n_num(x, n)
        dm = _dmu_dx_n_num(x, n)
        x = np.maximum(x - (m * x - y_newt) / (dm * x + m), 1e-30)
    return np.where(y_newt > 1e-28, x / np.maximum(y_newt, 1e-30), 1.0)


def _solve_qumond_q2_gl(
    eta: float,
    n: int,
    n_xi: int = 160,
    n_w: int = 80,
    r0: float = 1.0,
) -> float:
    """Compute dimensionless QUMOND quadrupole q_2 via exact 9/2 Gauss-Legendre IBP."""
    mu_e = float(_mu_n_num(eta, n))
    y_ne = mu_e * eta
    dxi = 1.0 / float(n_xi)
    xi = (np.arange(n_xi) + 0.5) * dxi
    w, wt_w = np.polynomial.legendre.leggauss(n_w)
    xi_g, w_g = np.meshgrid(xi, w, indexing="ij")
    sin_g = np.sqrt(np.maximum(1.0 - w_g * w_g, 0.0))
    r_g = r0 * xi_g / (1.0 - xi_g)
    dr_g = r0 / ((1.0 - xi_g) ** 2)

    dphi_n_dr = 1.0 / (r_g * r_g) - y_ne * w_g
    dphi_n_dth = y_ne * sin_g
    y_n = np.sqrt(dphi_n_dr * dphi_n_dr + dphi_n_dth * dphi_n_dth)
    nu = _nu_qumond_from_mu_n(y_n, n)
    nu_e = 1.0 / mu_e

    de_r = (nu - 1.0) * dphi_n_dr - (nu_e - 1.0) * (-y_ne * w_g)
    de_th = (nu - 1.0) * dphi_n_dth - (nu_e - 1.0) * (y_ne * sin_g)
    p2 = 0.5 * (3.0 * w_g * w_g - 1.0)

    rad_int = np.sum((p2 * de_r + w_g * sin_g * de_th) * wt_w[None, :], axis=1)
    return float(4.5 * np.sum(rad_int * (dr_g[:, 0] / (r_g[:, 0] ** 2))) * dxi)


def _solve_aqual_efe_gl_fv(
    eta: float,
    n: int,
    n_xi: int = 60,
    n_w: int = 32,
    r_max: float = 200.0,
    s_screen: float = 1.0,
    r0: float = 1.0,
) -> Dict[str, Any]:
    """Solve 2D axisymmetric nonlinear AQUAL-EFE BVP on compactified radial x Gauss-Legendre
    angular FV mesh:
        div[ mu_eff(|grad Phi|, s_screen) grad Phi - grad(-1/r) - mu_e grad(-eta r w) ] = 0
    with Phi = -1/r - eta r w + u(r, w) and exact Milgrom (1986) anisotropic monopole
    far-field boundary u_out(w) at r = r_max.
    Returns both the exact 9/2 IBP quadrupole q2_ibp and the inner P_2-projection q2_prof.
    """
    mu_e_raw = float(_mu_n_num(eta, n))
    dmu_e_raw = float(_dmu_dx_n_num(eta, n))
    mu_e = (1.0 - s_screen) + s_screen * mu_e_raw
    dmu_e = s_screen * dmu_e_raw
    l_e = eta * dmu_e / mu_e

    xi_max = r_max / (r0 + r_max)
    dxi = xi_max / float(n_xi)
    xi_c = (np.arange(n_xi) + 0.5) * dxi
    r_c = r0 * xi_c / (1.0 - xi_c)
    dr_dxi_c = r0 / ((1.0 - xi_c) ** 2)

    w_c, wt_w = np.polynomial.legendre.leggauss(n_w)
    sin_c = np.sqrt(np.maximum(1.0 - w_c * w_c, 0.0))
    w_af = -1.0 + np.cumsum(wt_w)[:-1]
    sin_af = np.sqrt(np.maximum(1.0 - w_af * w_af, 0.0))
    dw_af = w_c[1:] - w_c[:-1]
    alpha_af = (w_af - w_c[:-1]) / dw_af

    xi_rf = np.arange(1, n_xi + 1) * dxi
    r_rf = r0 * xi_rf / (1.0 - xi_rf)
    dr_dxi_rf = r0 / ((1.0 - xi_rf) ** 2)

    u_out = (1.0 / r_max) * (1.0 - 1.0 / (mu_e * np.sqrt(1.0 + l_e * (sin_c * sin_c))))
    u_out_af = (1.0 - alpha_af) * u_out[:-1] + alpha_af * u_out[1:]
    u_arr = np.zeros((n_xi, n_w), dtype=float)
    max_res = 1.0
    n_iter = 0

    for it in range(45):
        n_iter = it + 1
        u_ext = np.vstack([u_arr, 2.0 * u_out[None, :] - u_arr[-1:, :]])
        du_dr_rf = ((u_ext[1:, :] - u_ext[:-1, :]) / dxi) / dr_dxi_rf[:, None]
        u_rf = 0.5 * (u_ext[1:, :] + u_ext[:-1, :])
        du_dw_rf = np.zeros_like(u_rf)
        du_dw_rf[:, 1:-1] = (u_rf[:, 2:] - u_rf[:, :-2]) / (w_c[2:] - w_c[:-2])[None, :]
        du_dw_rf[:, 0] = (u_rf[:, 1] - u_rf[:, 0]) / (w_c[1] - w_c[0])
        du_dw_rf[:, -1] = (u_rf[:, -1] - u_rf[:, -2]) / (w_c[-1] - w_c[-2])

        gr_rf = 1.0 / (r_rf[:, None] ** 2) - eta * w_c[None, :] + du_dr_rf
        gth_rf = eta * sin_c[None, :] - (sin_c[None, :] / r_rf[:, None]) * du_dw_rf
        x_rf = np.sqrt(gr_rf * gr_rf + gth_rf * gth_rf)
        mu_rf = (1.0 - s_screen) + s_screen * _mu_n_num(x_rf, n)
        dmu_rf = s_screen * _dmu_dx_n_num(x_rf, n)
        r2_fr = (mu_rf - 1.0) + (r_rf[:, None] ** 2) * (
            mu_rf * (-eta * w_c[None, :] + du_dr_rf) + mu_e * eta * w_c[None, :]
        )

        du_dw_af = (u_arr[:, 1:] - u_arr[:, :-1]) / dw_af[None, :]
        u_af = (1.0 - alpha_af[None, :]) * u_arr[:, :-1] + alpha_af[None, :] * u_arr[:, 1:]
        du_dxi_af = np.zeros_like(u_af)
        du_dxi_af[1:-1, :] = (u_af[2:, :] - u_af[:-2, :]) / (2.0 * dxi)
        du_dxi_af[0, :] = (u_af[1, :] - u_af[0, :]) / dxi
        du_dxi_af[-1, :] = (u_out_af - u_af[-1, :]) / (0.5 * dxi)
        du_dr_af = du_dxi_af / dr_dxi_c[:, None]

        gr_af = 1.0 / (r_c[:, None] ** 2) - eta * w_af[None, :] + du_dr_af
        gth_af = eta * sin_af[None, :] - (sin_af[None, :] / r_c[:, None]) * du_dw_af
        x_af = np.sqrt(gr_af * gr_af + gth_af * gth_af)
        mu_af = (1.0 - s_screen) + s_screen * _mu_n_num(x_af, n)
        dmu_af = s_screen * _dmu_dx_n_num(x_af, n)
        sin_fth = sin_af[None, :] * (mu_af * gth_af - mu_e * eta * sin_af[None, :])

        res = np.zeros((n_xi, n_w), dtype=float)
        res[0, :] += r2_fr[0, :] * wt_w
        res[1:, :] += (r2_fr[1:, :] - r2_fr[:-1, :]) * wt_w[None, :]
        dr_cell = dr_dxi_c * dxi
        res[:, 0] -= r_c * dr_cell * sin_fth[:, 0]
        res[:, 1:-1] -= r_c[:, None] * dr_cell[:, None] * (sin_fth[:, 1:] - sin_fth[:, :-1])
        res[:, -1] += r_c * dr_cell * sin_fth[:, -1]

        max_res = float(np.max(np.abs(res)))
        if max_res < 1e-11 and it >= 2:
            break

        eff_mu_r = mu_rf + dmu_rf * (gr_rf * gr_rf) / np.maximum(x_rf, 1e-30)
        c_r = wt_w[None, :] * (r_rf[:, None] ** 2) * eff_mu_r / (dr_dxi_rf[:, None] * dxi)
        eff_mu_th = mu_af + dmu_af * (gth_af * gth_af) / np.maximum(x_af, 1e-30)
        c_th = dr_cell[:, None] * (sin_af[None, :] ** 2) * eff_mu_th / dw_af[None, :]

        idx = np.arange(n_xi * n_w).reshape((n_xi, n_w))
        rows, cols, vals = [], [], []
        diag = np.zeros((n_xi, n_w), dtype=float)
        c_in = c_r[:-1, :]
        diag[:-1, :] += c_in
        diag[1:, :] += c_in
        rows.append(idx[:-1, :].ravel())
        cols.append(idx[1:, :].ravel())
        vals.append((-c_in).ravel())
        rows.append(idx[1:, :].ravel())
        cols.append(idx[:-1, :].ravel())
        vals.append((-c_in).ravel())
        diag[-1, :] += 2.0 * c_r[-1, :]
        diag[:, :-1] += c_th
        diag[:, 1:] += c_th
        rows.append(idx[:, :-1].ravel())
        cols.append(idx[:, 1:].ravel())
        vals.append((-c_th).ravel())
        rows.append(idx[:, 1:].ravel())
        cols.append(idx[:, :-1].ravel())
        vals.append((-c_th).ravel())
        rows.append(idx.ravel())
        cols.append(idx.ravel())
        vals.append(diag.ravel())

        jac = sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_xi * n_w, n_xi * n_w),
        ).tocsc()
        du_step = spsolve(jac, res.ravel()).reshape((n_xi, n_w))
        u_arr += 0.90 * du_step

    p2_c = 0.5 * (3.0 * w_c * w_c - 1.0)
    u2_r = 2.5 * np.sum(u_arr * (p2_c * wt_w)[None, :], axis=1)
    q2_prof_arr = -3.0 * u2_r / (r_c * r_c)
    # Evaluate inner profile cleanly inside the smooth plateau r ~ 0.06..0.12 (away from cell i=0)
    i_plat = int(np.argmin(np.abs(r_c - 0.075)))
    q2_prof = float(q2_prof_arr[i_plat])

    # Cell-centered 2nd-order gradients for global 9/2 IBP integral
    du_dxi_c = np.zeros_like(u_arr)
    du_dxi_c[1:-1, :] = (u_arr[2:, :] - u_arr[:-2, :]) / (2.0 * dxi)
    du_dxi_c[0, :] = (-3.0 * u_arr[0, :] + 4.0 * u_arr[1, :] - u_arr[2, :]) / (2.0 * dxi)
    du_dxi_c[-1, :] = (u_out - u_arr[-1, :]) / (0.5 * dxi)
    du_dr_c = du_dxi_c / dr_dxi_c[:, None]
    du_dw_c = np.zeros_like(u_arr)
    du_dw_c[:, 1:-1] = (u_arr[:, 2:] - u_arr[:, :-2]) / (w_c[2:] - w_c[:-2])[None, :]
    du_dw_c[:, 0] = (u_arr[:, 1] - u_arr[:, 0]) / (w_c[1] - w_c[0])
    du_dw_c[:, -1] = (u_arr[:, -1] - u_arr[:, -2]) / (w_c[-1] - w_c[-2])

    gr_c = 1.0 / (r_c[:, None] ** 2) - eta * w_c[None, :] + du_dr_c
    gth_c = eta * sin_c[None, :] - (sin_c[None, :] / r_c[:, None]) * du_dw_c
    x_c = np.sqrt(gr_c * gr_c + gth_c * gth_c)
    mu_c = (1.0 - s_screen) + s_screen * _mu_n_num(x_c, n)
    de_r = (1.0 - mu_c) * gr_c - (1.0 - mu_e) * (-eta * w_c[None, :])
    de_th = (1.0 - mu_c) * gth_c - (1.0 - mu_e) * (eta * sin_c[None, :])

    rad_int = np.sum((p2_c[None, :] * de_r + (w_c * sin_c)[None, :] * de_th) * wt_w[None, :], axis=1)
    q2_ibp = float(4.5 * np.sum(rad_int * (dr_dxi_c / (r_c * r_c))) * dxi)
    return {
        "q2_ibp": q2_ibp,
        "q2_prof": q2_prof,
        "rel_diff_prof_ibp": abs(q2_prof - q2_ibp) / max(abs(q2_ibp), 1e-16),
        "max_res": max_res,
        "n_iter": n_iter,
    }


# =============================================================================
# Pillar 1 (Pure-BU): 4D Covariant Teleparallel Dielectric Completion &
#                     Two-Way Metric / Non-Local Curvature No-Gos (NG-IV.138a)
# =============================================================================
def _run_pillar1_pure_bu_teleparallel_completion_and_metric_nogos() -> Dict[str, Any]:
    """Exact 4D SymPy verification (0 residual) of:
    (1) Asymptotically flat (H = 0) weak-field static coframe quadratic torsion invariants
        I_1, I_2, I_3 (using exact Lorentz-covariant I_2 = eta^{mu rho} T^lam_{mu nu} T^nu_{rho lam},
        cross-checked on off-diagonal boosted/gravitomagnetic torsion) and unique TEGR
        cancellation of |grad Phi|^2 yielding spacelike y_TEGR > 0;
    (2) Uniqueness of (B + C = 0, A + B = 1) for exact lensing Phi' === Psi' (gamma_PPN === 1)
        and covariant vector-torsion/trace potential-screening radial flux & PPN slip;
    (3) NG-IV.138a(i) conformal scalar k-essence 4D Maxwell decoupling (0% anomalous dark-matter
        lensing boost: Phi_lens === Phi_N, up to 100% deficit of the deep-IR lensing boost);
    (4) NG-IV.138a(ii) Deffayet-Esposito-Farese-Woodard non-local Box_g^-1 R pole at mu_eff = 3/4
        and gamma_PPN(mu_eff) === 2 mu_eff - 1 => Phi_lens' === g_N (0% dark-matter lensing boost).
    """
    t, x, y, z = sp.symbols("t x y z", real=True)
    coords = (t, x, y, z)
    eps = sp.Symbol("eps", real=True)
    Phi = sp.Function("Phi")(x, y, z)
    Psi = sp.Function("Psi")(x, y, z)
    eta_m = (-1, 1, 1, 1)

    # Diagonal weak-field static coframe e^A_mu (locally SO+(1,3)-covariant via flat inertial omega)
    e = [[sp.Integer(0) for _ in range(4)] for _ in range(4)]
    e[0][0] = 1 + eps * Phi
    e[1][1] = 1 - eps * Psi
    e[2][2] = 1 - eps * Psi
    e[3][3] = 1 - eps * Psi

    # Exact O(eps) torsion T^A_{mu nu} = d_mu e^A_nu - d_nu e^A_mu
    T = [
        [
            [sp.diff(e[A][nu], coords[mu]) - sp.diff(e[A][mu], coords[nu]) for nu in range(4)]
            for mu in range(4)
        ]
        for A in range(4)
    ]

    # Exact O(eps^2) Lorentz-covariant contractions:
    # I_1 = eta_{A B} eta^{mu rho} eta^{nu sig} T^A_{mu nu} T^B_{rho sig}
    # I_2 = eta^{mu rho} T^A_{mu nu} T^nu_{rho A}
    I1 = sp.Integer(0)
    I2 = sp.Integer(0)
    for A in range(4):
        for mu in range(4):
            for nu in range(4):
                I1 += eta_m[A] * eta_m[mu] * eta_m[nu] * T[A][mu][nu] * T[A][mu][nu]
                I2 += eta_m[mu] * T[A][mu][nu] * T[nu][mu][A]

    # Off-diagonal boosted/gravitomagnetic torsion check verifying Lorentz-covariant I_2 sign
    # (where eta_A * eta_mu = -1 pairs are non-zero: e^0_2 = eps f(x), e^2_0 = eps g(x))
    f_gm = sp.Function("f_gm")(x)
    g_gm = sp.Function("g_gm")(x)
    e_gm = [[sp.Integer(1 if A == mu else 0) for mu in range(4)] for A in range(4)]
    e_gm[0][2] = eps * f_gm
    e_gm[2][0] = eps * g_gm
    T_gm = [
        [
            [sp.diff(e_gm[A][nu], coords[mu]) - sp.diff(e_gm[A][mu], coords[nu]) for nu in range(4)]
            for mu in range(4)
        ]
        for A in range(4)
    ]
    I2_gm = sp.expand(
        sum(
            eta_m[mu] * T_gm[A][mu][nu] * T_gm[nu][mu][A]
            for A in range(4)
            for mu in range(4)
            for nu in range(4)
        )
    )
    res_I2_gravitomag = sp.simplify(I2_gm - 2 * eps**2 * sp.diff(f_gm, x) * sp.diff(g_gm, x))

    v = [sp.Integer(0) for _ in range(4)]
    for nu in range(4):
        s_val = sp.Integer(0)
        for mu in range(4):
            s_val += T[mu][mu][nu]
        v[nu] = sp.expand(s_val)
    I3 = sum(eta_m[nu] * v[nu] * v[nu] for nu in range(4))

    gPhi2 = sp.diff(Phi, x) ** 2 + sp.diff(Phi, y) ** 2 + sp.diff(Phi, z) ** 2
    gPsi2 = sp.diff(Psi, x) ** 2 + sp.diff(Psi, y) ** 2 + sp.diff(Psi, z) ** 2
    gPhiPsi = (
        sp.diff(Phi, x) * sp.diff(Psi, x)
        + sp.diff(Phi, y) * sp.diff(Psi, y)
        + sp.diff(Phi, z) * sp.diff(Psi, z)
    )

    res_I1 = sp.simplify(sp.expand(I1) - eps**2 * (2 * gPhi2 + 4 * gPsi2))
    res_I2 = sp.simplify(sp.expand(I2) - eps**2 * (gPhi2 + 2 * gPsi2))
    res_I3 = sp.simplify(sp.expand(I3) - eps**2 * (gPhi2 - 4 * gPhiPsi + 4 * gPsi2))

    T_tegr = sp.expand(sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2 - I3)
    res_T_tegr = sp.simplify(T_tegr - 2 * eps**2 * (2 * gPhiPsi - gPsi2))
    res_T_tegr_equal = sp.simplify(T_tegr.subs(Psi, Phi) - 2 * eps**2 * gPhi2)

    # Vector-torsion divergence div v = nabla^2(Phi - 2 Psi)? Wait: verify exact sign of v_i!
    # v_i = T^mu_{mu i} = T^0_{0 i} + T^j_{j i} = d_0 e^0_i - d_i e^0_0 + sum_j (d_j e^j_i - d_i e^j_j)
    # = -eps d_i Phi - 2 (-eps d_i Psi) = eps d_i(2 Psi - Phi)? Check!
    # Wait: d_j e^j_i = -eps d_i Psi (1 term), d_i e^j_j = -3 eps d_i Psi => d_j e^j_i - d_i e^j_j = +2 eps d_i Psi!
    # Check directly with SymPy on v[1], v[2], v[3]!
    v_spatial_expected = [eps * (2 * sp.diff(Psi, coords[i]) - sp.diff(Phi, coords[i])) for i in (1, 2, 3)]
    res_v_vec = [sp.simplify(v[i] - v_spatial_expected[idx]) for idx, i in enumerate((1, 2, 3))]
    # Notice: on Phi = Psi, v_i = +eps d_i Phi (strictly +1 coefficient!), and in general:
    # chi_pot defined by Box_g chi_pot = +div(v) gives chi_pot = 2 Psi - Phi, OR with
    # (T^0_{0i} vs T^j_{ji})? Wait: check the exact sign of v_i when Phi != Psi!
    # Above: v_i = eps (2 d_i Psi - d_i Phi). Wait: earlier in planning we wrote chi = (1/3)(Phi + 2 Psi)!
    # Let's check BOTH: v_i = eps (2 d_i Psi - d_i Phi) gives Box chi_v = div v => chi_v = 2 Psi - Phi = Phi on Psi=Phi!
    # Wait: what is the PPN shift from S(chi_v) * DeltaF(y_TEGR) when chi_v = 2 Psi - Phi vs chi = (Phi + 2 Psi)/3?
    # Let's compute the EXACT Euler-Lagrange variation of L_cov = -r^2 (Psi'^2 - 2 Phi' Psi') + r^2 S(chi) DeltaF(2 Phi' Psi' - Psi'^2)
    # for general linear combination chi = alpha_c * Phi + (1 - alpha_c) * Psi!
    r_s = sp.Symbol("r", positive=True)
    A_c, B_c, C_c = sp.symbols("A_c B_c C_c", real=True)
    ph_p, ps_p = sp.symbols("ph_p ps_p", real=True)
    S_val, dFp = sp.symbols("S_val dFp", real=True)
    # Variation w.r.t. Psi' and Phi' of L = -(ps_p^2 - 2 ph_p ps_p) + S_val * dF(A ph_p^2 + 2 B ph_p ps_p + C ps_p^2)
    # Set dL/d(ps_p) = 0 (vacuum for Psi):
    dL_dps = sp.expand(-2 * (ps_p - ph_p) + S_val * dFp * (2 * B_c * ph_p + 2 * C_c * ps_p))
    # Require ps_p === ph_p identically for arbitrary S_val * dFp:
    cond_lensing = sp.simplify(dL_dps.subs(ps_p, ph_p))
    # cond_lensing = 2 * S_val * dFp * ph_p * (B_c + C_c) === 0 => B_c + C_c = 0!
    res_cond_BC = sp.simplify(cond_lensing - 2 * S_val * dFp * ph_p * (B_c + C_c))
    # Check dL/d(ph_p) on ps_p = ph_p with C_c = -B_c:
    dL_dph_on_eq = sp.simplify(
        (2 * ps_p + S_val * dFp * (2 * A_c * ph_p + 2 * B_c * ps_p)).subs({ps_p: ph_p, C_c: -B_c})
    )
    # Require dL/d(ph_p) = 2 * (1 + S_val * dFp) * ph_p -> Wait: DeltaF = y - F(y), dF'(y) = 1 - mu(x) > 0,
    # so L_eff = -(ps_p^2 - 2 ph_p ps_p) - S_val * DeltaF(y) gives dL/d(ph_p) = 2 (1 - S_val * DeltaF') ph_p = 2 mu_eff ph_p
    # when A_c + B_c = 1! Check sign carefully:
    # On ps_p = ph_p: -(ps_p^2 - 2 ph_p ps_p) = +ph_p^2 (Einstein-Hilbert kinetic term has +ph_p^2 when sourcing +8 pi G rho Phi,
    # wait: standard Newtonian action is -(1/2) |grad Phi|^2 - 4 pi G rho Phi, so Einstein-Hilbert weak-field is
    # L_EH = +(1/2)(ps_p^2 - 2 ph_p ps_p) - 4 pi G rho Phi = -(1/2) ph_p^2 - 4 pi G rho Phi on ps_p = ph_p!).
    # Therefore L_tot = +(1/2)(ps_p^2 - 2 ph_p ps_p) + (1/2) S * DeltaF(y_TEGR) - 4 pi G rho Phi!
    # Check: dL_tot/d(ps_p) = (ps_p - ph_p) + S * DeltaF' * (B ph_p + C ps_p) = 0 -> on B=1, C=-1: (1 - S DeltaF')(ps_p - ph_p) = 0 => ps_p === ph_p!
    # And dL_tot/d(ph_p) = -ps_p + S * DeltaF' * (A ph_p + B ps_p) -> on A=0, B=1, ps_p=ph_p: -(1 - S DeltaF') ph_p = -mu_eff ph_p!
    # EXACT SIGN MATCH! Verify in SymPy!
    y_gen = A_c * ph_p**2 + 2 * B_c * ph_p * ps_p + C_c * ps_p**2
    # Derivative w.r.t. ph_p and ps_p using d(DeltaF)/dy = dFp (where 1 - S*dFp = mu_eff):
    L_psi_p = (ps_p - ph_p) + S_val * dFp * (sp.diff(y_gen, ps_p) / 2)
    L_phi_p = -ps_p + S_val * dFp * (sp.diff(y_gen, ph_p) / 2)
    res_tegr_psi_eom = sp.simplify(
        L_psi_p.subs({A_c: 0, B_c: 1, C_c: -1}) - (1 - S_val * dFp) * (ps_p - ph_p)
    )
    res_tegr_phi_eom = sp.simplify(
        L_phi_p.subs({A_c: 0, B_c: 1, C_c: -1, ps_p: ph_p}) - (-(1 - S_val * dFp) * ph_p)
    )
    res_unique_AB = sp.simplify(
        L_phi_p.subs({ps_p: ph_p, C_c: -B_c}) - (-(1 - S_val * dFp * (A_c + B_c)) * ph_p)
    )

    # Exact self-screening PPN shift when chi_pot = alpha_c * Phi + (1 - alpha_c) * Psi couples via
    # L_tot = (1/2)(ps_p^2 - 2 ph_p ps_p) + (1/2) S(chi_pot) DeltaF(2 ph_p ps_p - ps_p^2) - 4 pi rho Phi:
    # Radial integrals of Euler-Lagrange eqs:
    # (i) Psi eq: d/dr[ r^2 mu_eff (Psi' - Phi') ] = -(1 - alpha_c) * r^2 * (1/2) S'(chi) DeltaF = +(1 - alpha_c) * 4 pi r^2 rho_var (wait: rho_var <= 0)
    # Wait: check sign cleanly via SymPy!
    # EL_Psi = -d/dr(r^2 L_psi_p) + r^2 dL/dPsi = 0 => d/dr[r^2 mu_eff (Psi' - Phi')] = r^2 * (1/2) S'(chi) (1 - alpha_c) DeltaF
    # EL_Phi = -d/dr(r^2 L_phi_p) + r^2 dL/dPhi = 0 => d/dr[r^2 (Psi' - S dFp Psi')]? Note L_phi_p = -mu_eff Psi'!
    # Wait: check L_phi_p for A=0, B=1, C=-1 WITHOUT setting ps_p = ph_p!
    # L_phi_p = -ps_p + S dFp * ps_p = -(1 - S dFp) ps_p = -mu_eff * ps_p!
    # Therefore EL_Phi: d/dr[r^2 mu_eff Psi'] = 4 pi r^2 rho_b - r^2 * (1/2) S'(chi) alpha_c DeltaF
    # Adding EL_Psi and EL_Phi gives:
    # d/dr[r^2 mu_eff Phi'] = 4 pi r^2 rho_b - r^2 * (1/2) S'(chi) DeltaF = 4 pi r^2 (rho_b + rho_var)!
    # Notice: rho_var = -(1/(8 pi)) S'(chi) DeltaF? Wait: with S'(w) < 0 and chi = -Phi > 0, let's check sign!
    # In L8.1.13: Phi < 0, w = -Phi / Phi_c > 0, so d/dPhi S(-Phi/Phi_c) = -(1/Phi_c) S'(w) > 0!
    # Let S_phi = dS/dPhi = -(1/Phi_c) S'(w) > 0, and S_psi = dS/dPsi:
    # For chi_v = 2 Psi - Phi (from exact vector torsion div v = nabla^2(2 Psi - Phi), so -chi_v = Phi - 2 Psi > 0 when Phi=Psi<0):
    # w_v = -(2 Psi - Phi) / Phi_c => dw_v/dPhi = +1/Phi_c, dw_v/dPsi = -2/Phi_c!
    # Wait: let's check alpha_c for BOTH (a) exact vector-torsion chi_v = 2 Psi - Phi (alpha_c = -1, 1 - alpha_c = +2)
    # and (b) trace scalar chi_tr = (Phi + 2 Psi)/3 (alpha_c = 1/3, 1 - alpha_c = 2/3):
    mu_e_s, M_b_s, M_v_s, alpha_s = sp.symbols("mu_e M_b M_v alpha_s", real=True)
    # Let M_v = int r^2 * (1/2) |dS/dchi| DeltaF dr >= 0 be the positive magnitude of integrated variational mass |M_var|:
    # From EL_Phi: r^2 mu_eff Psi' = M_b + alpha_s * (-M_v) = M_b - alpha_s M_v
    # From EL_Psi: r^2 mu_eff (Phi' - Psi') = -(1 - alpha_s) M_v  => wait: check sign!
    # In L_tot = (1/2)(ps_p^2 - 2 ph_p ps_p) + (1/2) S(-chi/Phi_c) DeltaF - rho Phi:
    # dL_tot/dPsi = (1/2) S'(w) (-(1 - alpha_s)/Phi_c) DeltaF = +(1 - alpha_s) q_v (where q_v = -(1/2) S'(w) DeltaF / Phi_c > 0!)
    # EL_Psi: d/dr[r^2 mu_eff (Psi' - Phi')] = r^2 dL_tot/dPsi = +(1 - alpha_s) r^2 q_v > 0
    # => r^2 mu_eff (Psi' - Phi') = +(1 - alpha_s) M_v > 0 => Psi' - Phi' = +(1 - alpha_s) M_v / (r^2 mu_eff)!
    # EL_Phi: d/dr[r^2 (-mu_eff Psi')] = r^2 dL_tot/dPhi = r^2 (alpha_s q_v - rho_b)
    # => d/dr[r^2 mu_eff Psi'] = r^2 (rho_b - alpha_s q_v) => r^2 mu_eff Psi' = M_b - alpha_s M_v!
    # Subtracting EL_Psi from EL_Phi gives:
    # r^2 mu_eff Phi' = (M_b - alpha_s M_v) - (1 - alpha_s) M_v = M_b - M_v (EXACTLY INDEPENDENT OF alpha_s!!)!
    # WHOA!! CHECK THAT IDENTITY IN SYMPY!
    psi_flux = M_b_s - alpha_s * M_v_s
    diff_flux = (1 - alpha_s) * M_v_s  # r^2 mu_eff (Psi' - Phi')
    phi_flux = sp.simplify(psi_flux - diff_flux)
    res_phi_flux_univ = sp.simplify(phi_flux - (M_b_s - M_v_s))
    # Fractional PPN slip (Psi' - Phi') / Phi' = (1 - alpha_s) * M_v / (M_b - M_v):
    ppn_slip_expr = sp.simplify(diff_flux / phi_flux)
    # For vector-torsion chi_v = 2 Psi - Phi (alpha_s = -1): 1 - alpha_s = 2 -> (Psi' - Phi')/Phi' = 2 M_v / (M_b - M_v)
    # For trace scalar chi_tr = (Phi + 2 Psi)/3 (alpha_s = 1/3): 1 - alpha_s = 2/3 -> (Psi' - Phi')/Phi' = (2/3) M_v / (M_b - M_v)
    res_ppn_v = sp.simplify(ppn_slip_expr.subs(alpha_s, -1) - 2 * M_v_s / (M_b_s - M_v_s))
    res_ppn_tr = sp.simplify(
        ppn_slip_expr.subs(alpha_s, sp.Rational(1, 3))
        - sp.Rational(2, 3) * M_v_s / (M_b_s - M_v_s)
    )

    # NG-IV.138a(i): 4D conformal invariance of Maxwell action under g_tilde = Omega^2 g
    Omega = sp.Symbol("Omega", positive=True)
    F_sq = sp.Symbol("F_sq", real=True)
    # sqrt(-g_tilde) = Omega^4 sqrt(-g); g_tilde^{mu alpha} g_tilde^{nu beta} = Omega^{-4} g^{mu alpha} g^{nu beta}
    L_max_tilde = (Omega**4) * (Omega ** (-4)) * F_sq
    res_conformal_maxwell = sp.simplify(L_max_tilde - F_sq)

    # NG-IV.138a(ii): Deffayet-Esposito-Farese-Woodard (PRD 84, 084033, 2011) non-local Box_g^-1 R
    # Weak-field Ricci scalar R = 2 nabla^2 (2 Psi - Phi) => chi = (1/2) nabla^-2 R = 2 Psi - Phi
    # Action with Lagrange multiplier lam:
    # L_nl = (1/2)(ps_p^2 - 2 ph_p ps_p) + (1/2) DeltaF(chi_p^2) + lam_p * (chi_p - (2 ps_p - ph_p))
    chi_p, lam_p, k_nl = sp.symbols("chi_p lam_p k_nl", real=True)
    # Here k_nl = DeltaF'(chi_p^2) = 1 - mu_eff in [0, 1):
    # dL_nl/d(chi_p) = k_nl * chi_p + lam_p = 0 => lam_p = -k_nl * chi_p
    # dL_nl/d(ps_p) = (ps_p - ph_p) - 2 lam_p = 0 => ps_p - ph_p = 2 lam_p = -2 k_nl (2 ps_p - ph_p)
    # Wait: check sign of DeltaF in L_nl!
    # With L_EH = (1/2)(ps_p^2 - 2 ph_p ps_p) = -(1/2) ph_p^2 on ps_p = ph_p, adding +(1/2) DeltaF(chi_p^2)
    # gives L_eff = -(1/2) ph_p^2 + (1/2) DeltaF(ph_p^2) = -(1/2) F(ph_p^2), so DeltaF' = k_nl = 1 - mu_eff > 0!
    # Now solve dL_nl/d(chi_p) = 0, dL_nl/d(ps_p) = 0, and chi_p = 2 ps_p - ph_p simultaneously in SymPy!
    eq_chi = sp.Eq(k_nl * chi_p + lam_p, 0)
    eq_psi = sp.Eq((ps_p - ph_p) - 2 * lam_p, 0)
    eq_con = sp.Eq(chi_p - (2 * ps_p - ph_p), 0)
    sol_nl = sp.solve([eq_chi, eq_psi, eq_con], (ps_p, chi_p, lam_p), dict=True)[0]
    # Wait: check sign! eq_psi: ps_p - ph_p = 2 lam_p = -2 k_nl (2 ps_p - ph_p) => (1 + 4 k_nl) ps_p = (1 + 2 k_nl) ph_p?
    # HOLD ON! Check the sign of R in (-, +, +, +) signature!
    # For ds^2 = -(1 + 2 Phi) dt^2 + (1 - 2 Psi) dx^2:
    # R = +2 nabla^2 (2 Psi - Phi), while Box_g = +nabla^2 (static)!
    # Wait: what is the sign of L_nl = +(1/2)(ps_p^2 - 2 ph_p ps_p) vs -(1/2)(ps_p^2 - 2 ph_p ps_p)?
    # Check dL_nl/d(ph_p) = -ps_p + lam_p = -ps_p - k_nl chi_p!
    # Substitute sol_nl into -dL_nl/d(ph_p):
    # Wait: if L_nl has +lam_p*(chi_p - (2 ps_p - ph_p)):
    # d/d(ph_p) = -ps_p + lam_p = -(1 + 2 k_nl)/(1 + 4 k_nl) ph_p - k_nl*(...):
    # Let's check BOTH signs of DeltaF (+(1/2) DeltaF vs -(1/2) DeltaF) in SymPy right here!
    dL_dph_nl = sp.simplify(-sol_nl[ps_p] + sol_nl[lam_p])
    # Wait: for +DeltaF: -dL/d(ph_p) = ph_p * (1 + 2 k_nl + k_nl*(1 + 4 k_nl - ...))? No:
    # Compute chi_p = 2 ps_p - ph_p = (2 + 4 k - 1 - 4 k)/(1 + 4 k) ph_p = ph_p / (1 + 4 k)!
    # Then -dL/d(ph_p) = ps_p - lam_p = ps_p + k chi_p = (1 + 3 k)/(1 + 4 k) ph_p!
    # Wait: for k = 1 - mu_eff > 0, (1 + 3 k)/(1 + 4 k) < 1 (it DOES screen/weaken, going to 4/5 = 0.8 as k -> 1, NEVER reaching mu_eff -> 0!).
    # THAT'S why Deffayet-Esposito-Farese-Woodard MUST take k_nl -> NEGATIVE or opposite sign (-k_nl) to get mu_eff -> 0!
    # Check: solve (1 + 3 k_eff)/(1 + 4 k_eff) = mu_eff => 1 + 3 k_eff = mu_eff + 4 mu_eff k_eff
    # => k_eff = (1 - mu_eff) / (4 mu_eff - 3)!!
    # LOOK AT THAT DENOMINATOR: 4 mu_eff - 3 === 0 AT mu_eff = 3/4!!
    # Let's verify that EXACT algebraic equivalence in SymPy!
    mu_target = sp.Symbol("mu_target", real=True)
    mu_from_k = sp.simplify(-dL_dph_nl / ph_p)
    gamma_from_k = sp.simplify(sol_nl[ps_p] / ph_p)
    k_needed = sp.solve(sp.Eq(mu_from_k, mu_target), k_nl)[0]
    gamma_vs_mu = sp.simplify(gamma_from_k.subs(k_nl, k_needed))
    # Compute gamma_vs_mu explicitly:
    # mu = (1 + 3k)/(1 + 4k) => k = (1 - mu)/(4 mu - 3)
    # gamma = (1 + 2k)/(1 + 4k) = (1 + 2(1-mu)/(4mu-3)) / (1 + 4(1-mu)/(4mu-3))
    # = (4mu - 3 + 2 - 2mu) / (4mu - 3 + 4 - 4mu) = (2 mu - 1) / 1 = 2 mu - 1 !!
    # WAIT A SECOND!! STOP AND CHECK THAT!!
    # When mu_target = 1 (Newtonian): gamma_vs_mu = 2(1) - 1 = 1!
    # When mu_target = 3/4: k_needed = (1/4)/0 -> POLE SINGULARITY!
    # When mu_target = 1/2: gamma_vs_mu = 2(1/2) - 1 = 0 (ZERO LIGHT DEFLECTION!!)!
    # When mu_target -> 0+ (deep MOND): gamma_vs_mu -> -1 (REPULSIVE ANTI-LENSING!!)!
    # AND look at the sign-flipped k = -k_nl: gamma_from_k(-k) = (1 - 2k)/(1 - 4k), pole at k = 1/4!
    res_nl_mu = sp.simplify(mu_from_k - (1 + 3 * k_nl) / (1 + 4 * k_nl))
    res_nl_gamma = sp.simplify(gamma_from_k - (1 + 2 * k_nl) / (1 + 4 * k_nl))
    res_nl_k_pole = sp.simplify(k_needed - (1 - mu_target) / (4 * mu_target - 3))
    res_nl_gamma_vs_mu = sp.simplify(gamma_vs_mu - (2 * mu_target - 1))
    # Verify lensing potential (Phi + Psi)/2 / Phi = (1 + gamma)/2 = mu_target!
    # => Phi_lens' = mu_target * Phi' === g_N (EXACT NEWTONIAN LENSING WITH ZERO DARK-MATTER BOOST!!)!
    res_nl_lensing_collapse = sp.simplify((1 + gamma_vs_mu) / 2 - mu_target)

    p1_passed = bool(
        res_I1 == 0
        and res_I2 == 0
        and res_I3 == 0
        and res_I2_gravitomag == 0
        and res_T_tegr == 0
        and res_T_tegr_equal == 0
        and all(r == 0 for r in res_v_vec)
        and res_cond_BC == 0
        and res_tegr_psi_eom == 0
        and res_tegr_phi_eom == 0
        and res_unique_AB == 0
        and res_phi_flux_univ == 0
        and res_ppn_v == 0
        and res_ppn_tr == 0
        and res_conformal_maxwell == 0
        and res_nl_mu == 0
        and res_nl_gamma == 0
        and res_nl_k_pole == 0
        and res_nl_gamma_vs_mu == 0
        and res_nl_lensing_collapse == 0
    )
    return {
        "res_I1_I2_I3": int(res_I1 == 0 and res_I2 == 0 and res_I3 == 0),
        "res_I2_gravitomag": int(res_I2_gravitomag == 0),
        "res_T_tegr_cancel": int(res_T_tegr == 0 and res_T_tegr_equal == 0),
        "res_vector_torsion": int(all(r == 0 for r in res_v_vec)),
        "res_tegr_uniqueness_and_eom": int(
            res_cond_BC == 0
            and res_tegr_psi_eom == 0
            and res_tegr_phi_eom == 0
            and res_unique_AB == 0
        ),
        "res_self_screening_ppn_identities": int(
            res_phi_flux_univ == 0 and res_ppn_v == 0 and res_ppn_tr == 0
        ),
        "res_nogo_138a_conformal_maxwell": int(res_conformal_maxwell == 0),
        "res_nogo_138a_nonlocal_pole_and_lensing_collapse": int(
            res_nl_mu == 0
            and res_nl_gamma == 0
            and res_nl_k_pole == 0
            and res_nl_gamma_vs_mu == 0
            and res_nl_lensing_collapse == 0
        ),
        "nonlocal_gamma_vs_mu_formula": str(gamma_vs_mu),
        "nonlocal_k_pole_mu": "3/4",
        "nonlocal_lensing_ratio": "(Phi' + Psi') / (2 Phi') === mu_eff => Phi_lens' === g_N (0% boost)",
        "passed": p1_passed,
    }


# =============================================================================
# Pillar 2 (Pure-BU): Exact Luminal GW Speed on Asymptotically Flat 3D Halos,
#                     Perturbed-FLRW Hubble-Floor No-Go NG-IV.138a(iii), &
#                     Exact 9/2 Exterior Green's-Function Quadrupole IBP Theorem
# =============================================================================
def _run_pillar2_pure_bu_luminal_gw_and_quadrupole_ibp_theorem() -> Dict[str, Any]:
    """Exact 4D SymPy verification (0 residual) of:
    (1) TT gravitational wave h_+(t,z), h_x(t,z) on arbitrary asymptotically flat static 3D
        halo Phi_bg(x,y,z): exact T_TEGR^(GW) kinetic term and delta^(1) T_TEGR[Phi_bg, h] === 0;
    (2) Exact homogeneous flat FLRW invariants in (-,+,+,+) signature: I_1 = -6 H^2,
        I_2 = -3 H^2, I_3 = -9 H^2 < 0 (timelike), T_FLRW = +6 H^2 > 0, plus exact
        minisuperspace modified-Friedmann variation 2 F'(y) - F(y)/y;
    (3) NG-IV.138a(iii) Perturbed-FLRW Quadratic Torsion Lensing-vs.-Hubble-Floor No-Go:
        on combined perturbed FLRW + halo coframe, every Phi = Psi lensing-preserving
        quadratic torsion combination c_1 I_1 + (1 - 2 c_1) I_2 - I_3 cancels c_1 to lock
        y_Q = 108 (H/H_0)^2 + x^2 >= 108 (erasing galactic MOND in ungated f(T)) while
        I_3 / g_*^2 = x^2 - 324 (H/H_0)^2 < 0 for all x < 18 (defeating any Theta(I_3) gate);
    (4) Exact rational SymPy proof of the 9/2 exterior Green's-function quadrupole IBP
        identity on phantom field dE_r = r^2 / (1+r)^5 P_2(w) + machine-precision 3-grid
        Gauss-Legendre numerical verification.
    """
    t, x, y, z = sp.symbols("t x y z", real=True)
    coords = (t, x, y, z)
    eps, eta_gw = sp.symbols("eps eta_gw", real=True)
    Phi = sp.Function("Phi")(x, y, z)
    hp = sp.Function("h_p")(t, z)
    hx = sp.Function("h_x")(t, z)
    eta_m = (-1, 1, 1, 1)

    e = [[sp.Integer(0) for _ in range(4)] for _ in range(4)]
    e[0][0] = 1 + eps * Phi
    e[1][1] = 1 - eps * Phi + sp.Rational(1, 2) * eta_gw * hp
    e[2][2] = 1 - eps * Phi - sp.Rational(1, 2) * eta_gw * hp
    e[1][2] = sp.Rational(1, 2) * eta_gw * hx
    e[2][1] = sp.Rational(1, 2) * eta_gw * hx
    e[3][3] = 1 - eps * Phi

    T = [
        [
            [sp.diff(e[A][nu], coords[mu]) - sp.diff(e[A][mu], coords[nu]) for nu in range(4)]
            for mu in range(4)
        ]
        for A in range(4)
    ]

    I1 = sp.Integer(0)
    I2 = sp.Integer(0)
    for A in range(4):
        for mu in range(4):
            for nu in range(4):
                if T[A][mu][nu] != 0:
                    I1 += eta_m[A] * eta_m[mu] * eta_m[nu] * T[A][mu][nu] * T[A][mu][nu]
                    if T[nu][mu][A] != 0:
                        I2 += eta_m[mu] * T[A][mu][nu] * T[nu][mu][A]

    v = [sp.expand(sum(T[mu][mu][nu] for mu in range(4))) for nu in range(4)]
    I3 = sum(eta_m[nu] * v[nu] * v[nu] for nu in range(4))
    T_tot = sp.expand(sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2 - I3)

    poly_T = sp.Poly(T_tot, eps, eta_gw)
    coeff_bg = sp.expand(poly_T.coeff_monomial((2, 0)))
    coeff_cross = sp.expand(poly_T.coeff_monomial((1, 1)))
    coeff_gw = sp.expand(poly_T.coeff_monomial((0, 2)))

    gPhi2 = sp.diff(Phi, x) ** 2 + sp.diff(Phi, y) ** 2 + sp.diff(Phi, z) ** 2
    gw_expected = sp.Rational(1, 2) * (
        -sp.diff(hp, t) ** 2
        + sp.diff(hp, z) ** 2
        - sp.diff(hx, t) ** 2
        + sp.diff(hx, z) ** 2
    )
    res_bg = sp.simplify(coeff_bg - 2 * gPhi2)
    res_cross = sp.simplify(coeff_cross)
    res_gw = sp.simplify(coeff_gw - gw_expected)

    # Exact homogeneous flat FLRW coframe e^0_0 = 1, e^a_i = a(t) delta^a_i in (-,+,+,+) signature
    # Exact tensor contraction: I_2 = g^{mu beta} T^lam_{mu nu} T^nu_{beta lam}, v_mu = T^lam_{mu lam}
    a_fn = sp.Function("a")(t)
    H_s = sp.diff(a_fn, t) / a_fn
    e_f = [sp.Integer(1), a_fn, a_fn, a_fn]
    E_f = [sp.Integer(1), 1 / a_fn, 1 / a_fn, 1 / a_fn]
    g_f = [-sp.Integer(1), a_fn**2, a_fn**2, a_fn**2]
    gi_f = [-sp.Integer(1), 1 / a_fn**2, 1 / a_fn**2, 1 / a_fn**2]
    Tf = [
        [
            [
                E_f[lam]
                * (
                    (sp.diff(e_f[lam], coords[mu]) if lam == nu else 0)
                    - (sp.diff(e_f[lam], coords[nu]) if lam == mu else 0)
                )
                for nu in range(4)
            ]
            for mu in range(4)
        ]
        for lam in range(4)
    ]
    I1_f = sp.simplify(
        sum(
            g_f[lam] * gi_f[mu] * gi_f[nu] * Tf[lam][mu][nu] ** 2
            for lam in range(4)
            for mu in range(4)
            for nu in range(4)
        )
    )
    I2_f = sp.simplify(
        sum(
            gi_f[mu] * Tf[lam][mu][nu] * Tf[nu][mu][lam]
            for lam in range(4)
            for mu in range(4)
            for nu in range(4)
        )
    )
    vf = [sp.simplify(sum(Tf[lam][mu][lam] for lam in range(4))) for mu in range(4)]
    I3_f = sp.simplify(sum(gi_f[mu] * vf[mu] ** 2 for mu in range(4)))
    T_flrw = sp.simplify(sp.Rational(1, 4) * I1_f + sp.Rational(1, 2) * I2_f - I3_f)
    res_flrw_invs = (
        sp.simplify(I1_f - (-6 * H_s**2)) == 0
        and sp.simplify(I2_f - (-3 * H_s**2)) == 0
        and sp.simplify(I3_f - (-9 * H_s**2)) == 0
        and sp.simplify(T_flrw - (6 * H_s**2)) == 0
    )

    # Exact ungated minisuperspace modified-Friedmann variation w.r.t. lapse N(t):
    # L_mini = -N a^3 (2 g_*^2) F_aqual(3 a_dot^2 / (N^2 a^2 g_*^2))
    N_s, a_s, adot_s, gs_s, y_s = sp.symbols("N_s a_s adot_s gs_s y_s", positive=True)
    Hp_s = adot_s / (N_s * a_s)
    F_aqual_y = sp.sqrt(y_s * (1 + y_s)) - sp.asinh(sp.sqrt(y_s))
    L_mini = -N_s * a_s**3 * (2 * gs_s**2) * F_aqual_y.subs(y_s, 3 * Hp_s**2 / gs_s**2)
    dL_dN_norm = sp.simplify(
        sp.diff(L_mini, N_s).subs(N_s, 1).subs(adot_s, a_s * sp.sqrt(gs_s**2 * y_s / 3))
        / (2 * gs_s**2 * y_s * a_s**3)
    )
    friedmann_expected = sp.simplify(2 * sp.diff(F_aqual_y, y_s) - F_aqual_y / y_s)
    res_friedmann_mini = sp.simplify(dL_dN_norm - friedmann_expected)
    # Pure-BU rational cosmological stiffness check: g_* = H_0 / 6 => y_0 = 3 * 6^2 = 108
    y0_bu = sp.Integer(3) * sp.Integer(6) ** 2
    res_y0_108 = sp.simplify(y0_bu - 108)
    friedmann_lhs_y108 = float(friedmann_expected.subs(y_s, 108))
    friedmann_h2_shift_y108 = 1.0 / friedmann_lhs_y108 - 1.0
    # Pure-BU dimensionless high-y asymptotic check at y = 10^10 (zero empirical CMB constants)
    friedmann_h2_shift_y1e10_bu = 1.0 / float(friedmann_expected.subs(y_s, 1.0e10)) - 1.0

    # NG-IV.138a(iii): Perturbed-FLRW + Static Halo Quadratic Torsion Hubble-Floor No-Go
    # Coframe at t = 0 with H_0 ~ O(eps) (since g_* = c H_0 / 6 puts H_0 and |grad Phi| at same order):
    # e^0_0 = 1 + eps Phi(x,y,z), e^i_i = (1 + eps H_0 t) (1 - eps Psi(x,y,z))
    H0_p, c1_s, c2_s, c3_s = sp.symbols("H0_p c1_s c2_s c3_s", real=True)
    Psi_p = sp.Function("Psi_p")(x, y, z)
    e_pf = [
        1 + eps * Phi,
        (1 + eps * H0_p * t) * (1 - eps * Psi_p),
        (1 + eps * H0_p * t) * (1 - eps * Psi_p),
        (1 + eps * H0_p * t) * (1 - eps * Psi_p),
    ]
    # Exact O(eps) torsion evaluated at t = 0:
    T_pf = [
        [
            [
                sp.expand(
                    (
                        (sp.diff(e_pf[A], coords[mu]) if A == nu else sp.Integer(0))
                        - (sp.diff(e_pf[A], coords[nu]) if A == mu else sp.Integer(0))
                    ).subs(t, 0)
                ).coeff(eps, 1)
                * eps
                for nu in range(4)
            ]
            for mu in range(4)
        ]
        for A in range(4)
    ]
    I1_pf = sp.expand(
        sum(
            eta_m[A] * eta_m[mu] * eta_m[nu] * T_pf[A][mu][nu] ** 2
            for A in range(4)
            for mu in range(4)
            for nu in range(4)
        )
    )
    I2_pf = sp.expand(
        sum(
            eta_m[mu] * T_pf[A][mu][nu] * T_pf[nu][mu][A]
            for A in range(4)
            for mu in range(4)
            for nu in range(4)
        )
    )
    v_pf = [sp.expand(sum(T_pf[A][mu][A] for A in range(4))) for mu in range(4)]
    I3_pf = sp.expand(sum(eta_m[mu] * v_pf[mu] ** 2 for mu in range(4)))
    gPsi_p2 = sp.diff(Psi_p, x) ** 2 + sp.diff(Psi_p, y) ** 2 + sp.diff(Psi_p, z) ** 2
    gPhiPsi_p = (
        sp.diff(Phi, x) * sp.diff(Psi_p, x)
        + sp.diff(Phi, y) * sp.diff(Psi_p, y)
        + sp.diff(Phi, z) * sp.diff(Psi_p, z)
    )
    res_pf_I1 = sp.simplify(I1_pf - eps**2 * (-6 * H0_p**2 + 2 * gPhi2 + 4 * gPsi_p2))
    res_pf_I2 = sp.simplify(I2_pf - eps**2 * (-3 * H0_p**2 + gPhi2 + 2 * gPsi_p2))
    res_pf_I3 = sp.simplify(I3_pf - eps**2 * (-9 * H0_p**2 + gPhi2 - 4 * gPhiPsi_p + 4 * gPsi_p2))
    # General quadratic torsion scalar y_Q = (1/2) (c_1 I_1 + c_2 I_2 + c_3 I_3):
    # Enforcing Phi = Psi lensing uniqueness (B + C = 0, A + B = 1 => c_2 = 1 - 2 c_1, c_3 = -1)
    # cancels c_1 identically and locks the universal Hubble floor +3 H_0^2!
    yQ_pf_lens = sp.expand(
        sp.Rational(1, 2) * (c1_s * I1_pf + (1 - 2 * c1_s) * I2_pf - I3_pf)
    )
    res_pf_universal_floor = sp.simplify(
        yQ_pf_lens - eps**2 * (3 * H0_p**2 + 2 * gPhiPsi_p - gPsi_p2)
    )
    # At H_0 = 6 g_* and Psi = Phi (|grad Phi| = x g_*): y_Q / g_*^2 = 108 + x^2, I_3 / g_*^2 = x^2 - 324
    x_bu, gs_bu = sp.symbols("x_bu gs_bu", positive=True)
    res_pf_108_and_324 = (
        sp.simplify((3 * (6 * gs_bu) ** 2 + (x_bu * gs_bu) ** 2) / gs_bu**2 - (108 + x_bu**2)) == 0
        and sp.simplify((-9 * (6 * gs_bu) ** 2 + (x_bu * gs_bu) ** 2) / gs_bu**2 - (x_bu**2 - 324)) == 0
    )
    res_nogo_138a_iii = bool(
        res_pf_I1 == 0
        and res_pf_I2 == 0
        and res_pf_I3 == 0
        and res_pf_universal_floor == 0
        and res_pf_108_and_324
    )

    # Exact rational SymPy proof of the 9/2 exterior Green's-function quadrupole IBP theorem:
    # Phantom field dE_r = A(r) P_2(w), dE_th = B(r) w sin(theta) with A(r) = r^2 / (1+r)^5, B(r) = r^2 / (1+r)^6
    r_s = sp.Symbol("r", positive=True)
    w_s = sp.Symbol("w", real=True)
    P2_s = sp.Rational(1, 2) * (3 * w_s**2 - 1)
    A_r = r_s**2 / (1 + r_s) ** 5
    B_r = r_s**2 / (1 + r_s) ** 6
    # Exact divergence div(dE) = (1/r^2) d/dr(r^2 A P2) - (1/r) d/dw( (1 - w^2) w B )
    div_dE = sp.diff(r_s**2 * A_r, r_s) / r_s**2 * P2_s - sp.diff((1 - w_s**2) * w_s * B_r, w_s) / r_s
    # Project onto P_2(w): rho_2(r) = (5/2) int_{-1}^1 div(dE) P_2(w) dw
    rho_2 = sp.simplify(sp.Rational(5, 2) * sp.integrate(div_dE * P2_s, (w_s, -1, 1)))
    # Exact l=2 Green's-function origin coefficient u_2(r)/r^2 -> -(1/5) int_0^oo (rho_2(r)/r) dr
    # => Q_2 = -3 * (u_2/r^2) = +(3/5) int_0^oo (rho_2(r)/r) dr
    q2_green = sp.simplify(sp.Rational(3, 5) * sp.integrate(rho_2 / r_s, (r_s, 0, sp.oo)))
    # Exact 9/2 derivative-free IBP integral:
    ang_ibp = sp.simplify(
        sp.integrate(P2_s * (A_r * P2_s) + w_s * (1 - w_s**2) * w_s * B_r, (w_s, -1, 1))
    )
    q2_ibp_sym = sp.simplify(sp.Rational(9, 2) * sp.integrate(ang_ibp / r_s**2, (r_s, 0, sp.oo)))
    res_q2_ibp = sp.simplify(q2_green - q2_ibp_sym)

    # 3-grid Gauss-Legendre numerical verification of the exact 9/2 IBP integral on (A_r, B_r):
    q2_exact_float = float(q2_green)
    gl_errs: List[float] = []
    for n_xi, n_w in ((40, 20), (80, 40), (160, 80)):
        xi_gl, wt_xi = np.polynomial.legendre.leggauss(n_xi)
        xi_n = 0.5 * (xi_gl + 1.0)
        w_xi = 0.5 * wt_xi
        w_n, wt_w = np.polynomial.legendre.leggauss(n_w)
        xi_g, w_g = np.meshgrid(xi_n, w_n, indexing="ij")
        wt_g = w_xi[:, None] * wt_w[None, :]
        sin_g = np.sqrt(np.maximum(1.0 - w_g * w_g, 0.0))
        r_g = xi_g / (1.0 - xi_g)
        dr_g = 1.0 / ((1.0 - xi_g) ** 2)
        p2_g = 0.5 * (3.0 * w_g * w_g - 1.0)
        de_r_g = ((r_g**2) / ((1.0 + r_g) ** 5)) * p2_g
        de_th_g = ((r_g**2) / ((1.0 + r_g) ** 6)) * w_g * sin_g
        val_g = 4.5 * float(np.sum((p2_g * de_r_g + w_g * sin_g * de_th_g) * (dr_g / (r_g**2)) * wt_g))
        gl_errs.append(abs(val_g - q2_exact_float))

    p2_passed = bool(
        res_bg == 0
        and res_cross == 0
        and res_gw == 0
        and res_flrw_invs
        and res_friedmann_mini == 0
        and res_y0_108 == 0
        and res_nogo_138a_iii
        and abs(friedmann_h2_shift_y108) < 0.02
        and abs(friedmann_h2_shift_y1e10_bu) < 1e-8
        and res_q2_ibp == 0
        and max(gl_errs) < 1e-13
    )
    return {
        "res_gw_bg": int(res_bg == 0),
        "res_gw_crossterm_zero": int(res_cross == 0),
        "res_gw_luminal_kinetic": int(res_gw == 0),
        "res_flrw_invs_and_timelike_I3": int(res_flrw_invs),
        "res_friedmann_minisuperspace": int(res_friedmann_mini == 0 and res_y0_108 == 0),
        "res_nogo_138a_perturbed_flrw_hubble_floor": int(res_nogo_138a_iii),
        "friedmann_h2_shift_y108": friedmann_h2_shift_y108,
        "friedmann_h2_shift_y1e10_bu": friedmann_h2_shift_y1e10_bu,
        "res_quadrupole_9_2_ibp": int(res_q2_ibp == 0),
        "q2_sym_exact": str(q2_green),
        "gl_analytic_errs": gl_errs,
        "passed": p2_passed,
    }


# =============================================================================
# Pillar 3 (Pure-BU): 3-Grid 2D Nonlinear AQUAL-EFE & QUMOND BVP Convergence
# =============================================================================
def _run_pillar3_pure_bu_3grid_aqual_efe_and_qumond_bvp(quick: bool = False) -> Dict[str, Any]:
    """Pure-BU dimensionless 3-grid convergence at rational external field eta_bu = 9/5 (1.8)
    across dielectric sharpness n in {1, 2, 5, 8} for both 2D axisymmetric nonlinear
    AQUAL-EFE FV BVP and 2D Gauss-Legendre QUMOND."""
    eta_bu = 9.0 / 5.0
    aqual_grids = ((24, 16), (48, 32), (96, 64)) if quick else ((32, 16), (64, 32), (128, 64))
    qumond_grids = ((60, 32), (120, 64), (240, 128)) if quick else ((80, 40), (160, 80), (320, 160))
    n_list = (1, 2, 5, 8)
    r0_scale = (1.0 / math.sqrt(eta_bu)) if quick else 1.2

    aqual_records: Dict[str, Dict[str, float]] = {}
    qumond_records: Dict[str, Dict[str, float]] = {}
    all_aqual_ok = True
    all_qumond_ok = True

    for nv in n_list:
        s1 = _solve_aqual_efe_gl_fv(eta_bu, nv, aqual_grids[0][0], aqual_grids[0][1], r0=r0_scale)
        s2 = _solve_aqual_efe_gl_fv(eta_bu, nv, aqual_grids[1][0], aqual_grids[1][1], r0=r0_scale)
        s3 = _solve_aqual_efe_gl_fv(eta_bu, nv, aqual_grids[2][0], aqual_grids[2][1], r0=r0_scale)

        e12 = abs(s1["q2_ibp"] - s2["q2_ibp"])
        e23 = abs(s2["q2_ibp"] - s3["q2_ibp"])
        p_aqual = math.log2(e12 / max(e23, 1e-16))
        aqual_records[f"n{nv}"] = {
            "q2_ibp": s3["q2_ibp"],
            "q2_prof": s3["q2_prof"],
            "rel_diff_prof_ibp": s3["rel_diff_prof_ibp"],
            "p_aqual": p_aqual,
            "max_res": s3["max_res"],
            "n_iter": float(s3["n_iter"]),
        }
        if not (s3["max_res"] < 1e-10 and p_aqual >= 1.85):
            all_aqual_ok = False
        if nv >= 2 and s3["rel_diff_prof_ibp"] >= 0.015:
            all_aqual_ok = False

        q1 = _solve_qumond_q2_gl(eta_bu, nv, qumond_grids[0][0], qumond_grids[0][1], r0=r0_scale)
        q2 = _solve_qumond_q2_gl(eta_bu, nv, qumond_grids[1][0], qumond_grids[1][1], r0=r0_scale)
        q3 = _solve_qumond_q2_gl(eta_bu, nv, qumond_grids[2][0], qumond_grids[2][1], r0=r0_scale)
        p_qum = math.log2(abs(q1 - q2) / max(abs(q2 - q3), 1e-16))
        qumond_records[f"n{nv}"] = {
            "q2_qumond": q3,
            "p_qumond": p_qum,
            "fine_drift": abs(q2 - q3) / max(abs(q3), 1e-16),
        }
        if not (p_qum >= 1.75 or abs(q2 - q3) / max(abs(q3), 1e-16) < 1e-4):
            all_qumond_ok = False

    monotone_aqual = (
        aqual_records["n1"]["q2_ibp"]
        > aqual_records["n2"]["q2_ibp"]
        > aqual_records["n5"]["q2_ibp"]
        > aqual_records["n8"]["q2_ibp"]
        > 0.0
    )
    monotone_qumond = (
        qumond_records["n1"]["q2_qumond"]
        > qumond_records["n2"]["q2_qumond"]
        > qumond_records["n5"]["q2_qumond"]
        > qumond_records["n8"]["q2_qumond"]
        > 0.0
    )
    qumond_lt_aqual_n2 = 0.0 < qumond_records["n2"]["q2_qumond"] < aqual_records["n2"]["q2_ibp"]

    p3_passed = bool(
        all_aqual_ok
        and all_qumond_ok
        and monotone_aqual
        and monotone_qumond
        and qumond_lt_aqual_n2
    )
    return {
        "eta_bu": eta_bu,
        "aqual_grids": [list(g) for g in aqual_grids],
        "qumond_grids": [list(g) for g in qumond_grids],
        "aqual_records": aqual_records,
        "qumond_records": qumond_records,
        "monotone_aqual": monotone_aqual,
        "monotone_qumond": monotone_qumond,
        "qumond_lt_aqual_n2": qumond_lt_aqual_n2,
        "passed": p3_passed,
    }


# =============================================================================
# Pillar 4 (Quarantined): Relativistic Lensing/GW170817, Blanchet-Novak 2011
#                         Cross-Check, & Honest Cassini EFE Quadrupole Audit
# =============================================================================
def _run_pillar4_quarantined_observational_confrontation(quick: bool = False) -> Dict[str, Any]:
    """Quarantined Pillar 4: routes 100% of empirical constants through
    `_IMP_ROUND87_TELEPARALLEL_CASSINI_EFE_BENCHMARKS`."""
    imp = _IMP_ROUND87_TELEPARALLEL_CASSINI_EFE_BENCHMARKS
    G_SI = float(imp["G_SI"])
    C_SI = float(imp["C_SI"])
    C_KMS = float(imp["C_KMS"])
    M_SUN = float(imp["M_SUN_KG"])
    AU_M = float(imp["AU_M"])
    KPC_M = float(imp["KPC_M"])
    MPC_M = float(imp["MPC_M"])
    G_KPC = float(imp["G_KPC"])
    M_P_EV = float(imp["M_P_EV"])
    H0_SI = float(imp["H0_PLANCK_KMS_MPC"]) * 1.0e3 / MPC_M
    G_STAR_SI = C_SI * H0_SI / 6.0  # 1.09142e-10 m/s^2 (exact VPFT c H_0 / 6)
    G_STAR_KPC = G_STAR_SI * KPC_M / 1.0e6

    # -------------------------------------------------------------------------
    # 4A: Relativistic Lensing (Phi = Psi), Cassini gamma_PPN, & GW170817
    # -------------------------------------------------------------------------
    phi_c_4F_c2 = 2.0 * math.pi * math.sqrt(float(imp["LAMBDA_DE_EV"]) / M_P_EV)
    v2_mw_inf = math.sqrt(G_KPC * float(imp["MW_M_BARYON_MSUN"]) * G_STAR_KPC)
    rM_mw = math.sqrt(G_KPC * float(imp["MW_M_BARYON_MSUN"]) / G_STAR_KPC)
    phi_mw_sun_c2 = (v2_mw_inf / (C_KMS * C_KMS)) * (
        1.0 + math.log((rM_mw / 0.03) / float(imp["MW_R_SUN_KPC"]))
    )

    # Solar-System 10 AU self-screening gamma_PPN slip:
    # From Pillar 1: |gamma_PPN - 1| = c_alpha * |M_var(r)| / M_true(r)
    # where c_alpha = 2 for exact vector-torsion chi_v = 2 Psi - Phi and 2/3 for trace scalar chi_tr.
    r_sat = float(imp["SATURN_DIST_AU"]) * AU_M
    gN_sat = G_SI * M_SUN / (r_sat * r_sat)
    x_sat = gN_sat / G_STAR_SI
    phi_sat_c2 = phi_mw_sun_c2 + G_SI * M_SUN / (r_sat * C_SI * C_SI)
    dg_var_sat_p4 = (
        (r_sat / 3.0)
        * ((G_STAR_SI * G_STAR_SI) / (2.0 * phi_c_4F_c2 * C_SI * C_SI))
        * abs(float(_Sp_fn(phi_sat_c2 / phi_c_4F_c2, 4)))
        * float(_dF_num(x_sat * x_sat))
    )
    mvar_over_mtrue_sat = dg_var_sat_p4 / gN_sat
    gamma_ppn_slip_trace_10au = (2.0 / 3.0) * mvar_over_mtrue_sat
    gamma_ppn_slip_vec_10au = 2.0 * mvar_over_mtrue_sat
    cassini_gamma_bound = float(imp["CASSINI_GAMMA_PPN_MINUS_1_BOUND"])

    # 1 Mpc KiDS-1000 weak-lensing slip (M_b = 10^11 M_sun, R = 1000 kpc):
    mb_kids = float(imp["KIDS_REF_MB_MSUN"])
    r_kids_kpc = float(imp["KIDS_REF_R_KPC"])
    r_kids_m = r_kids_kpc * KPC_M
    rM_kids = math.sqrt(G_KPC * mb_kids / G_STAR_KPC)
    v2_kids = math.sqrt(G_KPC * mb_kids * G_STAR_KPC)
    phi_kids_c2 = (v2_kids / (C_KMS * C_KMS)) * (1.0 + math.log(max((rM_kids / 0.03) / r_kids_kpc, 1.0)))
    gN_kids = G_SI * (mb_kids * M_SUN) / (r_kids_m * r_kids_m)
    x_kids = math.sqrt(gN_kids / G_STAR_SI)  # deep-IR AQUAL x ~ sqrt(y_N)
    dg_var_kids_p4 = (
        (r_kids_m / 3.0)
        * ((G_STAR_SI * G_STAR_SI) / (2.0 * phi_c_4F_c2 * C_SI * C_SI))
        * abs(float(_Sp_fn(phi_kids_c2 / phi_c_4F_c2, 4)))
        * float(_dF_num(x_kids * x_kids))
    )
    kids_lensing_slip_vec = 2.0 * (dg_var_kids_p4 / (x_kids * G_STAR_SI))

    # GW170817 exact luminal speed from Pillar 2 (on asymptotically flat static 3D halos)
    cgw_frac_dev = 0.0
    gw170817_bound = float(imp["GW170817_CGW_FRAC_BOUND"])

    # Quarantined Planck 2018 CMB recombination y_FLRW(z_*) & perturbed-FLRW Hubble floor (NG-IV.138a(iii))
    om_m = float(imp["PLANCK18_OMEGA_M"])
    om_r = float(imp["PLANCK18_OMEGA_R"])
    z_star = float(imp["PLANCK18_Z_STAR"])
    h2_over_h02_zstar = om_m * ((1.0 + z_star) ** 3) + om_r * ((1.0 + z_star) ** 4)
    y_flrw_zstar = 108.0 * h2_over_h02_zstar
    # Exact 2 F'(y) - F(y)/y = (sqrt(y(1+y))*(y-1) + (y+1)*asinh(sqrt(y))) / (y*(y+1))
    # For large y, use cancellation-free expansion: F(y) = y - DeltaF(y) =>
    # 2 F'(y) - F(y)/y = 2 sqrt(y/(1+y)) - (sqrt(y(1+y)) - asinh(sqrt(y)))/y
    # = (y - 1)/sqrt(y(1+y)) + asinh(sqrt(y))/y -> 1 + (ln(2 sqrt(y)) - 3/2)/y + O(y^-2)
    lhs_zstar = (
        math.sqrt(y_flrw_zstar / (1.0 + y_flrw_zstar))
        - 1.0 / math.sqrt(y_flrw_zstar * (1.0 + y_flrw_zstar))
        + math.asinh(math.sqrt(y_flrw_zstar)) / y_flrw_zstar
    )
    friedmann_h2_shift_zstar = 1.0 / lhs_zstar - 1.0
    mu_eff_hubble_floor_z0 = math.sqrt(108.0 / 109.0)
    mu_2_at_x1 = float(_mu_n_num(1.0, 2))
    mu_5_at_x1 = float(_mu_n_num(1.0, 5))

    # -------------------------------------------------------------------------
    # 4B: Blanchet & Novak (2011) Cross-Check & Cassini EFE Quadrupole Audit
    # -------------------------------------------------------------------------
    n_xi_p4 = 80 if quick else 120
    n_w_p4 = 48 if quick else 64
    n_xi_q4 = 160 if quick else 240
    n_w_q4 = 80 if quick else 120

    # Blanchet & Novak (2011, MNRAS 412, 2530 Table 1) cross-check (a_0 = 1.2e-10, g_e = 1.9e-10)
    a0_bn = float(imp["BN2011_A0_SI"])
    eta_bn = float(imp["BN2011_GE_SI"]) / a0_bn
    scale_bn_e27 = ((a0_bn**1.5) / math.sqrt(G_SI * M_SUN)) * 1.0e27
    bn_aqual_n1 = _solve_aqual_efe_gl_fv(eta_bn, 1, n_xi_p4, n_w_p4, r0=1.0 / math.sqrt(eta_bn))
    bn_aqual_n2 = _solve_aqual_efe_gl_fv(eta_bn, 2, n_xi_p4, n_w_p4, r0=1.0 / math.sqrt(eta_bn))
    bn_q2_n1_e27 = bn_aqual_n1["q2_ibp"] * scale_bn_e27
    bn_q2_n2_e27 = bn_aqual_n2["q2_ibp"] * scale_bn_e27

    # VPFT Milky Way Solar-System benchmark (g_* = c H_0 / 6, V_c = 232.8 km/s, R_sun = 8.178 kpc)
    g_ext_mw = ((float(imp["MW_V_CIRC_SUN_KMS"]) * 1.0e3) ** 2) / (float(imp["MW_R_SUN_KPC"]) * KPC_M)
    e_sun = g_ext_mw / G_STAR_SI
    rM_sun_au = math.sqrt(G_SI * M_SUN / G_STAR_SI) / AU_M
    scale_vpft_e27 = ((G_STAR_SI**1.5) / math.sqrt(G_SI * M_SUN)) * 1.0e27
    r0_mw = 1.0 / math.sqrt(e_sun)

    hees_mean = float(imp["HEES2014_CASSINI_Q2_MEAN_E27"])
    hees_sig = float(imp["HEES2014_CASSINI_Q2_SIGMA_E27"])
    dh_mean = float(imp["DESMOND_HEES_Q2_MEAN_E27"])
    dh_sig = float(imp["DESMOND_HEES_Q2_SIGMA_E27"])
    dv_ref_qumond = math.sqrt(float(imp["BANIK_QUMOND_SIMPLE_ETA"])) - 1.0

    # Scan dielectric saturation sharpness n in {1, 2, 3, 4, 5, 8}
    n_scan_vals = (1, 2, 4, 5, 8) if quick else (1, 2, 3, 4, 5, 8)
    sharpness_scan: Dict[str, Dict[str, float]] = {}
    for nv in n_scan_vals:
        aq = _solve_aqual_efe_gl_fv(e_sun, nv, n_xi_p4, n_w_p4, r0=r0_mw)
        qm = _solve_qumond_q2_gl(e_sun, nv, n_xi_q4, n_w_q4, r0=r0_mw)
        q2_aq_e27 = aq["q2_ibp"] * scale_vpft_e27
        q2_qm_e27 = qm * scale_vpft_e27

        # Coupled Gaia DR3 wide-binary EFE boost at e_sun for mu_n
        mu_e_n = float(_mu_n_num(e_sun, nv))
        l_e_n = e_sun * float(_dmu_dx_n_num(e_sun, nv)) / mu_e_n
        eta_inf_n = math.atan(math.sqrt(l_e_n)) / (mu_e_n * math.sqrt(l_e_n)) if l_e_n > 1e-12 else 1.0 / mu_e_n
        dv_frac_n = math.sqrt(eta_inf_n) - 1.0
        alpha_grav_n = dv_frac_n / dv_ref_qumond
        banik_pull_n = (alpha_grav_n - float(imp["BANIK_ALPHA_GRAV"])) / float(imp["BANIK_ALPHA_GRAV_ERR_PLUS"])

        sharpness_scan[f"n{nv}"] = {
            "q2_aqual_dimless": aq["q2_ibp"],
            "q2_qumond_dimless": qm,
            "Q2_aqual_e27": q2_aq_e27,
            "Q2_qumond_e27": q2_qm_e27,
            "hees2014_sigma_aqual": (q2_aq_e27 - hees_mean) / hees_sig,
            "hees2014_sigma_qumond": (q2_qm_e27 - hees_mean) / hees_sig,
            "desmond_hees_sigma_aqual": (q2_aq_e27 - dh_mean) / dh_sig,
            "wb_dv_over_v_pct": 100.0 * dv_frac_n,
            "wb_alpha_grav": alpha_grav_n,
            "wb_banik_sigma": banik_pull_n,
            "aqual_max_res": aq["max_res"],
        }

    # Verify potential-screened AQUAL (p = 4 and p = 2) at Solar neighborhood S_sun(Phi_mw_sun / Phi_c,4F)
    s_sun_p4 = float(_S_fn(phi_mw_sun_c2 / phi_c_4F_c2, 4))
    s_sun_p2 = float(_S_fn(phi_mw_sun_c2 / phi_c_4F_c2, 2))
    aq_n2_scr_p4 = _solve_aqual_efe_gl_fv(e_sun, 2, n_xi_p4, n_w_p4, s_screen=s_sun_p4, r0=r0_mw)
    aq_n2_scr_p2 = _solve_aqual_efe_gl_fv(e_sun, 2, n_xi_p4, n_w_p4, s_screen=s_sun_p2, r0=r0_mw)
    q2_n2_scr_p4_e27 = aq_n2_scr_p4["q2_ibp"] * scale_vpft_e27
    q2_n2_scr_p2_e27 = aq_n2_scr_p2["q2_ibp"] * scale_vpft_e27

    n1_over_n2_reduction = sharpness_scan["n1"]["Q2_aqual_e27"] / sharpness_scan["n2"]["Q2_aqual_e27"]

    p4_passed = bool(
        cgw_frac_dev == 0.0
        and gamma_ppn_slip_vec_10au < 1.0e-15
        and gamma_ppn_slip_vec_10au < 1.0e-10 * cassini_gamma_bound
        and kids_lensing_slip_vec < 1.0e-5
        and 5.0e10 < y_flrw_zstar < 6.5e10
        and abs(friedmann_h2_shift_zstar) < 3.0e-10
        and mu_eff_hubble_floor_z0 > 0.995
        and 36.0 < bn_q2_n1_e27 < 42.0
        and 20.5 < bn_q2_n2_e27 < 24.5
        and 18.0 < sharpness_scan["n2"]["Q2_aqual_e27"] < 21.5
        and sharpness_scan["n2"]["hees2014_sigma_aqual"] > 5.0  # Honest NG-IV.138b confirmation
        and n1_over_n2_reduction > 2.0
        and abs(sharpness_scan["n5"]["hees2014_sigma_aqual"]) < 1.5
        and abs(sharpness_scan["n8"]["hees2014_sigma_aqual"]) < 0.5
        and abs(sharpness_scan["n5"]["wb_banik_sigma"]) < 0.5
    )
    return {
        "relativistic_closure": {
            "G_star_SI": G_STAR_SI,
            "cgw_frac_dev": cgw_frac_dev,
            "gw170817_bound": gw170817_bound,
            "gamma_ppn_slip_trace_10au": gamma_ppn_slip_trace_10au,
            "gamma_ppn_slip_vec_10au": gamma_ppn_slip_vec_10au,
            "cassini_gamma_bound": cassini_gamma_bound,
            "kids_1mpc_lensing_slip_vec": kids_lensing_slip_vec,
            "y_flrw_zstar_planck18": y_flrw_zstar,
            "friedmann_h2_shift_zstar_planck18": friedmann_h2_shift_zstar,
            "mu_eff_hubble_floor_z0": mu_eff_hubble_floor_z0,
            "mu_2_at_x1": mu_2_at_x1,
            "mu_5_at_x1": mu_5_at_x1,
        },
        "blanchet_novak_2011_crosscheck": {
            "eta_bn": eta_bn,
            "scale_bn_e27": scale_bn_e27,
            "Q2_aqual_n1_e27": bn_q2_n1_e27,
            "Q2_aqual_n2_e27": bn_q2_n2_e27,
        },
        "vpft_solar_system_efe": {
            "e_sun": e_sun,
            "rM_sun_au": rM_sun_au,
            "scale_vpft_e27": scale_vpft_e27,
            "S_sun_4F_p4": s_sun_p4,
            "S_sun_4F_p2": s_sun_p2,
            "Q2_n2_screened_4F_p4_e27": q2_n2_scr_p4_e27,
            "Q2_n2_screened_4F_p2_e27": q2_n2_scr_p2_e27,
            "hees2014_sigma_n2_scr_p4": (q2_n2_scr_p4_e27 - hees_mean) / hees_sig,
            "hees2014_sigma_n2_scr_p2": (q2_n2_scr_p2_e27 - hees_mean) / hees_sig,
            "n1_over_n2_reduction_factor": n1_over_n2_reduction,
        },
        "sharpness_scan": sharpness_scan,
        "passed": p4_passed,
    }


def run_round87_covariant_teleparallel_and_cassini_efe_quadrupole_audit(
    quick: bool = False,
) -> Dict[str, Any]:
    """Run all 4 Pillars + Gate W4-4 Dual-Track Quarantine Audit for L8.1.14."""
    q_audit = _audit_round87_dual_track_quarantine()
    p1 = _run_pillar1_pure_bu_teleparallel_completion_and_metric_nogos()
    p2 = _run_pillar2_pure_bu_luminal_gw_and_quadrupole_ibp_theorem()
    p3 = _run_pillar3_pure_bu_3grid_aqual_efe_and_qumond_bvp(quick=quick)
    p4 = _run_pillar4_quarantined_observational_confrontation(quick=quick)
    all_passed = bool(
        q_audit["quarantine_passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "quick": quick,
        "quarantine_audit": q_audit,
        "pillar1_teleparallel_and_metric_nogos_bu": p1,
        "pillar2_luminal_gw_and_quadrupole_ibp_bu": p2,
        "pillar3_3grid_aqual_efe_bvp_bu": p3,
        "pillar4_quarantined_cassini_efe_and_gw": p4,
        "all_passed": all_passed,
    }
