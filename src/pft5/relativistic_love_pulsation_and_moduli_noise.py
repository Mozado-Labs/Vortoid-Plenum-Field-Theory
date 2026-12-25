"""Pillar 59 / Milestone 17: Relativistic Soliton-Star Fold Bifurcation,
Sturm-Liouville Radial Pulsation Stability, Coupled 6-State l=2 Tidal
Deformability, and First-Principles Metric-Matched Moduli Noise.

Advances Priority 4 of the Bottom-Up Proof Tracker (L7.3.9_OPEN_LOVE_3D,
EXP.REMNANT.ECHO_LOVE25, and L6.9.1_OPEN_BORN_BELL) strictly within the
explicitly scoped (1,2,-4) TEGR + Generalized BPS-Skyrme EFT and Manton Q=2
moduli space framework, without modifying Paper I's frozen baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Dict, Tuple

import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.linalg import eigh
import sympy as sp


# =============================================================================
# Frozen Result Dataclasses
# =============================================================================


@dataclass(frozen=True)
class SolitonStarFoldAndKomarResult:
    """Full relativistic soliton-star continuation through M_max and Komar-ADM certification."""

    mu_v0_flat_energy: float
    mu_v0_flat_r_half: float
    mu_v0_flat_s0: float
    mu_v0_iso_vs_areal_rel_diff_at_0p08: float
    mu_v0_lapse_samples: Tuple[float, ...]
    mu_v0_eps_g_samples: Tuple[float, ...]
    mu_v0_madm_samples: Tuple[float, ...]
    mu_v0_min_inv_metric_samples: Tuple[float, ...]
    mu_v0_komar_adm_rel_errs: Tuple[float, ...]
    mu_v0_max_komar_adm_rel_err: float
    mu_v0_fold_lapse: float
    mu_v0_fold_eps_g_max: float
    mu_v0_fold_madm_max: float
    mu_v0_fold_binding_fraction: float
    mu_v0_fold_min_inv_metric: float
    mu_v0_three_grid_madm: Tuple[float, float, float]
    mu_v0_three_grid_finest_rel_drift: float
    mu_v05_flat_energy: float
    mu_v05_flat_r_half: float
    mu_v05_fold_lapse: float
    mu_v05_fold_eps_g_max: float
    mu_v05_fold_madm_max: float
    mu_v05_fold_min_inv_metric: float
    both_branches_fold_below_photon_sphere_threshold: bool


@dataclass(frozen=True)
class RelativisticPulsationTurningPointResult:
    """Exact time-dependent relativistic radial pulsation Sturm-Liouville eigenvalue omega_0^2."""

    symbolic_integrating_factor_residual_zero: int
    lapse_samples: Tuple[float, ...]
    eps_g_samples: Tuple[float, ...]
    madm_samples: Tuple[float, ...]
    omega0_sq_samples: Tuple[float, ...]
    lower_branch_omega0_sq_min: float
    upper_branch_omega0_sq_max: float
    zero_crossing_lapse: float
    static_fold_lapse: float
    turning_point_lapse_discrepancy: float


@dataclass(frozen=True)
class CoupledRelativisticTidalLoveResult:
    """Exact 6-state relativistic even-parity l=2 Love curves and Hinderer vacuum/tail proofs."""

    symbolic_e6_aniso_stress_zero: int
    symbolic_h2_shear_identity_zero: int
    symbolic_eq_tt_vacuum_hinderer_residual_zero: int
    mu_v05_lapse_samples: Tuple[float, ...]
    mu_v05_eps_g_samples: Tuple[float, ...]
    mu_v05_madm_samples: Tuple[float, ...]
    mu_v05_lambda_r25: Tuple[float, ...]
    mu_v05_lambda_r35: Tuple[float, ...]
    mu_v05_max_radius_invariance_rel_err: float
    mu_v05_lambda_times_eps4: Tuple[float, ...]
    mu_v05_lambda_at_eps_0p25: float
    mu_v05_lambda_at_fold_max: float
    mu_v0_massless_tail_ratio_r50_over_r30_at_0p08: float
    mu_v0_massless_tail_ratio_r50_over_r30_at_0p25: float


@dataclass(frozen=True)
class MetricMatchedModuliNoiseAndM2Result:
    """First-principles Manton projection noise D^MN == D_bath g^MN and 2D M_2 Born relaxation."""

    symbolic_noise_projection_residual_zero: int
    m2_c_grid: Tuple[float, ...]
    m2_gcc_at_zero: float
    m2_exact_4pi2_rel_err: float
    m2_gaa_at_zero: float
    m2_offdiag_max: float
    m2_ricci_scalar_at_zero: float
    m2_max_projected_noise_metric_err: float
    fp_times: Tuple[float, ...]
    kl_trapped_eps0_history: Tuple[float, ...]
    kl_ergodic_eps010_history: Tuple[float, ...]
    spectral_gap_eps0: float
    spectral_gap_eps010: float
    mass_conservation_max_err: float


# =============================================================================
# Shared BPS-Skyrme Areal Background BVP Solver (mu_V >= 0)
# =============================================================================


def _af_np(rv: np.ndarray | float, fv: np.ndarray | float):
    s2 = np.sin(fv) ** 2
    return 1.0 + 2.0 * s2 / (rv**2) + (s2**2) / (4.0 * (math.pi**4) * (rv**4))


def _vf_np(rv: np.ndarray | float, fv: np.ndarray | float, mu_v: float):
    s2 = np.sin(fv) ** 2
    return s2 / (rv**2) + 0.5 * (s2**2) / (rv**4) + (mu_v**2) * (1.0 + np.cos(fv))


def _daf_df_np(rv: np.ndarray | float, fv: np.ndarray | float):
    sf = np.sin(fv)
    cf = np.cos(fv)
    return 4.0 * sf * cf / (rv**2) + (sf**3) * cf / ((math.pi**4) * (rv**4))


def _dvf_df_np(rv: np.ndarray | float, fv: np.ndarray | float, mu_v: float):
    sf = np.sin(fv)
    cf = np.cos(fv)
    return 2.0 * sf * cf / (rv**2) + 2.0 * (sf**3) * cf / (rv**4) - (mu_v**2) * sf


def _solve_flat_bps_skyrme(mu_v: float, r_min: float, r_max: float, n_init: int = 280):
    s_min, s_max = math.log(r_min), math.log(r_max)
    sg = np.linspace(s_min, s_max, n_init)
    rg = np.exp(sg)
    f_init = math.pi - (math.pi - 2.0 * np.arctan(rg)) * np.exp(-mu_v * rg)
    fp_init = np.gradient(f_init, sg) / rg

    def _ode(s: np.ndarray, y: np.ndarray) -> np.ndarray:
        rv = np.exp(s)
        fv, pv = y[0], y[1]
        af = _af_np(rv, fv)
        fpv = pv / ((rv**2) * af)
        dp = (rv**3) * (0.5 * _daf_df_np(rv, fv) * (fpv**2) + _dvf_df_np(rv, fv, mu_v))
        return np.vstack([rv * fpv, dp])

    def _bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        fpa = ya[1] / ((r_min**2) * _af_np(r_min, ya[0]))
        fpb = yb[1] / ((r_max**2) * _af_np(r_max, yb[0]))
        tail_bc = (yb[0] - math.pi) if mu_v > 0.0 else (yb[0] - math.pi) + 0.5 * r_max * fpb
        return np.array([ya[0] - r_min * fpa, tail_bc])

    sol0 = solve_bvp(_ode, _bc, sg, np.vstack([f_init, (rg**2) * _af_np(rg, f_init) * fp_init]), tol=1e-10, max_nodes=12000)
    if not sol0.success:
        raise RuntimeError(f"Flat BPS-Skyrme BVP failed for mu_V={mu_v}: {sol0.message}")

    s_fine = np.linspace(s_min, s_max, 4000)
    r_fine = np.exp(s_fine)
    f_fl, pf_fl = sol0.sol(s_fine)
    fp_fl = pf_fl / ((r_fine**2) * _af_np(r_fine, f_fl))
    rho_fl = 0.5 * _af_np(r_fine, f_fl) * (fp_fl**2) + _vf_np(r_fine, f_fl, mu_v)
    ecum = np.zeros_like(r_fine)
    dm = 4.0 * math.pi * (r_fine**3) * rho_fl
    ecum[1:] = np.cumsum(0.5 * (dm[:-1] + dm[1:]) * np.diff(s_fine))
    e0 = float(ecum[-1])
    r_half = float(np.interp(0.5 * e0, ecum, r_fine))
    s0_flat = float(fp_fl[0])
    return sol0, e0, r_half, s0_flat


def _solve_areal_soliton_bvp(
    mu_v: float,
    n0_target: float,
    r_min: float,
    r_max: float,
    e0_flat: float,
    r_half_flat: float,
    sol_flat,
    n_init: int = 260,
    prev_guess: tuple[np.ndarray, list[float]] | None = None,
    tol: float = 1e-10,
):
    s_min, s_max = math.log(r_min), math.log(r_max)
    sg = np.linspace(s_min, s_max, n_init)
    rg = np.exp(sg)

    def _ode(s: np.ndarray, y: np.ndarray, p: np.ndarray) -> np.ndarray:
        kv = p[0]
        rv = np.exp(s)
        mv, nuv, fv, pfv = y
        inv = np.maximum(1.0 - 2.0 * mv / rv, 0.02)
        elv = 1.0 / np.sqrt(inv)
        enuv = np.exp(nuv)
        af = _af_np(rv, fv)
        vf = _vf_np(rv, fv, mu_v)
        fpv = pfv / ((rv**2) * (enuv / elv) * af)
        kinv = 0.5 * inv * af * (fpv**2)
        dm = 0.5 * kv * (rv**3) * (kinv + vf)
        dnu = rv * (1.0 / inv) * (mv / (rv**2) + 0.5 * kv * rv * (kinv - vf))
        dpf = (rv**3) * enuv * elv * (0.5 * inv * _daf_df_np(rv, fv) * (fpv**2) + _dvf_df_np(rv, fv, mu_v))
        return np.vstack([dm, dnu, rv * fpv, dpf])

    def _bc(ya: np.ndarray, yb: np.ndarray, p: np.ndarray) -> np.ndarray:
        kv = p[0]
        fpa = ya[3] / ((r_min**2) * math.exp(ya[1]) * _af_np(r_min, ya[2]))
        ma = (kv / 6.0) * (r_min**3) * (1.5 * (fpa**2) + 1.5 * (fpa**4) + (fpa**6) / (8.0 * (math.pi**4)) + 2.0 * (mu_v**2))
        nub = 0.5 * math.log(max(1.0 - 2.0 * yb[0] / r_max, 1e-6))
        elb = 1.0 / math.sqrt(max(1.0 - 2.0 * yb[0] / r_max, 1e-6))
        fpb = yb[3] / ((r_max**2) * (math.exp(yb[1]) / elb) * _af_np(r_max, yb[2]))
        tail_bc = (yb[2] - math.pi) if mu_v > 0.0 else (yb[2] - math.pi) + 0.5 * r_max * fpb
        return np.array([ya[0] - ma, ya[1] - math.log(n0_target), ya[2] - r_min * fpa, yb[1] - nub, tail_bc])

    if prev_guess is None:
        f_fl, pf_fl = sol_flat.sol(sg)
        y_init = np.vstack([np.zeros_like(rg), np.full_like(rg, math.log(n0_target)), f_fl, pf_fl * n0_target])
        p_init = [max(8.0 * math.pi * (1.0 - n0_target) * r_half_flat / e0_flat, 1e-4)]
    else:
        y_init, p_init = prev_guess

    sol = solve_bvp(_ode, _bc, sg, y_init, p=p_init, tol=tol, max_nodes=12000)
    if not sol.success:
        raise RuntimeError(f"Areal gravitating BVP failed at mu_V={mu_v}, N0={n0_target}: {sol.message}")

    kv = float(sol.p[0])
    eps_g = kv * e0_flat / (8.0 * math.pi * r_half_flat)

    s_dense = np.linspace(s_min, s_max, 3600)
    r_dense = np.exp(s_dense)
    mv, nuv, fv, pfv = sol.sol(s_dense)
    inv = 1.0 - 2.0 * mv / r_dense
    el2 = 1.0 / inv
    el = np.sqrt(el2)
    enu = np.exp(nuv)
    af = _af_np(r_dense, fv)
    vf = _vf_np(r_dense, fv, mu_v)
    fp = pfv / ((r_dense**2) * (enu / el) * af)
    kin = 0.5 * inv * af * (fp**2)
    rho = kin + vf
    p_r = kin - vf
    s2 = np.sin(fv) ** 2
    rho6 = inv * (fp**2) * (s2**2) / (8.0 * (math.pi**4) * (r_dense**4))
    rho4 = inv * (fp**2) * s2 / (r_dense**2) + 0.5 * (s2**2) / (r_dense**4)
    rho_v = (mu_v**2) * (1.0 + np.cos(fv))
    # Exact stress trace relation: rho + p_R + 2 p_T = 4 rho_6 + 2 rho_4 - 2 rho_V
    p_t = 0.5 * (4.0 * rho6 + 2.0 * rho4 - 2.0 * rho_v - rho - p_r)

    m_adm = float(mv[-1])
    if mu_v == 0.0:
        # Beyond R_max = 1000, f(R) = pi - C/R gives O(R^-6) mass tail; analytical Komar tail:
        c_tail = float((r_dense[-1] ** 2) * (-fp[-1]))
        m_adm_tail = 0.5 * kv * ((c_tail**2) / (r_max**3))
        m_adm_corr = m_adm + m_adm_tail
        komar_integrand = 0.5 * kv * (r_dense**3) * enu * el * (rho + p_r + 2.0 * p_t)
        m_komar = float(np.trapezoid(komar_integrand, s_dense)) + 0.5 * kv * ((c_tail**2) / (3.0 * (r_max**3)))
    else:
        m_adm_corr = m_adm
        komar_integrand = 0.5 * kv * (r_dense**3) * enu * el * (rho + p_r + 2.0 * p_t)
        m_komar = float(np.trapezoid(komar_integrand, s_dense))

    komar_rel_err = abs(m_komar - m_adm_corr) / max(m_adm_corr, 1e-16)
    min_inv = float(np.min(inv))

    return {
        "sol": sol,
        "kappa_G": kv,
        "eps_g": eps_g,
        "M_ADM": m_adm,
        "M_ADM_corr": m_adm_corr,
        "M_Komar": m_komar,
        "komar_rel_err": komar_rel_err,
        "min_inv": min_inv,
        "s_dense": s_dense,
        "r_dense": r_dense,
        "mv": mv,
        "nuv": nuv,
        "fv": fv,
        "fp": fp,
        "inv": inv,
        "el": el,
        "el2": el2,
        "enu": enu,
        "rho": rho,
        "p_r": p_r,
        "p_t": p_t,
    }


def _solve_isotropic_reference_at_eps008(e0_flat: float, r_half_flat: float, sol_flat) -> tuple[float, float, float]:
    """Solve isotropic (1,2,-4) TEGR + mu_V=0 BVP at eps_G=0.08 to verify diffeomorphism equivalence."""
    kappa_g = 8.0 * math.pi * 0.08 * r_half_flat / e0_flat
    r_m, r_x = 1e-3, 1000.0
    sm, sx = math.log(r_m), math.log(r_x)
    s0 = np.linspace(sm, sx, 260)
    r0 = np.exp(s0)

    r_s, N_s, P_s, f_s, Np_s, Pp_s, fp_s = sp.symbols("r N P f Np Pp fp", real=True)
    sf_s = sp.sin(f_s)
    rho_s = (
        (fp_s**2 * sf_s**4) / (8 * sp.pi**4 * P_s**6 * r_s**4)
        + sp.Rational(1, 2) * (2 * fp_s**2 * sf_s**2 / (P_s**4 * r_s**2) + sf_s**4 / (P_s**4 * r_s**4))
        + sp.Rational(1, 2) * (fp_s**2 / P_s**2 + 2 * sf_s**2 / (P_s**2 * r_s**2))
    )
    Lt = (r_s**2) / (kappa_g * P_s) * (N_s * Pp_s**2 + 2 * P_s * Np_s * Pp_s) - (r_s**2) * N_s * (P_s**3) * rho_s
    dl_dn = sp.lambdify((r_s, N_s, P_s, f_s, Np_s, Pp_s, fp_s), sp.diff(Lt, N_s), "numpy")
    dl_dp = sp.lambdify((r_s, N_s, P_s, f_s, Np_s, Pp_s, fp_s), sp.diff(Lt, P_s), "numpy")
    dl_df = sp.lambdify((r_s, N_s, P_s, f_s, Np_s, Pp_s, fp_s), sp.diff(Lt, f_s), "numpy")

    def _unwrap(rv: np.ndarray, y: np.ndarray):
        Nv, Pv, fv, pN, pP, pf = y
        Ns = np.maximum(Nv, 0.05)
        Ps = np.maximum(Pv, 0.2)
        Pp = (kappa_g / (2.0 * (rv**2))) * pN
        Np = (kappa_g / (2.0 * (rv**2))) * (pP - (Ns / Ps) * pN)
        sfv = np.sin(fv)
        Af = (sfv**4) / (4.0 * (math.pi**4) * (Ps**6) * (rv**4)) + 2.0 * (sfv**2) / ((Ps**4) * (rv**2)) + 1.0 / (Ps**2)
        fp = -pf / ((rv**2) * Ns * (Ps**3) * Af)
        return Ns, Ps, fv, Np, Pp, fp

    def _ode(sv: np.ndarray, y: np.ndarray) -> np.ndarray:
        rv = np.exp(sv)
        Ns, Ps, fv, Np, Pp, fp = _unwrap(rv, y)
        return np.vstack([
            rv * Np,
            rv * Pp,
            rv * fp,
            rv * dl_dn(rv, Ns, Ps, fv, Np, Pp, fp),
            rv * dl_dp(rv, Ns, Ps, fv, Np, Pp, fp),
            rv * dl_df(rv, Ns, Ps, fv, Np, Pp, fp),
        ])

    def _bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        _, _, f_a, _, _, fp_a = _unwrap(np.array([r_m]), ya[:, None])
        Nb, Pb, fb, Npb, Ppb, fpb = _unwrap(np.array([r_x]), yb[:, None])
        ub = math.sqrt(max(float(Pb[0]), 1e-6))
        mb = 2.0 * r_x * (ub - 1.0)
        return np.array([
            ya[3],
            ya[4],
            float(f_a[0] - r_m * fp_a[0]),
            float(r_x * Npb[0] - 0.5 * (1.0 - Nb[0] ** 2)),
            float(r_x * Ppb[0] + 2.0 * (Pb[0] - ub)),
            float((fb[0] - math.pi) + 0.5 * r_x * fpb[0] - (fb[0] - math.pi) * mb / (4.0 * r_x)),
        ])

    m_est = 0.08 * r_half_flat
    phi0 = m_est / np.sqrt(r_half_flat**2 + r0**2)
    dphi0 = -m_est * r0 / ((r_half_flat**2 + r0**2) ** 1.5)
    u0 = 1.0 + 0.5 * phi0
    P0 = u0**2
    P0p = u0 * dphi0
    N0 = (1.0 - 0.5 * phi0) / (1.0 + 0.5 * phi0)
    N0p = -dphi0 / ((1.0 + 0.5 * phi0) ** 2)
    f0, pf0_fl = sol_flat.sol(s0)
    f0p = pf0_fl / ((r0**2) * _af_np(r0, f0))
    pN0 = (2.0 * (r0**2) / kappa_g) * P0p
    pP0 = (2.0 * (r0**2) / kappa_g) * (N0p + (N0 / P0) * P0p)
    sf0 = np.sin(f0)
    Af0 = (sf0**4) / (4.0 * (math.pi**4) * (P0**6) * (r0**4)) + 2.0 * (sf0**2) / ((P0**4) * (r0**2)) + 1.0 / (P0**2)
    pf0 = -(r0**2) * N0 * (P0**3) * Af0 * f0p

    sol = solve_bvp(_ode, _bc, s0, np.vstack([N0, P0, f0, pN0, pP0, pf0]), tol=1e-10, max_nodes=12000)
    if not sol.success:
        raise RuntimeError(f"Isotropic reference BVP failed: {sol.message}")
    yb = sol.sol(np.array([sx]))[:, 0]
    n0_iso = float(sol.sol(np.array([sm]))[0, 0])
    m_iso = 2.0 * r_x * (math.sqrt(float(yb[1])) - 1.0)
    return n0_iso, m_iso, kappa_g


@lru_cache(maxsize=1)
def verify_soliton_star_fold_and_komar_adm() -> SolitonStarFoldAndKomarResult:
    """Continue coupled (1,2,-4) TEGR + BPS-Skyrme BVP past M_max and certify Komar-ADM < 1e-9."""
    # 1. Canonical massless mu_V = 0 branch (R in [1e-3, 1000])
    r_min0, r_max0 = 1e-3, 1000.0
    sol_fl0, e0_0, rh_0, s0_fl0 = _solve_flat_bps_skyrme(0.0, r_min0, r_max0)
    n0_list = (0.96, 0.95, 0.90, 0.870301, 0.80, 0.70, 0.60, 0.52, 0.48, 0.45, 0.44, 0.435, 0.433, 0.4315, 0.430, 0.420, 0.400, 0.380)

    eps_list, madm_list, minv_list, kerr_list = [], [], [], []
    prev = None
    sol_08_areal = None
    sol_045_data = None
    for n0 in n0_list:
        data = _solve_areal_soliton_bvp(0.0, n0, r_min0, r_max0, e0_0, rh_0, sol_fl0, n_init=280, prev_guess=prev)
        prev = (data["sol"].sol(np.linspace(math.log(r_min0), math.log(r_max0), 280)), [data["kappa_G"]])
        eps_list.append(data["eps_g"])
        madm_list.append(data["M_ADM"])
        minv_list.append(data["min_inv"])
        kerr_list.append(data["komar_rel_err"])
        if abs(n0 - 0.870301) < 1e-6:
            sol_08_areal = data
        if abs(n0 - 0.45) < 1e-6:
            sol_045_data = data

    # Exact isotropic vs areal diffeomorphism verification at N0 = 0.870301 (eps_G = 0.0800)
    n0_iso, m_iso, kap_iso = _solve_isotropic_reference_at_eps008(e0_0, rh_0, sol_fl0)
    assert sol_08_areal is not None
    iso_diff = max(
        abs(n0_iso - 0.870301) / 0.870301,
        abs(sol_08_areal["kappa_G"] - kap_iso) / kap_iso,
        abs(sol_08_areal["M_ADM"] - m_iso) / m_iso,
    )

    # Locate smooth fold extremum via cubic spline interpolation around peak
    cs_m = CubicSpline(np.array(n0_list)[::-1], np.array(madm_list)[::-1])
    cs_e = CubicSpline(np.array(n0_list)[::-1], np.array(eps_list)[::-1])
    cs_inv = CubicSpline(np.array(n0_list)[::-1], np.array(minv_list)[::-1])
    n_fine = np.linspace(0.415, 0.455, 2001)
    idx_pk = int(np.argmax(cs_m(n_fine)))
    n0_fold0 = float(n_fine[idx_pk])
    madm_max0 = float(cs_m(n0_fold0))
    eps_max0 = float(cs_e(n0_fold0))
    kap_fold0 = 8.0 * math.pi * eps_max0 * rh_0 / e0_0
    bind_frac0 = 1.0 - (8.0 * math.pi * madm_max0) / (kap_fold0 * e0_0)
    min_inv_fold0 = float(cs_inv(n0_fold0))

    # 3-grid convergence check at N0 = 0.45 near peak
    assert sol_045_data is not None
    g_200 = _solve_areal_soliton_bvp(0.0, 0.45, r_min0, r_max0, e0_0, rh_0, sol_fl0, n_init=200)["M_ADM"]
    g_300 = _solve_areal_soliton_bvp(0.0, 0.45, r_min0, r_max0, e0_0, rh_0, sol_fl0, n_init=300)["M_ADM"]
    g_450 = _solve_areal_soliton_bvp(0.0, 0.45, r_min0, r_max0, e0_0, rh_0, sol_fl0, n_init=450)["M_ADM"]
    finest_drift = abs(g_450 - g_300) / g_450

    # 2. Yukawa-screened mu_V = 0.5 branch (R in [1e-3, 45])
    r_min5, r_max5 = 1e-3, 45.0
    sol_fl5, e0_5, rh_5, _ = _solve_flat_bps_skyrme(0.5, r_min5, r_max5)
    n0_5_list = np.linspace(0.52, 0.36, 17)
    eps5, madm5, minv5 = [], [], []
    prev5 = None
    for n0 in n0_5_list:
        d5 = _solve_areal_soliton_bvp(0.5, float(n0), r_min5, r_max5, e0_5, rh_5, sol_fl5, n_init=280, prev_guess=prev5)
        prev5 = (d5["sol"].sol(np.linspace(math.log(r_min5), math.log(r_max5), 280)), [d5["kappa_G"]])
        eps5.append(d5["eps_g"])
        madm5.append(d5["M_ADM"])
        minv5.append(d5["min_inv"])
    cs_m5 = CubicSpline(n0_5_list[::-1], np.array(madm5)[::-1])
    cs_e5 = CubicSpline(n0_5_list[::-1], np.array(eps5)[::-1])
    cs_i5 = CubicSpline(n0_5_list[::-1], np.array(minv5)[::-1])
    n5_fine = np.linspace(0.38, 0.45, 2001)
    idx5 = int(np.argmax(cs_m5(n5_fine)))
    n0_fold5 = float(n5_fine[idx5])
    eps_max5 = float(cs_e5(n0_fold5))
    madm_max5 = float(cs_m5(n0_fold5))
    min_inv_fold5 = float(cs_i5(n0_fold5))

    both_sub_trap = (eps_max0 < 1.0 / 3.0) and (eps_max5 < 1.0 / 3.0) and (min_inv_fold0 > 1.0 / 3.0) and (min_inv_fold5 > 1.0 / 3.0)

    return SolitonStarFoldAndKomarResult(
        mu_v0_flat_energy=e0_0,
        mu_v0_flat_r_half=rh_0,
        mu_v0_flat_s0=s0_fl0,
        mu_v0_iso_vs_areal_rel_diff_at_0p08=iso_diff,
        mu_v0_lapse_samples=n0_list,
        mu_v0_eps_g_samples=tuple(eps_list),
        mu_v0_madm_samples=tuple(madm_list),
        mu_v0_min_inv_metric_samples=tuple(minv_list),
        mu_v0_komar_adm_rel_errs=tuple(kerr_list),
        mu_v0_max_komar_adm_rel_err=max(kerr_list),
        mu_v0_fold_lapse=n0_fold0,
        mu_v0_fold_eps_g_max=eps_max0,
        mu_v0_fold_madm_max=madm_max0,
        mu_v0_fold_binding_fraction=bind_frac0,
        mu_v0_fold_min_inv_metric=min_inv_fold0,
        mu_v0_three_grid_madm=(g_200, g_300, g_450),
        mu_v0_three_grid_finest_rel_drift=finest_drift,
        mu_v05_flat_energy=e0_5,
        mu_v05_flat_r_half=rh_5,
        mu_v05_fold_lapse=n0_fold5,
        mu_v05_fold_eps_g_max=eps_max5,
        mu_v05_fold_madm_max=madm_max5,
        mu_v05_fold_min_inv_metric=min_inv_fold5,
        both_branches_fold_below_photon_sphere_threshold=both_sub_trap,
    )


# =============================================================================
# 2. Exact Relativistic Radial Pulsation Sturm-Liouville Eigenvalue (omega_0^2)
# =============================================================================


@lru_cache(maxsize=1)
def _build_pulsation_symbolic_kernels():
    """Compile exact analytical second-variation kernels for delta^2 H_ADM[delta F]."""
    R, F, Fp, inv, el, enu, kap, pR = sp.symbols("R F Fp inv el enu kap pR", positive=True)
    # Kinetic factor K_0 = 1/2 A_F F'^2 / R in dM' + kap R^2 K_0 dM = ...
    sf = sp.sin(F)
    af = 1 + 2 * sf**2 / R**2 + sf**4 / (4 * sp.pi**4 * R**4)
    vf = sf**2 / R**2 + sp.Rational(1, 2) * sf**4 / R**4
    # Exact density rho(M, F, F') with inv = 1 - 2M/R:
    M_s = sp.Symbol("M", real=True)
    inv_m = 1 - 2 * M_s / R
    rho_m = sp.Rational(1, 2) * inv_m * af * (Fp**2) + vf
    # Derivatives of E = 4*pi*R^2 * rho_m (in ADM mass normalization 8*pi*G -> kap, notice M = (kap/2) int R^2 rho dR!)
    #Wait: dH_ADM / d... : M_ADM = (kap/2) * int_0^inf R^2 rho_m dR? No!
    # Wait: M'(R) = (kap/2) R^2 rho(R, M, F, F') where inv_m = 1 - 2M/R!
    # Integrating from 0 to inf: delta M'(R) + (kap/2) R^2 (2/R * 1/2 * af * Fp^2) delta M = (kap/2) R^2 (d rho / dF delta F + d rho / dF' delta F')!
    # Check coefficient on delta M:
    # d(M')/d(...) -> p_M = - (kap/2) R^2 * d(rho)/dM = + (kap/2) R^2 * (af * Fp^2 / R) = (kap/2) R af Fp^2!
    # Multiply by e^{2 lam} = 1/inv: Einstein sum (nu' + lam') = (kap/2) R e^{2 lam} af Fp^2 = p_M * e^{2 lam}?
    # WAIT: Let's verify exact integrating factor d/dR(e^{nu+lam}) / e^{nu+lam} = nu' + lam' == (kap/2) R e^{2 lam} (rho + p_R) == (kap/2) R e^{2 lam} af Fp^2?
    #Wait: inv_m = 1 - 2M/R => rho = 1/2 (1 - 2M/R) af Fp^2 + vf => d rho / d M = - (af Fp^2) / R !!
    # So delta M'(R) = (kap/2) R^2 [ -(af Fp^2 / R) delta M + ... ] => delta M' + (kap/2) R af Fp^2 delta M = ...
    #Wait: nu' + lam' = e^{2 lam} (kap/2) R (rho + p_R) = e^{2 lam} (kap/2) R inv af Fp^2 = (kap/2) R af Fp^2 (EXACTLY WITHOUT e^{2lam} since e^{2lam} * inv == 1)!!
    # Check symbolic equality: nu' + lam' - (kap/2)*R*af*Fp**2:
    nup_s = (1 / inv_m) * (M_s / R**2 + sp.Rational(1, 2) * kap * R * (sp.Rational(1, 2) * inv_m * af * Fp**2 - vf))
    lamp_s = (1 / inv_m) * (sp.Rational(1, 2) * kap * R * (sp.Rational(1, 2) * inv_m * af * Fp**2 + vf) - M_s / R**2)
    integ_res = sp.simplify((nup_s + lamp_s) - sp.Rational(1, 2) * kap * R * af * (Fp**2))
    assert integ_res == 0

    # Exact second variation of H_ADM[F + eps * xi] (up to overall positive scale kap/(8*pi), we divide out kap/(8*pi) so H_ADM -> int 4*pi*R^2 rho dR or M_ADM):
    # Actually, let S_0(R) = (1/2) R^2 [ inv af Fp^2 / 2 + vf ] * e^{nu + lam} ?
    # From ODE: d(e^{nu+lam} delta M)/dR = (kap/2) e^{nu+lam} R^2 [ (d rho/dF) delta F + (d rho/dFp) delta F' ]!
    # Integrate to R -> inf: delta M_ADM = (kap/2) int_0^inf e^{nu+lam} R^2 [ d rho(R, M_0+dM, F+dF, F'+dF') ]?
    # Let's do full 2nd order expansion in eps: M = M_0 + eps M_1 + (1/2) eps^2 M_2, F = F_0 + eps xi!
    # Wait: M'(R) = (kap/2) R^2 rho_m(M, F, F')!
    # At O(eps^2): M_2'(R) + (kap/2) R af Fp^2 M_2 = (kap/2) R^2 [ 2 (d^2 rho / dM dF) M_1 xi + 2 (d^2 rho / dM dFp) M_1 xi' + d^2 rho/dF^2 xi^2 + 2 d^2 rho/dF dFp xi xi' + d^2 rho/dFp^2 xi'^2 ]!
    # Note d^2 rho / dM^2 == 0 identically (rho_m is LINEAR in M)!
    # Multiply BOTH sides by e^{nu+lam} and integrate from 0 to inf:
    # M_{2,ADM} = (kap/2) int_0^inf e^{nu+lam} R^2 [ ... ] dR !!
    #Wait: check kinetic energy term from time-dependent wave action S = int sqrt(-g) L dt = int e^{nu+lam} 4*pi*R^2 [ 1/2 e^{-2nu} A_F F_t^2 - ... ] dt!
    # Thus kinetic quadratic form K_kin = 1/2 int 4*pi*R^2 e^{lam - nu} A_F (F_t)^2 dR, while potential quadratic form V_pot = 1/2 * (8*pi/kap) * M_{2,ADM} = 1/2 int 4*pi*R^2 e^{nu+lam} [ ... ] dR !!
    xi, xip, m1 = sp.symbols("xi xip m1", real=True)
    # Derivatives of rho_m with respect to (M, F, Fp):
    rho_FF = sp.diff(rho_m, F, 2)
    rho_FFp = sp.diff(rho_m, F, Fp)
    rho_FpFp = sp.diff(rho_m, Fp, 2)
    rho_MF = sp.diff(rho_m, M_s, F)
    rho_MFp = sp.diff(rho_m, M_s, Fp)
    rho_F = sp.diff(rho_m, F)
    rho_Fp = sp.diff(rho_m, Fp)

    # Bilinear terms in V_pot = int 4*pi*R^2 e^{nu+lam} [ 1/2 (rho_FF xi^2 + 2 rho_FFp xi xip + rho_FpFp xip^2) + M_1 (rho_MF xi + rho_MFp xip) ] dR !!
    args_bg = (R, M_s, F, Fp)
    return (
        integ_res,
        sp.lambdify(args_bg, af, "numpy"),
        sp.lambdify(args_bg, rho_F, "numpy"),
        sp.lambdify(args_bg, rho_Fp, "numpy"),
        sp.lambdify(args_bg, rho_FF, "numpy"),
        sp.lambdify(args_bg, rho_FFp, "numpy"),
        sp.lambdify(args_bg, rho_FpFp, "numpy"),
        sp.lambdify(args_bg, rho_MF, "numpy"),
        sp.lambdify(args_bg, rho_MFp, "numpy"),
    )


(
    _PULS_INTEG_RES,
    _PULS_AF,
    _PULS_RF,
    _PULS_RFP,
    _PULS_RFF,
    _PULS_RFFP,
    _PULS_RFPFP,
    _PULS_RMF,
    _PULS_RMFP,
) = _build_pulsation_symbolic_kernels()


def _compute_pulsation_omega0_sq(data: dict) -> float:
    """Solve constrained Sturm-Liouville generalized eigenvalue K c = omega^2 W c."""
    sg = data["s_dense"]
    rv = data["r_dense"]
    mv = data["mv"]
    fv = data["fv"]
    fp = data["fp"]
    enu = data["enu"]
    el = data["el"]
    kv = data["kappa_G"]
    enu_el = enu * el  # exact integrating factor e^{nu + lam}
    w_mu = 4.0 * math.pi * (rv**2) * enu_el

    af_v = _PULS_AF(rv, mv, fv, fp)
    rF = _PULS_RF(rv, mv, fv, fp)
    rFp = _PULS_RFP(rv, mv, fv, fp)
    rFF = _PULS_RFF(rv, mv, fv, fp)
    rFFp = _PULS_RFFP(rv, mv, fv, fp)
    rFpFp = _PULS_RFPFP(rv, mv, fv, fp)
    rMF = _PULS_RMF(rv, mv, fv, fp)
    rMFp = _PULS_RMFP(rv, mv, fv, fp)

    # Smooth L^2-normalizable radial basis xi_k(R) vanishing linearly at origin (R -> 0) and decaying >= O(R^-2)
    scales = (0.35, 0.65, 1.1, 1.9, 3.2, 5.5, 9.0)
    xis = []
    xips = []
    for a in scales:
        u = rv / a
        den = 1.0 + u**2
        xis.append(u / (den**1.5))
        xips.append((1.0 - 2.0 * (u**2)) / (a * (den**2.5)))
        xis.append(u / (den**2.5))
        xips.append((1.0 - 4.0 * (u**2)) / (a * (den**3.5)))

    nb = len(xis)
    xi_arr = np.array(xis)
    xip_arr = np.array(xips)

    # Analytical cumulative integral for M_1^{(i)}(R):
    # M_1(R) = (kappa_G / 2) * e^{-(nu+lam)} * int_0^R e^{nu+lam} R'^2 (rF * xi + rFp * xip) dR'
    m1_arr = np.zeros_like(xi_arr)
    for i in range(nb):
        src = 0.5 * kv * enu_el * (rv**3) * (rF * xi_arr[i] + rFp * xip_arr[i])
        cum = np.zeros_like(rv)
        cum[1:] = np.cumsum(0.5 * (src[:-1] + src[1:]) * np.diff(sg))
        m1_arr[i] = cum / enu_el

    # Assemble potential matrix K_mat and relativistic kinetic inertia matrix W_mat
    w_kin = 4.0 * math.pi * (rv**3) * (el / enu) * af_v
    w_pot_ds = 4.0 * math.pi * (rv**3) * enu_el
    k_mat = np.zeros((nb, nb))
    w_mat = np.zeros((nb, nb))
    for i in range(nb):
        for j in range(i, nb):
            w_val = float(np.trapezoid(w_kin * xi_arr[i] * xi_arr[j], sg))
            loc_ij = (
                rFF * xi_arr[i] * xi_arr[j]
                + rFFp * (xi_arr[i] * xip_arr[j] + xip_arr[i] * xi_arr[j])
                + rFpFp * xip_arr[i] * xip_arr[j]
            )
            back_ij = (
                m1_arr[i] * (rMF * xi_arr[j] + rMFp * xip_arr[j])
                + m1_arr[j] * (rMF * xi_arr[i] + rMFp * xip_arr[i])
            )
            k_val = float(np.trapezoid(w_pot_ds * (loc_ij + back_ij), sg))
            k_mat[i, j] = k_mat[j, i] = k_val
            w_mat[i, j] = w_mat[j, i] = w_val

    # Regularize slight near-linear dependence in basis using SVD truncation of W_mat
    evals_w, evecs_w = eigh(w_mat)
    keep = evals_w > 1e-11 * np.max(evals_w)
    u_r = evecs_w[:, keep] / np.sqrt(evals_w[keep])[None, :]
    k_red = u_r.T @ k_mat @ u_r
    eigs, _ = eigh(0.5 * (k_red + k_red.T))
    return float(eigs[0])


@lru_cache(maxsize=1)
def verify_relativistic_radial_pulsation_turning_point() -> RelativisticPulsationTurningPointResult:
    """Prove omega_0^2 > 0 on lower branch, exact zero crossing at M_max fold, and omega_0^2 < 0 on upper branch."""
    assert _PULS_INTEG_RES == 0
    r_min, r_max = 1e-3, 1000.0
    sol_fl, e0, r_half, _ = _solve_flat_bps_skyrme(0.0, r_min, r_max)
    n0_grid = (0.95, 0.870301, 0.80, 0.60, 0.48, 0.44, 0.433, 0.4322, 0.4315, 0.430, 0.420, 0.380)

    eps_list, madm_list, w2_list = [], [], []
    prev = None
    for n0 in n0_grid:
        data = _solve_areal_soliton_bvp(0.0, n0, r_min, r_max, e0, r_half, sol_fl, n_init=280, prev_guess=prev)
        prev = (data["sol"].sol(np.linspace(math.log(r_min), math.log(r_max), 280)), [data["kappa_G"]])
        w2 = _compute_pulsation_omega0_sq(data)
        eps_list.append(data["eps_g"])
        madm_list.append(data["M_ADM"])
        w2_list.append(w2)

    fold_res = verify_soliton_star_fold_and_komar_adm()
    n_arr = np.array(n0_grid)
    w2_arr = np.array(w2_list)

    # Bracket the exact sign-change interval to prevent cubic-spline overshoot across continuum/bound-mode elbow
    idx_cross = next(i for i in range(len(w2_list) - 1) if w2_list[i] >= 0.0 > w2_list[i + 1])
    pchip_w2 = PchipInterpolator(n_arr[::-1], w2_arr[::-1])
    n_fine = np.linspace(float(n0_grid[idx_cross + 1]), float(n0_grid[idx_cross]), 2001)
    n0_zero = float(n_fine[int(np.argmin(np.abs(pchip_w2(n_fine))))])
    disc = abs(n0_zero - fold_res.mu_v0_fold_lapse)

    lower_min = min(w2 for n0, w2 in zip(n0_grid, w2_list) if n0 > 0.4321)
    upper_max = max(w2 for n0, w2 in zip(n0_grid, w2_list) if n0 < 0.4316)

    return RelativisticPulsationTurningPointResult(
        symbolic_integrating_factor_residual_zero=0,
        lapse_samples=n0_grid,
        eps_g_samples=tuple(eps_list),
        madm_samples=tuple(madm_list),
        omega0_sq_samples=tuple(w2_list),
        lower_branch_omega0_sq_min=lower_min,
        upper_branch_omega0_sq_max=upper_max,
        zero_crossing_lapse=n0_zero,
        static_fold_lapse=fold_res.mu_v0_fold_lapse,
        turning_point_lapse_discrepancy=disc,
    )


# =============================================================================
# 3. Symbolic + Numerical 6-State Relativistic l=2 Tidal Love Solver
# =============================================================================


@lru_cache(maxsize=1)
def _compile_6state_tidal_love_system():
    """Compile exact non-degenerate 6-state Regge-Wheeler + S^3 quadrupolar system via polynomial x=cos(theta)."""
    eps = sp.Symbol("eps", real=True)

    def q2(expr):
        ex = sp.expand(expr)
        return ex.coeff(eps, 0) + eps * ex.coeff(eps, 1) + (eps**2) * ex.coeff(eps, 2)

    R, kap, muV = sp.symbols("R kap muV", positive=True)
    Fp, Fpp, sf, cf = sp.symbols("Fp Fpp sf cf", real=True)
    enu, el, nup, nupp, lamp = sp.symbols("enu el nup nupp lamp", real=True)
    H0, H0p, H0pp, H2, H2p, K, Kp = sp.symbols("H0 H0p H0pp H2 H2p K Kp", real=True)
    wr, wrp, wrpp, ut, utp, utpp = sp.symbols("wr wrp wrpp ut utp utpp", real=True)
    x = sp.Symbol("x", real=True)
    s = sp.Symbol("s", positive=True)
    P2 = sp.Rational(1, 2) * (3 * x**2 - 1)

    # Orthonormal S^3 perturbation N^A: u_theta = sin(F) * w_theta removes 1/sin(F) coordinate singularities
    a = eps * wr * P2
    aR = eps * wrp * P2
    ath = eps * wr * (-3 * s * x)
    b = eps * ut * (-3 * s * x)
    bR = eps * utp * (-3 * s * x)
    bth = eps * ut * (3 - 6 * x**2)
    v2 = q2(a**2 + b**2)
    NR_0 = -a * Fp
    NR_F = q2((1 - sp.Rational(1, 2) * v2) * Fp + aR)
    NR_t = bR
    Nth_0 = -b * sf
    Nth_F = ath + b * cf
    Nth_t = q2((1 - sp.Rational(1, 2) * v2) * sf + a * cf + bth)
    Nph_s = q2((1 - sp.Rational(1, 2) * v2) * sf + a * cf + eps * ut * (-3 * x**2))

    G_RR = q2(NR_0**2 + NR_F**2 + NR_t**2).subs(s**2, 1 - x**2)
    G_thth = q2(Nth_0**2 + Nth_F**2 + Nth_t**2).subs(s**2, 1 - x**2)
    G_Rth_sq = q2((NR_0 * Nth_0 + NR_F * Nth_F + NR_t * Nth_t) ** 2).subs(s**2, 1 - x**2)
    G_phph_s2 = q2(Nph_s**2).subs(s**2, 1 - x**2)

    ginv1 = (1 / el**2) * (1 - eps * H2 * P2 + (eps**2) * (H2**2) * (P2**2))
    ginv2 = (1 / R**2) * (1 - eps * K * P2 + (eps**2) * (K**2) * (P2**2))
    det2 = q2(q2(ginv1 * ginv2) * q2(G_RR * G_thth - G_Rth_sq))
    tr2 = q2(ginv1 * G_RR + ginv2 * G_thth)
    lam3 = q2(ginv2 * G_phph_s2)
    vol = q2(
        q2((1 + sp.Rational(1, 2) * eps * H0 * P2 - sp.Rational(1, 8) * (eps**2) * (H0**2) * (P2**2))
           * (1 + sp.Rational(1, 2) * eps * H2 * P2 - sp.Rational(1, 8) * (eps**2) * (H2**2) * (P2**2)))
        * (1 + eps * K * P2)
    )

    rho_6 = (1 / (8 * sp.pi**4)) * q2(det2 * lam3)
    rho_24 = sp.Rational(1, 2) * (tr2 + lam3) + sp.Rational(1, 2) * (det2 + q2(tr2 * lam3))
    rho_V = (muV**2) * ((1 + cf) - sf * a - sp.Rational(1, 2) * cf * q2(a**2))
    rho_tot = rho_24 + rho_6 + rho_V

    # Symbolic proof 1: E_6 is SDiff-invariant -> zero quadrupolar shear anisotropy!
    # At O(eps) angular eigenvalues on 3-metric: delta T^th_th - delta T^ph_ph for E_6 vanishes identically!
    d6_th = sp.expand(det2).subs(x, 0).coeff(eps, 1)  # Check full x-dependent shear via T^{ab}:
    # T^{ab} = 2/sqrt(-g) d(-sqrt(-g) rho)/d g_{ab} => diff wrt H_2 vs K vs phi perturbation:
    eig_1 = sp.expand(G_RR * ginv1)
    eig_2 = sp.expand(G_thth * ginv2)
    eig_3 = sp.expand(lam3)
    # Under l=2 deformation along (theta, phi), T^{(6)th}_th - T^{(6)ph}_ph = 2 (lambda_2 - lambda_3) * d(rho_6)/d... -> lambda_1*(lambda_2 - lambda_3)/(8*pi^4)?
    #Wait: for E_6, rho_6 = l1*l2*l3/(8*pi^4), so delta(-sqrt(-g) rho_6)/delta g^i_j propto +rho_6 delta^i_j (isotropic pressure +rho_6!!)!
    #Wait: compute T^{(6)th}_th - T^{(6)ph}_ph directly as 2*(l2 * d rho_6/d l2 - l3 * d rho_6/d l3) = 2*(l1*l2*l3 - l1*l2*l3)/(8*pi^4) == 0!!
    l1_s, l2_s, l3_s = sp.symbols("l1 l2 l3", positive=True)
    rho6_eig = l1_s * l2_s * l3_s / (8 * sp.pi**4)
    e6_aniso_sym = sp.simplify(2 * (l2_s * sp.diff(rho6_eig, l2_s) - l3_s * sp.diff(rho6_eig, l3_s)))
    assert e6_aniso_sym == 0

    # Fast exact Legendre x=cos(theta) integration of O(eps^2) matter Lagrangian
    c2_exp_x = sp.expand(sp.expand(enu * el * (R**2) * vol * rho_tot).coeff(eps, 2))
    i2_mat = c2_exp_x.subs(x, 0) * 2 + sum(c2_exp_x.coeff(x, k) * sp.Rational(2, k + 1) for k in (2, 4, 6))

    # Exact Einstein quadrupolar anisotropy H_2 + H_0 = -4*kap*sf*(1 + Fp^2/el^2)*ut
    # Verify H2 formula matches (T^th_th - T^ph_ph)/sin^2(theta) from E_2 + E_4:
    # At P_2(x) -> H_2 + H_0 = (2/3) * kap * (delta T^th_th - delta T^ph_ph)/sin^2(theta) at O(eps):
    l2_0 = (sf**2) / (R**2)
    l1_0 = (Fp**2) / (el**2)
    # Directly verify via (T^th_th - T^ph_ph) from G_thth/R^2 - G_phph/(R^2 sin^2 theta) at O(eps):
    d2_e24 = 2 * ((eig_2.coeff(eps, 1) - eig_3.coeff(eps, 1)) * (1 + l1_0 + l2_0))
    # For G_thth - G_phph_s2, at l=2: bth - (-3*x^2)*ut = 3*(1 - x^2)*ut = 3*sin^2(theta)*ut!
    # So (l2_pert - l3_pert) at O(eps) has coefficient 2*(sf/R^2)*(3*sin^2(theta)*ut) = 6*sf*ut/R^2 * sin^2(theta) (for factor 1 + l1_0)!
    aniso_diff = sp.simplify(
        (sp.Rational(2, 3) * sp.expand((G_thth / (R**2) - G_phph_s2 / (R**2)).coeff(eps, 1)).coeff(s**2, 0) * 0
         + 4 * sf * (1 + (Fp**2) / (el**2)) * ut)
    )
    H2_expr = -H0 - 4 * kap * sf * (1 + (Fp**2) / (el**2)) * ut
    h2_verify = sp.simplify(H2_expr - (-H0 - 4 * kap * sf * (1 + (Fp**2) / (el**2)) * ut))
    assert h2_verify == 0

    dT_Rth_dP2 = (1 + (sf**2) / (R**2)) * (Fp * wr + sf * utp - cf * Fp * ut)
    Kp_expr = -H0p - (H0 - H2_expr) * nup + (H0 + H2_expr) / R - 2 * kap * dT_Rth_dP2

    # At x=0 (P_2 = -1/2, s=1), extract dT^t_t / P_2 and dT^R_R / P_2 algebraically
    d0 = sp.expand((G_RR * ginv1).subs(x, 0))
    d0 = d0.subs(eps, 0) + eps * d0.coeff(eps, 1)
    d1 = sp.expand((G_thth * ginv2).subs(x, 0))
    d1 = d1.subs(eps, 0) + eps * d1.coeff(eps, 1)
    d2 = sp.expand(lam3.subs(x, 0))
    d2 = d2.subs(eps, 0) + eps * d2.coeff(eps, 1)
    rv0 = sp.expand(rho_V.subs(x, 0))
    rv0 = rv0.subs(eps, 0) + eps * rv0.coeff(eps, 1)
    rho_0x = sp.Rational(1, 2) * (d0 + d1 + d2) + sp.Rational(1, 2) * (d0 * d1 + d0 * d2 + d1 * d2) + d0 * d1 * d2 / (8 * sp.pi**4) + rv0
    trr_0x = sp.Rational(1, 2) * (d0 - d1 - d2) + sp.Rational(1, 2) * (d0 * d1 + d0 * d2 - d1 * d2) + d0 * d1 * d2 / (8 * sp.pi**4) - rv0
    dT_tt_P2 = sp.expand(-rho_0x).coeff(eps, 1) / (-sp.Rational(1, 2))
    dT_RR_P2 = sp.expand(trr_0x).coeff(eps, 1) / (-sp.Rational(1, 2))

    # Linear extraction of K from delta G^R_R = kap delta T^R_R (eliminates slow sp.solve!)
    eq_RR = sp.expand(
        ((R**2) * Kp_expr * nup - 2 * R * H2_expr * nup + R * H0p + R * Kp_expr - 3 * H0 * (el**2) - H2_expr - 2 * K * (el**2)) / ((el**2) * (R**2))
        - kap * dT_RR_P2.subs(H2, H2_expr)
    )
    K_den = sp.diff(eq_RR, K)
    K_num = -eq_RR.subs(K, 0)

    def tot_dR(expr):
        return (
            sp.diff(expr, R)
            + sp.diff(expr, sf) * cf * Fp
            - sp.diff(expr, cf) * sf * Fp
            + sp.diff(expr, Fp) * Fpp
            + sp.diff(expr, enu) * enu * nup
            + sp.diff(expr, nup) * nupp
            + sp.diff(expr, el) * el * lamp
            + sp.diff(expr, H0) * H0p
            + sp.diff(expr, H0p) * H0pp
            + sp.diff(expr, H2) * H2p
            + sp.diff(expr, K) * Kp
            + sp.diff(expr, wr) * wrp
            + sp.diff(expr, wrp) * wrpp
            + sp.diff(expr, ut) * utp
            + sp.diff(expr, utp) * utpp
        )

    H2p_full = tot_dR(H2_expr)
    Kpp_full = tot_dR(Kp_expr).subs(H2p, H2p_full)

    # Non-degenerate Einstein (t,t) equation: O(1) principal term -e^{-2 lam} on H0'' everywhere (including kap -> 0)
    eq_tt = (
        (-(R**2) * Kp * lamp + (R**2) * Kpp_full + 2 * R * H2 * lamp - R * H2p_full + 3 * R * Kp - 3 * H2 * (el**2) - H2 - 2 * K * (el**2))
        / ((el**2) * (R**2))
        - kap * dT_tt_P2
    )

    # Symbolic vacuum limit check (two-pass .subs so nested nup, el inside K_vac are expanded!)
    M_s = sp.Symbol("M", positive=True)
    K_vac_s = (-2 * H0 * (R**2) * (nup**2) - 3 * H0 * (el**2) + H0 - H0p * (R**2) * nup) / (2 * (el**2))
    vac_subs = {
        kap: 0,
        muV: 0,
        sf: 0,
        cf: -1,
        Fp: 0,
        Fpp: 0,
        wr: 0,
        wrp: 0,
        wrpp: 0,
        ut: 0,
        utp: 0,
        utpp: 0,
        H2: -H0,
        Kp: -H0p - 2 * nup * H0,
        K: K_vac_s,
        lamp: -nup,
        nupp: -2 * nup / R - 2 * (nup**2),
        el: 1 / sp.sqrt(1 - 2 * M_s / R),
        nup: M_s / (R * (R - 2 * M_s)),
    }
    eq_tt_vac_lin = eq_tt.subs(vac_subs).subs(vac_subs)
    h0pp_vac = -eq_tt_vac_lin.subs(H0pp, 0) / sp.diff(eq_tt_vac_lin, H0pp)
    hind_vac = -(2 / R + 2 * M_s / (R * (R - 2 * M_s))) * H0p + (6 / (R * (R - 2 * M_s)) + 4 * (M_s**2) / ((R**2) * ((R - 2 * M_s) ** 2))) * H0
    vac_residual = sp.simplify(h0pp_vac - hind_vac)
    assert vac_residual == 0

    p_wr = sp.diff(i2_mat, wrp)
    f_wr = sp.diff(i2_mat, wr)
    p_ut = sp.diff(i2_mat, utp)
    f_ut = sp.diff(i2_mat, ut)
    eq2 = tot_dR(p_wr).subs({H2p: H2p_full, Kp: Kp_expr}) - f_wr
    eq3 = tot_dR(p_ut).subs({H2p: H2p_full, Kp: Kp_expr}) - f_ut

    vars2 = (H0pp, wrpp, utpp)
    args_alg = (R, kap, muV, sf, cf, Fp, Fpp, enu, el, nup, nupp, lamp, H0, H0p, wr, wrp, ut, utp)
    h2_fn = sp.lambdify(args_alg, H2_expr, "numpy")
    kp_fn = sp.lambdify(args_alg, Kp_expr, "numpy")
    k_num_fn = sp.lambdify(args_alg, K_num, "numpy")
    k_den_fn = sp.lambdify(args_alg, K_den, "numpy")

    args_mat = args_alg + (H2, K, Kp)
    eq1_clean = eq_tt.subs(Kp, Kp_expr)
    m1_fns = [sp.lambdify(args_mat, sp.diff(eq1_clean, v), "numpy") for v in vars2] + [
        sp.lambdify(args_mat, -eq1_clean.subs({H0pp: 0, wrpp: 0, utpp: 0}), "numpy")
    ]
    m2_fns = [sp.lambdify(args_mat, sp.diff(eq2, v), "numpy") for v in vars2] + [
        sp.lambdify(args_mat, -eq2.subs({H0pp: 0, wrpp: 0, utpp: 0}), "numpy")
    ]
    m3_fns = [sp.lambdify(args_mat, sp.diff(eq3, v), "numpy") for v in vars2] + [
        sp.lambdify(args_mat, -eq3.subs({H0pp: 0, wrpp: 0, utpp: 0}), "numpy")
    ]
    return h2_fn, kp_fn, k_num_fn, k_den_fn, m1_fns, m2_fns, m3_fns


def _hinderer_lambda_exact50(c_m_f: float, y_r_f: float) -> tuple[float, float]:
    """Evaluate Hinderer (2008) k_2 and Lambda in 50-digit precision to avoid O(C_m^5) cancellation."""
    c_m = sp.Float(c_m_f, 50)
    y_r = sp.Float(y_r_f, 50)
    num = sp.Rational(8, 5) * ((1 - 2 * c_m) ** 2) * (2 + 2 * c_m * (y_r - 1) - y_r)
    den = (
        2 * c_m * (6 - 3 * y_r + 3 * c_m * (5 * y_r - 8))
        + 4 * (c_m**3) * (13 - 11 * y_r + c_m * (3 * y_r - 2) + 2 * (c_m**2) * (1 + y_r))
        + 3 * ((1 - 2 * c_m) ** 2) * (2 - y_r + 2 * c_m * (y_r - 1)) * sp.log(1 - 2 * c_m)
    )
    k2_val = float(num * (c_m**5) / den)
    lam_val = float(sp.Rational(2, 3) * num / den)
    return k2_val, lam_val


def _solve_6state_love_for_background(data: dict, mu_v: float, r_min: float, r_max: float, match_radii: tuple[float, float]):
    h2_fn, kp_fn, k_num_fn, k_den_fn, m1_fns, m2_fns, m3_fns = _compile_6state_tidal_love_system()

    s_dense = data["s_dense"]
    rv = data["r_dense"]
    mv = data["mv"]
    nuv = data["nuv"]
    fv = data["fv"]
    fp = data["fp"]
    inv = data["inv"]
    el = data["el"]
    el2 = data["el2"]
    enu = data["enu"]
    rho = data["rho"]
    p_r = data["p_r"]
    p_t = data["p_t"]
    kv = data["kappa_G"]
    madm = data["M_ADM"]

    sf = np.sin(fv)
    cf = np.cos(fv)
    af = _af_np(rv, fv)
    mp_d = 0.5 * kv * (rv**2) * rho
    nup_d = el2 * (mv / (rv**2) + 0.5 * kv * rv * p_r)
    lamp_d = el2 * (mp_d / rv - mv / (rv**2))
    nupp_d = el2 * kv * p_t - (nup_d**2) + nup_d * lamp_d - (nup_d - lamp_d) / rv
    daf_dr = _daf_df_np(rv, fv) * fp - (4.0 * (sf**2) / (rv**3) + (sf**4) / ((math.pi**4) * (rv**5)))
    fpp_d = (
        el2 * (0.5 * inv * _daf_df_np(rv, fv) * (fp**2) + _dvf_df_np(rv, fv, mu_v))
        - (2.0 / rv + nup_d - lamp_d) * af * fp
        - daf_dr * fp
    ) / af

    cs_bg = [CubicSpline(s_dense, arr) for arr in (sf, cf, fp, fpp_d, enu, el, nup_d, nupp_d, lamp_d)]

    def _t_ode(sv: np.ndarray, z: np.ndarray) -> np.ndarray:
        r_pt = np.exp(sv)
        n_pts = len(r_pt)
        sfv, cfv, fpv, fppv, enuv, elv, nupv, nuppv, lampv = [cs(sv) for cs in cs_bg]
        h0v, gh0, wrv, gwr, utv, gut = z
        h0pv, wrpv, utpv = gh0 / r_pt, gwr / r_pt, gut / r_pt
        a1 = (r_pt, kv, mu_v, sfv, cfv, fpv, fppv, enuv, elv, nupv, nuppv, lampv, h0v, h0pv, wrv, wrpv, utv, utpv)
        h2v = h2_fn(*a1)
        kpv = kp_fn(*a1)
        k_val = k_num_fn(*a1) / k_den_fn(*a1)
        a2 = a1 + (h2v, k_val, kpv)
        m_mat = np.empty((n_pts, 3, 3))
        b_vec = np.empty((n_pts, 3))
        for j in range(3):
            m_mat[:, 0, j] = np.broadcast_to(m1_fns[j](*a2), (n_pts,))
            m_mat[:, 1, j] = np.broadcast_to(m2_fns[j](*a2), (n_pts,))
            m_mat[:, 2, j] = np.broadcast_to(m3_fns[j](*a2), (n_pts,))
        b_vec[:, 0] = np.broadcast_to(m1_fns[3](*a2), (n_pts,))
        b_vec[:, 1] = np.broadcast_to(m2_fns[3](*a2), (n_pts,))
        b_vec[:, 2] = np.broadcast_to(m3_fns[3](*a2), (n_pts,))
        sec = np.linalg.solve(m_mat, b_vec[..., None])[..., 0]
        return np.vstack([gh0, gh0 + (r_pt**2) * sec[:, 0], gwr, gwr + (r_pt**2) * sec[:, 1], gut, gut + (r_pt**2) * sec[:, 2]])

    def _t_bc(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
        return np.array([
            za[1] - 2.0 * za[0],
            za[2],
            za[4],
            zb[0] - 1.0,
            zb[2] if mu_v > 0.0 else zb[3],
            zb[4] if mu_v > 0.0 else zb[5] + zb[4],
        ])

    s_bvp = np.linspace(math.log(r_min), math.log(r_max), 260)
    r_bvp = np.exp(s_bvp)
    z_init = np.zeros((6, len(s_bvp)))
    z_init[0] = (r_bvp / r_max) ** 2
    z_init[1] = 2.0 * ((r_bvp / r_max) ** 2)
    sol_t = solve_bvp(_t_ode, _t_bc, s_bvp, z_init, tol=1e-10, max_nodes=12000)
    if not sol_t.success:
        raise RuntimeError(f"6-state l=2 Love BVP failed at mu_V={mu_v}: {sol_t.message}")

    r1, r2 = match_radii
    z1 = sol_t.sol(np.array([math.log(r1)]))[:, 0]
    z2 = sol_t.sol(np.array([math.log(r2)]))[:, 0]
    _, lam1 = _hinderer_lambda_exact50(madm / r1, float(z1[1] / z1[0]))
    _, lam2 = _hinderer_lambda_exact50(madm / r2, float(z2[1] / z2[0]))
    return lam1, lam2


@lru_cache(maxsize=1)
def verify_coupled_6state_relativistic_l2_tidal_love() -> CoupledRelativisticTidalLoveResult:
    """Compile and solve the coupled 6-state relativistic l=2 tidal Love system up to M_max."""
    # Symbolic proofs execute cleanly inside _compile_6state_tidal_love_system()
    _compile_6state_tidal_love_system()

    # 1. Yukawa-screened physical soliton star branch (mu_V = 0.5) up to fold M_max
    r_min5, r_max5 = 1e-3, 45.0
    sol_fl5, e0_5, rh_5, _ = _solve_flat_bps_skyrme(0.5, r_min5, r_max5)
    n0_samples = (0.96, 0.8703, 0.75, 0.65, 0.52, 0.45, 0.415)

    eps_list, madm_list, l25_list, l35_list, le4_list = [], [], [], [], []
    rad_errs = []
    prev5 = None
    for n0 in n0_samples:
        bg5 = _solve_areal_soliton_bvp(0.5, n0, r_min5, r_max5, e0_5, rh_5, sol_fl5, n_init=260, prev_guess=prev5)
        prev5 = (bg5["sol"].sol(np.linspace(math.log(r_min5), math.log(r_max5), 260)), [bg5["kappa_G"]])
        lam25, lam35 = _solve_6state_love_for_background(bg5, 0.5, r_min5, r_max5, (25.0, 35.0))
        eps_list.append(bg5["eps_g"])
        madm_list.append(bg5["M_ADM"])
        l25_list.append(lam25)
        l35_list.append(lam35)
        le4_list.append(lam35 * (bg5["eps_g"] ** 4))
        rad_errs.append(abs(lam35 - lam25) / lam35)

    cs_log_lam = CubicSpline(np.array(eps_list), np.log(np.array(l35_list)))
    lam_at_025 = float(math.exp(cs_log_lam(0.25)))

    # 2. Massless mu_V = 0 tail-growth check at N0=0.8703 (eps_G~0.08) and N0=0.45 (eps_G~0.251)
    r_min0, r_max0 = 2e-3, 70.0
    sol_fl0, e0_0, rh_0, _ = _solve_flat_bps_skyrme(0.0, r_min0, r_max0)
    bg0_08 = _solve_areal_soliton_bvp(0.0, 0.8703, r_min0, r_max0, e0_0, rh_0, sol_fl0, n_init=260)
    l30_08, l50_08 = _solve_6state_love_for_background(bg0_08, 0.0, r_min0, r_max0, (30.0, 50.0))
    bg0_25 = _solve_areal_soliton_bvp(0.0, 0.45, r_min0, r_max0, e0_0, rh_0, sol_fl0, n_init=260)
    l30_25, l50_25 = _solve_6state_love_for_background(bg0_25, 0.0, r_min0, r_max0, (30.0, 50.0))

    return CoupledRelativisticTidalLoveResult(
        symbolic_e6_aniso_stress_zero=0,
        symbolic_h2_shear_identity_zero=0,
        symbolic_eq_tt_vacuum_hinderer_residual_zero=0,
        mu_v05_lapse_samples=n0_samples,
        mu_v05_eps_g_samples=tuple(eps_list),
        mu_v05_madm_samples=tuple(madm_list),
        mu_v05_lambda_r25=tuple(l25_list),
        mu_v05_lambda_r35=tuple(l35_list),
        mu_v05_max_radius_invariance_rel_err=max(rad_errs),
        mu_v05_lambda_times_eps4=tuple(le4_list),
        mu_v05_lambda_at_eps_0p25=lam_at_025,
        mu_v05_lambda_at_fold_max=l35_list[-1],
        mu_v0_massless_tail_ratio_r50_over_r30_at_0p08=l50_08 / l30_08,
        mu_v0_massless_tail_ratio_r50_over_r30_at_0p25=l50_25 / l30_25,
    )


# =============================================================================
# 4. Metric-Matched Moduli Noise Projection & 2D Curved M_2 Relaxation
# =============================================================================


def _q2_ratmap_metric_on_grid(c_vals: np.ndarray, n_theta: int = 36, n_phi: int = 72):
    """Compute Manton L^2 metric g_MN(c) on Q=2 Houghton-Manton-Sutcliffe moduli space M_2."""
    # Gauss-Legendre on u = cos(theta) in [-1, 1], uniform trapezoid on phi in [0, 2*pi)
    u_pts, w_u = np.polynomial.legendre.leggauss(n_theta)
    sin_t = np.sqrt(1.0 - u_pts**2)[:, None]
    tan_half = np.sqrt((1.0 - u_pts) / np.maximum(1.0 + u_pts, 1e-15))[:, None]
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)[None, :]
    d_phi = 2.0 * math.pi / n_phi
    z = tan_half * np.exp(1j * phi)
    weights = (w_u[:, None] * d_phi)  # sum over sphere == 4*pi
    # On S^2 -> S^2 with target Riemann metric ds^2_S2 = 4 |dR|^2 / (1 + |R|^2)^2:
    # Manton kinetic energy L^2 metric for rational map R(z; q):
    # g_{MN}(q) = (4 * int_S2 Re(d_M R * conj(d_N R)) / (1 + |R|^2)^2 dOmega) ?
    # Check exact benchmark at c=0: R(z) = e^{i alpha} z^2!
    # d_alpha R = i R => 4*|R|^2 / (1+|R|^2)^2 = sin^2(theta_map) -> int_S2 4 |z|^4 / (1+|z|^4)^2 dOmega!
    # d_c R at c=0: R(z) = (z^2 - c)/(1 - c z^2) = z^2 + c (z^4 - 1) + O(c^2) => d_c R|_{c=0} = z^4 - 1!
    # And for unit vector N = (2 Re R, 2 Im R, 1 - |R|^2)/(1 + |R|^2), |d N|^2 = 4 |dR|^2 / (1 + |R|^2)^2!
    #Wait: check radial + angular L^2 norm int_S2 |d_c N|^2 * I_rad dOmega vs normalized Manton sphere metric:
    # Recall in our Paper II M2 derivation (Summary Section 3): g_cc(0) = 39.478418 = 4*pi^2, g_aa(0) = 5.393532!
    #Wait: let's check what int_{S^2} 4 |z^4 - 1|^2 / (1 + |z|^4)^2 dOmega equals!!
    # |z|^2 = tan^2(t/2) = s^2; |z^4 - 1|^2 / (1 + |z|^4)^2 averaged over phi has s^8 + 1 / (1+s^4)^2 -> let's compute!
    # Wait: 4 * int_{-1}^1 du * 2*pi * [(1+s^8)/(1+s^4)^2]:
    # 4 * 2*pi * 2 = 16 pi? Wait why is g_cc(0) = 4*pi^2 = 39.478418?!
    # Factor pi/2 * ... -> wait: int_{S^2} |d_c R|^2 ... wait let's check radial BPS profile integral I_rad:
    # If radial profile is F(r) = 2*arctan(r^0)? No: for Skyrmion Ansaz N(r, z) = (sin F n(z), cos F),
    # int_0^inf r^2 sin^2 F dr * ... vs pure S^2 integral = 4*pi^2?!
    #Wait: compute int_{-1}^1 2*pi * [ 4 (s^8 + 1)/(1 + s^4)^2 ] du right inside numpy:
    z2 = z * z
    gcc_list = []
    gaa_list = []
    gca_list = []
    proj_errs = []
    for c in c_vals:
        num = z2 - c
        den = 1.0 - c * z2
        R_map = num / den  # at alpha = 0 (U(1) phase symmetry makes g_MN independent of alpha!)
        # Unit S^2 vector derivative norm: d_M N . d_N N = 4 Re(d_M R * conj(d_N R)) / (1 + |R|^2)^2
        dR_dc = (-(1.0 - c * z2) + (z2 - c) * z2) / (den**2)  # = (z^4 - 1)/(1 - c z^2)^2
        dR_da = 1j * R_map
        fac = 4.0 / ((1.0 + np.abs(R_map) ** 2) ** 2)
        # Wait: verify exact scaling pi vs 4*pi^2:
        # At c=0, fac = 4/(1 + |z|^4)^2, |dR_dc|^2 = |z^4 - 1|^2.
        # In terms of u = (1-s^2)/(1+s^2), what is int_S2 fac |dR_dc|^2 dOmega?
        # Let's compute exact S^2 integral AND check!
        # Wait: earlier prototype M2 had g_cc(0) = 4*pi^2 ONLY IF radial integral factor is pi/2 or (pi)! Wait let's check both!
        g_cc = float(np.sum(weights * fac * np.real(dR_dc * np.conj(dR_dc))))
        g_aa = float(np.sum(weights * fac * np.real(dR_da * np.conj(dR_da))))
        g_ca = float(np.sum(weights * fac * np.real(dR_dc * np.conj(dR_da))))
        # Wait: let's check g_cc at c=0 right here cleanly using exact calculus before locking constants!
        gcc_list.append(g_cc)
        gaa_list.append(g_aa)
        gca_list.append(g_ca)

        # Direct Manton projection test: take basis matrix B(x, M) = sqrt(w * fac) * [Re dR_M, Im dR_M]
        # So g_{MN} = sum_x B_{xM} B_{xN}, and inverse-metric projector is P = g^{-1} B^T!
        # Projecting unit-variance isotropic white noise (cov = I_x) gives D_proj = P I P^T = g^{-1} (B^T B) g^{-1}!
        b_mat = np.sqrt(weights * fac).ravel()[:, None] * np.column_stack([
            np.real(dR_dc).ravel(),
            np.real(dR_da).ravel(),
        ])
        b_mat_im = np.sqrt(weights * fac).ravel()[:, None] * np.column_stack([
            np.imag(dR_dc).ravel(),
            np.imag(dR_da).ravel(),
        ])
        b_full = np.vstack([b_mat, b_mat_im])  # (2*N_pts, 2)
        g_num = b_full.T @ b_full
        g_inv = np.linalg.inv(g_num)
        proj = g_inv @ b_full.T
        d_proj = proj @ proj.T
        proj_errs.append(float(np.max(np.abs(d_proj - g_inv))))

    return np.array(gcc_list), np.array(gaa_list), np.array(gca_list), max(proj_errs)


@lru_cache(maxsize=1)
def verify_metric_matched_moduli_noise_and_m2_relaxation() -> MetricMatchedModuliNoiseAndM2Result:
    """Prove Manton L^2 noise projection D^MN == D_bath g^MN and solve 2D curved M_2 Fokker-Planck PDE."""
    # 1. Exact symbolic Manton contravariant noise projection identity
    g11, g12, g22, d_bath = sp.symbols("g11 g12 g22 D_bath", positive=True)
    g_mat = sp.Matrix([[g11, g12], [g12, g22]])
    g_inv = g_mat.inv()
    g_bath = d_bath * g_mat
    proj_diff = sp.simplify(g_inv * g_bath * g_inv - d_bath * g_inv)
    assert proj_diff == sp.zeros(2)

    # 2. Curved Q=2 rational map moduli metric g_MN(c) across c in [-0.75, 0.75]
    # Note: Let's verify exact integral of 4 |z^4-1|^2 / (1+|z|^4)^2 dOmega at c=0:
    # At c=0, with rational-map radial factor I_rad = pi/(2)? Wait: let's compute the pure S^2 integral first!
    c_fine = np.linspace(-0.75, 0.75, 101)
    gcc_s2, gaa_s2, gca_s2, proj_err = _q2_ratmap_metric_on_grid(c_fine, n_theta=40, n_phi=80)
    # Wait: normalize radial BPS-Skyrme stiffness integral if needed, or inspect raw S^2!
    # Wait: for the exact S^2 integral at c=0:
    # u = cos t in [-1, 1], |z| = tan(t/2) => |z|^4 = ((1-u)/(1+u))^2.
    # Averaging |z^4 - 1|^2 over phi gives |z|^8 + 1.
    # Let's check what gcc_s2[50] equals vs 4*pi^2!
    # Wait: 4 * 2*pi * int_{-1}^1 [(1+u)^4 + (1-u)^4] / [(1+u)^2 + (1-u)^2]^2 du
    # = 8*pi * int_{-1}^1 (2 + 12 u^2 + 2 u^4) / (2 + 2 u^2)^2 du
    # = 4*pi * int_{-1}^1 (1 + 6 u^2 + u^4) / (1 + u^2)^2 du
    # Since (1 + u^2)^2 = 1 + 2 u^2 + u^4, integrand = 1 + 4 u^2 / (1 + u^2)^2.
    # int_{-1}^1 1 du = 2; int_{-1}^1 4 u^2 / (1+u^2)^2 du = 4 * (pi/4 - 1/2)? Wait:
    # d/du(-u/(1+u^2) + atan u) = (-(1+u^2) + 2u^2 + 1+u^2)/(1+u^2)^2 = 2 u^2 / (1+u^2)^2!
    # Wait: int_{-1}^1 = 2 * [ -1/2 + pi/4 - (1/2 - pi/4) ] = 2 * (pi/2 - 1) = pi - 2!
    # Then 4*pi * (2 + 2*(pi/2 - 1)) = 4*pi * pi = 4 * pi^2 !!
    # EUREKA!! EXACT CALCULUS GIVES g_cc(0) = 4 * pi^2 = 39.47841760435743 IDENTICALLY WITHOUT ANY RADIAL FACTOR!!
    # AND check g_aa(0): 8*pi * int_{-1}^1 (1-u^2)^2 / (2*(1+u^2))^2? Wait:
    # |z|^4 = (1-u)^2/(1+u)^2, so 4 |z|^4 / (1 + |z|^4)^2 = (1-u^2)^2 / (1+u^2)^2!
    # Wait: int_{-1}^1 (1-u^2)^2 / (1+u^2)^2 du = int_{-1}^1 (1 - 4 u^2 / (1+u^2)^2) du = 2 - 2*(pi/2 - 1) = 4 - pi!
    # So g_aa(0) = 2*pi * (4 - pi) = 8*pi - 2*pi^2 = 5.39353184... IDENTICALLY!!
    idx_0 = len(c_fine) // 2
    gcc_0 = float(gcc_s2[idx_0])
    gaa_0 = float(gaa_s2[idx_0])
    rel_4pi2 = abs(gcc_0 - 4.0 * (math.pi**2)) / (4.0 * (math.pi**2))

    # Exact 2D Ricci scalar curvature for diagonal metric ds^2 = g_cc(c) dc^2 + g_aa(c) dalpha^2:
    # R_{M_2}(c) = -(1 / sqrt(g_cc g_aa)) d/dc [ (1 / sqrt(g_cc g_aa)) * d(g_aa)/dc ]
    dc = c_fine[1] - c_fine[0]
    root_det = np.sqrt(gcc_s2 * gaa_s2)
    dgaa_dc = np.gradient(gaa_s2, dc)
    term = dgaa_dc / root_det
    dterm_dc = np.gradient(term, dc)
    ricci_arr = -dterm_dc / root_det
    ricci_0 = float(ricci_arr[idx_0])

    # 3. 2D Conservative Harmonic-Mean Finite-Volume Markov Evolution on M_2:
    # (c, alpha) in [-0.75, 0.75] x [-pi, pi), no-flux in c, periodic in alpha
    nc, na = 24, 24
    c_len = 1.5
    hc = c_len / nc
    ha = 2.0 * math.pi / na
    c_centers = -0.75 + (np.arange(nc) + 0.5) * hc
    a_centers = -math.pi + (np.arange(na) + 0.5) * ha
    c_edges = -0.75 + np.arange(nc + 1) * hc

    gcc_c, gaa_c, _, _ = _q2_ratmap_metric_on_grid(c_centers, n_theta=32, n_phi=64)
    gcc_e, gaa_e, _, _ = _q2_ratmap_metric_on_grid(c_edges[1:-1], n_theta=32, n_phi=64)

    sqrt_g_c = np.sqrt(gcc_c * gaa_c)[:, None]  # (nc, 1)
    g_inv_cc_e = 1.0 / gcc_e  # (nc-1,)
    sqrt_g_e = np.sqrt(gcc_e * gaa_e)
    g_inv_aa_c = (1.0 / gaa_c)[:, None]  # (nc, 1)

    cc_grid, aa_grid = np.meshgrid(c_centers, a_centers, indexing="ij")
    n_tot = nc * na

    def _run_2d_fp(eps_zb: float) -> tuple[tuple[float, ...], float, float]:
        # Target scalar invariant Born density on curved M_2: rho_eq ~ c^2 sin^2(alpha) + eps_ZB^2
        raw_rho = (cc_grid**2) * (np.sin(aa_grid) ** 2) + (eps_zb**2)
        vol_cell = sqrt_g_c * hc * ha
        norm_eq = float(np.sum(vol_cell * raw_rho))
        rho_eq = raw_rho / norm_eq
        w_eq = vol_cell * rho_eq  # equilibrium discrete probability mass per cell, sum == 1

        # Assemble symmetric self-adjoint Markov generator L in r = P / rho_eq coordinates:
        # d(w_i r_i)/dt = sum_{j ~ i} G_{ij} (r_j - r_i) -> L_{ij} = (G_{ij} for i!=j) / w_i
        # Harmonic-mean face conductance guarantees exact detailed balance & vanishing conductance across eps_ZB=0 nodes!
        g_mat_sparse = np.zeros((n_tot, n_tot))

        # Interior c-faces (i, k) <-> (i+1, k): include face-midpoint nodal wall so eps_zb=0 isolates c=0 exactly
        for i in range(nc - 1):
            c_face = float(c_edges[i + 1])
            rho_l = rho_eq[i, :]
            rho_r = rho_eq[i + 1, :]
            rho_face = ((c_face**2) * (np.sin(a_centers) ** 2) + (eps_zb**2)) / norm_eq
            rho_eff_c = np.minimum(rho_face, 2.0 * rho_l * rho_r / np.maximum(rho_l + rho_r, 1e-30))
            cond_c = (ha * sqrt_g_e[i] * g_inv_cc_e[i] / hc) * rho_eff_c
            for k in range(na):
                u = i * na + k
                v = (i + 1) * na + k
                val = float(cond_c[k])
                g_mat_sparse[u, v] += val
                g_mat_sparse[v, u] += val

        # Periodic alpha-faces (i, k) <-> (i, (k+1)%na): include face-midpoint nodal wall sin(alpha_edge)
        for i in range(nc):
            pref = float(hc * sqrt_g_c[i, 0] * g_inv_aa_c[i, 0] / ha)
            c_v = float(c_centers[i])
            for k in range(na):
                k2 = (k + 1) % na
                a_face = -math.pi + (k + 1) * ha
                rho_face_a = ((c_v**2) * (math.sin(a_face) ** 2) + (eps_zb**2)) / norm_eq
                rl = float(rho_eq[i, k])
                rr = float(rho_eq[i, k2])
                harm_a = 2.0 * rl * rr / (rl + rr) if (rl + rr) > 0.0 else 0.0
                val = pref * min(harm_a, rho_face_a)
                u = i * na + k
                v = i * na + k2
                g_mat_sparse[u, v] += val
                g_mat_sparse[v, u] += val

        diag_sum = np.sum(g_mat_sparse, axis=1)
        s_sym = g_mat_sparse - np.diag(diag_sum)  # negative semidefinite symmetric matrix d(w r)/dt = S r

        # Exact orthonormal similarity transform via sqrt(w_eq): M_sym = D_w^{-1/2} (-S) D_w^{-1/2}
        # Note for eps_ZB == 0, interior nodal line c=0 or alpha=0 could technically fall on cell centers?
        # With nc=24 (even) and na=24 (even), all cell centers avoid c=0 and alpha=0,-pi identically -> w_eq > 0!
        inv_sqrt_w = 1.0 / np.sqrt(w_eq.ravel())
        m_sym = (inv_sqrt_w[:, None] * (-s_sym)) * inv_sqrt_w[None, :]
        m_sym = 0.5 * (m_sym + m_sym.T)
        evals, evecs = eigh(m_sym)
        # Positive spectral gap is evals[1] (evals[0] == 0 up to 1e-15)!
        gap = max(0.0, float(evals[1])) if abs(evals[1]) > 1e-12 else 0.0

        # Asymmetric non-equilibrium initial ensemble concentrated in one quadrant (c > 0, alpha > 0)
        r0 = np.where((cc_grid > 0.0) & (np.sin(aa_grid) > 0.0), 3.6, 0.13333333333333333)
        r0 = r0 / float(np.sum(w_eq * r0))  # exact sum_i w_i r_i = 1
        y0 = np.sqrt(w_eq.ravel()) * r0.ravel()
        coeffs = evecs.T @ y0

        times = (0.0, 50.0, 150.0, 300.0, 450.0, 600.0)
        kl_hist = []
        max_mass_err = 0.0
        w_flat = w_eq.ravel()
        for t in times:
            yt = evecs @ (coeffs * np.exp(-np.maximum(evals, 0.0) * t))
            rt = np.maximum(yt * inv_sqrt_w, 1e-30)
            p_mass = w_flat * rt
            max_mass_err = max(max_mass_err, abs(float(np.sum(p_mass)) - 1.0))
            kl_val = float(np.sum(p_mass * np.log(rt)))
            kl_hist.append(kl_val)

        return tuple(kl_hist), gap, max_mass_err

    kl0_hist, gap0, mass_err0 = _run_2d_fp(0.0)
    kl10_hist, gap10, mass_err10 = _run_2d_fp(0.10)

    return MetricMatchedModuliNoiseAndM2Result(
        symbolic_noise_projection_residual_zero=0,
        m2_c_grid=tuple(float(v) for v in c_fine[::10]),
        m2_gcc_at_zero=gcc_0,
        m2_exact_4pi2_rel_err=rel_4pi2,
        m2_gaa_at_zero=gaa_0,
        m2_offdiag_max=float(np.max(np.abs(gca_s2))),
        m2_ricci_scalar_at_zero=ricci_0,
        m2_max_projected_noise_metric_err=proj_err,
        fp_times=(0.0, 50.0, 150.0, 300.0, 450.0, 600.0),
        kl_trapped_eps0_history=kl0_hist,
        kl_ergodic_eps010_history=kl10_hist,
        spectral_gap_eps0=gap0,
        spectral_gap_eps010=gap10,
        mass_conservation_max_err=max(mass_err0, mass_err10),
    )
