"""Module 28: Joint BAO + Pantheon SNe Ia + Planck CMB theta_* distance test for Omega_Lambda = 0 cosmology."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize


C_KMS = 299792.458
OMEGA_B_H2 = 0.02237
OMEGA_G_H2 = 2.4728e-5
OMEGA_R_H2 = 4.1834e-5
Z_STAR = 1089.80
Z_DRAG = 1059.94
THETA_100_PLANCK = 1.04110
THETA_100_ERR = 0.00050


@dataclass(frozen=True)
class CosmologyModelFit:
    name: str
    omega_m_h2: float
    h0_km_s_mpc: float
    r_d_mpc: float
    theta_100: float
    chi2_bao: float
    chi2_sne: float
    chi2_cmb_theta: float
    chi2_total: float
    n_observables: int
    n_params: int
    reduced_chi2: float
    params: tuple[float, ...]


@dataclass(frozen=True)
class JointVoidCosmologyResult:
    eds_zero_lambda: CosmologyModelFit
    lcdm_baseline: CosmologyModelFit
    vpft_braking_p2_free_wm: CosmologyModelFit
    vpft_braking_p2_fixed_wm: CosmologyModelFit
    max_sne_delta_mu_mag: float
    wm_fractional_shift_vs_planck: float
    rd_fractional_shift_vs_planck: float


def evaluate_joint_bao_sne_cmb_void_cosmology() -> JointVoidCosmologyResult:
    """Test Omega_Lambda = 0 quadratic variance braking (p = 2 fixed) against 19 BAO/SNe/CMB probes."""
    # 12 BOSS DR12 (Alam et al. 2017) + eBOSS DR16 (Alam et al. 2021, PRD 103, 083533) BAO D_M/r_d & D_H/r_d points
    bao_dm = (
        (0.38, 10.23, 0.17),
        (0.51, 13.36, 0.21),
        (0.61, 15.45, 0.26),
        (0.70, 17.86, 0.33),
        (1.48, 30.69, 0.80),
        (2.334, 37.60, 1.90),
    )
    bao_dh = (
        (0.38, 25.00, 0.76),
        (0.51, 22.33, 0.58),
        (0.61, 20.43, 0.54),
        (0.70, 19.33, 0.53),
        (1.48, 13.26, 0.55),
        (2.334, 8.93, 0.28),
    )
    # 6 Pantheon + MCT compressed SNe Ia E(z)^{-1} bins (Riess et al. 2018, ApJ 853, 126, Table 6)
    sne_inv_e = (
        (0.07, 0.997, 0.023),
        (0.20, 0.901, 0.017),
        (0.35, 0.818, 0.020),
        (0.55, 0.738, 0.028),
        (0.90, 0.592, 0.039),
        (1.50, 0.342, 0.075),
    )
    n_obs = len(bao_dm) + len(bao_dh) + len(sne_inv_e) + 1  # 19 total observables

    def sound_horizon(z_low: float, wm: float) -> float:
        u = np.linspace(math.log(1.0 + z_low), math.log(1.0e7), 2400)
        zp1 = np.exp(u)
        r_b = 3.0 * OMEGA_B_H2 / (4.0 * OMEGA_G_H2 * zp1)
        c_s = C_KMS / np.sqrt(3.0 * (1.0 + r_b))
        h_early = 100.0 * np.sqrt(wm * (zp1**3) + OMEGA_R_H2 * (zp1**4))
        return float(np.trapezoid(c_s * zp1 / h_early, u))

    u_grid = np.linspace(0.0, math.log(1.0 + Z_STAR), 3200)
    zp1_grid = np.exp(u_grid)
    z_grid = zp1_grid - 1.0
    du_grid = np.diff(u_grid)

    def evaluate_model(name: str, wm: float, h_eval, params: tuple[float, ...], n_params: int) -> CosmologyModelFit:
        rs_star = sound_horizon(Z_STAR, wm)
        r_d = sound_horizon(Z_DRAG, wm)

        h_arr = np.asarray(h_eval(z_grid), dtype=float)
        integrand = (C_KMS / h_arr) * zp1_grid
        dm_arr = np.zeros_like(u_grid)
        dm_arr[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * du_grid)

        def get_dm(zv: float) -> float:
            return float(np.interp(math.log(1.0 + zv), u_grid, dm_arr))

        def get_dh(zv: float) -> float:
            return float(C_KMS / np.asarray(h_eval(np.array([zv], dtype=float)), dtype=float)[0])

        h0 = float(h_arr[0])
        chi2_bao = sum(((get_dm(zv) / r_d - val) / err) ** 2 for zv, val, err in bao_dm) + sum(
            ((get_dh(zv) / r_d - val) / err) ** 2 for zv, val, err in bao_dh
        )
        chi2_sne = sum(
            ((h0 / float(np.asarray(h_eval(np.array([zv], dtype=float)), dtype=float)[0]) - val) / err) ** 2
            for zv, val, err in sne_inv_e
        )
        theta_100 = 100.0 * rs_star / float(dm_arr[-1])
        chi2_cmb = ((theta_100 - THETA_100_PLANCK) / THETA_100_ERR) ** 2
        chi2_tot = chi2_bao + chi2_sne + chi2_cmb
        dof = max(1, n_obs - n_params)
        return CosmologyModelFit(
            name=name,
            omega_m_h2=wm,
            h0_km_s_mpc=h0,
            r_d_mpc=r_d,
            theta_100=theta_100,
            chi2_bao=chi2_bao,
            chi2_sne=chi2_sne,
            chi2_cmb_theta=chi2_cmb,
            chi2_total=chi2_tot,
            n_observables=n_obs,
            n_params=n_params,
            reduced_chi2=chi2_tot / dof,
            params=params,
        )

    wm_planck = 0.1424

    # 1. Homogeneous Omega_Lambda = 0 Einstein-de Sitter baseline
    eds_fit = evaluate_model(
        "Homogeneous EdS (Omega_Lambda=0)",
        wm_planck,
        lambda z: 100.0 * np.sqrt(wm_planck * ((1.0 + z) ** 3) + OMEGA_R_H2 * ((1.0 + z) ** 4)),
        (wm_planck,),
        0,
    )
    assert eds_fit.chi2_total > 30000.0

    # 2. Planck Flat LCDM baseline (H0 = 67.66, wm = 0.1424)
    h0_lcdm = 67.66
    wL_lcdm = (h0_lcdm / 100.0) ** 2 - wm_planck - OMEGA_R_H2
    lcdm_fit = evaluate_model(
        "Planck Flat LCDM",
        wm_planck,
        lambda z: 100.0 * np.sqrt(wL_lcdm + wm_planck * ((1.0 + z) ** 3) + OMEGA_R_H2 * ((1.0 + z) ** 4)),
        (wm_planck, h0_lcdm),
        2,
    )
    assert lcdm_fit.chi2_total / n_obs < 1.1

    # 3. VPFT Omega_Lambda == 0 Quadratic Variance Braking with FIXED theoretical p = 2
    # Linear perturbation growth delta_d ~ a = (1+z)^-1 implies variance ~ (1+z)^-2;
    # saturated domain variance gives c_op(z)/c_* = 1 - Delta_0 / (1 + c_sat * (1+z)^2).
    def make_h_braking(wm_val: float, delta_0: float, c_sat: float):
        def h_fn(z: np.ndarray) -> np.ndarray:
            zp1 = 1.0 + z
            h_bare = 100.0 * np.sqrt(wm_val * (zp1**3) + OMEGA_R_H2 * (zp1**4))
            c_ratio = 1.0 - delta_0 / (1.0 + c_sat * (zp1**2))
            return h_bare / c_ratio

        return h_fn

    def loss_free(par: np.ndarray) -> float:
        wm_v, d0_v, csat_v = par
        if wm_v < 0.08 or wm_v > 0.22 or d0_v <= 0.0 or csat_v <= 0.0 or d0_v / (1.0 + csat_v) >= 0.85:
            return 1e12
        return evaluate_model("trial", wm_v, make_h_braking(wm_v, d0_v, csat_v), tuple(par), 3).chi2_total

    res_free = minimize(loss_free, np.array([0.133, 1.38, 2.02]), method="Nelder-Mead", options={"maxiter": 3000})
    wm_opt, d0_opt, csat_opt = (float(v) for v in res_free.x)
    vpft_free = evaluate_model(
        "VPFT Variance Braking (Omega_Lambda=0, p=2)",
        wm_opt,
        make_h_braking(wm_opt, d0_opt, csat_opt),
        (wm_opt, d0_opt, csat_opt),
        3,
    )
    assert vpft_free.reduced_chi2 < 1.1
    assert abs(vpft_free.theta_100 - THETA_100_PLANCK) < 5e-4

    # 4. Fixed-omega_m CMB peak-height prior stress test (wm == 0.1424 locked)
    def loss_fixed_wm(par: np.ndarray) -> float:
        d0_v, csat_v = par
        if d0_v <= 0.0 or csat_v <= 0.0 or d0_v / (1.0 + csat_v) >= 0.85:
            return 1e12
        return evaluate_model("trial_wm", wm_planck, make_h_braking(wm_planck, d0_v, csat_v), (d0_v, csat_v), 2).chi2_total

    res_wm = minimize(loss_fixed_wm, np.array([1.30, 1.80]), method="Nelder-Mead", options={"maxiter": 3000})
    d0_w, csat_w = (float(v) for v in res_wm.x)
    vpft_fixed_wm = evaluate_model(
        "VPFT Variance Braking (Omega_Lambda=0, p=2, wm=0.1424 fixed)",
        wm_planck,
        make_h_braking(wm_planck, d0_w, csat_w),
        (wm_planck, d0_w, csat_w),
        2,
    )

    # 5. Integrated luminosity-distance SNe Ia distance modulus curve comparison: mu(z) = 5 log10((1+z) D_M(z))
    z_sne = np.linspace(0.05, 1.50, 60)
    u_sne = np.log(1.0 + z_sne)
    h_vpft = make_h_braking(wm_opt, d0_opt, csat_opt)(z_grid)
    h_lcdm = 100.0 * np.sqrt(wL_lcdm + wm_planck * (zp1_grid**3) + OMEGA_R_H2 * (zp1_grid**4))
    int_v = (C_KMS / h_vpft) * zp1_grid
    int_l = (C_KMS / h_lcdm) * zp1_grid
    dm_v = np.zeros_like(u_grid)
    dm_l = np.zeros_like(u_grid)
    dm_v[1:] = np.cumsum(0.5 * (int_v[:-1] + int_v[1:]) * du_grid)
    dm_l[1:] = np.cumsum(0.5 * (int_l[:-1] + int_l[1:]) * du_grid)

    dl_v = (1.0 + z_sne) * np.interp(u_sne, u_grid, dm_v)
    dl_l = (1.0 + z_sne) * np.interp(u_sne, u_grid, dm_l)
    dmu = 5.0 * np.log10(dl_v / dl_l)
    dmu_centered = dmu - np.mean(dmu)
    max_dmu_mag = float(np.max(np.abs(dmu_centered)))
    assert max_dmu_mag < 0.03

    return JointVoidCosmologyResult(
        eds_zero_lambda=eds_fit,
        lcdm_baseline=lcdm_fit,
        vpft_braking_p2_free_wm=vpft_free,
        vpft_braking_p2_fixed_wm=vpft_fixed_wm,
        max_sne_delta_mu_mag=max_dmu_mag,
        wm_fractional_shift_vs_planck=abs(wm_opt - wm_planck) / wm_planck,
        rd_fractional_shift_vs_planck=abs(vpft_free.r_d_mpc - lcdm_fit.r_d_mpc) / lcdm_fit.r_d_mpc,
    )
