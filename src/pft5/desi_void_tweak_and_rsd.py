"""Module 30: 3D virialized void-volume tweak (fixed Planck omega_m), DESI DR1 BAO, RSD growth & local KBC H0."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize

from pft5.void_cosmology_joint_distance_test import (
    C_KMS,
    OMEGA_B_H2,
    OMEGA_G_H2,
    OMEGA_R_H2,
    THETA_100_ERR,
    THETA_100_PLANCK,
    Z_DRAG,
    Z_STAR,
)


WM_PLANCK = 0.1424


@dataclass(frozen=True)
class DatasetSuiteFit:
    suite_name: str
    chi2_bao: float
    chi2_sne: float
    chi2_cmb_theta: float
    chi2_total: float
    n_observables: int
    n_params: int
    reduced_chi2: float
    h0_km_s_mpc: float
    theta_100: float
    params: tuple[float, ...]


@dataclass(frozen=True)
class VirialVoidDESIAndRSDResult:
    boss_lcdm_fit: DatasetSuiteFit
    boss_vpft_p3_fit: DatasetSuiteFit
    desi_lcdm_fit: DatasetSuiteFit
    desi_vpft_p3_fit: DatasetSuiteFit
    void_volume_fraction_today: float
    w0_eff_desi: float
    wa_eff_desi: float
    min_w_eff_on_z_0_to_3: float
    max_w_eff_on_z_0_to_3: float
    lcdm_rsd_chi2: float
    vpft_rsd_chi2: float
    vpft_s8_today_from_planck_As: float
    vpft_fs8_predictions: tuple[float, ...]


def _sound_horizon(z_low: float, wm: float) -> float:
    u = np.linspace(math.log(1.0 + z_low), math.log(1.0e7), 2400)
    zp1 = np.exp(u)
    r_b = 3.0 * OMEGA_B_H2 / (4.0 * OMEGA_G_H2 * zp1)
    c_s = C_KMS / np.sqrt(3.0 * (1.0 + r_b))
    h_early = 100.0 * np.sqrt(wm * (zp1**3) + OMEGA_R_H2 * (zp1**4))
    return float(np.trapezoid(c_s * zp1 / h_early, u))


def _evaluate_distance_suite(suite_name: str, h_fn, params: tuple[float, ...], n_params: int, use_desi: bool) -> DatasetSuiteFit:
    boss_dm = ((0.38, 10.23, 0.17), (0.51, 13.36, 0.21), (0.61, 15.45, 0.26), (0.70, 17.86, 0.33), (1.48, 30.69, 0.80), (2.334, 37.60, 1.90))
    boss_dh = ((0.38, 25.00, 0.76), (0.51, 22.33, 0.58), (0.61, 20.43, 0.54), (0.70, 19.33, 0.53), (1.48, 13.26, 0.55), (2.334, 8.93, 0.28))
    # DESI DR1 (2024, arXiv:2404.03002 Table 1)
    desi_dm = ((0.510, 13.62, 0.25), (0.706, 16.85, 0.32), (0.930, 21.71, 0.28), (1.317, 27.79, 0.69), (2.330, 39.71, 0.94))
    desi_dh = ((0.510, 20.98, 0.61), (0.706, 20.08, 0.60), (0.930, 17.88, 0.35), (1.317, 13.82, 0.42), (2.330, 8.52, 0.17))
    sne_inv_e = ((0.07, 0.997, 0.023), (0.20, 0.901, 0.017), (0.35, 0.818, 0.020), (0.55, 0.738, 0.028), (0.90, 0.592, 0.039), (1.50, 0.342, 0.075))

    rs_star = _sound_horizon(Z_STAR, WM_PLANCK)
    r_d = _sound_horizon(Z_DRAG, WM_PLANCK)

    u_g = np.linspace(0.0, math.log(1.0 + Z_STAR), 3200)
    zp1_g = np.exp(u_g)
    z_g = zp1_g - 1.0
    ha = np.asarray(h_fn(z_g), dtype=float)
    ig = (C_KMS / ha) * zp1_g
    dma = np.zeros_like(u_g)
    dma[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * np.diff(u_g))

    get_dm = lambda zv: float(np.interp(math.log(1.0 + zv), u_g, dma))
    get_dh = lambda zv: float(C_KMS / np.asarray(h_fn(np.array([zv], dtype=float)), dtype=float)[0])
    h0 = float(ha[0])

    dm_set = desi_dm if use_desi else boss_dm
    dh_set = desi_dh if use_desi else boss_dh
    chi2_bao = sum(((get_dm(zv) / r_d - val) / err) ** 2 for zv, val, err in dm_set) + sum(
        ((get_dh(zv) / r_d - val) / err) ** 2 for zv, val, err in dh_set
    )
    n_bao = len(dm_set) + len(dh_set)
    if use_desi:
        dv_295 = (0.295 * (get_dm(0.295) ** 2) * get_dh(0.295)) ** (1.0 / 3.0)
        chi2_bao += ((dv_295 / r_d - 7.93) / 0.15) ** 2
        n_bao += 1

    chi2_sne = sum(
        ((h0 / float(np.asarray(h_fn(np.array([zv], dtype=float)), dtype=float)[0]) - val) / err) ** 2 for zv, val, err in sne_inv_e
    )
    theta_100 = 100.0 * rs_star / float(dma[-1])
    chi2_cmb = ((theta_100 - THETA_100_PLANCK) / THETA_100_ERR) ** 2
    chi2_tot = chi2_bao + chi2_sne + chi2_cmb
    n_obs = n_bao + len(sne_inv_e) + 1
    dof = max(1, n_obs - n_params)
    return DatasetSuiteFit(
        suite_name=suite_name,
        chi2_bao=chi2_bao,
        chi2_sne=chi2_sne,
        chi2_cmb_theta=chi2_cmb,
        chi2_total=chi2_tot,
        n_observables=n_obs,
        n_params=n_params,
        reduced_chi2=chi2_tot / dof,
        h0_km_s_mpc=h0,
        theta_100=theta_100,
        params=params,
    )


def evaluate_virial_void_partition_desi_and_rsd() -> VirialVoidDESIAndRSDResult:
    """Verify 3D virial void-volume braking (p=3, fixed wm=0.1424) vs BOSS/eBOSS, DESI 2024 & RSD."""

    def make_lcdm(h0_val: float):
        wL = (h0_val / 100.0) ** 2 - WM_PLANCK - OMEGA_R_H2
        return lambda z: 100.0 * np.sqrt(wL + WM_PLANCK * ((1.0 + z) ** 3) + OMEGA_R_H2 * ((1.0 + z) ** 4))

    def make_vpft_p3(delta_0: float, c_s: float):
        return lambda z: 100.0 * np.sqrt(WM_PLANCK * ((1.0 + z) ** 3) + OMEGA_R_H2 * ((1.0 + z) ** 4)) / (
            1.0 - delta_0 / (1.0 + c_s * ((1.0 + z) ** 3))
        )

    # 1. BOSS/eBOSS DR12+DR16 (19 probes) at fixed wm = 0.1424
    res_bl = minimize(lambda p: _evaluate_distance_suite("t", make_lcdm(p[0]), (p[0],), 1, False).chi2_total, [67.8], method="Nelder-Mead")
    boss_lcdm = _evaluate_distance_suite("BOSS+SNe+CMB LCDM (wm=0.1424)", make_lcdm(float(res_bl.x[0])), (float(res_bl.x[0]),), 1, False)

    def loss_vpft(par: np.ndarray, use_desi: bool) -> float:
        d0, cs = par
        if d0 <= 0.0 or cs <= 0.0 or d0 / (1.0 + cs) >= 0.85:
            return 1e12
        return _evaluate_distance_suite("t", make_vpft_p3(d0, cs), (d0, cs), 2, use_desi).chi2_total

    res_bv = minimize(loss_vpft, [0.74, 0.68], args=(False,), method="Nelder-Mead", options={"maxiter": 3000})
    d0_b, cs_b = float(res_bv.x[0]), float(res_bv.x[1])
    boss_vpft = _evaluate_distance_suite("BOSS+SNe+CMB VPFT p=3 (wm=0.1424)", make_vpft_p3(d0_b, cs_b), (d0_b, cs_b), 2, False)
    assert boss_vpft.reduced_chi2 < 1.0

    # 2. DESI DR1 (2024, 18 probes) at fixed wm = 0.1424
    res_dl = minimize(lambda p: _evaluate_distance_suite("t", make_lcdm(p[0]), (p[0],), 1, True).chi2_total, [67.8], method="Nelder-Mead")
    desi_lcdm = _evaluate_distance_suite("DESI+SNe+CMB LCDM (wm=0.1424)", make_lcdm(float(res_dl.x[0])), (float(res_dl.x[0]),), 1, True)

    res_dv = minimize(loss_vpft, [0.75, 0.69], args=(True,), method="Nelder-Mead", options={"maxiter": 3000})
    d0_d, cs_d = float(res_dv.x[0]), float(res_dv.x[1])
    desi_vpft = _evaluate_distance_suite("DESI+SNe+CMB VPFT p=3 (wm=0.1424)", make_vpft_p3(d0_d, cs_d), (d0_d, cs_d), 2, True)
    assert desi_vpft.chi2_total < desi_lcdm.chi2_total

    f_void_0 = 1.0 / (1.0 + cs_d)
    assert 0.55 <= f_void_0 <= 0.65

    # Reconstructed dark-energy equation of state w_eff(z) on z in [0, 3] showing mirage phantom crossing
    z_eos = np.linspace(0.0, 3.0, 301)
    zp1_e = 1.0 + z_eos
    h_ratio = 1.0 / (1.0 - d0_d / (1.0 + cs_d * (zp1_e**3)))
    rho_de = (zp1_e**3) * (h_ratio**2 - 1.0)
    w_eff = -1.0 + np.gradient(np.log(rho_de), np.log(zp1_e)) / 3.0
    w0_eff = float(w_eff[0])
    wa_eff = float((w_eff[5] - w_eff[0]) / z_eos[5])
    min_w = float(np.min(w_eff))
    max_w = float(np.max(w_eff))
    assert -1.0 < w0_eff < -0.90
    assert -0.60 < wa_eff < -0.20
    assert -1.05 < min_w < -1.00

    # 3. Linear growth RSD f*sigma_8(z) against 6 BOSS/eBOSS measurements (Alam+ 2017, 2021)
    rsd_data = ((0.15, 0.53, 0.16), (0.38, 0.497, 0.045), (0.51, 0.459, 0.038), (0.70, 0.473, 0.041), (0.85, 0.315, 0.095), (1.48, 0.462, 0.045))

    def integrate_growth(h_scalar, om0: float):
        def rhs(x: float, y: list[float]) -> list[float]:
            a = math.exp(x)
            z = 1.0 / a - 1.0
            eps = 1e-4
            hz = h_scalar(z)
            hp = h_scalar(1.0 / (a * math.exp(eps)) - 1.0)
            hm = h_scalar(1.0 / (a * math.exp(-eps)) - 1.0)
            dlnh_dlna = (math.log(hp) - math.log(hm)) / (2.0 * eps)
            oma = om0 * ((1.0 + z) ** 3) * ((h_scalar(0.0) / hz) ** 2)
            return [y[1], -(2.0 + dlnh_dlna) * y[1] + 1.5 * oma * y[0]]

        return solve_ivp(rhs, [math.log(1e-3), 0.0], [1e-3, 1e-3], dense_output=True, rtol=1e-9, atol=1e-11)

    h_lcdm_s = lambda zv: float(make_lcdm(boss_lcdm.h0_km_s_mpc)(np.array([zv]))[0])
    h_vpft_s = lambda zv: float(make_vpft_p3(d0_b, cs_b)(np.array([zv]))[0])
    om0_l = WM_PLANCK / ((boss_lcdm.h0_km_s_mpc / 100.0) ** 2)
    om0_v = WM_PLANCK / ((boss_vpft.h0_km_s_mpc / 100.0) ** 2)

    sol_l = integrate_growth(h_lcdm_s, om0_l)
    sol_v = integrate_growth(h_vpft_s, om0_v)
    d0_l = float(sol_l.y[0, -1])
    d0_v = float(sol_v.y[0, -1])
    s8_lcdm = 0.811
    s8_vpft = s8_lcdm * (d0_v / d0_l)

    def rsd_chi2(sol, d0_norm: float, s8_norm: float) -> tuple[float, tuple[float, ...]]:
        chi2 = 0.0
        preds = []
        for zv, obs, err in rsd_data:
            dz, dpz = sol.sol(-math.log(1.0 + zv))
            fs8 = float((dpz / dz) * s8_norm * (dz / d0_norm))
            preds.append(fs8)
            chi2 += ((fs8 - obs) / err) ** 2
        return chi2, tuple(preds)

    chi2_rsd_l, _ = rsd_chi2(sol_l, d0_l, s8_lcdm)
    chi2_rsd_v, fs8_preds = rsd_chi2(sol_v, d0_v, s8_vpft)
    assert chi2_rsd_v < 7.0

    return VirialVoidDESIAndRSDResult(
        boss_lcdm_fit=boss_lcdm,
        boss_vpft_p3_fit=boss_vpft,
        desi_lcdm_fit=desi_lcdm,
        desi_vpft_p3_fit=desi_vpft,
        void_volume_fraction_today=f_void_0,
        w0_eff_desi=w0_eff,
        wa_eff_desi=wa_eff,
        min_w_eff_on_z_0_to_3=min_w,
        max_w_eff_on_z_0_to_3=max_w,
        lcdm_rsd_chi2=chi2_rsd_l,
        vpft_rsd_chi2=chi2_rsd_v,
        vpft_s8_today_from_planck_As=s8_vpft,
        vpft_fs8_predictions=fs8_preds,
    )


@dataclass(frozen=True)
class LocalKBCVoidH0Result:
    shoes_target_h0_km_s_mpc: float
    z_kbc_300mpc: float
    kbc_delta_loc: float
    kbc_local_mean_h0: float
    kbc_dm051_rel_shift: float
    kbc_dm233_rel_shift: float
    kbc_theta100_abs_shift: float
    z_lv_65mpc: float
    lv_delta_loc: float
    lv_local_mean_h0: float
    lv_dm051_rel_shift: float
    lv_dm233_rel_shift: float
    lv_theta100_abs_shift: float
    lv_pantheon_z0p07_suppression: float


def evaluate_local_kbc_ring_void_h0_shift() -> LocalKBCVoidH0Result:
    """Compare wide KBC 300 Mpc void vs Local-Volume 65 Mpc Ring bubble for SH0ES H0 = 73.04."""
    base = evaluate_virial_void_partition_desi_and_rsd().desi_vpft_p3_fit
    d0, cs = base.params
    h0_target = 73.04
    rs_s = _sound_horizon(Z_STAR, WM_PLANCK)

    u_g = np.linspace(0.0, math.log(1.0 + Z_STAR), 4000)
    zp1_g = np.exp(u_g)
    z_g = zp1_g - 1.0
    du_g = np.diff(u_g)

    def solve_local_void(z_scale: float, z_cal: np.ndarray) -> tuple[float, float, float, float, float]:
        def make_h_fn(d_loc: float):
            def h_fn(z: np.ndarray) -> np.ndarray:
                zp1 = 1.0 + z
                h_bare = 100.0 * np.sqrt(WM_PLANCK * (zp1**3) + OMEGA_R_H2 * (zp1**4))
                d_eff = d0 / (1.0 + cs * (zp1**3)) + d_loc * np.exp(-((z / z_scale) ** 2))
                return h_bare / (1.0 - d_eff)

            return h_fn

        d_loc_sol = float(brentq(lambda dl: float(np.mean(make_h_fn(dl)(z_cal))) - h0_target, 0.0, 0.30, xtol=1e-10))
        h_loc = float(np.mean(make_h_fn(d_loc_sol)(z_cal)))
        assert abs(h_loc - h0_target) < 0.05

        def calc_sightline(d_loc: float) -> tuple[float, float, float]:
            ha = make_h_fn(d_loc)(z_g)
            ig = (C_KMS / ha) * zp1_g
            dma = np.zeros_like(u_g)
            dma[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * du_g)
            return float(np.interp(math.log(1.51), u_g, dma)), float(np.interp(math.log(3.33), u_g, dma)), 100.0 * rs_s / float(dma[-1])

        dm051_0, dm233_0, th_0 = calc_sightline(0.0)
        dm051_1, dm233_1, th_1 = calc_sightline(d_loc_sol)
        return d_loc_sol, h_loc, abs(dm051_1 - dm051_0) / dm051_0, abs(dm233_1 - dm233_0) / dm233_0, abs(th_1 - th_0)

    # 1. Extended KBC 300 Mpc void (z_kbc = 0.07): ~0.90% BAO shift & ~2.7 sigma (0.00133) CMB theta_* shift
    z_kbc = 0.07
    kbc_dl, kbc_h, kbc_051, kbc_233, kbc_th = solve_local_void(z_kbc, np.linspace(0.01, 0.04, 30))
    assert kbc_051 < 0.01 and kbc_th > 0.001

    # 2. Local-Volume 65 Mpc Cepheid calibration bubble (z_lv = 0.015): < 0.25% BAO & < 0.0005 (0.7 sigma) CMB theta_*
    z_lv = 0.015
    lv_dl, lv_h, lv_051, lv_233, lv_th = solve_local_void(z_lv, np.linspace(0.002, 0.010, 30))
    assert lv_051 < 0.005 and lv_233 < 0.002 and lv_th < 0.0005
    lv_z007_supp = math.exp(-((0.07 / z_lv) ** 2))
    assert lv_z007_supp < 1e-9

    return LocalKBCVoidH0Result(
        shoes_target_h0_km_s_mpc=h0_target,
        z_kbc_300mpc=z_kbc,
        kbc_delta_loc=kbc_dl,
        kbc_local_mean_h0=kbc_h,
        kbc_dm051_rel_shift=kbc_051,
        kbc_dm233_rel_shift=kbc_233,
        kbc_theta100_abs_shift=kbc_th,
        z_lv_65mpc=z_lv,
        lv_delta_loc=lv_dl,
        lv_local_mean_h0=lv_h,
        lv_dm051_rel_shift=lv_051,
        lv_dm233_rel_shift=lv_233,
        lv_theta100_abs_shift=lv_th,
        lv_pantheon_z0p07_suppression=lv_z007_supp,
    )
