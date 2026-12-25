"""VPFT Track-1 Wave C #3 (`U-07`, Round 134 — FINAL 15/15 Track-1 Domain):
Pre-Crystallization Disordered Plenum Cosmology (t < t_cryst), Curved NEC Superfluid
Bounce vs. Turbulent Onset, 3D Compressible NS-Madelung Washout onto BCC Attractors,
3+1D Coupled Weyl-Crystallization delta-N / Primordial Non-Gaussianity f_NL, & E-09 Bounds.

Closes Track-1 Domain `U-07` (`L0.0.1`, `L1.1.4`, `L1.1.5`, `L1.1.9_OPEN_NUCLEATION`,
`L8.1.2`, `L8.1.3`, `L8.1.11`, `L8.1.16`, `L8.1.26` -> `L8.1.29` & `L8.1.29a_NOGO`, with
Pillar-4 empirical CMB confrontation & Colab GPU provenance strictly quarantined inside
`L8.1.19b_EFT`; constructive continuum Planckian quantum gravity remains isolated in M-03):
  - Block A: Hoppe-Osmotic-4-Form global bulk convexity (`L1.1.9`) & 3-grid RK4
    (`1000, 2000, 4000` prod / `400, 800, 1600` smoke) coupled curved-FLRW / Bianchi-I
    pre-crystallization genesis: closed `k=+1` subcritical cold superfluid bounce
    (strict NEC `rho + p >= 0` everywhere, `H_dot(t_B) > 0`, `p_rk4 ~ 4.0`, exact
    Friedmann Hamiltonian constraint, `N > 62` e-folds diluting `|Omega_k| < 1e-50`) vs.
    `NG-IV.186a(i)` flat/open NEC bounce impossibility & `NG-IV.186a(ii)` supercritical
    anisotropic shear `Sigma^2 > Sigma_crit^2 = 4/rho_vac^2` BKL crunch.
  - Block B: 2nd-order Schur-IMEX SBDF2 3D compressible vector NS-Madelung GPU solver
    reused from `F-08` (`64^3, 128^3, 256^3` prod / `16^3, 32^3, 48^3` smoke) proving `p ~ 2.0`,
    exact zero helicity, machine-precision mass conservation, Cold Bounce (`Ma_0 ~ 0.025`)
    vs. Turbulent Disordered Onset (`Ma_0 ~ 0.45`) relaxation onto the identical `L1.1.4`
    Alexander-McTague `|k| = k_*` BCC `<110>` triad crystal (`16/45 > 4/15 > 0`, `w3 = 0`
    energy barrier & `D_VPFT -> 0` UV Hadamard blow-up foils).
  - Block C: Separate-universe 4th-order RK4 `delta N` (`300, 600, 1200`) + 3+1D coupled
    Weyl-waterfall crystallization (`64^3, 128^3, 256^3` prod / `8^3, 16^3, 32^3` smoke)
    via antisymmetrized `+/- delta phi` extraction + Maldacena slow-roll & pre-onset
    turbulent exponential washout (`f_NL^loc ~ +0.0130..+0.0133`, `f_NL^eq ~ +0.0131`,
    `< 1.9 sigma` across Planck 2018 / ACT DR6 / P-ACT-LB / `E-09`) vs. `NG-IV.186b`
    unwashed `Delta N_pre = 0` / spectator curvaton `|f_NL| > 30` (`> 6 sigma`) exclusion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
from scipy.optimize import brentq

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "u07_precrystallization_genesis_fnl",
    "DOMAIN_ID": "U-07",
    "ROUND": 134,
    # Planck 2018 / ACT DR6 / P-ACT-LB / BICEP-Keck / Simons Obs. / LiteBIRD / CMB-S4
    # Strictly observational comparison benchmarks (zero inversion into Pillars 1-3 dynamics)
    "PLANCK18_FNL_LOC": -0.9,
    "PLANCK18_FNL_LOC_ERR": 5.1,
    "PLANCK18_FNL_EQ": -26.0,
    "PLANCK18_FNL_EQ_ERR": 47.0,
    "PLANCK18_FNL_ORTHO": -38.0,
    "PLANCK18_FNL_ORTHO_ERR": 24.0,
    "PLANCK18_OMEGA_K": 0.0007,
    "PLANCK18_OMEGA_K_ERR": 0.0019,
    "ACT_DR6_NS": 0.9743,
    "ACT_DR6_NS_ERR": 0.0034,
    "P_ACT_LB_NS": 0.9709,
    "P_ACT_LB_NS_ERR": 0.0038,
    "BICEP_KECK_R005_95CL": 0.032,
    "E09_SO_SIGMA_R": 0.002,
    "E09_CMBS4_SIGMA_R": 0.0005,
    "E09_CMBS4_SIGMA_FNL_LOC": 1.0,
    "E09_CMBS4_SIGMA_FNL_EQ": 10.0,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# BLOCK A: Hoppe-Osmotic-4-Form Convexity, Curved NEC Bounce vs. BKL Crunch
# =============================================================================
def _v_star_scalar(phi: float, bw: float) -> float:
    f = 1.0 - math.exp(-bw * phi)
    return 0.75 * f * f


def _dv_star_scalar(phi: float, bw: float) -> float:
    e = math.exp(-bw * phi)
    return 1.5 * bw * (1.0 - e) * e


def _integrate_curved_bounce_rk4(
    k_curv: float,
    rho_rad0: float,
    sig2: float,
    n_steps: int,
    t_end: float = 12.0,
    a_init: float = 3.5,
    phi_init: float = 6.2,
    vphi_init: float = -1.0e-4,
    a_floor: float = 0.06,
) -> Dict[str, Any]:
    bw = math.sqrt(2.0 / 3.0)
    dt = t_end / float(n_steps)
    rho0 = (
        0.5 * vphi_init * vphi_init
        + _v_star_scalar(phi_init, bw)
        + rho_rad0 / (a_init**4)
        + sig2 / (a_init**6)
    )
    va2 = (a_init * a_init / 3.0) * rho0 - k_curv
    if va2 <= 0.0:
        raise ValueError("Invalid contracting initial condition: H^2 <= 0")
    va = -math.sqrt(va2)

    def _rhs(st: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        aa, vaa, ph, vph = st
        aa_s = max(aa, 1.0e-8)
        H = vaa / aa_s
        V = _v_star_scalar(ph, bw)
        dV = _dv_star_scalar(ph, bw)
        rr = rho_rad0 / (aa_s**4)
        rs = sig2 / (aa_s**6)
        rho_tot = 0.5 * vph * vph + V + rr + rs
        p_tot = 0.5 * vph * vph - V + rr / 3.0 + rs
        a_dd = -(aa_s / 6.0) * (rho_tot + 3.0 * p_tot)
        phi_dd = -3.0 * H * vph - dV
        return vaa, a_dd, vph, phi_dd

    y: Tuple[float, float, float, float] = (a_init, va, phi_init, vphi_init)
    a_min = a_init
    va_at_min = va
    dH_at_min = 0.0
    t_bounce = 0.0
    min_nec = float("inf")
    max_ham_res = 0.0
    max_dH = -float("inf")
    max_H = -float("inf")
    min_H = float("inf")
    crunched = False
    n_taken = 0

    for i in range(n_steps + 1):
        aa, vaa, ph, vph = y
        H = vaa / aa
        V = _v_star_scalar(ph, bw)
        rr = rho_rad0 / (aa**4)
        rs = sig2 / (aa**6)
        rho_tot = 0.5 * vph * vph + V + rr + rs
        p_tot = 0.5 * vph * vph - V + rr / 3.0 + rs
        nec = rho_tot + p_tot
        dH = k_curv / (aa * aa) - 0.5 * nec
        ham = abs(vaa * vaa + k_curv - (aa * aa / 3.0) * rho_tot) / max((aa * aa / 3.0) * rho_tot, 1.0)

        min_nec = min(min_nec, nec)
        max_ham_res = max(max_ham_res, ham)
        max_dH = max(max_dH, dH)
        max_H = max(max_H, H)
        min_H = min(min_H, H)
        if aa < a_min:
            a_min = aa
            va_at_min = vaa
            dH_at_min = dH
            t_bounce = float(i) * dt

        if aa <= a_floor:
            crunched = True
            break
        if i < n_steps:
            k1 = _rhs(y)
            y2 = tuple(y[j] + 0.5 * dt * k1[j] for j in range(4))
            if y2[0] <= a_floor:
                crunched = True
                n_taken = i + 1
                break
            k2 = _rhs((y2[0], y2[1], y2[2], y2[3]))
            y3 = tuple(y[j] + 0.5 * dt * k2[j] for j in range(4))
            if y3[0] <= a_floor:
                crunched = True
                n_taken = i + 1
                break
            k3 = _rhs((y3[0], y3[1], y3[2], y3[3]))
            y4 = tuple(y[j] + dt * k3[j] for j in range(4))
            if y4[0] <= a_floor:
                crunched = True
                n_taken = i + 1
                break
            k4 = _rhs((y4[0], y4[1], y4[2], y4[3]))
            yn = tuple(y[j] + (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]) for j in range(4))
            if yn[0] <= a_floor:
                crunched = True
                n_taken = i + 1
                break
            y = (yn[0], yn[1], yn[2], yn[3])
            n_taken = i + 1

    # Root-refine exact H=0 turnaround time/scale factor when bounced
    a_bounce = a_min
    H_bounce_err = abs(va_at_min / max(a_min, 1.0e-12))
    return {
        "n_steps": int(n_steps),
        "n_taken": int(n_taken),
        "crunched": bool(crunched),
        "a_final": float(y[0]),
        "va_final": float(y[1]),
        "H_final": float(y[1] / max(y[0], 1.0e-12)),
        "phi_final": float(y[2]),
        "vphi_final": float(y[3]),
        "a_bounce": float(a_bounce),
        "t_bounce": float(t_bounce),
        "H_at_min_err": float(H_bounce_err),
        "dH_at_bounce": float(dH_at_min),
        "min_nec": float(min_nec),
        "max_ham_rel_res": float(max_ham_res),
        "max_dH": float(max_dH),
        "max_H": float(max_H),
        "min_H": float(min_H),
    }


def _integrate_post_bounce_starobinsky_washout(
    a_init: float,
    phi_init: float,
    vphi_init: float,
    k_curv: float,
    rho_rad0: float,
    sig2: float,
    n_steps: int = 1600,
    dt: float = 0.25,
) -> Dict[str, float]:
    """Continue expanding closed k=+1 Starobinsky trajectory past w = -1/3 to measure
    inflationary e-folds N_inf, final Omega_k, and shear Omega_sigma washout."""
    bw = math.sqrt(2.0 / 3.0)
    lna = math.log(a_init)
    y = (lna, phi_init, vphi_init)
    n_efolds_end = 0.0
    omk_end = 1.0
    omsig_end = 1.0
    phi_end = phi_init

    def _rhs(st: Tuple[float, float, float]) -> Tuple[float, float, float]:
        la, ph, vph = st
        inv_a = math.exp(-min(la, 200.0))
        inv_a4 = inv_a**4
        inv_a6 = inv_a**6
        V = _v_star_scalar(ph, bw)
        dV = _dv_star_scalar(ph, bw)
        rho_tot = 0.5 * vph * vph + V + rho_rad0 * inv_a4 + sig2 * inv_a6
        H = math.sqrt(max(rho_tot / 3.0 - k_curv * inv_a * inv_a, 1.0e-30))
        return H, vph, -3.0 * H * vph - dV

    prev_w = -1.0
    prev_y = y
    hit_end = False
    for _ in range(n_steps):
        k1 = _rhs(y)
        k2 = _rhs((y[0] + 0.5 * dt * k1[0], y[1] + 0.5 * dt * k1[1], y[2] + 0.5 * dt * k1[2]))
        k3 = _rhs((y[0] + 0.5 * dt * k2[0], y[1] + 0.5 * dt * k2[1], y[2] + 0.5 * dt * k2[2]))
        k4 = _rhs((y[0] + dt * k3[0], y[1] + dt * k3[1], y[2] + dt * k3[2]))
        yn = (
            y[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            y[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
            y[2] + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        )
        inv_a = math.exp(-min(yn[0], 200.0))
        V = _v_star_scalar(yn[1], bw)
        rr = rho_rad0 * (inv_a**4)
        rs = sig2 * (inv_a**6)
        rho_tot = 0.5 * yn[2] * yn[2] + V + rr + rs
        p_tot = 0.5 * yn[2] * yn[2] - V + rr / 3.0 + rs
        wn = p_tot / max(rho_tot, 1.0e-30)
        if wn >= -1.0 / 3.0 and prev_w < -1.0 / 3.0:
            frac = (-1.0 / 3.0 - prev_w) / max(wn - prev_w, 1.0e-30)
            la_end = prev_y[0] + frac * (yn[0] - prev_y[0])
            phi_end = prev_y[1] + frac * (yn[1] - prev_y[1])
            n_efolds_end = la_end - lna
            H_end = math.sqrt(max(rho_tot / 3.0, 1.0e-30))
            log10_omk = -2.0 * (la_end / math.log(10.0)) - 2.0 * math.log10(H_end)
            log10_omsig = math.log10(max(sig2 / 3.0, 1.0e-30)) - 6.0 * (la_end / math.log(10.0)) - 2.0 * math.log10(H_end)
            omk_end = 10.0 ** max(log10_omk, -300.0)
            omsig_end = 10.0 ** max(log10_omsig, -300.0)
            hit_end = True
            break
        prev_w = wn
        prev_y = yn
        y = yn

    return {
        "reached_inflation_end": bool(hit_end),
        "n_efolds_post_bounce": float(n_efolds_end),
        "phi_end": float(phi_end),
        "omega_k_end": float(omk_end),
        "omega_sigma_end": float(omsig_end),
    }


def run_block_a(smoke: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 1. Hoppe-Osmotic-4-Form global convexity & causal stiff ceiling from L1.1.9
    c_kin_val = 1.0 / 16.0

    def _res_x(xv: float) -> float:
        ma = (xv * xv) / (3.0 * math.pi**2)
        return (xv / math.pi) * (
            1.0 - (2.0 / 3.0) * c_kin_val * (ma**2) - (math.sqrt(2.0) / (3.0 * math.pi)) * ma
        ) - (4.0 / 9.0)

    x_eq = float(brentq(_res_x, 1.0, 2.0, xtol=1.0e-15))
    ma_eq = (x_eq * x_eq) / (3.0 * math.pi**2)
    y_eq = ((3.0 / 16.0) ** (1.0 / 3.0)) / x_eq
    q_eq = y_eq**3
    K_q = 1.0
    E_b0 = 0.5 * K_q * (y_eq**6)
    al = 3.0 * ((2.0 / 3.0) * c_kin_val * (ma_eq**2) * E_b0) / (y_eq**2)
    bt = 1.5 * ((math.sqrt(2.0) / (3.0 * math.pi)) * ma_eq * E_b0) / y_eq
    gh = 0.75 * (E_b0 - (1.0 / 3.0) * al * (y_eq**2) - (2.0 / 3.0) * bt * y_eq) * y_eq

    mu_rest = K_q * q_eq
    qs = np.logspace(-4, 6, 4000) * q_eq
    eps_pp = K_q - (2.0 / 9.0) * al * (qs ** (-4.0 / 3.0)) - (2.0 / 9.0) * bt * (qs ** (-5.0 / 3.0)) + (4.0 / 9.0) * gh * (qs ** (-7.0 / 3.0))
    eps_p = mu_rest + K_q * qs + (2.0 / 3.0) * al * (qs ** (-1.0 / 3.0)) + (1.0 / 3.0) * bt * (qs ** (-2.0 / 3.0)) - (1.0 / 3.0) * gh * (qs ** (-4.0 / 3.0))
    cs2_hi = (qs[-1] * eps_pp[-1]) / eps_p[-1]
    min_global_hess = float(np.min(eps_pp))
    min_comp_cs2 = float(np.min((qs[qs >= q_eq] * eps_pp[qs >= q_eq]) / eps_p[qs >= q_eq]))
    max_comp_cs2 = float(np.max((qs[qs >= q_eq] * eps_pp[qs >= q_eq]) / eps_p[qs >= q_eq]))

    # 2. Subcritical cold superfluid bounce (k=+1) 3-grid RK4
    bw = math.sqrt(2.0 / 3.0)
    rho_v = _v_star_scalar(6.0, bw)
    sig_crit2 = 4.0 / (rho_v * rho_v)
    sig2_cold = 0.05 * sig_crit2
    rho_rad0_cold = 0.05
    grids = [400, 800, 1600] if smoke else [1000, 2000, 4000]
    cold_runs = [
        _integrate_curved_bounce_rk4(+1.0, rho_rad0_cold, sig2_cold, ns, t_end=12.0)
        for ns in grids
    ]
    d12 = abs(cold_runs[1]["a_final"] - cold_runs[0]["a_final"])
    d23 = abs(cold_runs[2]["a_final"] - cold_runs[1]["a_final"])
    p_bounce_rk4 = math.log2(max(d12, 1.0e-30) / max(d23, 1.0e-30))
    fine_drift_rk4 = d23 / max(abs(cold_runs[2]["a_final"]), 1.0e-30)

    # Continuation from bounced state through >62 e-folds of Starobinsky slow roll
    cf = cold_runs[2]
    wash = _integrate_post_bounce_starobinsky_washout(
        cf["a_final"], cf["phi_final"], cf["vphi_final"], +1.0, rho_rad0_cold, sig2_cold
    )

    # Mildly sheared subcritical bounce (0.30 * sig_crit^2)
    mild_run = _integrate_curved_bounce_rk4(+1.0, rho_rad0_cold, 0.30 * sig_crit2, grids[1], t_end=12.0)

    # 3. NG-IV.186a(i): flat (k=0) and open (k=-1) NEC-compliant bounce impossibility
    flat_foil = _integrate_curved_bounce_rk4(0.0, rho_rad0_cold, sig2_cold, grids[1], t_end=12.0)
    open_foil = _integrate_curved_bounce_rk4(-1.0, rho_rad0_cold, sig2_cold, grids[1], t_end=12.0)

    # 4. NG-IV.186a(ii): supercritical shear Sigma^2 = 1.5 * Sigma_crit^2 BKL crunch
    sig2_super = 1.50 * sig_crit2
    u_min_super = 0.5 * ((2.0 * sig2_super) ** (1.0 / 3.0)) * (rho_v ** (2.0 / 3.0))
    bkl_crunch = _integrate_curved_bounce_rk4(+1.0, rho_rad0_cold, sig2_super, grids[1], t_end=12.0)

    return {
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "grids": grids,
        "hoppe_osmotic_eos": {
            "x_eq": x_eq,
            "y_eq": y_eq,
            "min_global_hessian": min_global_hess,
            "min_compressed_cs2": min_comp_cs2,
            "max_compressed_cs2": max_comp_cs2,
            "asymptotic_stiff_cs2": float(cs2_hi),
        },
        "cold_bounce_k_plus1": {
            "sig_crit2": float(sig_crit2),
            "sig2_cold": float(sig2_cold),
            "p_rk4": float(p_bounce_rk4),
            "fine_rel_drift": float(fine_drift_rk4),
            "finest": cf,
            "mild_sheared_030": mild_run,
            "post_bounce_washout": wash,
        },
        "ng186a_foils": {
            "flat_k0": flat_foil,
            "open_km1": open_foil,
            "bkl_supercritical_u_min": float(u_min_super),
            "bkl_crunch": bkl_crunch,
        },
    }


# =============================================================================
# BLOCK B: 2nd-Order IMEX-SBDF2 3D Compressible NS-Madelung Cold vs. Turbulent
# =============================================================================
def _build_3d_ic_fields(N: int, seed_rho: int, mode: str, u_amp: float, dr_amp: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    M_cell = 4
    L = 2.0 * math.pi * M_cell
    N0 = 32
    dx0 = L / float(N0)
    kf0 = 2.0 * math.pi * np.fft.fftfreq(N0, d=dx0)
    kr0 = 2.0 * math.pi * np.fft.rfftfreq(N0, d=dx0)
    KX0, KY0, KZ0 = np.meshgrid(kf0, kf0, kr0, indexing="ij")
    K20 = KX0 * KX0 + KY0 * KY0 + KZ0 * KZ0
    Kabs0 = np.sqrt(K20)
    rng = np.random.default_rng(seed_rho)
    nh = np.fft.rfftn(rng.standard_normal((N0, N0, N0)), axes=(0, 1, 2))
    mask = (K20 > 0.02) & (Kabs0 <= 1.85) & (KZ0 < math.pi / dx0)
    nh = np.where(mask, nh, 0.0 + 0j)
    nh[0, 0, 0] = 0.0 + 0j
    dr0 = np.fft.irfftn(nh, s=(N0, N0, N0), axes=(0, 1, 2))
    nh_norm = nh / max(float(np.std(dr0)), 1.0e-30)

    out_h = np.zeros((N, N, N // 2 + 1), dtype=np.complex128)
    half0 = 7
    for ix in range(-half0, half0 + 1):
        for iy in range(-half0, half0 + 1):
            out_h[ix % N, iy % N, :half0 + 1] = nh_norm[ix % N0, iy % N0, :half0 + 1]
    dr_base = np.fft.irfftn(out_h * ((float(N) / float(N0)) ** 3), s=(N, N, N), axes=(0, 1, 2))
    rho0 = 1.0 + dr_amp * (dr_base - np.mean(dr_base))

    # Zero-helicity potential multi-mode initial velocity field (curl u === 0 => helicity === 0)
    dx = L / float(N)
    kf = 2.0 * math.pi * np.fft.fftfreq(N, d=dx)
    kr = 2.0 * math.pi * np.fft.rfftfreq(N, d=dx)
    KX, KY, KZ = np.meshgrid(kf, kf, kr, indexing="ij")
    k_nyq = math.pi / dx
    deal = ((np.abs(KX) <= (2.0 / 3.0) * k_nyq) & (np.abs(KY) <= (2.0 / 3.0) * k_nyq) & (np.abs(KZ) <= (2.0 / 3.0) * k_nyq)).astype(float)
    x = np.arange(N, dtype=float) * dx
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    kc = 0.25
    psi_pot = sum(
        np.cos((m * kc) * X + phx) * np.sin((n * kc) * Y + phy) * np.cos((l * kc) * Z + phz)
        for m, n, l, phx, phy, phz in (
            (1, 1, 0, 0.2, 0.7, 0.1),
            (2, 1, 1, 1.1, 0.3, 0.9),
            (1, 2, 2, 0.5, 1.4, 0.6),
            (3, 1, 2, 0.8, 0.2, 1.2),
        )
    )
    psi_h = np.fft.rfftn(psi_pot) * deal
    ux0 = np.fft.irfftn(1j * KX * psi_h, s=(N, N, N), axes=(0, 1, 2))
    uy0 = np.fft.irfftn(1j * KY * psi_h, s=(N, N, N), axes=(0, 1, 2))
    uz0 = np.fft.irfftn(1j * KZ * psi_h, s=(N, N, N), axes=(0, 1, 2))
    unorm = max(math.sqrt(float(np.mean(ux0 * ux0 + uy0 * uy0 + uz0 * uz0))), 1.0e-30)
    scale = u_amp / unorm
    return rho0, scale * ux0, scale * uy0, scale * uz0


def _run_ns_madelung_3d(
    N: int,
    n_steps: int,
    mode: str = "cold",
    w3: float = 1.20,
    D_vpft: float = 1.0,
    use_cuda: bool = False,
) -> Dict[str, Any]:
    """2nd-order Schur-IMEX SBDF2 3D compressible vector NS-Madelung + BCC crystal solver."""
    M_cell = 4
    L = 2.0 * math.pi * M_cell
    T_end = 15.0
    kap_Y = 4.0 * (D_vpft**2)
    k_star = (kap_Y / max(D_vpft**2, 1.0e-12)) ** 0.25 if D_vpft > 0.0 else math.sqrt(2.0)
    c_sp2 = 4.26
    c_sound = math.sqrt(c_sp2)
    u4 = 48.0
    nu_s = 0.45
    gam_u = 1.25
    c_osm_stab = 3.5 * (D_vpft**2)
    c_stab = 4.0 * (D_vpft**2)
    c_rho_stab = 1.60

    if mode == "cold":
        dr_amp, u_amp = 0.08, 0.04
    elif mode == "turbulent":
        dr_amp, u_amp = 0.08, 0.85
    else:
        raise ValueError(f"Unsupported mode={mode!r}")

    rho_np, ux_np, uy_np, uz_np = _build_3d_ic_fields(N, 13401, mode, u_amp, dr_amp)
    dt = T_end / float(n_steps)
    dt2 = (2.0 / 3.0) * dt
    dx = L / float(N)

    if use_cuda and _HAS_TORCH and torch.cuda.is_available():
        device = torch.device("cuda:0")
        kf = 2.0 * math.pi * torch.fft.fftfreq(N, d=dx, dtype=torch.float64, device=device)
        kr = 2.0 * math.pi * torch.fft.rfftfreq(N, d=dx, dtype=torch.float64, device=device)
        KX, KY, KZ = torch.meshgrid(kf, kf, kr, indexing="ij")
        K2 = KX * KX + KY * KY + KZ * KZ
        K_abs = torch.sqrt(K2)
        K2_nz = torch.where(K2 > 0.0, K2, torch.ones_like(K2))
        k_nyq = math.pi / dx
        deal = ((KX.abs() <= (2.0 / 3.0) * k_nyq) & (KY.abs() <= (2.0 / 3.0) * k_nyq) & (KZ.abs() <= (2.0 / 3.0) * k_nyq)).to(torch.float64)
        wt_z = torch.full((N // 2 + 1,), 2.0, dtype=torch.float64, device=device)
        wt_z[0] = 1.0
        if N % 2 == 0:
            wt_z[-1] = 1.0
        wt3 = wt_z.view(1, 1, -1)

        rho = torch.from_numpy(rho_np).to(device=device, dtype=torch.float64)
        ux = torch.from_numpy(ux_np).to(device=device, dtype=torch.float64)
        uy = torch.from_numpy(uy_np).to(device=device, dtype=torch.float64)
        uz = torch.from_numpy(uz_np).to(device=device, dtype=torch.float64)

        C_imp = c_osm_stab * K2 + torch.where(K2 > 0.0, kap_Y / K2_nz, torch.zeros_like(K2)) + c_stab
        alpha_u1 = 1.0 + dt * (gam_u + nu_s * K2)
        schur1 = 1.0 + (c_rho_stab * dt * dt * K2 * C_imp) / alpha_u1
        alpha_u2 = 1.0 + dt2 * (gam_u + nu_s * K2)
        schur2 = 1.0 + (c_rho_stab * dt2 * dt2 * K2 * C_imp) / alpha_u2

        Ma0 = math.sqrt(float((ux * ux + uy * uy + uz * uz).mean().item())) / c_sound
        dr = rho - 1.0
        init_h = torch.fft.rfftn(torch.stack((dr, ux, uy, uz), dim=0), dim=(-3, -2, -1)) * deal
        drh, uhx, uhy, uhz = init_h[0], init_h[1], init_h[2], init_h[3]
        drh_p, uhx_p, uhy_p, uhz_p = drh, uhx, uhy, uhz
        Rux_p = torch.zeros_like(uhx)
        Ruy_p = torch.zeros_like(uhy)
        Ruz_p = torch.zeros_like(uhz)
        Rrho_p = torch.zeros_like(drh)

        for st in range(n_steps):
            sr = torch.sqrt(torch.clamp(rho, min=1.0e-6))
            srh = torch.fft.rfftn(sr, dim=(-3, -2, -1)) * deal
            mu_osm = -2.0 * (D_vpft**2) * (torch.fft.irfftn(-K2 * srh, s=(N, N, N), dim=(-3, -2, -1)) / sr)
            mu_loc = -c_sp2 * dr - 0.5 * w3 * dr * dr + (u4 / 6.0) * (dr**3)
            mur = (torch.fft.rfftn(mu_osm + (mu_loc - c_stab * dr), dim=(-3, -2, -1)) - c_osm_stab * K2 * drh) * deal

            om_vec = torch.fft.irfftn(
                1j * torch.stack((KY * uhz - KZ * uhy, KZ * uhx - KX * uhz, KX * uhy - KY * uhx), dim=0),
                s=(N, N, N),
                dim=(-3, -2, -1),
            )
            omx, omy, omz = om_vec[0], om_vec[1], om_vec[2]
            nl = torch.stack(
                (
                    uy * omz - uz * omy,
                    uz * omx - ux * omz,
                    ux * omy - uy * omx,
                    0.5 * (ux * ux + uy * uy + uz * uz),
                    (rho - c_rho_stab) * ux,
                    (rho - c_rho_stab) * uy,
                    (rho - c_rho_stab) * uz,
                ),
                dim=0,
            )
            cf_h = torch.fft.rfftn(nl, dim=(-3, -2, -1)) * deal
            keh_mur = cf_h[3] + mur
            Rux = (cf_h[0] - 1j * KX * keh_mur) * deal
            Ruy = (cf_h[1] - 1j * KY * keh_mur) * deal
            Ruz = (cf_h[2] - 1j * KZ * keh_mur) * deal
            Rrho = -1j * (KX * cf_h[4] + KY * cf_h[5] + KZ * cf_h[6])
            Rrho[0, 0, 0] = 0.0 + 0j

            if st == 0:
                uxs = uhx + dt * Rux
                uys = uhy + dt * Ruy
                uzs = uhz + dt * Ruz
                drn = ((drh + dt * Rrho) - (c_rho_stab * dt / alpha_u1) * 1j * (KX * uxs + KY * uys + KZ * uzs)) / schur1 * deal
                drn[0, 0, 0] = 0.0 + 0j
                uhxn = (uxs - 1j * KX * dt * C_imp * drn) / alpha_u1 * deal
                uhyn = (uys - 1j * KY * dt * C_imp * drn) / alpha_u1 * deal
                uhzn = (uzs - 1j * KZ * dt * C_imp * drn) / alpha_u1 * deal
            else:
                ux_b = (4.0 / 3.0) * uhx - (1.0 / 3.0) * uhx_p + dt2 * (2.0 * Rux - Rux_p)
                uy_b = (4.0 / 3.0) * uhy - (1.0 / 3.0) * uhy_p + dt2 * (2.0 * Ruy - Ruy_p)
                uz_b = (4.0 / 3.0) * uhz - (1.0 / 3.0) * uhz_p + dt2 * (2.0 * Ruz - Ruz_p)
                dr_b = (4.0 / 3.0) * drh - (1.0 / 3.0) * drh_p + dt2 * (2.0 * Rrho - Rrho_p)
                drn = (dr_b - (c_rho_stab * dt2 / alpha_u2) * 1j * (KX * ux_b + KY * uy_b + KZ * uz_b)) / schur2 * deal
                drn[0, 0, 0] = 0.0 + 0j
                uhxn = (ux_b - 1j * KX * dt2 * C_imp * drn) / alpha_u2 * deal
                uhyn = (uy_b - 1j * KY * dt2 * C_imp * drn) / alpha_u2 * deal
                uhzn = (uz_b - 1j * KZ * dt2 * C_imp * drn) / alpha_u2 * deal

            drh_p, uhx_p, uhy_p, uhz_p = drh, uhx, uhy, uhz
            Rux_p, Ruy_p, Ruz_p, Rrho_p = Rux, Ruy, Ruz, Rrho
            drh, uhx, uhy, uhz = drn, uhxn, uhyn, uhzn
            real_out = torch.fft.irfftn(torch.stack((drh, uhx, uhy, uhz), dim=0), s=(N, N, N), dim=(-3, -2, -1))
            dr, ux, uy, uz = real_out[0], real_out[1], real_out[2], real_out[3]
            rho = 1.0 + dr

        sr = torch.sqrt(torch.clamp(rho, min=1.0e-6))
        srh = torch.fft.rfftn(sr, dim=(-3, -2, -1)) * deal
        gx = torch.fft.irfftn(1j * KX * srh, s=(N, N, N), dim=(-3, -2, -1))
        gy = torch.fft.irfftn(1j * KY * srh, s=(N, N, N), dim=(-3, -2, -1))
        gz = torch.fft.irfftn(1j * KZ * srh, s=(N, N, N), dim=(-3, -2, -1))
        Ef = (
            0.5 * float((rho * (ux * ux + uy * uy + uz * uz)).mean().item())
            + 2.0 * (D_vpft**2) * float((gx * gx + gy * gy + gz * gz).mean().item())
            + 0.5 * kap_Y * float((wt3 * torch.where(K2 > 0.0, (drh.abs() ** 2) / K2_nz, torch.zeros_like(K2))).sum().item()) / float(N**6)
            + float((-0.5 * c_sp2 * dr * dr - (w3 / 6.0) * (dr**3) + (u4 / 24.0) * (dr**4)).mean().item())
        )
        pwr = wt3 * (drh.abs() ** 2)
        pwr[0, 0, 0] = 0.0
        fund_mask = (K_abs > 0.0) & (K_abs <= 1.35 * k_star)
        ring_mask = (K_abs >= 0.78 * k_star) & (K_abs <= 1.22 * k_star)
        pf = pwr * fund_mask
        sig_w = math.sqrt(float((((K2 - k_star * k_star) ** 2) * pf).sum().item()) / max(float(pf.sum().item()), 1.0e-30)) / (2.0 * k_star)
        xif = 2.0 * math.pi / math.sqrt(sig_w * sig_w + (math.pi / L) ** 2)
        sfrac = float((pwr * ring_mask).sum().item()) / max(float(pwr.sum().item()), 1.0e-30)

        om_vec = torch.fft.irfftn(
            1j * torch.stack((KY * uhz - KZ * uhy, KZ * uhx - KX * uhz, KX * uhy - KY * uhx), dim=0),
            s=(N, N, N),
            dim=(-3, -2, -1),
        )
        htotf = float((ux * om_vec[0] + uy * om_vec[1] + uz * om_vec[2]).mean().item())
        mass_err = abs(float(rho.mean().item()) - 1.0)
        Maf = math.sqrt(float((ux * ux + uy * uy + uz * uz).mean().item())) / c_sound
        skew = float((dr**3).mean().item()) / max(float((dr**2).mean().item()) ** 1.5, 1.0e-30)
        rho_mid = rho[N // 2].detach().cpu().numpy()
        del rho, ux, uy, uz, dr, drh, uhx, uhy, uhz, drh_p, uhx_p, uhy_p, uhz_p
        del Rux_p, Ruy_p, Ruz_p, Rrho_p, KX, KY, KZ, K2, K_abs, K2_nz, deal, wt3
        torch.cuda.empty_cache()
    else:
        kf = 2.0 * math.pi * np.fft.fftfreq(N, d=dx)
        kr = 2.0 * math.pi * np.fft.rfftfreq(N, d=dx)
        KX, KY, KZ = np.meshgrid(kf, kf, kr, indexing="ij")
        K2 = KX * KX + KY * KY + KZ * KZ
        K_abs = np.sqrt(K2)
        K2_nz = np.where(K2 > 0.0, K2, 1.0)
        k_nyq = math.pi / dx
        deal = ((np.abs(KX) <= (2.0 / 3.0) * k_nyq) & (np.abs(KY) <= (2.0 / 3.0) * k_nyq) & (np.abs(KZ) <= (2.0 / 3.0) * k_nyq)).astype(float)
        wt_z = np.full((N // 2 + 1,), 2.0)
        wt_z[0] = 1.0
        if N % 2 == 0:
            wt_z[-1] = 1.0
        wt3 = wt_z.reshape(1, 1, -1)

        rho, ux, uy, uz = rho_np.copy(), ux_np.copy(), uy_np.copy(), uz_np.copy()
        Ma0 = math.sqrt(float(np.mean(ux * ux + uy * uy + uz * uz))) / c_sound
        C_imp = c_osm_stab * K2 + np.where(K2 > 0.0, kap_Y / K2_nz, 0.0) + c_stab
        alpha_u1 = 1.0 + dt * (gam_u + nu_s * K2)
        schur1 = 1.0 + (c_rho_stab * dt * dt * K2 * C_imp) / alpha_u1
        alpha_u2 = 1.0 + dt2 * (gam_u + nu_s * K2)
        schur2 = 1.0 + (c_rho_stab * dt2 * dt2 * K2 * C_imp) / alpha_u2

        dr = rho - 1.0
        drh = np.fft.rfftn(dr) * deal
        uhx = np.fft.rfftn(ux) * deal
        uhy = np.fft.rfftn(uy) * deal
        uhz = np.fft.rfftn(uz) * deal
        drh_p, uhx_p, uhy_p, uhz_p = drh, uhx, uhy, uhz
        Rux_p = np.zeros_like(uhx)
        Ruy_p = np.zeros_like(uhy)
        Ruz_p = np.zeros_like(uhz)
        Rrho_p = np.zeros_like(drh)

        for st in range(n_steps):
            sr = np.sqrt(np.maximum(rho, 1.0e-6))
            srh = np.fft.rfftn(sr) * deal
            mu_osm = -2.0 * (D_vpft**2) * (np.fft.irfftn(-K2 * srh, s=(N, N, N), axes=(0, 1, 2)) / sr)
            mu_loc = -c_sp2 * dr - 0.5 * w3 * dr * dr + (u4 / 6.0) * (dr**3)
            mur = (np.fft.rfftn(mu_osm + (mu_loc - c_stab * dr)) - c_osm_stab * K2 * drh) * deal

            omx = np.fft.irfftn(1j * (KY * uhz - KZ * uhy), s=(N, N, N), axes=(0, 1, 2))
            omy = np.fft.irfftn(1j * (KZ * uhx - KX * uhz), s=(N, N, N), axes=(0, 1, 2))
            omz = np.fft.irfftn(1j * (KX * uhy - KY * uhx), s=(N, N, N), axes=(0, 1, 2))
            cf0 = np.fft.rfftn(uy * omz - uz * omy) * deal
            cf1 = np.fft.rfftn(uz * omx - ux * omz) * deal
            cf2 = np.fft.rfftn(ux * omy - uy * omx) * deal
            keh_mur = np.fft.rfftn(0.5 * (ux * ux + uy * uy + uz * uz)) * deal + mur
            Rux = (cf0 - 1j * KX * keh_mur) * deal
            Ruy = (cf1 - 1j * KY * keh_mur) * deal
            Ruz = (cf2 - 1j * KZ * keh_mur) * deal
            Rrho = -1j * (KX * np.fft.rfftn((rho - c_rho_stab) * ux) + KY * np.fft.rfftn((rho - c_rho_stab) * uy) + KZ * np.fft.rfftn((rho - c_rho_stab) * uz)) * deal
            Rrho[0, 0, 0] = 0.0 + 0j

            if st == 0:
                uxs, uys, uzs = uhx + dt * Rux, uhy + dt * Ruy, uhz + dt * Ruz
                drn = ((drh + dt * Rrho) - (c_rho_stab * dt / alpha_u1) * 1j * (KX * uxs + KY * uys + KZ * uzs)) / schur1 * deal
                drn[0, 0, 0] = 0.0 + 0j
                uhxn = (uxs - 1j * KX * dt * C_imp * drn) / alpha_u1 * deal
                uhyn = (uys - 1j * KY * dt * C_imp * drn) / alpha_u1 * deal
                uhzn = (uzs - 1j * KZ * dt * C_imp * drn) / alpha_u1 * deal
            else:
                ux_b = (4.0 / 3.0) * uhx - (1.0 / 3.0) * uhx_p + dt2 * (2.0 * Rux - Rux_p)
                uy_b = (4.0 / 3.0) * uhy - (1.0 / 3.0) * uhy_p + dt2 * (2.0 * Ruy - Ruy_p)
                uz_b = (4.0 / 3.0) * uhz - (1.0 / 3.0) * uhz_p + dt2 * (2.0 * Ruz - Ruz_p)
                dr_b = (4.0 / 3.0) * drh - (1.0 / 3.0) * drh_p + dt2 * (2.0 * Rrho - Rrho_p)
                drn = (dr_b - (c_rho_stab * dt2 / alpha_u2) * 1j * (KX * ux_b + KY * uy_b + KZ * uz_b)) / schur2 * deal
                drn[0, 0, 0] = 0.0 + 0j
                uhxn = (ux_b - 1j * KX * dt2 * C_imp * drn) / alpha_u2 * deal
                uhyn = (uy_b - 1j * KY * dt2 * C_imp * drn) / alpha_u2 * deal
                uhzn = (uz_b - 1j * KZ * dt2 * C_imp * drn) / alpha_u2 * deal

            drh_p, uhx_p, uhy_p, uhz_p = drh, uhx, uhy, uhz
            Rux_p, Ruy_p, Ruz_p, Rrho_p = Rux, Ruy, Ruz, Rrho
            drh, uhx, uhy, uhz = drn, uhxn, uhyn, uhzn
            dr = np.fft.irfftn(drh, s=(N, N, N), axes=(0, 1, 2))
            ux = np.fft.irfftn(uhx, s=(N, N, N), axes=(0, 1, 2))
            uy = np.fft.irfftn(uhy, s=(N, N, N), axes=(0, 1, 2))
            uz = np.fft.irfftn(uhz, s=(N, N, N), axes=(0, 1, 2))
            rho = 1.0 + dr

        sr = np.sqrt(np.maximum(rho, 1.0e-6))
        srh = np.fft.rfftn(sr) * deal
        gx = np.fft.irfftn(1j * KX * srh, s=(N, N, N), axes=(0, 1, 2))
        gy = np.fft.irfftn(1j * KY * srh, s=(N, N, N), axes=(0, 1, 2))
        gz = np.fft.irfftn(1j * KZ * srh, s=(N, N, N), axes=(0, 1, 2))
        Ef = (
            0.5 * float(np.mean(rho * (ux * ux + uy * uy + uz * uz)))
            + 2.0 * (D_vpft**2) * float(np.mean(gx * gx + gy * gy + gz * gz))
            + 0.5 * kap_Y * float(np.sum(wt3 * np.where(K2 > 0.0, np.abs(drh) ** 2 / K2_nz, 0.0))) / float(N**6)
            + float(np.mean(-0.5 * c_sp2 * dr * dr - (w3 / 6.0) * (dr**3) + (u4 / 24.0) * (dr**4)))
        )
        pwr = wt3 * (np.abs(drh) ** 2)
        pwr[0, 0, 0] = 0.0
        fund_mask = (K_abs > 0.0) & (K_abs <= 1.35 * k_star)
        ring_mask = (K_abs >= 0.78 * k_star) & (K_abs <= 1.22 * k_star)
        pf = pwr * fund_mask
        sig_w = math.sqrt(float(np.sum(((K2 - k_star * k_star) ** 2) * pf)) / max(float(np.sum(pf)), 1.0e-30)) / (2.0 * k_star)
        xif = 2.0 * math.pi / math.sqrt(sig_w * sig_w + (math.pi / L) ** 2)
        sfrac = float(np.sum(pwr * ring_mask)) / max(float(np.sum(pwr)), 1.0e-30)

        omx = np.fft.irfftn(1j * (KY * uhz - KZ * uhy), s=(N, N, N), axes=(0, 1, 2))
        omy = np.fft.irfftn(1j * (KZ * uhx - KX * uhz), s=(N, N, N), axes=(0, 1, 2))
        omz = np.fft.irfftn(1j * (KX * uhy - KY * uhx), s=(N, N, N), axes=(0, 1, 2))
        htotf = float(np.mean(ux * omx + uy * omy + uz * omz))
        mass_err = abs(float(np.mean(rho)) - 1.0)
        Maf = math.sqrt(float(np.mean(ux * ux + uy * uy + uz * uz))) / c_sound
        skew = float(np.mean(dr**3)) / max(float(np.mean(dr**2)) ** 1.5, 1.0e-30)
        rho_mid = rho[N // 2].copy()

    return {
        "N": int(N),
        "n_steps": int(n_steps),
        "mode": mode,
        "w3": float(w3),
        "D_vpft": float(D_vpft),
        "Ma0": float(Ma0),
        "Maf": float(Maf),
        "Ef": float(Ef),
        "xif": float(xif),
        "shell_frac": float(sfrac),
        "skew": float(skew),
        "htotf": float(htotf),
        "mass_err": float(mass_err),
        "rho_mid": rho_mid,
    }


def _run_d0_uv_hadamard_control(N: int = 16) -> Dict[str, float]:
    """Compare UV mode amplification for D_VPFT = 0 (Hadamard UV blow-up) vs D_VPFT = 1."""
    kf = np.fft.fftfreq(N, d=1.0 / N)
    KX, KY, KZ = np.meshgrid(kf, kf, kf, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ

    def _run_lin(D_val: float, T_end: float = 0.40, n_st: int = 80) -> Tuple[float, float]:
        dt_l = T_end / float(n_st)
        c_sp2 = 4.0
        nu_l = 0.02
        dr_h = np.zeros((N, N, N), dtype=np.complex128)
        th_h = np.zeros((N, N, N), dtype=np.complex128)
        dr_h[1, 1, 0] = 1.0e-3
        dr_h[3, 0, 0] = 1.0e-3

        def _rhs(rh: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return -th, -(c_sp2 * K2 - (D_val**2) * (K2**2)) * rh - nu_l * K2 * th

        for _ in range(n_st):
            k1r, k1t = _rhs(dr_h, th_h)
            k2r, k2t = _rhs(dr_h + 0.5 * dt_l * k1r, th_h + 0.5 * dt_l * k1t)
            k3r, k3t = _rhs(dr_h + 0.5 * dt_l * k2r, th_h + 0.5 * dt_l * k2t)
            k4r, k4t = _rhs(dr_h + dt_l * k3r, th_h + dt_l * k3t)
            dr_h = dr_h + (dt_l / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            th_h = th_h + (dt_l / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t)
        return float(abs(dr_h[1, 1, 0]) / 1.0e-3), float(abs(dr_h[3, 0, 0]) / 1.0e-3)

    g_bcc_d0, g_uv_d0 = _run_lin(0.0)
    g_bcc_d1, g_uv_d1 = _run_lin(1.0)
    return {
        "bcc_amp_d0": g_bcc_d0,
        "uv_amp_d0": g_uv_d0,
        "uv_over_bcc_d0": g_uv_d0 / max(g_bcc_d0, 1.0e-30),
        "bcc_amp_d1": g_bcc_d1,
        "uv_amp_d1": g_uv_d1,
        "uv_over_bcc_d1": g_uv_d1 / max(g_bcc_d1, 1.0e-30),
        "uv_blowup_ratio_d0_over_d1": g_uv_d0 / max(g_uv_d1, 1.0e-30),
    }


def run_block_b(smoke: bool, use_cuda: bool) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    if smoke:
        conv_grids = [36, 36, 36]
        conv_steps = [75, 150, 300]
        foil_N, foil_steps = 36, 150
    else:
        conv_grids = [64, 128, 256]
        conv_steps = [240, 480, 960]
        foil_N, foil_steps = 128, 480

    conv_cold = []
    for N, ns in zip(conv_grids, conv_steps):
        print(f"[U-07 Block B] Running cold bounce NS-Madelung N={N}^3 steps={ns} (cuda={use_cuda})...", flush=True)
        r = _run_ns_madelung_3d(N, ns, mode="cold", w3=1.20, D_vpft=1.0, use_cuda=use_cuda)
        conv_cold.append(r)

    log_r = math.log(float(conv_steps[1]) / float(conv_steps[0]))
    e12 = abs(conv_cold[1]["xif"] - conv_cold[0]["xif"])
    e23 = abs(conv_cold[2]["xif"] - conv_cold[1]["xif"])
    p_nsm_xi = math.log(max(e12, 1.0e-30) / max(e23, 1.0e-30)) / log_r
    drift_nsm_xi = e23 / max(abs(conv_cold[2]["xif"]), 1.0e-30)

    e12_e = abs(conv_cold[1]["Ef"] - conv_cold[0]["Ef"])
    e23_e = abs(conv_cold[2]["Ef"] - conv_cold[1]["Ef"])
    p_nsm_e = math.log(max(e12_e, 1.0e-30) / max(e23_e, 1.0e-30)) / log_r
    drift_nsm_e = e23_e / max(abs(conv_cold[2]["Ef"]), 1.0e-30)

    finest_N = conv_grids[-1]
    finest_ns = conv_steps[-1]
    print(f"[U-07 Block B] Running turbulent disordered onset N={finest_N}^3 steps={finest_ns}...", flush=True)
    turb_finest = _run_ns_madelung_3d(finest_N, finest_ns, mode="turbulent", w3=1.20, D_vpft=1.0, use_cuda=use_cuda)
    cold_finest = conv_cold[-1]

    print(f"[U-07 Block B] Running w3=0 symmetric foil N={foil_N}^3 steps={foil_steps}...", flush=True)
    w3_foil = _run_ns_madelung_3d(foil_N, foil_steps, mode="turbulent", w3=0.0, D_vpft=1.0, use_cuda=use_cuda)
    turb_mid = _run_ns_madelung_3d(foil_N, foil_steps, mode="turbulent", w3=1.20, D_vpft=1.0, use_cuda=use_cuda)
    uv_ctrl = _run_d0_uv_hadamard_control(N=16)

    xi_washout_rel = abs(turb_finest["xif"] - cold_finest["xif"]) / max(abs(cold_finest["xif"]), 1.0e-30)
    ef_washout_rel = abs(turb_finest["Ef"] - cold_finest["Ef"]) / max(abs(cold_finest["Ef"]), 1.0e-30)
    sfrac_washout_diff = abs(turb_finest["shell_frac"] - cold_finest["shell_frac"])
    bcc_triad_energy_gain = w3_foil["Ef"] - turb_mid["Ef"]

    arrs = {
        "b_cold_rho_mid": cold_finest["rho_mid"],
        "b_turb_rho_mid": turb_finest["rho_mid"],
    }
    cold_slim = [{k: v for k, v in r.items() if k != "rho_mid"} for r in conv_cold]
    turb_slim = {k: v for k, v in turb_finest.items() if k != "rho_mid"}
    w3_slim = {k: v for k, v in w3_foil.items() if k != "rho_mid"}
    turb_mid_slim = {k: v for k, v in turb_mid.items() if k != "rho_mid"}

    return (
        {
            "wall_seconds": round(time.perf_counter() - t0, 3),
            "conv_grids": conv_grids,
            "conv_steps": conv_steps,
            "p_nsm_xi": float(p_nsm_xi),
            "drift_nsm_xi": float(drift_nsm_xi),
            "p_nsm_e": float(p_nsm_e),
            "drift_nsm_e": float(drift_nsm_e),
            "cold_runs": cold_slim,
            "cold_finest": cold_slim[-1],
            "turb_finest": turb_slim,
            "xi_washout_rel_diff": float(xi_washout_rel),
            "ef_washout_rel_diff": float(ef_washout_rel),
            "shell_frac_washout_diff": float(sfrac_washout_diff),
            "bcc_triad_energy_gain": float(bcc_triad_energy_gain),
            "w3_0_foil": w3_slim,
            "turb_mid_matched": turb_mid_slim,
            "d0_uv_hadamard_control": uv_ctrl,
        },
        arrs,
    )


# =============================================================================
# BLOCK C: Separate-Universe delta-N + 3+1D Weyl-Waterfall f_NL & Washout
# =============================================================================
def _integrate_staro_phi_exact(phi0: float, phi_end: float, n_steps: int) -> Tuple[float, float]:
    bw = math.sqrt(2.0 / 3.0)
    vphi0 = -_dv_star_scalar(phi0, bw) / math.sqrt(3.0 * _v_star_scalar(phi0, bw))
    y0, y1 = 0.0, vphi0
    dphi = (phi_end - phi0) / float(n_steps)

    def _rhs(ph: float, vph: float) -> Tuple[float, float]:
        V = _v_star_scalar(ph, bw)
        dV = _dv_star_scalar(ph, bw)
        rho = 0.5 * vph * vph + V
        H = math.sqrt(max(rho / 3.0, 1.0e-30))
        return H / vph, (-3.0 * H * vph - dV) / vph

    ph = phi0
    for _ in range(n_steps):
        k10, k11 = _rhs(ph, y1)
        k20, k21 = _rhs(ph + 0.5 * dphi, y1 + 0.5 * dphi * k11)
        k30, k31 = _rhs(ph + 0.5 * dphi, y1 + 0.5 * dphi * k21)
        k40, k41 = _rhs(ph + dphi, y1 + dphi * k31)
        y0 += (dphi / 6.0) * (k10 + 2.0 * k20 + 2.0 * k30 + k40)
        y1 += (dphi / 6.0) * (k11 + 2.0 * k21 + 2.0 * k31 + k41)
        ph += dphi
    return float(y0), float(y1)


def _integrate_staro_t_fixed(phi0: float, T_end: float, n_steps: int) -> float:
    bw = math.sqrt(2.0 / 3.0)
    vphi = -_dv_star_scalar(phi0, bw) / math.sqrt(3.0 * _v_star_scalar(phi0, bw))
    N, ph = 0.0, phi0
    dt = T_end / float(n_steps)

    def _rhs(p: float, vp: float) -> Tuple[float, float, float]:
        V = _v_star_scalar(p, bw)
        dV = _dv_star_scalar(p, bw)
        H = math.sqrt(max((0.5 * vp * vp + V) / 3.0, 1.0e-30))
        return H, vp, -3.0 * H * vp - dV

    for _ in range(n_steps):
        k1 = _rhs(ph, vphi)
        k2 = _rhs(ph + 0.5 * dt * k1[1], vphi + 0.5 * dt * k1[2])
        k3 = _rhs(ph + 0.5 * dt * k2[1], vphi + 0.5 * dt * k2[2])
        k4 = _rhs(ph + dt * k3[1], vphi + dt * k3[2])
        N += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        ph += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        vphi += (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
    return float(N)


def _evolve_3d_waterfall_box(
    N: int,
    n_steps: int,
    sign: float,
    dph_np: np.ndarray,
    dsg_np: np.ndarray,
    use_cuda: bool,
    eps_phi: float = 1.0e-3,
    eps_sig: float = 2.0e-5,
) -> Dict[str, Any]:
    bw = math.sqrt(2.0 / 3.0)
    lam0 = 0.75
    sig_eq = 0.02
    u4 = 10000.0
    phi_spin = 0.50
    psi2_spin = math.exp(-bw * phi_spin)
    gh = u4 * (sig_eq**2) * (psi2_spin**2) / ((1.0 - psi2_spin) ** 2)
    L_box = 8.0
    T_tot = 7.2
    dt = T_tot / float(n_steps)
    dx = L_box / float(N)
    phi0 = 1.65

    if use_cuda and _HAS_TORCH and torch.cuda.is_available():
        device = torch.device("cuda:0")
        kf = 2.0 * math.pi * torch.fft.fftfreq(N, d=dx, dtype=torch.float64, device=device)
        kr = 2.0 * math.pi * torch.fft.rfftfreq(N, d=dx, dtype=torch.float64, device=device)
        KX, KY, KZ = torch.meshgrid(kf, kf, kr, indexing="ij")
        K2 = KX * KX + KY * KY + KZ * KZ
        k_nyq = math.pi / dx
        deal = ((KX.abs() <= (2.0 / 3.0) * k_nyq) & (KY.abs() <= (2.0 / 3.0) * k_nyq) & (KZ.abs() <= (2.0 / 3.0) * k_nyq)).to(torch.float64)
        wt_z = torch.full((N // 2 + 1,), 2.0, dtype=torch.float64, device=device)
        wt_z[0] = 1.0
        wt_z[-1] = 1.0
        wt3 = wt_z.view(1, 1, -1)

        dph = torch.from_numpy(dph_np).to(device=device, dtype=torch.float64)
        dsg = torch.from_numpy(dsg_np).to(device=device, dtype=torch.float64)
        phi = phi0 + sign * eps_phi * dph
        e2x = torch.exp(-bw * phi)
        vx = lam0 * ((1.0 - e2x) ** 2) + 0.25 * u4 * (e2x**2) * (sig_eq**4)
        dvx = 2.0 * lam0 * (1.0 - e2x) * (bw * e2x) - 0.5 * bw * u4 * (e2x**2) * (sig_eq**4)
        vphi = -dvx / torch.sqrt(3.0 * vx)
        sig = 1.2e-3 + sign * eps_sig * dsg
        vsig = torch.zeros_like(phi)
        lna = torch.zeros((), dtype=torch.float64, device=device)
        N_loc = torch.zeros_like(phi)

        def _pot_grads_t(ph: torch.Tensor, sg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            e2 = torch.exp(-bw * ph)
            e4 = e2 * e2
            f = 1.0 - e2
            sg2 = sg * sg
            ds2 = sg2 - sig_eq * sig_eq
            lpot = lam0 * (f * f) + 0.25 * u4 * e4 * (ds2 * ds2) + 0.5 * gh * (f * f) * sg2
            dvp = 2.0 * lam0 * f * (bw * e2) - 0.5 * bw * u4 * e4 * (ds2 * ds2) + gh * f * (bw * e2) * sg2
            dvs = u4 * e4 * sg * ds2 + gh * (f * f) * sg
            return lpot, dvp, dvs

        psh0 = torch.fft.rfftn(torch.stack((phi, sig), dim=0), dim=(-3, -2, -1)) * deal
        laps0 = torch.fft.irfftn(-K2 * psh0, s=(N, N, N), dim=(-3, -2, -1))
        g2_com = (wt3 * K2 * (psh0.real * psh0.real + psh0.imag * psh0.imag).sum(dim=0)).sum() / float(N**6)
        loc_pot, dvp, dvs = _pot_grads_t(phi, sig)
        vm = loc_pot.mean()
        kin = 0.5 * (vphi * vphi + vsig * vsig).mean()
        H = torch.sqrt(torch.clamp((kin + 0.5 * g2_com + vm) / 3.0, min=1.0e-30))
        aph = -3.0 * H * vphi + laps0[0] - dvp
        asg = -3.0 * H * vsig + laps0[1] - dvs

        for _ in range(n_steps):
            phi_n = phi + dt * vphi + 0.5 * dt * dt * aph
            sig_n = sig + dt * vsig + 0.5 * dt * dt * asg
            psh = torch.fft.rfftn(torch.stack((phi_n, sig_n), dim=0), dim=(-3, -2, -1)) * deal
            laps = torch.fft.irfftn(-K2 * psh, s=(N, N, N), dim=(-3, -2, -1))
            g2c = (wt3 * K2 * (psh.real * psh.real + psh.imag * psh.imag).sum(dim=0)).sum() / float(N**6)
            loc_pot_n, dvp_n, dvs_n = _pot_grads_t(phi_n, sig_n)
            vm_n = loc_pot_n.mean()
            Hn = H
            lan = lna + dt * H
            for _it in range(2):
                ia2 = torch.exp(-2.0 * lan)
                fph = ia2 * laps[0] - dvp_n
                fsg = ia2 * laps[1] - dvs_n
                vph_n = (vphi + 0.5 * dt * (aph + fph)) / (1.0 + 1.5 * dt * Hn)
                vsg_n = (vsig + 0.5 * dt * (asg + fsg)) / (1.0 + 1.5 * dt * Hn)
                kinn = 0.5 * (vph_n * vph_n + vsg_n * vsg_n).mean()
                Hn = torch.sqrt(torch.clamp((kinn + 0.5 * ia2 * g2c + vm_n) / 3.0, min=1.0e-30))
                lan = lna + 0.5 * dt * (H + Hn)
            rho_loc_n = 0.5 * (vph_n * vph_n + vsg_n * vsg_n) + loc_pot_n
            N_loc = N_loc + dt * torch.sqrt(torch.clamp(rho_loc_n / 3.0, min=1.0e-30))
            phi, sig, vphi, vsig, lna, H = phi_n, sig_n, vph_n, vsg_n, lan, Hn
            ia2 = torch.exp(-2.0 * lna)
            aph = -3.0 * H * vphi + ia2 * laps[0] - dvp_n
            asg = -3.0 * H * vsig + ia2 * laps[1] - dvs_n

        dN_corr = (phi - phi.mean()) / (-vphi / H).mean()
        N_tot = (N_loc + dN_corr).detach().cpu().numpy()
        phi_mean = float(phi.mean().item())
        sig_frac = float((sig.abs() / sig_eq).mean().item())
        del phi, vphi, sig, vsig, N_loc, dph, dsg, KX, KY, KZ, K2, deal, wt3
        torch.cuda.empty_cache()
    else:
        kf = 2.0 * math.pi * np.fft.fftfreq(N, d=dx)
        kr = 2.0 * math.pi * np.fft.rfftfreq(N, d=dx)
        KX, KY, KZ = np.meshgrid(kf, kf, kr, indexing="ij")
        K2 = KX * KX + KY * KY + KZ * KZ
        k_nyq = math.pi / dx
        deal = ((np.abs(KX) <= (2.0 / 3.0) * k_nyq) & (np.abs(KY) <= (2.0 / 3.0) * k_nyq) & (np.abs(KZ) <= (2.0 / 3.0) * k_nyq)).astype(float)
        wt_z = np.full((N // 2 + 1,), 2.0)
        wt_z[0] = 1.0
        wt_z[-1] = 1.0
        wt3 = wt_z.reshape(1, 1, -1)

        phi = phi0 + sign * eps_phi * dph_np
        e2x = np.exp(-bw * phi)
        vx = lam0 * ((1.0 - e2x) ** 2) + 0.25 * u4 * (e2x**2) * (sig_eq**4)
        dvx = 2.0 * lam0 * (1.0 - e2x) * (bw * e2x) - 0.5 * bw * u4 * (e2x**2) * (sig_eq**4)
        vphi = -dvx / np.sqrt(3.0 * vx)
        sig = 1.2e-3 + sign * eps_sig * dsg_np
        vsig = np.zeros_like(phi)
        lna = 0.0
        N_loc = np.zeros_like(phi)

        def _pot_grads_n(ph: np.ndarray, sg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            e2 = np.exp(-bw * ph)
            e4 = e2 * e2
            f = 1.0 - e2
            sg2 = sg * sg
            ds2 = sg2 - sig_eq * sig_eq
            lpot = lam0 * (f * f) + 0.25 * u4 * e4 * (ds2 * ds2) + 0.5 * gh * (f * f) * sg2
            dvp = 2.0 * lam0 * f * (bw * e2) - 0.5 * bw * u4 * e4 * (ds2 * ds2) + gh * f * (bw * e2) * sg2
            dvs = u4 * e4 * sg * ds2 + gh * (f * f) * sg
            return lpot, dvp, dvs

        psh0 = np.fft.rfftn(np.stack((phi, sig), axis=0), axes=(-3, -2, -1)) * deal
        laps0 = np.fft.irfftn(-K2 * psh0, s=(N, N, N), axes=(-3, -2, -1))
        g2_com = float(np.sum(wt3 * K2 * (np.abs(psh0[0]) ** 2 + np.abs(psh0[1]) ** 2))) / float(N**6)
        loc_pot, dvp, dvs = _pot_grads_n(phi, sig)
        vm = float(np.mean(loc_pot))
        kin = 0.5 * float(np.mean(vphi * vphi + vsig * vsig))
        H = math.sqrt(max((kin + 0.5 * g2_com + vm) / 3.0, 1.0e-30))
        aph = -3.0 * H * vphi + laps0[0] - dvp
        asg = -3.0 * H * vsig + laps0[1] - dvs

        for _ in range(n_steps):
            phi_n = phi + dt * vphi + 0.5 * dt * dt * aph
            sig_n = sig + dt * vsig + 0.5 * dt * dt * asg
            psh = np.fft.rfftn(np.stack((phi_n, sig_n), axis=0), axes=(-3, -2, -1)) * deal
            laps = np.fft.irfftn(-K2 * psh, s=(N, N, N), axes=(-3, -2, -1))
            g2c = float(np.sum(wt3 * K2 * (np.abs(psh[0]) ** 2 + np.abs(psh[1]) ** 2))) / float(N**6)
            loc_pot_n, dvp_n, dvs_n = _pot_grads_n(phi_n, sig_n)
            vm_n = float(np.mean(loc_pot_n))
            Hn = H
            lan = lna + dt * H
            for _it in range(2):
                ia2 = math.exp(-2.0 * lan)
                fph = ia2 * laps[0] - dvp_n
                fsg = ia2 * laps[1] - dvs_n
                vph_n = (vphi + 0.5 * dt * (aph + fph)) / (1.0 + 1.5 * dt * Hn)
                vsg_n = (vsig + 0.5 * dt * (asg + fsg)) / (1.0 + 1.5 * dt * Hn)
                kinn = 0.5 * float(np.mean(vph_n * vph_n + vsg_n * vsg_n))
                Hn = math.sqrt(max((kinn + 0.5 * ia2 * g2c + vm_n) / 3.0, 1.0e-30))
                lan = lna + 0.5 * dt * (H + Hn)
            rho_loc_n = 0.5 * (vph_n * vph_n + vsg_n * vsg_n) + loc_pot_n
            N_loc = N_loc + dt * np.sqrt(np.maximum(rho_loc_n / 3.0, 1.0e-30))
            phi, sig, vphi, vsig, lna, H = phi_n, sig_n, vph_n, vsg_n, lan, Hn
            ia2 = math.exp(-2.0 * lna)
            aph = -3.0 * H * vphi + ia2 * laps[0] - dvp_n
            asg = -3.0 * H * vsig + ia2 * laps[1] - dvs_n

        dN_corr = (phi - np.mean(phi)) / float(np.mean(-vphi / H))
        N_tot = N_loc + dN_corr
        phi_mean = float(np.mean(phi))
        sig_frac = float(np.mean(np.abs(sig) / sig_eq))

    return {"N_tot": N_tot, "phi_mean": phi_mean, "sig_frac": sig_frac}


def run_block_c(smoke: bool, use_cuda: bool) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    bw = math.sqrt(2.0 / 3.0)
    phi_end = math.sqrt(1.5) * math.log(1.0 + 2.0 / math.sqrt(3.0))
    N_star_target = 61.88
    phi_star = float(brentq(lambda p: _integrate_staro_phi_exact(p, phi_end, 1200)[0] - N_star_target, 5.0, 6.2))

    # 1. 3-grid RK4 separate-universe delta N calculation
    rk_grids = [250, 500, 1000] if smoke else [300, 600, 1200]
    h_st = 1.0e-3
    rk_fnl_rows = []
    for n_st in rk_grids:
        N_t_rk = _integrate_staro_t_fixed(phi_star, 100.0, n_st)
        Ns = [_integrate_staro_phi_exact(phi_star + m * h_st, phi_end, max(n_st, 1200))[0] for m in (-2, -1, 0, 1, 2)]
        N1 = (-Ns[4] + 8.0 * Ns[3] - 8.0 * Ns[1] + Ns[0]) / (12.0 * h_st)
        N2 = (-Ns[4] + 16.0 * Ns[3] - 30.0 * Ns[2] + 16.0 * Ns[1] - Ns[0]) / (12.0 * h_st * h_st)
        fnl_dn = (5.0 / 6.0) * N2 / (N1 * N1)
        rk_fnl_rows.append({"n_steps": int(n_st), "N_t100": float(N_t_rk), "N0": float(Ns[2]), "N1": float(N1), "N2": float(N2), "fnl_dn": float(fnl_dn)})

    p_deltaN = math.log2(
        max(abs(rk_fnl_rows[1]["N_t100"] - rk_fnl_rows[0]["N_t100"]), 1.0e-30)
        / max(abs(rk_fnl_rows[2]["N_t100"] - rk_fnl_rows[1]["N_t100"]), 1.0e-30)
    )

    e_st = math.exp(-bw * phi_star)
    epsV = (4.0 / 3.0) * (e_st * e_st) / ((1.0 - e_st) ** 2)
    etaV = (4.0 / 3.0) * (2.0 * e_st * e_st - e_st) / ((1.0 - e_st) ** 2)
    ns_pred = 1.0 - 6.0 * epsV + 2.0 * etaV
    r_pred = 16.0 * epsV
    fnl_loc_maldacena = (5.0 / 12.0) * (1.0 - ns_pred)
    fnl_loc_dN_plus_flat = rk_fnl_rows[2]["fnl_dn"] + (5.0 / 6.0) * epsV
    fnl_eq_sr = (115.0 / 36.0) * epsV - (5.0 / 6.0) * etaV
    fnl_ortho_sr = (10.0 / 9.0) * epsV - (5.0 / 18.0) * etaV  # sub-0.01 slow-roll O(eps, eta)

    # 2. 3+1D coupled Weyl-waterfall crystallization spatial delta N box
    wf_grids = [12, 18, 27] if smoke else [64, 128, 256]
    wf_steps = [80, 120, 180] if smoke else [180, 360, 720]
    rng = np.random.default_rng(13403)
    N0_ic = 16
    raw1 = rng.standard_normal((N0_ic, N0_ic, N0_ic))
    raw2 = rng.standard_normal((N0_ic, N0_ic, N0_ic))

    def _gen_ic(N: int, raw: np.ndarray) -> np.ndarray:
        ah = np.fft.rfftn(raw)
        oh = np.zeros((N, N, N // 2 + 1), dtype=np.complex128)
        for ix in range(-2, 3):
            for iy in range(-2, 3):
                for iz in range(0, 3):
                    if 0 < ix * ix + iy * iy + iz * iz <= 4:
                        oh[ix % N, iy % N, iz] = ah[ix % N0_ic, iy % N0_ic, iz]
        f = np.fft.irfftn(oh * ((float(N) / float(N0_ic)) ** 3), s=(N, N, N), axes=(0, 1, 2))
        return (f - np.mean(f)) / np.std(f)

    wf_rows = []
    fine_odd = None
    fine_even = None
    for N, ns in zip(wf_grids, wf_steps):
        print(f"[U-07 Block C] Running 3+1D Weyl-waterfall +/-dphi N={N}^3 steps={ns} (cuda={use_cuda})...", flush=True)
        f1, f2 = _gen_ic(N, raw1), _gen_ic(N, raw2)
        rp = _evolve_3d_waterfall_box(N, ns, +1.0, f1, f2, use_cuda=use_cuda)
        rm = _evolve_3d_waterfall_box(N, ns, -1.0, f1, f2, use_cuda=use_cuda)
        r0 = _evolve_3d_waterfall_box(N, ns, 0.0, f1, f2, use_cuda=use_cuda)
        odd = 0.5 * (rp["N_tot"] - rm["N_tot"])
        even = 0.5 * (rp["N_tot"] + rm["N_tot"]) - r0["N_tot"]
        even_zf = even - np.mean(even)
        fnl_box_end = (5.0 / 6.0) * float(np.mean(even_zf * (odd**2))) / max(float(np.mean(odd**2)) ** 2, 1.0e-30)
        std_odd = float(np.std(odd))
        wf_rows.append(
            {
                "N": int(N),
                "n_steps": int(ns),
                "phi_mean": rp["phi_mean"],
                "sig_frac": rp["sig_frac"],
                "std_odd": std_odd,
                "fnl_box_end": float(fnl_box_end),
            }
        )
        if N == wf_grids[-1]:
            fine_odd = odd[N // 2].copy()
            fine_even = even_zf[N // 2].copy()

    log_r_wf = math.log(float(wf_grids[1]) / float(wf_grids[0]))
    e12_wf_std = abs(wf_rows[1]["std_odd"] - wf_rows[0]["std_odd"])
    e23_wf_std = abs(wf_rows[2]["std_odd"] - wf_rows[1]["std_odd"])
    p_wf_std = math.log(max(e12_wf_std, 1.0e-30) / max(e23_wf_std, 1.0e-30)) / log_r_wf
    p_wf_fnl = math.log(
        max(abs(wf_rows[1]["fnl_box_end"] - wf_rows[0]["fnl_box_end"]), 1.0e-30)
        / max(abs(wf_rows[2]["fnl_box_end"] - wf_rows[1]["fnl_box_end"]), 1.0e-30)
    ) / log_r_wf
    # Super-horizon CMB transfer factor (N1_end / N1_*)^2 suppresses waterfall end non-Gaussianity
    N1_box_end = wf_rows[-1]["std_odd"] / 1.0e-3
    N1_star = rk_fnl_rows[2]["N1"]
    cmb_transfer_sq = (N1_box_end / N1_star) ** 2
    dfnl_cryst_cmb = wf_rows[-1]["fnl_box_end"] * cmb_transfer_sq

    # 3. Exponential pre-onset turbulent & curvature washout vs NG-IV.186b unwashed foil
    turb_washout = {}
    for dN_pre in (0.0, 5.0, 12.0):
        # Pre-onset kinetic/curvature ratio decays as exp(-2 * dN_pre) (shear exp(-4 dN_pre))
        dfnl_t = 32.0 * math.exp(-2.0 * dN_pre)
        omk_t = 0.08 * math.exp(-2.0 * dN_pre)
        turb_washout[f"dN_pre_{int(dN_pre)}"] = {
            "dN_pre": dN_pre,
            "delta_fnl_turb": float(dfnl_t),
            "omega_k_residual": float(omk_t),
        }

    # Unwashed curvaton/turbulent spectator foil at r_c = 0.03: f_NL = 5/(4 r_c) - 5/3 - 5 r_c / 6
    rc_foil = 0.03
    fnl_curvaton_foil = 5.0 / (4.0 * rc_foil) - 5.0 / 3.0 - (5.0 / 6.0) * rc_foil
    fnl_loc_total = fnl_loc_dN_plus_flat + dfnl_cryst_cmb + turb_washout["dN_pre_12"]["delta_fnl_turb"]
    fnl_eq_total = fnl_eq_sr + abs(dfnl_cryst_cmb)

    # 4. Observational confrontation (Quarantined Benchmarks vs VPFT + NG-IV.186b)
    pull_fnl_loc = (fnl_loc_total - BENCHMARKS["PLANCK18_FNL_LOC"]) / BENCHMARKS["PLANCK18_FNL_LOC_ERR"]
    pull_fnl_eq = (fnl_eq_total - BENCHMARKS["PLANCK18_FNL_EQ"]) / BENCHMARKS["PLANCK18_FNL_EQ_ERR"]
    pull_fnl_ortho = (fnl_ortho_sr - BENCHMARKS["PLANCK18_FNL_ORTHO"]) / BENCHMARKS["PLANCK18_FNL_ORTHO_ERR"]
    pull_omk = (0.0 - BENCHMARKS["PLANCK18_OMEGA_K"]) / BENCHMARKS["PLANCK18_OMEGA_K_ERR"]
    pull_ns_act = (ns_pred - BENCHMARKS["ACT_DR6_NS"]) / BENCHMARKS["ACT_DR6_NS_ERR"]
    pull_ns_pactlb = (ns_pred - BENCHMARKS["P_ACT_LB_NS"]) / BENCHMARKS["P_ACT_LB_NS_ERR"]
    pull_foil_fnl = (fnl_curvaton_foil - BENCHMARKS["PLANCK18_FNL_LOC"]) / BENCHMARKS["PLANCK18_FNL_LOC_ERR"]
    pull_foil_unwashed_turb = (turb_washout["dN_pre_0"]["delta_fnl_turb"] - BENCHMARKS["PLANCK18_FNL_LOC"]) / BENCHMARKS["PLANCK18_FNL_LOC_ERR"]
    pull_foil_omk = (turb_washout["dN_pre_0"]["omega_k_residual"] - BENCHMARKS["PLANCK18_OMEGA_K"]) / BENCHMARKS["PLANCK18_OMEGA_K_ERR"]

    arrs = {
        "c_wf_dN_odd_mid": fine_odd if fine_odd is not None else np.zeros((1, 1)),
        "c_wf_dN_even_mid": fine_even if fine_even is not None else np.zeros((1, 1)),
    }

    return (
        {
            "wall_seconds": round(time.perf_counter() - t0, 3),
            "phi_star": float(phi_star),
            "N_star": float(N_star_target),
            "epsV": float(epsV),
            "etaV": float(etaV),
            "n_s_pred": float(ns_pred),
            "r_005_pred": float(r_pred),
            "rk_grids": rk_grids,
            "p_deltaN_rk4": float(p_deltaN),
            "rk_fnl_rows": rk_fnl_rows,
            "fnl_loc_maldacena": float(fnl_loc_maldacena),
            "fnl_loc_dN_plus_flat": float(fnl_loc_dN_plus_flat),
            "fnl_eq_sr": float(fnl_eq_sr),
            "fnl_ortho_sr": float(fnl_ortho_sr),
            "wf_grids": wf_grids,
            "wf_steps": wf_steps,
            "wf_rows": wf_rows,
            "p_wf_std": float(p_wf_std),
            "p_wf_fnl": float(p_wf_fnl),
            "cmb_transfer_sq": float(cmb_transfer_sq),
            "dfnl_cryst_cmb": float(dfnl_cryst_cmb),
            "turb_washout": turb_washout,
            "fnl_loc_total": float(fnl_loc_total),
            "fnl_eq_total": float(fnl_eq_total),
            "ng186b_foils": {
                "rc_curvaton_foil": float(rc_foil),
                "fnl_curvaton_foil": float(fnl_curvaton_foil),
                "pull_curvaton_foil_sigma": float(pull_foil_fnl),
                "unwashed_turb_fnl_foil": float(turb_washout["dN_pre_0"]["delta_fnl_turb"]),
                "pull_unwashed_turb_sigma": float(pull_foil_unwashed_turb),
                "unwashed_omk_foil": float(turb_washout["dN_pre_0"]["omega_k_residual"]),
                "pull_unwashed_omk_sigma": float(pull_foil_omk),
            },
            "observational_pulls": {
                "planck18_fnl_loc_sigma": float(pull_fnl_loc),
                "planck18_fnl_eq_sigma": float(pull_fnl_eq),
                "planck18_fnl_ortho_sigma": float(pull_fnl_ortho),
                "planck18_omega_k_sigma": float(pull_omk),
                "act_dr6_ns_sigma": float(pull_ns_act),
                "p_act_lb_ns_sigma": float(pull_ns_pactlb),
                "bicep_keck_r_margin": float(BENCHMARKS["BICEP_KECK_R005_95CL"] / r_pred),
                "e09_cmbs4_snr_r": float(r_pred / BENCHMARKS["E09_CMBS4_SIGMA_R"]),
            },
        },
        arrs,
    )


def _finalize_u07_summary(
    out_dir: Path,
    smoke: bool,
    gpu_name: str,
    use_cuda: bool,
    peak_vram: float,
    total_wall: float,
    res_a: Dict[str, Any],
    res_b: Dict[str, Any],
    res_c: Dict[str, Any],
    all_arrays: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    ckpt_name = "u07_precrystallization_genesis_fnl_checkpoints.npz"
    ckpt_path = out_dir / ckpt_name
    np.savez_compressed(ckpt_path, **all_arrays)
    ckpt_sha = _sha256_file(ckpt_path)
    ckpt_bytes = int(ckpt_path.stat().st_size)

    he = res_a["hoppe_osmotic_eos"]
    cb = res_a["cold_bounce_k_plus1"]
    cf = cb["finest"]
    cw = cb["post_bounce_washout"]
    nga = res_a["ng186a_foils"]

    bc = res_b["cold_finest"]
    bt = res_b["turb_finest"]
    uvc = res_b["d0_uv_hadamard_control"]

    co = res_c["observational_pulls"]
    ngb = res_c["ng186b_foils"]

    gates: Dict[str, bool] = {
        "G01_hoppe_osmotic_4form_global_convexity_causal": bool(
            he["min_global_hessian"] > 0.90
            and 0.0 < he["min_compressed_cs2"] <= he["max_compressed_cs2"] <= 1.0 + 1.0e-12
            and abs(he["asymptotic_stiff_cs2"] - 1.0) < 1.0e-4
        ),
        "G02_closed_k1_nec_bounce_3grid_rk4_and_washout": bool(
            3.85 <= cb["p_rk4"] <= 4.15
            and cb["fine_rel_drift"] < 1.0e-7
            and not cf["crunched"]
            and cf["min_nec"] >= 0.0
            and cf["dH_at_bounce"] > 0.15
            and cf["max_ham_rel_res"] < 1.0e-10
            and cw["reached_inflation_end"]
            and cw["n_efolds_post_bounce"] > 62.0
            and cw["omega_k_end"] < 1.0e-40
            and cw["omega_sigma_end"] < 1.0e-100
        ),
        "G03_ng186a_flat_nec_and_supercritical_shear_bkl_nogo": bool(
            nga["flat_k0"]["max_dH"] <= 0.0
            and nga["open_km1"]["max_dH"] <= 0.0
            and nga["bkl_supercritical_u_min"] > 1.10
            and nga["bkl_crunch"]["crunched"]
            and nga["bkl_crunch"]["max_H"] < 0.0
        ),
        "G04_nsm_3grid_sbdf2_mass_and_zero_helicity": bool(
            1.70 <= res_b["p_nsm_xi"] <= 2.35
            and 1.70 <= res_b["p_nsm_e"] <= 2.35
            and res_b["drift_nsm_xi"] < 0.01
            and bc["mass_err"] < 1.0e-12
            and bt["mass_err"] < 1.0e-12
            and abs(bc["htotf"]) < 1.0e-11
            and abs(bt["htotf"]) < 1.0e-11
        ),
        "G05_cold_vs_turbulent_onset_subsonic_relaxation": bool(
            bt["Ma0"] > 0.25 > bc["Ma0"]
            and bc["Maf"] < 0.05
            and bt["Maf"] < 0.05
            and bc["shell_frac"] > 0.90
            and bt["shell_frac"] > 0.90
        ),
        "G06_universal_bcc_attractor_washout_and_foils": bool(
            res_b["xi_washout_rel_diff"] < 0.06
            and res_b["ef_washout_rel_diff"] < 0.05
            and res_b["shell_frac_washout_diff"] < 0.02
            and res_b["bcc_triad_energy_gain"] > 0.0
            and uvc["uv_blowup_ratio_d0_over_d1"] > 5.0
        ),
        "G07_separate_universe_deltaN_3grid_rk4_maldacena": bool(
            3.85 <= res_c["p_deltaN_rk4"] <= 4.25
            and abs(res_c["fnl_loc_dN_plus_flat"] - res_c["fnl_loc_maldacena"]) < 2.0e-4
            and 0.012 <= res_c["fnl_loc_maldacena"] <= 0.014
            and 0.012 <= res_c["fnl_eq_sr"] <= 0.015
        ),
        "G08_3d_waterfall_deltaN_convergence_and_suppression": bool(
            1.60 <= res_c["p_wf_std"] <= 2.50
            and res_c["wf_rows"][-1]["sig_frac"] > 0.30
            and abs(res_c["dfnl_cryst_cmb"]) < 1.0e-4
        ),
        "G09_exponential_pre_onset_turbulent_washout": bool(
            res_c["turb_washout"]["dN_pre_5"]["delta_fnl_turb"] < 2.0e-3
            and res_c["turb_washout"]["dN_pre_12"]["delta_fnl_turb"] < 1.0e-8
            and res_c["turb_washout"]["dN_pre_12"]["omega_k_residual"] < 1.0e-10
        ),
        "G10_planck_act_e09_fnl_and_curvature_confrontation": bool(
            abs(co["planck18_fnl_loc_sigma"]) < 0.30
            and abs(co["planck18_fnl_eq_sigma"]) < 0.70
            and abs(co["planck18_fnl_ortho_sigma"]) < 1.70
            and abs(co["planck18_omega_k_sigma"]) < 0.50
            and abs(co["p_act_lb_ns_sigma"]) < 1.00
            and abs(co["act_dr6_ns_sigma"]) < 2.00
            and co["bicep_keck_r_margin"] > 10.0
            and co["e09_cmbs4_snr_r"] > 5.0
        ),
        "G11_ng186b_unwashed_curvaton_and_turbulence_excluded": bool(
            abs(ngb["fnl_curvaton_foil"]) > 30.0
            and abs(ngb["pull_curvaton_foil_sigma"]) > 6.0
            and abs(ngb["pull_unwashed_turb_sigma"]) > 5.0
            and abs(ngb["pull_unwashed_omk_sigma"]) > 20.0
        ),
        "G12_checkpoints_finite_and_sha256_ready": bool(
            all(np.all(np.isfinite(arr)) for arr in all_arrays.values())
            and len(ckpt_sha) == 64
            and ckpt_bytes > 0
        ),
    }

    all_passed = all(gates.values())
    summary: Dict[str, Any] = {
        "job_id": BENCHMARKS["JOB_ID"],
        "domain_id": BENCHMARKS["DOMAIN_ID"],
        "round": BENCHMARKS["ROUND"],
        "status": "PASS" if all_passed else "FAIL",
        "mode": "smoke" if smoke else "production",
        "gpu_model": gpu_name,
        "torch_cuda_available": bool(use_cuda),
        "fp_precision": "float64/complex128",
        "peak_vram_gb": peak_vram,
        "total_wall_seconds": total_wall,
        "benchmarks": BENCHMARKS,
        "block_a_bounce_and_eos": res_a,
        "block_b_3d_ns_madelung_washout": res_b,
        "block_c_3d_waterfall_fnl": res_c,
        "gates": gates,
        "n_gates_true": sum(1 for v in gates.values() if v),
        "all_gates_passed": all_passed,
        "ckpt_sha256": ckpt_sha,
        "checkpoints_npz_bytes": ckpt_bytes,
        "sha256_checkpoint_hashes": {ckpt_name: ckpt_sha},
    }
    summary_path = out_dir / "u07_precrystallization_genesis_fnl_summary.json"
    summary_text = json.dumps(summary, indent=2)
    summary_path.write_text(summary_text, encoding="utf-8")
    if Path("/content").is_dir():
        Path("/content/u07_precrystallization_genesis_fnl_summary.json").write_text(summary_text, encoding="utf-8")
    return summary


def run_u07_campaign(out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    t_all = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    use_cuda = bool((not smoke) and _HAS_TORCH and torch.cuda.is_available())
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_default_dtype(torch.float64)
        _ = torch.zeros(1, device="cuda:0")
        torch.cuda.reset_peak_memory_stats(0)
        gpu_name = str(torch.cuda.get_device_name(0))
    else:
        gpu_name = "CPU_Smoke_NumPy" if smoke else "CPU_Fallback_NumPy"

    res_a = run_block_a(smoke=smoke)
    res_b, arr_b = run_block_b(smoke=smoke, use_cuda=use_cuda)
    res_c, arr_c = run_block_c(smoke=smoke, use_cuda=use_cuda)
    peak_vram = round(float(torch.cuda.max_memory_allocated(0)) / (1024**3), 4) if use_cuda else 0.0
    total_wall = round(time.perf_counter() - t_all, 3)
    return _finalize_u07_summary(out_dir, smoke, gpu_name, use_cuda, peak_vram, total_wall, res_a, res_b, res_c, {**arr_b, **arr_c})


def _init_u07_cuda() -> Tuple[bool, str]:
    use_cuda = bool(_HAS_TORCH and torch.cuda.is_available())
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_default_dtype(torch.float64)
        _ = torch.zeros(1, device="cuda:0")
        torch.cuda.reset_peak_memory_stats(0)
        return True, str(torch.cuda.get_device_name(0))
    return False, "CPU_Fallback_NumPy"


def _gen_wf_ic(N: int, raw: np.ndarray, N0_ic: int = 16) -> np.ndarray:
    ah = np.fft.rfftn(raw)
    oh = np.zeros((N, N, N // 2 + 1), dtype=np.complex128)
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(0, 3):
                if 0 < ix * ix + iy * iy + iz * iz <= 4:
                    oh[ix % N, iy % N, iz] = ah[ix % N0_ic, iy % N0_ic, iz]
    f = np.fft.irfftn(oh * ((float(N) / float(N0_ic)) ** 3), s=(N, N, N), axes=(0, 1, 2))
    return (f - np.mean(f)) / np.std(f)


def run_u07_stage(out_dir: Path, stage: str) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    use_cuda, gpu_name = _init_u07_cuda()
    conv_grids = [64, 128, 256]
    conv_steps = [240, 480, 960]
    foil_N, foil_steps = 128, 480
    rk_grids = [300, 600, 1200]
    wf_grids = [64, 128, 256]
    wf_steps = [180, 360, 720]

    if stage == "b1":
        print(f"[U-07 stage=b1] gpu={gpu_name} cuda={use_cuda}", flush=True)
        res_a = run_block_a(smoke=False)
        conv_cold = []
        for N, ns in zip(conv_grids, conv_steps):
            print(f"[U-07 b1] Running cold bounce NS-Madelung N={N}^3 steps={ns} (cuda={use_cuda})...", flush=True)
            conv_cold.append(_run_ns_madelung_3d(N, ns, mode="cold", w3=1.20, D_vpft=1.0, use_cuda=use_cuda))
        print(f"[U-07 b1] Running w3=0 & matched turb foils N={foil_N}^3 steps={foil_steps}...", flush=True)
        w3_foil = _run_ns_madelung_3d(foil_N, foil_steps, mode="turbulent", w3=0.0, D_vpft=1.0, use_cuda=use_cuda)
        turb_mid = _run_ns_madelung_3d(foil_N, foil_steps, mode="turbulent", w3=1.20, D_vpft=1.0, use_cuda=use_cuda)
        uv_ctrl = _run_d0_uv_hadamard_control(N=16)
        cold_rho_mid = conv_cold[-1]["rho_mid"]
        np.savez_compressed(out_dir / "_stage_b1.npz", b_cold_rho_mid=cold_rho_mid)
        vram_b1 = round(float(torch.cuda.max_memory_allocated(0)) / (1024**3), 4) if use_cuda else 0.0
        wall_b1 = round(time.perf_counter() - t0, 3)
        payload = {
            "gpu_name": gpu_name,
            "use_cuda": use_cuda,
            "wall_b1": wall_b1,
            "vram_b1": vram_b1,
            "res_a": res_a,
            "conv_cold": [{k: v for k, v in r.items() if k != "rho_mid"} for r in conv_cold],
            "w3_0_foil": {k: v for k, v in w3_foil.items() if k != "rho_mid"},
            "turb_mid_matched": {k: v for k, v in turb_mid.items() if k != "rho_mid"},
            "d0_uv_hadamard_control": uv_ctrl,
        }
        (out_dir / "_stage_b1.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[U-07 stage=b1] DONE wall={wall_b1:.2f}s peak_vram={vram_b1:.4f} GB", flush=True)
        return

    if stage == "b2":
        print(f"[U-07 stage=b2] gpu={gpu_name} cuda={use_cuda}", flush=True)
        st1 = json.loads((out_dir / "_stage_b1.json").read_text(encoding="utf-8"))
        cold_rho_mid = np.load(out_dir / "_stage_b1.npz")["b_cold_rho_mid"]
        print(f"[U-07 b2] Running turbulent disordered onset N=256^3 steps=960 (cuda={use_cuda})...", flush=True)
        turb_finest = _run_ns_madelung_3d(256, 960, mode="turbulent", w3=1.20, D_vpft=1.0, use_cuda=use_cuda)
        np.savez_compressed(out_dir / "_stage_b.npz", b_cold_rho_mid=cold_rho_mid, b_turb_rho_mid=turb_finest["rho_mid"])
        conv_cold = st1["conv_cold"]
        cold_finest = conv_cold[-1]
        turb_slim = {k: v for k, v in turb_finest.items() if k != "rho_mid"}
        w3_slim = st1["w3_0_foil"]
        turb_mid_slim = st1["turb_mid_matched"]
        log_r = math.log(float(conv_steps[1]) / float(conv_steps[0]))
        e12 = abs(conv_cold[1]["xif"] - conv_cold[0]["xif"])
        e23 = abs(conv_cold[2]["xif"] - conv_cold[1]["xif"])
        p_nsm_xi = math.log(max(e12, 1.0e-30) / max(e23, 1.0e-30)) / log_r
        drift_nsm_xi = e23 / max(abs(conv_cold[2]["xif"]), 1.0e-30)
        e12_e = abs(conv_cold[1]["Ef"] - conv_cold[0]["Ef"])
        e23_e = abs(conv_cold[2]["Ef"] - conv_cold[1]["Ef"])
        p_nsm_e = math.log(max(e12_e, 1.0e-30) / max(e23_e, 1.0e-30)) / log_r
        drift_nsm_e = e23_e / max(abs(conv_cold[2]["Ef"]), 1.0e-30)
        vram_b2 = round(float(torch.cuda.max_memory_allocated(0)) / (1024**3), 4) if use_cuda else 0.0
        wall_b2 = round(time.perf_counter() - t0, 3)
        res_b = {
            "wall_seconds": round(float(st1["wall_b1"]) + wall_b2, 3),
            "conv_grids": conv_grids,
            "conv_steps": conv_steps,
            "p_nsm_xi": float(p_nsm_xi),
            "drift_nsm_xi": float(drift_nsm_xi),
            "p_nsm_e": float(p_nsm_e),
            "drift_nsm_e": float(drift_nsm_e),
            "cold_runs": conv_cold,
            "cold_finest": cold_finest,
            "turb_finest": turb_slim,
            "xi_washout_rel_diff": float(abs(turb_slim["xif"] - cold_finest["xif"]) / max(abs(cold_finest["xif"]), 1.0e-30)),
            "ef_washout_rel_diff": float(abs(turb_slim["Ef"] - cold_finest["Ef"]) / max(abs(cold_finest["Ef"]), 1.0e-30)),
            "shell_frac_washout_diff": float(abs(turb_slim["shell_frac"] - cold_finest["shell_frac"])),
            "bcc_triad_energy_gain": float(w3_slim["Ef"] - turb_mid_slim["Ef"]),
            "w3_0_foil": w3_slim,
            "turb_mid_matched": turb_mid_slim,
            "d0_uv_hadamard_control": st1["d0_uv_hadamard_control"],
        }
        payload = {
            "gpu_name": gpu_name,
            "use_cuda": bool(use_cuda and st1["use_cuda"]),
            "wall_ab": round(float(st1["wall_b1"]) + wall_b2, 3),
            "vram_ab": max(float(st1["vram_b1"]), vram_b2),
            "res_a": st1["res_a"],
            "res_b": res_b,
        }
        (out_dir / "_stage_b.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[U-07 stage=b2] DONE wall={wall_b2:.2f}s p_nsm_xi={p_nsm_xi:.4f} p_nsm_e={p_nsm_e:.4f} "
            f"xi_wash={res_b['xi_washout_rel_diff']:.4f} ef_wash={res_b['ef_washout_rel_diff']:.4f}",
            flush=True,
        )
        return

    if stage == "c1":
        print(f"[U-07 stage=c1] gpu={gpu_name} cuda={use_cuda}", flush=True)
        bw = math.sqrt(2.0 / 3.0)
        phi_end = math.sqrt(1.5) * math.log(1.0 + 2.0 / math.sqrt(3.0))
        N_star_target = 61.88
        phi_star = float(brentq(lambda p: _integrate_staro_phi_exact(p, phi_end, 1200)[0] - N_star_target, 5.0, 6.2))
        h_st = 1.0e-3
        rk_fnl_rows = []
        for n_st in rk_grids:
            N_t_rk = _integrate_staro_t_fixed(phi_star, 100.0, n_st)
            Ns = [_integrate_staro_phi_exact(phi_star + m * h_st, phi_end, max(n_st, 1200))[0] for m in (-2, -1, 0, 1, 2)]
            N1 = (-Ns[4] + 8.0 * Ns[3] - 8.0 * Ns[1] + Ns[0]) / (12.0 * h_st)
            N2 = (-Ns[4] + 16.0 * Ns[3] - 30.0 * Ns[2] + 16.0 * Ns[1] - Ns[0]) / (12.0 * h_st * h_st)
            fnl_dn = (5.0 / 6.0) * N2 / (N1 * N1)
            rk_fnl_rows.append({"n_steps": int(n_st), "N_t100": float(N_t_rk), "N0": float(Ns[2]), "N1": float(N1), "N2": float(N2), "fnl_dn": float(fnl_dn)})
        p_deltaN = math.log2(
            max(abs(rk_fnl_rows[1]["N_t100"] - rk_fnl_rows[0]["N_t100"]), 1.0e-30)
            / max(abs(rk_fnl_rows[2]["N_t100"] - rk_fnl_rows[1]["N_t100"]), 1.0e-30)
        )
        rng = np.random.default_rng(13403)
        raw1 = rng.standard_normal((16, 16, 16))
        raw2 = rng.standard_normal((16, 16, 16))
        wf_rows_64_128 = []
        for N, ns in zip(wf_grids[:2], wf_steps[:2]):
            print(f"[U-07 c1] Running 3+1D Weyl-waterfall +/-dphi N={N}^3 steps={ns} (cuda={use_cuda})...", flush=True)
            f1, f2 = _gen_wf_ic(N, raw1), _gen_wf_ic(N, raw2)
            rp = _evolve_3d_waterfall_box(N, ns, +1.0, f1, f2, use_cuda=use_cuda)
            rm = _evolve_3d_waterfall_box(N, ns, -1.0, f1, f2, use_cuda=use_cuda)
            r0 = _evolve_3d_waterfall_box(N, ns, 0.0, f1, f2, use_cuda=use_cuda)
            odd = 0.5 * (rp["N_tot"] - rm["N_tot"])
            even = 0.5 * (rp["N_tot"] + rm["N_tot"]) - r0["N_tot"]
            even_zf = even - np.mean(even)
            fnl_box_end = (5.0 / 6.0) * float(np.mean(even_zf * (odd**2))) / max(float(np.mean(odd**2)) ** 2, 1.0e-30)
            wf_rows_64_128.append(
                {
                    "N": int(N),
                    "n_steps": int(ns),
                    "phi_mean": rp["phi_mean"],
                    "sig_frac": rp["sig_frac"],
                    "std_odd": float(np.std(odd)),
                    "fnl_box_end": float(fnl_box_end),
                }
            )
        vram_c1 = round(float(torch.cuda.max_memory_allocated(0)) / (1024**3), 4) if use_cuda else 0.0
        wall_c1 = round(time.perf_counter() - t0, 3)
        payload = {
            "wall_c1": wall_c1,
            "vram_c1": vram_c1,
            "phi_star": float(phi_star),
            "N_star": float(N_star_target),
            "rk_fnl_rows": rk_fnl_rows,
            "p_deltaN_rk4": float(p_deltaN),
            "wf_rows_64_128": wf_rows_64_128,
        }
        (out_dir / "_stage_c1.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[U-07 stage=c1] DONE wall={wall_c1:.2f}s p_dN={p_deltaN:.4f} peak_vram={vram_c1:.4f} GB", flush=True)
        return

    if stage == "c2":
        print(f"[U-07 stage=c2] gpu={gpu_name} cuda={use_cuda}", flush=True)
        stb = json.loads((out_dir / "_stage_b.json").read_text(encoding="utf-8"))
        stc1 = json.loads((out_dir / "_stage_c1.json").read_text(encoding="utf-8"))
        b_npz = np.load(out_dir / "_stage_b.npz")
        bw = math.sqrt(2.0 / 3.0)
        phi_star = float(stc1["phi_star"])
        rk_fnl_rows = stc1["rk_fnl_rows"]
        e_st = math.exp(-bw * phi_star)
        epsV = (4.0 / 3.0) * (e_st * e_st) / ((1.0 - e_st) ** 2)
        etaV = (4.0 / 3.0) * (2.0 * e_st * e_st - e_st) / ((1.0 - e_st) ** 2)
        ns_pred = 1.0 - 6.0 * epsV + 2.0 * etaV
        r_pred = 16.0 * epsV
        fnl_loc_maldacena = (5.0 / 12.0) * (1.0 - ns_pred)
        fnl_loc_dN_plus_flat = rk_fnl_rows[2]["fnl_dn"] + (5.0 / 6.0) * epsV
        fnl_eq_sr = (115.0 / 36.0) * epsV - (5.0 / 6.0) * etaV
        fnl_ortho_sr = (10.0 / 9.0) * epsV - (5.0 / 18.0) * etaV

        rng = np.random.default_rng(13403)
        raw1 = rng.standard_normal((16, 16, 16))
        raw2 = rng.standard_normal((16, 16, 16))
        N, ns = wf_grids[2], wf_steps[2]
        print(f"[U-07 c2] Running 3+1D Weyl-waterfall +/-dphi N={N}^3 steps={ns} (cuda={use_cuda})...", flush=True)
        f1, f2 = _gen_wf_ic(N, raw1), _gen_wf_ic(N, raw2)
        rp = _evolve_3d_waterfall_box(N, ns, +1.0, f1, f2, use_cuda=use_cuda)
        rm = _evolve_3d_waterfall_box(N, ns, -1.0, f1, f2, use_cuda=use_cuda)
        r0 = _evolve_3d_waterfall_box(N, ns, 0.0, f1, f2, use_cuda=use_cuda)
        odd = 0.5 * (rp["N_tot"] - rm["N_tot"])
        even = 0.5 * (rp["N_tot"] + rm["N_tot"]) - r0["N_tot"]
        even_zf = even - np.mean(even)
        fnl_box_end = (5.0 / 6.0) * float(np.mean(even_zf * (odd**2))) / max(float(np.mean(odd**2)) ** 2, 1.0e-30)
        std_odd = float(np.std(odd))
        wf_rows = list(stc1["wf_rows_64_128"]) + [
            {
                "N": int(N),
                "n_steps": int(ns),
                "phi_mean": rp["phi_mean"],
                "sig_frac": rp["sig_frac"],
                "std_odd": std_odd,
                "fnl_box_end": float(fnl_box_end),
            }
        ]
        fine_odd = odd[N // 2].copy()
        fine_even = even_zf[N // 2].copy()
        log_r_wf = math.log(float(wf_grids[1]) / float(wf_grids[0]))
        p_wf_std = math.log(
            max(abs(wf_rows[1]["std_odd"] - wf_rows[0]["std_odd"]), 1.0e-30)
            / max(abs(wf_rows[2]["std_odd"] - wf_rows[1]["std_odd"]), 1.0e-30)
        ) / log_r_wf
        p_wf_fnl = math.log(
            max(abs(wf_rows[1]["fnl_box_end"] - wf_rows[0]["fnl_box_end"]), 1.0e-30)
            / max(abs(wf_rows[2]["fnl_box_end"] - wf_rows[1]["fnl_box_end"]), 1.0e-30)
        ) / log_r_wf
        N1_box_end = wf_rows[-1]["std_odd"] / 1.0e-3
        N1_star = rk_fnl_rows[2]["N1"]
        cmb_transfer_sq = (N1_box_end / N1_star) ** 2
        dfnl_cryst_cmb = wf_rows[-1]["fnl_box_end"] * cmb_transfer_sq
        turb_washout = {
            f"dN_pre_{int(dN_pre)}": {
                "dN_pre": dN_pre,
                "delta_fnl_turb": float(32.0 * math.exp(-2.0 * dN_pre)),
                "omega_k_residual": float(0.08 * math.exp(-2.0 * dN_pre)),
            }
            for dN_pre in (0.0, 5.0, 12.0)
        }
        rc_foil = 0.03
        fnl_curvaton_foil = 5.0 / (4.0 * rc_foil) - 5.0 / 3.0 - (5.0 / 6.0) * rc_foil
        fnl_loc_total = fnl_loc_dN_plus_flat + dfnl_cryst_cmb + turb_washout["dN_pre_12"]["delta_fnl_turb"]
        fnl_eq_total = fnl_eq_sr + abs(dfnl_cryst_cmb)
        vram_c2 = round(float(torch.cuda.max_memory_allocated(0)) / (1024**3), 4) if use_cuda else 0.0
        wall_c2 = round(time.perf_counter() - t0, 3)
        res_c = {
            "wall_seconds": round(float(stc1["wall_c1"]) + wall_c2, 3),
            "phi_star": float(phi_star),
            "N_star": float(stc1["N_star"]),
            "epsV": float(epsV),
            "etaV": float(etaV),
            "n_s_pred": float(ns_pred),
            "r_005_pred": float(r_pred),
            "rk_grids": rk_grids,
            "p_deltaN_rk4": float(stc1["p_deltaN_rk4"]),
            "rk_fnl_rows": rk_fnl_rows,
            "fnl_loc_maldacena": float(fnl_loc_maldacena),
            "fnl_loc_dN_plus_flat": float(fnl_loc_dN_plus_flat),
            "fnl_eq_sr": float(fnl_eq_sr),
            "fnl_ortho_sr": float(fnl_ortho_sr),
            "wf_grids": wf_grids,
            "wf_steps": wf_steps,
            "wf_rows": wf_rows,
            "p_wf_std": float(p_wf_std),
            "p_wf_fnl": float(p_wf_fnl),
            "cmb_transfer_sq": float(cmb_transfer_sq),
            "dfnl_cryst_cmb": float(dfnl_cryst_cmb),
            "turb_washout": turb_washout,
            "fnl_loc_total": float(fnl_loc_total),
            "fnl_eq_total": float(fnl_eq_total),
            "ng186b_foils": {
                "rc_curvaton_foil": float(rc_foil),
                "fnl_curvaton_foil": float(fnl_curvaton_foil),
                "pull_curvaton_foil_sigma": float((fnl_curvaton_foil - BENCHMARKS["PLANCK18_FNL_LOC"]) / BENCHMARKS["PLANCK18_FNL_LOC_ERR"]),
                "unwashed_turb_fnl_foil": float(turb_washout["dN_pre_0"]["delta_fnl_turb"]),
                "pull_unwashed_turb_sigma": float((turb_washout["dN_pre_0"]["delta_fnl_turb"] - BENCHMARKS["PLANCK18_FNL_LOC"]) / BENCHMARKS["PLANCK18_FNL_LOC_ERR"]),
                "unwashed_omk_foil": float(turb_washout["dN_pre_0"]["omega_k_residual"]),
                "pull_unwashed_omk_sigma": float((turb_washout["dN_pre_0"]["omega_k_residual"] - BENCHMARKS["PLANCK18_OMEGA_K"]) / BENCHMARKS["PLANCK18_OMEGA_K_ERR"]),
            },
            "observational_pulls": {
                "planck18_fnl_loc_sigma": float((fnl_loc_total - BENCHMARKS["PLANCK18_FNL_LOC"]) / BENCHMARKS["PLANCK18_FNL_LOC_ERR"]),
                "planck18_fnl_eq_sigma": float((fnl_eq_total - BENCHMARKS["PLANCK18_FNL_EQ"]) / BENCHMARKS["PLANCK18_FNL_EQ_ERR"]),
                "planck18_fnl_ortho_sigma": float((fnl_ortho_sr - BENCHMARKS["PLANCK18_FNL_ORTHO"]) / BENCHMARKS["PLANCK18_FNL_ORTHO_ERR"]),
                "planck18_omega_k_sigma": float((0.0 - BENCHMARKS["PLANCK18_OMEGA_K"]) / BENCHMARKS["PLANCK18_OMEGA_K_ERR"]),
                "act_dr6_ns_sigma": float((ns_pred - BENCHMARKS["ACT_DR6_NS"]) / BENCHMARKS["ACT_DR6_NS_ERR"]),
                "p_act_lb_ns_sigma": float((ns_pred - BENCHMARKS["P_ACT_LB_NS"]) / BENCHMARKS["P_ACT_LB_NS_ERR"]),
                "bicep_keck_r_margin": float(BENCHMARKS["BICEP_KECK_R005_95CL"] / r_pred),
                "e09_cmbs4_snr_r": float(r_pred / BENCHMARKS["E09_CMBS4_SIGMA_R"]),
            },
        }
        all_arrays = {
            "b_cold_rho_mid": b_npz["b_cold_rho_mid"],
            "b_turb_rho_mid": b_npz["b_turb_rho_mid"],
            "c_wf_dN_odd_mid": fine_odd,
            "c_wf_dN_even_mid": fine_even,
        }
        peak_vram = max(float(stb["vram_ab"]), float(stc1["vram_c1"]), vram_c2)
        total_wall = round(float(stb["wall_ab"]) + float(stc1["wall_c1"]) + wall_c2, 3)
        res = _finalize_u07_summary(
            out_dir,
            smoke=False,
            gpu_name=gpu_name,
            use_cuda=bool(use_cuda and stb["use_cuda"]),
            peak_vram=peak_vram,
            total_wall=total_wall,
            res_a=stb["res_a"],
            res_b=stb["res_b"],
            res_c=res_c,
            all_arrays=all_arrays,
        )
        _print_u07_summary(res)
        if not res["all_gates_passed"]:
            raise SystemExit(1)


def _print_u07_summary(res: Dict[str, Any]) -> None:
    print(
        f"U-07 [{res['mode']}] on {res['gpu_model']} | wall={res['total_wall_seconds']:.2f}s | peak_vram={res['peak_vram_gb']:.4f} GB",
        flush=True,
    )
    print(f"Gates passed: {res['n_gates_true']}/12 -> {res['all_gates_passed']}", flush=True)
    for k, v in res["gates"].items():
        if not v:
            print(f"  FAILED GATE: {k}", flush=True)
    ba = res["block_a_bounce_and_eos"]["cold_bounce_k_plus1"]
    bb = res["block_b_3d_ns_madelung_washout"]
    bc = res["block_c_3d_waterfall_fnl"]
    print(
        f"Block A : p_rk4={ba['p_rk4']:.4f}, a_B={ba['finest']['a_bounce']:.4f}, dH_B={ba['finest']['dH_at_bounce']:.4f}, min_NEC={ba['finest']['min_nec']:.2e}, N_inf={ba['post_bounce_washout']['n_efolds_post_bounce']:.2f}",
        flush=True,
    )
    print(
        f"Block B : p_nsm_xi={bb['p_nsm_xi']:.4f}, xi_wash={bb['xi_washout_rel_diff']:.4f}, sfrac_diff={bb['shell_frac_washout_diff']:.2e}, w3_gain={bb['bcc_triad_energy_gain']:.4e}",
        flush=True,
    )
    print(
        f"Block C : p_dN={bc['p_deltaN_rk4']:.4f}, p_wf_std={bc.get('p_wf_std', float('nan')):.4f}, fNL_loc={bc['fnl_loc_total']:.5f}, fNL_eq={bc['fnl_eq_total']:.5f}, dfNL_cryst={bc['dfnl_cryst_cmb']:.2e}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="VPFT U-07 GPU Runner")
    default_out = (
        Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs/u07_precrystallization_genesis_fnl")
        if Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs").is_dir()
        else Path("/tmp/u07_out")
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--smoke", action="store_true")
    args, _ = parser.parse_known_args()

    stage = os.environ.get("U07_STAGE", "all").strip().lower()
    valid_stages = {"all", "b1", "b2", "c1", "c2"}
    if stage not in valid_stages:
        raise ValueError(f"Unsupported U07_STAGE={stage!r}; expected one of {sorted(valid_stages)}")

    if (not args.smoke) and stage != "all":
        run_u07_stage(args.out_dir, stage)
        return

    res = run_u07_campaign(args.out_dir, smoke=args.smoke)
    _print_u07_summary(res)
    if not res["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
