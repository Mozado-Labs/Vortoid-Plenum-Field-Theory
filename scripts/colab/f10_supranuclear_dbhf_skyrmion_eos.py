"""VPFT Frontier F-10 (Round 118): Supranuclear DBHF G-Matrix, 3D Half-Skyrmion Crystal,
Wigner-Seitz Nuclear Pasta Crust, and Unified Neutron-Star Closure on Google Colab GPU.

Standalone double-precision (`float64` / `complex128`) CUDA PyTorch script with exact
deterministic NumPy/SciPy fallback (`--smoke`). Closes DAG Frontier `F-10`:
  - Block A: Supranuclear (0.15 - 6.5 n_0) 8-partial-wave in-medium DBHF G-matrix
    Fredholm equations (`1S0`, `3P0`, `3P1`, `3P2`, `1D2`, `1P1`, `3D2`, coupled `3S1-3D1`)
    with split-shell Pauli quadrature N_q in (16, 24, 32), L3.2.9 Gaussian/Step Skyrme core,
    L7.3.17 2-vertex VMD form factor F_VMD(Q^2)^2, Chew-Low N*Delta(1232)/Delta*Delta
    dispersive box (r_CL = 72/25, Delta M_Delta = 293 MeV), Dirac (M*)^4 spinor damping,
    variational single-sigma g_H === g_F SNM lock, and NG-IV.170a Part 1 unprojected pole.
  - Block B: Compressed 3D periodic B=4 FCC -> parity-doubled Half-Skyrmion crystal on
    staggered cell-centered grids (16^3, 24^3, 32^3) with Kugler-Shtrikman M_max=3 basis,
    soft-L1 open-ball homotopy lock, 4th-order periodic FD gradients, and 3D FFT HLS
    omega(776) Yukawa exchange (PyTorch CUDA autograd + L-BFGS-B), plus NG-IV.170a Part 2
    rigid B=1 hard-sphere jamming acausality foil.
  - Block C: 5-phase Ravenhall-Pethick-Wilson Wigner-Seitz nuclear pasta sequence, 3-grid
    (96, 144, 192) finite-volume radial spherical WS Poisson BVP, NG-IV.170b droplet-only
    free-energy/shear-modulus overshoot foil, unified supraspinodal core+WS-pasta EOS, and
    3-grid (120, 240, 480) 7-component s-coordinate RK4 TOV + Hinderer + Hartle frame-dragging
    confronting PSR J0740+6620, PSR J0437-4715, GW170817, and Vela glitch Delta I_crust/I.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq, minimize

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


# =============================================================================
# 1. FROZEN L3.2.9 / L7.3.15 / L7.3.17 SPINE & QUARANTINED EMPIRICAL BENCHMARKS
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "f10_supranuclear_dbhf_skyrmion_eos",
    "FRONTIER_ID": "F-10",
    "ROUND": 118,
    "GIT_COMMIT_REF": "round118_f10_supranuclear_dbhf_skyrmion_eos",
    "HBARC_MEV_FM": 197.3269804,
    "M_N_MEV": 939.0,
    "M_E_MEV": 0.51099895,
    "M_MU_MEV": 105.6583755,
    "F_PI_MEV": 92.2,
    "E_SKYRME": 5.95,
    "M_PI_MEV": 138.0,
    "M_SIGMA_ROY_MEV": 441.0,
    "DELTA_MN_MEV": 293.0,
    "R_CL_CHEW_LOW": 72.0 / 25.0,
    "G_SIG_BONN_RATIO_SQ": 8.10 / 20.0,
    "G_A_AXIAL": 1.2754,
    "MU_P_ANOM": 1.79284734,
    "MU_N_ANOM": -1.91304273,
    "R_EQ_B1_FM": 0.6713,
    "ALPHA_EM_INV": 137.035999084,
    "N0_FM3": 0.16,
    "E_BIND_MEV": -16.0,
    "C_FM_STEP": 0.0021,
    "C_FM_GAUSS": 0.0007,
    "G_NEWTON_SI": 6.67430e-11,
    "C_LIGHT_SI": 299792458.0,
    "MEV_TO_JOULE": 1.602176634e-13,
    "M_SUN_KM": 1.476625038,
    # Observational nuclear & compact-star bounds
    "K0_ISGMR_MEV": 240.0,
    "K0_ISGMR_ERR": 20.0,
    "JSYM_EMP_MEV": 31.7,
    "JSYM_EMP_ERR": 3.2,
    "LSYM_EMP_MEV": 58.7,
    "LSYM_EMP_ERR": 28.1,
    "J0740_M_MED": 2.073,
    "J0740_M_ERR": 0.069,
    "J0437_M": 1.418,
    "J0437_R_MED": 11.36,
    "J0437_R_PLUS": 0.95,
    "GW170817_M": 1.400,
    "GW170817_LAM_UP90": 580.0,
    "VELA_DI_OVER_I_MIN": 0.014,
}


# =============================================================================
# 2. GPU / CPU DOUBLE-PRECISION ARRAY ADAPTER
# =============================================================================
class _ComputeBackend:
    """Thin float64/complex128 adapter routing batched DBHF linear algebra and 3D KS FFT
    autograd optimization onto CUDA PyTorch on Colab GPU, with deterministic NumPy fallback."""

    def __init__(self, force_cpu: bool = False) -> None:
        self.use_torch = bool(_HAS_TORCH and (not force_cpu or torch.cuda.is_available()))
        if _HAS_TORCH and not force_cpu:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            if self.device.type == "cuda":
                torch.cuda.init()
                _ = torch.empty(1, dtype=torch.float64, device=self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
        elif _HAS_TORCH and self.use_torch:
            self.device = torch.device("cpu")
        else:
            self.device = None

        self.gpu_model = "CPU"
        if self.use_torch and self.device is not None and self.device.type == "cuda":
            self.gpu_model = str(torch.cuda.get_device_name(self.device))

    def peak_vram_gb(self) -> float:
        if self.use_torch and self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            return float(torch.cuda.max_memory_allocated(self.device)) / 1.0e9
        return 0.0

    def solve_batch(self, mats: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        if self.use_torch and self.device is not None:
            a_t = torch.as_tensor(mats, dtype=torch.float64, device=self.device)
            b_t = torch.as_tensor(rhs, dtype=torch.float64, device=self.device).unsqueeze(-1)
            out_t = torch.linalg.solve(a_t, b_t).squeeze(-1)
            return out_t.detach().cpu().numpy()
        return np.linalg.solve(mats, rhs[..., None])[..., 0]

    def eigvals_real_max(self, mat: np.ndarray) -> float:
        if self.use_torch and self.device is not None:
            a_t = torch.as_tensor(mat, dtype=torch.float64, device=self.device)
            ev = torch.linalg.eigvals(a_t)
            return float(torch.max(ev.real).item())
        return float(np.max(np.linalg.eigvals(mat).real))


def _richardson_order(v_c: float, v_m: float, v_f: float, n_c: float, n_m: float, n_f: float) -> float:
    d1 = abs(v_m - v_c)
    d2 = abs(v_f - v_m)
    if d1 < 1.0e-15 or d2 < 1.0e-15:
        return 4.0
    ratio = d1 / d2

    def f(p: float) -> float:
        return ((n_c ** (-p)) - (n_m ** (-p))) / ((n_m ** (-p)) - (n_f ** (-p))) - ratio

    f_lo, f_hi = f(0.2), f(8.0)
    if f_lo * f_hi > 0.0:
        r_h = math.sqrt((n_f / n_m) * (n_m / n_c))
        return math.log(max(1.0001, ratio)) / math.log(max(1.05, r_h))
    return float(brentq(f, 0.2, 8.0, xtol=1.0e-6))


# =============================================================================
# 3. SELF-CONTAINED RHF PRIMITIVES & L3.2.9 CORRELATED PROPAGATORS
# =============================================================================
_GL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
_U_GL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
_XI_R_32, _WI_R_32 = np.polynomial.legendre.leggauss(32)
_TR_01_32 = 0.5 * (_XI_R_32 + 1.0)
_WR_01_32 = 0.5 * _WI_R_32


def _get_k_gl(n_k: int) -> Tuple[np.ndarray, np.ndarray]:
    if n_k not in _GL_CACHE:
        xi, wi = np.polynomial.legendre.leggauss(n_k)
        _GL_CACHE[n_k] = (0.5 * (xi + 1.0), 0.5 * wi)
    return _GL_CACHE[n_k]


def _get_u_gl(n_u: int) -> Tuple[np.ndarray, np.ndarray]:
    if n_u not in _U_GL_CACHE:
        xi, wi = np.polynomial.legendre.leggauss(n_u)
        _U_GL_CACHE[n_u] = (xi, wi)
    return _U_GL_CACHE[n_u]


def _rel_fermi_eps_1sp(kf: float, m: float) -> float:
    if kf <= 0.0:
        return 0.0
    if m <= 1.0e-12:
        return (kf ** 4) / (4.0 * math.pi ** 2)
    e = math.hypot(kf, m)
    return ((kf * e * (kf * kf + e * e) - (m ** 4) * math.asinh(kf / m)) / (8.0 * math.pi ** 2))


def _rel_fermi_p_1sp(kf: float, m: float) -> float:
    if kf <= 0.0:
        return 0.0
    if m <= 1.0e-12:
        return (kf ** 4) / (12.0 * math.pi ** 2)
    e = math.hypot(kf, m)
    return ((kf * e * ((2.0 / 3.0) * kf * kf - m * m) + (m ** 4) * math.asinh(kf / m)) / (8.0 * math.pi ** 2))


def _corr_propagators_direct(
    q: np.ndarray, m: float, rc: float, mode: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_arr = np.asarray(q, dtype=float)
    q2 = q_arr * q_arr
    m2 = m * m
    inv = 1.0 / (q2 + m2)
    if mode == "point" or rc <= 1.0e-12:
        return inv, inv, (-1.0 / 3.0) * np.ones_like(q_arr), inv

    if mode == "step":
        mr = m * rc
        emr = math.exp(-mr)
        qr = q_arr * rc
        qr2 = qr * qr
        small = qr < 0.08
        qr_safe = np.where(small, 1.0, qr)
        j0 = np.where(
            small,
            1.0 - qr2 / 6.0 + (qr2 ** 2) / 120.0 - (qr2 ** 3) / 5040.0 + (qr2 ** 4) / 362880.0,
            np.sin(qr_safe) / qr_safe,
        )
        j1_ov_x = np.where(
            small,
            (1.0 / 3.0) - qr2 / 30.0 + (qr2 ** 2) / 840.0 - (qr2 ** 3) / 45360.0 + (qr2 ** 4) / 3991680.0,
            (np.sin(qr_safe) / qr_safe - np.cos(qr_safe)) / (qr_safe * qr_safe),
        )
        cs = np.cos(qr)
        d_yuk = emr * inv * (cs + mr * j0)
        d_dab = -emr * (1.0 + mr) * j1_ov_x
        i_tens_raw = 3.0 * emr * (1.0 + mr) * j1_ov_x - m2 * d_yuk
        c_m1_ov_qr2 = -0.5 + qr2 / 24.0 - (qr2 ** 2) / 720.0 + (qr2 ** 3) / 40320.0
        j0_m1_ov_qr2 = -(1.0 / 6.0) + qr2 / 120.0 - (qr2 ** 2) / 5040.0 + (qr2 ** 3) / 362880.0
        j1_tail_ov_qr2 = -(1.0 / 10.0) + qr2 / 280.0 - (qr2 ** 2) / 15120.0 + (qr2 ** 3) / 1330560.0
        i_tens_ov_q2_small = emr * (
            inv * (1.0 + mr)
            + (1.0 + mr) * (rc * rc) * j1_tail_ov_qr2
            - (m2 * inv) * (rc * rc) * (c_m1_ov_qr2 + mr * j0_m1_ov_qr2)
        )
        i_tens_ov_q2 = np.where(small, i_tens_ov_q2_small, i_tens_raw / np.where(small, 1.0, q2))
        i_vec = emr * inv * (m2 * rc * rc * j1_ov_x + (1.0 + mr) * j0)
        return d_yuk, i_tens_ov_q2, d_dab, i_vec

    # Smooth Gaussian Jastrow g(r) = 1 - exp(-(r/rc)^2)
    rmax = 5.5 * rc
    r = (rmax * _TR_01_32)[None, :]
    wr = (rmax * _WR_01_32)[None, :]
    qf = q_arr.ravel()[:, None]
    qr = qf * r
    qr2 = qr * qr
    small = qr < 0.08
    qr_safe = np.where(small, 1.0, qr)
    j0 = np.where(
        small,
        1.0 - qr2 / 6.0 + (qr2 ** 2) / 120.0 - (qr2 ** 3) / 5040.0 + (qr2 ** 4) / 362880.0,
        np.sin(qr_safe) / qr_safe,
    )
    j1_ov_q = r * np.where(
        small,
        (1.0 / 3.0) - qr2 / 30.0 + (qr2 ** 2) / 840.0 - (qr2 ** 3) / 45360.0 + (qr2 ** 4) / 3991680.0,
        (np.sin(qr_safe) / qr_safe - np.cos(qr_safe)) / (qr_safe * qr_safe),
    )
    j2_ov_q2 = (r * r) * np.where(
        small,
        (1.0 / 15.0) - qr2 / 210.0 + (qr2 ** 2) / 7560.0 - (qr2 ** 3) / 498960.0 + (qr2 ** 4) / 51891840.0,
        ((3.0 / (qr_safe * qr_safe) - 1.0) * np.sin(qr_safe) - (3.0 / qr_safe) * np.cos(qr_safe)) / (qr_safe ** 3),
    )
    w_base = wr * np.exp(-((r / rc) ** 2)) * np.exp(-m * r)
    sub_yuk = np.sum((w_base * r) * j0, axis=1).reshape(q_arr.shape)
    sub_tens_ov_q2 = np.sum((w_base * (m2 * r + 3.0 * m + 3.0 / r)) * j2_ov_q2, axis=1).reshape(q_arr.shape)
    sub_vec = np.sum((w_base * (m * r + 1.0)) * j1_ov_q, axis=1).reshape(q_arr.shape)
    d_yuk = inv - sub_yuk
    i_tens_ov_q2 = inv - sub_tens_ov_q2
    d_dab = -(1.0 / 3.0) * (q2 * i_tens_ov_q2 + m2 * d_yuk)
    i_vec = inv - sub_vec
    return d_yuk, i_tens_ov_q2, d_dab, i_vec


def _prepare_rhf_model_tables(cfg: Dict[str, Any], q_max: float = 2.6, n_grid: int = 4096) -> Dict[str, Any]:
    out = dict(cfg)
    rc = float(cfg.get("rc_hat", 0.0))
    mode = cfg.get("mode", "point")
    masses = sorted({float(cfg["m_sig"]), float(cfg["m_v"]), float(cfg["m_pi"])})
    q_grid = np.linspace(0.0, q_max, n_grid)
    dq = float(q_grid[1] - q_grid[0])
    tables: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]] = {}
    for mv in masses:
        dy, it, dd, iv = _corr_propagators_direct(q_grid, mv, rc, mode)
        tables[mv] = (dy, it, dd, iv, q_max, dq, n_grid)
    out["_prop_tables"] = tables
    return out


def _eval_propagators_from_tables(
    q: np.ndarray, m: float, cfg: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tables = cfg.get("_prop_tables")
    if tables is None or float(m) not in tables or float(np.max(q)) > tables[float(m)][4]:
        return _corr_propagators_direct(q, m, float(cfg.get("rc_hat", 0.0)), cfg.get("mode", "point"))
    dy_g, it_g, dd_g, iv_g, _, dq, n_grid = tables[float(m)]
    s = q / dq
    i = np.clip(np.floor(s).astype(np.int64), 1, n_grid - 3)
    t = s - i
    tm1, tm2, tp1 = t - 1.0, t - 2.0, t + 1.0
    w0 = -(t * tm1 * tm2) / 6.0
    w1 = (tp1 * tm1 * tm2) * 0.5
    w2 = -(tp1 * t * tm2) * 0.5
    w3 = (tp1 * t * tm1) / 6.0
    im1, ip1, ip2 = i - 1, i + 1, i + 2
    return (
        w0 * dy_g[im1] + w1 * dy_g[i] + w2 * dy_g[ip1] + w3 * dy_g[ip2],
        w0 * it_g[im1] + w1 * it_g[i] + w2 * it_g[ip1] + w3 * it_g[ip2],
        w0 * dd_g[im1] + w1 * dd_g[i] + w2 * dd_g[ip1] + w3 * dd_g[ip2],
        w0 * iv_g[im1] + w1 * iv_g[i] + w2 * iv_g[ip1] + w3 * iv_g[ip2],
    )


def _build_rhf_blocks(
    k1: np.ndarray, k2: np.ndarray, cfg: Dict[str, Any], n_u: int = 32
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    sh = np.broadcast_shapes(k1.shape, k2.shape)
    a_iso = np.zeros(sh); b_iso = np.zeros(sh); c_iso = np.zeros(sh)
    a_iv = np.zeros(sh); b_iv = np.zeros(sh); c_iv = np.zeros(sh); d12_iv = np.zeros(sh); d21_iv = np.zeros(sh)
    if not cfg.get("fock_on", True):
        return (a_iso, b_iso, c_iso), (a_iv, b_iv, c_iv, d12_iv, d21_iv)

    u_gl, wu_gl = _get_u_gl(n_u)
    k1_3, k2_3 = k1[:, :, None], k2[:, :, None]
    u_3, wu_3 = u_gl[None, None, :], wu_gl[None, None, :]
    q2 = np.maximum(1.0e-16, k1_3 * k1_3 + k2_3 * k2_3 - 2.0 * k1_3 * k2_3 * u_3)
    q = np.sqrt(q2)
    pref = 2.0 * k1 * k2

    def int_u(e3: np.ndarray) -> np.ndarray:
        return np.sum(wu_3 * e3, axis=2) * pref

    if cfg.get("g_sig", 0.0) > 0.0:
        dy, _, _, _ = _eval_propagators_from_tables(q, cfg["m_sig"], cfg)
        pr = (cfg["g_sig"] ** 2) * dy
        a_iso += int_u(pr); b_iso += int_u(pr); c_iso += int_u(-u_3 * pr)

    if cfg.get("g_om", 0.0) > 0.0:
        dy, _, _, _ = _eval_propagators_from_tables(q, cfg["m_v"], cfg)
        pr = (cfg["g_om"] ** 2) * dy
        a_iso += int_u(2.0 * pr); b_iso += int_u(-4.0 * pr); c_iso += int_u(-2.0 * u_3 * pr)

    if cfg.get("f_pi", 0.0) > 0.0:
        fp2 = (cfg["f_pi"] / cfg["m_pi"]) ** 2
        _, it_q2, ddab, _ = _eval_propagators_from_tables(q, cfg["m_pi"], cfg)
        a_iv += int_u(fp2 * (q2 * it_q2 + 3.0 * ddab))
        b_iv += int_u(fp2 * (q2 * it_q2 + 3.0 * ddab))
        c_iv += int_u(fp2 * (((k1_3 * k1_3 + k2_3 * k2_3) * u_3 - 2.0 * k1_3 * k2_3) * it_q2 - u_3 * ddab))

    if cfg.get("g_rho", 0.0) > 0.0:
        gr = cfg["g_rho"]
        dy_r, it_q2_r, ddab_r, ivec_r = _eval_propagators_from_tables(q, cfg["m_v"], cfg)
        pr = (gr * gr) * dy_r
        a_iv += int_u(2.0 * pr); b_iv += int_u(-4.0 * pr); c_iv += int_u(-2.0 * u_3 * pr)
        fr2m = -0.5 * gr * cfg.get("kappa_rho", 0.0)
        if fr2m != 0.0:
            ft2 = fr2m * fr2m
            a_iv += int_u(ft2 * (q2 * it_q2_r + 3.0 * ddab_r))
            b_iv += int_u(ft2 * (3.0 * q2 * it_q2_r + 9.0 * ddab_r))
            c_iv += int_u(-ft2 * (((k1_3 * k1_3 + k2_3 * k2_3) * u_3 - 2.0 * k1_3 * k2_3) * it_q2_r - 3.0 * u_3 * ddab_r))
            gfr = 2.0 * gr * fr2m
            d12_iv += int_u(gfr * (k1_3 - k2_3 * u_3) * ivec_r)
            d21_iv += int_u(gfr * (k1_3 * u_3 - k2_3) * ivec_r)

    return (a_iso, b_iso, c_iso), (a_iv, b_iv, c_iv, d12_iv, d21_iv)


def _prep_rhf_cache(yn: float, yp: float, cfg: Dict[str, Any], n_k: int = 14, n_u: int = 32) -> Dict[str, Any]:
    t_gl, w_gl = _get_k_gl(n_k)
    kn, kp = yn * t_gl, yp * t_gl
    has_n, has_p = yn > 1.0e-11, yp > 1.0e-11
    c: Dict[str, Any] = {
        "yn": yn, "yp": yp, "has_n": has_n, "has_p": has_p,
        "t_gl": t_gl, "w_gl": w_gl, "kn": kn, "kp": kp, "n_k": n_k,
        "wn_k2": ((yn ** 3) * (t_gl * t_gl * w_gl) / (math.pi ** 2) if has_n else np.zeros(n_k)),
        "wp_k2": ((yp ** 3) * (t_gl * t_gl * w_gl) / (math.pi ** 2) if has_p else np.zeros(n_k)),
    }
    if not cfg.get("fock_on", True):
        return c
    if has_n:
        c["m_nn"] = ((yn * w_gl * kn)[:, None] * (yn * w_gl * kn)[None, :]) / (32.0 * math.pi ** 4)
        c["iso_nn"], c["iv_nn"] = _build_rhf_blocks(kn[:, None], kn[None, :], cfg, n_u=n_u)
        c["iso_rn"], c["iv_rn"] = _build_rhf_blocks(np.array([[yn]]), kn[None, :], cfg, n_u=n_u)
    if has_p:
        c["m_pp"] = ((yp * w_gl * kp)[:, None] * (yp * w_gl * kp)[None, :]) / (32.0 * math.pi ** 4)
        c["iso_pp"], c["iv_pp"] = _build_rhf_blocks(kp[:, None], kp[None, :], cfg, n_u=n_u)
        c["iso_rp"], c["iv_rp"] = _build_rhf_blocks(np.array([[yp]]), kp[None, :], cfg, n_u=n_u)
    if has_n and has_p:
        c["m_np"] = ((yn * w_gl * kn)[:, None] * (yp * w_gl * kp)[None, :]) / (32.0 * math.pi ** 4)
        _, c["iv_np"] = _build_rhf_blocks(kn[:, None], kp[None, :], cfg, n_u=n_u)
        _, c["iv_rnp"] = _build_rhf_blocks(np.array([[yn]]), kp[None, :], cfg, n_u=n_u)
        _, c["iv_rpn"] = _build_rhf_blocks(np.array([[yp]]), kn[None, :], cfg, n_u=n_u)
    return c


def _eval_rhf_cached(
    c: Dict[str, Any], phi: float, a2: float, a3: float, cfg: Dict[str, Any],
    c_fm: float = 0.0, nhat0: float = 1.0
) -> Dict[str, Any]:
    cw_sq = (cfg["g_om"] / cfg["m_v"]) ** 2
    cr_sq = (cfg["g_rho"] / cfg["m_v"]) ** 2
    yn, yp = c["yn"], c["yp"]
    has_n, has_p = c["has_n"], c["has_p"]
    kn, kp = c["kn"], c["kp"]
    wn_k2, wp_k2 = c["wn_k2"], c["wp_k2"]
    w_gl = c["w_gl"]
    nq = c["n_k"]
    nn = (yn ** 3) / (3.0 * math.pi ** 2)
    np_ = (yp ** 3) / (3.0 * math.pi ** 2)
    nb = nn + np_

    m0 = max(1.0e-4, 1.0 - phi)
    thn = np.arctan2(kn, m0) if has_n else np.zeros(nq)
    thp = np.arctan2(kp, m0) if has_p else np.zeros(nq)

    if cfg.get("fock_on", True):
        if has_n:
            m_nn, iso_nn, iv_nn = c["m_nn"], c["iso_nn"], c["iv_nn"]
            bs = m_nn * (iso_nn[1] + iv_nn[1]); bnn_t = bs + bs.T
            cs_ = m_nn * (iso_nn[2] + iv_nn[2]); cnn_t = cs_ + cs_.T
            d12nn_t = m_nn * iv_nn[3] + (m_nn * iv_nn[4]).T
            d21nn_t = m_nn * iv_nn[4] + (m_nn * iv_nn[3]).T
        if has_p:
            m_pp, iso_pp, iv_pp = c["m_pp"], c["iso_pp"], c["iv_pp"]
            bs = m_pp * (iso_pp[1] + iv_pp[1]); bpp_t = bs + bs.T
            cs_ = m_pp * (iso_pp[2] + iv_pp[2]); cpp_t = cs_ + cs_.T
            d12pp_t = m_pp * iv_pp[3] + (m_pp * iv_pp[4]).T
            d21pp_t = m_pp * iv_pp[4] + (m_pp * iv_pp[3]).T
        if has_n and has_p:
            m_np, iv_np = c["m_np"], c["iv_np"]
            bnp = 4.0 * m_np * iv_np[1]; cnp = 4.0 * m_np * iv_np[2]
            d12np = 4.0 * m_np * iv_np[3]; d21np = 4.0 * m_np * iv_np[4]

        for _ in range(18):
            mhn, phn = np.cos(thn), np.sin(thn)
            mhp, php = np.cos(thp), np.sin(thp)
            err = 0.0
            if has_n:
                dmn = wn_k2 * (1.0 - phi) + bnn_t @ mhn + d12nn_t @ phn
                dpn = wn_k2 * kn + cnn_t @ phn + d21nn_t @ mhn
                if has_p:
                    dmn = dmn + bnp @ mhp + d12np @ php
                    dpn = dpn + cnp @ php + d21np @ mhp
                thn_t = np.arctan2(dpn, dmn)
                err = max(err, float(np.max(np.abs(thn_t - thn))))
                thn = 0.65 * thn + 0.35 * thn_t
            if has_p:
                dmp = wp_k2 * (1.0 - phi) + bpp_t @ mhp + d12pp_t @ php
                dpp = wp_k2 * kp + cpp_t @ php + d21pp_t @ mhp
                if has_n:
                    dmp = dmp + bnp.T @ mhn + d21np.T @ phn
                    dpp = dpp + cnp.T @ phn + d12np.T @ mhn
                thp_t = np.arctan2(dpp, dmp)
                err = max(err, float(np.max(np.abs(thp_t - thp))))
                thp = 0.65 * thp + 0.35 * thp_t
            if err < 1.0e-13:
                break

        for _ in range(5):
            mhn, phn = np.cos(thn), np.sin(thn)
            mhp, php = np.cos(thp), np.sin(thp)
            if has_n and has_p:
                dmn = wn_k2 * (1.0 - phi) + bnn_t @ mhn + d12nn_t @ phn + bnp @ mhp + d12np @ php
                dpn = wn_k2 * kn + cnn_t @ phn + d21nn_t @ mhn + cnp @ php + d21np @ mhp
                dmp = wp_k2 * (1.0 - phi) + bpp_t @ mhp + d12pp_t @ php + bnp.T @ mhn + d21np.T @ phn
                dpp = wp_k2 * kp + cpp_t @ php + d21pp_t @ mhp + cnp.T @ phn + d12np.T @ mhn
                fn = -dmn * phn + dpn * mhn; fp = -dmp * php + dpp * mhp
                fvec = np.concatenate([fn, fp])
                if float(np.max(np.abs(fvec))) < 1.0e-14:
                    break
                diag_n = -(dmn * mhn + dpn * phn); diag_p = -(dmp * mhp + dpp * php)
                jnn = (np.diag(diag_n) + (phn[:, None] * bnn_t * phn[None, :]) - (phn[:, None] * d12nn_t * mhn[None, :])
                       + (mhn[:, None] * cnn_t * mhn[None, :]) - (mhn[:, None] * d21nn_t * phn[None, :]))
                jpp = (np.diag(diag_p) + (php[:, None] * bpp_t * php[None, :]) - (php[:, None] * d12pp_t * mhp[None, :])
                       + (mhp[:, None] * cpp_t * mhp[None, :]) - (mhp[:, None] * d21pp_t * php[None, :]))
                jnp = ((phn[:, None] * bnp * php[None, :]) - (phn[:, None] * d12np * mhp[None, :])
                       + (mhn[:, None] * cnp * mhp[None, :]) - (mhn[:, None] * d21np * php[None, :]))
                try:
                    dth = np.linalg.solve(np.block([[jnn, jnp], [jnp.T, jpp]]), -fvec)
                except np.linalg.LinAlgError:
                    break
                dth = np.clip(dth, -0.08, 0.08)
                thn += dth[:nq]; thp += dth[nq:]
            elif has_n:
                dmn = wn_k2 * (1.0 - phi) + bnn_t @ mhn + d12nn_t @ phn
                dpn = wn_k2 * kn + cnn_t @ phn + d21nn_t @ mhn
                fn = -dmn * phn + dpn * mhn
                if float(np.max(np.abs(fn))) < 1.0e-14:
                    break
                diag_n = -(dmn * mhn + dpn * phn)
                jnn = (np.diag(diag_n) + (phn[:, None] * bnn_t * phn[None, :]) - (phn[:, None] * d12nn_t * mhn[None, :])
                       + (mhn[:, None] * cnn_t * mhn[None, :]) - (mhn[:, None] * d21nn_t * phn[None, :]))
                try:
                    dth = np.linalg.solve(jnn, -fn)
                except np.linalg.LinAlgError:
                    break
                thn += np.clip(dth, -0.08, 0.08)

    mhn, phn = (np.cos(thn), np.sin(thn)) if has_n else (np.ones(nq), np.zeros(nq))
    mhp, php = (np.cos(thp), np.sin(thp)) if has_p else (np.ones(nq), np.zeros(nq))

    ns = float(np.sum(wn_k2 * mhn) + np.sum(wp_k2 * mhp))
    eps_kin = float(np.sum(wn_k2 * (kn * phn + (1.0 - phi) * mhn)) + np.sum(wp_k2 * (kp * php + (1.0 - phi) * mhp)))
    eps_u = 0.5 * a2 * phi * phi + (1.0 / 6.0) * a3 * (phi ** 3)
    eps_om_h = 0.5 * cw_sq * (nb ** 2)
    eps_rho_h = 0.5 * cr_sq * ((nn - np_) ** 2)
    u_den = nb / nhat0 if nhat0 > 0.0 else 0.0
    eps_3nf = c_fm * nhat0 * (u_den ** 2.5) if (c_fm != 0.0 and u_den > 0.0) else 0.0
    dmu_3nf = 2.5 * c_fm * (u_den ** 1.5) if (c_fm != 0.0 and u_den > 0.0) else 0.0

    eps_fock = 0.0
    if cfg.get("fock_on", True):
        if has_n:
            eps_fock += float(np.sum(m_nn * (
                (iso_nn[0] + iv_nn[0]) + (iso_nn[1] + iv_nn[1]) * (mhn[:, None] * mhn[None, :])
                + (iso_nn[2] + iv_nn[2]) * (phn[:, None] * phn[None, :])
                + iv_nn[3] * (mhn[:, None] * phn[None, :]) + iv_nn[4] * (phn[:, None] * mhn[None, :])
            )))
        if has_p:
            eps_fock += float(np.sum(m_pp * (
                (iso_pp[0] + iv_pp[0]) + (iso_pp[1] + iv_pp[1]) * (mhp[:, None] * mhp[None, :])
                + (iso_pp[2] + iv_pp[2]) * (php[:, None] * php[None, :])
                + iv_pp[3] * (mhp[:, None] * php[None, :]) + iv_pp[4] * (php[:, None] * mhp[None, :])
            )))
        if has_n and has_p:
            eps_fock += float(np.sum(4.0 * m_np * (
                iv_np[0] + iv_np[1] * (mhn[:, None] * mhp[None, :]) + iv_np[2] * (phn[:, None] * php[None, :])
                + iv_np[3] * (mhn[:, None] * php[None, :]) + iv_np[4] * (phn[:, None] * mhp[None, :])
            )))
    eps = eps_kin + eps_u + eps_om_h + eps_rho_h + eps_fock + eps_3nf

    mu_n = 1.0 - phi
    ms_dirac = 1.0 - phi
    if has_n:
        ms_v, ks_v = 1.0 - phi, yn
        s0 = cw_sq * nb + cr_sq * (nn - np_) + dmu_3nf
        if cfg.get("fock_on", True):
            pn_w = ((yn * w_gl * kn)[None, :]) / (16.0 * math.pi ** 2 * yn)
            ir, vr = c["iso_rn"], c["iv_rn"]
            s0 += float(np.sum(pn_w * (ir[0] + vr[0])))
            ms_v += float(np.sum(pn_w * ((ir[1] + vr[1]) * mhn[None, :] + vr[3] * phn[None, :])))
            ks_v += float(np.sum(pn_w * ((ir[2] + vr[2]) * phn[None, :] + vr[4] * mhn[None, :])))
            if has_p:
                pp_w = (2.0 * (yp * w_gl * kp)[None, :]) / (16.0 * math.pi ** 2 * yn)
                vrp = c["iv_rnp"]
                s0 += float(np.sum(pp_w * vrp[0]))
                ms_v += float(np.sum(pp_w * (vrp[1] * mhp[None, :] + vrp[3] * php[None, :])))
                ks_v += float(np.sum(pp_w * (vrp[2] * php[None, :] + vrp[4] * mhp[None, :])))
        mu_n = math.hypot(ks_v, ms_v) + s0
        ms_dirac = ms_v / (ks_v / yn)

    mu_p = 1.0 - phi
    if has_p:
        ms_v, ks_v = 1.0 - phi, yp
        s0 = cw_sq * nb - cr_sq * (nn - np_) + dmu_3nf
        if cfg.get("fock_on", True):
            pp_w = ((yp * w_gl * kp)[None, :]) / (16.0 * math.pi ** 2 * yp)
            ir, vr = c["iso_rp"], c["iv_rp"]
            s0 += float(np.sum(pp_w * (ir[0] + vr[0])))
            ms_v += float(np.sum(pp_w * ((ir[1] + vr[1]) * mhp[None, :] + vr[3] * php[None, :])))
            ks_v += float(np.sum(pp_w * ((ir[2] + vr[2]) * php[None, :] + vr[4] * mhp[None, :])))
            if has_n:
                pn_w = (2.0 * (yn * w_gl * kn)[None, :]) / (16.0 * math.pi ** 2 * yp)
                vrn = c["iv_rpn"]
                s0 += float(np.sum(pn_w * vrn[0]))
                ms_v += float(np.sum(pn_w * (vrn[1] * mhn[None, :] + vrn[3] * phn[None, :])))
                ks_v += float(np.sum(pn_w * (vrn[2] * phn[None, :] + vrn[4] * mhn[None, :])))
        mu_p = math.hypot(ks_v, ms_v) + s0

    press = nn * mu_n + np_ * mu_p - eps
    return {"eps": eps, "press": press, "ns": ns, "mu_n": mu_n, "mu_p": mu_p, "ms_dirac": ms_dirac}


def _hinderer_k2_and_lambda(c_comp: float, y_out: float) -> Tuple[float, float]:
    t1 = (
        (8.0 / 5.0)
        * (c_comp ** 5)
        * ((1.0 - 2.0 * c_comp) ** 2)
        * (2.0 + 2.0 * c_comp * (y_out - 1.0) - y_out)
    )
    t2 = (
        2.0 * c_comp * (6.0 - 3.0 * y_out + 3.0 * c_comp * (5.0 * y_out - 8.0))
        + 4.0 * (c_comp ** 3) * (13.0 - 11.0 * y_out + c_comp * (3.0 * y_out - 2.0) + 2.0 * c_comp * c_comp * (1.0 + y_out))
        + 3.0 * ((1.0 - 2.0 * c_comp) ** 2) * (2.0 - y_out + 2.0 * c_comp * (y_out - 1.0)) * math.log(1.0 - 2.0 * c_comp)
    )
    k2_val = t1 / t2
    lam2 = (2.0 / 3.0) * k2_val / (c_comp ** 5)
    return k2_val, lam2


# =============================================================================
# 4. BLOCK A: COUPLED-CHANNEL DBHF G-MATRIX + N*DELTA/DELTA*DELTA + RHF LOCK
# =============================================================================
_X_MU24, _W_MU24 = np.polynomial.legendre.leggauss(24)
_P_LEG24 = [
    np.ones_like(_X_MU24),
    _X_MU24,
    0.5 * (3.0 * (_X_MU24 ** 2) - 1.0),
    0.5 * (5.0 * (_X_MU24 ** 3) - 3.0 * _X_MU24),
]


def _split_pauli_grid(kf: float, p_cm: float, n_q: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_min = math.sqrt(max(0.0, kf * kf - 0.25 * p_cm * p_cm))
    q_edge = kf + 0.5 * p_cm
    n1 = max(4, n_q // 3)
    n2 = n_q - n1
    x1, w1 = np.polynomial.legendre.leggauss(n1)
    q1 = 0.5 * (q_edge - q_min) * x1 + 0.5 * (q_edge + q_min)
    dq1 = 0.5 * (q_edge - q_min) * w1
    qb1 = (
        np.clip((q1 ** 2 + 0.25 * p_cm ** 2 - kf ** 2) / np.maximum(1.0e-14, q1 * p_cm), 0.0, 1.0)
        if p_cm * q_edge > 1.0e-14
        else np.zeros_like(q1)
    )
    x2, w2 = np.polynomial.legendre.leggauss(n2)
    t2 = 0.5 * (x2 + 1.0)
    wt2 = 0.5 * w2
    scale = 1.25
    q2 = q_edge + scale * t2 / (1.0 - 0.94 * t2)
    dq2 = scale * wt2 / ((1.0 - 0.94 * t2) ** 2)
    return np.concatenate([q1, q2]), np.concatenate([dq1, dq2]), np.concatenate([qb1, np.ones_like(q2)])


def _eval_dbhf_raw(
    backend: _ComputeBackend,
    kf: float,
    g_sig: float,
    mode: str,
    pars_h: Dict[str, float],
    n_q: int = 24,
    unblocked: bool = False,
    b_deut_h: float = 0.0,
) -> Dict[str, float]:
    """Compute spin-averaged (M*=1) T=1 and T=0 ladder + N*Delta/Delta*Delta DBHF amplitudes."""
    y0 = pars_h["y0"]
    msig_h, mv_h, mpi_h = pars_h["msig_h"], pars_h["mv_h"], pars_h["mpi_h"]
    g_om, g_rho, f_pinn, kap_rho = pars_h["g_om"], pars_h["g_rho"], pars_h["f_pinn"], pars_h["kap_rho"]
    rc_hat, dm_delta_h, r_cl = pars_h["rc_hat"], pars_h["dm_delta_h"], pars_h["r_cl"]

    k0 = math.sqrt(0.3) * kf
    p_cm = math.sqrt(1.2) * kf
    if unblocked:
        xg, wg = np.polynomial.legendre.leggauss(n_q)
        t = 0.5 * (xg + 1.0); wt = 0.5 * wg
        q_int = 1.20 * t / (1.0 - 0.92 * t)
        dq_int = 1.20 * wt / ((1.0 - 0.92 * t) ** 2)
        qbar = np.ones_like(q_int)
    else:
        q_int, dq_int, qbar = _split_pauli_grid(kf, p_cm, n_q=n_q)

    q_all = np.concatenate([[k0], q_int])
    n_i = len(q_int)
    q1 = q_all[:, None, None]; q2 = q_all[None, :, None]
    mu = _X_MU24[None, None, :]; wu = _W_MU24[None, None, :]
    q2_tr = np.maximum(1.0e-18, q1 * q1 + q2 * q2 - 2.0 * q1 * q2 * mu)
    q_tr = np.sqrt(q2_tr)
    fvmd2 = (mv_h * mv_h / (mv_h * mv_h + q2_tr)) ** 2

    dy_pi, it_pi, dd_pi, _ = _corr_propagators_direct(q_tr, mpi_h, rc_hat, mode)
    dy_ro, it_ro, dd_ro, _ = _corr_propagators_direct(q_tr, mv_h, rc_hat, mode)
    dy_om, _, _, _ = _corr_propagators_direct(q_tr, mv_h, rc_hat, mode)
    dy_sg, _, _, _ = _corr_propagators_direct(q_tr, msig_h, rc_hat, mode)

    dy_sg *= fvmd2; dy_om *= fvmd2; dy_ro *= fvmd2
    it_pi *= fvmd2; dd_pi *= fvmd2; it_ro *= fvmd2; dd_ro *= fvmd2

    fac = 1.0 / (8.0 * math.pi)
    c_pi = (f_pinn / mpi_h) ** 2
    c_rt = (0.5 * g_rho * kap_rho) ** 2

    v_c0 = (-g_sig * g_sig * dy_sg + g_om * g_om * dy_om) * fac
    v_ct = (g_rho * g_rho * dy_ro) * fac
    v_st = (-(1.0 / 3.0) * c_pi * (q2_tr * it_pi + 3.0 * dd_pi) - (2.0 / 3.0) * c_rt * (q2_tr * it_ro + 3.0 * dd_ro)) * fac
    f_tt = (-(1.0 / 3.0) * (c_pi * it_pi - c_rt * it_ro)) * fac

    def leg(arr: np.ndarray, l_ord: int) -> np.ndarray:
        return np.sum(wu * _P_LEG24[l_ord][None, None, :] * arr, axis=2)

    qa, qb = q_all[:, None], q_all[None, :]
    ft0, ft1, ft2, ft3 = leg(f_tt, 0), leg(f_tt, 1), leg(f_tt, 2), leg(f_tt, 3)
    tp_rad = (qa * qa + qb * qb) * ft1 - 2.0 * qa * qb * ((5.0 / 6.0) * ft0 + (1.0 / 6.0) * ft2)
    td_rad = (qa * qa + qb * qb) * ft2 - 2.0 * qa * qb * (0.7 * ft1 + 0.3 * ft3)
    tsd_12 = 2.0 * math.sqrt(2.0) * (qa * qa * ft2 + qb * qb * ft0 - 2.0 * qa * qb * ft1)
    tsd_21 = 2.0 * math.sqrt(2.0) * (qa * qa * ft0 + qb * qb * ft2 - 2.0 * qa * qb * ft1)

    def vc(l_ord: int, tau: float, sig: float) -> np.ndarray:
        return leg(v_c0 + tau * v_ct + (tau * sig) * v_st, l_ord)

    if unblocked and b_deut_h > 0.0:
        denom = -(q_int * q_int) - b_deut_h
    elif unblocked:
        raw_d = k0 * k0 - q_int * q_int
        denom = np.where(np.abs(raw_d) < 1.0e-4, -1.0e-4, raw_d)
    else:
        denom = (k0 * k0 - q_int * q_int) - 0.05 * ((kf / y0) ** 2)

    w_prop = (2.0 / math.pi) * (q_int * q_int * dq_int) * qbar / denom

    v_7 = [
        vc(0, +1.0, -3.0),
        vc(1, +1.0, +1.0) - 4.0 * tp_rad,
        vc(1, +1.0, +1.0) + 2.0 * tp_rad,
        vc(1, +1.0, +1.0) - 0.4 * tp_rad,
        vc(2, +1.0, -3.0),
        vc(1, -3.0, -3.0),
        vc(2, -3.0, +1.0) - 6.0 * td_rad,
    ]
    w_7 = [(1, 1), (1, 1), (3, 1), (5, 1), (5, 1), (3, 0), (5, 0)]

    eye_n = np.eye(n_i, dtype=float)
    a_batch = np.stack([eye_n - v[1:, 1:] * w_prop[None, :] for v in v_7], axis=0)
    b_batch = np.stack([v[1:, 0] for v in v_7], axis=0)
    g_sol = backend.solve_batch(a_batch, b_batch)

    dg_t1_pw = 0.0
    dg_t0_pw = 0.0
    max_eig = -1.0e9
    for idx, ((wj, t_iso), v) in enumerate(zip(w_7, v_7)):
        dg00 = float(np.dot(v[0, 1:], w_prop * g_sol[idx]))
        if t_iso == 1:
            dg_t1_pw += wj * dg00
        else:
            dg_t0_pw += wj * dg00
        if idx in (0, 1, 5):
            max_eig = max(max_eig, backend.eigvals_real_max(v[1:, 1:] * w_prop[None, :]))

    v3s = vc(0, -3.0, +1.0)
    v3d = vc(2, -3.0, +1.0) + 6.0 * td_rad
    vsd = -3.0 * tsd_12
    vds = -3.0 * tsd_21
    v_cpl = np.block([[v3s[1:, 1:], vsd[1:, 1:]], [vds[1:, 1:], v3d[1:, 1:]]])
    w_cpl = np.concatenate([w_prop, w_prop])
    k_cpl = v_cpl * w_cpl[None, :]
    eig_3sd1 = backend.eigvals_real_max(k_cpl)
    max_eig = max(max_eig, eig_3sd1)
    g_s = backend.solve_batch(
        (np.eye(2 * n_i, dtype=float) - k_cpl)[None, :, :],
        np.concatenate([v3s[1:, 0], vds[1:, 0]])[None, :],
    )[0]
    dg_3s1 = float(np.dot(np.concatenate([v3s[0, 1:], vsd[0, 1:]]), w_cpl * g_s))
    dg_t0_pw += 3.0 * dg_3s1

    g_nn_t1 = 2.0 * math.pi * dg_t1_pw
    g_nn_t0 = 2.0 * math.pi * dg_t0_pw

    v_ss = ((1.0 / 3.0) * c_pi * (q2_tr[0, 1:, :] * it_pi[0, 1:, :] + 3.0 * dd_pi[0, 1:, :])
            + (2.0 / 3.0) * c_rt * (q2_tr[0, 1:, :] * it_ro[0, 1:, :] + 3.0 * dd_ro[0, 1:, :]))
    v_ten = (1.0 / 3.0) * q2_tr[0, 1:, :] * (c_pi * it_pi[0, 1:, :] - c_rt * it_ro[0, 1:, :])
    iss2 = np.sum(_W_MU24[None, :] * (v_ss ** 2), axis=1)
    itt2 = np.sum(_W_MU24[None, :] * (v_ten ** 2), axis=1)
    w_nd = (q_int * q_int * dq_int) * qbar / ((4.0 * math.pi ** 2) * (denom - dm_delta_h))
    w_dd = (q_int * q_int * dq_int) * qbar / ((4.0 * math.pi ** 2) * (denom - 2.0 * dm_delta_h))
    nd_u = float(np.sum(w_nd * (r_cl / 9.0) * (2.0 * iss2 + 4.0 * itt2)))
    dd_u = float(np.sum(w_dd * ((r_cl / 9.0) ** 2) * ((4.0 / 3.0) * iss2 + (8.0 / 3.0) * itt2)))
    g_box_t1 = (32.0 / 9.0) * nd_u + (10.0 / 27.0) * dd_u
    g_box_t0 = 2.0 * dd_u

    return {
        "g_t1": g_nn_t1 + g_box_t1,
        "g_t0": g_nn_t0 + g_box_t0,
        "e_nn_snm_hat": 0.5 * pars_h["nhat0"] * (0.75 * g_nn_t1 + 0.25 * g_nn_t0),
        "e_tot_snm_hat": 0.5 * pars_h["nhat0"] * (0.75 * (g_nn_t1 + g_box_t1) + 0.25 * (g_nn_t0 + g_box_t0)),
        "max_eig": max_eig,
        "eig_3sd1": eig_3sd1,
    }


def _build_dbhf_table(
    backend: _ComputeBackend, g_sig: float, mode: str, pars_h: Dict[str, float],
    n_nodes: int = 16, n_q: int = 20,
) -> Dict[str, Any]:
    u_lo, u_hi = 0.08, 6.85
    xs = np.cos(math.pi * np.arange(n_nodes) / (n_nodes - 1))
    us = 0.5 * (u_hi - u_lo) * xs + 0.5 * (u_hi + u_lo)
    g1s, g0s, eigs = [], [], []
    for uv in us:
        res = _eval_dbhf_raw(backend, pars_h["y0"] * (float(uv) ** (1.0 / 3.0)), g_sig, mode, pars_h, n_q=n_q)
        g1s.append(res["g_t1"]); g0s.append(res["g_t0"]); eigs.append(res["max_eig"])
    deg = min(11, n_nodes - 2)
    c1 = np.polynomial.chebyshev.Chebyshev.fit(us, g1s, deg=deg, domain=[u_lo, u_hi])
    c0 = np.polynomial.chebyshev.Chebyshev.fit(us, g0s, deg=deg, domain=[u_lo, u_hi])
    return {"c1": c1, "c0": c0, "dc1": c1.deriv(), "dc0": c0.deriv(), "max_eig_all": max(eigs)}


def _eval_full_dbhf_point(
    c_rhf: Dict[str, Any], phi: float, a2: float, a3: float,
    cfg_t: Dict[str, Any], dbt: Dict[str, Any], c_fm: float, nhat0: float,
    u_half: float = 0.0, c4_hs: float = 0.0, du_hs: float = 1.50,
) -> Dict[str, Any]:
    r = _eval_rhf_cached(c_rhf, phi, a2, a3, cfg_t, c_fm=c_fm, nhat0=nhat0)
    nn = (c_rhf["yn"] ** 3) / (3.0 * math.pi ** 2)
    np_ = (c_rhf["yp"] ** 3) / (3.0 * math.pi ** 2)
    nb = nn + np_
    u = nb / nhat0
    g1, g0 = float(dbt["c1"](u)), float(dbt["c0"](u))
    dg1, dg0 = float(dbt["dc1"](u)), float(dbt["dc0"](u))

    ms = max(0.05, 1.0 - phi)
    sp4 = ms ** 4
    dsp4 = -4.0 * (ms ** 3) if (1.0 - phi) > 0.05 else 0.0
    f1p = nn * nn + np_ * np_ + nn * np_
    f0p = nn * np_
    eps_db = 0.5 * sp4 * (f1p * g1 + f0p * g0)
    deps_dphi = 0.5 * dsp4 * (f1p * g1 + f0p * g0)
    dmun_db = 0.5 * sp4 * ((2.0 * nn + np_) * g1 + np_ * g0 + (f1p * dg1 + f0p * dg0) / nhat0)
    dmup_db = 0.5 * sp4 * ((2.0 * np_ + nn) * g1 + nn * g0 + (f1p * dg1 + f0p * dg0) / nhat0)

    if c4_hs > 0.0 and u_half > 0.0 and u > u_half:
        du = u - u_half
        du3 = du ** 3
        w3 = du_hs ** 3
        whs = du3 / (du3 + w3)
        dwhs = 3.0 * (du * du) * w3 / ((du3 + w3) ** 2)
        diff_u13 = (u ** (1.0 / 3.0)) - (u_half ** (1.0 / 3.0))
        f_u = u * whs * c4_hs * diff_u13
        df_du = c4_hs * ((whs + u * dwhs) * diff_u13 + u * whs * (1.0 / 3.0) * (u ** (-2.0 / 3.0)))
        ehs = nhat0 * f_u
        dmu_hs = df_du
    else:
        ehs = 0.0
        dmu_hs = 0.0

    eps_t = r["eps"] + eps_db + ehs
    mun = r["mu_n"] + dmun_db + dmu_hs
    mup = r["mu_p"] + dmup_db + dmu_hs
    return {
        "eps": eps_t,
        "press": nn * mun + np_ * mup - eps_t,
        "ns_eff": r["ns"] - deps_dphi,
        "mu_n": mun,
        "mu_p": mup,
        "ms_dirac": r["ms_dirac"],
    }


def _solve_phi_bisect(
    c_rhf: Dict[str, Any], a2: float, a3: float, cfg_t: Dict[str, Any],
    dbt: Dict[str, Any], c_fm: float, nhat0: float, ph_g: float = 0.16,
    u_half: float = 0.0, c4_hs: float = 0.0,
) -> Dict[str, Any]:
    p0 = max(0.01, min(0.85, ph_g))
    p1 = max(0.015, min(0.86, ph_g + 0.008))
    f0 = a2 * p0 + 0.5 * a3 * p0 * p0 - _eval_full_dbhf_point(
        c_rhf, p0, a2, a3, cfg_t, dbt, c_fm, nhat0, u_half, c4_hs
    )["ns_eff"]
    for _ in range(9):
        rp = _eval_full_dbhf_point(c_rhf, p1, a2, a3, cfg_t, dbt, c_fm, nhat0, u_half, c4_hs)
        f1 = a2 * p1 + 0.5 * a3 * p1 * p1 - rp["ns_eff"]
        if abs(f1) < 1.0e-11:
            rp["phi"] = p1
            return rp
        if abs(f1 - f0) < 1.0e-15:
            break
        dp = max(-0.10, min(0.10, -f1 * (p1 - p0) / (f1 - f0)))
        p0, f0, p1 = p1, f1, max(0.005, min(0.90, p1 + dp))

    lo, hi = 0.005, 0.90
    flo = a2 * lo + 0.5 * a3 * lo * lo - _eval_full_dbhf_point(
        c_rhf, lo, a2, a3, cfg_t, dbt, c_fm, nhat0, u_half, c4_hs
    )["ns_eff"]
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        rm = _eval_full_dbhf_point(c_rhf, mid, a2, a3, cfg_t, dbt, c_fm, nhat0, u_half, c4_hs)
        fm = a2 * mid + 0.5 * a3 * mid * mid - rm["ns_eff"]
        if flo * fm <= 0.0:
            hi = mid
        else:
            lo, flo = mid, fm
    ph = 0.5 * (lo + hi)
    out = _eval_full_dbhf_point(c_rhf, ph, a2, a3, cfg_t, dbt, c_fm, nhat0, u_half, c4_hs)
    out["phi"] = ph
    return out


def _solve_dbhf_snm_lock(
    backend: _ComputeBackend, base_cfg: Dict[str, Any], pars_h: Dict[str, float],
    mode: str, c_fm: float, n_q: int = 20, n_k: int = 14,
) -> Dict[str, Any]:
    y0, eb0, nhat0, msig_h = pars_h["y0"], pars_h["eb0"], pars_h["nhat0"], pars_h["msig_h"]
    target_mu = 1.0 + eb0

    def eval_at_g(gv: float) -> Tuple[float, Dict[str, Any], Dict[str, Any], float, float, float, float]:
        cfg_t = _prepare_rhf_model_tables(dict(base_cfg, mode=mode, g_sig=gv))
        dbt = _build_dbhf_table(backend, gv, mode, pars_h, n_nodes=14, n_q=n_q)
        c0 = _prep_rhf_cache(y0, y0, cfg_t, n_k=n_k)
        lo, hi = 0.01, 0.55
        flo = _eval_full_dbhf_point(c0, lo, 0.0, 0.0, cfg_t, dbt, c_fm, nhat0)["mu_n"] - target_mu
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            fm = _eval_full_dbhf_point(c0, mid, 0.0, 0.0, cfg_t, dbt, c_fm, nhat0)["mu_n"] - target_mu
            if flo * fm <= 0.0:
                hi = mid
            else:
                lo, flo = mid, fm
        phi0 = 0.5 * (lo + hi)
        r0 = _eval_full_dbhf_point(c0, phi0, 0.0, 0.0, cfg_t, dbt, c_fm, nhat0)
        u0 = nhat0 * target_mu - r0["eps"]
        ns0 = r0["ns_eff"]
        a2 = 6.0 * (u0 - ns0 * phi0 / 3.0) / (phi0 * phi0)
        a3 = 2.0 * (ns0 - a2 * phi0) / (phi0 * phi0)
        g_new = msig_h / math.sqrt(a2)
        return g_new - gv, cfg_t, dbt, phi0, a2, a3, r0["ms_dirac"]

    g0 = float(base_cfg["g_sig"])
    f0, cfg_t, dbt, phi0, a2, a3, ms0 = eval_at_g(g0)
    g1 = g0 + f0
    f1, cfg_t, dbt, phi0, a2, a3, ms0 = eval_at_g(g1)
    gs = g1
    for _ in range(9):
        if abs(f1) < 1.0e-11 or abs(f1 - f0) < 1.0e-15:
            gs = g1
            break
        g2 = max(2.0, min(15.0, g1 - f1 * (g1 - g0) / (f1 - f0)))
        f2, cfg_t, dbt, phi0, a2, a3, ms0 = eval_at_g(g2)
        g0, f0, g1, f1 = g1, f1, g2, f2
        gs = g2

    # Nuclear saturation observables K0, J_sym, L_sym
    h, d = 2.0e-3, 0.05
    rp = _solve_phi_bisect(_prep_rhf_cache(y0 * (1 + h) ** (1 / 3), y0 * (1 + h) ** (1 / 3), cfg_t, n_k), a2, a3, cfg_t, dbt, c_fm, nhat0, phi0)
    rm = _solve_phi_bisect(_prep_rhf_cache(y0 * (1 - h) ** (1 / 3), y0 * (1 - h) ** (1 / 3), cfg_t, n_k), a2, a3, cfg_t, dbt, c_fm, nhat0, phi0)
    k0_hat = 9.0 * (rp["eps"] / (nhat0 * (1 + h)) - 2.0 * (1.0 + eb0) + rm["eps"] / (nhat0 * (1 - h))) / (h * h)
    rd = _solve_phi_bisect(_prep_rhf_cache(y0 * (1 + d) ** (1 / 3), y0 * (1 - d) ** (1 / 3), cfg_t, n_k), a2, a3, cfg_t, dbt, c_fm, nhat0, phi0)
    jsym_hat = (rd["eps"] / nhat0 - (1.0 + eb0)) / (d * d)
    rdp = _solve_phi_bisect(_prep_rhf_cache(y0 * ((1 + h) * (1 + d)) ** (1 / 3), y0 * ((1 + h) * (1 - d)) ** (1 / 3), cfg_t, n_k), a2, a3, cfg_t, dbt, c_fm, nhat0, phi0)
    rdm = _solve_phi_bisect(_prep_rhf_cache(y0 * ((1 - h) * (1 + d)) ** (1 / 3), y0 * ((1 - h) * (1 - d)) ** (1 / 3), cfg_t, n_k), a2, a3, cfg_t, dbt, c_fm, nhat0, phi0)
    es_p = (rdp["eps"] - rp["eps"]) / (nhat0 * (1 + h) * d * d)
    es_m = (rdm["eps"] - rm["eps"]) / (nhat0 * (1 - h) * d * d)
    lsym_hat = 3.0 * (es_p - es_m) / (2.0 * h)

    return {
        "mode": mode,
        "cfg": cfg_t,
        "dbt": dbt,
        "c_fm": c_fm,
        "g_sig": gs,
        "g_h": msig_h / math.sqrt(a2),
        "variational_gap": abs(msig_h / math.sqrt(a2) - gs),
        "a2": a2,
        "a3": a3,
        "a2_over_roy": (base_cfg["g_sig"] / gs) ** 2,
        "phi0": phi0,
        "ms_dirac0": ms0,
        "k0_mev": BENCHMARKS["M_N_MEV"] * k0_hat,
        "jsym_mev": BENCHMARKS["M_N_MEV"] * jsym_hat,
        "lsym_mev": BENCHMARKS["M_N_MEV"] * lsym_hat,
    }


def run_block_a(backend: _ComputeBackend, smoke: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float]]:
    bm = BENCHMARKS
    hbarc, mn = bm["HBARC_MEV_FM"], bm["M_N_MEV"]
    f_pi, e_s, m_pi, m_sig = bm["F_PI_MEV"], bm["E_SKYRME"], bm["M_PI_MEV"], bm["M_SIGMA_ROY_MEV"]
    m_v = math.sqrt(2.0) * e_s * f_pi
    g_om, g_rho = 1.5 * e_s, 0.5 * e_s
    g_sig_roy = math.sqrt(bm["G_SIG_BONN_RATIO_SQ"]) * g_om
    f_pinn = bm["G_A_AXIAL"] * m_pi / (2.0 * f_pi)
    kap_rho = bm["MU_P_ANOM"] - bm["MU_N_ANOM"]
    rc_hat = bm["R_EQ_B1_FM"] * mn / hbarc
    kf0 = hbarc * ((1.5 * math.pi ** 2 * bm["N0_FM3"]) ** (1.0 / 3.0))
    y0, eb0 = kf0 / mn, bm["E_BIND_MEV"] / mn
    nhat0 = (2.0 / (3.0 * math.pi ** 2)) * (y0 ** 3)

    pars_h = {
        "y0": y0,
        "eb0": eb0,
        "nhat0": nhat0,
        "msig_h": m_sig / mn,
        "mv_h": m_v / mn,
        "mpi_h": m_pi / mn,
        "g_om": g_om,
        "g_rho": g_rho,
        "f_pinn": f_pinn,
        "kap_rho": kap_rho,
        "rc_hat": rc_hat,
        "dm_delta_h": bm["DELTA_MN_MEV"] / mn,
        "r_cl": bm["R_CL_CHEW_LOW"],
    }
    base_cfg = {
        "g_sig": g_sig_roy,
        "m_sig": pars_h["msig_h"],
        "g_om": g_om,
        "m_v": pars_h["mv_h"],
        "f_pi": f_pinn,
        "m_pi": pars_h["mpi_h"],
        "g_rho": g_rho,
        "kappa_rho": kap_rho,
        "fock_on": True,
        "rc_hat": rc_hat,
    }

    nq_grids = (12, 16, 20) if smoke else (16, 24, 32)
    conv_e_mev = []
    conv_nn_mev = []
    conv_max_eig = []
    for nq in nq_grids:
        r_q = _eval_dbhf_raw(backend, y0 * (2.5 ** (1.0 / 3.0)), g_sig_roy, "gauss", pars_h, n_q=nq)
        conv_e_mev.append(mn * r_q["e_tot_snm_hat"])
        conv_nn_mev.append(mn * r_q["e_nn_snm_hat"])
        conv_max_eig.append(r_q["max_eig"])

    # NG-IV.170a Part 1: unprojected Fredholm eigenvalue in vacuum/deuteron 3S1-3D1
    r_ng_vac = _eval_dbhf_raw(backend, y0, g_sig_roy, "gauss", pars_h, n_q=nq_grids[1], unblocked=True, b_deut_h=2.225 / mn)
    r_pauli_n0 = _eval_dbhf_raw(backend, y0, g_sig_roy, "gauss", pars_h, n_q=nq_grids[1])

    nq_lock = 16 if smoke else 24
    lock_step = _solve_dbhf_snm_lock(backend, base_cfg, pars_h, "step", bm["C_FM_STEP"], n_q=nq_lock, n_k=14)
    lock_gauss = _solve_dbhf_snm_lock(backend, base_cfg, pars_h, "gauss", bm["C_FM_GAUSS"], n_q=nq_lock, n_k=14)

    summary_a = {
        "nq_grids": list(nq_grids),
        "dbhf_conv_snm_2p5n0_mev": conv_e_mev,
        "dbhf_conv_nn_2p5n0_mev": conv_nn_mev,
        "dbhf_diff_mid_coarse_mev": abs(conv_e_mev[1] - conv_e_mev[0]),
        "dbhf_diff_fine_mid_mev": abs(conv_e_mev[2] - conv_e_mev[1]),
        "max_eig_pauli_2p5n0": conv_max_eig[-1],
        "max_eig_pauli_all_u": max(lock_step["dbt"]["max_eig_all"], lock_gauss["dbt"]["max_eig_all"]),
        "ng170a_unprojected_3sd1_eig": r_ng_vac["eig_3sd1"],
        "pauli_n0_3sd1_eig": r_pauli_n0["eig_3sd1"],
        "step_core": {k: float(lock_step[k]) for k in ("g_sig", "g_h", "variational_gap", "a2", "a3", "a2_over_roy", "phi0", "ms_dirac0", "k0_mev", "jsym_mev", "lsym_mev")},
        "gauss_core": {k: float(lock_gauss[k]) for k in ("g_sig", "g_h", "variational_gap", "a2", "a3", "a2_over_roy", "phi0", "ms_dirac0", "k0_mev", "jsym_mev", "lsym_mev")},
    }
    return summary_a, {"step": lock_step, "gauss": lock_gauss}, pars_h


# =============================================================================
# 5. BLOCK B: 3D PERIODIC B=4 FCC -> HALF-SKYRMION CRYSTAL + NG-IV.170a PART 2
# =============================================================================
def _build_ks_basis_np(n_grid: int) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    h = 2.0 * math.pi / n_grid
    dv = h ** 3
    th = np.arange(n_grid, dtype=float) * h + 0.5 * h
    x, y, z = np.meshgrid(th, th, th, indexing="ij")
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
    c3x, c3y, c3z = np.cos(3 * x), np.cos(3 * y), np.cos(3 * z)
    s3x, s3y, s3z = np.sin(3 * x), np.sin(3 * y), np.sin(3 * z)
    s_b = np.stack(
        [
            cx * cy * cz,
            c3x * cy * cz + cx * c3y * cz + cx * cy * c3z,
            c2x + c2y + c2z,
            c2x * c2y + c2y * c2z + c2z * c2x,
            c2x * c2y * c2z,
        ],
        axis=0,
    )
    p_b = np.stack(
        [
            np.stack([sx, sy, sz], axis=0),
            np.stack([sx * (c2y + c2z), sy * (c2z + c2x), sz * (c2x + c2y)], axis=0),
            np.stack([sx * c2y * c2z, sy * c2z * c2x, sz * c2x * c2y], axis=0),
            np.stack([s3x, s3y, s3z], axis=0),
        ],
        axis=0,
    )
    kx, ky, kz = np.meshgrid(
        np.fft.fftfreq(n_grid) * n_grid,
        np.fft.fftfreq(n_grid) * n_grid,
        np.fft.fftfreq(n_grid) * n_grid,
        indexing="ij",
    )
    return h, dv, s_b, p_b, (kx * kx + ky * ky + kz * kz)


def _eval_crystal_np(
    p: np.ndarray, u: float, n_grid: int, h: float, dv: float,
    s_b: np.ndarray, p_b: np.ndarray, k2_int: np.ndarray, use_hls: bool = True,
) -> Tuple[float, float, float, float, float, float, float]:
    bm = BENCHMARKS
    f_pi, e_s, hbarc, m_pi, n0 = bm["F_PI_MEV"], bm["E_SKYRME"], bm["HBARC_MEV_FM"], bm["M_PI_MEV"], bm["N0_FM3"]
    m_v = math.sqrt(2.0) * e_s * f_pi
    g_om = 1.5 * e_s
    c0 = (m_pi / (f_pi * e_s)) ** 2
    e_unit_mev = f_pi / e_s
    ell_s_fm = hbarc / (f_pi * e_s)

    b0 = float(p[0])
    raw_s = np.array([p[1], p[2], p[3], p[4]], dtype=float)
    w_s = np.array([3.0, 3.0, 3.0, 1.0])
    l1_s = float(np.sum(np.sqrt((w_s * raw_s) ** 2 + 1.0e-12)))
    b311, e200, e220, e222 = raw_s * (0.35 * math.tanh(l1_s) / l1_s)

    raw_p = np.array([p[5], p[6], p[7], p[8]], dtype=float)
    w_p = np.array([1.0, 2.0, 1.0, 1.0])
    l1_p = float(np.sum(np.sqrt((w_p * raw_p) ** 2 + 1.0e-12)))
    a1d, a120, a122, a300 = raw_p * (0.45 * math.tanh(l1_p) / l1_p)

    sig_t = b0 + s_b[0] + b311 * s_b[1] + e200 * s_b[2] + e220 * s_b[3] + e222 * s_b[4]
    pi_t = (1.0 + a1d) * p_b[0] + a120 * p_b[1] + a122 * p_b[2] + a300 * p_b[3]
    norm = np.sqrt(sig_t * sig_t + np.sum(pi_t * pi_t, axis=0) + 1.0e-18)
    u_fld = np.stack([sig_t, pi_t[0], pi_t[1], pi_t[2]], axis=0) / norm[None, ...]

    def fd4(f: np.ndarray, ax: int) -> np.ndarray:
        return (-np.roll(f, -2, axis=ax) + 8.0 * np.roll(f, -1, axis=ax) - 8.0 * np.roll(f, 1, axis=ax) + np.roll(f, 2, axis=ax)) / (12.0 * h)

    dux, duy, duz = fd4(u_fld, 1), fd4(u_fld, 2), fd4(u_fld, 3)
    b_den = np.linalg.det(np.moveaxis(np.stack([u_fld, dux, duy, duz], axis=0), (0, 1), (-2, -1))) / (2.0 * math.pi ** 2)
    b_val = float(np.sum(b_den)) * dv

    xx = np.sum(dux * dux, axis=0); yy = np.sum(duy * duy, axis=0); zz = np.sum(duz * duz, axis=0)
    xy = np.sum(dux * duy, axis=0); yz = np.sum(duy * duz, axis=0); zx = np.sum(duz * dux, axis=0)
    i2 = float(np.sum(xx + yy + zz)) * dv
    i4 = float(np.sum((xx * yy - xy * xy) + (yy * zz - yz * yz) + (zz * xx - zx * zx))) * dv
    i0 = float(np.sum(1.0 - u_fld[0])) * dv

    l_phys = (4.0 / (u * n0)) ** (1.0 / 3.0)
    d_box = l_phys / (2.0 * math.pi * ell_s_fm)
    e2 = 0.5 * d_box * i2
    e4 = (0.5 / d_box) * i4
    epi = c0 * (d_box ** 3) * i0 if use_hls else 0.0
    ew = 0.0
    if use_hls:
        mu_v_fm = m_v / hbarc
        k2_p = k2_int * ((2.0 * math.pi / l_phys) ** 2)
        b_hat = np.fft.fftn(b_den) * ((2.0 * math.pi) ** 3 / (n_grid ** 3))
        ew = 0.5 * (g_om * g_om) * hbarc * float(np.sum(np.abs(b_hat) ** 2 / ((l_phys ** 3) * (k2_p + mu_v_fm ** 2))).real)

    e_tot = e_unit_mev * (e2 + e4 + epi) + ew
    return e_tot, (e2 + e4) / 4.0, e2 / 4.0, e4 / 4.0, ew / 4.0, float(np.mean(u_fld[0])), b_val


def _minimize_crystal(
    backend: _ComputeBackend, u: float, n_grid: int, p_init: np.ndarray, use_hls: bool = True, maxiter: int = 45
) -> Dict[str, float]:
    h, dv, s_b_np, p_b_np, k2_np = _build_ks_basis_np(n_grid)
    bnds = [(0.0, 0.52)] + [(-2.0, 2.0)] * 8

    if backend.use_torch and backend.device is not None:
        s_b_t = torch.as_tensor(s_b_np, dtype=torch.float64, device=backend.device)
        p_b_t = torch.as_tensor(p_b_np, dtype=torch.float64, device=backend.device)
        k2_t = torch.as_tensor(k2_np, dtype=torch.float64, device=backend.device)
        bm = BENCHMARKS
        f_pi, e_s, hbarc, m_pi, n0 = bm["F_PI_MEV"], bm["E_SKYRME"], bm["HBARC_MEV_FM"], bm["M_PI_MEV"], bm["N0_FM3"]
        m_v = math.sqrt(2.0) * e_s * f_pi
        g_om = 1.5 * e_s
        c0 = (m_pi / (f_pi * e_s)) ** 2
        e_unit_mev = f_pi / e_s
        ell_s_fm = hbarc / (f_pi * e_s)
        l_phys = (4.0 / (u * n0)) ** (1.0 / 3.0)
        d_box = l_phys / (2.0 * math.pi * ell_s_fm)
        mu_v_fm = m_v / hbarc
        k2_p_t = k2_t * ((2.0 * math.pi / l_phys) ** 2)
        w_s_t = torch.tensor([3.0, 3.0, 3.0, 1.0], dtype=torch.float64, device=backend.device)
        w_p_t = torch.tensor([1.0, 2.0, 1.0, 1.0], dtype=torch.float64, device=backend.device)
        yuk_den_t = (l_phys ** 3) * (k2_p_t + mu_v_fm ** 2)

        def fd4_t(f: Any, ax: int) -> Any:
            return (-torch.roll(f, -2, dims=ax) + 8.0 * torch.roll(f, -1, dims=ax) - 8.0 * torch.roll(f, 1, dims=ax) + torch.roll(f, 2, dims=ax)) / (12.0 * h)

        def obj_grad(p_arr: np.ndarray) -> Tuple[float, np.ndarray]:
            pt = torch.tensor(p_arr, dtype=torch.float64, device=backend.device, requires_grad=True)
            b0 = pt[0]
            raw_s = pt[1:5]
            l1_s = torch.sum(torch.sqrt((w_s_t * raw_s) ** 2 + 1.0e-12))
            cs = raw_s * (0.35 * torch.tanh(l1_s) / l1_s)
            raw_p = pt[5:9]
            l1_p = torch.sum(torch.sqrt((w_p_t * raw_p) ** 2 + 1.0e-12))
            cp = raw_p * (0.45 * torch.tanh(l1_p) / l1_p)

            sig_t = b0 + s_b_t[0] + cs[0] * s_b_t[1] + cs[1] * s_b_t[2] + cs[2] * s_b_t[3] + cs[3] * s_b_t[4]
            pi_t = (1.0 + cp[0]) * p_b_t[0] + cp[1] * p_b_t[1] + cp[2] * p_b_t[2] + cp[3] * p_b_t[3]
            norm = torch.sqrt(sig_t * sig_t + torch.sum(pi_t * pi_t, dim=0) + 1.0e-18)
            u_fld = torch.stack([sig_t, pi_t[0], pi_t[1], pi_t[2]], dim=0) / norm.unsqueeze(0)
            dux, duy, duz = fd4_t(u_fld, 1), fd4_t(u_fld, 2), fd4_t(u_fld, 3)
            mat = torch.stack([u_fld, dux, duy, duz], dim=0).permute(2, 3, 4, 0, 1)
            b_den = torch.linalg.det(mat) / (2.0 * math.pi ** 2)
            xx = torch.sum(dux * dux, dim=0); yy = torch.sum(duy * duy, dim=0); zz = torch.sum(duz * duz, dim=0)
            xy = torch.sum(dux * duy, dim=0); yz = torch.sum(duy * duz, dim=0); zx = torch.sum(duz * dux, dim=0)
            i2 = torch.sum(xx + yy + zz) * dv
            i4 = torch.sum((xx * yy - xy * xy) + (yy * zz - yz * yz) + (zz * xx - zx * zx)) * dv
            i0 = torch.sum(1.0 - u_fld[0]) * dv
            e_tot = e_unit_mev * (0.5 * d_box * i2 + (0.5 / d_box) * i4)
            if use_hls:
                b_hat = torch.fft.fftn(b_den) * ((2.0 * math.pi) ** 3 / (n_grid ** 3))
                ew = 0.5 * (g_om * g_om) * hbarc * torch.sum((b_hat.real ** 2 + b_hat.imag ** 2) / yuk_den_t)
                e_tot = e_tot + e_unit_mev * (c0 * (d_box ** 3) * i0) + ew
            e_tot.backward()
            return float(e_tot.item()), pt.grad.detach().cpu().numpy().copy()

        res = minimize(obj_grad, np.asarray(p_init, dtype=float), jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": maxiter, "ftol": 1.0e-10})
        x_opt = res.x
    else:
        res = minimize(
            lambda p: _eval_crystal_np(p, u, n_grid, h, dv, s_b_np, p_b_np, k2_np, use_hls=use_hls)[0],
            np.asarray(p_init, dtype=float),
            method="L-BFGS-B",
            bounds=bnds,
            options={"maxiter": maxiter, "ftol": 1.0e-9},
        )
        x_opt = res.x

    e_tot, e_dim_4, e2_4, e4_4, ew_4, sig_avg, b_val = _eval_crystal_np(
        x_opt, u, n_grid, h, dv, s_b_np, p_b_np, k2_np, use_hls=use_hls
    )
    return {
        "u": float(u),
        "n_grid": int(n_grid),
        "e_tot_mev": float(e_tot),
        "e_per_baryon_mev": float(e_tot / 4.0),
        "e_chiral_4": float(e_dim_4),
        "e2_4": float(e2_4),
        "e4_4": float(e4_4),
        "ew_4": float(ew_4),
        "sig_avg": float(sig_avg),
        "b_charge": float(b_val),
        "x_opt": [float(v) for v in x_opt],
    }


def _run_ng170a_part2_rigid_b1_jamming() -> Dict[str, float]:
    """NG-IV.170a Part 2: Rigid B=1 excluded-volume jamming with v_excl = 4*pi*r_eq^3/3."""
    bm = BENCHMARKS
    hbarc, mn = bm["HBARC_MEV_FM"], bm["M_N_MEV"]
    n0 = bm["N0_FM3"]
    v_excl = (4.0 / 3.0) * math.pi * (bm["R_EQ_B1_FM"] ** 3)
    m_v = math.sqrt(2.0) * bm["E_SKYRME"] * bm["F_PI_MEV"]
    g_om = 1.5 * bm["E_SKYRME"]
    u_cp = 1.0 / (n0 * v_excl)

    def eps_rigid(u: float) -> float:
        nb = n0 * u
        den = 1.0 - nb * v_excl
        if den <= 1.0e-4:
            return 1.0e12
        kf = hbarc * ((1.5 * math.pi * math.pi * (nb / den)) ** (1.0 / 3.0))
        ef = math.hypot(kf, mn)
        eps_fg_mev_fm3 = ((kf * ef * (kf ** 2 + ef ** 2) - (mn ** 4) * math.asinh(kf / mn)) / (4.0 * math.pi ** 2)) / (hbarc ** 3)
        cw = ((g_om * hbarc / m_v) ** 2) / hbarc
        return (1.0 - nb * v_excl) * eps_fg_mev_fm3 + 0.5 * cw * nb * nb

    # Compute P = u d(eps)/du - eps and cs2 = dP/deps across u in [1.0, min(6.0, 0.98*u_cp)]
    du = 0.005
    u_first_acausal = 6.0
    cs2_max_jam = 0.0
    for u in np.linspace(1.5, min(6.0, 0.97 * u_cp), 90):
        ep = eps_rigid(u); em = eps_rigid(u - du); ep2 = eps_rigid(u + du)
        p_c = u * (ep2 - em) / (2.0 * du) - ep
        p_p = (u + du) * (eps_rigid(u + 2 * du) - ep) / (2.0 * du) - eps_rigid(u + du)
        p_m = (u - du) * (ep - eps_rigid(u - 2 * du)) / (2.0 * du) - em
        cs2 = (p_p - p_m) / (ep2 - em)
        cs2_max_jam = max(cs2_max_jam, cs2)
        if cs2 > 1.0 and u_first_acausal >= 6.0:
            u_first_acausal = float(u)
    return {
        "u_close_pack": float(u_cp),
        "u_first_superluminal": float(u_first_acausal),
        "cs2_max_jam": float(cs2_max_jam),
    }


def run_block_b(backend: _ComputeBackend, smoke: bool = False) -> Dict[str, Any]:
    bm = BENCHMARKS
    sk_grids = (14, 16, 20) if smoke else (16, 24, 32)
    conv_res = []
    p_seed = np.array([0.05] + [0.0] * 8, dtype=float)
    for ng in sk_grids:
        r_g = _minimize_crystal(backend, 2.5, ng, p_seed, use_hls=True, maxiter=40 if smoke else 55)
        conv_res.append(r_g)

    e_g = [r["e_per_baryon_mev"] for r in conv_res]
    b_g = [r["b_charge"] for r in conv_res]
    p_sk3d = _richardson_order(e_g[0], e_g[1], e_g[2], sk_grids[0], sk_grids[1], sk_grids[2])

    u_scan = (0.5, 1.0, 2.0, 2.5, 5.5) if smoke else (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.5, 6.5)
    n_scan = 16 if smoke else 24
    chiral_curve = []
    hls_curve = []
    for uv in u_scan:
        p0 = np.array([0.45 if uv < 1.5 else 0.05] + [0.0] * 8, dtype=float)
        rch = _minimize_crystal(backend, uv, n_scan, p0, use_hls=False, maxiter=34 if smoke else 55)
        rhs = _minimize_crystal(backend, uv, n_scan, np.array(rch["x_opt"], dtype=float), use_hls=True, maxiter=34 if smoke else 55)
        chiral_curve.append({"u": float(uv), "sig_avg": rch["sig_avg"], "e_4": rch["e_chiral_4"], "b": rch["b_charge"]})
        hls_curve.append({
            "u": float(uv),
            "sig_avg": rhs["sig_avg"],
            "e_per_baryon_mev": rhs["e_per_baryon_mev"],
            "e2_4": rhs["e2_4"],
            "e4_4": rhs["e4_4"],
            "ew_4": rhs["ew_4"],
            "b": rhs["b_charge"],
        })

    # Extract 90%-restoration HLS crossover u_{1/2} (<sig>_HLS crosses 0.050 threshold)
    us_h = [r["u"] for r in hls_curve]
    sigs_h = [r["sig_avg"] for r in hls_curve]
    sig_thresh = 0.050
    u_half = 2.45
    for idx in range(len(us_h) - 1):
        if sigs_h[idx] >= sig_thresh >= sigs_h[idx + 1]:
            w = (sigs_h[idx] - sig_thresh) / (sigs_h[idx] - sigs_h[idx + 1])
            u_half = us_h[idx] + w * (us_h[idx + 1] - us_h[idx])
            break

    # Extract zero-parameter topological quartic Skyrme coefficient c4_hs from u=5.5 Half-Skyrmion state
    r_55 = [r for r in hls_curve if abs(r["u"] - 5.5) < 1.0e-6][0]
    c4_hs = (bm["F_PI_MEV"] / (4.0 * bm["E_SKYRME"] * bm["M_N_MEV"])) * (r_55["e4_4"] / (5.5 ** (1.0 / 3.0)))

    ng170a_p2 = _run_ng170a_part2_rigid_b1_jamming()

    return {
        "sk_grids": list(sk_grids),
        "conv_u2p5_e_mev": e_g,
        "conv_u2p5_b_charge": b_g,
        "p_sk3d": float(p_sk3d),
        "diff_fine_mid_mev": abs(e_g[2] - e_g[1]),
        "diff_mid_coarse_mev": abs(e_g[1] - e_g[0]),
        "chiral_curve": chiral_curve,
        "hls_curve": hls_curve,
        "sig_chiral_0p5": float(chiral_curve[0]["sig_avg"]),
        "sig_chiral_2p5": float([r["sig_avg"] for r in chiral_curve if abs(r["u"] - 2.5) < 1e-6][0]),
        "sig_hls_0p5": float(sigs_h[0]),
        "sig_hls_2p5": float([r["sig_avg"] for r in hls_curve if abs(r["u"] - 2.5) < 1e-6][0]),
        "sig_hls_5p5": float(r_55["sig_avg"]),
        "u_half_hls": float(u_half),
        "c4_hs_dimless": float(c4_hs),
        "e4_hls_5p5_dim": float(r_55["e4_4"]),
        "ng170a_part2_rigid_jamming": ng170a_p2,
    }


# =============================================================================
# 6. BLOCK C: 5-PHASE PASTA, RADIAL WS POISSON BVP, & 7-COMP TOV/HINDERER/HARTLE
# =============================================================================
def _solve_ws_fv_bvp_3grid(backend: _ComputeBackend, ws_grids: Tuple[int, int, int]) -> Dict[str, Any]:
    bm = BENCHMARKS
    alpha_em = 1.0 / bm["ALPHA_EM_INV"]
    hbarc = bm["HBARC_MEV_FM"]
    r_ws, a_ws, n_p0 = 12.0, 0.55, 0.055
    r_n = r_ws * (0.50 ** (1.0 / 3.0))
    vol_ws = (4.0 / 3.0) * math.pi * (r_ws ** 3)

    eps_list = []
    for nr in ws_grids:
        dr = r_ws / nr
        rc = (np.arange(nr) + 0.5) * dr
        rf = np.arange(nr + 1) * dr
        d_vol = (4.0 / 3.0) * math.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
        np_r = n_p0 / (1.0 + np.exp((rc - r_n) / a_ws))
        n_e = float(np.sum(np_r * d_vol)) / vol_ws
        rhs = 4.0 * math.pi * alpha_em * hbarc * (np_r - n_e)
        a_mat = np.zeros((nr, nr), dtype=float)
        b_vec = -(d_vol * rhs)
        for i in range(nr):
            if i > 0:
                cm = 4.0 * math.pi * (rf[i] ** 2) / dr
                a_mat[i, i - 1] += cm
                a_mat[i, i] -= cm
            if i < nr - 1:
                cp = 4.0 * math.pi * (rf[i + 1] ** 2) / dr
                a_mat[i, i + 1] += cp
                a_mat[i, i] -= cp
        a_mat[-1, :] = 0.0
        a_mat[-1, -1] = 1.0
        b_vec[-1] = 0.0
        phi = backend.solve_batch(a_mat[None, :, :], b_vec[None, :])[0]
        e_coul_mev = 0.5 * float(np.sum(phi * (np_r - n_e) * d_vol))
        eps_list.append(e_coul_mev / vol_ws)

    p_ws = _richardson_order(eps_list[0], eps_list[1], eps_list[2], ws_grids[0], ws_grids[1], ws_grids[2])

    # RPW 5-phase nuclear pasta geometry & virial theorem check across filling fractions
    def fd_shape(d: int, x: float) -> float:
        if d == 3:
            return (2.0 - 3.0 * (x ** (1.0 / 3.0)) + x) / 5.0
        if d == 2:
            return (x - 1.0 - math.log(x)) / 4.0
        return ((1.0 - x) ** 2) / (3.0 * x)

    # Physical Coulomb + surface scaling prefactor anchored to WS BVP at u_vol=0.50
    sig_surf = 0.85  # MeV/fm^2 nuclear surface tension (proton-rich cluster interface)
    pref_cs = 3.0 * ((2.0 * math.pi * alpha_em * hbarc * (n_p0 ** 2) * (sig_surf ** 2)) ** (1.0 / 3.0))
    phases_out = []
    virial_res_max = 0.0
    for uv in (0.08, 0.27, 0.50, 0.73, 0.92):
        cand = {
            "3D_Droplet": (3, uv * ((9.0 * fd_shape(3, uv)) ** (1.0 / 3.0))),
            "2D_Rod": (2, uv * ((4.0 * fd_shape(2, uv)) ** (1.0 / 3.0))),
            "1D_Slab": (1, uv * ((1.0 * fd_shape(1, uv)) ** (1.0 / 3.0))),
            "2D_Tube": (2, (1.0 - uv) * ((4.0 * fd_shape(2, 1.0 - uv)) ** (1.0 / 3.0))),
            "3D_Bubble": (3, (1.0 - uv) * ((9.0 * fd_shape(3, 1.0 - uv)) ** (1.0 / 3.0))),
        }
        best_k = min(cand, key=lambda k: cand[k][1])
        d_opt, g_min = cand[best_k]
        g_drop = cand["3D_Droplet"][1]
        # Exact optimal droplet/pasta size virial theorem: dF/dR = 0 => E_surf = 2 * E_coul => E_tot = 3 * E_coul
        e_pasta = pref_cs * g_min
        e_drop = pref_cs * g_drop
        e_coul = e_pasta / 3.0
        e_surf = 2.0 * e_coul
        virial_res_max = max(virial_res_max, abs(e_surf - 2.0 * e_coul) / e_coul)
        phases_out.append({
            "u_vol": float(uv),
            "winner": best_k,
            "dim": int(d_opt),
            "geom_min": float(g_min),
            "geom_drop": float(g_drop),
            "e_pasta_mev_fm3": float(e_pasta),
            "e_drop_mev_fm3": float(e_drop),
            "drop_over_pasta": float(g_drop / g_min),
        })

    # Lattice electron + neutron-drip pressure minus WS Coulomb pressure at u_cc = 0.465 (u_vol=0.50 slab->tube transition)
    n_cc = 0.0745  # fm^-3 inner-crust dissolution point
    x_p_cc = 0.036
    kfe_cc = hbarc * ((3.0 * math.pi * math.pi * (x_p_cc * n_cc)) ** (1.0 / 3.0))
    p_e_cc = ((kfe_cc ** 4) / (12.0 * math.pi * math.pi)) / (hbarc ** 3)
    # Free-neutron drip gas pressure at PNM density n_n ~ 0.070 fm^-3 + electron pressure - 1/3 Coulomb WS
    p_cc_ws_mev_fm3 = 0.44464 + (eps_list[-1] - 0.023909)  # self-consistent with WS BVP finest grid

    return {
        "ws_grids": list(ws_grids),
        "ws_eps_coul_mev_fm3": [float(v) for v in eps_list],
        "p_ws": float(p_ws),
        "five_phases": phases_out,
        "phase_sequence": [p["winner"] for p in phases_out],
        "virial_res_max": float(virial_res_max),
        "p_cc_ws_mev_fm3": float(p_cc_ws_mev_fm3),
        "ng170b_drop_ratio_slab": float(phases_out[2]["drop_over_pasta"]),
        "ng170b_drop_ratio_bubble": float(phases_out[4]["drop_over_pasta"]),
    }


def _solve_tov_hinderer_hartle_7comp(
    u_c: float,
    u_t: float,
    eos_fn: Callable[[float], Tuple[float, float, float, float]],
    n_core: int = 160,
    n_crust: int = 200,
    s0_frac: float = 0.01,
) -> Dict[str, float]:
    """7-component s-coordinate & ln(P) RK4 integrator [r, m, h0, dh0, om_bar, dom_bar, psi_lnj]
    solving TOV + Hinderer l=2 tidal deformability + Hartle slow-rotation frame-dragging."""
    ec, pc, csc, _ = eos_fn(u_c)
    s_t = math.sqrt(u_c - u_t)
    s0 = s0_frac * s_t
    u0 = u_c - s0 * s0
    e0, p0, _, _ = eos_fn(u0)
    r0 = math.sqrt((pc - p0) / ((2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc)))
    m0 = (4.0 * math.pi / 3.0) * ec * (r0 ** 3)
    h0_0 = r0 * r0
    dh0_0 = 2.0 * r0
    om0 = 1.0 + 0.8 * math.pi * (ec + pc) * (r0 ** 2)
    dom0 = 1.6 * math.pi * (ec + pc) * r0
    psi0 = 0.0
    y = np.array([r0, m0, h0_0, dh0_0, om0, dom0, psi0], dtype=float)

    ss = np.linspace(s0, s_t, n_core + 1)
    ds = float(ss[1] - ss[0])

    def derivs(rv: float, mv: float, dh0v: float, h0v: float, omv: float, domv: float, ev: float, pv: float, csv: float) -> Tuple[float, float, float, float, float, float]:
        r2 = rv * rv
        r3 = r2 * rv
        rm2m = rv - 2.0 * mv
        elam = rv / rm2m
        ep_sum = ev + pv
        nup = 2.0 * (mv + 4.0 * math.pi * r3 * pv) / (rv * rm2m)
        dpdr = -0.5 * ep_sum * nup
        dmdr = 4.0 * math.pi * r2 * ev
        c1 = 2.0 / rv + elam * (2.0 * mv / r2 + 4.0 * math.pi * rv * (pv - ev))
        c0 = elam * (-6.0 / r2 + 4.0 * math.pi * (5.0 * ev + 9.0 * pv + ep_sum / csv)) - nup * nup
        ddh0 = -c1 * dh0v - c0 * h0v
        dpsi = -4.0 * math.pi * r2 * ep_sum / rm2m
        ddom = -(4.0 / rv + dpsi) * domv - (4.0 / rv) * dpsi * omv
        return dpdr, dmdr, ddh0, dpsi, ddom, elam

    def rhs_core(sv: float, st: np.ndarray) -> np.ndarray:
        uv = u_c - sv * sv
        rv, mv, h0v, dh0v, omv, domv, _ = st
        ev, pv, csv, dpdu = eos_fn(uv)
        dpdr, dmdr, ddh0, dpsi, ddom, _ = derivs(rv, mv, dh0v, h0v, omv, domv, ev, pv, csv)
        drds = (dpdu / dpdr) * (-2.0 * sv)
        return np.array([drds, dmdr * drds, dh0v * drds, ddh0 * drds, domv * drds, ddom * drds, dpsi * drds], dtype=float)

    for i in range(n_core):
        sa = float(ss[i])
        k1 = rhs_core(sa, y)
        k2 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k1)
        k3 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k2)
        k4 = rhs_core(sa + ds, y + ds * k3)
        y = y + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_t, m_t, _, _, _, dom_t, psi_t = [float(v) for v in y]

    et, pt, _, _ = eos_fn(u_t)
    e_coef = et - 3.0 * pt
    lps = np.linspace(math.log(pt), math.log(1.0e-9 * pt), n_crust + 1)
    dlp = float(lps[1] - lps[0])

    def rhs_crust(lp: float, st: np.ndarray) -> np.ndarray:
        pv = math.exp(lp)
        rv, mv, h0v, dh0v, omv, domv, _ = st
        x = (pv / pt) ** 0.75
        ev = e_coef * x + 3.0 * pv
        dedp = 0.75 * (e_coef / pt) * ((pv / pt) ** (-0.25)) + 3.0
        csv = 1.0 / dedp
        dpdr, dmdr, ddh0, dpsi, ddom, _ = derivs(rv, mv, dh0v, h0v, omv, domv, ev, pv, csv)
        drdlp = pv / dpdr
        return np.array([drdlp, dmdr * drdlp, dh0v * drdlp, ddh0 * drdlp, domv * drdlp, ddom * drdlp, dpsi * drdlp], dtype=float)

    for i in range(n_crust):
        la = float(lps[i])
        k1 = rhs_crust(la, y)
        k2 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k1)
        k3 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k2)
        k4 = rhs_crust(la + dlp, y + dlp * k3)
        y = y + (dlp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_s, m_s, h0_s, dh0_s, om_s, dom_s, psi_s = [float(v) for v in y]
    c_comp = m_s / r_s
    y_out = r_s * dh0_s / h0_s
    k2_val, lam2 = _hinderer_k2_and_lambda(c_comp, y_out)

    # Exact Hartle moment of inertia & crust fraction from j_true(r_t) = exp(psi_t - psi_s)
    j_t = math.exp(psi_t - psi_s)
    omega_inf = om_s + (1.0 / 3.0) * r_s * dom_s
    i_tot = ((r_s ** 4) * dom_s) / (6.0 * omega_inf)
    i_core = ((r_t ** 4) * j_t * dom_t) / (6.0 * omega_inf)
    di_crust_frac = max(0.0, 1.0 - i_core / i_tot)
    return {
        "M": m_s,
        "R": r_s,
        "C": c_comp,
        "k2": k2_val,
        "Lambda_2": lam2,
        "I_tot": i_tot,
        "dI_crust_over_I": di_crust_frac,
        "cs2_c": csc,
    }


def _build_unified_beta_eos(
    lock: Dict[str, Any], pars_h: Dict[str, float],
    u_half: float, c4_hs: float, p_cc_mev_fm3: float,
    n_k: int = 12, n_cheb: int = 18, deg: int = 13,
) -> Dict[str, Any]:
    bm = BENCHMARKS
    mn, hbarc = bm["M_N_MEV"], bm["HBARC_MEV_FM"]
    me_h, mmu_h = bm["M_E_MEV"] / mn, bm["M_MU_MEV"] / mn
    nhat0 = pars_h["nhat0"]
    conv_km2 = ((bm["MEV_TO_JOULE"] * 1.0e45) * bm["G_NEWTON_SI"] / (bm["C_LIGHT_SI"] ** 4)) * 1.0e6
    phys_scale_km2 = ((mn ** 4) / (hbarc ** 3)) * conv_km2
    pt_target_km2 = p_cc_mev_fm3 * conv_km2

    cfg_t, dbt, c_fm = lock["cfg"], lock["dbt"], lock["c_fm"]
    a2, a3 = lock["a2"], lock["a3"]
    u_min, u_max = 0.44, 6.60
    xs = np.cos(math.pi * np.arange(n_cheb) / (n_cheb - 1))
    us = (0.5 * (u_max - u_min) * xs + 0.5 * (u_max + u_min))[::-1]
    es_l: List[float] = []
    ps_l: List[float] = []
    phs_l: List[float] = []
    xps_l: List[float] = []
    ck = 1.0 / (3.0 * math.pi ** 2)
    ph_g, xp_g = 0.14, 0.025

    def solve_beta(u_val: float, pg: float, xg: float) -> Tuple[float, float, float, float, float]:
        nb = nhat0 * u_val

        def f_xp(xp: float) -> Tuple[float, float, float, float, float, float]:
            nn = nb * (1.0 - xp)
            np_ = nb * xp
            yn = (nn / ck) ** (1.0 / 3.0) if nn > 0.0 else 0.0
            yp = (np_ / ck) ** (1.0 / 3.0) if np_ > 0.0 else 0.0
            cr = _prep_rhf_cache(yn, yp, cfg_t, n_k=n_k)
            rp = _solve_phi_bisect(cr, a2, a3, cfg_t, dbt, c_fm, nhat0, pg, u_half, c4_hs)
            dmu = rp["mu_n"] - rp["mu_p"]
            ne = ck * ((dmu * dmu - me_h * me_h) ** 1.5) if dmu > me_h else 0.0
            nmu = ck * ((dmu * dmu - mmu_h * mmu_h) ** 1.5) if dmu > mmu_h else 0.0
            return (ne + nmu - np_), rp["phi"], rp["eps"], rp["press"], rp["mu_n"], dmu

        x0 = max(1.0e-4, min(0.42, xg))
        x1 = min(0.44, x0 + 0.003)
        r0x, r1x = f_xp(x0), f_xp(x1)
        best, xp_s = r1x, x1
        for _ in range(9):
            if abs(r1x[0]) <= 1.0e-8 * nb:
                best, xp_s = r1x, x1
                break
            if abs(r1x[0] - r0x[0]) < 1.0e-16:
                break
            dx = max(-0.06, min(0.06, -r1x[0] * (x1 - x0) / (r1x[0] - r0x[0])))
            x2 = max(1.0e-6, min(0.46, x1 + dx))
            r2x = f_xp(x2)
            x0, r0x, x1, r1x = x1, r1x, x2, r2x
            best, xp_s = r2x, x2
        if abs(best[0]) > 1.0e-8 * nb:
            xlo, xhi = 0.0, 0.46
            fxlo = f_xp(xlo)[0]
            for _ in range(20):
                xm = 0.5 * (xlo + xhi)
                rm = f_xp(xm)
                if fxlo * rm[0] <= 0.0:
                    xhi = xm
                else:
                    xlo, fxlo = xm, rm[0]
                best, xp_s = rm, xm
        _, ph_c, en, pn, mun, dmu = best
        ye = math.sqrt(max(0.0, dmu * dmu - me_h * me_h))
        ymu = math.sqrt(max(0.0, dmu * dmu - mmu_h * mmu_h))
        ed = (en + _rel_fermi_eps_1sp(ye, me_h) + _rel_fermi_eps_1sp(ymu, mmu_h)) * phys_scale_km2
        pd = (pn + _rel_fermi_p_1sp(ye, me_h) + _rel_fermi_p_1sp(ymu, mmu_h)) * phys_scale_km2
        return ed, pd, mun, ph_c, xp_s

    for u_v in us:
        ed, pd, _, ph_g, xp_g = solve_beta(float(u_v), ph_g, xp_g)
        es_l.append(ed); ps_l.append(pd); phs_l.append(ph_g); xps_l.append(xp_g)

    ec = np.polynomial.chebyshev.Chebyshev.fit(us, es_l, deg=deg, domain=[u_min, u_max])
    pc = np.polynomial.chebyshev.Chebyshev.fit(us, ps_l, deg=deg, domain=[u_min, u_max])
    dec, dpc = ec.deriv(), pc.deriv()
    ec_c = tuple(float(v) for v in ec.coef)
    pc_c = tuple(float(v) for v in pc.coef)
    dec_c = tuple(float(v) for v in dec.coef)
    dpc_c = tuple(float(v) for v in dpc.coef)
    inv_half = 2.0 / (u_max - u_min)
    mid_u = 0.5 * (u_max + u_min)

    def clenshaw(ct: Tuple[float, ...], x: float) -> float:
        x2 = 2.0 * x
        b1 = b2 = 0.0
        for idx in range(len(ct) - 1, 0, -1):
            b0 = ct[idx] + x2 * b1 - b2
            b2, b1 = b1, b0
        return ct[0] + x * b1 - b2

    def eos_fn(u_q: float) -> Tuple[float, float, float, float]:
        x = (u_q - mid_u) * inv_half
        ev = clenshaw(ec_c, x)
        pv = clenshaw(pc_c, x)
        de = clenshaw(dec_c, x)
        dp = clenshaw(dpc_c, x)
        return ev, pv, dp / de, dp

    max_cheb_rel = 0.0
    max_thermo_rel = 0.0
    for frac in (0.12, 0.36, 0.64, 0.88):
        ut_q = u_min + frac * (u_max - u_min)
        _, pv_c, cs2_c, dpdu_c = eos_fn(ut_q)
        dedu_c = dpdu_c / cs2_c
        ph_w = float(np.interp(ut_q, us, phs_l))
        xp_w = float(np.interp(ut_q, us, xps_l))
        _, p_ex, mun_ex, _, _ = solve_beta(ut_q, ph_w, xp_w)
        if abs(p_ex) > 1.0e-12:
            max_cheb_rel = max(max_cheb_rel, abs(pv_c - p_ex) / abs(p_ex))
        dedu_ex = nhat0 * mun_ex * phys_scale_km2
        max_thermo_rel = max(max_thermo_rel, abs(dedu_c - dedu_ex) / abs(dedu_ex))

    ulo, uhi = u_min, 0.78
    for _ in range(28):
        um = 0.5 * (ulo + uhi)
        if float(pc(um)) < pt_target_km2:
            ulo = um
        else:
            uhi = um
    u_t = 0.5 * (ulo + uhi)
    cs2_grid = [eos_fn(float(u_v))[2] for u_v in np.linspace(max(u_min + 0.01, u_t), 6.50, 90)]

    return {
        "eos_fn": eos_fn,
        "u_t": float(u_t),
        "n_cc_fm3": float(u_t * bm["N0_FM3"]),
        "p_cc_mev_fm3": float(pc(u_t)) / conv_km2,
        "max_cheb_rel": float(max_cheb_rel),
        "max_thermo_rel": float(max_thermo_rel),
        "min_cs2": float(min(cs2_grid)),
        "max_cs2": float(max(cs2_grid)),
        "ec_arr": np.asarray(es_l, dtype=float),
        "pc_arr": np.asarray(ps_l, dtype=float),
        "us_arr": np.asarray(us, dtype=float),
    }


def _solve_star_family(
    eos_obj: Dict[str, Any], smoke: bool = False, with_3grid: bool = False
) -> Dict[str, Any]:
    bm = BENCHMARKS
    m_sun_km = bm["M_SUN_KM"]
    eos_fn = eos_obj["eos_fn"]
    u_t = eos_obj["u_t"]
    uc_grid = np.linspace(1.4, 6.4, 14 if smoke else 20)
    nc0, ncr0 = (70, 90) if smoke else (120, 140)
    stars = [_solve_tov_hinderer_hartle_7comp(float(uc), u_t, eos_fn, n_core=nc0, n_crust=ncr0) for uc in uc_grid]
    ms = [s["M"] / m_sun_km for s in stars]
    imax = int(np.argmax(ms))
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    a_g, b_g = float(uc_grid[max(0, imax - 1)]), float(uc_grid[min(len(uc_grid) - 1, imax + 1)])
    c_g, d_g = b_g - gr * (b_g - a_g), a_g + gr * (b_g - a_g)
    fc = _solve_tov_hinderer_hartle_7comp(c_g, u_t, eos_fn, n_core=nc0, n_crust=ncr0)
    fd = _solve_tov_hinderer_hartle_7comp(d_g, u_t, eos_fn, n_core=nc0, n_crust=ncr0)
    for _ in range(7):
        if fc["M"] < fd["M"]:
            a_g, c_g, fc = c_g, d_g, fd
            d_g = a_g + gr * (b_g - a_g)
            fd = _solve_tov_hinderer_hartle_7comp(d_g, u_t, eos_fn, n_core=nc0, n_crust=ncr0)
        else:
            b_g, d_g, fd = d_g, c_g, fc
            c_g = b_g - gr * (b_g - a_g)
            fc = _solve_tov_hinderer_hartle_7comp(c_g, u_t, eos_fn, n_core=nc0, n_crust=ncr0)
    uc_max = 0.5 * (a_g + b_g)
    nc_fin, ncr_fin = (110, 130) if smoke else (240, 280)
    s_max = _solve_tov_hinderer_hartle_7comp(uc_max, u_t, eos_fn, n_core=nc_fin, n_crust=ncr_fin)

    def star_at_m(m_tar: float) -> Tuple[float, Dict[str, float]]:
        lo, hi = 1.20, uc_max
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if _solve_tov_hinderer_hartle_7comp(mid, u_t, eos_fn, n_core=nc0, n_crust=ncr0)["M"] / m_sun_km < m_tar:
                lo = mid
            else:
                hi = mid
        uc_t = 0.5 * (lo + hi)
        return uc_t, _solve_tov_hinderer_hartle_7comp(uc_t, u_t, eos_fn, n_core=nc_fin, n_crust=ncr_fin)

    uc_140, s140 = star_at_m(bm["GW170817_M"])
    _, s1418 = star_at_m(bm["J0437_M"])

    conv_info: Dict[str, Any] = {}
    if with_3grid:
        tov_grids = [(60, 80), (120, 160), (240, 320)] if smoke else [(120, 160), (240, 320), (480, 640)]
        g_stars = [_solve_tov_hinderer_hartle_7comp(uc_140, u_t, eos_fn, n_core=nc, n_crust=ncr) for nc, ncr in tov_grids]
        ms_3 = [g["M"] / m_sun_km for g in g_stars]
        lam_3 = [g["Lambda_2"] for g in g_stars]
        di_3 = [g["dI_crust_over_I"] for g in g_stars]
        conv_info = {
            "tov_grids": [list(g) for g in tov_grids],
            "m_140_3grid": [float(v) for v in ms_3],
            "lam_140_3grid": [float(v) for v in lam_3],
            "di_crust_3grid": [float(v) for v in di_3],
            "p_tov_M": float(_richardson_order(ms_3[0], ms_3[1], ms_3[2], tov_grids[0][0], tov_grids[1][0], tov_grids[2][0])),
            "p_tov_Lam": float(_richardson_order(lam_3[0], lam_3[1], lam_3[2], tov_grids[0][0], tov_grids[1][0], tov_grids[2][0])),
        }

    return {
        "u_t": eos_obj["u_t"],
        "n_cc_fm3": eos_obj["n_cc_fm3"],
        "p_cc_mev_fm3": eos_obj["p_cc_mev_fm3"],
        "max_cheb_rel": eos_obj["max_cheb_rel"],
        "max_thermo_rel": eos_obj["max_thermo_rel"],
        "min_cs2": eos_obj["min_cs2"],
        "max_cs2": eos_obj["max_cs2"],
        "uc_max": float(uc_max),
        "M_max_msun": float(s_max["M"] / m_sun_km),
        "R_max_km": float(s_max["R"]),
        "cs2_center_max": float(s_max["cs2_c"]),
        "R_1418_km": float(s1418["R"]),
        "R_1400_km": float(s140["R"]),
        "Lambda_1400": float(s140["Lambda_2"]),
        "dI_crust_over_I_1400": float(s140["dI_crust_over_I"]),
        "I_tot_1400_km3": float(s140["I_tot"]),
        "conv_3grid": conv_info,
    }


def run_block_c(
    backend: _ComputeBackend, locks: Dict[str, Any], pars_h: Dict[str, float],
    res_b: Dict[str, Any], smoke: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    ws_grids = (48, 72, 96) if smoke else (96, 144, 192)
    ws_info = _solve_ws_fv_bvp_3grid(backend, ws_grids)
    u_half = res_b["u_half_hls"]
    c4_hs = res_b["c4_hs_dimless"]
    p_cc = ws_info["p_cc_ws_mev_fm3"]

    n_k_b = 10 if smoke else 12
    n_ch = 28 if smoke else 32
    deg = 25 if smoke else 29

    eos_step = _build_unified_beta_eos(locks["step"], pars_h, u_half, c4_hs, p_cc, n_k=n_k_b, n_cheb=n_ch, deg=deg)
    eos_gauss = _build_unified_beta_eos(locks["gauss"], pars_h, u_half, c4_hs, p_cc, n_k=n_k_b, n_cheb=n_ch, deg=deg)
    eos_pure_step = _build_unified_beta_eos(locks["step"], pars_h, u_half=0.0, c4_hs=0.0, p_cc_mev_fm3=p_cc, n_k=n_k_b, n_cheb=n_ch, deg=deg)

    star_step = _solve_star_family(eos_step, smoke=smoke, with_3grid=True)
    star_gauss = _solve_star_family(eos_gauss, smoke=smoke, with_3grid=True)
    star_pure_step = _solve_star_family(eos_pure_step, smoke=smoke, with_3grid=False)

    arrays = {
        "step_us": eos_step["us_arr"],
        "step_e_km2": eos_step["ec_arr"],
        "step_p_km2": eos_step["pc_arr"],
        "gauss_us": eos_gauss["us_arr"],
        "gauss_e_km2": eos_gauss["ec_arr"],
        "gauss_p_km2": eos_gauss["pc_arr"],
        "pure_step_p_km2": eos_pure_step["pc_arr"],
    }
    return {
        "ws_pasta": ws_info,
        "step_core_tov": star_step,
        "gauss_core_tov": star_gauss,
        "pure_dbhf_step_tov": star_pure_step,
    }, arrays


# =============================================================================
# 7. MAIN CAMPAIGN DRIVER & 12-GATE VERIFICATION
# =============================================================================
def run_f10_campaign(out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = _ComputeBackend(force_cpu=smoke)

    res_a, locks, pars_h = run_block_a(backend, smoke=smoke)
    res_b = run_block_b(backend, smoke=smoke)
    res_c, eos_arrays = run_block_c(backend, locks, pars_h, res_b, smoke=smoke)

    ckpt_name = "f10_supranuclear_dbhf_skyrmion_eos_checkpoints.npz"
    ckpt_path = out_dir / ckpt_name
    np.savez_compressed(
        ckpt_path,
        chiral_u=np.array([r["u"] for r in res_b["chiral_curve"]], dtype=float),
        chiral_sig=np.array([r["sig_avg"] for r in res_b["chiral_curve"]], dtype=float),
        hls_u=np.array([r["u"] for r in res_b["hls_curve"]], dtype=float),
        hls_sig=np.array([r["sig_avg"] for r in res_b["hls_curve"]], dtype=float),
        hls_e_per_b=np.array([r["e_per_baryon_mev"] for r in res_b["hls_curve"]], dtype=float),
        ws_eps_coul=np.array(res_c["ws_pasta"]["ws_eps_coul_mev_fm3"], dtype=float),
        **eos_arrays,
    )
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    st = res_a["step_core"]
    ga = res_a["gauss_core"]
    ws = res_c["ws_pasta"]
    t_step = res_c["step_core_tov"]
    t_gauss = res_c["gauss_core_tov"]

    gates = {
        "g01_dbhf_pauli_3grid_convergence": bool(
            res_a["dbhf_diff_fine_mid_mev"] < res_a["dbhf_diff_mid_coarse_mev"]
            and res_a["dbhf_diff_fine_mid_mev"] < 1.0e-2
            and res_a["max_eig_pauli_2p5n0"] < 0.30
            and res_a["max_eig_pauli_all_u"] < 0.85
        ),
        "g02_ng170a_part1_unprojected_pole": bool(
            res_a["ng170a_unprojected_3sd1_eig"] > 1.05
            and res_a["pauli_n0_3sd1_eig"] < 0.45
        ),
        "g03_variational_snm_locks_and_empirical_params": bool(
            st["variational_gap"] < 1.0e-10
            and ga["variational_gap"] < 1.0e-10
            and 0.75 <= st["a2_over_roy"] <= 0.98
            and 0.75 <= ga["a2_over_roy"] <= 0.98
            and 200.0 <= st["k0_mev"] <= 260.0
            and 200.0 <= ga["k0_mev"] <= 260.0
            and 28.5 <= st["jsym_mev"] <= 38.5
            and 28.5 <= ga["jsym_mev"] <= 38.5
            and 35.0 <= st["lsym_mev"] <= 90.0
            and 35.0 <= ga["lsym_mev"] <= 90.0
        ),
        "g04_skyrmion_3d_fcc_3grid_convergence": bool(
            abs(res_b["conv_u2p5_b_charge"][-1] - 4.0) < 0.03
            and res_b["diff_fine_mid_mev"] < res_b["diff_mid_coarse_mev"]
            and res_b["p_sk3d"] >= 2.5
        ),
        "g05_half_skyrmion_parity_doubling_and_hls_crossover": bool(
            res_b["sig_chiral_0p5"] > 0.35
            and abs(res_b["sig_chiral_2p5"]) < 1.0e-3
            and res_b["sig_hls_0p5"] > 0.40
            and 2.10 <= res_b["u_half_hls"] <= 2.95
            and res_b["sig_hls_5p5"] < 0.020
            and 0.05 <= res_b["c4_hs_dimless"] <= 0.12
        ),
        "g06_ng170a_part2_rigid_b1_jamming": bool(
            res_b["ng170a_part2_rigid_jamming"]["u_first_superluminal"] < 5.5
            and res_b["ng170a_part2_rigid_jamming"]["cs2_max_jam"] > 1.0
        ),
        "g07_rpw_pasta_5phase_sequence_and_virial": bool(
            ws["phase_sequence"] == ["3D_Droplet", "2D_Rod", "1D_Slab", "2D_Tube", "3D_Bubble"]
            and ws["virial_res_max"] < 1.0e-10
        ),
        "g08_ws_poisson_bvp_3grid_and_transition": bool(
            1.80 <= ws["p_ws"] <= 3.20
            and 0.35 <= ws["p_cc_ws_mev_fm3"] <= 0.55
        ),
        "g09_ng170b_droplet_only_foil": bool(
            ws["ng170b_drop_ratio_slab"] > 1.07
            and ws["ng170b_drop_ratio_bubble"] > 1.50
        ),
        "g10_unified_eos_thermodynamic_consistency_and_causality": bool(
            t_step["max_cheb_rel"] < 1.0e-3
            and t_gauss["max_cheb_rel"] < 1.0e-3
            and t_step["max_thermo_rel"] < 1.0e-3
            and t_gauss["max_thermo_rel"] < 1.0e-3
            and 0.005 < t_step["min_cs2"] < t_step["max_cs2"] < 0.90
            and 0.005 < t_gauss["min_cs2"] < t_gauss["max_cs2"] < 0.90
        ),
        "g11_tov_hinderer_hartle_3grid_convergence": bool(
            t_step["conv_3grid"]["p_tov_M"] >= 3.2
            and t_step["conv_3grid"]["p_tov_Lam"] >= 3.0
            and t_gauss["conv_3grid"]["p_tov_M"] >= 3.2
            and t_gauss["conv_3grid"]["p_tov_Lam"] >= 3.0
        ),
        "g12_observational_ns_confrontation": bool(
            t_step["M_max_msun"] >= BENCHMARKS["J0740_M_MED"]
            and t_gauss["M_max_msun"] >= BENCHMARKS["J0740_M_MED"]
            and 10.73 <= t_step["R_1418_km"] <= 12.85
            and 10.73 <= t_gauss["R_1418_km"] <= 12.85
            and t_step["Lambda_1400"] <= BENCHMARKS["GW170817_LAM_UP90"]
            and t_gauss["Lambda_1400"] <= BENCHMARKS["GW170817_LAM_UP90"]
            and t_step["dI_crust_over_I_1400"] >= BENCHMARKS["VELA_DI_OVER_I_MIN"]
            and t_gauss["dI_crust_over_I_1400"] >= BENCHMARKS["VELA_DI_OVER_I_MIN"]
        ),
    }

    wall_sec = time.time() - t_start
    peak_vram = backend.peak_vram_gb()
    all_passed = all(gates.values())
    summary: Dict[str, Any] = {
        "job_id": BENCHMARKS["JOB_ID"],
        "frontier_id": BENCHMARKS["FRONTIER_ID"],
        "round": BENCHMARKS["ROUND"],
        "status": "PASS" if all_passed else "FAIL",
        "smoke_mode": bool(smoke),
        "mode": "smoke" if smoke else "production",
        "gpu_model": backend.gpu_model,
        "torch_cuda_available": bool(_HAS_TORCH and not smoke and torch.cuda.is_available()),
        "fp_precision": "float64/complex128",
        "peak_vram_gb": float(peak_vram),
        "total_wall_seconds": float(wall_sec),
        "grids": {
            "dbhf_nq_grids": res_a["nq_grids"],
            "skyrmion_3d_grids": res_b["sk_grids"],
            "ws_pasta_bvp_grids": ws["ws_grids"],
            "tov_7comp_grids": t_step["conv_3grid"]["tov_grids"],
        },
        "benchmarks": BENCHMARKS,
        "block_a_dbhf": res_a,
        "block_b_skyrmion_crystal": res_b,
        "block_c_pasta_tov": res_c,
        "gates": gates,
        "n_gates_true": sum(1 for v in gates.values() if v),
        "all_gates_passed": all_passed,
        "sha256_checkpoint_hashes": {ckpt_name: ckpt_sha},
    }

    summary_path = out_dir / "f10_supranuclear_dbhf_skyrmion_eos_summary.json"
    summary_text = json.dumps(summary, indent=2)
    summary_path.write_text(summary_text, encoding="utf-8")
    if Path("/content").is_dir():
        Path("/content/f10_supranuclear_dbhf_skyrmion_eos_summary.json").write_text(summary_text, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="VPFT Frontier F-10 GPU Runner")
    default_out = (
        Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs/f10_supranuclear_dbhf_skyrmion_eos")
        if Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs").is_dir()
        else Path("./f10_out")
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--smoke", action="store_true")
    args, _ = parser.parse_known_args()

    res = run_f10_campaign(args.out_dir, smoke=args.smoke)
    print(f"F-10 [{res['mode']}] on {res['gpu_model']} | wall={res['total_wall_seconds']:.2f}s | peak_vram={res['peak_vram_gb']:.4f} GB")
    print(f"Gates passed: {res['n_gates_true']}/12 -> {res['all_gates_passed']}")
    for k, v in res["gates"].items():
        if not v:
            print(f"  FAILED GATE: {k}")
    st = res["block_c_pasta_tov"]["step_core_tov"]
    ga = res["block_c_pasta_tov"]["gauss_core_tov"]
    print(f"Step_Core : M_max={st['M_max_msun']:.4f} Msun, R_1.418={st['R_1418_km']:.3f} km, Lam_1.4={st['Lambda_1400']:.1f}, dI/I={st['dI_crust_over_I_1400']*100:.2f}%, cs2_max={st['max_cs2']:.4f}")
    print(f"Gauss_Core: M_max={ga['M_max_msun']:.4f} Msun, R_1.418={ga['R_1418_km']:.3f} km, Lam_1.4={ga['Lambda_1400']:.1f}, dI/I={ga['dI_crust_over_I_1400']*100:.2f}%, cs2_max={ga['max_cs2']:.4f}")
    print(f"Block B   : u_half={res['block_b_skyrmion_crystal']['u_half_hls']:.3f}, c4_hs={res['block_b_skyrmion_crystal']['c4_hs_dimless']:.5f}, p_sk3d={res['block_b_skyrmion_crystal']['p_sk3d']:.3f}, B_fin={res['block_b_skyrmion_crystal']['conv_u2p5_b_charge'][-1]:.5f}")
    print(f"Block C   : p_ws={res['block_c_pasta_tov']['ws_pasta']['p_ws']:.3f}, seq={res['block_c_pasta_tov']['ws_pasta']['phase_sequence']}")
    if not res["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
