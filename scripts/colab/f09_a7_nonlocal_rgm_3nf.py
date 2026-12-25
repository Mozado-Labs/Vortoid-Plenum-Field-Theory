"""Tier 2 Colab GPU Frontier F-09 (`L7.3.17` & `L7.3.17a_NOGO`, Round 117):
Fully Nonlocal 7-Nucleon Antisymmetrized RGM/GCM Slater Exchange Kernels
+ 30-Triad 6D Spherical Gauss-Legendre N2LO Fujita-Miyazawa 2-Pion 3NF
+ 5-Channel Schur Doorway (^7Be, ^7Li) + Outgoing Coulomb Hankel Scattering
for Peripheral C_ANC^2, S_34(0) / S_{t alpha}(0), & 3-Grid IRK4 BBN.

Zero empirical target inversion: all hadronic & cluster scales derive forward
from VPFT's L3.2.9 Derrick B in {1, 3, 4} Skyrmion + HLS couplings with Half-VMD
and Top-Core zero-parameter vertex brackets. Executes in IEEE-754 `float64` /
`complex128` on Google Colab CUDA GPU via PyTorch (with deterministic NumPy/SciPy
CPU fallback for lightweight local `--smoke` checks).

Standalone script (zero `pft5` imports) runnable via `colab exec -s <NAME> -f`.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh as scipy_eigh
from scipy.optimize import brentq
from scipy.special import erf as scipy_erf, ive as scipy_ive

try:
    import mpmath as mp
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mpmath"])
    import mpmath as mp

try:
    import torch

    torch.set_default_dtype(torch.float64)
    torch.backends.cuda.matmul.allow_tf32 = False
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


# =============================================================================
# 1. FROZEN L3.2.9 SKYRME-HLS SPINE & QUARANTINED EMPIRICAL BENCHMARKS
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "f09_a7_nonlocal_rgm_3nf",
    "FRONTIER_ID": "F-09",
    "ROUND": 117,
    "GIT_COMMIT_REF": "round117_f09_a7_nonlocal_rgm_3nf",
    # Canonical physical constants & PDG/TUNL/Solar-Fusion-III/Planck targets
    "HBAR_C_MEV_FM": 197.3269804,
    "F_PI_MEV": 92.2,
    "E_S_HLS": 5.95,
    "G_A_AXIAL": 1.2754,
    "M_PI_MEV": 138.0,
    "M_SIGMA_ROY_MEV": 441.0,
    "DELTA_MN_MEV": 293.0,
    "BONN_GS_OVER_GW_SQ": 0.405,
    "MU_P_ANOM": 1.79284734,
    "MU_N_ANOM": -1.91304273,
    "M_N_MEV": 938.918,
    "M_U_MEV": 931.49410242,
    "M_ALPHA_AMU": 4.001506,
    "M_HE3_AMU": 3.014932,
    "M_TRITON_AMU": 3.015501,
    "ALPHA_EM_INV": 137.035999084,
    # BBN & Solar Fusion benchmarks
    "Q_NP_MEV": 1.29333236,
    "M_E_MEV": 0.51099895,
    "TAU_N_SEC": 878.4,
    "S34_0_EXP_KEVB": 0.56,
    "S34_0_ERR_KEVB": 0.03,
    "S34_SF_SLOPE_INV_KEV": 8.4e-4,
    "STA_0_EXP_KEVB": 0.098,
    "BE7_E32_EXP_MEV": -1.5866,
    "BE7_E12_EXP_MEV": -1.1575,
    "BE7_DSO_EXP_MEV": 0.4291,
    "LI7_E32_EXP_MEV": -2.4670,
    "LI7_DSO_EXP_MEV": 0.4776,
    "BE7_C_ANC_TOT_EXP_FM_INV": 27.2,
    "PLANCK_YP_EXP": 0.245,
    "PLANCK_DH_EXP": 2.547e-5,
    "SBBN_LI7_EXP": 4.72e-10,
}


# =============================================================================
# 2. GPU / CPU DOUBLE-PRECISION ARRAY ADAPTER
# =============================================================================
class _ComputeBackend:
    """Thin float64/complex128 adapter routing heavy batched linear algebra onto CUDA PyTorch
    when available on Colab GPU, with exact deterministic NumPy/SciPy fallback."""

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

    def tensor_f64(self, arr: Any) -> Any:
        if self.use_torch:
            return torch.as_tensor(arr, dtype=torch.float64, device=self.device)
        return np.asarray(arr, dtype=np.float64)

    def tensor_c128(self, arr: Any) -> Any:
        if self.use_torch:
            return torch.as_tensor(arr, dtype=torch.complex128, device=self.device)
        return np.asarray(arr, dtype=np.complex128)

    def to_numpy(self, t: Any) -> np.ndarray:
        if self.use_torch and isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    def zeros_f64(self, shape: Tuple[int, ...]) -> Any:
        if self.use_torch:
            return torch.zeros(shape, dtype=torch.float64, device=self.device)
        return np.zeros(shape, dtype=np.float64)

    def eye_f64(self, n: int) -> Any:
        if self.use_torch:
            return torch.eye(n, dtype=torch.float64, device=self.device)
        return np.eye(n, dtype=np.float64)

    def eigh(self, mat: Any) -> Tuple[Any, Any]:
        if self.use_torch:
            return torch.linalg.eigh(mat)
        return np.linalg.eigh(mat)

    def solve(self, a: Any, b: Any) -> Any:
        if self.use_torch:
            return torch.linalg.solve(a, b)
        return np.linalg.solve(a, b)

    def spherical_il_scaled(self, z: Any, ell: int) -> Any:
        """Compute sgn(z)^ell * sqrt(pi/(2|z|)) * I_{ell+1/2}(|z|) * exp(-|z|)."""
        if self.use_torch:
            sgn = -1.0 if (ell % 2 == 1) else 1.0
            sign_mask = torch.where(z < 0.0, sgn, 1.0)
            x = torch.abs(z)
            xs = torch.clamp(x, max=0.6)
            df = 1.0
            for k in range(1, 2 * ell + 2, 2):
                df *= float(k)
            term = (xs**ell) / df
            small = term
            x2 = 0.5 * xs * xs
            for m in range(1, 10):
                term = term * x2 / float(m * (2 * ell + 2 * m + 1))
                small = small + term
            small = small * torch.exp(-xs)

            xl = torch.clamp(x, min=0.6)
            em2 = torch.exp(-2.0 * xl)
            if ell == 0:
                large = (1.0 - em2) / (2.0 * xl)
            elif ell == 1:
                large = ((xl - 1.0) + (xl + 1.0) * em2) / (2.0 * xl * xl)
            elif ell == 2:
                large = ((xl * xl - 3.0 * xl + 3.0) - (xl * xl + 3.0 * xl + 3.0) * em2) / (2.0 * (xl**3))
            elif ell == 3:
                large = (
                    (xl**3 - 6.0 * xl**2 + 15.0 * xl - 15.0)
                    + (xl**3 + 6.0 * xl**2 + 15.0 * xl + 15.0) * em2
                ) / (2.0 * (xl**4))
            elif ell == 4:
                p = xl**4 - 10.0 * xl**3 + 45.0 * xl**2 - 105.0 * xl + 105.0
                q = xl**4 + 10.0 * xl**3 + 45.0 * xl**2 + 105.0 * xl + 105.0
                large = (p - q * em2) / (2.0 * (xl**5))
            else:
                raise ValueError(f"Unsupported partial wave ell={ell}")
            return sign_mask * torch.where(x <= 0.6, small, large)
        az = np.maximum(np.abs(z), 1.0e-30)
        res = np.where(z < 0.0, (-1.0) ** ell, 1.0) * np.sqrt(math.pi / (2.0 * az)) * scipy_ive(ell + 0.5, az)
        return np.where(np.abs(z) < 1.0e-12, 1.0 if ell == 0 else 0.0, res)


# =============================================================================
# 3. ELEMENTARY SPHERICAL BESSEL, SKYRME B IN {1,3,4}, & S_7 SLATER KERNEL TABLE
# =============================================================================
def _j0_np(x: np.ndarray) -> np.ndarray:
    return np.where(x < 1.0e-8, 1.0 - x * x / 6.0, np.sin(x) / np.maximum(1.0e-12, x))


def _j1_np(x: np.ndarray) -> np.ndarray:
    return np.where(x < 1.0e-4, x / 3.0 - (x**3) / 30.0, np.sin(x) / (x * x) - np.cos(x) / np.maximum(x, 1.0e-30))


def _j2_np(x: np.ndarray) -> np.ndarray:
    return np.where(
        x < 1.0e-3,
        (x * x) / 15.0,
        ((3.0 / np.maximum(x * x, 1.0e-30) - 1.0) * np.sin(x) - 3.0 * np.cos(x) / np.maximum(x, 1.0e-30))
        / np.maximum(x, 1.0e-30),
    )


def _j3_np(x: np.ndarray) -> np.ndarray:
    return np.where(
        x < 5.0e-3,
        (x**3) / 105.0,
        (
            (15.0 / np.maximum(x**3, 1.0e-30) - 6.0 / np.maximum(x, 1.0e-30)) * np.sin(x)
            - (15.0 / np.maximum(x * x, 1.0e-30) - 1.0) * np.cos(x)
        )
        / np.maximum(x, 1.0e-30),
    )


def _step_tensor_fourier(q_arr: np.ndarray, m_val: float, r_c: float) -> np.ndarray:
    mrc = m_val * r_c
    qrc = q_arr * r_c
    j1ox = np.where(qrc < 1.0e-4, 1.0 / 3.0 - qrc * qrc / 30.0, _j1_np(qrc) / np.maximum(qrc, 1.0e-30))
    sinc_q = np.where(qrc < 1.0e-5, r_c * (1.0 - qrc * qrc / 6.0), np.sin(qrc) / np.maximum(q_arr, 1.0e-30))
    em = math.exp(-mrc)
    return 3.0 * em * (1.0 + mrc) * j1ox - (m_val**2) * em / (q_arr**2 + m_val**2) * (
        np.cos(qrc) + m_val * sinc_q
    )


def _solve_derrick_skyrme(b_num: int, q_grid: np.ndarray) -> Tuple[float, float, np.ndarray]:
    hbar_c = BENCHMARKS["HBAR_C_MEV_FM"]
    f_pi = BENCHMARKS["F_PI_MEV"]
    e_s = BENCHMARKS["E_S_HLS"]
    m_pi = BENCHMARKS["M_PI_MEV"]
    lam_6 = 3.0 / (2.0 * math.sqrt(2.0) * f_pi)

    u = np.linspace(1.0e-4, 5.0, 1600)
    du = float(u[1] - u[0])
    f = math.pi * np.exp(-u * u)
    fp = -2.0 * u * f
    s = np.sin(f)
    i2 = 2.0 * math.pi * (f_pi / hbar_c) ** 2 * hbar_c * float(np.sum(u * u * fp * fp + 2.0 * b_num * s * s) * du)
    i4 = (2.0 * math.pi / (e_s**2)) * hbar_c * float(
        np.sum(b_num * s * s * (2.0 * fp * fp + b_num * (s * s) / (u * u))) * du
    )
    b_u = (-2.0 * b_num / math.pi) * s * s * fp
    b_u = b_u * (b_num / float(np.sum(b_u) * du))
    i6 = 0.5 * (lam_6 * hbar_c) ** 2 * hbar_c * float(
        4.0 * math.pi * np.sum((b_num / (2.0 * math.pi**2) * s * s * fp / (u * u)) ** 2 * u * u) * du
    )
    i0 = (m_pi * f_pi) ** 2 / (hbar_c**3) * float(4.0 * math.pi * np.sum(u * u * (1.0 - np.cos(f))) * du)
    r2_pos = sorted([rt.real for rt in np.roots([3.0 * i0, i2, -i4, -3.0 * i6]) if abs(rt.imag) < 1.0e-8 and rt.real > 0.0])[0]
    r_eq = math.sqrt(r2_pos)
    r_rms = r_eq * math.sqrt(float(np.sum(u * u * b_u) * du) / float(b_num))
    f_q = (_j0_np(np.outer(q_grid, u * r_eq)) @ (b_u / r_eq)) * (du * r_eq)
    return r_eq, r_rms, f_q


def _build_s7_slater_exchange_table() -> Dict[str, Any]:
    """Enumerate all 7! = 5040 permutations of (0s)^4 x (0s)^3 to derive exact
    A=4+3 RGM norm exchange weights w_k = [1, -3, 3, -1] and the 15-row two-body
    central exchange operator matrix [1, sigma.sigma', tau.tau', sigma.sigma' tau.tau']."""
    sp_st = [0, 1, 2, 3, 0, 1, 2]
    pauli = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
    s_dot = sum(np.kron(pauli[k], pauli[k]) for k in (1, 2, 3))

    def _op2(s_op: np.ndarray, t_op: np.ndarray) -> np.ndarray:
        mat = np.zeros((16, 16), dtype=float)
        for s1 in range(2):
            for t1 in range(2):
                i = 2 * s1 + t1
                for s2 in range(2):
                    for t2 in range(2):
                        j = 2 * s2 + t2
                        for s1p in range(2):
                            for t1p in range(2):
                                ip = 2 * s1p + t1p
                                for s2p in range(2):
                                    for t2p in range(2):
                                        jp = 2 * s2p + t2p
                                        mat[4 * ip + jp, 4 * i + j] = (
                                            s_op[2 * s1p + s2p, 2 * s1 + s2] * t_op[2 * t1p + t2p, 2 * t1 + t2]
                                        ).real
        return mat

    ops = [np.eye(16), _op2(s_dot, np.eye(4)), _op2(np.eye(4), s_dot), _op2(s_dot, s_dot)]
    norm_wk = {0: 0, 1: 0, 2: 0, 3: 0}
    rows: Dict[Tuple[Any, ...], np.ndarray] = {}
    n_perms = 0

    for p in itertools.permutations(range(7)):
        n_perms += 1
        inv = sum(1 for i in range(7) for j in range(i + 1, 7) if p[i] > p[j])
        sgn = -1 if (inv % 2) else 1
        pinv = [0] * 7
        for q, bm in enumerate(p):
            pinv[bm] = q
        k_tot = sum(1 for bm in range(4) if pinv[bm] >= 4)
        mm = [r for r in range(7) if sp_st[pinv[r]] != sp_st[r]]
        if len(mm) == 0:
            norm_wk[k_tot] += sgn
        if len(mm) > 2:
            continue
        for m in range(7):
            for n in range(m + 1, 7):
                if any((r != m and r != n) for r in mm):
                    continue
                w4_v = np.array([sgn * op[4 * sp_st[m] + sp_st[n], 4 * sp_st[pinv[m]] + sp_st[pinv[n]]] for op in ops])
                if np.all(np.abs(w4_v) < 1.0e-12):
                    continue
                cm, cn = (-3 if m < 4 else 4), (-3 if n < 4 else 4)
                dm, dn = (-3 if pinv[m] < 4 else 4), (-3 if pinv[n] < 4 else 4)
                sa = sum(0.25 * ((-3.0 / 7.0 if r < 4 else 4.0 / 7.0) ** 2) for r in range(7) if r not in (m, n)) + 0.5 * (0.5 * (cm + cn) / 7.0) ** 2
                sb = sum(0.25 * ((-3.0 / 7.0 if pinv[r] < 4 else 4.0 / 7.0) ** 2) for r in range(7) if r not in (m, n)) + 0.5 * (0.5 * (dm + dn) / 7.0) ** 2
                sab = sum(0.5 * (-3.0 / 7.0 if r < 4 else 4.0 / 7.0) * (-3.0 / 7.0 if pinv[r] < 4 else 4.0 / 7.0) for r in range(7) if r not in (m, n)) + (0.5 * (cm + cn) / 7.0) * (0.5 * (dm + dn) / 7.0)
                dp, dk = (cm - cn) / 7.0, (dm - dn) / 7.0
                if (round(dp, 8), round(dk, 8)) < (round(-dp, 8), round(-dk, 8)):
                    dp, dk = -dp, -dk
                key = (k_tot, round(sa, 9), round(sb, 9), round(sab, 9), round(dp, 9), round(dk, 9))
                rows[key] = rows.get(key, np.zeros(4)) + w4_v

    # Identity permutation k=0 has multiplicity norm_wk[0] == 1 in this spin-isospin labeling
    scale_0 = float(norm_wk[0])
    wk_norm = [norm_wk[k] / scale_0 for k in range(4)]
    for k in list(rows.keys()):
        rows[k] = rows[k] / scale_0

    v_int = np.array([9.0, -9.0, -9.0, -27.0])
    for k_ex, wk in ((0, 1.0), (1, -3.0), (2, 3.0), (3, -1.0)):
        key_int = (k_ex, round(3.0 / 7.0, 9), round(3.0 / 7.0, 9), round((12.0 - 7.0 * k_ex) / 14.0, 9), 0.0, 0.0)
        rows[key_int] = rows.get(key_int, np.zeros(4)) - wk * v_int

    s7_rows = [(k, v) for k, v in sorted(rows.items()) if np.max(np.abs(v)) > 1.0e-9]
    g = 6.0 / 7.0
    min_det_w = min(
        float((g - k[1]) * (g - k[2]) - (0.5 * k[3]) ** 2)
        for k, _ in s7_rows
        if k[0] > 0
    )
    return {
        "n_s7_perms": n_perms,
        "wk_norm": wk_norm,
        "s7_rows": s7_rows,
        "min_det_w": min_det_w,
    }


def _deconvolved_rgm_kernel_batch(
    bk: _ComputeBackend,
    rc_t: Any,
    dr: float,
    b0: float,
    q11_t: Any,
    q22_t: Any,
    q12_t: Any,
    ell: int,
    use_cell_erf: bool = False,
) -> Any:
    """Compute exact 3D Bargmann-Segal deconvolved RGM radial kernel matrices K_L(R', R)
    of shape (B, m_cut, m_cut) for Gaussian overlap parameters (q11, q22, q12)."""
    g = 6.0 / 7.0
    w00 = g - q11_t
    w11 = g - q22_t
    w01 = q12_t
    det_w = w00 * w11 - w01 * w01
    p11 = (g * g / det_w) * w11 - g
    p22 = (g * g / det_w) * w00 - g
    p12 = (g * g / det_w) * w01
    c_pref = (g**4.5) / (((2.0 * math.pi) ** 1.5) * (b0**3) * (det_w**1.5))
    xc = rc_t / b0
    xc1_sq = (xc * xc)[:, None]
    xc2_sq = (xc * xc)[None, :]
    xc12 = xc[:, None] * xc[None, :]
    z = 2.0 * p12[:, None, None] * xc12[None, :, :]
    ang = bk.spherical_il_scaled(z, ell)
    if use_cell_erf:
        r_rr_nodr = (rc_t[:, None] * rc_t[None, :]) * (4.0 * math.pi)
        diff_r = rc_t[:, None] - rc_t[None, :]
        if bk.use_torch:
            p_pos = torch.clamp(p12, min=0.0)
            gam = p_pos / (b0 * b0)
            sg = torch.sqrt(torch.clamp(gam, min=1.0e-30))[:, None, None]
            cell_w = torch.where(
                (gam * (dr * dr))[:, None, None] > 1.0e-8,
                0.5 * math.sqrt(math.pi) / sg * (torch.erf(sg * (diff_r[None, :, :] + 0.5 * dr)) - torch.erf(sg * (diff_r[None, :, :] - 0.5 * dr))),
                dr * torch.exp(-gam[:, None, None] * (diff_r[None, :, :] ** 2)),
            )
            k_pos = r_rr_nodr[None, :, :] * c_pref[:, None, None] * ang * torch.exp(
                -(p11 - p_pos)[:, None, None] * xc1_sq[None, :, :] - (p22 - p_pos)[:, None, None] * xc2_sq[None, :, :]
            ) * cell_w
            k_neg = (r_rr_nodr[None, :, :] * dr) * c_pref[:, None, None] * ang * torch.exp(
                -p11[:, None, None] * xc1_sq[None, :, :] - p22[:, None, None] * xc2_sq[None, :, :] + torch.abs(z)
            )
            k_out = torch.where((p12 > 0.0)[:, None, None], k_pos, k_neg)
            return 0.5 * (k_out + k_out.transpose(-1, -2))
        p_pos = np.maximum(p12, 0.0)
        gam = p_pos / (b0 * b0)
        sg = np.sqrt(np.maximum(gam, 1.0e-30))[:, None, None]
        cell_w = np.where(
            (gam * (dr * dr))[:, None, None] > 1.0e-8,
            0.5 * math.sqrt(math.pi) / sg * (scipy_erf(sg * (diff_r[None, :, :] + 0.5 * dr)) - scipy_erf(sg * (diff_r[None, :, :] - 0.5 * dr))),
            dr * np.exp(-gam[:, None, None] * (diff_r[None, :, :] ** 2)),
        )
        k_pos = r_rr_nodr[None, :, :] * c_pref[:, None, None] * ang * np.exp(
            -(p11 - p_pos)[:, None, None] * xc1_sq[None, :, :] - (p22 - p_pos)[:, None, None] * xc2_sq[None, :, :]
        ) * cell_w
        k_neg = (r_rr_nodr[None, :, :] * dr) * c_pref[:, None, None] * ang * np.exp(
            -p11[:, None, None] * xc1_sq[None, :, :] - p22[:, None, None] * xc2_sq[None, :, :] + np.abs(z)
        )
        k_out = np.where((p12 > 0.0)[:, None, None], k_pos, k_neg)
        return 0.5 * (k_out + np.swapaxes(k_out, -1, -2))

    r_rr = (rc_t[:, None] * rc_t[None, :]) * (4.0 * math.pi * dr)
    if bk.use_torch:
        exp_part = torch.exp(-p11[:, None, None] * xc1_sq[None, :, :] - p22[:, None, None] * xc2_sq[None, :, :] + torch.abs(z))
        return r_rr[None, :, :] * c_pref[:, None, None] * ang * exp_part
    exp_part = np.exp(-p11[:, None, None] * xc1_sq[None, :, :] - p22[:, None, None] * xc2_sq[None, :, :] + np.abs(z))
    return r_rr[None, :, :] * c_pref[:, None, None] * ang * exp_part


def _exchange_param_lists(
    s7_rows: List[Tuple[Tuple[Any, ...], np.ndarray]],
    b0: float,
    r1_eq: float,
    ws: np.ndarray,
    ww: np.ndarray,
    wrh: np.ndarray,
    wpi: np.ndarray,
    t_sq: np.ndarray,
    g_sig_4pi: float,
    g_om_4pi: float,
    g_rho_4pi: float,
    f_pi_4pi: float,
    f_rho_pauli_4pi: float,
    hbar_c: float,
) -> Dict[str, Any]:
    """Expand 24-pt Schwinger OBEP quadrature x 14 S_7 exchange rows into batched kernel arrays."""
    a_core = (b0 / r1_eq) ** 2
    q11_s, q22_s, q12_s, amp_s = [], [], [], []
    q11_u, q22_u, q12_u, amp_u = [], [], [], []
    c0_list, gam0_list, c1_list = [], [], []
    for i, t2_i in enumerate(t_sq):
        a1 = float(t2_i * b0 * b0)
        c1 = hbar_c * (-g_sig_4pi * float(ws[i]) + g_om_4pi * float(ww[i]))
        ct = hbar_c * (g_rho_4pi * float(wrh[i]))
        cst = hbar_c * ((2.0 / 3.0) * f_rho_pauli_4pi * float(wrh[i]) + (1.0 / 3.0) * f_pi_4pi * float(wpi[i]))
        cv = np.array([c1, 0.0, ct, cst])
        gam0_list.append(a1 / (1.0 + (17.0 / 12.0) * a1))
        c0_list.append((1.0 + (17.0 / 12.0) * a1) ** (-1.5))
        c1_list.append(c1)
        for idx_t, (a_term, sign_term) in enumerate(((a1, +1.0), (a1 + a_core, -1.0))):
            beta = a_term / (1.0 + 2.0 * a_term)
            pref_a = (1.0 + 2.0 * a_term) ** (-1.5)
            for (kt, sa, sb, sab, dp, dk), w4_v in s7_rows:
                if kt == 0:
                    continue
                amp = sign_term * float(np.dot(w4_v, cv))
                if abs(amp) < 1.0e-13:
                    continue
                q11 = sa + (0.125 + 0.25 * beta) * dp * dp
                q22 = sb + (0.125 + 0.25 * beta) * dk * dk
                q12 = 0.5 * sab + (0.125 - 0.25 * beta) * dp * dk
                q11_s.append(q11)
                q22_s.append(q22)
                q12_s.append(q12)
                amp_s.append(amp * pref_a)
                if idx_t == 0:
                    q11_u.append(q11)
                    q22_u.append(q22)
                    q12_u.append(q12)
                    amp_u.append(amp * pref_a)
    return {
        "c0": np.array(c0_list),
        "gam0": np.array(gam0_list),
        "c1": np.array(c1_list),
        "q11_scr": np.array(q11_s),
        "q22_scr": np.array(q22_s),
        "q12_scr": np.array(q12_s),
        "amp_scr": np.array(amp_s),
        "q11_uns": np.array(q11_u),
        "q22_uns": np.array(q22_u),
        "q12_uns": np.array(q12_u),
        "amp_uns": np.array(amp_u),
    }


def _build_exchange_matrix(
    bk: _ComputeBackend,
    rc_t: Any,
    dr: float,
    b0: float,
    q11_np: np.ndarray,
    q22_np: np.ndarray,
    q12_np: np.ndarray,
    amp_np: np.ndarray,
    ell: int,
) -> Any:
    m_cut = int(rc_t.shape[0])
    v_ex = bk.zeros_f64((m_cut, m_cut))
    q11_all = bk.tensor_f64(q11_np)
    q22_all = bk.tensor_f64(q22_np)
    q12_all = bk.tensor_f64(q12_np)
    amp_all = bk.tensor_f64(amp_np)
    batch = 128 if bk.use_torch else 64
    for s0 in range(0, len(amp_np), batch):
        s1 = min(len(amp_np), s0 + batch)
        k_b = _deconvolved_rgm_kernel_batch(
            bk, rc_t, dr, b0, q11_all[s0:s1], q22_all[s0:s1], q12_all[s0:s1], ell, use_cell_erf=True
        )
        if bk.use_torch:
            v_ex = v_ex + torch.einsum("b,bij->ij", amp_all[s0:s1], k_b)
        else:
            v_ex = v_ex + np.einsum("b,bij->ij", amp_all[s0:s1], k_b)
    return v_ex


def _build_norm_and_tex(
    bk: _ComputeBackend,
    rc_t: Any,
    dr: float,
    b0: float,
    hw: float,
    ell: int,
) -> Tuple[Any, Any]:
    m_cut = int(rc_t.shape[0])
    q_k = np.array([(3.0 / 7.0, 3.0 / 7.0, (12.0 - 7.0 * k) / 28.0) for k in (1, 2, 3)], dtype=float)
    wk_k = bk.tensor_f64(np.array([-3.0, 3.0, -1.0], dtype=float))
    eps_d = 1.0e-6
    q11_t = bk.tensor_f64(q_k[:, 0])
    q22_t = bk.tensor_f64(q_k[:, 1])
    q12_t = bk.tensor_f64(q_k[:, 2])
    k_n = _deconvolved_rgm_kernel_batch(bk, rc_t, dr, b0, q11_t, q22_t, q12_t, ell)
    k_p = _deconvolved_rgm_kernel_batch(bk, rc_t, dr, b0, (1.0 + eps_d) * q11_t, (1.0 + eps_d) * q22_t, (1.0 + eps_d) * q12_t, ell)
    k_m = _deconvolved_rgm_kernel_batch(bk, rc_t, dr, b0, (1.0 - eps_d) * q11_t, (1.0 - eps_d) * q22_t, (1.0 - eps_d) * q12_t, ell)
    dk = (((1.0 + eps_d) ** 1.5) * k_p - ((1.0 - eps_d) ** 1.5) * k_m) / (2.0 * eps_d)
    if bk.use_torch:
        n_c = bk.eye_f64(m_cut) + torch.einsum("b,bij->ij", wk_k, k_n)
        t_c = 0.5 * hw * torch.einsum("b,bij->ij", wk_k, dk)
    else:
        n_c = bk.eye_f64(m_cut) + np.einsum("b,bij->ij", wk_k, k_n)
        t_c = 0.5 * hw * np.einsum("b,bij->ij", wk_k, dk)
    return 0.5 * (n_c + n_c.T), 0.5 * (t_c + t_c.T)


# =============================================================================
# 4. 6D FUJITA-MIYAZAWA 2PI-3NF SPHERICAL GAUSS-LEGENDRE QUADRATURE
# =============================================================================
def _eval_30triad_fm6d_potential(
    bk: _ComputeBackend,
    r_arr: np.ndarray,
    b0: float,
    r1_eq: float,
    mu_pi: float,
    u0_fm: float,
    nq: int,
) -> Tuple[np.ndarray, float, float]:
    """Compute exact 30-triad (18 alpha-alpha-h + 12 h-h-alpha, 90 cyclic vertices)
    6D spherical Gauss-Legendre integral of the regularized Fujita-Miyazawa 2pi-3NF
    central operator on `b0`, plus exact 6D joint Gaussian norm check and int rho_5 d^3r."""
    xr, wr = np.polynomial.legendre.leggauss(nq)
    rmax_q = 5.5 * b0
    rq = 0.5 * rmax_q * (xr + 1.0)
    wrq = 0.5 * rmax_q * wr
    uq, wuq = xr, wr
    pq = 0.5 * math.pi * (xr + 1.0)
    wpq = math.pi * wr  # 2 * 0.5 * pi * wr covering phi in [0, 2*pi]

    c_inv = 2.0 / (3.0 * b0 * b0)
    norm6 = (((2.0 * math.pi * b0 * b0) ** 3) * (0.75**1.5)) ** (-1.0)
    fc = 1.0 - np.exp(-((rq / r1_eq) ** 2))
    xpi = np.maximum(mu_pi * rq, 1.0e-12)
    y0q = np.exp(-xpi) / xpi * fc
    y2q = (1.0 + 3.0 / xpi + 3.0 / (xpi * xpi)) * np.exp(-xpi) / xpi * fc
    su = np.sqrt(np.maximum(1.0 - uq * uq, 0.0))

    rq_t = bk.tensor_f64(rq)
    wrq_t = bk.tensor_f64(wrq)
    uq_t = bk.tensor_f64(uq)
    wuq_t = bk.tensor_f64(wuq)
    y0_t = bk.tensor_f64(y0q)
    y2_t = bk.tensor_f64(y2q)
    su_t = bk.tensor_f64(su)
    cp_t = bk.tensor_f64(np.cos(pq))
    wp_t = bk.tensor_f64(wpq)

    # 6D Gaussian normalization over (r1, r2, cos_12)
    rr1, rr2, uu12 = rq_t[:, None, None], rq_t[None, :, None], uq_t[None, None, :]
    w3 = (8.0 * math.pi**2) * (rr1 * rr1 * wrq_t[:, None, None]) * (rr2 * rr2 * wrq_t[None, :, None]) * wuq_t[None, None, :]
    if bk.use_torch:
        norm6_chk = float(torch.sum(w3 * norm6 * torch.exp(-c_inv * (rr1 * rr1 + rr2 * rr2 - rr1 * rr2 * uu12))).item())
    else:
        norm6_chk = float(np.sum(w3 * norm6 * np.exp(-c_inv * (rr1 * rr1 + rr2 * rr2 - rr1 * rr2 * uu12))))

    # Accumulate 5D contracted tensor over azimuth phi -> (r1, r2, u1, u2) -> reshape (nq^2, nq^2)
    a0 = bk.zeros_f64((nq, nq, nq, nq))
    c_r12 = c_inv * (rq_t[:, None] * rq_t[None, :])
    y0_mat = y0_t[:, None] * y0_t[None, :]
    y2_mat = y2_t[:, None] * y2_t[None, :]
    for ip in range(nq):
        c12 = uq_t[:, None] * uq_t[None, :] + (su_t[:, None] * su_t[None, :]) * cp_t[ip]
        if bk.use_torch:
            e12 = torch.exp(c_r12[:, :, None, None] * c12[None, None, :, :])
        else:
            e12 = np.exp(c_r12[:, :, None, None] * c12[None, None, :, :])
        op = u0_fm * 0.25 * (
            (3.0 * (c12[None, None, :, :] ** 2) - 1.0) * y2_mat[:, :, None, None] + y0_mat[:, :, None, None]
        )
        a0 = a0 + (2.0 * math.pi * wp_t[ip]) * e12 * op

    if bk.use_torch:
        base_r = norm6 * (rq_t[:, None] ** 2 * wrq_t[:, None]) * (rq_t[None, :] ** 2 * wrq_t[None, :]) * torch.exp(-c_inv * (rq_t[:, None] ** 2 + rq_t[None, :] ** 2))
        w4 = base_r[:, :, None, None] * (wuq_t[:, None] * wuq_t[None, :])[None, None, :, :] * a0
        m_mat = w4.permute(0, 2, 1, 3).reshape(nq * nq, nq * nq)
        s_vec = (rq_t[:, None] * uq_t[None, :]).reshape(-1)
        r_t = bk.tensor_f64(r_arr)
        e_base = torch.exp(-c_inv * r_t * r_t)
        outer_rs = c_inv * torch.outer(r_t, s_vec)
        v1 = torch.exp(outer_rs)
        v1m = torch.exp(-outer_rs)
        v2 = torch.exp(2.0 * outer_rs)
        t30 = torch.sum((v1 @ m_mat) * v1, dim=1)
        t60 = torch.sum((v2 @ m_mat) * v1m, dim=1)
        v_fm = bk.to_numpy(e_base * (30.0 * t30 + 60.0 * t60))
    else:
        base_r = norm6 * (rq_t[:, None] ** 2 * wrq_t[:, None]) * (rq_t[None, :] ** 2 * wrq_t[None, :]) * np.exp(-c_inv * (rq_t[:, None] ** 2 + rq_t[None, :] ** 2))
        w4 = base_r[:, :, None, None] * (wuq_t[:, None] * wuq_t[None, :])[None, None, :, :] * a0
        m_mat = w4.transpose(0, 2, 1, 3).reshape(nq * nq, nq * nq)
        s_vec = (rq_t[:, None] * uq_t[None, :]).reshape(-1)
        e_base = np.exp(-c_inv * r_arr * r_arr)
        outer_rs = c_inv * np.outer(r_arr, s_vec)
        v1 = np.exp(outer_rs)
        v1m = np.exp(-outer_rs)
        v2 = np.exp(2.0 * outer_rs)
        t30 = np.sum((v1 @ m_mat) * v1, axis=1)
        t60 = np.sum((v2 @ m_mat) * v1m, axis=1)
        v_fm = e_base * (30.0 * t30 + 60.0 * t60)

    dr_r = float(r_arr[1] - r_arr[0])
    rho5_norm = 5.0 * ((3.0 * math.pi * b0 * b0) ** (-1.5)) * np.exp(-(r_arr * r_arr) / (3.0 * b0 * b0))
    rho5_int = float(np.sum(4.0 * math.pi * r_arr * r_arr * rho5_norm) * dr_r)
    return v_fm, norm6_chk, rho5_int


# =============================================================================
# 5. IRK4 PRIMORDIAL BBN NETWORK
# =============================================================================
def _irk4_step_system(
    rhs_jac: Callable[[float, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    y0: np.ndarray,
    t0: float,
    t1: float,
    n_steps: int,
) -> np.ndarray:
    h = (t1 - t0) / float(n_steps)
    rt3 = math.sqrt(3.0)
    c1, c2 = 0.5 - rt3 / 6.0, 0.5 + rt3 / 6.0
    a11, a12 = 0.25, 0.25 - rt3 / 6.0
    a21, a22 = 0.25 + rt3 / 6.0, 0.25
    d = len(y0)
    eye_2d = np.eye(2 * d, dtype=float)
    y = y0.copy()
    for step in range(n_steps):
        t = t0 + step * h
        t_a, t_b = t + c1 * h, t + c2 * h
        k = np.zeros(2 * d, dtype=float)
        for _ in range(10):
            ka, kb = k[:d], k[d:]
            ya, yb = y + h * (a11 * ka + a12 * kb), y + h * (a21 * ka + a22 * kb)
            fa, ja = rhs_jac(t_a, ya)
            fb, jb = rhs_jac(t_b, yb)
            res = k - np.concatenate([fa, fb])
            if np.max(np.abs(res)) < 1.0e-13:
                break
            big_j = eye_2d.copy()
            big_j[:d, :d] -= h * a11 * ja
            big_j[:d, d:] -= h * a12 * ja
            big_j[d:, :d] -= h * a21 * jb
            big_j[d:, d:] -= h * a22 * jb
            k -= np.linalg.solve(big_j, res)
        y = y + 0.5 * h * (k[:d] + k[d:])
    return y


def _solve_bbn_with_curve(
    e_kevs: np.ndarray,
    s_curve: np.ndarray,
    n_burn_grid: Tuple[int, int, int],
) -> Dict[str, Any]:
    imp = BENCHMARKS
    q_np_me = imp["Q_NP_MEV"] / imp["M_E_MEV"]
    m_e = imp["M_E_MEV"]
    tau_n = imp["TAU_N_SEC"]
    hbar_c = imp["HBAR_C_MEV_FM"]
    alpha_em = 1.0 / imp["ALPHA_EM_INV"]
    mu_be = (imp["M_ALPHA_AMU"] * imp["M_HE3_AMU"] / (imp["M_ALPHA_AMU"] + imp["M_HE3_AMU"])) * imp["M_U_MEV"]

    xi_wk, wi_wk = np.polynomial.legendre.leggauss(32)
    u_wk = 0.5 * (xi_wk + 1.0)
    lam_w0 = 1.0 / (1.6361 * tau_n)
    h1_bbn = 0.6773 * (m_e * m_e)

    def _weak_rates(x: float) -> Tuple[float, float]:
        s_step = 0.5 * (1.0 + math.tanh((x - 1.8) / 0.85))
        x_nu = x * (1.0 + 0.40102 * s_step)
        scale = 4.0 / max(x, 0.25)
        jac = scale / ((1.0 - u_wk + 1.0e-15) ** 2)
        eps1 = q_np_me + scale * u_wk / (1.0 - u_wk + 1.0e-15)
        pe1 = np.sqrt(eps1 * eps1 - 1.0)
        en1 = eps1 - q_np_me
        r1 = np.dot(wi_wk, 0.5 * jac * eps1 * pe1 * (en1**2) / ((1.0 + np.exp(np.minimum(en1 * x_nu, 500.0))) * (1.0 + np.exp(np.minimum(-eps1 * x, 500.0)))))
        eps2 = 1.0 + scale * u_wk / (1.0 - u_wk + 1.0e-15)
        pe2 = np.sqrt(np.maximum(eps2 * eps2 - 1.0, 0.0))
        en2 = eps2 + q_np_me
        r2 = np.dot(wi_wk, 0.5 * jac * eps2 * pe2 * (en2**2) / ((1.0 + np.exp(np.minimum(eps2 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en2 * x_nu, 500.0)))))
        eps3 = 1.0 + 0.5 * (q_np_me - 1.0) * (xi_wk + 1.0)
        pe3 = np.sqrt(np.maximum(eps3 * eps3 - 1.0, 0.0))
        en3 = q_np_me - eps3
        r3 = np.dot(wi_wk, 0.5 * (q_np_me - 1.0) * eps3 * pe3 * (en3**2) / ((1.0 + np.exp(np.minimum(-eps3 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en3 * x_nu, 500.0)))))
        rp1 = np.dot(wi_wk, 0.5 * jac * eps1 * pe1 * (en1**2) / ((1.0 + np.exp(np.minimum(eps1 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en1 * x_nu, 500.0)))))
        rp2 = np.dot(wi_wk, 0.5 * jac * eps2 * pe2 * (en2**2) / ((1.0 + np.exp(np.minimum(en2 * x_nu, 500.0))) * (1.0 + np.exp(np.minimum(-eps2 * x, 500.0)))))
        return lam_w0 * float(r1 + r2 + r3), lam_w0 * float(rp1 + rp2)

    def _solve_yp(n_steps: int) -> float:
        def _rj(x_v: float, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            lnp, lpn = _weak_rates(x_v)
            s_step = 0.5 * (1.0 + math.tanh((x_v - 1.8) / 0.85))
            dt_dx = x_v / (h1_bbn * (1.0 - 0.441 * s_step))
            a_v = dt_dx * (lnp + lpn)
            b_v = dt_dx * lpn
            return np.array([-a_v * float(y[0]) + b_v]), np.array([[-a_v]])

        yf = _irk4_step_system(_rj, np.array([1.0 / (1.0 + math.exp(q_np_me * 0.15))]), 0.15, 7.22, n_steps)
        return float(2.0 * float(yf[0]))

    yp = _solve_yp(200)
    ug_gam, wg_gam = np.polynomial.legendre.leggauss(32)
    e_gam_kev = 10.0 + 0.5 * (ug_gam + 1.0) * (800.0 - 10.0)
    w_gam_kev = 0.5 * wg_gam * (800.0 - 10.0)
    b_gamow_be = 2.0 * math.pi * 4.0 * alpha_em * math.sqrt(mu_be / 2.0) * math.sqrt(1000.0)
    s_sf_grid = imp["S34_0_EXP_KEVB"] * np.exp(-imp["S34_SF_SLOPE_INV_KEV"] * e_gam_kev)
    cs_s = CubicSpline(e_kevs, s_curve, extrapolate=True)
    s_mod_grid = np.maximum(cs_s(e_gam_kev), 0.0)

    def _ratio(t9: float) -> float:
        kt_kev = 86.17333262 * t9
        kern = w_gam_kev * np.exp(-(e_gam_kev / max(kt_kev, 1.0e-3)) - b_gamow_be / np.sqrt(e_gam_kev))
        return float(np.sum(kern * s_mod_grid)) / max(float(np.sum(kern * s_sf_grid)), 1.0e-300)

    def _burn(n_steps: int) -> Tuple[float, float, float]:
        s0, s1 = math.log(1.25), math.log(12.5)
        ya = 0.25 * yp / (1.0 - yp)

        def _rj(s_v: float, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            u = math.exp(s_v)
            t9 = 1.0 / u
            t13 = t9 ** (1.0 / 3.0)
            c34_fac = _ratio(t9)
            cdd = u * 4.82e6 * (t9**0.5) * math.exp(-4.258 / t13)
            c3d = u * 1.62e8 * (t9**0.5) * math.exp(-6.30 / t13)
            c34 = u * 7.20e2 * c34_fac * (t9**0.5) * math.exp(-12.826 / t13)
            c7d = u * 4.60e6 * (t9**0.5) * math.exp(-5.80 / t13)
            y0, y1, y2 = float(y[0]), float(y[1]), float(y[2])
            f = np.array([-cdd * y0 * y0, 0.5 * cdd * y0 * y0 - c3d * y1 * y0, c34 * y1 * ya - c7d * y2 * y0], dtype=float)
            jac = np.array([[-2.0 * cdd * y0, 0.0, 0.0], [cdd * y0 - c3d * y1, -c3d * y0, 0.0], [-c7d * y2, c34 * ya, -c7d * y0]], dtype=float)
            return f, jac

        yf = _irk4_step_system(_rj, np.array([3.2e-3, 1.0e-5, 1.0e-11]), s0, s1, n_steps)
        return float(yf[0]), float(yf[1]), float(yf[2])

    y_list = [_burn(n) for n in n_burn_grid]
    p_irk4 = math.log2(abs(y_list[0][2] - y_list[1][2]) / max(abs(y_list[1][2] - y_list[2][2]), 1.0e-22))
    return {
        "yp": float(yp),
        "d_over_h": float(y_list[-1][0]),
        "he3_over_h": float(y_list[-1][1]),
        "li7_over_h": float(y_list[-1][2]),
        "p_irk4": float(p_irk4),
        "fine_drift_li7": float(abs(y_list[2][2] - y_list[1][2]) / max(y_list[2][2], 1.0e-22)),
    }


# =============================================================================
# 6. MAIN F-09 PIPELINE (BLOCKS A, B, C)
# =============================================================================
def run_f09_pipeline(smoke: bool, out_dir: Path) -> Dict[str, Any]:
    t_all0 = time.perf_counter()
    bk = _ComputeBackend(force_cpu=smoke and (not _HAS_TORCH))
    imp = BENCHMARKS
    hbar_c = imp["HBAR_C_MEV_FM"]
    f_pi, e_s, g_a, m_pi, m_sigma, delta_m_n = (
        imp["F_PI_MEV"],
        imp["E_S_HLS"],
        imp["G_A_AXIAL"],
        imp["M_PI_MEV"],
        imp["M_SIGMA_ROY_MEV"],
        imp["DELTA_MN_MEV"],
    )
    m_n, m_u = imp["M_N_MEV"], imp["M_U_MEV"]
    m_alpha, m_he3, m_t = imp["M_ALPHA_AMU"] * m_u, imp["M_HE3_AMU"] * m_u, imp["M_TRITON_AMU"] * m_u
    mu_be = (m_alpha * m_he3) / (m_alpha + m_he3)
    mu_li = (m_alpha * m_t) / (m_alpha + m_t)
    kin_be = (hbar_c**2) / (2.0 * mu_be)
    kin_li = (hbar_c**2) / (2.0 * mu_li)
    alpha_em = 1.0 / imp["ALPHA_EM_INV"]
    z_eff_be = 2.0 * (m_he3 / (m_alpha + m_he3)) - 2.0 * (m_alpha / (m_alpha + m_he3))
    z_eff_li = 2.0 * (m_t / (m_alpha + m_t)) - 1.0 * (m_alpha / (m_alpha + m_t))

    m_omega = math.sqrt(2.0) * e_s * f_pi
    m_rho = m_omega
    lam_6 = 3.0 / (2.0 * math.sqrt(2.0) * f_pi)
    g_omega_b = m_omega * lam_6
    g_rho_n = 0.5 * e_s
    g_sigma_b = g_omega_b * math.sqrt(imp["BONN_GS_OVER_GW_SQ"])
    kappa_rho = imp["MU_P_ANOM"] - imp["MU_N_ANOM"]
    mu_w, mu_s, mu_pi, mu_rho = m_omega / hbar_c, m_sigma / hbar_c, m_pi / hbar_c, m_rho / hbar_c
    g_om_4pi = (g_omega_b**2) / (4.0 * math.pi)
    g_sig_4pi = (g_sigma_b**2) / (4.0 * math.pi)
    g_rho_4pi = (g_rho_n**2) / (4.0 * math.pi)
    f_pi_4pi = ((g_a * m_pi / (2.0 * f_pi)) ** 2) / (4.0 * math.pi)
    f_rho_pauli_4pi = ((g_rho_n * kappa_rho * m_rho / (2.0 * m_n)) ** 2) / (4.0 * math.pi)
    f_rho_obep_4pi = ((g_rho_n * (1.0 + kappa_rho) * m_rho / (2.0 * m_n)) ** 2) / (4.0 * math.pi)

    q_grid = np.linspace(1.0e-4, 12.0, 1200)
    dq = float(q_grid[1] - q_grid[0])
    r1_eq, _, _ = _solve_derrick_skyrme(1, q_grid)
    _, r3_top, f3_q = _solve_derrick_skyrme(3, q_grid)
    _, r4_top, f4_q = _solve_derrick_skyrme(4, q_grid)

    prop_n_dir = (4.0 * math.pi * hbar_c) * (-g_sig_4pi / (q_grid**2 + mu_s**2) + g_om_4pi / (q_grid**2 + mu_w**2))
    prop_n_raw = (g_omega_b**2) / (q_grid**2 + mu_w**2) - (g_sigma_b**2) / (q_grid**2 + mu_s**2)
    prop_so = (g_omega_b**2) / (q_grid**2 + mu_w**2) + (g_sigma_b**2) / (q_grid**2 + mu_s**2)
    prop_fm = (4.0 * mu_pi * mu_pi) / (q_grid * q_grid + 4.0 * mu_pi * mu_pi)
    w0_fm_pair = 4.5 * (g_a**4) * (hbar_c**5) / (4.0 * math.pi * (f_pi**4) * delta_m_n)
    c_fm_2cl = 0.5 * (4.0 / 7.0) * (3.0 / 4.0) * (3.0 * w0_fm_pair)
    u0_fm = (f_pi_4pi**2) * (m_pi**2) / delta_m_n
    v_tilde_step = (4.0 * math.pi / 3.0) * hbar_c * (
        f_pi_4pi * _step_tensor_fourier(q_grid, mu_pi, r1_eq) / (mu_pi * mu_pi)
        - f_rho_obep_4pi * _step_tensor_fourier(q_grid, mu_rho, r1_eq) / (mu_rho * mu_rho)
    )

    xi_s, wi_s = np.polynomial.legendre.leggauss(24)
    u_s = 0.5 * (-3.5 + 4.8) + 0.5 * (4.8 - (-3.5)) * xi_s
    wu_s = 0.5 * (4.8 - (-3.5)) * wi_s
    t_s = np.exp(u_s)
    t_sq = t_s * t_s

    def _w_schw(mu_val: float) -> np.ndarray:
        return (2.0 / math.sqrt(math.pi)) * wu_s * t_s * np.exp(-(mu_val**2) / (4.0 * t_sq))

    ws, ww, wrh, wpi = _w_schw(mu_s), _w_schw(mu_w), _w_schw(mu_rho), _w_schw(mu_pi)

    rgm_grids = (179, 269, 359) if smoke else (539, 809, 1079)
    gcm_grids = (24, 30, 36) if smoke else (28, 40, 52)
    nq_grids = (12, 16, 20) if smoke else (24, 36, 48)
    bbn_grids = (800, 1600, 3200) if smoke else (1000, 2000, 4000)
    r_max = 36.0

    # -------------------------------------------------------------------------
    # BLOCK A: S_7 (5040) SLATER TABLE, PAULI EIGENVALUES, & GCM <-> RGM
    # -------------------------------------------------------------------------
    t_a0 = time.perf_counter()
    s7 = _build_s7_slater_exchange_table()
    r3_hv = math.sqrt(r3_top**2 + 3.0 / (mu_w**2))
    r4_hv = math.sqrt(r4_top**2 + 3.0 / (mu_w**2))
    b4_hv = math.sqrt(8.0 / 9.0) * r4_hv
    b0_hv = math.sqrt((4.0 * b4_hv**2 + 3.0 * r3_hv**2) / 7.0)
    hw_hv = (hbar_c**2) / (m_n * b0_hv * b0_hv)
    ex_hv = _exchange_param_lists(
        s7["s7_rows"], b0_hv, r1_eq, ws, ww, wrh, wpi, t_sq, g_sig_4pi, g_om_4pi, g_rho_4pi, f_pi_4pi, f_rho_pauli_4pi, hbar_c
    )

    ng_a = rgm_grids[-1]
    dr_a = r_max / float(ng_a + 1)
    r_a = np.linspace(dr_a, r_max - dr_a, ng_a)
    m_cut_a = int(np.sum(r_a <= 14.0 + 1.0e-9))
    rc_a = r_a[:m_cut_a]
    rc_at = bk.tensor_f64(rc_a)
    n0_c, _ = _build_norm_and_tex(bk, rc_at, dr_a, b0_hv, hw_hv, 0)
    n1_c, t1_c = _build_norm_and_tex(bk, rc_at, dr_a, b0_hv, hw_hv, 1)
    ev_n0 = np.sort(bk.to_numpy(bk.eigh(n0_c)[0]))
    ev_n1, u_n1 = bk.eigh(n1_c)
    ev_n1_np = np.sort(bk.to_numpy(ev_n1))
    min_dist_mu3 = float(np.min(np.abs(ev_n1_np - 343.0 / 288.0)))
    min_dist_mu4 = float(np.min(np.abs(ev_n0 - 343.0 / 576.0)))

    v_ex_a = _build_exchange_matrix(
        bk, rc_at, dr_a, b0_hv, ex_hv["q11_scr"], ex_hv["q22_scr"], ex_hv["q12_scr"], ex_hv["amp_scr"], 1
    )
    v_dir_0s_a = np.sum(
        12.0 * ex_hv["c1"][:, None] * ex_hv["c0"][:, None] * np.exp(-ex_hv["gam0"][:, None] * ((r_a[None, :] / b0_hv) ** 2)),
        axis=0,
    )
    t0_a = np.diag(2.0 * kin_be / (dr_a * dr_a) + 2.0 * kin_be / (r_a * r_a)) + np.diag(
        -kin_be / (dr_a * dr_a) * np.ones(ng_a - 1), 1
    ) + np.diag(-kin_be / (dr_a * dr_a) * np.ones(ng_a - 1), -1)
    h_raw_a = t0_a + np.diag(v_dir_0s_a)
    h_raw_a[:m_cut_a, :m_cut_a] += bk.to_numpy(t1_c) + bk.to_numpy(v_ex_a)

    n1_full = np.eye(ng_a)
    n1_full[:m_cut_a, :m_cut_a] = bk.to_numpy(n1_c)
    ev_nf, u_nf = np.linalg.eigh(n1_full)
    kf_a = ev_nf > 0.05
    uk_a = u_nf[:, kf_a]
    n_inv_a = uk_a @ np.diag(1.0 / np.sqrt(ev_nf[kf_a])) @ uk_a.T
    p_ph_a = uk_a @ uk_a.T
    h_raw_ph_a = p_ph_a @ h_raw_a @ p_ph_a
    e_rgm_0s = float(np.linalg.eigvalsh(n_inv_a @ h_raw_ph_a @ n_inv_a + 5000.0 * (np.eye(ng_a) - p_ph_a))[0])

    # Analytical GCM comparison across gcm_grids (solving the identical Lambda_P-projected Hamiltonian)
    g_pac = 6.0 / 7.0
    q_k = np.array([(3.0 / 7.0, 3.0 / 7.0, (12.0 - 7.0 * k) / 28.0) for k in (1, 2, 3)], dtype=float)
    wk_k = np.array([-3.0, 3.0, -1.0], dtype=float)
    eps_d = 1.0e-6
    qa1_t = bk.tensor_f64(ex_hv["q11_scr"])
    qa2_t = bk.tensor_f64(ex_hv["q22_scr"])
    qa12_t = bk.tensor_f64(ex_hv["q12_scr"])
    ampa_t = bk.tensor_f64(ex_hv["amp_scr"])
    gcm_scan: Dict[int, Dict[str, float]] = {}
    for n_s in gcm_grids:
        s_pts = np.geomspace(0.45, 22.0, n_s)
        z_rs = 2.0 * g_pac * (s_pts[:, None] * r_a[None, :]) / (b0_hv * b0_hv)
        p_full = (
            math.sqrt(dr_a)
            * r_a[None, :]
            * ((2.0 * g_pac / (math.pi * b0_hv * b0_hv)) ** 0.75)
            * math.sqrt(4.0 * math.pi)
            * bk.to_numpy(bk.spherical_il_scaled(bk.tensor_f64(z_rs), 1))
            * np.exp(-g_pac * (s_pts[:, None] ** 2 + r_a[None, :] ** 2 - 2.0 * s_pts[:, None] * r_a[None, :]) / (b0_hv * b0_hv))
        )
        p_core = p_full[:, :m_cut_a]
        z_ss = g_pac * (s_pts[:, None] * s_pts[None, :]) / (b0_hv * b0_hv)
        n_dir_an = bk.to_numpy(bk.spherical_il_scaled(bk.tensor_f64(z_ss), 1)) * np.exp(
            -0.5 * g_pac * ((s_pts[:, None] - s_pts[None, :]) ** 2) / (b0_hv * b0_hv)
        )
        k_n_gcm = np.zeros_like(n_dir_an)
        for ib in range(3):
            zv = 2.0 * q_k[ib, 2] * (s_pts[:, None] * s_pts[None, :]) / (b0_hv * b0_hv)
            ang = bk.to_numpy(bk.spherical_il_scaled(bk.tensor_f64(zv), 1))
            k_n_gcm += wk_k[ib] * ang * np.exp(
                (-q_k[ib, 0] * s_pts[:, None] ** 2 - q_k[ib, 1] * s_pts[None, :] ** 2) / (b0_hv * b0_hv) + np.abs(zv)
            )
        n_gcm_an = n_dir_an + k_n_gcm
        max_n_diff = float(np.max(np.abs(n_gcm_an - p_full @ n1_full @ p_full.T)))

        # Analytical V_ex_gcm on GPU/CPU
        s_t = bk.tensor_f64(s_pts)
        z_vex = 2.0 * qa12_t[:, None, None] * (s_t[:, None] * s_t[None, :])[None, :, :] / (b0_hv * b0_hv)
        k_ex_g = bk.spherical_il_scaled(z_vex, 1)
        if bk.use_torch:
            v_ex_gcm = bk.to_numpy(
                torch.einsum(
                    "b,bij->ij",
                    ampa_t,
                    k_ex_g * torch.exp(-(qa1_t[:, None, None] * (s_t[:, None] ** 2)[None, :, :] + qa2_t[:, None, None] * (s_t[None, :] ** 2)[None, :, :]) / (b0_hv * b0_hv) + torch.abs(z_vex)),
                )
            )
        else:
            v_ex_gcm = np.einsum(
                "b,bij->ij",
                ampa_t,
                k_ex_g * np.exp(-(qa1_t[:, None, None] * (s_t[:, None] ** 2)[None, :, :] + qa2_t[:, None, None] * (s_t[None, :] ** 2)[None, :, :]) / (b0_hv * b0_hv) + np.abs(z_vex)),
            )
        max_v_diff = float(np.max(np.abs(v_ex_gcm - p_core @ bk.to_numpy(v_ex_a) @ p_core.T)))

        h_gcm_proj = p_full @ h_raw_ph_a @ p_full.T
        evg, ug = np.linalg.eigh(n_gcm_an)
        kg = evg > 1.0e-8
        ug_k = ug[:, kg]
        ng_inv = ug_k @ np.diag(1.0 / np.sqrt(evg[kg])) @ ug_k.T
        e_gcm_0s = float(np.linalg.eigvalsh(ng_inv @ h_gcm_proj @ ng_inv)[0])
        gcm_scan[n_s] = {
            "n_kept": int(np.sum(kg)),
            "max_n_op_diff": max_n_diff,
            "max_v_ex_op_diff": max_v_diff,
            "e_gcm_mev": e_gcm_0s,
            "diff_vs_rgm_mev": abs(e_gcm_0s - e_rgm_0s),
        }

    fine_gcm = gcm_scan[gcm_grids[-1]]
    block_a = {
        "n_s7_perms": s7["n_s7_perms"],
        "wk_norm": [float(x) for x in s7["wk_norm"]],
        "n_s7_rows": len(s7["s7_rows"]),
        "min_det_w": float(s7["min_det_w"]),
        "mu_l0_zero1": float(ev_n0[0]),
        "mu_l0_zero2": float(ev_n0[1]),
        "mu_l1_zero": float(ev_n1_np[0]),
        "min_dist_mu3_343_288": min_dist_mu3,
        "min_dist_mu4_343_576": min_dist_mu4,
        "mu3_over_mu4_exact": 2.0,
        "e_rgm_central_0s_mev": e_rgm_0s,
        "gcm_scan": {str(k): v for k, v in gcm_scan.items()},
        "fine_gcm_diff_mev": float(fine_gcm["diff_vs_rgm_mev"]),
        "elapsed_a_sec": round(time.perf_counter() - t_a0, 2),
    }
    print(f"[F-09] Block A done in {block_a['elapsed_a_sec']}s: diff_GCM_RGM={fine_gcm['diff_vs_rgm_mev']:.5f} MeV", flush=True)

    # -------------------------------------------------------------------------
    # HELPER TO SOLVE 5-CHANNEL BOUND STATE ON ANY RADIAL GRID & MODEL CONFIG
    # -------------------------------------------------------------------------
    def _build_grid_potentials(vmd_fac: float, use_skyrme: bool, ng: int) -> Dict[str, Any]:
        r3_v = math.sqrt(r3_top**2 + vmd_fac / (mu_w**2))
        r4_v = math.sqrt(r4_top**2 + vmd_fac / (mu_w**2))
        b4_v = math.sqrt(8.0 / 9.0) * r4_v
        b0 = math.sqrt((4.0 * b4_v**2 + 3.0 * r3_v**2) / 7.0)
        hw = (hbar_c**2) / (m_n * b0 * b0)
        hw4_door = (9.0 / 8.0) * (hbar_c**2) / (m_n * (r4_v**2))
        f_vert = (1.0 / (1.0 + q_grid**2 / (2.0 * mu_w**2))) if vmd_fac > 0 else np.ones_like(q_grid)
        f4_e, f3_e = f4_q * f_vert, f3_q * f_vert

        r_al = np.linspace(0.02, 8.0, 400)
        dra = float(r_al[1] - r_al[0])
        qra = np.outer(r_al, q_grid)
        v_so_a = -0.5 * (hbar_c / m_n) ** 2 * (
            -(3.0 / 16.0) * (hbar_c / (2.0 * math.pi**2)) * ((_j1_np(qra) / np.maximum(qra, 1.0e-12)) @ (q_grid**4 * f4_e * prop_so)) * dq
        )
        w_1p = (8.0 / (3.0 * math.sqrt(math.pi) * (b4_v**5))) * (r_al**4) * np.exp(-((r_al / b4_v) ** 2))
        xi_so_alpha = -float(np.sum(w_1p * v_so_a) * dra)

        dr = r_max / float(ng + 1)
        r = np.linspace(dr, r_max - dr, ng)
        m_cut = int(np.sum(r <= 14.0 + 1.0e-9))
        qr_f = np.outer(r, q_grid)
        j0_f, j1_f, j3_f = _j0_np(qr_f), _j1_np(qr_f), _j3_np(qr_f)
        j1oq_f = j1_f / np.maximum(qr_f, 1.0e-12)

        ex = _exchange_param_lists(
            s7["s7_rows"], b0, r1_eq, ws, ww, wrh, wpi, t_sq, g_sig_4pi, g_om_4pi, g_rho_4pi, f_pi_4pi, f_rho_pauli_4pi, hbar_c
        )
        v_dir_0s = np.sum(
            12.0 * ex["c1"][:, None] * ex["c0"][:, None] * np.exp(-ex["gam0"][:, None] * ((r[None, :] / b0) ** 2)), axis=0
        )
        v_dir_sk = (1.0 / (2.0 * math.pi**2)) * (j0_f @ (q_grid**2 * f4_e * f3_e * prop_n_dir)) * dq
        v_dir = v_dir_sk if use_skyrme else v_dir_0s
        vc_b = (2.0 * alpha_em * hbar_c * 4.0 / math.pi) * (j0_f @ ((f4_e / 4.0) * (f3_e / 3.0))) * dq
        vso2_b = np.where(
            r <= 12.0,
            0.5 * (hbar_c / m_n) ** 2 * (-(1.0 / 9.0) * (hbar_c / (2.0 * math.pi**2)) * (j1oq_f @ (q_grid**4 * f4_e * f3_e * prop_so)) * dq),
            0.0,
        )
        vso3_b = np.where(
            r <= 12.0, -c_fm_2cl * (1.0 / (2.0 * math.pi**2)) * (j1oq_f @ (q_grid**4 * f4_e * f3_e * prop_fm)) * dq, 0.0
        )
        amp_q = (4.0 / math.sqrt(3.0)) * r4_v * q_grid * (f4_e / 4.0) * (f3_e / 3.0) * v_tilde_step
        w_q = (q_grid**2) * dq / (2.0 * math.pi**2)
        g1_b = np.where(r <= 34.0, j1_f @ (w_q * amp_q), 0.0)
        g3_b = np.where(r <= 34.0, j3_f @ (w_q * amp_q), 0.0)
        return {
            "b0": b0,
            "hw": hw,
            "hw4_door": hw4_door,
            "xi_so_alpha": xi_so_alpha,
            "r3_v": r3_v,
            "r4_v": r4_v,
            "dr": dr,
            "r": r,
            "m_cut": m_cut,
            "ex": ex,
            "v_dir": v_dir,
            "vc_b": vc_b,
            "vso2_b": vso2_b,
            "vso3_b": vso3_b,
            "g1_b": g1_b,
            "g3_b": g3_b,
            "f4_e": f4_e,
            "f3_e": f3_e,
            "j0_f": j0_f,
            "j1_f": j1_f,
            "j3_f": j3_f,
        }

    def _build_rgm_channel_H(
        pot: Dict[str, Any], v_fm6: np.ndarray, ell: int, kin_val: float, vc_arr: np.ndarray, unscreened: bool = False
    ) -> Tuple[Any, Any, Any, Any]:
        r = pot["r"]
        dr = pot["dr"]
        ng = len(r)
        m_cut = pot["m_cut"]
        rc_t = bk.tensor_f64(r[:m_cut])
        b0 = pot["b0"]
        ex = pot["ex"]

        n_c, t_ex_c = _build_norm_and_tex(bk, rc_t, dr, b0, pot["hw"], ell)
        q_tag = ("q11_uns", "q22_uns", "q12_uns", "amp_uns") if unscreened else ("q11_scr", "q22_scr", "q12_scr", "amp_scr")
        v_ex_c = _build_exchange_matrix(bk, rc_t, dr, b0, ex[q_tag[0]], ex[q_tag[1]], ex[q_tag[2]], ex[q_tag[3]], ell)

        ev_n, u_n = bk.eigh(n_c)
        ev_n_np = bk.to_numpy(ev_n)
        keep_mask = ev_n_np > 0.05
        if bk.use_torch:
            keep_t = torch.as_tensor(keep_mask, dtype=torch.bool, device=bk.device)
            u_k = u_n[:, keep_t]
            inv_s = 1.0 / torch.sqrt(ev_n[keep_t])
            n_inv = (u_k * inv_s[None, :]) @ u_k.T
            p_ph = u_k @ u_k.T
            u_forb = u_n[:, ~keep_t]
        else:
            u_k = u_n[:, keep_mask]
            inv_s = 1.0 / np.sqrt(ev_n[keep_mask])
            n_inv = (u_k * inv_s[None, :]) @ u_k.T
            p_ph = u_k @ u_k.T
            u_forb = u_n[:, ~keep_mask]

        diag_t = 2.0 * kin_val / (dr * dr) + ell * (ell + 1) * kin_val / (r * r)
        off_t = -kin_val / (dr * dr) * np.ones(ng - 1)
        t0_full = np.diag(diag_t) + np.diag(off_t, 1) + np.diag(off_t, -1)
        v_tot = pot["v_dir"] + vc_arr + v_fm6
        h_full = bk.tensor_f64(t0_full + np.diag(v_tot))
        v_tot_ct = bk.tensor_f64(v_tot[:m_cut])
        t0_ct = bk.tensor_f64(t0_full[:m_cut, :m_cut])
        if bk.use_torch:
            h_core_p = t0_ct + t_ex_c + v_ex_c + p_ph @ torch.diag(v_tot_ct) @ p_ph
            h_full[:m_cut, :m_cut] = n_inv @ h_core_p @ n_inv + 5000.0 * (bk.eye_f64(m_cut) - p_ph)
            h_full = 0.5 * (h_full + h_full.T)
        else:
            h_core_p = t0_ct + t_ex_c + v_ex_c + p_ph @ np.diag(v_tot_ct) @ p_ph
            h_full[:m_cut, :m_cut] = n_inv @ h_core_p @ n_inv + 5000.0 * (np.eye(m_cut) - p_ph)
            h_full = 0.5 * (h_full + h_full.T)
        return h_full, n_inv, p_ph, u_forb

    def _solve_5ch_bound(
        pot: Dict[str, Any],
        h1_base: Any,
        n_inv1: Any,
        p_ph1: Any,
        u_forb1: Any,
        v_fm6: np.ndarray,
        kin_val: float,
        vc_arr: np.ndarray,
        vso2_arr: np.ndarray,
        vso3_arr: np.ndarray,
        z1z2: float,
        is_32: bool,
        use_3nf: bool,
    ) -> Dict[str, Any]:
        r = pot["r"]
        dr = pot["dr"]
        ng = len(r)
        m_cut = pot["m_cut"]
        so_fac = 0.5 if is_32 else -1.0
        vso_arr = vso2_arr + (vso3_arr if use_3nf else 0.0)
        h0_j = h1_base.clone() if bk.use_torch else h1_base.copy()
        vso_ct = bk.tensor_f64(so_fac * vso_arr[:m_cut])
        if bk.use_torch:
            h0_j[:m_cut, :m_cut] = h0_j[:m_cut, :m_cut] + n_inv1 @ (p_ph1 @ torch.diag(vso_ct) @ p_ph1) @ n_inv1
            e_cur = float(torch.linalg.eigvalsh(h0_j)[0].item())
        else:
            h0_j[:m_cut, :m_cut] = h0_j[:m_cut, :m_cut] + n_inv1 @ (p_ph1 @ np.diag(vso_ct) @ p_ph1) @ n_inv1
            e_cur = float(np.linalg.eigvalsh(h0_j)[0])

        wts = (math.sqrt(0.2), math.sqrt(2.2), math.sqrt(18.0 / 35.0), math.sqrt(108.0 / 35.0)) if is_32 else (math.sqrt(2.0), math.sqrt(0.4), math.sqrt(3.6), 0.0)
        lsv = (-1.0 / 3.0, -26.0 / 33.0, 0.5, 0.5) if is_32 else (-5.0 / 6.0, -1.0 / 3.0, 0.5, 0.0)
        ells = (0, 2, 2, 4)
        gs_ch = (pot["g1_b"], pot["g1_b"], pot["g3_b"], pot["g3_b"])
        off_t = -kin_val / (dr * dr) * np.ones(ng - 1)
        t_off_np = np.diag(off_t, 1) + np.diag(off_t, -1)
        base_diag = 2.0 * kin_val / (dr * dr) + pot["v_dir"] + vc_arr + v_fm6 + pot["hw4_door"]

        for _ in range(3):
            heff = h0_j.clone() if bk.use_torch else h0_j.copy()
            for ci in range(4):
                if wts[ci] == 0.0:
                    continue
                lc = ells[ci]
                hc_np = np.diag(base_diag + pot["xi_so_alpha"] * lsv[ci] + lc * (lc + 1) * kin_val / (r * r) - e_cur) + t_off_np
                wc_full = bk.tensor_f64(wts[ci] * gs_ch[ci])
                wc_vec = wc_full.clone() if bk.use_torch else wc_full.copy()
                if bk.use_torch:
                    wc_vec[:m_cut] = n_inv1 @ (p_ph1 @ wc_full[:m_cut])
                    hc_t = bk.tensor_f64(hc_np)
                    wd = torch.diag(wc_vec)
                    heff = heff - wd @ torch.linalg.solve(hc_t, wd)
                else:
                    wc_vec[:m_cut] = n_inv1 @ (p_ph1 @ wc_full[:m_cut])
                    wd = np.diag(wc_vec)
                    heff = heff - wd @ np.linalg.solve(hc_np, wd)
            if bk.use_torch:
                heff[:m_cut, :m_cut] = p_ph1 @ heff[:m_cut, :m_cut] @ p_ph1 + 5000.0 * (bk.eye_f64(m_cut) - p_ph1)
            else:
                heff[:m_cut, :m_cut] = p_ph1 @ heff[:m_cut, :m_cut] @ p_ph1 + 5000.0 * (np.eye(m_cut) - p_ph1)
            evj, vj = bk.eigh(0.5 * (heff + heff.T))
            e_cur = float(evj[0].item() if bk.use_torch else evj[0])

        u0_np = bk.to_numpy(vj[:, 0])
        u_phys = u0_np / math.sqrt(float(np.sum(u0_np * u0_np) * dr))
        if u_phys[max(1, min(15, ng // 40))] < 0.0:
            u_phys = -u_phys
        u_forb_np = bk.to_numpy(u_forb1)
        ovlp_0p = float(np.max(np.abs(u_phys[:m_cut] @ u_forb_np))) if u_forb_np.shape[1] > 0 else 0.0

        # Count interior Wildermuth nodes in core zone (0.35 <= r <= 5.5 fm)
        mask_n = (r >= 0.35) & (r <= 5.5)
        u_win = u_phys[mask_n]
        n_nodes = int(np.sum((u_win[:-1] * u_win[1:]) < 0.0))

        c_anc2 = 0.0
        if e_cur < 0.0:
            kap = math.sqrt(-e_cur / kin_val)
            eta_b = z1z2 * alpha_em * hbar_c / (2.0 * kin_val * kap)
            im = int(round(12.0 / dr)) - 1
            wm = float(mp.whitw(-eta_b, 1.5, 2.0 * kap * float(r[im])))
            c_anc2 = (float(u_phys[im]) / wm) ** 2

        return {
            "e_mev": float(e_cur),
            "u_phys": u_phys,
            "c_anc2": float(c_anc2),
            "nodes": n_nodes,
            "ovlp_0p": ovlp_0p,
        }

    # -------------------------------------------------------------------------
    # BLOCK B: 3-GRID 6D FUJITA-MIYAZAWA 3NF + 3-GRID 5-CH RGM BOUND STATES
    # -------------------------------------------------------------------------
    t_b0 = time.perf_counter()
    nq_vals_hv: Dict[int, float] = {}
    fm6_fine_hv: Optional[np.ndarray] = None
    norm6_chk_finest = 0.0
    rho5_int_finest = 0.0
    ng_fine = rgm_grids[-1]
    dr_fine = r_max / float(ng_fine + 1)
    r_fine = np.linspace(dr_fine, r_max - dr_fine, ng_fine)

    for nq in nq_grids:
        vfm_n, nchk, r5chk = _eval_30triad_fm6d_potential(bk, r_fine, b0_hv, r1_eq, mu_pi, u0_fm, nq)
        nq_vals_hv[nq] = float(vfm_n[0])
        if nq == nq_grids[-1]:
            fm6_fine_hv = vfm_n
            norm6_chk_finest = nchk
            rho5_int_finest = r5chk

    drift_6d = abs(nq_vals_hv[nq_grids[-1]] - nq_vals_hv[nq_grids[-2]]) / max(abs(nq_vals_hv[nq_grids[-1]]), 1.0e-12)

    # 3-Grid Bound-State Convergence on Half_VMD_Skyrme_FM6D (Be-7 & Li-7) + Top_Core 6D FM
    r3_tc = math.sqrt(r3_top**2)
    r4_tc = math.sqrt(r4_top**2)
    b4_tc = math.sqrt(8.0 / 9.0) * r4_tc
    b0_tc = math.sqrt((4.0 * b4_tc**2 + 3.0 * r3_tc**2) / 7.0)
    fm6_fine_tc, _, _ = _eval_30triad_fm6d_potential(bk, r_fine, b0_tc, r1_eq, mu_pi, u0_fm, nq_grids[-1])

    cs_fm6_hv = CubicSpline(r_fine, fm6_fine_hv)
    conv_be32, conv_li32 = [], []
    for ng in rgm_grids:
        pot = _build_grid_potentials(3.0, True, ng)
        vfm_g = cs_fm6_hv(pot["r"])
        h1_b, ninv_b, pph_b, ufb_b = _build_rgm_channel_H(pot, vfm_g, 1, kin_be, pot["vc_b"])
        b_res = _solve_5ch_bound(pot, h1_b, ninv_b, pph_b, ufb_b, vfm_g, kin_be, pot["vc_b"], pot["vso2_b"], pot["vso3_b"], 4.0, True, True)
        h1_l, ninv_l, pph_l, ufb_l = _build_rgm_channel_H(pot, vfm_g, 1, kin_li, 0.5 * pot["vc_b"])
        l_res = _solve_5ch_bound(pot, h1_l, ninv_l, pph_l, ufb_l, vfm_g, kin_li, 0.5 * pot["vc_b"], pot["vso2_b"], pot["vso3_b"], 2.0, True, True)
        conv_be32.append(b_res["e_mev"])
        conv_li32.append(l_res["e_mev"])

    def _nonunif_p(v0: float, v1: float, v2: float, g0: int, g1: int, g2: int) -> float:
        d1 = max(abs(v0 - v1), 1.0e-15)
        d2 = max(abs(v1 - v2), 1.0e-15)
        target = d1 / d2
        def _fn(p: float) -> float:
            return ((g0 ** (-p)) - (g1 ** (-p))) / ((g1 ** (-p)) - (g2 ** (-p))) - target
        if _fn(0.05) * _fn(8.0) > 0.0:
            ratio_exp2 = ((g0 ** (-2.0)) - (g1 ** (-2.0))) / ((g1 ** (-2.0)) - (g2 ** (-2.0)))
            return 2.0 * math.log(target) / math.log(ratio_exp2)
        return float(brentq(_fn, 0.05, 8.0))

    p_be_rgm = _nonunif_p(conv_be32[0], conv_be32[1], conv_be32[2], rgm_grids[0] + 1, rgm_grids[1] + 1, rgm_grids[2] + 1)
    p_li_rgm = _nonunif_p(conv_li32[0], conv_li32[1], conv_li32[2], rgm_grids[0] + 1, rgm_grids[1] + 1, rgm_grids[2] + 1)

    # Full fine-grid bound-state models
    fine_pot_hv = _build_grid_potentials(3.0, True, ng_fine)
    fine_pot_tc = _build_grid_potentials(0.0, True, ng_fine)
    fine_pot_0s = _build_grid_potentials(3.0, False, ng_fine)

    bound_models: Dict[str, Dict[str, Any]] = {}
    bound_waves: Dict[str, Dict[str, Any]] = {}
    rgm_fine_H_cache: Dict[str, Tuple[Dict[str, Any], Any, np.ndarray]] = {}

    for mtag, pot, vfm_vec, use_3nf, unscr in (
        ("Half_VMD_Skyrme_FM6D", fine_pot_hv, fm6_fine_hv, True, False),
        ("Top_Core_Skyrme_FM6D", fine_pot_tc, fm6_fine_tc, True, False),
        ("Half_VMD_0s_FM6D", fine_pot_0s, fm6_fine_hv, True, False),
        ("NG169b_2N_Only_SO_Foil", fine_pot_hv, fm6_fine_hv, False, False),
        ("NG169b_Unscreened_OBEP_Foil", fine_pot_hv, fm6_fine_hv, True, True),
    ):
        h1_b, ni_b, pp_b, uf_b = _build_rgm_channel_H(pot, vfm_vec, 1, kin_be, pot["vc_b"], unscreened=unscr)
        b32 = _solve_5ch_bound(pot, h1_b, ni_b, pp_b, uf_b, vfm_vec, kin_be, pot["vc_b"], pot["vso2_b"], pot["vso3_b"], 4.0, True, use_3nf)
        b12 = _solve_5ch_bound(pot, h1_b, ni_b, pp_b, uf_b, vfm_vec, kin_be, pot["vc_b"], pot["vso2_b"], pot["vso3_b"], 4.0, False, use_3nf)

        h1_l, ni_l, pp_l, uf_l = _build_rgm_channel_H(pot, vfm_vec, 1, kin_li, 0.5 * pot["vc_b"], unscreened=unscr)
        l32 = _solve_5ch_bound(pot, h1_l, ni_l, pp_l, uf_l, vfm_vec, kin_li, 0.5 * pot["vc_b"], pot["vso2_b"], pot["vso3_b"], 2.0, True, use_3nf)
        l12 = _solve_5ch_bound(pot, h1_l, ni_l, pp_l, uf_l, vfm_vec, kin_li, 0.5 * pot["vc_b"], pot["vso2_b"], pot["vso3_b"], 2.0, False, use_3nf)

        bound_models[mtag] = {
            "e_be7_32_mev": b32["e_mev"],
            "e_be7_12_mev": b12["e_mev"],
            "dso_be7_mev": float(b12["e_mev"] - b32["e_mev"]),
            "c_anc2_be7_32": b32["c_anc2"],
            "c_anc2_be7_12": b12["c_anc2"],
            "c_anc2_be7_tot": float(b32["c_anc2"] + b12["c_anc2"]),
            "nodes_be7_32": b32["nodes"],
            "ovlp_0p_be7": max(b32["ovlp_0p"], b12["ovlp_0p"]),
            "e_li7_32_mev": l32["e_mev"],
            "e_li7_12_mev": l12["e_mev"],
            "dso_li7_mev": float(l12["e_mev"] - l32["e_mev"]),
            "c_anc2_li7_32": l32["c_anc2"],
            "c_anc2_li7_tot": float(l32["c_anc2"] + l12["c_anc2"]),
        }
        bound_waves[mtag] = {
            "u_be32": b32["u_phys"],
            "u_be12": b12["u_phys"],
            "u_li32": l32["u_phys"],
            "u_li12": l12["u_phys"],
        }
        if not unscr and use_3nf and mtag in ("Half_VMD_Skyrme_FM6D", "Top_Core_Skyrme_FM6D"):
            rgm_fine_H_cache[mtag] = (pot, None, vfm_vec)

    block_b = {
        "nq_grids": list(nq_grids),
        "v_fm6d_r0_by_nq": {str(k): v for k, v in nq_vals_hv.items()},
        "norm6_chk_finest": norm6_chk_finest,
        "rho5_int_finest": rho5_int_finest,
        "drift_6d": drift_6d,
        "v_fm6d_top_r0": float(fm6_fine_tc[0]),
        "rgm_grids": list(rgm_grids),
        "conv_be32_mev": [float(x) for x in conv_be32],
        "conv_li32_mev": [float(x) for x in conv_li32],
        "p_be_rgm": float(p_be_rgm),
        "p_li_rgm": float(p_li_rgm),
        "models": bound_models,
        "elapsed_b_sec": round(time.perf_counter() - t_b0, 2),
    }
    print(
        f"[F-09] Block B done in {block_b['elapsed_b_sec']}s: p_Be={p_be_rgm:.3f}, Be_half={bound_models['Half_VMD_Skyrme_FM6D']['e_be7_32_mev']:.4f}, dSO={bound_models['Half_VMD_Skyrme_FM6D']['dso_be7_mev']:.4f}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # BLOCK C: OUTGOING HANKEL CONTINUUM SCATTERING, NG-IV.169a, & IRK4 BBN
    # -------------------------------------------------------------------------
    t_c0 = time.perf_counter()

    def _hankel_scatter_batch(
        r: np.ndarray,
        dr: float,
        h0_mat: Any,
        h2_mat: Any,
        e_kevs: np.ndarray,
        mu_red: float,
        kin_val: float,
        z1z2: float,
        z_eff: float,
        eb32: float,
        u32: np.ndarray,
        eb12: float,
        u12: np.ndarray,
    ) -> Dict[str, Any]:
        ng = len(r)
        r_last = float(r[-1])
        n_e = len(e_kevs)
        e_mevs = e_kevs * 1.0e-3
        # Precompute exact Coulomb boundary values per energy via mpmath
        coul_meta = []
        for idx, ek in enumerate(e_kevs):
            em = float(e_mevs[idx])
            kv = math.sqrt(2.0 * mu_red * em) / hbar_c
            etav = z1z2 * alpha_em * mu_red / (hbar_c * kv)
            vcr = (hbar_c * kv) / mu_red
            f0l, g0l = float(mp.coulombf(0, etav, kv * r_last)), float(mp.coulombg(0, etav, kv * r_last))
            f0o, g0o = float(mp.coulombf(0, etav, kv * r_max)), float(mp.coulombg(0, etav, kv * r_max))
            f2l, g2l = float(mp.coulombf(2, etav, kv * r_last)), float(mp.coulombg(2, etav, kv * r_last))
            f2o, g2o = float(mp.coulombf(2, etav, kv * r_max)), float(mp.coulombg(2, etav, kv * r_max))
            rp0 = (g0o + 1j * f0o) / (g0l + 1j * f0l)
            rp2 = (g2o + 1j * f2o) / (g2l + 1j * f2l)
            coul_meta.append((float(ek), em, kv, etav, vcr, f0l, g0l, rp0, f0o, f2l, g2l, rp2, f2o))

        kin_dr2 = kin_val / (dr * dr)
        rp0_arr = np.array([row[7] for row in coul_meta], dtype=np.complex128)
        fo0_arr = np.array([row[8] for row in coul_meta], dtype=np.float64)
        fl0_arr = np.array([row[5] for row in coul_meta], dtype=np.float64)
        rp2_arr = np.array([row[11] for row in coul_meta], dtype=np.complex128)
        fo2_arr = np.array([row[12] for row in coul_meta], dtype=np.float64)
        fl2_arr = np.array([row[9] for row in coul_meta], dtype=np.float64)

        def _solve_channel_sm(h_mat: Any, rp_arr: np.ndarray, fo_arr: np.ndarray, fl_arr: np.ndarray) -> np.ndarray:
            if bk.use_torch and isinstance(h_mat, torch.Tensor):
                h_t = 0.5 * (h_mat + h_mat.T)
            else:
                h_t = bk.tensor_f64(h_mat)
                h_t = 0.5 * (h_t + h_t.T)
            lam, q = bk.eigh(h_t)
            lam_np = bk.to_numpy(lam)
            em_t = bk.tensor_f64(e_mevs)
            denom = lam[:, None] - em_t[None, :]
            ql = q[-1, :]
            if bk.use_torch:
                safe_d = torch.where(torch.abs(denom) > 1.0e-7, denom, 1.0e-7)
                g_all = bk.to_numpy((q @ (ql[:, None] / safe_d)).T)
            else:
                safe_d = np.where(np.abs(denom) > 1.0e-7, denom, 1.0e-7)
                g_all = (q @ (ql[:, None] / safe_d)).T
            u_out = np.zeros((n_e, ng), dtype=np.complex128)
            h_np: Optional[np.ndarray] = None
            eye_c: Optional[np.ndarray] = None
            for ii in range(n_e):
                if float(np.min(np.abs(lam_np - e_mevs[ii]))) <= 1.0e-5:
                    if h_np is None:
                        h_np = bk.to_numpy(h_t).astype(np.complex128)
                        eye_c = np.eye(ng, dtype=np.complex128)
                    a_c = h_np - e_mevs[ii] * eye_c
                    a_c[-1, -1] -= kin_dr2 * rp_arr[ii]
                    b_c = np.zeros(ng, dtype=np.complex128)
                    b_c[-1] = kin_dr2 * (fo_arr[ii] - rp_arr[ii] * fl_arr[ii])
                    u_out[ii] = np.linalg.solve(a_c, b_c)
                else:
                    g_vec = g_all[ii]
                    rhs_val = kin_dr2 * (fo_arr[ii] - rp_arr[ii] * fl_arr[ii])
                    u_out[ii] = (rhs_val / (1.0 - kin_dr2 * rp_arr[ii] * g_vec[-1])) * g_vec
            return u_out

        u0_all = _solve_channel_sm(h0_mat, rp0_arr, fo0_arr, fl0_arr)
        u2_all = _solve_channel_sm(h2_mat, rp2_arr, fo2_arr, fl2_arr)

        s_vals = np.zeros(n_e, dtype=float)
        d0_rad = np.zeros(n_e, dtype=float)
        max_im_tan = 0.0
        for idx, (ek, em, kv, etav, vcr, f0l, g0l, _rp0, _f0o, f2l, g2l, _rp2, _f2o) in enumerate(coul_meta):
            c0 = (u0_all[idx, -1] - f0l) / (g0l + 1j * f0l)
            td0 = c0 / (1.0 + 1j * c0)
            c2 = (u2_all[idx, -1] - f2l) / (g2l + 1j * f2l)
            td2 = c2 / (1.0 + 1j * c2)
            max_im_tan = max(max_im_tan, abs(td0.imag), abs(td2.imag))
            d0_rad[idx] = math.atan(float(td0.real))
            i0_32 = abs(complex(np.sum(u32 * r * u0_all[idx]) * dr))
            i2_32 = abs(complex(np.sum(u32 * r * u2_all[idx]) * dr))
            i0_12 = abs(complex(np.sum(u12 * r * u0_all[idx]) * dr))
            i2_12 = abs(complex(np.sum(u12 * r * u2_all[idx]) * dr))
            kg32 = (em - eb32) / hbar_c
            kg12 = (em - eb12) / hbar_c
            s_br = (
                (8.0 * math.pi / 9.0) * 4.0 * alpha_em * (z_eff**2) * (kg32**3) / (vcr * kv * kv) * (i0_32**2 + 2.0 * i2_32**2)
                + (8.0 * math.pi / 9.0) * 2.0 * alpha_em * (z_eff**2) * (kg12**3) / (vcr * kv * kv) * (i0_12**2 + 2.0 * i2_12**2)
            )
            s_vals[idx] = (s_br * 0.01) * ek * math.exp(2.0 * math.pi * etav)

        cs_e = CubicSpline(e_kevs, s_vals, extrapolate=True)
        e1, e2, e3 = 20.0, 50.0, 100.0
        s1v, s2v, s3v = float(cs_e(e1)), float(cs_e(e2)), float(cs_e(e3))
        s0_extrap = (
            s1v * e2 * e3 / ((e1 - e2) * (e1 - e3))
            + s2v * e1 * e3 / ((e2 - e1) * (e2 - e3))
            + s3v * e1 * e2 / ((e3 - e1) * (e3 - e2))
        )
        return {
            "s_vals": s_vals,
            "s0_kevb": float(s0_extrap),
            "s20_kevb": float(s1v),
            "s100_kevb": float(s3v),
            "s500_kevb": float(cs_e(500.0)),
            "delta0_rad": d0_rad,
            "max_im_tan_delta": float(max_im_tan),
        }

    # Build energy grid covering [10, 1000] keV explicitly containing key reference energies
    n_e_dense = 16 if smoke else 64
    key_es = np.array([10.0, 20.0, 50.0, 100.0, 200.0, 300.0, 500.0, 700.0, 1000.0], dtype=float)
    extra_es = np.linspace(15.0, 990.0, n_e_dense - len(key_es))
    e_kev_grid = np.unique(np.concatenate([key_es, extra_es]))

    # 3-grid convergence of S_34(20 keV) on Half_VMD_Skyrme_FM6D
    s34_20_conv = []
    e_conv_arr = np.array([20.0, 50.0, 100.0], dtype=float)
    for ng in rgm_grids:
        pot = _build_grid_potentials(3.0, True, ng)
        vfm_g = cs_fm6_hv(pot["r"])
        h1_b, ni_b, pp_b, uf_b = _build_rgm_channel_H(pot, vfm_g, 1, kin_be, pot["vc_b"])
        b32 = _solve_5ch_bound(pot, h1_b, ni_b, pp_b, uf_b, vfm_g, kin_be, pot["vc_b"], pot["vso2_b"], pot["vso3_b"], 4.0, True, True)
        b12 = _solve_5ch_bound(pot, h1_b, ni_b, pp_b, uf_b, vfm_g, kin_be, pot["vc_b"], pot["vso2_b"], pot["vso3_b"], 4.0, False, True)
        h0_b, _, _, _ = _build_rgm_channel_H(pot, vfm_g, 0, kin_be, pot["vc_b"])
        h2_b, _, _, _ = _build_rgm_channel_H(pot, vfm_g, 2, kin_be, pot["vc_b"])
        sc_g = _hankel_scatter_batch(
            pot["r"], pot["dr"], h0_b, h2_b, e_conv_arr, mu_be, kin_be, 4.0, z_eff_be, b32["e_mev"], b32["u_phys"], b12["e_mev"], b12["u_phys"]
        )
        s34_20_conv.append(sc_g["s20_kevb"])

    p_s34_20 = _nonunif_p(s34_20_conv[0], s34_20_conv[1], s34_20_conv[2], rgm_grids[0] + 1, rgm_grids[1] + 1, rgm_grids[2] + 1)

    # Full dense S_34(E) curves on Half_VMD & Top_Core + mirror S_{t alpha}(0)
    scat_results: Dict[str, Dict[str, Any]] = {}
    sta_results: Dict[str, float] = {}
    e_li_arr = np.array([20.0, 50.0, 100.0], dtype=float)
    for mtag, pot, vfm_vec in (
        ("Half_VMD_Skyrme_FM6D", fine_pot_hv, fm6_fine_hv),
        ("Top_Core_Skyrme_FM6D", fine_pot_tc, fm6_fine_tc),
    ):
        bm = bound_models[mtag]
        bw = bound_waves[mtag]
        h0_b, _, _, _ = _build_rgm_channel_H(pot, vfm_vec, 0, kin_be, pot["vc_b"])
        h2_b, _, _, _ = _build_rgm_channel_H(pot, vfm_vec, 2, kin_be, pot["vc_b"])
        scat_results[mtag] = _hankel_scatter_batch(
            pot["r"],
            pot["dr"],
            h0_b,
            h2_b,
            e_kev_grid,
            mu_be,
            kin_be,
            4.0,
            z_eff_be,
            bm["e_be7_32_mev"],
            bw["u_be32"],
            bm["e_be7_12_mev"],
            bw["u_be12"],
        )
        h0_l, _, _, _ = _build_rgm_channel_H(pot, vfm_vec, 0, kin_li, 0.5 * pot["vc_b"])
        h2_l, _, _, _ = _build_rgm_channel_H(pot, vfm_vec, 2, kin_li, 0.5 * pot["vc_b"])
        sc_li = _hankel_scatter_batch(
            pot["r"],
            pot["dr"],
            h0_l,
            h2_l,
            e_li_arr,
            mu_li,
            kin_li,
            2.0,
            z_eff_li,
            bm["e_li7_32_mev"],
            bw["u_li32"],
            bm["e_li7_12_mev"],
            bw["u_li12"],
        )
        sta_results[mtag] = sc_li["s0_kevb"]

    # NG-IV.169a Foil: Parity-blind local Campi-Bouyssy knock-on Saito-OCM 2S intruder resonance
    b4_t = math.sqrt(8.0 / 9.0) * r4_top
    b3_t = math.sqrt(8.0 / 9.0) * r3_top
    b_rel_loc = math.sqrt((4.0 * b3_t**2 + 3.0 * b4_t**2) / 12.0)
    kf4_loc = math.sqrt(5.0 / 3.0) * (1.5 / r4_top)
    kf3_loc = math.sqrt(5.0 / 3.0) * (1.5 / r3_top)
    r_ex_g = np.linspace(1.0e-4, 20.0, 2000)
    dr_ex_g = float(r_ex_g[1] - r_ex_g[0])
    j1h4 = 3.0 * _j1_np(kf4_loc * r_ex_g) / np.maximum(kf4_loc * r_ex_g, 1.0e-30)
    j1h3 = 3.0 * _j1_np(kf3_loc * r_ex_g) / np.maximum(kf3_loc * r_ex_g, 1.0e-30)
    vx_cb = (
        hbar_c
        * (
            0.25 * g_sig_4pi * np.exp(-mu_s * r_ex_g) / r_ex_g
            - 0.25 * g_om_4pi * np.exp(-mu_w * r_ex_g) / r_ex_g
            - 0.75 * g_rho_4pi * np.exp(-mu_rho * r_ex_g) / r_ex_g
            - 0.75 * f_pi_4pi * np.exp(-mu_pi * r_ex_g) / r_ex_g
            - 1.50 * f_rho_pauli_4pi * np.exp(-mu_rho * r_ex_g) / r_ex_g
        )
        * np.where(r_ex_g >= r1_eq, 1.0, 0.0)
        * j1h4
        * j1h3
    )
    vxq_cb = 4.0 * math.pi * (_j0_np(np.outer(q_grid, r_ex_g)) @ (r_ex_g * r_ex_g * vx_cb)) * dr_ex_g
    vn_loc_cb = (1.0 / (2.0 * math.pi**2)) * (fine_pot_tc["j0_f"] @ (q_grid**2 * f4_q * f3_q * (hbar_c * prop_n_raw + vxq_cb))) * dq
    x_loc = r_fine / b_rel_loc

    def _ho_unit(poly: np.ndarray) -> np.ndarray:
        v = (r_fine / b_rel_loc) * poly * np.exp(-0.5 * x_loc * x_loc)
        return v / math.sqrt(float(np.sum(v * v) * dr_fine))

    p0s_l = _ho_unit(np.ones_like(x_loc))
    p1s_l = _ho_unit(1.5 - x_loc * x_loc)
    p1s_l = p1s_l - float(np.sum(p0s_l * p1s_l) * dr_fine) * p0s_l
    p1s_l = p1s_l / math.sqrt(float(np.sum(p1s_l * p1s_l) * dr_fine))
    p0p_l = _ho_unit(x_loc)
    p0d_l = _ho_unit(x_loc * x_loc)

    def _diag_t(ell: int) -> np.ndarray:
        d_l = 2.0 * kin_be / (dr_fine * dr_fine) + ell * (ell + 1) * kin_be / (r_fine * r_fine)
        o_l = -kin_be / (dr_fine * dr_fine) * np.ones(ng_fine - 1)
        return np.diag(d_l) + np.diag(o_l, 1) + np.diag(o_l, -1)

    p1_loc = bk.eye_f64(ng_fine) - bk.tensor_f64(np.outer(p0p_l, p0p_l) * dr_fine)
    p0_loc = bk.eye_f64(ng_fine) - bk.tensor_f64((np.outer(p0s_l, p0s_l) + np.outer(p1s_l, p1s_l)) * dr_fine)
    p2_loc = bk.eye_f64(ng_fine) - bk.tensor_f64(np.outer(p0d_l, p0d_l) * dr_fine)
    v_loc_diag = bk.tensor_f64(np.diag(vn_loc_cb + fine_pot_tc["vc_b"]))
    vso_loc = bk.tensor_f64(np.diag(0.5 * (fine_pot_tc["vso2_b"] + fine_pot_tc["vso3_b"])))
    h1_loc = p1_loc @ (bk.tensor_f64(_diag_t(1)) + v_loc_diag + vso_loc) @ p1_loc + 5000.0 * (bk.eye_f64(ng_fine) - p1_loc)
    evl_loc, vl_loc = bk.eigh(0.5 * (h1_loc + h1_loc.T))
    eb_loc = float(evl_loc[0].item() if bk.use_torch else evl_loc[0])
    ub_loc = bk.to_numpy(vl_loc[:, 0])
    ub_loc = ub_loc / math.sqrt(float(np.sum(ub_loc * ub_loc) * dr_fine))
    h0_loc = p0_loc @ (bk.tensor_f64(_diag_t(0)) + v_loc_diag) @ p0_loc + 5000.0 * (bk.eye_f64(ng_fine) - p0_loc)
    h2_loc = p2_loc @ (bk.tensor_f64(_diag_t(2)) + v_loc_diag) @ p2_loc + 5000.0 * (bk.eye_f64(ng_fine) - p2_loc)

    scat_ng169a = _hankel_scatter_batch(
        r_fine, dr_fine, h0_loc, h2_loc, e_kev_grid, mu_be, kin_be, 4.0, z_eff_be, eb_loc, ub_loc, eb_loc, ub_loc
    )
    mask_hi = e_kev_grid >= 250.0
    ng169a_peak_ratio = float(np.max(scat_ng169a["s_vals"][mask_hi]) / scat_ng169a["s20_kevb"])
    hv_s_vals = scat_results["Half_VMD_Skyrme_FM6D"]["s_vals"]
    tc_s_vals = scat_results["Top_Core_Skyrme_FM6D"]["s_vals"]
    rgm_peak_ratio = float(np.max(hv_s_vals[e_kev_grid >= 100.0]) / scat_results["Half_VMD_Skyrme_FM6D"]["s20_kevb"])

    # 3-Grid IRK4 BBN driven by Half-VMD, Top-Core, & Midpoint S_34(E) splines
    bbn_half = _solve_bbn_with_curve(e_kev_grid, hv_s_vals, bbn_grids)
    bbn_top = _solve_bbn_with_curve(e_kev_grid, tc_s_vals, bbn_grids)
    bbn_mid = _solve_bbn_with_curve(e_kev_grid, 0.5 * (hv_s_vals + tc_s_vals), bbn_grids)

    block_c = {
        "e_kev_grid": [float(x) for x in e_kev_grid],
        "s34_20_conv_kevb": [float(x) for x in s34_20_conv],
        "p_s34_20": float(p_s34_20),
        "half_vmd_s34_0_kevb": scat_results["Half_VMD_Skyrme_FM6D"]["s0_kevb"],
        "half_vmd_s34_20_kevb": scat_results["Half_VMD_Skyrme_FM6D"]["s20_kevb"],
        "half_vmd_s34_100_kevb": scat_results["Half_VMD_Skyrme_FM6D"]["s100_kevb"],
        "half_vmd_s34_500_kevb": scat_results["Half_VMD_Skyrme_FM6D"]["s500_kevb"],
        "half_vmd_delta0_20_rad": float(np.interp(20.0, e_kev_grid, scat_results["Half_VMD_Skyrme_FM6D"]["delta0_rad"])),
        "half_vmd_delta0_500_rad": float(np.interp(500.0, e_kev_grid, scat_results["Half_VMD_Skyrme_FM6D"]["delta0_rad"])),
        "top_core_s34_0_kevb": scat_results["Top_Core_Skyrme_FM6D"]["s0_kevb"],
        "top_core_s34_20_kevb": scat_results["Top_Core_Skyrme_FM6D"]["s20_kevb"],
        "top_core_s34_100_kevb": scat_results["Top_Core_Skyrme_FM6D"]["s100_kevb"],
        "top_core_s34_500_kevb": scat_results["Top_Core_Skyrme_FM6D"]["s500_kevb"],
        "s34_0_midpoint_kevb": 0.5 * (scat_results["Half_VMD_Skyrme_FM6D"]["s0_kevb"] + scat_results["Top_Core_Skyrme_FM6D"]["s0_kevb"]),
        "s_ta_0_half_vmd_kevb": float(sta_results["Half_VMD_Skyrme_FM6D"]),
        "s_ta_0_top_core_kevb": float(sta_results["Top_Core_Skyrme_FM6D"]),
        "max_im_tan_delta": float(max(scat_results["Half_VMD_Skyrme_FM6D"]["max_im_tan_delta"], scat_results["Top_Core_Skyrme_FM6D"]["max_im_tan_delta"])),
        "rgm_peak_ratio_ge100_vs_20": rgm_peak_ratio,
        "ng169a_local_2s_s20_kevb": scat_ng169a["s20_kevb"],
        "ng169a_local_2s_peak_kevb": float(np.max(scat_ng169a["s_vals"][mask_hi])),
        "ng169a_peak_ratio_ge250_vs_20": ng169a_peak_ratio,
        "bbn_grids": list(bbn_grids),
        "bbn_half_vmd": bbn_half,
        "bbn_top_core": bbn_top,
        "bbn_midpoint": bbn_mid,
        "elapsed_c_sec": round(time.perf_counter() - t_c0, 2),
    }
    print(
        f"[F-09] Block C done in {block_c['elapsed_c_sec']}s: S34(0)=[{block_c['half_vmd_s34_0_kevb']:.4f}, {block_c['top_core_s34_0_kevb']:.4f}], NG169a={ng169a_peak_ratio:.2f}x, Li/H_mid={bbn_mid['li7_over_h']:.3e}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # SAVE CHECKPOINTS & COMPUTE SHA-256 + 12 GATES
    # -------------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = "f09_a7_nonlocal_rgm_3nf_checkpoints.npz"
    ckpt_path = out_dir / ckpt_name
    arrays: Dict[str, np.ndarray] = {
        "r_fine": np.asarray(r_fine, dtype=np.float64),
        "v_fm6d_half_vmd": np.asarray(fm6_fine_hv, dtype=np.float64),
        "v_fm6d_top_core": np.asarray(fm6_fine_tc, dtype=np.float64),
        "rgm_norm_eigs_L0": np.asarray(ev_n0[:16], dtype=np.float64),
        "rgm_norm_eigs_L1": np.asarray(np.concatenate([ev_n1_np[:8], ev_n1_np[-8:]]), dtype=np.float64),
        "u_be7_32_half_vmd": np.asarray(bound_waves["Half_VMD_Skyrme_FM6D"]["u_be32"], dtype=np.float64),
        "u_be7_12_half_vmd": np.asarray(bound_waves["Half_VMD_Skyrme_FM6D"]["u_be12"], dtype=np.float64),
        "u_be7_32_top_core": np.asarray(bound_waves["Top_Core_Skyrme_FM6D"]["u_be32"], dtype=np.float64),
        "u_li7_32_half_vmd": np.asarray(bound_waves["Half_VMD_Skyrme_FM6D"]["u_li32"], dtype=np.float64),
        "e_kev_grid": np.asarray(e_kev_grid, dtype=np.float64),
        "s34_curve_half_vmd": np.asarray(hv_s_vals, dtype=np.float64),
        "s34_curve_top_core": np.asarray(tc_s_vals, dtype=np.float64),
        "s34_curve_ng169a_local": np.asarray(scat_ng169a["s_vals"], dtype=np.float64),
        "delta0_deg_half_vmd": np.asarray(np.degrees(scat_results["Half_VMD_Skyrme_FM6D"]["delta0_rad"]), dtype=np.float64),
        "bbn_yields_bracket": np.asarray(
            [
                [bbn_half["yp"], bbn_half["d_over_h"], bbn_half["he3_over_h"], bbn_half["li7_over_h"]],
                [bbn_mid["yp"], bbn_mid["d_over_h"], bbn_mid["he3_over_h"], bbn_mid["li7_over_h"]],
                [bbn_top["yp"], bbn_top["d_over_h"], bbn_top["he3_over_h"], bbn_top["li7_over_h"]],
            ],
            dtype=np.float64,
        ),
    }
    np.savez_compressed(ckpt_path, **arrays)
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ckpt_bytes = ckpt_path.stat().st_size
    all_finite = bool(all(np.all(np.isfinite(v)) for v in arrays.values()))

    hv_m = bound_models["Half_VMD_Skyrme_FM6D"]
    tc_m = bound_models["Top_Core_Skyrme_FM6D"]
    uns_m = bound_models["NG169b_Unscreened_OBEP_Foil"]
    two_m = bound_models["NG169b_2N_Only_SO_Foil"]

    gates = {
        "g01_s7_5040_pauli_zero_modes_and_343_ratios": bool(
            block_a["n_s7_perms"] == 5040
            and block_a["n_s7_rows"] == 15
            and block_a["min_det_w"] > 7.0e-6
            and max(abs(block_a["mu_l0_zero1"]), abs(block_a["mu_l0_zero2"]), abs(block_a["mu_l1_zero"])) < 1.0e-10
            and block_a["min_dist_mu3_343_288"] < 1.0e-4
            and block_a["min_dist_mu4_343_576"] < 1.0e-4
        ),
        "g02_gcm_rgm_operator_and_bound_equivalence": bool(
            fine_gcm["max_n_op_diff"] < 1.0e-6
            and fine_gcm["max_v_ex_op_diff"] < (3.0e-3 if smoke else 1.0e-3)
            and block_a["fine_gcm_diff_mev"] < 0.015
        ),
        "g03_fm6d_norm_and_quadrature_convergence": bool(
            abs(norm6_chk_finest - 1.0) < 1.0e-3
            and abs(rho5_int_finest - 5.0) < 1.0e-3
            and drift_6d < 2.0e-3
        ),
        "g04_rgm_3grid_bound_convergence": bool(
            1.75 <= p_be_rgm <= 2.30 and 1.75 <= p_li_rgm <= 2.30
        ),
        "g05_wildermuth_1node_and_3nf_spin_orbit_restoration": bool(
            hv_m["nodes_be7_32"] == 1
            and tc_m["nodes_be7_32"] == 1
            and hv_m["ovlp_0p_be7"] < 1.0e-10
            and hv_m["dso_be7_mev"] >= 0.40
            and tc_m["dso_be7_mev"] >= 0.40
            and hv_m["dso_li7_mev"] >= 0.40
        ),
        "g06_ng169b_unscreened_collapse_and_2n_so_compression": bool(
            uns_m["e_be7_32_mev"] < -40.0
            and two_m["dso_be7_mev"] < 0.22
            and two_m["dso_be7_mev"] < 0.45 * hv_m["dso_be7_mev"]
        ),
        "g07_hankel_unitarity_and_3grid_s34_convergence": bool(
            block_c["max_im_tan_delta"] < 1.0e-11 and 1.75 <= p_s34_20 <= 2.30
        ),
        "g08_repulsive_pauli_phase_and_off_resonant_slope": bool(
            block_c["half_vmd_delta0_20_rad"] < 0.0
            and block_c["half_vmd_delta0_500_rad"] < 0.0
            and block_c["half_vmd_s34_100_kevb"] < block_c["half_vmd_s34_20_kevb"]
            and block_c["half_vmd_s34_500_kevb"] < block_c["half_vmd_s34_20_kevb"]
        ),
        "g09_ng169a_parity_blind_2s_intruder_eliminated": bool(
            ng169a_peak_ratio > 2.5 and rgm_peak_ratio <= 1.05
        ),
        "g10_zero_param_anc_and_s34_solar_fusion_enclosure": bool(
            hv_m["c_anc2_be7_tot"] <= imp["BE7_C_ANC_TOT_EXP_FM_INV"] <= tc_m["c_anc2_be7_tot"]
            and block_c["half_vmd_s34_0_kevb"] <= imp["S34_0_EXP_KEVB"] <= block_c["top_core_s34_0_kevb"]
        ),
        "g11_irk4_4th_order_bbn_closure": bool(
            3.70 <= bbn_mid["p_irk4"] <= 4.25
            and 0.245 <= bbn_mid["yp"] <= 0.249
            and 2.45e-5 <= bbn_mid["d_over_h"] <= 2.62e-5
            and 2.80e-10 <= bbn_mid["li7_over_h"] <= 6.20e-10
        ),
        "g12_all_arrays_finite_and_sha256_recorded": bool(
            all_finite and len(arrays) >= 14 and len(ckpt_sha256) == 64 and ckpt_bytes > 10_000
        ),
    }

    if _HAS_TORCH and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_model = torch.cuda.get_device_name(0)
        comp_cap = f"{props.major}.{props.minor}"
        tot_vram = round(props.total_memory / (1024**3), 3)
        peak_vram = round(torch.cuda.max_memory_allocated(bk.device) / (1024**3), 3)
        torch_ver = torch.__version__
        cuda_ver = torch.version.cuda
    else:
        gpu_model = f"CPU ({platform.processor() or 'x86_64'})"
        comp_cap = "cpu"
        tot_vram = 0.0
        peak_vram = 0.0
        torch_ver = torch.__version__ if _HAS_TORCH else "numpy-cpu-smoke"
        cuda_ver = "none"

    summary: Dict[str, Any] = {
        "job_id": imp["JOB_ID"],
        "frontier_id": imp["FRONTIER_ID"],
        "round": imp["ROUND"],
        "status": "PASS" if all(gates.values()) else "FAIL_GATE",
        "smoke_mode": bool(smoke),
        "git_commit_ref": imp["GIT_COMMIT_REF"],
        "gpu_model": gpu_model,
        "compute_capability": comp_cap,
        "total_vram_gb": tot_vram,
        "peak_vram_gb": peak_vram,
        "fp_precision": "float64/complex128",
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "python_version": platform.python_version(),
        "total_wall_seconds": round(time.perf_counter() - t_all0, 2),
        "output_dir": str(out_dir),
        "grids": {
            "rgm_grids": list(rgm_grids),
            "gcm_grids": list(gcm_grids),
            "nq_6d_grids": list(nq_grids),
            "bbn_irk4_grids": list(bbn_grids),
            "n_e_continuum": len(e_kev_grid),
        },
        "sha256_checkpoint_hashes": {ckpt_name: ckpt_sha256},
        "checkpoint_bytes": ckpt_bytes,
        "n_checkpoint_arrays": len(arrays),
        "gates": gates,
        "observables": {
            "pure_bu_and_quarantined_p4": {
                "skyrme_b1_3_4_scales": {
                    "r1_eq_fm": float(r1_eq),
                    "r3_top_fm": float(r3_top),
                    "r4_top_fm": float(r4_top),
                    "r3_half_vmd_fm": float(fine_pot_hv["r3_v"]),
                    "r4_half_vmd_fm": float(fine_pot_hv["r4_v"]),
                    "b0_half_vmd_fm": float(fine_pot_hv["b0"]),
                    "b0_top_core_fm": float(fine_pot_tc["b0"]),
                    "xi_so_alpha_hv_mev": float(fine_pot_hv["xi_so_alpha"]),
                    "xi_so_alpha_tc_mev": float(fine_pot_tc["xi_so_alpha"]),
                },
                "block_a_s7_slater_gcm_rgm_equivalence": block_a,
                "block_b_6d_fm_2pi_3nf_and_5ch_rgm_bound_states": block_b,
                "block_c_hankel_rgm_continuum_s34_ng169a_and_irk4_bbn": block_c,
            }
        },
    }

    out_json = out_dir / "f09_a7_nonlocal_rgm_3nf_summary.json"
    json_str = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    out_json.write_text(json_str, encoding="utf-8")
    if not smoke and Path("/content").is_dir() and out_dir != Path("/content"):
        Path("/content/f09_a7_nonlocal_rgm_3nf_summary.json").write_text(json_str, encoding="utf-8")

    print(
        json.dumps(
            {
                "status": summary["status"],
                "gpu_model": gpu_model,
                "smoke_mode": smoke,
                "wall_sec": summary["total_wall_seconds"],
                "peak_vram_gb": peak_vram,
                "ckpt_sha256": ckpt_sha256,
                "ckpt_bytes": ckpt_bytes,
                "n_gates_true": sum(1 for v in gates.values() if v),
                "n_gates_total": len(gates),
                "failed_gates": [k for k, v in gates.items() if not v],
            },
            indent=2,
        ),
        flush=True,
    )
    if summary["status"] != "PASS":
        raise SystemExit(1)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier F-09 7-Nucleon RGM/GCM + 6D FM 3NF Runner")
    parser.add_argument("--smoke", action="store_true", help="Run fast reduced-grid smoke verification")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/f09_a7_nonlocal_rgm_3nf"))
    args, _unknown = parser.parse_known_args()
    run_f09_pipeline(smoke=args.smoke, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
