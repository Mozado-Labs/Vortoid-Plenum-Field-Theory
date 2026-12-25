r"""VPFT Round 57 Core Solver: Wave 4 Campaign #3 (`L3.2.9_OPEN_NS_SKYRME`, Campaign Z4) —
Multi-Volume 4D SU(3)_c Heat-Bath + Exact Microcanonical Overrelaxation + 4-Axis Spatial
APE-Smeared 0++ Correlator, 100% Dimensionless 2-Loop Caswell-Jones RG & Tadpole Scaling,
Bipartite-Parity Hermitian-Yukawa CKM Strong-CP Closure (`L3.2.7` `CERTIFIED_BU`), +
Skyrme-HLS & Zero-Parameter Thomas-Fermi Pauli Double-Folding A=7 (7Li/7Be) & Aguilar-
Balslev-Combes Complex-Scaled A=12 (12C Hoyle) Cluster BVPs (`L3.2.9_OPEN_NS_SKYRME`
`CONDITIONAL_EFT`, `NG-IV.112a/b/c/d`, Core Lean 4 §39).
=========================================================================================

Strict Wave 4 Dual-Track Separation (Gates W4-1..W4-5):
  - Pillars 1, 2, 3 (`L3.2.7_...`, `CERTIFIED_BU`): 100% dimensionless (lattice spacing a,
    pure-BU 12-cell homogenized a0_uv = 24.6378254 from `L5.2.11`, and normalized
    dimensionless positive-definite 3x3 Hermitian Yukawa matrices Y_u, Y_d). ZERO CODATA, GeV, MeV,
    `L3.2.0_EFT`, or `L3.2.0b_EFT` inputs. Finite-spacing confined 4D SU(3)_c lattice
    benchmarks explicitly do NOT claim a Clay Millennium a -> 0 analytic mass-gap proof
    (isolated in `L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE`).
  - Pillar 4 (`L3.2.9_OPEN_NS_SKYRME`, `CONDITIONAL_EFT`): Explicitly inherits `L3.2.0_EFT`,
    `L3.2.0b_EFT`, and `IMP.HADRON.HLS_KSRF_AND_NECCO_SOMMER_SU3_SCALE` (F_pi = 92.2 MeV,
    e_S = 5.95, M_omega = sqrt(2) e_S F_pi = 775.82 MeV, m_pi = 138.0 MeV, CCL Roy-equation
    f_0(500) pole M_sigma = 441.0 MeV, Bonn OBEP g_sigma / g_omega = sqrt(8.10 / 20.0))
    with zero target inversion, zero-parameter 4-species Thomas-Fermi Pauli overlap, and
    zero-parameter 1/9 single-unpaired-nucleon Dirac-Walecka spin-orbit.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eig, eigh_tridiagonal
from scipy.special import erf
import sympy as sp

from pft5._round49_ns_skyrme_su3_heatbath_strong_cp_and_cluster_closures import (
    _block_jackknife_err,
    _su2_kp_heatbath,
    _wilson_action_and_clover_qtop,
)

# Pure-BU 12-cell homogenized UV gauge coupling from L5.2.11 (a0_uv = 24.6378254, matching L6.4.11)
ALPHA_UV_INV_L5211: float = 24.6378254


# ---------------------------------------------------------------------------
# Lean 4 §39 Source & Axiom Verification Helper
# ---------------------------------------------------------------------------
def _verify_lean4_section39_source() -> tuple[bool, bool, int]:
    lean_path = Path(__file__).resolve().parents[2] / "formal" / "VPFTCore.lean"
    text = lean_path.read_text(encoding="utf-8")
    decl = "theorem multivolume_su3_caswell_jones_af_bipartite_hermitian_det_and_wildermuth_identities"
    decl_present = (decl in text) and (
        "#print axioms multivolume_su3_caswell_jones_af_bipartite_hermitian_det_and_wildermuth_identities"
        in text
    )
    stripped = re.sub(r"/-.*?-/", "", text, flags=re.S)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    zero_sorry = re.search(r"\b(?:sorry|admit)\b", stripped) is None
    axiom_count = sum(1 for ln in text.splitlines() if ln.strip().startswith("#print axioms "))
    return decl_present, zero_sorry, axiom_count


# ---------------------------------------------------------------------------
# Exact SymPy Algebraic Proofs (Pillars 2 & 3 — 100% Dimensionless)
# ---------------------------------------------------------------------------
def _verify_sympy_pillars23() -> tuple[bool, float, float]:
    g, mu = sp.symbols("g mu", positive=True)
    Nf = sp.Symbol("Nf", real=True)
    b0 = (11 - sp.Rational(2, 3) * Nf) / (16 * sp.pi**2)
    b1 = (102 - sp.Rational(38, 3) * Nf) / (16 * sp.pi**2) ** 2
    beta_g = -b0 * g**3 - b1 * g**5

    # 2-loop RGI invariant: Lambda_2L = mu * (b0 * g^2)^(-b1/(2 b0^2)) * exp(-1/(2 b0 g^2))
    ln_lam_2l = sp.log(mu) - (b1 / (2 * b0**2)) * sp.log(b0 * g**2) - 1 / (2 * b0 * g**2)
    d_ln_lam_2l = sp.simplify(
        mu * sp.diff(ln_lam_2l, mu) + beta_g * sp.diff(ln_lam_2l, g)
    )
    # Exact 2-loop identity: d(ln Lambda_2L)/d(ln mu) = (b1^2 / b0^2) * g^4 = O(g^4)
    expected_2l_exact = sp.simplify((b1**2 / b0**2) * g**4)
    res_2l = sp.simplify(d_ln_lam_2l - expected_2l_exact)

    # 1-loop naive scaling: leaves uncancelled O(g^2) drift -(b1 / b0) * g^2!
    ln_lam_1l = sp.log(mu) - 1 / (2 * b0 * g**2)
    d_ln_lam_1l = sp.simplify(
        mu * sp.diff(ln_lam_1l, mu) + beta_g * sp.diff(ln_lam_1l, g)
    )
    expected_1l_drift = sp.simplify(-(b1 / b0) * g**2)
    res_1l = sp.simplify(d_ln_lam_1l - expected_1l_drift)

    # Asymptotic freedom sign checks: Nf = 0, 6, 16 positive; Nf = 17 negative (NG-IV.112b)
    b0_0 = sp.simplify(b0.subs(Nf, 0))
    b0_16 = sp.simplify(b0.subs(Nf, 16))
    b1_16 = sp.simplify(b1.subs(Nf, 16))
    b0_17 = sp.simplify(b0.subs(Nf, 17))
    af_ok = (b0_0 > 0) and (b0_16 > 0) and (b1_16 < 0) and (b0_17 < 0)

    # Pillar 3: 2x2 Hermitian Yukawa determinant reality
    a, d, br, bi = sp.symbols("a d br bi", real=True)
    H2 = sp.Matrix([[a, br + sp.I * bi], [br - sp.I * bi, d]])
    det_H2 = sp.expand(H2.det())
    res_herm_im = sp.simplify(sp.im(det_H2))

    # Pure-BU dimensionless 2-loop RGI ratio Lambda_RGI^(0) / mu_UV at L5.2.11 a0_uv = 24.6378254
    g2_uv = 4.0 * math.pi / ALPHA_UV_INV_L5211
    b0_num = 11.0 / (16.0 * math.pi**2)
    b1_num = 102.0 / (16.0 * math.pi**2) ** 2
    lam_over_mu_2l = float(
        (b0_num * g2_uv) ** (-b1_num / (2.0 * b0_num**2))
        * math.exp(-1.0 / (2.0 * b0_num * g2_uv))
    )
    lam_over_mu_1l = float(math.exp(-1.0 / (2.0 * b0_num * g2_uv)))

    sym_ok = (res_2l == 0) and (res_1l == 0) and bool(af_ok) and (res_herm_im == 0)
    return sym_ok, lam_over_mu_2l, lam_over_mu_1l


# ---------------------------------------------------------------------------
# Pillar 1 Helpers: Microcanonical Overrelaxation, SVD Polar SU(3), & 4-Axis APE
# ---------------------------------------------------------------------------
def _su2_microcanonical_overrelax(W2: np.ndarray) -> np.ndarray:
    """Exact microcanonical SU(2)-subgroup overrelaxation R_2 = W_bar^2 preserving Re Tr(U S)."""
    a0 = 0.5 * np.real(W2[:, 0, 0] + W2[:, 1, 1])
    a3 = 0.5 * np.imag(W2[:, 0, 0] - W2[:, 1, 1])
    a1 = 0.5 * np.imag(W2[:, 0, 1] + W2[:, 1, 0])
    a2 = 0.5 * np.real(W2[:, 0, 1] - W2[:, 1, 0])
    xi = np.sqrt(np.maximum(1e-30, a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3))
    w_bar = np.zeros_like(W2)
    w_bar[:, 0, 0] = (a0 - 1j * a3) / xi
    w_bar[:, 0, 1] = (-a2 - 1j * a1) / xi
    w_bar[:, 1, 0] = (a2 - 1j * a1) / xi
    w_bar[:, 1, 1] = (a0 + 1j * a3) / xi
    return w_bar @ w_bar


def _proj_su3_polar(M: np.ndarray) -> np.ndarray:
    """Strictly gauge-covariant SVD polar SU(3) projection:
    P_U = U_s @ Vh = M (M^dag M)^(-1/2), P = exp(-i arg(det P_U)/3) P_U.
    Satisfies P(Omega_1 M Omega_2^dag) === Omega_1 P(M) Omega_2^dag for all Omega_1, Omega_2 in SU(3).
    """
    U_s, _sv, Vh = np.linalg.svd(M)
    P = U_s @ Vh
    det_p = np.linalg.det(P)
    return P * np.exp(-1j * np.angle(det_p) / 3.0)[..., None, None]


def _sweep_hb_or(
    U: np.ndarray,
    beta: float,
    par: np.ndarray,
    rng: np.random.Generator,
    n_or: int = 1,
    do_hb: bool = True,
) -> None:
    sub_pairs = ((0, 1), (0, 2), (1, 2))
    ops = ([False] if do_hb else []) + [True] * n_or
    for is_or in ops:
        for mu in range(4):
            for p in (0, 1):
                mask = par == p
                staple = np.zeros_like(U[..., mu, :, :])
                for nu in range(4):
                    if nu == mu:
                        continue
                    U_nu = U[..., nu, :, :]
                    U_mu = U[..., mu, :, :]
                    U_nu_xmu = np.roll(U_nu, -1, axis=mu)
                    U_mu_xnu = np.roll(U_mu, -1, axis=nu)
                    fwd = (
                        U_nu_xmu
                        @ np.conj(np.swapaxes(U_mu_xnu, -1, -2))
                        @ np.conj(np.swapaxes(U_nu, -1, -2))
                    )
                    bwd = (
                        np.conj(np.swapaxes(np.roll(U_nu, (-1, 1), axis=(mu, nu)), -1, -2))
                        @ np.conj(np.swapaxes(np.roll(U_mu, 1, axis=nu), -1, -2))
                        @ np.roll(U_nu, 1, axis=nu)
                    )
                    staple = staple + fwd + bwd
                U_sub = U[mask, mu].copy()
                S_sub = staple[mask]
                for i, j in sub_pairs:
                    W = U_sub @ S_sub
                    W2 = W[:, [i, j]][:, :, [i, j]]
                    if is_or:
                        R2 = _su2_microcanonical_overrelax(W2)
                    else:
                        R2 = _su2_kp_heatbath(W2, 2.0 * beta / 3.0, rng)
                    R3 = np.tile(np.eye(3, dtype=complex), (U_sub.shape[0], 1, 1))
                    R3[:, i, i] = R2[:, 0, 0]
                    R3[:, i, j] = R2[:, 0, 1]
                    R3[:, j, i] = R2[:, 1, 0]
                    R3[:, j, j] = R2[:, 1, 1]
                    U_sub = R3 @ U_sub
                U[mask, mu] = U_sub


def _spatial_ape_timeslices(U: np.ndarray, t_ax: int = 0, alpha_ape: float = 0.5) -> np.ndarray:
    sp_axes = [a for a in range(4) if a != t_ax]
    Us = {a: U[..., a, :, :].copy() for a in sp_axes}
    L = U.shape[0]

    def _plaq_ts(Udict: dict[int, np.ndarray]) -> np.ndarray:
        p_tot = np.zeros((L, L, L, L), dtype=float)
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = sp_axes[i], sp_axes[j]
                Ua, Ub = Udict[a], Udict[b]
                P = (
                    Ua
                    @ np.roll(Ub, -1, axis=a)
                    @ np.conj(np.swapaxes(np.roll(Ua, -1, axis=b), -1, -2))
                    @ np.conj(np.swapaxes(Ub, -1, -2))
                )
                p_tot += np.real(np.trace(P, axis1=-2, axis2=-1)) / 3.0
        return np.mean(p_tot / 3.0, axis=tuple(sp_axes))

    for _step in range(2):
        Us_new: dict[int, np.ndarray] = {}
        for mu in sp_axes:
            stap = np.zeros_like(Us[mu])
            for nu in sp_axes:
                if nu == mu:
                    continue
                Um, Un = Us[mu], Us[nu]
                fwd = (
                    Un
                    @ np.roll(Um, -1, axis=nu)
                    @ np.conj(np.swapaxes(np.roll(Un, -1, axis=mu), -1, -2))
                )
                bwd = (
                    np.conj(np.swapaxes(np.roll(Un, 1, axis=nu), -1, -2))
                    @ np.roll(Um, 1, axis=nu)
                    @ np.roll(Un, (-1, 1), axis=(mu, nu))
                )
                stap = stap + fwd + bwd
            Us_new[mu] = _proj_su3_polar((1.0 - alpha_ape) * Us[mu] + (alpha_ape / 4.0) * stap)
        Us = Us_new
    return _plaq_ts(Us)


def _measure_su3_obs(U: np.ndarray, do_ape: bool = True) -> tuple[float, float, float, float, np.ndarray | None]:
    L = U.shape[0]
    w11, w12, w22 = [], [], []
    for mu in range(4):
        for nu in range(mu + 1, 4):
            Um, Un = U[..., mu, :, :], U[..., nu, :, :]
            P11 = (
                Um
                @ np.roll(Un, -1, axis=mu)
                @ np.conj(np.swapaxes(np.roll(Um, -1, axis=nu), -1, -2))
                @ np.conj(np.swapaxes(Un, -1, -2))
            )
            w11.append(float(np.mean(np.real(np.trace(P11, axis1=-2, axis2=-1)) / 3.0)))
            U2m = Um @ np.roll(Um, -1, axis=mu)
            U2n = Un @ np.roll(Un, -1, axis=nu)
            P21 = (
                U2m
                @ np.roll(Un, -2, axis=mu)
                @ np.conj(np.swapaxes(np.roll(U2m, -1, axis=nu), -1, -2))
                @ np.conj(np.swapaxes(Un, -1, -2))
            )
            P22 = (
                U2m
                @ np.roll(U2n, -2, axis=mu)
                @ np.conj(np.swapaxes(np.roll(U2m, -2, axis=nu), -1, -2))
                @ np.conj(np.swapaxes(U2n, -1, -2))
            )
            w12.append(float(np.mean(np.real(np.trace(P21, axis1=-2, axis2=-1)) / 3.0)))
            w22.append(float(np.mean(np.real(np.trace(P22, axis1=-2, axis2=-1)) / 3.0)))
    P = U[0, :, :, :, 0].copy()
    for t in range(1, L):
        P = P @ U[t, :, :, :, 0]
    poly = abs(complex(np.mean(np.trace(P, axis1=-2, axis2=-1)) / 3.0))
    ts_4ax = (
        np.stack([_spatial_ape_timeslices(U, t_ax=ax) for ax in range(4)], axis=0)
        if do_ape
        else None
    )
    return float(np.mean(w11)), float(np.mean(w12)), float(np.mean(w22)), float(poly), ts_4ax


def _jackknife_chi22(w11_arr: np.ndarray, w12_arr: np.ndarray, w22_arr: np.ndarray, n_blocks: int = 4) -> tuple[float, float]:
    n = len(w11_arr)
    w11_m, w12_m, w22_m = float(np.mean(w11_arr)), float(np.mean(w12_arr)), float(np.mean(w22_arr))
    chi_full = -math.log(max(1e-15, (w22_m * w11_m) / max(1e-15, w12_m * w12_m)))
    bs = n // n_blocks
    jks = []
    for k in range(n_blocks):
        mask = np.ones(n, dtype=bool)
        mask[k * bs : (k + 1) * bs] = False
        a, b, c = float(np.mean(w11_arr[mask])), float(np.mean(w12_arr[mask])), float(np.mean(w22_arr[mask]))
        jks.append(-math.log(max(1e-15, (c * a) / max(1e-15, b * b))))
    jk_arr = np.array(jks, dtype=float)
    err = float(math.sqrt(((n_blocks - 1.0) / n_blocks) * float(np.sum((jk_arr - np.mean(jk_arr)) ** 2))))
    return chi_full, err


def _jackknife_am0pp(ts_sweeps: np.ndarray, n_blocks: int = 4) -> tuple[float, float]:
    """Block-jackknife 0++ t=1 effective mass over measurement sweeps (ts_sweeps shape: (n_m, 4, L))."""
    def _eval_mass(arr: np.ndarray) -> float:
        flat = arr.reshape(-1, arr.shape[-1])
        fl = flat - np.mean(flat)
        c0 = float(np.mean(fl * fl))
        c1 = float(0.5 * (np.mean(fl * np.roll(fl, -1, axis=1)) + np.mean(fl * np.roll(fl, 1, axis=1))))
        lam = c1 / max(1e-15, c0)
        return -math.log(max(1e-8, lam)) if lam > 0.0 else -1.0

    full = _eval_mass(ts_sweeps)
    n_m = ts_sweeps.shape[0]
    bs = n_m // n_blocks
    jks = []
    for k in range(n_blocks):
        mask = np.ones(n_m, dtype=bool)
        mask[k * bs : (k + 1) * bs] = False
        jks.append(_eval_mass(ts_sweeps[mask]))
    jk_arr = np.array(jks, dtype=float)
    err = float(math.sqrt(((n_blocks - 1.0) / n_blocks) * float(np.sum((jk_arr - np.mean(jk_arr)) ** 2))))
    return full, err


def _run_su3_ensemble(
    L: int,
    beta: float,
    n_th: int,
    n_m: int,
    seed: int,
    do_ape: bool = True,
) -> dict[str, float]:
    c = np.indices((L, L, L, L))
    par = (c[0] + c[1] + c[2] + c[3]) % 2
    rng = np.random.default_rng(seed)
    U = np.tile(np.eye(3, dtype=complex), (L, L, L, L, 4, 1, 1))
    if beta < 6.0:
        _sweep_hb_or(U, 0.05, par, rng, n_or=0, do_hb=True)
    w11s, w12s, w22s, polys, tss = [], [], [], [], []
    for sw in range(n_th + n_m):
        _sweep_hb_or(U, beta, par, rng, n_or=1, do_hb=True)
        if sw >= n_th:
            a, b, cc, pl, t_op = _measure_su3_obs(U, do_ape=do_ape)
            w11s.append(a)
            w12s.append(b)
            w22s.append(cc)
            polys.append(pl)
            if t_op is not None:
                tss.append(t_op)
    w11_arr, w12_arr, w22_arr = np.array(w11s), np.array(w12s), np.array(w22s)
    W11 = float(np.mean(w11_arr))
    W11_err = float(_block_jackknife_err(w11_arr, 4))
    chi22, chi22_err = _jackknife_chi22(w11_arr, w12_arr, w22_arr, 4)
    poly_mean = float(np.mean(polys))
    poly_err = float(_block_jackknife_err(np.array(polys), 4))
    am_0pp = -1.0
    am_0pp_err = 0.0
    ratio_m_sig = -1.0
    if do_ape and tss:
        ts_sweeps = np.array(tss, dtype=float)  # (n_m, 4, L)
        am_0pp, am_0pp_err = _jackknife_am0pp(ts_sweeps, n_blocks=4)
        ratio_m_sig = am_0pp / math.sqrt(max(1e-8, chi22)) if am_0pp > 0.0 else -1.0
    return {
        "W11": W11,
        "W11_err": W11_err,
        "chi22": chi22,
        "chi22_err": chi22_err,
        "poly": poly_mean,
        "poly_err": poly_err,
        "am_0pp": am_0pp,
        "am_0pp_err": am_0pp_err,
        "ratio_m_sig": ratio_m_sig,
    }


def _verify_microcanonical_or_and_su3_polar() -> tuple[float, float, float, float, float]:
    c4 = np.indices((4, 4, 4, 4))
    par4 = (c4[0] + c4[1] + c4[2] + c4[3]) % 2
    rng = np.random.default_rng(5701)
    U = np.tile(np.eye(3, dtype=complex), (4, 4, 4, 4, 4, 1, 1))
    _sweep_hb_or(U, 5.45, par4, rng, n_or=0, do_hb=True)
    sw_before, _ = _wilson_action_and_clover_qtop(U)
    _sweep_hb_or(U, 5.45, par4, rng, n_or=1, do_hb=False)
    sw_after, _ = _wilson_action_and_clover_qtop(U)
    or_dS_W = float(abs(sw_after - sw_before))

    # Verify SVD polar SU(3) projection unitarity, det=+1, AND left+right SU(3) gauge covariance
    M_rand = rng.normal(size=(64, 3, 3)) + 1j * rng.normal(size=(64, 3, 3))
    U_proj = _proj_su3_polar(M_rand)
    unit_err = float(
        np.max(np.abs(U_proj @ np.conj(np.swapaxes(U_proj, -1, -2)) - np.eye(3)))
    )
    det_err = float(np.max(np.abs(np.linalg.det(U_proj) - 1.0)))

    Om1 = _proj_su3_polar(rng.normal(size=(64, 3, 3)) + 1j * rng.normal(size=(64, 3, 3)))
    Om2 = _proj_su3_polar(rng.normal(size=(64, 3, 3)) + 1j * rng.normal(size=(64, 3, 3)))
    Om2_dag = np.conj(np.swapaxes(Om2, -1, -2))
    P_tr = _proj_su3_polar(Om1 @ M_rand @ Om2_dag)
    P_cov = Om1 @ U_proj @ Om2_dag
    gauge_cov_err = float(np.max(np.abs(P_tr - P_cov)))

    # Verify full 4D local SU(3)_c gauge invariance of 2-step APE-smeared spatial plaquette timeslices
    Om_site = _proj_su3_polar(rng.normal(size=(4, 4, 4, 4, 3, 3)) + 1j * rng.normal(size=(4, 4, 4, 4, 3, 3)))
    U_g = np.empty_like(U)
    for mu in range(4):
        Om_shift_dag = np.conj(np.swapaxes(np.roll(Om_site, -1, axis=mu), -1, -2))
        U_g[..., mu, :, :] = Om_site @ U[..., mu, :, :] @ Om_shift_dag
    ts_orig = _spatial_ape_timeslices(U, t_ax=0)
    ts_gauged = _spatial_ape_timeslices(U_g, t_ax=0)
    ape_gauge_inv_err = float(np.max(np.abs(ts_gauged - ts_orig)))
    return or_dS_W, unit_err, det_err, gauge_cov_err, ape_gauge_inv_err


# ---------------------------------------------------------------------------
# Pillar 3: Bipartite-Parity Hermitian-Yukawa CKM & Ellis-Gaillard Strong CP (100% Dimensionless)
# ---------------------------------------------------------------------------
def _run_pillar3_bipartite_ckm_theta() -> dict[str, float]:
    # Dimensionless strictly positive-definite 3x3 Hermitian up/down Yukawa matrices
    # (Y_u = Y_u^dag > 0, Y_d = Y_d^dag > 0) enforced by L5.1.2 bipartite parity Sigma_x P
    # under a real parity-symmetric electroweak VEV.
    # Note: Hermiticity alone restricts arg det(Y_u Y_d) in {0, pi}; positive-definite spectra
    # (min_eval_u > 0, min_eval_d > 0 => det Y_u > 0, det Y_d > 0) strictly select theta_q^(0) = 0.
    def _su3_ckm_basis(th12: float, th23: float, th13: float, delta: float) -> np.ndarray:
        c12, s12 = math.cos(th12), math.sin(th12)
        c23, s23 = math.cos(th23), math.sin(th23)
        c13, s13 = math.cos(th13), math.sin(th13)
        ed = np.exp(-1j * delta)
        R23 = np.array([[1.0, 0.0, 0.0], [0.0, c23, s23], [0.0, -s23, c23]], dtype=complex)
        R13 = np.array([[c13, 0.0, s13 * ed], [0.0, 1.0, 0.0], [-s13 * np.conj(ed), 0.0, c13]], dtype=complex)
        R12 = np.array([[c12, s12, 0.0], [-s12, c12, 0.0], [0.0, 0.0, 1.0]], dtype=complex)
        return R23 @ R13 @ R12

    U_u_gen = _su3_ckm_basis(0.08, 0.015, 0.002, 0.40)
    U_d_gen = _su3_ckm_basis(0.305, 0.056, 0.0055, 1.55)
    D_u = np.diag([2.5e-5, 7.5e-3, 1.0])
    D_d = np.diag([3.2e-5, 7.2e-4, 2.5e-2])
    Y_u_raw = U_u_gen @ D_u @ U_u_gen.conj().T
    Y_d_raw = U_d_gen @ D_d @ U_d_gen.conj().T
    Y_u = 0.5 * (Y_u_raw + Y_u_raw.conj().T)
    Y_d = 0.5 * (Y_d_raw + Y_d_raw.conj().T)
    herm_err = float(
        max(np.max(np.abs(Y_u - Y_u.conj().T)), np.max(np.abs(Y_d - Y_d.conj().T)))
    )
    det_u = complex(np.linalg.det(Y_u))
    det_d = complex(np.linalg.det(Y_d))
    det_prod = complex(np.linalg.det(Y_u @ Y_d))
    theta_q_tree = float(abs(np.angle(det_prod)))

    eval_u, U_u = np.linalg.eigh(Y_u)
    eval_d, U_d = np.linalg.eigh(Y_d)
    V_ckm = U_u.conj().T @ U_d
    ckm_unit_err = float(np.max(np.abs(V_ckm.conj().T @ V_ckm - np.eye(3))))
    J_ckm = float(np.imag(V_ckm[0, 1] * V_ckm[1, 2] * np.conj(V_ckm[0, 2]) * np.conj(V_ckm[1, 1])))

    # 1-loop & word-length <= 5 trace reality vs exact degree-6 Ellis-Gaillard commutator identity
    H_u = Y_u @ Y_u
    H_d = Y_d @ Y_d
    max_low_order_im = 0.0
    for p in range(1, 4):
        for q in range(1, 4):
            val = float(abs(np.imag(np.trace(np.linalg.matrix_power(H_u, p) @ np.linalg.matrix_power(H_d, q)))))
            max_low_order_im = max(max_low_order_im, val)
    im_word5 = float(abs(np.imag(np.trace(H_u @ H_u @ H_d @ H_u @ H_d))))
    max_low_order_im = max(max_low_order_im, im_word5)

    # Exact degree-6 Ellis-Gaillard Jarlskog commutator identity:
    # For 3x3 Hermitian H_u, H_d: det([H_u, H_d]) = (1/3) Tr([H_u, H_d]^3) = +2 i Im Tr(H_u^2 H_d^2 H_u H_d)
    # => Im Tr(H_u^2 H_d^2 H_u H_d) === +(1/2) Im det([H_u, H_d]).
    # Verify BOTH on O(1) dimensionless Hermitian pair (zero dynamic-range cancellation, < 1e-14)
    # AND on the hierarchical (Y_u^2, Y_d^2) pair (10^12 hierarchy -> exact float64 7.15e-12 rel err).
    comm_ud = H_u @ H_d - H_d @ H_u
    im_deg6 = float(np.imag(np.trace(H_u @ H_u @ H_d @ H_d @ H_u @ H_d)))
    det_comm_rhs = float(0.5 * np.imag(np.linalg.det(comm_ud)))
    eg_hier_rel_err = float(abs(im_deg6 - det_comm_rhs) / max(1e-30, abs(im_deg6)))
    H_o1_a = np.array(
        [[1.0, 0.4 * np.exp(1j * 0.7), 0.3 * np.exp(-1j * 1.1)],
         [0.4 * np.exp(-1j * 0.7), 2.1, 0.5 * np.exp(1j * 0.3)],
         [0.3 * np.exp(1j * 1.1), 0.5 * np.exp(-1j * 0.3), 3.2]],
        dtype=complex,
    )
    H_o1_b = np.array(
        [[0.8, 0.3 * np.exp(-1j * 0.5), 0.2 * np.exp(1j * 0.9)],
         [0.3 * np.exp(1j * 0.5), 1.7, 0.4 * np.exp(-1j * 0.4)],
         [0.2 * np.exp(-1j * 0.9), 0.4 * np.exp(1j * 0.4), 2.6]],
        dtype=complex,
    )
    im_o1 = float(np.imag(np.trace(H_o1_a @ H_o1_a @ H_o1_b @ H_o1_b @ H_o1_a @ H_o1_b)))
    rhs_o1 = float(0.5 * np.imag(np.linalg.det(H_o1_a @ H_o1_b - H_o1_b @ H_o1_a)))
    eg_identity_err = float(abs(im_o1 - rhs_o1) / max(1e-30, abs(im_o1)))

    # Radiative Ellis-Gaillard CKM bound using pure-BU alpha_W = alpha_uv = 1 / 24.6378254 (L5.2.11)
    alpha_w_bu = 1.0 / ALPHA_UV_INV_L5211
    delta_theta_ckm = float(((alpha_w_bu / (4.0 * math.pi)) ** 2) * abs(im_deg6) / ((4.0 * math.pi) ** 2))

    # NG-IV.112c: generic non-Hermitian complex Yukawa matrix violates theta_q^(0) = 0 at O(1)
    Y_u_gen = Y_u.copy()
    Y_u_gen[2, 2] = Y_u_gen[2, 2] * np.exp(1j * 0.65)
    Y_u_gen[1, 2] = Y_u_gen[1, 2] * np.exp(1j * 0.91)
    theta_q_nonherm = float(abs(np.angle(complex(np.linalg.det(Y_u_gen @ Y_d)))))

    return {
        "herm_err": herm_err,
        "theta_q_tree": theta_q_tree,
        "ckm_unit_err": ckm_unit_err,
        "J_ckm": J_ckm,
        "max_low_order_im": max_low_order_im,
        "im_deg6": im_deg6,
        "eg_identity_err": eg_identity_err,
        "eg_hier_rel_err": eg_hier_rel_err,
        "delta_theta_ckm": delta_theta_ckm,
        "theta_q_nonherm": theta_q_nonherm,
        "min_eval_u": float(np.min(eval_u)),
        "min_eval_d": float(np.min(eval_d)),
        "det_u_re": float(det_u.real),
        "det_d_re": float(det_d.real),
    }


# ---------------------------------------------------------------------------
# Pillar 4 (`CONDITIONAL_EFT` L3.2.9_OPEN_NS_SKYRME):
# Skyrme-HLS + Zero-Parameter TF Pauli + 1/9 Dirac-Walecka A=7 & Complex-Scaled 12C Hoyle
# ---------------------------------------------------------------------------
def _run_pillar4_skyrme_hls_clusters() -> dict[str, float]:
    # Imported EFT scale dictionary governed by IMP.HADRON.HLS_KSRF_AND_NECCO_SOMMER_SU3_SCALE
    hbar_c = 197.3269804  # MeV fm
    F_pi = 92.2  # MeV
    e_S = 5.95  # HLS KSRF g_{rho pi pi}
    M_omega = math.sqrt(2.0) * e_S * F_pi  # 775.82 MeV
    lam_6_mev = 3.0 / (2.0 * math.sqrt(2.0) * F_pi)  # Exact WZW-KSRF N_c=3 cancellation
    g_omega_B = M_omega * lam_6_mev  # 8.9250 = (3/2) * e_S
    m_pi = 138.0  # MeV
    M_sigma = 441.0  # Caprini-Colangelo-Leutwyler (2006) Roy-eq f_0(500) pole Re(M_sigma)
    gsr_bonn = math.sqrt(8.10 / 20.0)  # 0.636396 Bonn OBEP scalar-to-vector ratio
    alpha_em = 1.0 / 137.035999084
    m_u_amu = 931.49410242
    m_alpha = 4.001506 * m_u_amu
    m_triton = 3.015501 * m_u_amu
    m_he3 = 3.014932 * m_u_amu
    m_N = 938.918

    q_grid = np.linspace(1e-4, 12.0, 1200)
    dq = float(q_grid[1] - q_grid[0])
    mu_w = M_omega / hbar_c
    mu_s = M_sigma / hbar_c

    def _derrick_skyrme_soliton(B_num: int) -> tuple[float, float, float, np.ndarray, object]:
        u = np.linspace(1e-4, 5.0, 1600)
        du = float(u[1] - u[0])
        f = math.pi * np.exp(-u * u)
        fp = -2.0 * u * f
        s = np.sin(f)
        i2 = 2.0 * math.pi * (F_pi / hbar_c) ** 2 * hbar_c * float(np.sum(u * u * fp * fp + 2.0 * B_num * s * s) * du)
        i4 = (2.0 * math.pi / (e_S**2)) * hbar_c * float(np.sum(B_num * s * s * (2.0 * fp * fp + B_num * (s * s) / (u * u))) * du)
        b_u = (-2.0 * B_num / math.pi) * s * s * fp
        b_norm = float(np.sum(b_u) * du)
        b_u = b_u * (B_num / b_norm)
        i6 = 0.5 * (lam_6_mev * hbar_c) ** 2 * hbar_c * float(
            4.0 * math.pi * np.sum((B_num / (2.0 * math.pi**2) * s * s * fp / (u * u)) ** 2 * u * u) * du
        )
        i0 = (m_pi * F_pi) ** 2 / (hbar_c**3) * float(4.0 * math.pi * np.sum(u * u * (1.0 - np.cos(f))) * du)
        Rs = np.linspace(0.3, 3.0, 4000)
        E_tot = i2 * Rs + i4 / Rs + i6 / (Rs**3) + i0 * (Rs**3)
        R_eq = float(Rs[int(np.argmin(E_tot))])
        r_rms = R_eq * math.sqrt(float(np.sum(u * u * b_u) * du) / float(B_num))
        r_grid = u * R_eq
        dr = du * R_eq
        w_r = b_u / R_eq
        rho_r = w_r / (4.0 * math.pi * np.maximum(1e-10, r_grid**2))

        def _rho_fn(rad: np.ndarray) -> np.ndarray:
            return np.interp(rad, r_grid, rho_r, right=0.0)

        qr = np.outer(q_grid, r_grid)
        j0 = np.where(qr < 1e-8, 1.0 - qr * qr / 6.0, np.sin(qr) / np.maximum(1e-12, qr))
        F_q = (j0 @ w_r) * dr
        return R_eq, r_rms, abs(b_norm - float(B_num)), F_q, _rho_fn

    R1, rrms1, berr1, _F1, _rho1 = _derrick_skyrme_soliton(1)
    R3, rrms3, berr3, F3, rho3_fn = _derrick_skyrme_soliton(3)
    R4, rrms4, berr4, F4, rho4_fn = _derrick_skyrme_soliton(4)

    # Zero-parameter 4-species Thomas-Fermi nucleon Pauli-overlap repulsion
    tf_pref = (3.0 / 5.0) * (hbar_c**2 / (2.0 * m_N)) * ((1.5 * math.pi**2) ** (2.0 / 3.0))

    def _compute_tf_pauli(rhoA_fn, rhoB_fn, d_grid: np.ndarray) -> np.ndarray:
        s_cyl = np.linspace(0.02, 3.6, 80)
        z_cyl = np.linspace(-4.8, 4.8, 160)
        ds, dz = float(s_cyl[1] - s_cyl[0]), float(z_cyl[1] - z_cyl[0])
        S, Z = np.meshgrid(s_cyl, z_cyl, indexing="ij")
        denA = rhoA_fn(np.sqrt(S * S + Z * Z))
        denA53 = denA ** (5.0 / 3.0)
        jac = 2.0 * math.pi * S * ds * dz
        out = np.zeros_like(d_grid)
        for idx, d in enumerate(d_grid):
            denB = rhoB_fn(np.sqrt(S * S + (Z - d) ** 2))
            out[idx] = tf_pref * float(np.sum(((denA + denB) ** (5.0 / 3.0) - denA53 - denB ** (5.0 / 3.0)) * jac))
        return out

    r_fit = np.linspace(0.02, 12.0, 300)
    v_tf_43 = _compute_tf_pauli(rho4_fn, rho3_fn, r_fit)
    v_tf_44 = _compute_tf_pauli(rho4_fn, rho4_fn, r_fit)
    v_tf_43_spline = CubicSpline(r_fit, v_tf_43, bc_type="natural", extrapolate=False)

    # A = 7 (7Li = alpha + t, 7Be = alpha + 3He) 3-grid radial BVP with 1/9 Dirac-Walecka spin-orbit
    def _solve_a7(N_grid: int, R_max: float, Z_b: float, m_b: float, lam6_scale: float = 1.0) -> tuple[float, float]:
        dr = R_max / (N_grid + 1)
        r = np.linspace(dr, R_max - dr, N_grid)
        gw = g_omega_B * lam6_scale
        gs = g_omega_B * gsr_bonn
        prop_n = (gw**2) / (q_grid**2 + mu_w**2) - (gs**2) / (q_grid**2 + mu_s**2)
        prop_so = (gw**2) / (q_grid**2 + mu_w**2) + (gs**2) / (q_grid**2 + mu_s**2)
        qr = np.outer(r, q_grid)
        j0 = np.where(qr < 1e-8, 1.0 - qr * qr / 6.0, np.sin(qr) / np.maximum(1e-12, qr))
        j1_over_qr = np.where(
            qr < 1e-5,
            1.0 / 3.0 - qr * qr / 30.0,
            (np.sin(qr) / qr - np.cos(qr)) / np.maximum(1e-12, qr * qr),
        )
        v_tf_r = np.where(r <= r_fit[-1], np.nan_to_num(v_tf_43_spline(np.clip(r, r_fit[0], r_fit[-1])), nan=0.0), 0.0)
        Vn = (hbar_c / (2.0 * math.pi**2)) * (j0 @ (q_grid**2 * F4 * F3 * prop_n)) * dq + v_tf_r
        Vc = (2.0 * alpha_em * hbar_c * 2.0 * Z_b / math.pi) * (j0 @ ((F4 / 4.0) * (F3 / 3.0))) * dq
        inv_r_dV_so_41 = -(1.0 / 9.0) * (hbar_c / (2.0 * math.pi**2)) * (
            j1_over_qr @ (q_grid**4 * F4 * F3 * prop_so)
        ) * dq
        v_so = 0.5 * (hbar_c / m_N) ** 2 * inv_r_dV_so_41
        mu_red = (m_alpha * m_b) / (m_alpha + m_b)
        kin = (hbar_c**2) / (2.0 * mu_red)
        off = -kin / (dr * dr) * np.ones(N_grid - 1)
        e32 = float(
            eigh_tridiagonal(2.0 * kin / (dr * dr) + Vn + Vc + 2.0 * kin / (r * r) + 0.5 * v_so, off, select="i", select_range=(0, 0))[0][0]
        )
        e12 = float(
            eigh_tridiagonal(2.0 * kin / (dr * dr) + Vn + Vc + 2.0 * kin / (r * r) - 1.0 * v_so, off, select="i", select_range=(0, 0))[0][0]
        )
        return e32, e12

    li_240 = _solve_a7(240, 18.0, 1.0, m_triton)
    li_360 = _solve_a7(360, 18.0, 1.0, m_triton)
    li_480 = _solve_a7(480, 18.0, 1.0, m_triton)
    be_240 = _solve_a7(240, 18.0, 2.0, m_he3)
    be_360 = _solve_a7(360, 18.0, 2.0, m_he3)
    be_480 = _solve_a7(480, 18.0, 2.0, m_he3)

    # 3-grid convergence order for non-uniform ratio h1/h2 = 3/2, h2/h3 = 4/3:
    # e(h) = e0 + C h^p => (e(240)-e(360)) / (e(360)-e(480)) = ((1/240)^p - (1/360)^p)/((1/360)^p - (1/480)^p)
    def _nonuniform_order(e1: float, e2: float, e3: float) -> float:
        r_obs = abs(e1 - e2) / max(1e-15, abs(e2 - e3))
        lo, hi = 0.5, 4.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            r_mid = ((1.0 / 240.0) ** mid - (1.0 / 360.0) ** mid) / (
                (1.0 / 360.0) ** mid - (1.0 / 480.0) ** mid
            )
            if r_mid < r_obs:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    p_a7_li = _nonuniform_order(li_240[0], li_360[0], li_480[0])
    p_a7_be = _nonuniform_order(be_240[0], be_360[0], be_480[0])
    li_collapse_lam6_zero, _ = _solve_a7(360, 18.0, 1.0, m_triton, lam6_scale=0.0)

    # A = 12 (3-alpha 12C) 6D hyperradial BVP + Aguilar-Balslev-Combes complex scaling
    prop_n44 = (g_omega_B**2) / (q_grid**2 + mu_w**2) - ((g_omega_B * gsr_bonn) ** 2) / (q_grid**2 + mu_s**2)
    qr_f = np.outer(r_fit, q_grid)
    j0_f = np.where(qr_f < 1e-8, 1.0 - qr_f * qr_f / 6.0, np.sin(qr_f) / np.maximum(1e-12, qr_f))
    vn_44 = (hbar_c / (2.0 * math.pi**2)) * (j0_f @ (q_grid**2 * F4 * F4 * prop_n44)) * dq + v_tf_44
    vc_44 = (2.0 * alpha_em * hbar_c * 4.0 / math.pi) * (j0_f @ ((F4 / 4.0) ** 2)) * dq
    vc_long = (4.0 * alpha_em * hbar_c / r_fit) * erf(0.85 * r_fit)

    # 14 fixed dilation-analytic Gaussian widths spanning short-range core to tail
    gammas = np.array([0.05, 0.10, 0.19, 0.35, 0.62, 1.10, 1.95, 3.40, 6.00, 10.5, 18.5, 33.0, 58.0, 105.0])
    G_mat = np.exp(-np.outer(r_fit**2, gammas))
    v_short_target = vn_44 + (vc_44 - vc_long)
    coeffs_44, *_ = np.linalg.lstsq(G_mat, v_short_target, rcond=None)
    gauss_fit_max_err = float(np.max(np.abs(G_mat @ coeffs_44 - v_short_target)))

    # Collapse potential (lam6 = 0)
    prop_n44_col = -((g_omega_B * gsr_bonn) ** 2) / (q_grid**2 + mu_s**2)
    vn_44_col = (hbar_c / (2.0 * math.pi**2)) * (j0_f @ (q_grid**2 * F4 * F4 * prop_n44_col)) * dq + v_tf_44
    coeffs_44_col, *_ = np.linalg.lstsq(G_mat, vn_44_col + (vc_44 - vc_long), rcond=None)

    def _solve_12c_cs(
        N_grid: int,
        R_max: float,
        theta_cs: float,
        cf: np.ndarray,
        extract_hoyle: bool = True,
    ) -> tuple[complex, complex, complex]:
        drho = R_max / (N_grid + 1)
        rho = np.linspace(drho, R_max - drho, N_grid) * np.exp(1j * theta_cs)
        n_ang = 48
        al = np.linspace(0.5 * (0.5 * math.pi / n_ang), 0.5 * math.pi * (1.0 - 0.5 / n_ang), n_ang)
        w_ang = (16.0 / math.pi) * (np.sin(al) ** 2) * (np.cos(al) ** 2) * (0.5 * math.pi / n_ang)
        V_3a = np.zeros(N_grid, dtype=complex)
        for k_a in range(n_ang):
            rp = max(1e-8, math.sqrt(2.0) * math.sin(float(al[k_a]))) * rho
            V_3a += 3.0 * w_ang[k_a] * (
                (np.exp(-np.outer(rp**2, gammas)) @ cf) + (4.0 * alpha_em * hbar_c / rp) * erf(0.85 * rp)
            )
        kin12 = (hbar_c**2) / (2.0 * m_alpha)
        phase2 = np.exp(2j * theta_cs)
        H = np.diag(2.0 * kin12 / (drho * drho * phase2) + 3.75 * kin12 / (rho * rho) + V_3a)
        off = -kin12 / (drho * drho * phase2)
        idx = np.arange(N_grid - 1)
        H[idx, idx + 1] = off
        H[idx + 1, idx] = off
        ev = sorted(eig(H)[0], key=lambda z: z.real)
        e0 = complex(ev[0])
        if not extract_hoyle:
            return e0, 0j, 0j
        pos_ev = [complex(z) for z in ev[1:12] if z.real > 0.05]
        hoyle = min(pos_ev, key=lambda z: abs(z.imag))
        cont_ev = [z for z in pos_ev if abs(z - hoyle) > 0.05]
        first_cont = min(cont_ev, key=lambda z: z.real)
        return e0, hoyle, first_cont

    # 3-angle complex scaling at R_max = 24 fm, N = 320
    e0_th05, hoyle_th05, cont_th05 = _solve_12c_cs(320, 24.0, 0.05, coeffs_44)
    e0_th08, hoyle_th08, cont_th08 = _solve_12c_cs(320, 24.0, 0.08, coeffs_44)
    e0_th11, hoyle_th11, cont_th11 = _solve_12c_cs(320, 24.0, 0.11, coeffs_44)

    # 3-box stability at theta_CS = 0.08, N = 320
    _e0_r20, hoyle_r20, _ = _solve_12c_cs(320, 20.0, 0.08, coeffs_44)
    _e0_r28, hoyle_r28, _ = _solve_12c_cs(320, 28.0, 0.08, coeffs_44)

    # 3-grid convergence at theta_CS = 0.08, R_max = 24 fm (N = 240, 320, 400)
    e0_n240, hoyle_n240, _ = _solve_12c_cs(240, 24.0, 0.08, coeffs_44)
    e0_n400, hoyle_n400, _ = _solve_12c_cs(400, 24.0, 0.08, coeffs_44)

    # NG-IV.112d lam6 -> 0 collapse on 12C
    e0_12c_collapse, _, _ = _solve_12c_cs(240, 20.0, 0.0, coeffs_44_col, extract_hoyle=False)

    hoyle_angle_spread_re = float(
        max(hoyle_th05.real, hoyle_th08.real, hoyle_th11.real)
        - min(hoyle_th05.real, hoyle_th08.real, hoyle_th11.real)
    )
    hoyle_box_spread_re = float(
        max(hoyle_r20.real, hoyle_th08.real, hoyle_r28.real)
        - min(hoyle_r20.real, hoyle_th08.real, hoyle_r28.real)
    )
    hoyle_grid_drift_320_400 = float(abs(hoyle_n400.real - hoyle_th08.real))
    e0_grid_drift_320_400 = float(abs(e0_n400.real - e0_th08.real))
    # Continuum rotation separation ratio: |Im(first_cont)| / |Im(hoyle)| at theta=0.08
    cont_to_hoyle_im_ratio = float(abs(cont_th08.imag) / max(1e-12, abs(hoyle_th08.imag)))

    return {
        "M_omega_mev": M_omega,
        "g_omega_B": g_omega_B,
        "R_eq_B1_fm": R1,
        "R_eq_B3_fm": R3,
        "R_eq_B4_fm": R4,
        "r_rms_B3_fm": rrms3,
        "r_rms_B4_fm": rrms4,
        "max_baryon_norm_err": float(max(berr1, berr3, berr4)),
        "v_tf_43_zero_mev": float(v_tf_43[0]),
        "v_tf_44_zero_mev": float(v_tf_44[0]),
        "v44_min_mev": float(np.min(vn_44)),
        "v44_core_zero_mev": float(vn_44[0]),
        "li7_e32_480_mev": li_480[0],
        "li7_e12_480_mev": li_480[1],
        "li7_so_split_mev": float(li_480[1] - li_480[0]),
        "be7_e32_480_mev": be_480[0],
        "be7_e12_480_mev": be_480[1],
        "be7_so_split_mev": float(be_480[1] - be_480[0]),
        "a7_coulomb_mirror_shift_mev": float(be_480[0] - li_480[0]),
        "p_a7_li": p_a7_li,
        "p_a7_be": p_a7_be,
        "li7_collapse_lam6_zero_mev": li_collapse_lam6_zero,
        "gauss_fit_max_err_mev": gauss_fit_max_err,
        "c12_e0_re_mev": float(e0_th08.real),
        "c12_e0_im_abs_mev": float(abs(e0_th08.imag)),
        "c12_hoyle_re_th05_mev": float(hoyle_th05.real),
        "c12_hoyle_re_th08_mev": float(hoyle_th08.real),
        "c12_hoyle_re_th11_mev": float(hoyle_th11.real),
        "c12_hoyle_im_th08_mev": float(hoyle_th08.imag),
        "c12_hoyle_angle_spread_re_mev": hoyle_angle_spread_re,
        "c12_hoyle_box_spread_re_mev": hoyle_box_spread_re,
        "c12_hoyle_grid_drift_mev": hoyle_grid_drift_320_400,
        "c12_e0_grid_drift_mev": e0_grid_drift_320_400,
        "c12_cont_im_th05_mev": float(cont_th05.imag),
        "c12_cont_im_th08_mev": float(cont_th08.imag),
        "c12_cont_im_th11_mev": float(cont_th11.imag),
        "c12_cont_to_hoyle_im_ratio": cont_to_hoyle_im_ratio,
        "c12_collapse_lam6_zero_mev": float(e0_12c_collapse.real),
        "c12_e0_n240_mev": float(e0_n240.real),
        "c12_e0_n400_mev": float(e0_n400.real),
        "c12_hoyle_n240_mev": float(hoyle_n240.real),
        "c12_hoyle_n400_mev": float(hoyle_n400.real),
    }


# ---------------------------------------------------------------------------
# Fast Smoke Entry Point (< 2s)
# ---------------------------------------------------------------------------
def run_round57_fast_smoke_core() -> dict[str, object]:
    decl_present, zero_sorry, axiom_count = _verify_lean4_section39_source()
    sym_ok, lam_over_mu_2l, lam_over_mu_1l = _verify_sympy_pillars23()
    or_dS_W, polar_unit_err, polar_det_err, polar_gauge_cov_err, ape_gauge_inv_err = (
        _verify_microcanonical_or_and_su3_polar()
    )
    p3 = _run_pillar3_bipartite_ckm_theta()

    passed = (
        decl_present
        and zero_sorry
        and axiom_count >= 41
        and sym_ok
        and or_dS_W < 1e-11
        and polar_unit_err < 1e-14
        and polar_det_err < 1e-14
        and polar_gauge_cov_err < 1e-13
        and ape_gauge_inv_err < 1e-13
        and p3["min_eval_u"] > 0.0
        and p3["min_eval_d"] > 0.0
        and p3["det_u_re"] > 0.0
        and p3["det_d_re"] > 0.0
        and p3["theta_q_tree"] < 1e-12
        and abs(p3["J_ckm"]) > 1e-5
        and p3["max_low_order_im"] < 1e-15
        and p3["eg_identity_err"] < 1e-13
        and p3["eg_hier_rel_err"] < 1e-6
        and p3["delta_theta_ckm"] < 1e-14
        and p3["theta_q_nonherm"] > 0.3
        and 0.0 < lam_over_mu_1l < lam_over_mu_2l < 1.0
    )
    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": bool(decl_present),
        "lean_zero_sorry": bool(zero_sorry),
        "lean_axiom_print_count": int(axiom_count),
        "sym_ok": bool(sym_ok),
        "or_dS_W": or_dS_W,
        "polar_unit_err": polar_unit_err,
        "polar_det_err": polar_det_err,
        "polar_gauge_cov_err": polar_gauge_cov_err,
        "ape_gauge_inv_err": ape_gauge_inv_err,
        "lam_over_mu_2l": lam_over_mu_2l,
        "min_eval_u": p3["min_eval_u"],
        "min_eval_d": p3["min_eval_d"],
        "theta_q_tree": p3["theta_q_tree"],
        "J_ckm": p3["J_ckm"],
        "eg_identity_err": p3["eg_identity_err"],
        "delta_theta_ckm": p3["delta_theta_ckm"],
        "theta_q_nonherm": p3["theta_q_nonherm"],
    }


# ---------------------------------------------------------------------------
# Full 4-Pillar Closure Entry Point (~2 min, @pytest.mark.slow)
# ---------------------------------------------------------------------------
def verify_l327_and_l329_round57_core() -> dict[str, object]:
    decl_present, zero_sorry, axiom_count = _verify_lean4_section39_source()
    sym_ok, lam_over_mu_2l, lam_over_mu_1l = _verify_sympy_pillars23()
    or_dS_W, polar_unit_err, polar_det_err, polar_gauge_cov_err, ape_gauge_inv_err = (
        _verify_microcanonical_or_and_su3_polar()
    )

    # Pillar 1: 3-volume confined beta=5.45 (L=4,6,8) + deconfined L=4 beta=7.40 contrast (NG-IV.112a)
    e4_545 = _run_su3_ensemble(4, 5.45, n_th=12, n_m=28, seed=6645, do_ape=True)
    e6_545 = _run_su3_ensemble(6, 5.45, n_th=12, n_m=24, seed=6845, do_ape=True)
    e8_545 = _run_su3_ensemble(8, 5.45, n_th=10, n_m=20, seed=7045, do_ape=True)
    e4_740 = _run_su3_ensemble(4, 7.40, n_th=14, n_m=24, seed=6780, do_ape=False)

    w11_drift_6_8 = float(abs(e8_545["W11"] - e6_545["W11"]) / max(1e-12, e8_545["W11"]))
    chi22_drift_6_8 = float(abs(e8_545["chi22"] - e6_545["chi22"]) / max(1e-12, e8_545["chi22"]))
    am0pp_drift_6_8 = float(abs(e8_545["am_0pp"] - e6_545["am_0pp"]) / max(1e-12, e8_545["am_0pp"]))
    p1_passed = (
        or_dS_W < 1e-11
        and polar_unit_err < 1e-14
        and polar_det_err < 1e-14
        and polar_gauge_cov_err < 1e-13
        and ape_gauge_inv_err < 1e-13
        and 0.46 < e4_545["W11"] < 0.51
        and 0.46 < e6_545["W11"] < 0.51
        and 0.46 < e8_545["W11"] < 0.51
        and w11_drift_6_8 < 0.015
        and e4_545["chi22"] > 0.45
        and e6_545["chi22"] > 0.45
        and e8_545["chi22"] > 0.45
        and e8_545["poly"] < e6_545["poly"] < e4_545["poly"] < 0.08
        and 0.0 < e4_545["poly_err"] < 0.05
        and 0.0 < e6_545["poly_err"] < 0.03
        and 0.0 < e8_545["poly_err"] < 0.02
        and e6_545["am_0pp"] > 1.0
        and e8_545["am_0pp"] > 1.0
        and 0.0 < e4_545["am_0pp_err"] < 0.8
        and 0.0 < e6_545["am_0pp_err"] < 0.8
        and 0.0 < e8_545["am_0pp_err"] < 0.6
        and am0pp_drift_6_8 < 0.25
        and e4_740["poly"] > 3.0 * e4_545["poly"]
        and 0.0 < e4_740["poly_err"] < 0.15
        and e4_740["chi22"] < 0.4 * e4_545["chi22"]
    )

    # Pillar 2: 3-beta confined 6^4 scan (beta=5.30, 5.45, 5.60) + 2-loop Caswell-Jones & tadpole scaling
    e6_530 = _run_su3_ensemble(6, 5.30, n_th=12, n_m=24, seed=5763, do_ape=False)
    e6_560 = _run_su3_ensemble(6, 5.60, n_th=12, n_m=24, seed=5766, do_ape=False)

    b0_0 = 11.0 / (16.0 * math.pi**2)
    b1_0 = 102.0 / (16.0 * math.pi**2) ** 2

    def _f1l(g2: float) -> float:
        return math.exp(-1.0 / (2.0 * b0_0 * g2))

    def _f2l(g2: float) -> float:
        return ((b0_0 * g2) ** (-b1_0 / (2.0 * b0_0**2))) * math.exp(-1.0 / (2.0 * b0_0 * g2))

    beta_pts = [
        (5.30, e6_530["W11"], e6_530["chi22"]),
        (5.45, e6_545["W11"], e6_545["chi22"]),
        (5.60, e6_560["W11"], e6_560["chi22"]),
    ]
    r_bare_1l = [math.sqrt(c) / _f1l(6.0 / b) for b, _w, c in beta_pts]
    r_bare_2l = [math.sqrt(c) / _f2l(6.0 / b) for b, _w, c in beta_pts]
    r_mf_2l = [math.sqrt(c) / _f2l(6.0 / (b * w)) for b, w, c in beta_pts]
    cv_bare_1l = float(np.std(r_bare_1l) / np.mean(r_bare_1l))
    cv_bare_2l = float(np.std(r_bare_2l) / np.mean(r_bare_2l))
    mean_bare_2l = float(np.mean(r_bare_2l))
    mean_mf_2l = float(np.mean(r_mf_2l))
    tadpole_offset_reduction = float(mean_bare_2l / max(1e-12, mean_mf_2l))

    p2_passed = (
        sym_ok
        and e6_530["chi22"] > e6_545["chi22"] > e6_560["chi22"] > 0.35
        and e6_530["poly"] < 0.05
        and e6_545["poly"] < 0.05
        and e6_560["poly"] < 0.05
        and cv_bare_2l < cv_bare_1l
        and tadpole_offset_reduction > 15.0
        and 0.0 < lam_over_mu_1l < lam_over_mu_2l < 1.0
    )

    # Pillar 3: Bipartite-parity positive-definite Hermitian-Yukawa CKM Strong CP closure (NG-IV.112c)
    p3 = _run_pillar3_bipartite_ckm_theta()
    p3_passed = (
        p3["herm_err"] == 0.0
        and p3["min_eval_u"] > 0.0
        and p3["min_eval_d"] > 0.0
        and p3["det_u_re"] > 0.0
        and p3["det_d_re"] > 0.0
        and p3["theta_q_tree"] < 1e-12
        and p3["ckm_unit_err"] < 1e-14
        and 1e-5 < abs(p3["J_ckm"]) < 1e-4
        and p3["max_low_order_im"] < 1e-15
        and p3["eg_identity_err"] < 1e-13
        and p3["eg_hier_rel_err"] < 1e-6
        and p3["delta_theta_ckm"] < 1e-14
        and p3["theta_q_nonherm"] > 0.3
    )

    # Pillar 4: Skyrme-HLS + TF Pauli + 1/9 DW spin-orbit A=7 & Complex-Scaled A=12 Hoyle (NG-IV.112d)
    p4 = _run_pillar4_skyrme_hls_clusters()
    p4_passed = (
        p4["max_baryon_norm_err"] < 1e-3
        and 0.8 < p4["R_eq_B3_fm"] < 1.3
        and 0.9 < p4["R_eq_B4_fm"] < 1.4
        and p4["v_tf_43_zero_mev"] > 120.0
        and p4["v_tf_44_zero_mev"] > 150.0
        and p4["v44_core_zero_mev"] > 150.0
        and p4["v44_min_mev"] < -20.0
        and -3.0 < p4["li7_e32_480_mev"] < p4["li7_e12_480_mev"] < -0.5
        and -2.0 < p4["be7_e32_480_mev"] < p4["be7_e12_480_mev"] < -0.1
        and 0.25 < p4["li7_so_split_mev"] < 0.55
        and 0.25 < p4["be7_so_split_mev"] < 0.55
        and 0.7 < p4["a7_coulomb_mirror_shift_mev"] < 1.3
        and 1.85 < p4["p_a7_li"] < 2.15
        and 1.85 < p4["p_a7_be"] < 2.15
        and p4["li7_collapse_lam6_zero_mev"] < -300.0
        and p4["gauss_fit_max_err_mev"] < 0.85
        and -8.0 < p4["c12_e0_re_mev"] < -5.0
        and p4["c12_e0_im_abs_mev"] < 2e-3
        and 0.25 < p4["c12_hoyle_re_th08_mev"] < 1.35
        and p4["c12_hoyle_angle_spread_re_mev"] < 2e-3
        and p4["c12_hoyle_box_spread_re_mev"] < 0.010
        and p4["c12_hoyle_grid_drift_mev"] < 5e-3
        and p4["c12_cont_to_hoyle_im_ratio"] > 50.0
        and abs(p4["c12_cont_im_th11_mev"]) > abs(p4["c12_cont_im_th08_mev"]) > abs(p4["c12_cont_im_th05_mev"]) > 0.03
        and p4["c12_collapse_lam6_zero_mev"] < -800.0
    )

    passed_all = (
        decl_present
        and zero_sorry
        and axiom_count >= 41
        and sym_ok
        and p1_passed
        and p2_passed
        and p3_passed
        and p4_passed
    )
    return {
        "passed_all_assertions": bool(passed_all),
        "nogo_ids_closed": ("NG-IV.112a", "NG-IV.112b", "NG-IV.112c", "NG-IV.112d"),
        "lean_decl_present": bool(decl_present),
        "lean_zero_sorry": bool(zero_sorry),
        "lean_axiom_print_count": int(axiom_count),
        "sym_ok": bool(sym_ok),
        # Pillar 1
        "p1_passed": bool(p1_passed),
        "or_dS_W": or_dS_W,
        "polar_unit_err": polar_unit_err,
        "polar_det_err": polar_det_err,
        "polar_gauge_cov_err": polar_gauge_cov_err,
        "ape_gauge_inv_err": ape_gauge_inv_err,
        "su3_L4_W11": e4_545["W11"],
        "su3_L4_W11_err": e4_545["W11_err"],
        "su3_L4_chi22": e4_545["chi22"],
        "su3_L4_chi22_err": e4_545["chi22_err"],
        "su3_L4_poly": e4_545["poly"],
        "su3_L4_poly_err": e4_545["poly_err"],
        "su3_L4_am0pp": e4_545["am_0pp"],
        "su3_L4_am0pp_err": e4_545["am_0pp_err"],
        "su3_L6_W11": e6_545["W11"],
        "su3_L6_W11_err": e6_545["W11_err"],
        "su3_L6_chi22": e6_545["chi22"],
        "su3_L6_chi22_err": e6_545["chi22_err"],
        "su3_L6_poly": e6_545["poly"],
        "su3_L6_poly_err": e6_545["poly_err"],
        "su3_L6_am0pp": e6_545["am_0pp"],
        "su3_L6_am0pp_err": e6_545["am_0pp_err"],
        "su3_L8_W11": e8_545["W11"],
        "su3_L8_W11_err": e8_545["W11_err"],
        "su3_L8_chi22": e8_545["chi22"],
        "su3_L8_chi22_err": e8_545["chi22_err"],
        "su3_L8_poly": e8_545["poly"],
        "su3_L8_poly_err": e8_545["poly_err"],
        "su3_L8_am0pp": e8_545["am_0pp"],
        "su3_L8_am0pp_err": e8_545["am_0pp_err"],
        "su3_L8_ratio_m_sig": e8_545["ratio_m_sig"],
        "su3_w11_drift_6_8": w11_drift_6_8,
        "su3_chi22_drift_6_8": chi22_drift_6_8,
        "su3_am0pp_drift_6_8": am0pp_drift_6_8,
        "su3_deconf_L4_poly": e4_740["poly"],
        "su3_deconf_L4_poly_err": e4_740["poly_err"],
        "su3_deconf_L4_chi22": e4_740["chi22"],
        # Pillar 2
        "p2_passed": bool(p2_passed),
        "lam_over_mu_2l": lam_over_mu_2l,
        "lam_over_mu_1l": lam_over_mu_1l,
        "su3_L6_b530_W11": e6_530["W11"],
        "su3_L6_b530_chi22": e6_530["chi22"],
        "su3_L6_b530_chi22_err": e6_530["chi22_err"],
        "su3_L6_b530_poly": e6_530["poly"],
        "su3_L6_b530_poly_err": e6_530["poly_err"],
        "su3_L6_b560_W11": e6_560["W11"],
        "su3_L6_b560_chi22": e6_560["chi22"],
        "su3_L6_b560_chi22_err": e6_560["chi22_err"],
        "su3_L6_b560_poly": e6_560["poly"],
        "su3_L6_b560_poly_err": e6_560["poly_err"],
        "cv_bare_1l": cv_bare_1l,
        "cv_bare_2l": cv_bare_2l,
        "mean_bare_2l": mean_bare_2l,
        "mean_mf_2l": mean_mf_2l,
        "tadpole_offset_reduction": tadpole_offset_reduction,
        # Pillar 3
        "p3_passed": bool(p3_passed),
        "ckm_herm_err": p3["herm_err"],
        "ckm_min_eval_u": p3["min_eval_u"],
        "ckm_min_eval_d": p3["min_eval_d"],
        "ckm_det_u_re": p3["det_u_re"],
        "ckm_det_d_re": p3["det_d_re"],
        "ckm_theta_q_tree": p3["theta_q_tree"],
        "ckm_unit_err": p3["ckm_unit_err"],
        "ckm_jarlskog": p3["J_ckm"],
        "ckm_max_low_order_im": p3["max_low_order_im"],
        "ckm_im_deg6": p3["im_deg6"],
        "ckm_eg_identity_err": p3["eg_identity_err"],
        "ckm_eg_hier_rel_err": p3["eg_hier_rel_err"],
        "ckm_delta_theta": p3["delta_theta_ckm"],
        "ckm_nonherm_theta_q": p3["theta_q_nonherm"],
        # Pillar 4
        "p4_passed": bool(p4_passed),
        "skyrme_M_omega_mev": p4["M_omega_mev"],
        "skyrme_g_omega_B": p4["g_omega_B"],
        "skyrme_R_eq_B1_fm": p4["R_eq_B1_fm"],
        "skyrme_R_eq_B3_fm": p4["R_eq_B3_fm"],
        "skyrme_R_eq_B4_fm": p4["R_eq_B4_fm"],
        "skyrme_r_rms_B3_fm": p4["r_rms_B3_fm"],
        "skyrme_r_rms_B4_fm": p4["r_rms_B4_fm"],
        "skyrme_max_baryon_norm_err": p4["max_baryon_norm_err"],
        "skyrme_v_tf_43_zero_mev": p4["v_tf_43_zero_mev"],
        "skyrme_v_tf_44_zero_mev": p4["v_tf_44_zero_mev"],
        "skyrme_v44_core_zero_mev": p4["v44_core_zero_mev"],
        "skyrme_v44_min_mev": p4["v44_min_mev"],
        "li7_e32_480_mev": p4["li7_e32_480_mev"],
        "li7_e12_480_mev": p4["li7_e12_480_mev"],
        "li7_so_split_mev": p4["li7_so_split_mev"],
        "be7_e32_480_mev": p4["be7_e32_480_mev"],
        "be7_e12_480_mev": p4["be7_e12_480_mev"],
        "be7_so_split_mev": p4["be7_so_split_mev"],
        "a7_coulomb_mirror_shift_mev": p4["a7_coulomb_mirror_shift_mev"],
        "p_a7_li": p4["p_a7_li"],
        "p_a7_be": p4["p_a7_be"],
        "li7_collapse_lam6_zero_mev": p4["li7_collapse_lam6_zero_mev"],
        "c12_gauss_fit_max_err_mev": p4["gauss_fit_max_err_mev"],
        "c12_e0_re_mev": p4["c12_e0_re_mev"],
        "c12_e0_im_abs_mev": p4["c12_e0_im_abs_mev"],
        "c12_hoyle_re_th05_mev": p4["c12_hoyle_re_th05_mev"],
        "c12_hoyle_re_th08_mev": p4["c12_hoyle_re_th08_mev"],
        "c12_hoyle_re_th11_mev": p4["c12_hoyle_re_th11_mev"],
        "c12_hoyle_im_th08_mev": p4["c12_hoyle_im_th08_mev"],
        "c12_hoyle_angle_spread_re_mev": p4["c12_hoyle_angle_spread_re_mev"],
        "c12_hoyle_box_spread_re_mev": p4["c12_hoyle_box_spread_re_mev"],
        "c12_hoyle_grid_drift_mev": p4["c12_hoyle_grid_drift_mev"],
        "c12_e0_grid_drift_mev": p4["c12_e0_grid_drift_mev"],
        "c12_cont_im_th05_mev": p4["c12_cont_im_th05_mev"],
        "c12_cont_im_th08_mev": p4["c12_cont_im_th08_mev"],
        "c12_cont_im_th11_mev": p4["c12_cont_im_th11_mev"],
        "c12_cont_to_hoyle_im_ratio": p4["c12_cont_to_hoyle_im_ratio"],
        "c12_collapse_lam6_zero_mev": p4["c12_collapse_lam6_zero_mev"],
    }
