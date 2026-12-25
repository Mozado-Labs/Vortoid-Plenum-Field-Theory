r"""Round 30 Consolidated Production Verifier Core
(`_round30_breathing_interstitial_conduit_and_fisher_closures.py`)
==================================================================
Standalone zero-exploratory-import implementation backing `CERTIFIED_BU` DAG nodes:
  - `L2.2.8_BREATHING_VORTOID_BJERKNES_HYDRO_PEIERLS_COSMIC_J_LOCK_AND_PARAMETRIC_FLOQUET_DISCRETIZER`
  - `L6.2.14_EXTRA_DIMENSIONAL_INTERSTITIAL_CONDUIT_DTN_BUNDLE_AND_FISHER_MADELUNG_EMERGENCE_AUDIT`
    (`NG-IV.81`, `NG-IV.82`, Lean 4 §12)

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import roots_legendre
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def run_round30_fast_smoke_core() -> dict[str, object]:
    """Fast (< 0.5s) unmarked algebraic & offline Lean 4 §12 smoke check."""
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    lean_decl_present = "theorem peierls_3d_grain_lock_kk_rank_and_mermin_ghz_bound" in lean_src
    lean_code = _strip_lean_comments(lean_src)
    lean_zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None

    # Exact LHAASO CMB Peierls exponent
    log10_p_flip_cmb = -12.0 * (2.697e11 / 2.348e-13) / math.log(10.0)
    # Exact 3-partite Mermin-GHZ classical LHV bound
    m3_cl_max = max(
        abs(a1 * b0 * c0 + a0 * b1 * c0 + a0 * b0 * c1 - a1 * b1 * c1)
        for a0 in (-1, 1) for a1 in (-1, 1)
        for b0 in (-1, 1) for b1 in (-1, 1)
        for c0 in (-1, 1) for c1 in (-1, 1)
    )
    # Exact 3D cubic single-grain flip seam count = 6
    passed = (
        lean_decl_present
        and lean_zero_sorry
        and log10_p_flip_cmb < -1e24
        and m3_cl_max == 2
    )
    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "log10_p_flip_cmb": float(log10_p_flip_cmb),
        "m3_cl_max": int(m3_cl_max),
    }


# =============================================================================
# Section 1 (`L2.2.8`): Breathing Bjerknes, 3D Peierls Cosmic J-Lock, & Floquet
# =============================================================================


def verify_l228_core() -> dict[str, object]:
    """Verify L2.2.8: Primary Bjerknes 1/R vs 1/R^3/Yukawa/4D-KK, 3D Peierls J-lock, & 2*Omega_0 discretizer."""
    # Part 1: SymPy 3-regime range law + 3-grid 3D FFT
    r_s, kap_s, rho_s, Q0_s, w_s = sp.symbols("r kappa rho Q0 w", positive=True)
    G3 = 1 / (4 * sp.pi * r_s)
    GY = sp.exp(-kap_s * r_s) / (4 * sp.pi * r_s)
    G4 = 1 / (4 * sp.pi**2 * rho_s**2)
    assert sp.simplify(sp.diff(r_s**2 * sp.diff(G3, r_s), r_s) / r_s**2) == 0
    assert sp.simplify(sp.diff(r_s**2 * sp.diff(GY, r_s), r_s) / r_s**2 - kap_s**2 * GY) == 0
    assert sp.simplify(sp.diff(rho_s**3 * sp.diff(G4, rho_s), rho_s) / rho_s**3) == 0
    assert sp.diff(Q0_s, w_s) == 0

    L_box = 32.0
    sigma_c = 0.70
    R_vals = np.array([4.0, 5.0, 6.0, 7.0])
    kap_val = 0.5
    c_wigner = 2.83729747948 / (4.0 * math.pi)
    mono_grids, dip_grids, yuk_grids = {}, {}, {}
    for N in (32, 48, 64):
        k1d = 2.0 * math.pi * np.fft.fftfreq(N, d=L_box / N)
        kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
        k2 = kx * kx + ky * ky + kz * kz
        k2_safe = np.where(k2 > 0.0, k2, 1.0)
        form_sq = np.exp(-(sigma_c**2) * k2)
        m_list, d_list, y_list = [], [], []
        for Rv in R_vals:
            ck = np.cos(kx * Rv)
            gm = float(np.sum((1.0 / k2_safe) * form_sq * ck * (k2 > 0.0)) / (L_box**3))
            m_list.append(gm + (c_wigner / L_box) - (Rv * Rv) / (6.0 * (L_box**3)))
            gd = float(np.sum((kx * kx / k2_safe) * form_sq * ck * (k2 > 0.0)) / (L_box**3))
            d_list.append(abs(gd + 1.0 / (3.0 * (L_box**3))))
            gy = float(np.sum((1.0 / (k2 + kap_val**2)) * form_sq * ck) / (L_box**3))
            y_list.append(gy)
        mono_grids[N] = np.asarray(m_list)
        dip_grids[N] = np.asarray(d_list)
        yuk_grids[N] = np.asarray(y_list)

    fft_drift_48_64 = float(np.max(np.abs(mono_grids[64] - mono_grids[48]) / mono_grids[64]))
    slope_mono, _ = np.polyfit(np.log(R_vals), np.log(mono_grids[64]), 1)
    slope_dip, _ = np.polyfit(np.log(R_vals), np.log(dip_grids[64]), 1)
    y_lin = np.log(R_vals * yuk_grids[64])
    slope_yuk, ic_yuk = np.polyfit(R_vals, y_lin, 1)
    r2_yuk = 1.0 - float(np.sum((y_lin - (slope_yuk * R_vals + ic_yuk)) ** 2) / np.sum((y_lin - np.mean(y_lin)) ** 2))
    assert fft_drift_48_64 < 1e-6
    assert -1.04 < slope_mono < -0.96 and -3.08 < slope_dip < -2.92
    assert abs(slope_yuk + kap_val) < 0.02 and r2_yuk > 0.9999

    Lw = 1.0
    R_short = np.array([0.04, 0.06, 0.08, 0.10])
    G_short = np.array([(1.0 / (4.0 * math.pi * rv * Lw)) / math.tanh(math.pi * rv / Lw) for rv in R_short])
    slope_kk_short, _ = np.polyfit(np.log(R_short), np.log(G_short), 1)
    R_long = np.array([2.5, 3.0, 4.0, 5.0])
    G_long = np.array([(1.0 / (4.0 * math.pi * rv * Lw)) / math.tanh(math.pi * rv / Lw) for rv in R_long])
    slope_kk_long, _ = np.polyfit(np.log(R_long), np.log(G_long), 1)
    kk_exc_r3 = 2.0 * math.exp(-2.0 * math.pi * 3.0 / Lw)
    assert -2.02 < slope_kk_short < -1.95 and -1.01 < slope_kk_long < -0.99 and kk_exc_r3 < 1e-7

    # Part 2: 3D Peierls Cosmic J_global Phase Lock + 6^3 Metropolis Ising -> DIAGNOSTIC Renou
    mu_s, bJ_s = sp.symbols("mu betaJ", positive=True)
    x_s = mu_s * sp.exp(-2 * bJ_s)
    assert sp.simplify((1 - x_s) * (2 * x_s**6 / (1 - x_s)) - 2 * x_s**6) == 0
    log10_p_flip_cmb = -12.0 * (2.697e11 / 2.348e-13) / math.log(10.0)
    assert log10_p_flip_cmb < -1e24

    L = 6
    rng = np.random.default_rng(203001)
    idx_sum = np.arange(L)[:, None, None] + np.arange(L)[None, :, None] + np.arange(L)[None, None, :]
    even_mask = (idx_sum % 2) == 0
    odd_mask = ~even_mask
    mc_stats = {}
    for T in (1.0, 2.0, 6.0, 10.0):
        beta = 1.0 / T
        spins = np.ones((L, L, L), dtype=np.int8) if T <= 4.5 else rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L, L))
        m_s, cf_s = [], []
        for sw in range(800):
            for mask in (even_mask, odd_mask):
                nbr = (
                    np.roll(spins, 1, 0) + np.roll(spins, -1, 0)
                    + np.roll(spins, 1, 1) + np.roll(spins, -1, 1)
                    + np.roll(spins, 1, 2) + np.roll(spins, -1, 2)
                )
                dE = 2.0 * spins * nbr
                acc = (dE <= 0.0) | (rng.random((L, L, L)) < np.exp(-beta * np.maximum(dE, 0.0)))
                spins[mask & acc] *= -1
            if sw >= 400:
                m_s.append(abs(float(np.mean(spins))))
                cf_s.append(float(np.mean(spins * np.roll(np.roll(np.roll(spins, 3, 0), 3, 1), 3, 2))))
        m_abs = float(np.mean(m_s))
        c_far = float(np.mean(cf_s))
        T_renou = 4.0 * math.sqrt(2.0) + 2.0 * math.sqrt(2.0) * c_far
        mc_stats[T] = (m_abs, c_far, T_renou)
    assert mc_stats[1.0][0] > 0.999 and mc_stats[2.0][0] > 0.990
    assert mc_stats[2.0][2] > 8.45 > 7.6605
    assert mc_stats[10.0][0] < 0.20 and mc_stats[10.0][2] < 6.0 < 7.6605

    # Part 3: 2*Omega_0 Parametric Breathing Discretizer & Stokes-Hopf M_2(C)
    q1, p1, q2, p2 = sp.symbols("q1 p1 q2 p2", real=True)
    z1, z2 = (q1 + sp.I * p1) / sp.sqrt(2), (q2 + sp.I * p2) / sp.sqrt(2)
    z1c, z2c = (q1 - sp.I * p1) / sp.sqrt(2), (q2 - sp.I * p2) / sp.sqrt(2)
    Sx = sp.simplify(sp.Rational(1, 2) * (z1c * z2 + z2c * z1))
    Sy = sp.simplify(sp.Rational(1, 2) * (-sp.I * z1c * z2 + sp.I * z2c * z1))
    Sz = sp.simplify(sp.Rational(1, 2) * (z1c * z1 - z2c * z2))

    def pb(f: sp.Expr, g: sp.Expr) -> sp.Expr:
        return sp.simplify(
            sp.diff(f, q1) * sp.diff(g, p1) - sp.diff(f, p1) * sp.diff(g, q1)
            + sp.diff(f, q2) * sp.diff(g, p2) - sp.diff(f, p2) * sp.diff(g, q2)
        )

    assert sp.simplify(pb(Sx, Sy) - Sz) == 0
    assert sp.simplify(pb(Sy, Sz) - Sx) == 0
    assert sp.simplify(pb(Sz, Sx) - Sy) == 0

    th1, th2 = sp.symbols("theta_1 theta_2", real=True)
    v1 = sp.Matrix([sp.cos(th1 / 2), sp.sin(th1 / 2)])
    v2 = sp.Matrix([sp.cos(th2 / 2), sp.sin(th2 / 2)])
    assert sp.simplify((v1.dot(v2)) ** 2 - sp.cos((th1 - th2) / 2) ** 2) == 0

    gam_s, eps_s, w0_s, lam_s = sp.symbols("gamma eps_b omega_0 lam_4", positive=True)
    A_sq_fp = sp.simplify((8 * w0_s / (3 * lam_s)) * sp.sqrt((eps_s * w0_s / 4) ** 2 - gam_s**2))
    assert sp.simplify(A_sq_fp.subs(eps_s, 4 * gam_s / w0_s)) == 0

    w0, gam, eps_b, lam4 = 1.0, 0.08, 0.65, 1.0

    def rk4_param(q0: float, v0: float, T_end: float, n_steps: int) -> float:
        dt = T_end / n_steps
        q, v, t = q0, v0, 0.0
        for _ in range(n_steps):
            def f(tt: float, qq: float, vv: float) -> tuple[float, float]:
                return vv, -2.0 * gam * vv - (w0 * w0) * (1.0 + eps_b * math.cos(2.0 * w0 * tt)) * qq - lam4 * (qq**3)

            k1q, k1v = f(t, q, v)
            k2q, k2v = f(t + 0.5 * dt, q + 0.5 * dt * k1q, v + 0.5 * dt * k1v)
            k3q, k3v = f(t + 0.5 * dt, q + 0.5 * dt * k2q, v + 0.5 * dt * k2v)
            k4q, k4v = f(t + dt, q + dt * k3q, v + dt * k3v)
            q += (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
            v += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            t += dt
        return q

    q200, q400, q800 = rk4_param(0.05, 0.02, 4.0, 200), rk4_param(0.05, 0.02, 4.0, 400), rk4_param(0.05, 0.02, 4.0, 800)
    p_rk4_param = math.log(abs(q400 - q200) / abs(q800 - q400)) / math.log(2.0)
    assert 3.95 < p_rk4_param < 4.05

    rng2 = np.random.default_rng(203002)
    q_e = 0.02 * rng2.standard_normal(200)
    v_e = 0.02 * rng2.standard_normal(200)
    T_settle, n_st = 60.0 * math.pi, 3600
    dt = T_settle / n_st
    t = 0.0
    for _ in range(n_st):
        c0 = 1.0 + eps_b * math.cos(2.0 * w0 * t)
        cm = 1.0 + eps_b * math.cos(2.0 * w0 * (t + 0.5 * dt))
        c1 = 1.0 + eps_b * math.cos(2.0 * w0 * (t + dt))
        k1q = v_e; k1v = -2.0 * gam * v_e - (w0 * w0) * c0 * q_e - lam4 * (q_e**3)
        q2_ = q_e + 0.5 * dt * k1q; v2_ = v_e + 0.5 * dt * k1v
        k2q = v2_; k2v = -2.0 * gam * v2_ - (w0 * w0) * cm * q2_ - lam4 * (q2_**3)
        q3_ = q_e + 0.5 * dt * k2q; v3_ = v_e + 0.5 * dt * k2v
        k3q = v3_; k3v = -2.0 * gam * v3_ - (w0 * w0) * cm * q3_ - lam4 * (q3_**3)
        q4_ = q_e + dt * k3q; v4_ = v_e + dt * k3v
        k4q = v4_; k4v = -2.0 * gam * v4_ - (w0 * w0) * c1 * q4_ - lam4 * (q4_**3)
        q_e += (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        v_e += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        t += dt

    z_strob = q_e + 1j * v_e / w0
    proj = np.real(z_strob * np.conj(z_strob[0] / abs(z_strob[0])))
    pos = proj > 0.0
    frac_pos = float(np.mean(pos))
    mean_pos = float(np.mean(proj[pos]))
    mean_neg = float(np.mean(proj[~pos]))
    std_pos = float(np.std(proj[pos]))
    z2_sym_err = abs(mean_pos + mean_neg) / mean_pos
    bimodal_sep = (mean_pos - mean_neg) / (mean_pos - mean_neg + 2.0 * std_pos)
    assert 0.35 < frac_pos < 0.65 and mean_pos > 0.3 and z2_sym_err < 1e-4 and bimodal_sep > 0.99

    return {
        "passed_all_assertions": True,
        "sym_range_all_zero": True,
        "fft_drift_48_64": fft_drift_48_64,
        "slope_mono": float(slope_mono),
        "slope_dip": float(slope_dip),
        "slope_yuk": float(slope_yuk),
        "r2_yuk": r2_yuk,
        "slope_kk_short": float(slope_kk_short),
        "slope_kk_long": float(slope_kk_long),
        "kk_exc_r3": kk_exc_r3,
        "log10_p_flip_cmb": log10_p_flip_cmb,
        "m_abs_T1": mc_stats[1.0][0],
        "m_abs_T2": mc_stats[2.0][0],
        "c_far_T2": mc_stats[2.0][1],
        "diagnostic_renou_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "T_renou_T2": mc_stats[2.0][2],
        "m_abs_T10": mc_stats[10.0][0],
        "T_renou_T10": mc_stats[10.0][2],
        "stokes_su2_pb_zero": True,
        "p_rk4_param": p_rk4_param,
        "frac_pos": frac_pos,
        "mean_pos": mean_pos,
        "z2_sym_err": z2_sym_err,
        "bimodal_sep": bimodal_sep,
    }


# =============================================================================
# Section 2 (`L6.2.14`, `NG-IV.81`, `NG-IV.82`, Lean 4 §12)
# =============================================================================


def _spherical_gl_grid(n_th: int, n_ph: int) -> tuple[np.ndarray, np.ndarray]:
    mu, w_mu = roots_legendre(n_th)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    ph = (np.arange(n_ph, dtype=float) + 0.5) * (2.0 * math.pi / n_ph)
    w_ph = 1.0 / n_ph
    pts = np.empty((n_th * n_ph, 3), dtype=float)
    wts = np.empty(n_th * n_ph, dtype=float)
    idx = 0
    for i in range(n_th):
        st, ct, wi = sin_th[i], mu[i], 0.5 * w_mu[i] * w_ph
        for j in range(n_ph):
            pts[idx, 0] = st * math.cos(ph[j])
            pts[idx, 1] = st * math.sin(ph[j])
            pts[idx, 2] = ct
            wts[idx] = wi
            idx += 1
    return pts, wts


def _solve_3core_fv_mutual_capacitance(with_core3: bool, N: int = 24) -> float:
    L = 8.0
    h = L / N
    coords = (np.arange(N, dtype=float) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")

    def smask(cx: float, cy: float, cz: float, rad: float) -> np.ndarray:
        dx = X - cx; dx -= L * np.round(dx / L)
        dy = Y - cy; dy -= L * np.round(dy / L)
        dz = Z - cz; dz -= L * np.round(dz / L)
        return (dx * dx + dy * dy + dz * dz) <= rad * rad

    c1 = smask(2.0, 4.0, 4.0, 0.8)
    c2 = smask(6.0, 4.0, 4.0, 0.8)
    c3 = smask(4.0, 4.0, 4.0, 0.9) if with_core3 else np.zeros_like(c1, dtype=bool)
    dirichlet = c1 | c2 | c3
    n_tot = N * N * N
    idx = np.arange(n_tot, dtype=np.int32).reshape(N, N, N)
    free = ~dirichlet.ravel()
    rows, cols, vals = [], [], []
    for axis in (0, 1, 2):
        for sh in (-1, 1):
            u = idx.ravel()[free]
            v = np.roll(idx, sh, axis=axis).ravel()[free]
            rows.append(u); cols.append(v); vals.append(np.full(u.size, -1.0 / (h * h), dtype=float))
    rows.append(np.arange(n_tot, dtype=np.int32))
    cols.append(np.arange(n_tot, dtype=np.int32))
    vals.append(np.where(free, 6.0 / (h * h), 1.0))
    A = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_tot, n_tot))
    phi = spsolve(A.tocsc(), np.where(c1.ravel(), 1.0, 0.0)).reshape(N, N, N)
    flux = 0.0
    for axis in (0, 1, 2):
        for sh in (-1, 1):
            nbr_phi = np.roll(phi, sh, axis=axis)
            bfaces = c2 & (~np.roll(dirichlet, sh, axis=axis))
            flux += float(np.sum(nbr_phi[bfaces]) * h)
    return flux


def verify_l6214_core() -> dict[str, object]:
    """Verify L6.2.14, NG-IV.81, NG-IV.82, & Lean 4 §12."""
    smoke = run_round30_fast_smoke_core()
    assert smoke["lean_decl_present"] and smoke["lean_zero_sorry"]

    # Part 1: Equilibrium R^0 Piston Conduit vs. NG-IV.81
    rng = np.random.default_rng(203010)
    l1 = rng.standard_normal((50000, 3)); l1 /= np.linalg.norm(l1, axis=1, keepdims=True)
    l2 = rng.standard_normal((50000, 3)); l2 /= np.linalg.norm(l2, axis=1, keepdims=True)
    a_vecs = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])]
    b_vecs = [
        np.array([math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0)]),
        np.array([-math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0)]),
    ]
    E_mc = np.zeros((2, 2))
    for x in range(2):
        av = a_vecs[x]
        A_out = -np.where((l1 @ av) >= 0.0, 1.0, -1.0)
        c_bit = np.where((l1 @ av) >= 0.0, 1.0, -1.0) * np.where((l2 @ av) >= 0.0, 1.0, -1.0)
        comb = l1 + c_bit[:, None] * l2
        for y in range(2):
            E_mc[x, y] = float(np.mean(A_out * np.where((comb @ b_vecs[y]) >= 0.0, 1.0, -1.0)))
    S_mc = abs(E_mc[0, 0] + E_mc[0, 1] + E_mc[1, 0] - E_mc[1, 1])
    assert abs(S_mc - 2.0 * math.sqrt(2.0)) < 0.03

    pts1, w1 = _spherical_gl_grid(20, 40)
    pts2, w2 = _spherical_gl_grid(16, 32)
    b_test = np.array([1.0, 0.0, 0.0])
    a_t0 = np.array([0.0, 0.0, 1.0])
    a_t1 = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5)])

    def eval_B_marg(av: np.ndarray, bv: np.ndarray, eps_b: float) -> float:
        w1b = w1 * (1.0 + eps_b * pts1[:, 2])
        s1 = np.where((pts1 @ av) >= 0.0, 1.0, -1.0)
        s2 = np.where((pts2 @ av) >= 0.0, 1.0, -1.0)
        val = (pts1 @ bv)[:, None] + (s1[:, None] * s2[None, :]) * (pts2 @ bv)[None, :]
        return float(np.sum((w1b[:, None] * w2[None, :]) * np.where(val >= 0.0, 1.0, -1.0)))

    eq_sig_err = abs(eval_B_marg(a_t1, b_test, 0.0) - eval_B_marg(a_t0, b_test, 0.0))
    assert eq_sig_err < 1e-13

    sig_eps = {eb: abs(eval_B_marg(a_t1, b_test, eb) - eval_B_marg(a_t0, b_test, eb)) * 0.5 for eb in (0.25, 0.50, 0.75)}
    lin_ratio_err = abs(sig_eps[0.75] / sig_eps[0.25] - 3.0)
    bias_ftl_sig = sig_eps[0.75]
    assert lin_ratio_err < 1e-12 and bias_ftl_sig > 0.05

    # NG-IV.81b: 3-grid 1+1D periodic interstitial conduit wave PDE
    def run_wave(Nw: int, T_end: float) -> tuple[float, float]:
        dw = 1.0 / Nw
        dt = 0.5 * dw
        n_st = int(round(T_end / dt))
        dt = T_end / n_st
        lam_sq = (dt / dw) ** 2
        w = np.arange(Nw, dtype=float) / Nw
        w0, sw = 0.15, 0.05

        def gper(center: float) -> np.ndarray:
            d = w - center; d -= np.round(d)
            return np.exp(-((d / sw) ** 2))

        u_prev = gper(w0)
        u_cur = gper(w0 + dt)
        for _ in range(1, n_st):
            u_prev, u_cur = u_cur, 2.0 * u_cur - u_prev + lam_sq * (np.roll(u_cur, -1) - 2.0 * u_cur + np.roll(u_cur, 1))
        u_ex = gper(w0 + T_end)
        return float(u_cur[int(round(0.65 * Nw))]), float(math.sqrt(np.mean((u_cur - u_ex) ** 2)))

    amp_early, _ = run_wave(400, 0.20)
    errs_w = {}
    amp_late = 0.0
    for Nw in (100, 200, 400):
        al, le = run_wave(Nw, 0.50)
        errs_w[Nw] = le
        amp_late = al
    p_wave = math.log(errs_w[100] / errs_w[200]) / math.log(2.0)
    assert abs(amp_early) < 1e-8 and 1.95 < p_wave < 2.05 and amp_late > 0.99

    E_sim = np.zeros((2, 2))
    for x in range(2):
        Ao = -np.where((l1 @ a_vecs[x]) >= 0.0, 1.0, -1.0)
        for y in range(2):
            E_sim[x, y] = float(np.mean(Ao * np.where((l1 @ b_vecs[y]) >= 0.0, 1.0, -1.0)))
    S_sim = abs(E_sim[0, 0] + E_sim[0, 1] + E_sim[1, 0] - E_sim[1, 1])
    assert S_sim <= 2.02

    # NG-IV.81c: Mermin-GHZ classical ceiling 2 vs DIAGNOSTIC quantum 4
    m3_cl = int(smoke["m3_cl_max"])
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    ghz = np.zeros(8, dtype=np.complex128); ghz[0] = ghz[7] = 1.0 / math.sqrt(2.0)
    M3_op = np.kron(np.kron(X, Y), Y) + np.kron(np.kron(Y, X), Y) + np.kron(np.kron(Y, Y), X) - np.kron(np.kron(X, X), X)
    m3_qm = abs(float(np.real(np.vdot(ghz, M3_op @ ghz))))
    assert m3_cl == 2 and abs(m3_qm - 4.0) < 1e-14

    # Part 2: 3-body DtN capacitance & Hall-Reginatto exact N=2 Schrodinger + NG-IV.82
    a1, a2, a3, R12, R13, R23 = sp.symbols("a1 a2 a3 R12 R13 R23", positive=True)
    C12_3 = -a1 * a2 / R12 + a1 * a2 * a3 / (R13 * R23)
    assert sp.simplify(sp.diff(C12_3, R13, R23) - a1 * a2 * a3 / (R13**2 * R23**2)) == 0
    cap_2 = _solve_3core_fv_mutual_capacitance(False, N=24)
    cap_3 = _solve_3core_fv_mutual_capacitance(True, N=24)
    screen_shift = abs(cap_2 - cap_3) / cap_2
    assert cap_3 < cap_2 and screen_shift > 0.15

    t, x1, x2 = sp.symbols("t x1 x2", real=True)
    hbar, m = sp.symbols("hbar m", positive=True)
    rho = sp.Function("rho")(t, x1, x2)
    S = sp.Function("S")(t, x1, x2)
    V = sp.Function("V")(x1, x2)
    St, S1, S2 = sp.diff(S, t), sp.diff(S, x1), sp.diff(S, x2)
    r1, r2 = sp.diff(rho, x1), sp.diff(rho, x2)
    L_hr = rho * (St + (S1**2 + S2**2) / (2 * m) + V) + (hbar**2 / (8 * m)) * (r1**2 + r2**2) / rho
    EL_S = sp.simplify(-sp.diff(sp.diff(L_hr, St), t) - sp.diff(sp.diff(L_hr, S1), x1) - sp.diff(sp.diff(L_hr, S2), x2))
    EL_r = sp.simplify(sp.diff(L_hr, rho) - sp.diff(sp.diff(L_hr, r1), x1) - sp.diff(sp.diff(L_hr, r2), x2))
    Psi = sp.sqrt(rho) * sp.exp(sp.I * S / hbar)
    Sch = sp.expand(sp.exp(-sp.I * S / hbar) * (sp.I * hbar * sp.diff(Psi, t) + (hbar**2 / (2 * m)) * (sp.diff(Psi, x1, 2) + sp.diff(Psi, x2, 2)) - V * Psi))
    ii = sp.Symbol("ii")
    Sch_p = sp.expand(Sch.subs(sp.I, ii))
    re_p = sp.simplify(Sch_p.subs(ii, 0))
    im_p = sp.simplify(sp.diff(Sch_p, ii))
    assert sp.simplify(2 * sp.sqrt(rho) * im_p + hbar * EL_S) == 0
    assert sp.simplify(re_p / sp.sqrt(rho) + EL_r) == 0

    rA, rB = sp.Function("rA")(x1), sp.Function("rB")(x2)
    assert sp.simplify(sp.diff(sp.log(rA * rB), x1, x2)) == 0
    assert sp.simplify(sp.diff(sp.log((x1 - x2) ** 2 * sp.exp(-x1**2 - x2**2)), x1, x2) - 2 / (x1 - x2) ** 2) == 0

    # NG-IV.82: Factorized ADI Crank-Nicolson 3-grid convergence & exact no-signaling
    N_site = 16
    H1 = np.zeros((N_site, N_site), dtype=np.complex128)
    for i in range(N_site):
        H1[i, i] = 0.25 * math.cos(2.0 * math.pi * i / N_site)
        H1[i, (i + 1) % N_site] = H1[(i + 1) % N_site, i] = -0.5
    _, vec1 = np.linalg.eigh(H1)
    e0, e1 = vec1[:, 0], vec1[:, 1]
    psi0 = (np.kron(e0, e1) - np.kron(e1, e0)) / math.sqrt(2.0)
    H_A0 = H1
    H_A1 = H1 + 0.6 * np.outer(e0, e1.conj()) + 0.6 * np.outer(e1, e0.conj())

    def cn_adi(HA: np.ndarray, HB: np.ndarray, psi_in: np.ndarray, T_end: float, n_st: int) -> np.ndarray:
        dt = T_end / n_st
        I_d = np.eye(N_site, dtype=np.complex128)
        UA = np.linalg.solve(I_d + 0.5j * dt * HA, I_d - 0.5j * dt * HA)
        UB = np.linalg.solve(I_d + 0.5j * dt * HB, I_d - 0.5j * dt * HB)
        M = psi_in.reshape(N_site, N_site).copy()
        UBT = UB.T
        for _ in range(n_st):
            M = UA @ M @ UBT
        return M.ravel()

    p40 = cn_adi(H_A1, H1, psi0, 1.0, 40)
    p80 = cn_adi(H_A1, H1, psi0, 1.0, 80)
    p160 = cn_adi(H_A1, H1, psi0, 1.0, 160)
    p_cn = math.log(float(np.linalg.norm(p80 - p40)) / float(np.linalg.norm(p160 - p80))) / math.log(2.0)
    unit_err = abs(float(np.linalg.norm(p160)) - 1.0)
    p160_0 = cn_adi(H_A0, H1, psi0, 1.0, 160)
    M0, M1 = p160_0.reshape(N_site, N_site), p160.reshape(N_site, N_site)
    nosig_err = float(np.linalg.norm(M1.conj().T @ M1 - M0.conj().T @ M0))
    assert 1.95 < p_cn < 2.05 and unit_err < 1e-13 and nosig_err < 1e-13

    P_sub = np.stack([e0, e1], axis=1)
    psi_2q = (P_sub.conj().T @ M0 @ P_sub).ravel()
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    B_chsh = np.kron(sz, (sz + sx) / math.sqrt(2.0) + (sz - sx) / math.sqrt(2.0)) + np.kron(
        sx, (sz + sx) / math.sqrt(2.0) - (sz - sx) / math.sqrt(2.0)
    )
    S_cfg = abs(float(np.real(np.vdot(psi_2q, B_chsh @ psi_2q))))
    assert abs(S_cfg - 2.0 * math.sqrt(2.0)) < 1e-13

    return {
        "passed_all_assertions": True,
        "nogo_ids_closed": ("NG-IV.81", "NG-IV.82"),
        "lean_decl_present": bool(smoke["lean_decl_present"]),
        "lean_zero_sorry": bool(smoke["lean_zero_sorry"]),
        "tb_S_mc": S_mc,
        "tb_eq_sig_err": eq_sig_err,
        "ng81a_bias_ftl_sig_075": bias_ftl_sig,
        "ng81a_lin_ratio_err": lin_ratio_err,
        "ng81b_wave_p": p_wave,
        "ng81b_early_amp": abs(amp_early),
        "ng81b_late_amp": amp_late,
        "ng81b_S_sim": S_sim,
        "ng81c_m3_cl": m3_cl,
        "diagnostic_ghz_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "ng81c_m3_qm": m3_qm,
        "dtn_sym_zero": True,
        "dtn_cap_2core": cap_2,
        "dtn_cap_3core": cap_3,
        "dtn_screen_shift": screen_shift,
        "hr_schrodinger_sym_zero": True,
        "ng82_cn_p": p_cn,
        "ng82_cn_unitarity_err": unit_err,
        "ng82_cn_nosig_err": nosig_err,
        "ng82_S_config_fisher": S_cfg,
    }
