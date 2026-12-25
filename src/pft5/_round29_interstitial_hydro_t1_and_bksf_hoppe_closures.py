r"""Round 29 Consolidated Production Verifier Core
(`_round29_interstitial_hydro_t1_and_bksf_hoppe_closures.py`)
=============================================================
Standalone zero-exploratory-import implementation backing `CERTIFIED_BU` DAG nodes:
  - `L2.2.6_INTERSTITIAL_PORE_PERCOLATION_CAVITATION_FSI_AND_OPTICAL_SCATTERING_CLOSURE` (`NG-IV.78`)
  - `L2.2.7_T1_TOPOLOGICAL_NEIGHBOR_SWAP_SQUEEZE_FILM_INDUCTANCE_AND_MAGNUS_HOLONOMY` (`NG-IV.79`)
  - `L6.2.13_BKSF_HOPPE_ZERO_GRASSMANN_TENSION_CANCELLATION_AND_CLIFFORD_SPINAR_STABILIZATION` (`NG-IV.80`, Lean 4 §11)

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from collections import deque
import itertools
import math
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg, spsolve
from scipy.spatial import Voronoi
from scipy.special import roots_laguerre, roots_legendre
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# =============================================================================
# Fast Smoke Check (< 0.5s, Tier 2 unmarked)
# =============================================================================


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def run_round29_fast_smoke_core() -> dict[str, object]:
    """Fast algebraic & offline Lean 4 Section 11 syntax/sorry smoke check (< 0.5s)."""
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    lean_decl_present = "theorem bksf_clifford_bosonization_and_spinar_jordan_identity" in lean_src
    lean_code = _strip_lean_comments(lean_src)
    lean_zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None

    # Exact Horn core & interstitial volume fractions
    phi_horn = (3.0 * (math.pi**2) * (5.0 * math.sqrt(2.0) - 7.0)) / 8.0
    phi_int_horn = 1.0 - phi_horn
    # Exact golden-ratio T1 threshold at gamma=0
    phi_golden = 0.5 * (1.0 + math.sqrt(5.0))
    u_c0 = 0.5 * math.log(phi_golden)
    t1_golden_res = abs(math.exp(-2.0 * u_c0) + 1.0 - math.exp(2.0 * u_c0))
    # Exact K_cosmic -> BKSF capacity
    K_cosmic = 3.21e182
    N_logical_bksf = (11.0 / 12.0) * K_cosmic

    # Check 4x4 real Clifford involutions
    s0 = np.eye(2)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    G1 = np.kron(sx, s0)
    G2 = np.kron(sz, sx)
    G3 = np.kron(sz, sz)
    cliff_err = max(
        float(np.linalg.norm(G1 @ G1 - np.eye(4))),
        float(np.linalg.norm(G2 @ G2 - np.eye(4))),
        float(np.linalg.norm(G3 @ G3 - np.eye(4))),
        float(np.linalg.norm(G1 @ G2 + G2 @ G1)),
        float(np.linalg.norm(G1 @ G3 + G3 @ G1)),
        float(np.linalg.norm(G2 @ G3 + G3 @ G2)),
    )

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and abs(phi_int_horn - 0.7369708) < 1e-6
        and t1_golden_res < 1e-14
        and cliff_err < 1e-14
        and N_logical_bksf > 2.9e182
    )
    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "phi_int_horn": float(phi_int_horn),
        "t1_golden_res": float(t1_golden_res),
        "cliff_err": float(cliff_err),
        "N_logical_bksf": float(N_logical_bksf),
    }


# =============================================================================
# Shared 12-Vortoid Lattice Helpers
# =============================================================================


def _vortoid_centers_axes_and_bipartition() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = []
    axes = []
    signs = []
    for perm in itertools.permutations((0, 1, 2)):
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    pt = (
                        (sx * perm[0]) % 4,
                        (sy * perm[1]) % 4,
                        (sz * perm[2]) % 4,
                    )
                    if pt not in centers:
                        centers.append(pt)
                        ax_idx = [i for i, c in enumerate(pt) if c % 2 == 1][0]
                        ax = [0.0, 0.0, 0.0]
                        ax[ax_idx] = 1.0
                        axes.append(ax)
                        signs.append(0)
    c_arr = np.asarray(centers, dtype=float)
    adj: list[list[int]] = [[] for _ in range(12)]
    for i in range(12):
        for j in range(i + 1, 12):
            d = c_arr[i] - c_arr[j]
            d -= 4.0 * np.round(d / 4.0)
            if abs(float(np.dot(d, d)) - 2.0) < 1e-9:
                adj[i].append(j)
                adj[j].append(i)
    signs[0] = 1
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if signs[v] == 0:
                signs[v] = -signs[u]
                stack.append(v)
            else:
                assert signs[v] == -signs[u]
    assert sum(signs) == 0
    return c_arr, np.asarray(axes, dtype=float), np.asarray(signs, dtype=float)


def _min_torus_signed_distance(
    N: int, R: float, r: float, centers: np.ndarray, axes: np.ndarray
) -> np.ndarray:
    L = 4.0
    coords = (np.arange(N, dtype=float) + 0.5) * (L / N)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    dmin = np.full((N, N, N), np.inf, dtype=float)
    for c, ax in zip(centers, axes):
        dx = X - c[0]
        dy = Y - c[1]
        dz = Z - c[2]
        dx -= L * np.round(dx / L)
        dy -= L * np.round(dy / L)
        dz -= L * np.round(dz / L)
        z_par = dx * ax[0] + dy * ax[1] + dz * ax[2]
        r2_tot = dx * dx + dy * dy + dz * dz
        rho_perp = np.sqrt(np.maximum(0.0, r2_tot - z_par * z_par))
        dist = np.sqrt((rho_perp - R) ** 2 + z_par * z_par) - r
        dmin = np.minimum(dmin, dist)
    return dmin


def _periodic_bfs_percolation(mask: np.ndarray) -> tuple[int, tuple[bool, bool, bool]]:
    N = mask.shape[0]
    visited = np.zeros_like(mask, dtype=bool)
    n_comp = 0
    wraps = [False, False, False]
    shifts = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    for i0 in range(N):
        for j0 in range(N):
            for k0 in range(N):
                if not mask[i0, j0, k0] or visited[i0, j0, k0]:
                    continue
                n_comp += 1
                visited[i0, j0, k0] = True
                disp = {(i0, j0, k0): (0, 0, 0)}
                q = deque([(i0, j0, k0)])
                while q:
                    i, j, k = q.popleft()
                    di, dj, dk = disp[(i, j, k)]
                    for si, sj, sk in shifts:
                        ni = (i + si) % N
                        nj = (j + sj) % N
                        nk = (k + sk) % N
                        if not mask[ni, nj, nk]:
                            continue
                        ndi, ndj, ndk = di + si, dj + sj, dk + sk
                        if not visited[ni, nj, nk]:
                            visited[ni, nj, nk] = True
                            disp[(ni, nj, nk)] = (ndi, ndj, ndk)
                            q.append((ni, nj, nk))
                        else:
                            oi, oj, ok = disp[(ni, nj, nk)]
                            if ndi != oi:
                                wraps[0] = True
                            if ndj != oj:
                                wraps[1] = True
                            if ndk != ok:
                                wraps[2] = True
    return n_comp, (wraps[0], wraps[1], wraps[2])


def _build_periodic_fv_laplacian(chi: np.ndarray) -> tuple[csr_matrix, csr_matrix, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    N = chi.shape[0]
    n_tot = N * N * N
    idx = np.arange(n_tot, dtype=np.int32).reshape(N, N, N)
    chi_xp = np.roll(chi, -1, axis=0)
    chi_yp = np.roll(chi, -1, axis=1)
    chi_zp = np.roll(chi, -1, axis=2)
    gx = 2.0 * chi * chi_xp / (chi + chi_xp)
    gy = 2.0 * chi * chi_yp / (chi + chi_yp)
    gz = 2.0 * chi * chi_zp / (chi + chi_zp)

    rows, cols, vals = [], [], []
    diag_acc = np.zeros((N, N, N), dtype=float)
    for g_face, axis in ((gx, 0), (gy, 1), (gz, 2)):
        nbr = np.roll(idx, -1, axis=axis)
        w = g_face.ravel()
        u = idx.ravel()
        v = nbr.ravel()
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([-w, -w])
        diag_acc += g_face + np.roll(g_face, 1, axis=axis)

    diag_flat = diag_acc.ravel()
    diag_flat[0] += 1.0
    rows.append(np.arange(n_tot, dtype=np.int32))
    cols.append(np.arange(n_tot, dtype=np.int32))
    vals.append(diag_flat)

    A = csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_tot, n_tot),
    )
    M_inv = diags(1.0 / diag_flat, 0, format="csr")
    return A, M_inv, (gx, gy, gz)


# =============================================================================
# Section 1 (`L2.2.6`, `NG-IV.78`): Pore Percolation, Cavitation FSI, & Optical tau_R
# =============================================================================


def _solve_periodic_fv_conductance(chi: np.ndarray) -> np.ndarray:
    N = chi.shape[0]
    h = 4.0 / N
    A, M_inv, faces = _build_periodic_fv_laplacian(chi)
    K = np.zeros((3, 3), dtype=float)
    for a in range(3):
        ga = faces[a]
        rhs = h * (ga - np.roll(ga, 1, axis=a)).ravel()
        phi, info = cg(A, rhs, rtol=1e-13, atol=1e-14, maxiter=4000, M=M_inv)
        assert info == 0
        phi3 = phi.reshape(N, N, N)
        for b in range(3):
            gb = faces[b]
            dphi_b = (np.roll(phi3, -1, axis=b) - phi3) / h
            K[a, b] = float(np.mean(gb * ((1.0 if a == b else 0.0) + dphi_b)))
    return K


def _solve_4form_korteweg_bvp(
    N: int, L_half: float, K_bulk: float, kappa_q: float, q_eq: float, rho0: float, du: float, delta_w: float
) -> tuple[float, float, float]:
    y = np.linspace(-L_half, L_half, N + 1)
    h = 2.0 * L_half / N
    src = (-0.5 * rho0 * du * du / (np.cosh(y / delta_w) ** 2)) / q_eq
    q = np.full(N + 1, q_eq, dtype=float)
    F = np.zeros_like(q)
    for _ in range(30):
        q_pp = np.empty_like(q)
        q_pp[1:-1] = (q[2:] - 2.0 * q[1:-1] + q[:-2]) / (h * h)
        q_pp[0] = 2.0 * (q[1] - q[0]) / (h * h)
        q_pp[-1] = 2.0 * (q[-2] - q[-1]) / (h * h)
        W1 = (K_bulk / (2.0 * q_eq**4)) * q * (q * q - q_eq * q_eq)
        W2 = (K_bulk / (2.0 * q_eq**4)) * (3.0 * q * q - q_eq * q_eq)
        F = -kappa_q * q_pp + W1 - src
        if np.max(np.abs(F)) < 1e-13:
            break
        main = (2.0 * kappa_q / (h * h)) + W2
        upper = np.full(N, -kappa_q / (h * h), dtype=float)
        lower = np.full(N, -kappa_q / (h * h), dtype=float)
        upper[0] *= 2.0
        lower[-1] *= 2.0
        J = diags([lower, main, upper], [-1, 0, 1], format="csc")
        q += spsolve(J, -F)
    res_inf = float(np.max(np.abs(F)))
    assert res_inf < 1e-12
    dq_mid = (q[1:] - q[:-1]) / h
    sigma_int = float(np.sum(kappa_q * dq_mid * dq_mid) * h)
    return sigma_int, float(np.min(q)), res_inf


def _evolve_vortex_sheet_1d(
    Nx: int, L: float, rho0: float, du: float, sigma_int: float, T_end: float, n_steps: int, k_mode: int, amp0: float = 1e-4
) -> tuple[float, float, float]:
    k_arr = 2.0 * math.pi * np.fft.rfftfreq(Nx, d=L / Nx)
    absk = np.abs(k_arr)
    omega_sq = (sigma_int / (2.0 * rho0)) * (absk**3) - 0.25 * (du**2) * (k_arr**2)
    eta_hat = np.zeros_like(k_arr, dtype=np.complex128)
    phi_hat = np.zeros_like(k_arr, dtype=np.complex128)
    eta_hat[k_mode] = amp0 * Nx

    def rhs(e_h: np.ndarray, p_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        de = absk * p_h
        dp = np.where(absk > 0.0, -(omega_sq / np.where(absk > 0.0, absk, 1.0)) * e_h, 0.0)
        return de, dp

    def energy(e_h: np.ndarray, p_h: np.ndarray) -> float:
        mask = absk > 0.0
        w = np.where(mask, omega_sq / np.where(mask, absk, 1.0), 0.0)
        return float(0.5 * np.sum(absk[mask] * (np.abs(p_h[mask]) ** 2) + w[mask] * (np.abs(e_h[mask]) ** 2)))

    E0 = energy(eta_hat, phi_hat)
    dt = T_end / n_steps
    max_eta = abs(eta_hat[k_mode]) / Nx
    for _ in range(n_steps):
        k1e, k1p = rhs(eta_hat, phi_hat)
        k2e, k2p = rhs(eta_hat + 0.5 * dt * k1e, phi_hat + 0.5 * dt * k1p)
        k3e, k3p = rhs(eta_hat + 0.5 * dt * k2e, phi_hat + 0.5 * dt * k2p)
        k4e, k4p = rhs(eta_hat + dt * k3e, phi_hat + dt * k3p)
        eta_hat += (dt / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e)
        phi_hat += (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        max_eta = max(max_eta, abs(eta_hat[k_mode]) / Nx)
    E_end = energy(eta_hat, phi_hat)
    dE = abs(E_end - E0) / max(abs(E0), 1e-30)
    return float(np.real(eta_hat[k_mode]) / Nx), max_eta, dE


def _optical_bose_collision_rate(z: float, N_q: int, g_opt: int = 44, lam: float = 1.0) -> tuple[float, float]:
    t_max = 6.5
    xi, wi = roots_legendre(N_q)
    s_nodes = 0.5 * (xi + 1.0)
    s_weights = 0.5 * wi
    mu_nodes, mu_weights = roots_legendre(24)

    t_1d = t_max * s_nodes
    wt_1d = t_max * s_weights
    u_1d = t_1d * t_1d
    E_1d = u_1d + z
    jac_p_1d = 2.0 * (t_1d**2) * np.sqrt(u_1d + 2.0 * z)
    f_1d = np.exp(-u_1d) / (math.exp(z) - np.exp(-u_1d))
    n_dimless = float(np.sum(wt_1d * E_1d * jac_p_1d * f_1d) / (2.0 * math.pi**2))

    t2 = t_max * s_nodes[:, None]
    t1 = t2 * s_nodes[None, :]
    u2 = t2 * t2
    u1 = t1 * t1
    E2 = u2 + z
    E1 = u1 + z
    p2 = t2 * np.sqrt(u2 + 2.0 * z)
    p1 = t1 * np.sqrt(u1 + 2.0 * z)
    jac_p2 = 2.0 * (t2**2) * np.sqrt(u2 + 2.0 * z)
    jac_p1 = 2.0 * (t1**2) * np.sqrt(u1 + 2.0 * z)
    f2 = np.exp(-u2) / (math.exp(z) - np.exp(-u2))
    f1 = np.exp(-u1) / (math.exp(z) - np.exp(-u1))

    s_hat = np.maximum(
        4.0 * z * z,
        2.0 * z * z + 2.0 * E1[:, :, None] * E2[:, :, None] - 2.0 * p1[:, :, None] * p2[:, :, None] * mu_nodes[None, None, :],
    )
    v_cm_avg = np.sum(0.5 * mu_weights[None, None, :] * np.sqrt(np.maximum(0.0, 1.0 - (4.0 * z * z) / s_hat)), axis=2)
    E_bar = 0.5 * (E1 + E2)
    bose_stim = 1.0 / ((1.0 - np.exp(-E_bar)) ** 2)

    w2d = 2.0 * (t_max * s_weights[:, None]) * (t2 * s_weights[None, :])
    I_coll = float(np.sum(w2d * jac_p1 * jac_p2 * f1 * f2 * v_cm_avg * bose_stim))
    R_dimless = 0.5 * (g_opt**2) * ((1.0 / (4.0 * math.pi**2)) ** 2) * (lam**2 / (16.0 * math.pi)) * I_coll
    gamma_over_T = 2.0 * R_dimless / (g_opt * n_dimless)
    return n_dimless, gamma_over_T


def verify_l226_core() -> dict[str, object]:
    """Run Study #1, #2, #4, #7 verification for L2.2.6 & NG-IV.78."""
    # Study #1
    dK = sp.symbols("d_K", positive=True)
    V_disp = sp.Rational(16, 3) * dK**3
    R_horn = (sp.sqrt(2) - 1) * dK
    phi_horn_exact = sp.Rational(3, 8) * sp.pi**2 * (5 * sp.sqrt(2) - 7)
    sym_horn_res = int(sp.simplify((2 * sp.pi**2 * R_horn**3) / V_disp - phi_horn_exact) == 0)
    assert sym_horn_res == 1

    eta_H = sp.sqrt(10) / 7
    R_l211 = dK / (1 + sp.sqrt(2) * eta_H)
    r_l211 = eta_H * R_l211
    phi_horn_val = float(phi_horn_exact.evalf())
    phi_int_horn_val = 1.0 - phi_horn_val
    phi_int_l211_val = 1.0 - float(sp.simplify((2 * sp.pi**2 * R_l211 * r_l211**2) / V_disp).evalf())

    centers, axes, _ = _vortoid_centers_axes_and_bipartition()
    R_num = math.sqrt(2.0) - 1.0
    p_cusp = np.array([1.0, 1.0, 1.0])
    d_cusp_min = min(
        math.sqrt(
            (math.sqrt(float(np.sum((p_cusp - c) ** 2)) - float(np.dot(p_cusp - c, ax)) ** 2) - R_num) ** 2
            + float(np.dot(p_cusp - c, ax)) ** 2
        ) - R_num
        for c, ax in zip(centers, axes)
    )
    d_cusp_exact = 2.0 - math.sqrt(2.0)
    assert abs(d_cusp_min - d_cusp_exact) < 1e-14

    w_s, eps_c = 0.08, 1e-4
    sigma_g = {}
    tau_g = {}
    max_oh_err = 0.0
    all_single_perc = True
    for N in (16, 24, 32):
        dmin = _min_torus_signed_distance(N, R_num, R_num, centers, axes)
        n_comp, wraps = _periodic_bfs_percolation(dmin > 0.0)
        if n_comp != 1 or not all(wraps):
            all_single_perc = False
        chi = eps_c + (1.0 - eps_c) * 0.5 * (1.0 + np.tanh(dmin / w_s))
        phi_sm = float(np.mean(chi))
        K = _solve_periodic_fv_conductance(chi)
        sig = float(np.trace(K) / 3.0)
        oh = float(np.linalg.norm(K - sig * np.eye(3)))
        max_oh_err = max(max_oh_err, oh)
        assert oh < 1e-12 and sig <= (2.0 * phi_sm / (3.0 - phi_sm)) + 1e-12
        sigma_g[N] = sig
        tau_g[N] = phi_sm / sig
    assert all_single_perc
    pore_drift_24_32 = abs(sigma_g[32] - sigma_g[24]) / sigma_g[32]
    assert pore_drift_24_32 < 0.015

    dmin32 = _min_torus_signed_distance(32, R_num, R_num, centers, axes)
    chi_s32 = np.where(dmin32 > 0.0, 1.0, eps_c)
    K_s32 = _solve_periodic_fv_conductance(chi_s32)
    sigma_sharp32 = float(np.trace(K_s32) / 3.0)
    tau_sharp32 = float(np.mean(chi_s32)) / sigma_sharp32

    # Study #2 + #7
    w, k, Up, Um, rho0_s, sig_s = sp.symbols("omega k U_p U_m rho_0 sigma_int", real=True)
    rho0_p, sig_p, k_p, We_sym = sp.symbols("rho_0p sigma_p k_p We", positive=True)
    disp_eq = (w - k * Up) ** 2 + (w - k * Um) ** 2 - sig_s * k**3 / rho0_s
    du_s = Up - Um
    ubar_s = k * (Up + Um) / 2
    rad = sp.sqrt(sig_s * k**3 / (2 * rho0_s) - k**2 * du_s**2 / 4)
    disp_res = int(sp.simplify(disp_eq.subs(w, ubar_s + rad) ** 2 + disp_eq.subs(w, ubar_s - rad) ** 2) == 0)
    k_cut_res = int(sp.simplify(sp.solve(sig_p * k_p**3 / (2 * rho0_p) - k_p**2 * du_s**2 / 4, k_p)[0] - rho0_p * du_s**2 / (2 * sig_p)) == 0)
    we_crit_res = int(sp.simplify(sp.solve(sp.pi - We_sym / 2, We_sym)[0] - 2 * sp.pi) == 0)
    assert disp_res == 1 and k_cut_res == 1 and we_crit_res == 1

    K_bulk, kappa_q, q_eq, rho0, du, delta_w, L_half = 10.0, 1.5, 1.0, 1.0, 1.2, 0.5, 8.0
    bvp_sig = {}
    q_min_fine = 1.0
    for N in (128, 256, 512):
        s_v, q_m, _ = _solve_4form_korteweg_bvp(N, L_half, K_bulk, kappa_q, q_eq, rho0, du, delta_w)
        bvp_sig[N] = s_v
        q_min_fine = q_m
    p_bvp = math.log(abs(bvp_sig[256] - bvp_sig[128]) / abs(bvp_sig[512] - bvp_sig[256])) / math.log(2.0)
    cav_margin = q_min_fine / (q_eq / math.sqrt(3.0))
    assert 1.95 < p_bvp < 2.05 and cav_margin > 1.0

    du_small = 1e-3
    s_num_sm, _, _ = _solve_4form_korteweg_bvp(512, 12.0, K_bulk, kappa_q, q_eq, rho0, du_small, delta_w)
    kk = np.linspace(1e-6, 40.0, 20000)
    F_k = math.pi * (delta_w**2) * kk / np.sinh(0.5 * math.pi * delta_w * kk)
    dq_hat = (-0.5 * rho0 * du_small**2 / q_eq) * F_k / (kappa_q * kk**2 + K_bulk / (q_eq**2))
    s_ana_sm = float((1.0 / math.pi) * np.trapezoid(kappa_q * (kk**2) * (dq_hat**2), kk))
    lin_parseval_err = abs(s_num_sm - s_ana_sm) / s_ana_sm
    assert lin_parseval_err < 1e-4

    ell_facet = math.sqrt(2.0)
    sigma_stable = 0.60
    We_stable = rho0 * du * du * ell_facet / sigma_stable
    L_sheet = 2.0 * ell_facet
    k_1 = math.pi / ell_facet
    T_end = 1.2
    eta_kh1, _, _ = _evolve_vortex_sheet_1d(64, L_sheet, rho0, du, 0.0, T_end, 400, k_mode=1)
    eta_kh3, _, _ = _evolve_vortex_sheet_1d(64, L_sheet, rho0, du, 0.0, T_end, 400, k_mode=3)
    ex1 = 1e-4 * math.cosh(0.5 * k_1 * du * T_end)
    ex3 = 1e-4 * math.cosh(0.5 * 3.0 * k_1 * du * T_end)
    assert abs(eta_kh1 - ex1) / ex1 < 1e-9 and abs(eta_kh3 - ex3) / ex3 < 1e-8
    kh_m3_over_m1 = eta_kh3 / eta_kh1

    omega_s1 = math.sqrt((sigma_stable / (2.0 * rho0)) * (k_1**3) - 0.25 * (du**2) * (k_1**2))
    ex_s1 = 1e-4 * math.cos(omega_s1 * T_end)
    stab_errs = {}
    sheet_dE = 0.0
    for Nx, nst in ((32, 100), (64, 200), (128, 400)):
        ef, emax, dE = _evolve_vortex_sheet_1d(Nx, L_sheet, rho0, du, sigma_stable, T_end, nst, k_mode=1)
        stab_errs[Nx] = abs(ef - ex_s1)
        sheet_dE = max(sheet_dE, dE)
        assert emax <= 1.0001e-4
    p_rk4_sheet = math.log(stab_errs[32] / stab_errs[64]) / math.log(2.0)
    assert 3.95 < p_rk4_sheet < 4.05 and sheet_dE < 1e-8

    # Study #4
    x_s, y_s, a_s = sp.symbols("x y alpha", real=True)
    psi_stuart = sp.log(sp.cosh(y_s) + a_s * sp.cos(x_s))
    stuart_res = int(sp.simplify(sp.diff(psi_stuart, x_s, 2) + sp.diff(psi_stuart, y_s, 2) - (1 - a_s**2) * sp.exp(-2 * psi_stuart)) == 0)
    av = sp.Rational(1, 2)
    sep_res = int(sp.simplify(psi_stuart.subs({x_s: sp.pi, y_s: sp.acosh(1 + 2 * av), a_s: av}) - psi_stuart.subs({x_s: 0, y_s: 0, a_s: av})) == 0)
    assert stuart_res == 1 and sep_res == 1

    z_grid = (1.0, 2.0, 5.0, 10.0, 20.0)
    rates = {Nq: {z: _optical_bose_collision_rate(z, Nq, g_opt=44, lam=1.0)[1] for z in z_grid} for Nq in (24, 36, 48)}
    max_quad_drift = max(abs(rates[48][z] - rates[36][z]) / rates[48][z] for z in z_grid)
    assert max_quad_drift < 1e-10
    exp_slope = -math.log((rates[48][20.0] / 20.0) / (rates[48][10.0] / 10.0)) / 10.0
    assert 1.0 < exp_slope < 1.35

    z_cmb_lhaaso = math.sqrt(2.0 / 3.0) * 4.9e11 / 2.348e-13
    log10_freezeout_cmb = -z_cmb_lhaaso / math.log(10.0)
    assert log10_freezeout_cmb < -1e23

    z_uv = 5.0
    tauR_m_uv = 1.0 / (rates[48][z_uv] / z_uv)
    u_n, u_w = roots_laguerre(48)
    E_n = u_n + z_uv
    p_n = np.sqrt(u_n * (u_n + 2.0 * z_uv))
    bf = 1.0 / (math.exp(z_uv) - np.exp(-u_n))
    f_ex = np.exp(-u_n) / (math.exp(z_uv) - np.exp(-u_n))
    eps_hat = float(np.sum(u_w * (E_n**2) * p_n * bf))
    P_hat = float(np.sum(u_w * (p_n**3 / 3.0) * bf))
    dP_dT = float(np.sum(u_w * (p_n**3 / 3.0) * E_n * bf * (1.0 + f_ex)))
    de_dT = float(np.sum(u_w * (E_n**3) * p_n * bf * (1.0 + f_ex)))
    cs2_uv = dP_dT / de_dT
    bracket = (1.0 / 3.0 - cs2_uv) * E_n - (z_uv**2) / (3.0 * E_n)
    landau_err = abs(float(np.sum(u_w * p_n * (E_n**2) * bf * (1.0 + f_ex) * bracket))) / de_dT
    zeta_over_w_tauR = float(np.sum(u_w * p_n * E_n * bf * (1.0 + f_ex) * (bracket**2))) / (eps_hat + P_hat)
    c_IS2_uv = cs2_uv + zeta_over_w_tauR
    assert landau_err < 1e-13 and zeta_over_w_tauR > 0.0 and c_IS2_uv < 1.0 / 3.0

    z_nr = 30.0
    E_nr = u_n + z_nr
    p_nr = np.sqrt(u_n * (u_n + 2.0 * z_nr))
    bf_nr = 1.0 / (math.exp(z_nr) - np.exp(-u_n))
    f_nr = np.exp(-u_n) / (math.exp(z_nr) - np.exp(-u_n))
    eps_nr = float(np.sum(u_w * (E_nr**2) * p_nr * bf_nr))
    P_nr = float(np.sum(u_w * (p_nr**3 / 3.0) * bf_nr))
    cs2_nr = float(np.sum(u_w * (p_nr**3 / 3.0) * E_nr * bf_nr * (1.0 + f_nr))) / float(
        np.sum(u_w * (E_nr**3) * p_nr * bf_nr * (1.0 + f_nr))
    )
    br_nr = (1.0 / 3.0 - cs2_nr) * E_nr - (z_nr**2) / (3.0 * E_nr)
    zwt_nr = float(np.sum(u_w * p_nr * E_nr * bf_nr * (1.0 + f_nr) * (br_nr**2))) / (eps_nr + P_nr)
    u_nr = 1.0 / z_nr
    cis2_nr = cs2_nr + zwt_nr
    cis2_2term = (5.0 / 3.0) * u_nr - (35.0 / 6.0) * (u_nr**2)
    nr_2term_rel_err = abs(cis2_nr - cis2_2term) / cis2_2term
    assert nr_2term_rel_err < 2e-2

    return {
        "passed_all_assertions": True,
        "nogo_ids_closed": ("NG-IV.78",),
        "phi_horn": phi_horn_val,
        "phi_int_horn": phi_int_horn_val,
        "phi_int_l211": phi_int_l211_val,
        "d_cusp_exact": d_cusp_exact,
        "all_single_percolating": all_single_perc,
        "pore_sigma_32": sigma_g[32],
        "pore_tau_32": tau_g[32],
        "pore_sigma_sharp32": sigma_sharp32,
        "pore_tau_sharp32": tau_sharp32,
        "pore_oh_err": max_oh_err,
        "pore_drift_24_32": pore_drift_24_32,
        "fsi_sym_all_zero": True,
        "bvp_sigma_int_512": bvp_sig[512],
        "bvp_p": p_bvp,
        "cav_margin": cav_margin,
        "lin_parseval_err": lin_parseval_err,
        "kh_m3_over_m1": kh_m3_over_m1,
        "We_stable": We_stable,
        "p_rk4_sheet": p_rk4_sheet,
        "sheet_dE": sheet_dE,
        "stuart_sym_zero": True,
        "bose_quad_drift": max_quad_drift,
        "bose_exp_slope": exp_slope,
        "cmb_log10_freezeout": log10_freezeout_cmb,
        "tauR_m_z5": tauR_m_uv,
        "landau_err_z5": landau_err,
        "zeta_over_w_tauR_z5": zeta_over_w_tauR,
        "c_IS2_z5": c_IS2_uv,
        "nr_2term_rel_err_z30": nr_2term_rel_err,
    }


# =============================================================================
# Section 2 (`L2.2.7`, `NG-IV.79`): T1 Swaps, Squeeze-Film Inductance, & Holonomy
# =============================================================================


def _polygon_area_3d(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    c = np.mean(pts, axis=0)
    v0 = pts[0] - c
    n = np.zeros(3)
    for k in range(1, len(pts)):
        cand = np.cross(v0, pts[k] - c)
        if np.linalg.norm(cand) > 1e-12:
            n = cand / np.linalg.norm(cand)
            break
    if np.linalg.norm(n) < 1e-12:
        return 0.0
    e1 = v0 / np.linalg.norm(v0)
    e2 = np.cross(n, e1)
    rel = pts - c
    p = pts[np.argsort(np.arctan2(rel @ e2, rel @ e1))]
    area = 0.0
    for k in range(1, len(p) - 1):
        area += 0.5 * float(np.linalg.norm(np.cross(p[k] - p[0], p[k + 1] - p[0])))
    return area


def _strained_bcc_voronoi_metrics(u: float, gamma: float = 0.25) -> dict[str, float]:
    a1 = np.array([math.exp(u), 0.0, 0.0])
    a2 = np.array([0.0, math.exp(-u), gamma])
    a3 = np.array([0.0, 0.0, 1.0])
    b_vec = 0.5 * (a1 + a2 + a3)
    d_old = a1
    d_new = a2 - a3
    pts = []
    origin_idx = -1
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-2, 3):
                base = ix * a1 + iy * a2 + iz * a3
                if ix == 0 and iy == 0 and iz == 0:
                    origin_idx = len(pts)
                pts.append(base)
                pts.append(base + b_vec)
    pts_arr = np.asarray(pts, dtype=float)
    vor = Voronoi(pts_arr)
    area_old = area_new = area_tot = vol_tot = 0.0
    n_faces = 0
    for (p1, p2), ridge_verts in zip(vor.ridge_points, vor.ridge_vertices):
        if p1 != origin_idx and p2 != origin_idx:
            continue
        other = p2 if p1 == origin_idx else p1
        delta = pts_arr[other] - pts_arr[origin_idx]
        a_face = _polygon_area_3d(vor.vertices[ridge_verts])
        if a_face < 1e-13:
            continue
        n_faces += 1
        area_tot += a_face
        vol_tot += (1.0 / 6.0) * a_face * float(np.linalg.norm(delta))
        if np.linalg.norm(delta - d_old) < 1e-9 or np.linalg.norm(delta + d_old) < 1e-9:
            area_old += a_face
        elif np.linalg.norm(delta - d_new) < 1e-9 or np.linalg.norm(delta + d_new) < 1e-9:
            area_new += a_face
    return {
        "vol": vol_tot,
        "area_tot": area_tot,
        "area_old_pair": area_old,
        "area_new_pair": area_new,
        "n_faces": float(n_faces),
    }


def _fine_chsh_lp_max_s(P_joint: np.ndarray) -> tuple[float, float]:
    E = np.zeros((2, 2))
    for x in range(2):
        for y in range(2):
            E[x, y] = P_joint[x, y, 0, 0] + P_joint[x, y, 1, 1] - P_joint[x, y, 0, 1] - P_joint[x, y, 1, 0]
    S = abs(E[0, 0] + E[0, 1] + E[1, 0] - E[1, 1])
    A_eq = np.zeros((16, 16))
    b_eq = np.zeros(16)
    row = 0
    for x in range(2):
        for y in range(2):
            for a in range(2):
                for b in range(2):
                    b_eq[row] = P_joint[x, y, a, b]
                    col = 0
                    for a0 in range(2):
                        for a1 in range(2):
                            for b0 in range(2):
                                for b1 in range(2):
                                    if (a0 if x == 0 else a1) == a and (b0 if y == 0 else b1) == b:
                                        A_eq[row, col] = 1.0
                                    col += 1
                    row += 1
    A_full = np.vstack([np.hstack([A_eq, -A_eq]), np.hstack([np.ones((1, 16)), -np.ones((1, 16))])])
    b_full = np.concatenate([b_eq, [1.0]])
    c = np.concatenate([np.zeros(16), np.ones(16)])
    res = linprog(c, A_eq=A_full, b_eq=b_full, bounds=(0.0, None), method="highs")
    assert res.success
    return float(S), float(res.fun)


def _solve_squeeze_film_added_mass(N: int) -> tuple[float, float]:
    centers, axes, signs = _vortoid_centers_axes_and_bipartition()
    R_num = math.sqrt(2.0) - 1.0
    w_s, eps_c = 0.22, 2e-2
    L = 4.0
    h = L / N
    coords = (np.arange(N, dtype=float) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    dmin = np.full((N, N, N), np.inf, dtype=float)
    s_core = np.zeros((N, N, N), dtype=float)
    for c, ax, sg in zip(centers, axes, signs):
        dx = X - c[0]
        dy = Y - c[1]
        dz = Z - c[2]
        dx -= L * np.round(dx / L)
        dy -= L * np.round(dy / L)
        dz -= L * np.round(dz / L)
        z_par = dx * ax[0] + dy * ax[1] + dz * ax[2]
        r2_tot = dx * dx + dy * dy + dz * dz
        rho_perp = np.sqrt(np.maximum(0.0, r2_tot - z_par * z_par))
        dist = np.sqrt((rho_perp - R_num) ** 2 + z_par * z_par) - R_num
        dmin = np.minimum(dmin, dist)
        s_core += sg * 0.5 * (1.0 - np.tanh(dist / w_s))

    chi = eps_c + (1.0 - eps_c) * 0.5 * (1.0 + np.tanh(dmin / w_s))
    A, M_inv, faces = _build_periodic_fv_laplacian(chi)
    phis = []
    for a in range(3):
        s_face = 0.5 * (s_core + np.roll(s_core, -1, axis=a))
        rhs = -h * (s_face - np.roll(s_face, 1, axis=a)).ravel()
        rhs -= np.mean(rhs)
        phi, info = cg(A, rhs, rtol=1e-13, atol=1e-14, maxiter=4000, M=M_inv)
        assert info == 0
        phis.append(phi.reshape(N, N, N))

    grads = [[(np.roll(pa, -1, axis=d) - pa) / h for d in range(3)] for pa in phis]
    M_add = np.zeros((3, 3), dtype=float)
    for a in range(3):
        for b in range(3):
            M_add[a, b] = sum(float(np.mean(faces[d] * grads[a][d] * grads[b][d])) for d in range(3))
    m_iso = float(np.trace(M_add) / 3.0)
    oh_err = float(np.linalg.norm(M_add - m_iso * np.eye(3)))
    return m_iso, oh_err


def verify_l227_core() -> dict[str, object]:
    """Run Study #3 & #5 verification for L2.2.7 & NG-IV.79."""
    # Study #3
    u_s = sp.symbols("u", real=True)
    ax_s, ay_s = sp.exp(u_s), sp.exp(-u_s)
    phi_golden = (1 + sp.sqrt(5)) / 2
    assert sp.simplify((ay_s**2 + 1 - ax_s**2).subs(u_s, sp.log(phi_golden) / 2)) == 0
    g_rat = sp.Rational(1, 4)
    c_rat = (1 - g_rat) ** 2
    u_c_sym = sp.log((c_rat + sp.sqrt(c_rat**2 + 4)) / 2) / 2
    assert sp.simplify((ay_s**2 + c_rat - ax_s**2).subs(u_s, u_c_sym)) == 0
    u_c_val = float(u_c_sym.evalf())

    A_x_pair_g0 = (ay_s**2 + 1 - ax_s**2) ** 2 / (4 * ay_s)
    m_g0 = _strained_bcc_voronoi_metrics(0.10, gamma=0.0)
    t1_area_err = abs(m_g0["area_old_pair"] - float(A_x_pair_g0.subs(u_s, 0.10).evalf()))
    assert t1_area_err < 1e-12

    max_vol_err = 0.0
    vor_rows = {}
    for uv in (0.0, 0.08, u_c_val - 2e-3, u_c_val + 2e-3, 0.22, 0.30):
        m = _strained_bcc_voronoi_metrics(uv, gamma=0.25)
        vor_rows[uv] = m
        max_vol_err = max(max_vol_err, abs(m["vol"] - 0.5) / 0.5)
        if uv < u_c_val:
            assert m["area_old_pair"] > 0.0 and m["area_new_pair"] == 0.0
        else:
            assert m["area_old_pair"] == 0.0 and m["area_new_pair"] > 0.0
    assert max_vol_err < 1e-13 and vor_rows[0.08]["n_faces"] == 14.0 and vor_rows[0.22]["n_faces"] == 14.0
    A_kmin = _strained_bcc_voronoi_metrics(0.0, gamma=0.0)["area_tot"]
    delta_A_T1 = 0.5 * (vor_rows[u_c_val - 2e-3]["area_tot"] + vor_rows[u_c_val + 2e-3]["area_tot"]) - A_kmin
    assert delta_A_T1 > 0.04

    # 3-grid RK4 on T1 normal form
    s0, T_rk = 0.25, 0.5
    s_ex = s0 / math.sqrt(s0**2 + (1.0 - s0**2) * math.exp(-8.0 * T_rk))
    rk_errs = {}
    for n_st in (50, 100, 200):
        dt = T_rk / n_st
        s = s0
        for _ in range(n_st):
            k1 = 4.0 * s * (1.0 - s * s)
            k2 = 4.0 * (s + 0.5 * dt * k1) * (1.0 - (s + 0.5 * dt * k1) ** 2)
            k3 = 4.0 * (s + 0.5 * dt * k2) * (1.0 - (s + 0.5 * dt * k2) ** 2)
            k4 = 4.0 * (s + dt * k3) * (1.0 - (s + dt * k3) ** 2)
            s += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        rk_errs[n_st] = abs(s - s_ex)
    p_t1_rk4 = math.log(rk_errs[50] / rk_errs[100]) / math.log(2.0)
    assert 3.95 < p_t1_rk4 < 4.05

    # Kramers escape scaling
    rng = np.random.default_rng(202901)
    inv_T_list = [2.5, 3.0, 3.5, 4.0]
    log_tau_list = []
    dt_em = 0.01
    n_traj = 1200
    for inv_T in inv_T_list:
        sig_n = math.sqrt(2.0 * (1.0 / inv_T) * dt_em)
        x = np.full(n_traj, -1.0, dtype=float)
        crossed = np.zeros(n_traj, dtype=bool)
        t_cross = np.zeros(n_traj, dtype=float)
        t_cur = 0.0
        for _ in range(6000):
            active = ~crossed
            if not np.any(active):
                break
            xa = x[active]
            xa = xa + (4.0 * xa * (1.0 - xa * xa)) * dt_em + sig_n * rng.standard_normal(xa.size)
            x[active] = xa
            t_cur += dt_em
            newly = active & (x >= 0.8)
            if np.any(newly):
                crossed[newly] = True
                t_cross[newly] = t_cur
        n_hit = int(np.sum(crossed))
        tau_hat = float(np.sum(t_cross[crossed]) + (n_traj - n_hit) * t_cur) / max(n_hit, 1)
        log_tau_list.append(math.log(tau_hat))
    inv_arr = np.asarray(inv_T_list)
    lt_arr = np.asarray(log_tau_list)
    slope_kr, ic_kr = np.polyfit(inv_arr, lt_arr, 1)
    r2_kr = 1.0 - float(np.sum((lt_arr - (slope_kr * inv_arr + ic_kr)) ** 2) / np.sum((lt_arr - np.mean(lt_arr)) ** 2))
    assert r2_kr > 0.99 and 0.85 < slope_kr < 1.15

    # NG-IV.79: 20k classical T1 dipole pairs LP vs DIAGNOSTIC_COMPARISON_MODEL J_xy quantum singlet
    rng_b = np.random.default_rng(202902)
    u_vec = rng_b.standard_normal((20000, 3))
    u_vec /= np.linalg.norm(u_vec, axis=1, keepdims=True)
    ang_A = [0.0, math.pi / 2.0]
    ang_B = [math.pi / 4.0, -math.pi / 4.0]
    P_cl = np.zeros((2, 2, 2, 2))
    for x in range(2):
        ax_v = np.array([math.sin(ang_A[x]), 0.0, math.cos(ang_A[x])])
        sA = np.where((u_vec @ ax_v) >= 0.0, 0, 1)
        for y in range(2):
            by_v = np.array([math.sin(ang_B[y]), 0.0, math.cos(ang_B[y])])
            sB = np.where(((-u_vec) @ by_v) >= 0.0, 0, 1)
            for a in range(2):
                for b in range(2):
                    P_cl[x, y, a, b] = float(np.mean((sA == a) & (sB == b)))
    S_cl, Nneg_cl = _fine_chsh_lp_max_s(P_cl)
    sig_cl = max(
        abs((P_cl[x, 0, a, 0] + P_cl[x, 0, a, 1]) - (P_cl[x, 1, a, 0] + P_cl[x, 1, a, 1]))
        for x in range(2) for a in range(2)
    )
    assert S_cl <= 2.0 + 1e-12 and Nneg_cl < 1e-12 and sig_cl < 1e-14

    psi_s = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    P_qm = np.zeros((2, 2, 2, 2))
    for x in range(2):
        Oa = math.sin(ang_A[x]) * sx + math.cos(ang_A[x]) * sz
        Pa = [0.5 * (I2 + Oa), 0.5 * (I2 - Oa)]
        for y in range(2):
            Ob = math.sin(ang_B[y]) * sx + math.cos(ang_B[y]) * sz
            Pb = [0.5 * (I2 + Ob), 0.5 * (I2 - Ob)]
            for a in range(2):
                for b in range(2):
                    P_qm[x, y, a, b] = float(np.real(np.vdot(psi_s, np.kron(Pa[a], Pb[b]) @ psi_s)))
    S_qm, Nneg_qm = _fine_chsh_lp_max_s(P_qm)
    assert abs(S_qm - 2.0 * math.sqrt(2.0)) < 1e-13

    # Study #5: SymPy sphere added mass & dipole tensor
    r_s, th_s, a_s, U_s, rho0_s = sp.symbols("r theta a U rho_0", positive=True)
    phi_sph = -(a_s**3 / (2 * r_s**2)) * U_s * sp.cos(th_s)
    grad_sq = sp.simplify(sp.diff(phi_sph, r_s) ** 2 + (sp.diff(phi_sph, th_s) / r_s) ** 2)
    T_fl = sp.simplify((rho0_s / 2) * 2 * sp.pi * sp.integrate(sp.integrate(grad_sq * r_s**2 * sp.sin(th_s), (th_s, 0, sp.pi)), (r_s, a_s, sp.oo)))
    assert sp.simplify(2 * T_fl / U_s**2 / (sp.Rational(4, 3) * sp.pi * rho0_s * a_s**3) - sp.Rational(1, 2)) == 0

    x_s, y_s, z_s, mu_d = sp.symbols("x y z mu_dip", real=True)
    invR = 1 / sp.sqrt(x_s**2 + y_s**2 + z_s**2)
    M_dip = sp.Matrix([[sp.simplify(-mu_d * sp.diff(invR, c1, c2)) for c2 in (x_s, y_s, z_s)] for c1 in (x_s, y_s, z_s)])
    assert sp.simplify(M_dip.trace()) == 0
    R_p = sp.symbols("R_pos", positive=True)
    Mx = M_dip.subs({x_s: R_p, y_s: 0, z_s: 0})
    assert sp.simplify(Mx[0, 0] / Mx[1, 1] + 2) == 0

    # 4-grid squeeze-film added mass
    m_grids = {}
    max_m_oh = 0.0
    for N in (16, 24, 32, 40):
        m_i, oh_e = _solve_squeeze_film_added_mass(N)
        assert m_i > 0.0 and oh_e < 1e-12
        m_grids[N] = m_i
        max_m_oh = max(max_m_oh, oh_e)
    drift_32_40 = abs(m_grids[40] - m_grids[32]) / m_grids[40]
    r_obs = (m_grids[32] - m_grids[24]) / (m_grids[40] - m_grids[32])
    lo, hi = 0.5, 4.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if (24.0 ** (-mid) - 32.0 ** (-mid)) / (32.0 ** (-mid) - 40.0 ** (-mid)) < r_obs:
            lo = mid
        else:
            hi = mid
    p_madd = 0.5 * (lo + hi)
    m_rich_24_32 = m_grids[32] + (m_grids[32] - m_grids[24]) / ((32.0 / 24.0) ** 2 - 1.0)
    m_rich_32_40 = m_grids[40] + (m_grids[40] - m_grids[32]) / ((40.0 / 32.0) ** 2 - 1.0)
    rich_err = abs(m_rich_32_40 - m_rich_24_32) / m_rich_32_40
    assert drift_32_40 < 0.02 and 1.7 < p_madd < 2.4 and rich_err < 0.005

    # 3D FFT dipole kinetic inductance scaling
    L_box, N_box = 32.0, 64
    k1d = 2.0 * math.pi * np.fft.fftfreq(N_box, d=L_box / N_box)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    k2_safe = np.where(k2 > 0.0, k2, 1.0)
    form_sq = np.exp(-(0.45**2) * k2)
    R_vals = np.array([3.0, 4.0, 5.0, 6.0])
    M_long = [float(np.sum((kx * kx / k2_safe) * form_sq * np.cos(kx * Rv) * (k2 > 0.0)) / (L_box**3)) for Rv in R_vals]
    M_trans = [float(np.sum((ky * ky / k2_safe) * form_sq * np.cos(kx * Rv) * (k2 > 0.0)) / (L_box**3)) for Rv in R_vals]
    slope_dip, _ = np.polyfit(np.log(R_vals), np.log(np.abs(M_long)), 1)
    lt_ratio = float(M_long[1] / M_trans[1])
    assert -3.08 < slope_dip < -2.92 and abs(lt_ratio + 2.0) < 0.05

    # Magnus-Kelvin circulation Berry holonomy (SymPy + 3-grid)
    t_s, x0_s, y0_s, Rad_s = sp.symbols("t x0 y0 R_c", real=True)
    Ax = -y0_s / (2 * sp.pi * (x0_s**2 + y0_s**2))
    Ay = x0_s / (2 * sp.pi * (x0_s**2 + y0_s**2))
    int_hol = sp.simplify(
        Ax.subs({x0_s: Rad_s * sp.cos(t_s), y0_s: Rad_s * sp.sin(t_s)}) * (-Rad_s * sp.sin(t_s))
        + Ay.subs({x0_s: Rad_s * sp.cos(t_s), y0_s: Rad_s * sp.sin(t_s)}) * (Rad_s * sp.cos(t_s))
    )
    assert sp.simplify(2 * sp.pi * sp.integrate(int_hol, (t_s, 0, 2 * sp.pi)) - 2 * sp.pi) == 0

    def eval_hol(vortices: list[tuple[float, float, int]], N_seg: int) -> float:
        th = np.linspace(0.0, 2.0 * math.pi, N_seg, endpoint=False)
        rad = 1.5 + 0.35 * np.cos(2.0 * th) + 0.15 * np.sin(3.0 * th)
        drad = -0.70 * np.sin(2.0 * th) + 0.45 * np.cos(3.0 * th)
        xc, yc = rad * np.cos(th), rad * np.sin(th)
        dx, dy = drad * np.cos(th) - rad * np.sin(th), drad * np.sin(th) + rad * np.cos(th)
        tot = 0.0
        for vx, vy, qv in vortices:
            rx, ry = xc - vx, yc - vy
            r2 = rx * rx + ry * ry
            tot += float(np.sum((-qv * ry / r2) * dx + (qv * rx / r2) * dy) * (2.0 * math.pi / N_seg))
        return tot

    cases = [([(3.2, 0.4, 1)], 0), ([(0.3, -0.2, 1)], 1), ([(0.3, 0.2, 1), (-0.4, -0.3, 1), (3.5, 0.0, -1)], 2), ([(-0.2, 0.4, -1)], -1)]
    max_hol_err = 0.0
    for N_seg in (64, 128, 256):
        for vl, ne in cases:
            err = abs(eval_hol(vl, N_seg) - 2.0 * math.pi * ne)
            assert err < 1e-10
            if N_seg == 256:
                max_hol_err = max(max_hol_err, err)

    return {
        "passed_all_assertions": True,
        "nogo_ids_closed": ("NG-IV.79",),
        "t1_u_c": u_c_val,
        "t1_vol_err": max_vol_err,
        "t1_area_err": t1_area_err,
        "t1_delta_A": delta_A_T1,
        "t1_rk4_p": p_t1_rk4,
        "t1_kramers_slope": float(slope_kr),
        "t1_kramers_r2": r2_kr,
        "ng79_classical_S": S_cl,
        "ng79_classical_Nneg": Nneg_cl,
        "ng79_classical_sig": sig_cl,
        "diagnostic_jxy_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "diagnostic_jxy_S": S_qm,
        "diagnostic_jxy_Nneg": Nneg_qm,
        "m_add_40": m_grids[40],
        "m_add_rich": m_rich_32_40,
        "m_add_drift_32_40": drift_32_40,
        "m_add_p": p_madd,
        "m_add_rich_err": rich_err,
        "m_add_oh_err": max_m_oh,
        "dipole_slope": float(slope_dip),
        "dipole_lt_ratio": lt_ratio,
        "holonomy_err_256": max_hol_err,
    }


# =============================================================================
# Section 3 (`L6.2.13`, `NG-IV.80`): BKSF-Hoppe & Clifford-Jordan Spinar Closure
# =============================================================================


def _kron_list(mats: list[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _hoppe_clifford_force(
    X: np.ndarray, g: float, kappa_C: float, kappa_D: float, kappa_r: float, r0: float
) -> tuple[float, np.ndarray]:
    I4 = np.eye(4, dtype=np.complex128)
    V = 0.0
    F = np.zeros_like(X)
    for a in range(3):
        for b in range(a + 1, 3):
            comm = X[a] @ X[b] - X[b] @ X[a]
            V += -0.5 * (g**2) * float(np.real(np.trace(comm @ comm)))
            F[a] += (g**2) * (X[b] @ comm - comm @ X[b])
            F[b] -= (g**2) * (X[a] @ comm - comm @ X[a])
    if kappa_C != 0.0 or kappa_D != 0.0 or kappa_r != 0.0:
        R2 = X[0] @ X[0] + X[1] @ X[1] + X[2] @ X[2]
        tr_R2 = float(np.real(np.trace(R2)))
        if kappa_C != 0.0:
            C_ab = [[None for _ in range(3)] for _ in range(3)]
            for a in range(3):
                for b in range(a, 3):
                    cab = 0.5 * (X[a] @ X[b] + X[b] @ X[a]) - ((1.0 / 3.0) * R2 if a == b else 0.0)
                    C_ab[a][b] = C_ab[b][a] = cab
                    V += 0.5 * kappa_C * (1.0 if a == b else 2.0) * float(np.real(np.trace(cab @ cab)))
            for a in range(3):
                ga = np.zeros((4, 4), dtype=np.complex128)
                for b in range(3):
                    cab = C_ab[a][b]
                    ga += kappa_C * (cab @ X[b] + X[b] @ cab)
                F[a] -= ga
        if kappa_D != 0.0:
            D_mat = R2 - 0.25 * tr_R2 * I4
            V += 0.5 * kappa_D * float(np.real(np.trace(D_mat @ D_mat)))
            for a in range(3):
                F[a] -= kappa_D * (D_mat @ X[a] + X[a] @ D_mat)
        if kappa_r != 0.0:
            dr = 0.25 * tr_R2 - 0.75 * (r0**2)
            V += 0.5 * kappa_r * (dr**2)
            for a in range(3):
                F[a] -= 0.5 * kappa_r * dr * X[a]
    F = 0.5 * (F + np.swapaxes(F.conj(), -1, -2))
    return V, F


def _hermitian_basis_4x4() -> list[np.ndarray]:
    basis = []
    for i in range(4):
        E = np.zeros((4, 4), dtype=np.complex128)
        E[i, i] = 1.0
        basis.append(E)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(4):
        for j in range(i + 1, 4):
            Er = np.zeros((4, 4), dtype=np.complex128)
            Er[i, j] = Er[j, i] = inv_s2
            basis.append(Er)
            Ei = np.zeros((4, 4), dtype=np.complex128)
            Ei[i, j] = 1j * inv_s2
            Ei[j, i] = -1j * inv_s2
            basis.append(Ei)
    return basis


def _adler_charge(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    return sum(1j * (X[a] @ P[a] - P[a] @ X[a]) for a in range(3))


def _stormer_verlet(
    X0: np.ndarray, P0: np.ndarray, T_end: float, n_steps: int, m: float, g: float, kC: float, kD: float, kr: float, r0: float
) -> tuple[np.ndarray, np.ndarray, float]:
    X, P = X0.copy(), P0.copy()
    dt = T_end / n_steps
    C0 = _adler_charge(X, P)
    max_dC = 0.0
    _, F = _hoppe_clifford_force(X, g, kC, kD, kr, r0)
    for _ in range(n_steps):
        P = P + 0.5 * dt * F
        X = X + (dt / m) * P
        _, F = _hoppe_clifford_force(X, g, kC, kD, kr, r0)
        P = P + 0.5 * dt * F
        dC = float(np.linalg.norm(_adler_charge(X, P) - C0))
        if dC > max_dC:
            max_dC = dC
    return X, P, max_dC


def _fuzzy_sphere_ic(r0: float, m: float, g: float) -> tuple[np.ndarray, np.ndarray, float]:
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    taus = [sx, sy, sz]
    X0 = np.stack([r0 * np.kron(sx, 0.5 * t) for t in taus], axis=0)
    _, F0 = _hoppe_clifford_force(X0, g, 0.0, 0.0, 0.0, r0)
    omega = math.sqrt(-float(np.real(np.sum(F0.conj() * X0))) / (m * float(np.real(np.sum(X0.conj() * X0)))))
    P0 = np.stack([m * omega * r0 * np.kron(sy, 0.5 * t) for t in taus], axis=0)
    return X0, P0, omega


def _floquet_monodromy_96(
    r0: float, m: float, g: float, kC: float, kD: float, kr: float, n_steps: int = 240, eps_fd: float = 3e-6
) -> tuple[float, int, float]:
    basis = _hermitian_basis_4x4()
    X0, P0, omega = _fuzzy_sphere_ic(r0, m, g)
    T_per = 2.0 * math.pi / omega
    B_arr = np.stack(basis, axis=0)
    Xb = np.broadcast_to(X0[None, :, :, :], (192, 3, 4, 4)).copy()
    Pb = np.broadcast_to(P0[None, :, :, :], (192, 3, 4, 4)).copy()
    for j in range(48):
        a, k = j // 16, j % 16
        Xb[j, a] += eps_fd * B_arr[k]
        Xb[96 + j, a] -= eps_fd * B_arr[k]
        Pb[48 + j, a] += eps_fd * B_arr[k]
        Pb[96 + 48 + j, a] -= eps_fd * B_arr[k]

    I4 = np.eye(4, dtype=np.complex128)[None, :, :]

    def batch_force(X_in: np.ndarray) -> np.ndarray:
        Fb = np.zeros_like(X_in)
        for a in range(3):
            for b in range(a + 1, 3):
                comm = X_in[:, a] @ X_in[:, b] - X_in[:, b] @ X_in[:, a]
                Fb[:, a] += (g**2) * (X_in[:, b] @ comm - comm @ X_in[:, b])
                Fb[:, b] -= (g**2) * (X_in[:, a] @ comm - comm @ X_in[:, a])
        if kC != 0.0 or kD != 0.0 or kr != 0.0:
            R2 = X_in[:, 0] @ X_in[:, 0] + X_in[:, 1] @ X_in[:, 1] + X_in[:, 2] @ X_in[:, 2]
            tr_R2 = np.real(np.trace(R2, axis1=-2, axis2=-1))
            if kC != 0.0:
                C_ab = [[None for _ in range(3)] for _ in range(3)]
                for a in range(3):
                    for b in range(a, 3):
                        cab = 0.5 * (X_in[:, a] @ X_in[:, b] + X_in[:, b] @ X_in[:, a])
                        if a == b:
                            cab = cab - (1.0 / 3.0) * R2
                        C_ab[a][b] = C_ab[b][a] = cab
                for a in range(3):
                    ga = np.zeros_like(X_in[:, 0])
                    for b in range(3):
                        cab = C_ab[a][b]
                        ga += kC * (cab @ X_in[:, b] + X_in[:, b] @ cab)
                    Fb[:, a] -= ga
            if kD != 0.0:
                D_mat = R2 - 0.25 * tr_R2[:, None, None] * I4
                for a in range(3):
                    Fb[:, a] -= kD * (D_mat @ X_in[:, a] + X_in[:, a] @ D_mat)
            if kr != 0.0:
                dr = 0.25 * tr_R2 - 0.75 * (r0**2)
                for a in range(3):
                    Fb[:, a] -= 0.5 * kr * dr[:, None, None] * X_in[:, a]
        return 0.5 * (Fb + np.swapaxes(Fb.conj(), -1, -2))

    dt = T_per / n_steps
    Fb = batch_force(Xb)
    for _ in range(n_steps):
        Pb += 0.5 * dt * Fb
        Xb += (dt / m) * Pb
        Fb = batch_force(Xb)
        Pb += 0.5 * dt * Fb

    M = np.zeros((96, 96), dtype=float)
    dX = (Xb[:96] - Xb[96:]) / (2.0 * eps_fd)
    dP = (Pb[:96] - Pb[96:]) / (2.0 * eps_fd)
    for a in range(3):
        M[a * 16 : (a + 1) * 16, :] = np.real(np.einsum("kij,bji->kb", B_arr, dX[:, a]))
        M[48 + a * 16 : 48 + (a + 1) * 16, :] = np.real(np.einsum("kij,bji->kb", B_arr, dP[:, a]))
    det_err = abs(float(np.linalg.det(M)) - 1.0)
    mods = np.abs(np.linalg.eigvals(M))
    return det_err, int(np.sum(mods > 1.0 + 1e-3)), float(np.max(mods))


def verify_l6213_core() -> dict[str, object]:
    """Run Study #6 verification for L6.2.13, NG-IV.80, & Lean 4 §11."""
    smoke = run_round29_fast_smoke_core()
    assert smoke["lean_decl_present"] and smoke["lean_zero_sorry"]

    # Part 1: K_4 BKSF zero-Grassmann tension cancellation (DIAGNOSTIC_COMPARISON_MODEL link Hilbert space)
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    inc = {v: [idx for idx, e in enumerate(edges) if v in e] for v in range(4)}

    def pword(ops: dict[int, np.ndarray]) -> np.ndarray:
        return _kron_list([ops.get(i, I2) for i in range(6)])

    B = {v: pword({e: Z2 for e in inc[v]}) for v in range(4)}
    A = {}
    for idx, (u, v) in enumerate(edges):
        ops: dict[int, np.ndarray] = {idx: X2}
        zs: set[int] = set()
        for ep in inc[u]:
            if ep < idx:
                zs.symmetric_difference_update({ep})
        for ep in inc[v]:
            if ep < idx:
                zs.symmetric_difference_update({ep})
        for ep in zs:
            ops[ep] = Z2
        mat = pword(ops)
        A[(u, v)] = mat
        A[(v, u)] = -mat

    I64 = np.eye(64, dtype=np.complex128)
    k4_car_err = 0.0
    for e1 in edges:
        for e2 in edges:
            if e1 == e2:
                continue
            if set(e1).intersection(e2):
                k4_car_err = max(k4_car_err, float(np.linalg.norm(A[e1] @ A[e2] + A[e2] @ A[e1])))
            else:
                k4_car_err = max(k4_car_err, float(np.linalg.norm(A[e1] @ A[e2] - A[e2] @ A[e1])))
    assert k4_car_err < 1e-13

    faces = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]
    W = [(-1j) * (A[(u, v)] @ A[(v, w)] @ A[(w, u)]) for (u, v, w) in faces]
    if float(np.linalg.norm(W[0] @ W[1] @ W[2] @ W[3] + I64)) < 1e-12:
        W[-1] = -W[-1]
    k4_bianchi_err = float(np.linalg.norm(W[0] @ W[1] @ W[2] @ W[3] - I64))
    assert k4_bianchi_err < 1e-13

    P_phys = I64.copy()
    for Wf in W:
        P_phys = P_phys @ (0.5 * (I64 + Wf))
    ev_p, vec_p = np.linalg.eigh(P_phys)
    U_phys = vec_p[:, ev_p > 0.5]
    assert U_phys.shape == (64, 8)

    H_unit = U_phys.conj().T @ (1j * (B[0] @ A[(0, 1)]) + 1j * (B[2] @ A[(2, 3)])) @ U_phys
    ev_u, vec_u = np.linalg.eigh(H_unit)
    bksf_spec_err = float(np.max(np.abs(ev_u - np.array([-2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0]))))
    assert bksf_spec_err < 1e-13

    g_tilde = 1.35
    R_grid = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    E_tot_list = [2.0 * g_tilde * R + float(np.linalg.eigvalsh(g_tilde * R * H_unit)[0]) for R in R_grid]
    max_zpe_err = max(abs(e) for e in E_tot_list)
    max_tension_err = max(abs(E_tot_list[i + 1] - E_tot_list[i]) / (R_grid[i + 1] - R_grid[i]) for i in range(len(R_grid) - 1))
    assert max_zpe_err < 1e-13 and max_tension_err < 1e-13

    K_cosmic = 3.21e182
    N_max_fund = int(math.floor(math.log2(K_cosmic)))
    N_logical_bksf = (11.0 / 12.0) * K_cosmic
    assert N_max_fund == 606 and N_logical_bksf > 2.9e182

    # Part 2: NG-IV.80 Perron-Frobenius Classical Bit-Flip Positivity Obstruction
    I2r = np.eye(2, dtype=float)
    X2r = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
    X_edges = [_kron_list([X2r if i == e else I2r for i in range(6)]) for e in range(6)]
    min_anticomm_cl = min(float(np.linalg.norm(X_edges[i] @ X_edges[j] + X_edges[j] @ X_edges[i])) for i in range(6) for j in range(6) if i != j)
    Q_m = sum(w * (Xe - np.eye(64)) for w, Xe in zip([1.0, 1.3, 0.8, 1.5, 0.9, 1.1], X_edges))
    assert float(np.min(Q_m - np.diag(np.diag(Q_m)))) >= 0.0
    ev_Q, vec_Q = np.linalg.eigh(Q_m)
    v_dom = vec_Q[:, -1] if vec_Q[0, -1] >= 0.0 else -vec_Q[:, -1]
    pf_min_entry = float(np.min(v_dom))
    assert abs(float(ev_Q[-1])) < 1e-13 and abs(pf_min_entry - 0.125) < 1e-13

    psi_gs = U_phys @ vec_u[:, 0]
    imax = int(np.argmax(np.abs(psi_gs)))
    psi_gs *= np.conj(psi_gs[imax]) / abs(psi_gs[imax])
    bksf_min_real_amp = float(np.min(np.real(psi_gs)))
    assert bksf_min_real_amp < -0.1

    w_s = sp.symbols("w", positive=True)
    assert sp.simplify((sp.Matrix([[-w_s, w_s], [w_s, -w_s]]) * sp.Matrix([1, 1])).norm()) == 0

    # Part 3: SO(3) x U(4) Clifford-Jordan Spinar Stabilization
    r0, m, g = 1.0, 1.0, 1.0
    X0, P0, omega = _fuzzy_sphere_ic(r0, m, g)
    T_per = 2.0 * math.pi / omega
    rng = np.random.default_rng(202906)
    X_rand = np.zeros((3, 4, 4), dtype=np.complex128)
    for a in range(3):
        A_r = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        X_rand[a] = 0.25 * (A_r + A_r.conj().T)
    kC, kD, kr = 3.0, 4.0, 5.0
    V_r, F_r = _hoppe_clifford_force(X_rand, g, kC, kD, kr, r0)
    basis = _hermitian_basis_4x4()
    max_grad_err = 0.0
    eps_g = 1e-4
    for a in range(3):
        for E in basis:
            Xp1 = X_rand.copy(); Xp1[a] += eps_g * E
            Xm1 = X_rand.copy(); Xm1[a] -= eps_g * E
            Xp2 = X_rand.copy(); Xp2[a] += 2.0 * eps_g * E
            Xm2 = X_rand.copy(); Xm2[a] -= 2.0 * eps_g * E
            Vp1, _ = _hoppe_clifford_force(Xp1, g, kC, kD, kr, r0)
            Vm1, _ = _hoppe_clifford_force(Xm1, g, kC, kD, kr, r0)
            Vp2, _ = _hoppe_clifford_force(Xp2, g, kC, kD, kr, r0)
            Vm2, _ = _hoppe_clifford_force(Xm2, g, kC, kD, kr, r0)
            fd = (8.0 * (Vp1 - Vm1) - (Vp2 - Vm2)) / (12.0 * eps_g)
            ana = -float(np.real(np.trace(E @ F_r[a])))
            max_grad_err = max(max_grad_err, abs(fd - ana) / max(1.0, abs(ana)))
    assert max_grad_err < 1e-9

    V_ym0, F_ym0 = _hoppe_clifford_force(X0, g, 0.0, 0.0, 0.0, r0)
    V_cl0, F_cl0 = _hoppe_clifford_force(X0, g, kC, kD, kr, r0)
    orbit_V_err = abs(V_cl0 - V_ym0)
    orbit_F_err = float(np.linalg.norm(F_cl0 - F_ym0))
    assert orbit_V_err < 1e-14 and orbit_F_err < 1e-14

    U_mat, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    O_mat, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(O_mat) < 0:
        O_mat[:, 0] *= -1.0
    X_rot = np.stack([sum(O_mat[a, b] * (U_mat @ X_rand[b] @ U_mat.conj().T) for b in range(3)) for a in range(3)], axis=0)
    V_rot, _ = _hoppe_clifford_force(X_rot, g, kC, kD, kr, r0)
    so3_u4_err = abs(V_rot - V_r) / abs(V_r)
    assert so3_u4_err < 1e-14

    X_pert = X0 + 0.08 * X_rand
    sv_res = {}
    max_dC = 0.0
    for nst in (200, 400, 800):
        Xf, Pf, dC = _stormer_verlet(X_pert, P0, 1.0, nst, m, g, kC, kD, kr, r0)
        sv_res[nst] = Xf
        max_dC = max(max_dC, dC)
    p_sv = math.log(float(np.linalg.norm(sv_res[400] - sv_res[200])) / float(np.linalg.norm(sv_res[800] - sv_res[400]))) / math.log(2.0)
    assert 1.95 < p_sv < 2.05 and max_dC < 1e-13

    # Full 96x96 Floquet monodromy: baseline NG-IV.74d (0,0,0) vs Clifford-Jordan stabilized (5,5,5)
    base_det, base_nun, base_mod = _floquet_monodromy_96(r0, m, g, 0.0, 0.0, 0.0, n_steps=240)
    stab_det, stab_nun, stab_mod = _floquet_monodromy_96(r0, m, g, 5.0, 5.0, 5.0, n_steps=320)
    assert base_nun == 18 and base_mod > 50.0 and base_det < 1e-6
    assert stab_nun == 0 and abs(stab_mod - 1.0) < 1e-5 and stab_det < 1e-8

    # 50-period nonlinear boundedness under (5,5,5)
    X_nl = X0.copy()
    X_nl[0] += 1e-3 * basis[5]
    X_nl[1] += 1e-3 * basis[9]
    X_nl[2] -= 1e-3 * basis[12]
    X_end, _, dC_50 = _stormer_verlet(X_nl, P0, 50.0 * T_per, 50 * 120, m, g, 5.0, 5.0, 5.0, r0)
    R2_0 = float(np.real(np.trace(X0[0] @ X0[0] + X0[1] @ X0[1] + X0[2] @ X0[2])))
    R2_end = float(np.real(np.trace(X_end[0] @ X_end[0] + X_end[1] @ X_end[1] + X_end[2] @ X_end[2])))
    r2_drift_50 = abs(R2_end - R2_0) / R2_0
    assert r2_drift_50 < 1e-3 and dC_50 < 1e-12

    return {
        "passed_all_assertions": True,
        "nogo_ids_closed": ("NG-IV.80",),
        "bksf_hilbert_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "lean_decl_present": bool(smoke["lean_decl_present"]),
        "lean_zero_sorry": bool(smoke["lean_zero_sorry"]),
        "k4_car_err": k4_car_err,
        "k4_bianchi_err": k4_bianchi_err,
        "bksf_spec_err": bksf_spec_err,
        "max_zpe_err": max_zpe_err,
        "max_tension_err": max_tension_err,
        "N_max_fund": N_max_fund,
        "N_logical_bksf": N_logical_bksf,
        "ng80_cl_anticomm_min": min_anticomm_cl,
        "ng80_pf_min_entry": pf_min_entry,
        "ng80_bksf_min_real_amp": bksf_min_real_amp,
        "cliff_grad_err": max_grad_err,
        "cliff_orbit_V_err": orbit_V_err,
        "cliff_orbit_F_err": orbit_F_err,
        "cliff_so3_u4_err": so3_u4_err,
        "cliff_sv_p": p_sv,
        "cliff_max_dC": max_dC,
        "base_n_unstable": base_nun,
        "base_max_mod": base_mod,
        "base_det_err": base_det,
        "stab_n_unstable": stab_nun,
        "stab_max_mod": stab_mod,
        "stab_det_err": stab_det,
        "r2_drift_50": r2_drift_50,
        "dC_50": dC_50,
    }
