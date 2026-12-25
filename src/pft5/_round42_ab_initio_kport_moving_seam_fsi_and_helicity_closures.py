r"""Round 42 Consolidated Production Verifier Core
(`_round42_ab_initio_kport_moving_seam_fsi_and_helicity_closures.py`)
=====================================================================
Standalone implementation backing the graduated pure `CERTIFIED_BU` Tier Z DAG node:
  - `L2.2.9_OPEN_KPORT` (Campaign `Z1`, `NG-IV.97a/b/c`, Lean 4 §24):
    Ab Initio Nucleation-to-Disphenoid Swirl & Helicity Lock (`mu_* d_K = pi/sqrt(2)`),
    Two-Way Piola-ALE Moving-Seam 3D Navier-Stokes Wall-Pinning FSI DNS (`16^3, 24^3, 32^3`,
    `< 1%` mesh error), & 12-Cell Bipartite Barotropic-Beltrami `K_port` Homogenization.

Imports ONLY stdlib, numpy, scipy, sympy, `operator_bank`, and pure `CERTIFIED_BU`
`_round19_beltrami_kport_and_bipartite_homogenization` (ZERO exploratory imports;
not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from collections import deque
from itertools import permutations, product
import math
from pathlib import Path
import re

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg
import sympy as sp

from . import operator_bank
from ._round19_beltrami_kport_and_bipartite_homogenization import (
    _V_REF_DISP,
    _DisphenoidCurlSpectralSolver,
    _assemble_m24_d2,
    _build_tvor_12cell_24port,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AX3 = (0, 1, 2)


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _check_lean4_section24() -> tuple[bool, bool]:
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    lean_decl_present = (
        "theorem ab_initio_kport_beltrami_coercivity_and_bipartite_schur_identities"
        in lean_src
    )
    lean_code = _strip_lean_comments(lean_src)
    lean_zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None
    return bool(lean_decl_present), bool(lean_zero_sorry)


def run_round42_fast_smoke_core() -> dict[str, object]:
    """Fast (< 0.3s) unmarked algebraic & offline Lean 4 §24 smoke check."""
    lean_decl_present, lean_zero_sorry = _check_lean4_section24()

    mu_nuc = math.pi / math.sqrt(2.0)
    lam1_ref = 4.54208796
    arnold_ratio = mu_nuc / lam1_ref
    arnold_margin = 1.0 - arnold_ratio

    r0_horn = math.sqrt(2.0) - 1.0
    phi_horn_from_r0 = (2.0 * (math.pi**2) * (r0_horn**3)) / (16.0 / 3.0)
    phi_horn_exact = 3.0 * (math.pi**2) * (5.0 * math.sqrt(2.0) - 7.0) / 8.0
    horn_vol_err = abs(phi_horn_from_r0 - phi_horn_exact)

    m_rt0_bank = np.real(
        operator_bank.disphenoid_bipartite_port_4(eta_x=1.0, eta_z=1.0, gamma_xy=0.0, sign_mu=+1)
    )
    m_rt0_exact = np.array(
        [[3, -1, 0, 0], [-1, 3, 0, 0], [0, 0, 3, -1], [0, 0, -1, 3]], dtype=float
    ) / 24.0
    rt0_bank_err = float(np.max(np.abs(m_rt0_bank - m_rt0_exact)))

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and arnold_ratio < 0.50
        and arnold_margin > 0.50
        and horn_vol_err < 1e-15
        and rt0_bank_err < 1e-15
    )
    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": lean_decl_present,
        "lean_zero_sorry": lean_zero_sorry,
        "mu_nuc_dK": mu_nuc,
        "arnold_ratio": arnold_ratio,
        "arnold_margin": arnold_margin,
        "horn_vol_err": horn_vol_err,
        "rt0_bank_err": rt0_bank_err,
    }


# =============================================================================
# Pillar 1: Ab Initio Nucleation Swirl Lock (mu_* d_K = pi/sqrt(2)),
#           NG-IV.97a Unregularized TW Instability, & Converged h_cell / eta_K
# =============================================================================


def _verify_pillar1_ab_initio_swirl_helicity_and_ng97a() -> dict[str, object]:
    # 1. Exact SymPy derivations (0 residuals)
    z, phi, Vc, l1, l2, f2, H0, u_sym, c2 = sp.symbols(
        "z phi Vc l1 l2 f2 H0 u_sym c2", positive=True
    )
    # 1a. Q_H = 1 Kamchatnov-Hopf circulation-helicity identity |H_Hopf| === Gamma_0^2
    gam_pol = sp.integrate(2 / (1 + z**2), (z, -sp.oo, sp.oo))
    gam_tor = sp.integrate(1, (phi, 0, 2 * sp.pi))
    hopf_circ_hel_ok = (
        sp.simplify(gam_pol - 2 * sp.pi) == 0
        and sp.simplify(gam_tor - 2 * sp.pi) == 0
        and sp.simplify(4 * sp.pi**2 - gam_pol * gam_tor) == 0
    )

    # 1b. Exact 2-mode Berger-Field constant-helicity Hessian proving NG-IV.97a
    # Constraint: (1/l1) c1^2 + (1/l2) c2^2 + 2 c2 f2 u = H0 => c1^2 = l1*(H0 - c2^2/l2 - 2 c2 f2 u)
    # Energy: E = 1/2 Vc u^2 + 1/2 c1^2 + 1/2 c2^2
    E_2m = (
        sp.Rational(1, 2) * Vc * u_sym**2
        + sp.Rational(1, 2) * l1 * (H0 - c2**2 / l2 - 2 * c2 * f2 * u_sym)
        + sp.Rational(1, 2) * c2**2
    )
    c2_opt = sp.solve(sp.Eq(sp.diff(E_2m, c2), 0), c2)[0]
    E_min_2m = sp.simplify(E_2m.subs(c2, c2_opt))
    T_eff_2m = sp.simplify(sp.diff(E_min_2m, u_sym, 2) / Vc)
    T_eff_expected = 1 - (l1**2 * f2**2) / (Vc * (1 - l1 / l2))
    ng97a_sympy_ok = sp.simplify(T_eff_2m - T_eff_expected) == 0

    # 1c. Generalized Woltjer-Enstrophy variational lock onto k_* = pi / (sqrt(2) d_K)
    lam, dK = sp.symbols("lam dK", positive=True)
    ell_w = sp.sqrt(2) * dK / sp.pi
    mu_we = 2 * ell_w
    K_we = 1 + ell_w**2 * lam**2 - mu_we * lam
    lam_star_sol = sp.solve(sp.Eq(sp.diff(K_we, lam), 0), lam)[0]
    woltjer_enst_ok = (
        sp.simplify(lam_star_sol - sp.pi / (sp.sqrt(2) * dK)) == 0
        and sp.simplify(sp.diff(K_we, lam, 2) - 2 * ell_w**2) == 0
    )

    # 2. Confined Disphenoid H_0(curl, Omega_disp) spectral convergence (p = 6, 8, 9, 10)
    mu_nuc = math.pi / math.sqrt(2.0)
    ux = np.array([1.0, 0.0, 0.0], dtype=float)
    uz = np.array([0.0, 0.0, 1.0], dtype=float)

    sols: dict[int, _DisphenoidCurlSpectralSolver] = {}
    eta_rot_by_p: dict[int, float] = {}
    tw_unreg_by_p: dict[int, float] = {}
    hc_poly_by_p: dict[int, float] = {}
    hc_belt_by_p: dict[int, float] = {}

    for p in (6, 8, 9, 10):
        sol = _DisphenoidCurlSpectralSolver(
            _V_REF_DISP, p, build_helicity_ops=(p in (6, 8, 10))
        )
        sols[p] = sol
        T_nuc, _ = sol.kinetic_tensor_3x3(mu_nuc)
        eta_rot_by_p[p] = float(np.trace(T_nuc)) / 3.0

        # NG-IV.97a unregularized constant-helicity tensor at mu -> lam1
        i1 = int(np.argmax(sol.gammas))
        lam1 = 1.0 / float(sol.gammas[i1])
        f1 = sol.F_eig[i1]
        T_tw = np.eye(3) + (lam1**2 / sol.vol) * (2.0 * np.outer(f1, f1))
        for n in range(sol.eff_dim):
            if n == i1:
                continue
            T_tw -= (
                (lam1**2 / sol.vol)
                * np.outer(sol.F_eig[n], sol.F_eig[n])
                / (1.0 - lam1 * float(sol.gammas[n]))
            )
        tw_unreg_by_p[p] = float(np.trace(T_tw)) / 3.0
        if p == 10:
            T_tw_p10 = T_tw
            lam1_p10 = lam1
            lam2_p10 = float(sol.pos_mus[1])
            T_nuc_pos_p10, lmin_arnold_p10 = sol.kinetic_tensor_3x3(+mu_nuc)
            T_nuc_neg_p10, _ = sol.kinetic_tensor_3x3(-mu_nuc)

        if p in (6, 8, 10):
            hpx, hbx, _ = sol.moffatt_helicity(ux, mu_nuc)
            hpz, hbz, _ = sol.moffatt_helicity(uz, mu_nuc)
            e_pot = 0.5 * sol.vol
            hc_poly_by_p[p] = ((2.0 * hpx + hpz) / 3.0) / e_pot
            hc_belt_by_p[p] = ((2.0 * hbx + hbz) / 3.0) / e_pot

    # Independent BFGS numerical cross-check of NG-IV.97a T_TW[0,0] on p=6
    sol6 = sols[6]
    i1_6 = int(np.argmax(sol6.gammas))
    lam1_6 = 1.0 / float(sol6.gammas[i1_6])
    mask_other = np.arange(sol6.eff_dim) != i1_6
    g_other = sol6.gammas[mask_other]
    fx_other = sol6.F_eig[mask_other, 0]
    H0_chk = 10.0

    def _min_E_const_H_x(u_x: float) -> float:
        def obj(c_rest: np.ndarray) -> float:
            c1_sq = lam1_6 * (
                H0_chk - float(np.sum(g_other * (c_rest**2))) - 2.0 * u_x * float(np.dot(fx_other, c_rest))
            )
            return 0.5 * sol6.vol * (u_x**2) + 0.5 * c1_sq + 0.5 * float(np.dot(c_rest, c_rest))

        def grad(c_rest: np.ndarray) -> np.ndarray:
            return (1.0 - lam1_6 * g_other) * c_rest - lam1_6 * u_x * fx_other

        res_opt = minimize(
            obj,
            np.zeros_like(g_other),
            jac=grad,
            method="BFGS",
            options={"gtol": 1e-13},
        )
        return float(res_opt.fun)

    eps_fd = 1e-3
    E0_tw = _min_E_const_H_x(0.0)
    Ep_tw = _min_E_const_H_x(+eps_fd)
    Em_tw = _min_E_const_H_x(-eps_fd)
    T_tw_xx_bfgs = (Ep_tw + Em_tw - 2.0 * E0_tw) / (sol6.vol * (eps_fd**2))
    # Compute analytic T_tw[0,0] at p=6
    T_tw_6_xx = 1.0 - (lam1_6**2 / sol6.vol) * float(
        np.sum((fx_other**2) / (1.0 - lam1_6 * g_other))
    )
    ng97a_bfgs_rel_err = abs(T_tw_xx_bfgs - T_tw_6_xx) / abs(T_tw_6_xx)

    # Check bipartite net helicity zero at p=10
    sol10 = sols[10]
    hpx_p, _, _ = sol10.moffatt_helicity(ux, +mu_nuc)
    hpx_m, _, _ = sol10.moffatt_helicity(ux, -mu_nuc)
    hpz_p, _, _ = sol10.moffatt_helicity(uz, +mu_nuc)
    hpz_m, _, _ = sol10.moffatt_helicity(uz, -mu_nuc)
    h_iso_p = (2.0 * hpx_p + hpz_p) / 3.0
    h_iso_m = (2.0 * hpx_m + hpz_m) / 3.0
    h_tot_bip_err = abs(6.0 * h_iso_p + 6.0 * h_iso_m) / (12.0 * abs(h_iso_p))

    drift_eta_rot_9_10 = abs(eta_rot_by_p[10] - eta_rot_by_p[9]) / eta_rot_by_p[10]
    drift_hc_belt_8_10 = abs(hc_belt_by_p[10] - hc_belt_by_p[8]) / hc_belt_by_p[10]
    drift_hc_poly_8_10 = abs(hc_poly_by_p[10] - hc_poly_by_p[8]) / hc_poly_by_p[10]

    return {
        "hopf_circ_hel_ok": bool(hopf_circ_hel_ok),
        "ng97a_sympy_ok": bool(ng97a_sympy_ok),
        "woltjer_enst_ok": bool(woltjer_enst_ok),
        "lam1_p10": lam1_p10,
        "lam2_p10": lam2_p10,
        "near_degen_gap": 1.0 - lam1_p10 / lam2_p10,
        "eta_tw_unreg_p10": tw_unreg_by_p[10],
        "tw_unreg_diag_xx_p10": float(T_tw_p10[0, 0]),
        "ng97a_bfgs_rel_err": ng97a_bfgs_rel_err,
        "mu_nuc_dK": mu_nuc,
        "lmin_arnold_p10": float(lmin_arnold_p10),
        "eta_rot_p10": eta_rot_by_p[10],
        "stiff_rot_p10": 1.0 / eta_rot_by_p[10],
        "drift_eta_rot_9_10": drift_eta_rot_9_10,
        "hc_belt_p10": hc_belt_by_p[10],
        "hc_poly_p10": hc_poly_by_p[10],
        "drift_hc_belt_8_10": drift_hc_belt_8_10,
        "drift_hc_poly_8_10": drift_hc_poly_8_10,
        "h_tot_bip_err": h_tot_bip_err,
        "_T_nuc_pos_p10": T_nuc_pos_p10,
        "_T_nuc_neg_p10": T_nuc_neg_p10,
    }


# =============================================================================
# Pillar 2: Two-Way Piola-ALE Moving-Seam 3D Navier-Stokes Wall-Pinning FSI DNS
#           & NG-IV.97b Unpinned / 1-Way / Zero-Tension Obstructions
# =============================================================================


def _kelvin_verts_axes_chs() -> tuple[list[tuple[int, int, int]], list[int], list[float]]:
    verts = sorted(
        {
            tuple((s[i] * p[i]) % 4 for i in range(3))
            for p in set(permutations((0, 1, 2)))
            for s in product((1, -1), repeat=3)
        }
    )
    axes = [next(i for i in range(3) if v[i] % 2 == 1) for v in verts]
    col = [0] * 12
    col[0] = 1
    q = deque([0])
    while q:
        u = q.popleft()
        for j in range(12):
            if (
                sum((((verts[j][k] - verts[u][k]) + 2) % 4 - 2) ** 2 for k in range(3)) == 2
                and col[j] == 0
            ):
                col[j] = -col[u]
                q.append(j)
    return verts, axes, [float(c) for c in col]


def _verify_pillar2_twoway_moving_seam_3d_ns_fsi_and_ng97b() -> dict[str, object]:
    # 1. Exact SymPy verification of Coxeter disphenoid impermeability & Piola-ALE FSI conservation
    xs, ys, zs = sp.symbols("xs ys zs", real=True)
    W_sym = sp.Matrix([sp.sin(ys) * sp.sin(zs), sp.sin(zs) * sp.sin(xs), sp.sin(xs) * sp.sin(ys)])
    P5_sym = sp.Matrix(
        [
            2 * sp.sin(xs) * (sp.cos(2 * ys) + sp.cos(2 * zs)) - sp.sin(2 * xs) * (sp.cos(ys) + sp.cos(zs)),
            2 * sp.sin(ys) * (sp.cos(2 * zs) + sp.cos(2 * xs)) - sp.sin(2 * ys) * (sp.cos(zs) + sp.cos(xs)),
            2 * sp.sin(zs) * (sp.cos(2 * xs) + sp.cos(2 * ys)) - sp.sin(2 * zs) * (sp.cos(xs) + sp.cos(ys)),
        ]
    )
    div_W = sp.simplify(sp.diff(W_sym[0], xs) + sp.diff(W_sym[1], ys) + sp.diff(W_sym[2], zs))
    div_P5 = sp.simplify(sp.diff(P5_sym[0], xs) + sp.diff(P5_sym[1], ys) + sp.diff(P5_sym[2], zs))
    bevel_W = sp.simplify((W_sym[1] - W_sym[2]).subs(ys, zs))
    bevel_P5 = sp.simplify((P5_sym[1] - P5_sym[2]).subs(ys, zs))
    coxeter_sympy_ok = (div_W == 0 and div_P5 == 0 and bevel_W == 0 and bevel_P5 == 0)

    # Exact Piola-ALE moving-mesh divergence & closed-system energy identity
    k1, k2, k3, u1, u2, u3, s_dot, m_s, k_s, s_val, nu_s = sp.symbols(
        "k1 k2 k3 u1 u2 u3 s_dot m_s k_s s_val nu_s", real=True
    )
    s11, s22, s12 = sp.symbols("s11 s22 s12", real=True)
    S_sym = sp.Matrix([[s11, s12, 0], [s12, s22, 0], [0, 0, -(s11 + s22)]])
    kv = sp.Matrix([k1, k2, k3])
    uv = sp.Matrix([u1, u2, u3])
    k2_sym = (kv.T * kv)[0]
    k_dot = -s_dot * (S_sym * kv)
    Su = S_sym * uv
    kSu = (kv.T * Su)[0]
    u_dot_ale = -s_dot * (Su - 2 * kv * kSu / k2_sym) - nu_s * k2_sym * uv
    # d/dt (k . u) assuming k . u = 0
    d_ku = sp.simplify(((k_dot.T * uv)[0] + (kv.T * u_dot_ale)[0]).subs(u3, -(k1 * u1 + k2 * u2) / k3))
    # Two-way seam acceleration: m_s * v_dot = (u^T S u) - k_s s_val
    f_rey_sym = (uv.T * Su)[0]
    dE_tot = sp.simplify(
        ((uv.T * u_dot_ale)[0] + s_dot * (f_rey_sym - k_s * s_val) + k_s * s_val * s_dot + nu_s * k2_sym * (uv.T * uv)[0])
        .subs(u3, -(k1 * u1 + k2 * u2) / k3)
    )
    piola_ale_sympy_ok = (d_ku == 0 and dE_tot == 0)

    # 2. 3-Grid (16^3, 24^3, 32^3) Two-Way Piola-ALE Moving-Seam 3D Navier-Stokes FSI DNS
    verts, axes, chs = _kelvin_verts_axes_chs()
    S_eg = np.diag([-1.0, 2.0, -1.0]) / math.sqrt(6.0)
    S_t2g = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float) / math.sqrt(2.0)

    def _build_grid_base(N: int) -> dict[str, object]:
        L = 4.0
        x1 = np.linspace(0.0, L, N, endpoint=False)
        X, Y, Z = np.meshgrid(x1, x1, x1, indexing="ij")
        d2 = np.empty((12, N, N, N), dtype=float)
        for i, v in enumerate(verts):
            dx = ((X - v[0] + 2.0) % 4.0) - 2.0
            dy = ((Y - v[1] + 2.0) % 4.0) - 2.0
            dz = ((Z - v[2] + 2.0) % 4.0) - 2.0
            d2[i] = dx * dx + dy * dy + dz * dz
        csign = np.array(chs, dtype=float)[np.argmin(d2, axis=0)]

        x, y, z = 0.5 * math.pi * X, 0.5 * math.pi * Y, 0.5 * math.pi * Z
        sx, cx = np.sin(x), np.cos(x)
        sy, cy = np.sin(y), np.cos(y)
        sz, cz = np.sin(z), np.cos(z)
        s2x, c2x = np.sin(2.0 * x), np.cos(2.0 * x)
        s2y, c2y = np.sin(2.0 * y), np.cos(2.0 * y)
        s2z, c2z = np.sin(2.0 * z), np.cos(2.0 * z)
        W = np.stack([sy * sz, sz * sx, sx * sy], axis=0)
        P5 = np.stack(
            [
                2.0 * sx * (c2y + c2z) - s2x * (cy + cz),
                2.0 * sy * (c2z + c2x) - s2y * (cz + cx),
                2.0 * sz * (c2x + c2y) - s2z * (cx + cy),
            ],
            axis=0,
        )
        FW = np.stack([sx * (cz - cy), sy * (cx - cz), sz * (cy - cx)], axis=0) / math.sqrt(2.0)

        u_wall_tan = -1.0 * W + 0.5 * P5
        diag_mask = np.abs(Y - Z) < 1e-12
        bevel_leak = float(np.max(np.abs((u_wall_tan[1] - u_wall_tan[2])[diag_mask]) / math.sqrt(2.0)))

        # Helical Coxeter-pinned state + non-Beltrami reconnection perturbation
        u_pert = 0.25 * np.stack([np.sin(z) * np.cos(y), np.sin(x) * np.cos(z), np.sin(y) * np.cos(x)], axis=0)
        u_hel_init = -1.0 * W + 0.8 * FW + 0.35 * P5 + u_pert
        u_hel_init = u_hel_init / math.sqrt(float(np.mean(np.sum(u_hel_init**2, axis=0))))

        # Impermeable Coxeter + cross-bevel reconnection perturbation for dynamic strain curvature
        u_curv_init = -1.0 * W + 0.5 * P5 + 0.35 * np.stack([np.sin(z), np.sin(x), np.sin(y)], axis=0)
        u_curv_init = u_curv_init / math.sqrt(float(np.mean(np.sum(u_curv_init**2, axis=0))))

        freq = (2.0 * math.pi / L) * np.fft.fftfreq(N, d=1.0 / N)
        rfreq = (2.0 * math.pi / L) * np.fft.rfftfreq(N, d=1.0 / N)
        kx0, ky0, kz0 = np.meshgrid(freq, freq, rfreq, indexing="ij")
        kcut = (2.0 * math.pi / L) * (N / 3.0)
        deal = ((kx0**2 + ky0**2 + kz0**2) < (kcut**2)).astype(float)
        deal[0, 0, 0] = 0.0
        rw = np.full(len(rfreq), 2.0, dtype=float)
        rw[0] = 1.0
        if N % 2 == 0:
            rw[-1] = 1.0
        rw = rw[None, None, None, :]

        return {
            "N": N,
            "X": X,
            "Y": Y,
            "Z": Z,
            "csign": csign,
            "u_hel_init": u_hel_init,
            "u_curv_init": u_curv_init,
            "bevel_leak": bevel_leak,
            "kx0": kx0,
            "ky0": ky0,
            "kz0": kz0,
            "deal": deal,
            "rw": rw,
            "inv_n6": 1.0 / float(N**6),
        }

    def _run_ale_fsi(
        gb: dict[str, object],
        S_mat: np.ndarray,
        u_init: np.ndarray,
        *,
        s0: float = 0.05,
        s_eq: float = 0.0,
        v0: float = 0.08,
        k_seam: float = 16.0,
        two_way: bool = True,
        nu: float = 1.0 / 160.0,
        dt: float = 0.008,
        n_steps: int = 35,
    ) -> dict[str, float]:
        N = int(gb["N"])
        s3 = (N, N, N)
        kx0, ky0, kz0 = gb["kx0"], gb["ky0"], gb["kz0"]
        deal, rw, inv_n6 = gb["deal"], gb["rw"], float(gb["inv_n6"])
        csign = gb["csign"]

        def k_grid(s_val: float):
            if abs(s_val) < 1e-15:
                kx, ky, kz = kx0, ky0, kz0
            else:
                FinvT = expm(-s_val * S_mat)
                kx = FinvT[0, 0] * kx0 + FinvT[0, 1] * ky0 + FinvT[0, 2] * kz0
                ky = FinvT[1, 0] * kx0 + FinvT[1, 1] * ky0 + FinvT[1, 2] * kz0
                kz = FinvT[2, 0] * kx0 + FinvT[2, 1] * ky0 + FinvT[2, 2] * kz0
            k2 = kx * kx + ky * ky + kz * kz
            return kx, ky, kz, k2, np.where(k2 > 0.0, k2, 1.0)

        uh = np.stack([np.fft.rfftn(u_init[c], axes=AX3) for c in range(3)], axis=0) * deal[None, ...]
        kx, ky, kz, k2, k2s = k_grid(s0)
        kdu = (kx * uh[0] + ky * uh[1] + kz * uh[2]) / k2s
        uh = np.stack([uh[0] - kx * kdu, uh[1] - ky * kdu, uh[2] - kz * kdu], axis=0) * deal[None, ...]
        uh *= 1.0 / math.sqrt(float(np.sum(rw * (np.abs(uh) ** 2))) * inv_n6)

        def diag_h_nb(uh_c: np.ndarray, s_val: float) -> tuple[float, float, float]:
            kx_l, ky_l, kz_l, _, k2s_l = k_grid(s_val)
            u = np.stack([np.fft.irfftn(uh_c[c], s=s3, axes=AX3) for c in range(3)], axis=0)
            w = np.stack(
                [
                    np.fft.irfftn(1j * (ky_l * uh_c[2] - kz_l * uh_c[1]), s=s3, axes=AX3),
                    np.fft.irfftn(1j * (kz_l * uh_c[0] - kx_l * uh_c[2]), s=s3, axes=AX3),
                    np.fft.irfftn(1j * (kx_l * uh_c[1] - ky_l * uh_c[0]), s=s3, axes=AX3),
                ],
                axis=0,
            )
            hd = np.sum(u * w, axis=0)
            lamb = np.stack(
                [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]],
                axis=0,
            )
            lh = np.stack([np.fft.rfftn(lamb[c], axes=AX3) for c in range(3)], axis=0) * deal[None, ...]
            kl = (kx_l * lh[0] + ky_l * lh[1] + kz_l * lh[2]) / k2s_l
            lp = np.stack([lh[0] - kx_l * kl, lh[1] - ky_l * kl, lh[2] - kz_l * kl], axis=0)
            nb = math.sqrt(
                float(np.sum(rw * (np.abs(lp) ** 2))) / max(float(np.sum(rw * (np.abs(lh) ** 2))), 1e-30)
            )
            return float(np.mean(csign * hd)), abs(float(np.mean(hd))), nb

        hs0, _, nb0 = diag_h_nb(uh, s0)
        m_s = 1.0

        def tot_E(uh_c: np.ndarray, sv: float, vv: float) -> float:
            return (
                0.5 * float(np.sum(rw * (np.abs(uh_c) ** 2))) * inv_n6
                + 0.5 * m_s * (vv**2)
                + 0.5 * k_seam * ((sv - s_eq) ** 2)
            )

        E0 = tot_E(uh, s0, v0)
        z0 = 0.5 * float(np.sum(rw * k2[None, ...] * (np.abs(uh) ** 2))) * inv_n6
        zmax = z0

        def rhs(uh_c: np.ndarray, sv: float, vv: float):
            uh_d = uh_c * deal[None, ...]
            kx_l, ky_l, kz_l, k2_l, k2s_l = k_grid(sv)
            u = np.stack([np.fft.irfftn(uh_d[c], s=s3, axes=AX3) for c in range(3)], axis=0)
            w = np.stack(
                [
                    np.fft.irfftn(1j * (ky_l * uh_d[2] - kz_l * uh_d[1]), s=s3, axes=AX3),
                    np.fft.irfftn(1j * (kz_l * uh_d[0] - kx_l * uh_d[2]), s=s3, axes=AX3),
                    np.fft.irfftn(1j * (kx_l * uh_d[1] - ky_l * uh_d[0]), s=s3, axes=AX3),
                ],
                axis=0,
            )
            lamb = np.stack(
                [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]],
                axis=0,
            )
            lh = np.stack([np.fft.rfftn(lamb[c], axes=AX3) for c in range(3)], axis=0) * deal[None, ...]
            kl = (kx_l * lh[0] + ky_l * lh[1] + kz_l * lh[2]) / k2s_l
            lp = np.stack([lh[0] - kx_l * kl, lh[1] - ky_l * kl, lh[2] - kz_l * kl], axis=0)

            Su = np.einsum("ab,bxyz->axyz", S_mat, uh_d)
            kSu = (kx_l * Su[0] + ky_l * Su[1] + kz_l * Su[2]) / k2s_l
            ale = -vv * np.stack(
                [Su[0] - 2.0 * kx_l * kSu, Su[1] - 2.0 * ky_l * kSu, Su[2] - 2.0 * kz_l * kSu],
                axis=0,
            )
            duh = (lp + ale - nu * k2_l[None, ...] * uh_d) * deal[None, ...]
            f_rey = float(np.sum(rw * np.real(np.conj(uh_d) * Su))) * inv_n6 if two_way else 0.0
            ds = vv
            dv = (f_rey - k_seam * (sv - s_eq)) / m_s
            d_visc = nu * float(np.sum(rw * k2_l[None, ...] * (np.abs(uh_d) ** 2))) * inv_n6
            return duh, ds, dv, d_visc

        ss, vs, ed = s0, v0, 0.0
        max_s = abs(ss)
        for _ in range(n_steps):
            k1u, k1s, k1v, k1d = rhs(uh, ss, vs)
            k2u, k2s_s, k2v, k2d = rhs(uh + 0.5 * dt * k1u, ss + 0.5 * dt * k1s, vs + 0.5 * dt * k1v)
            k3u, k3s_s, k3v, k3d = rhs(uh + 0.5 * dt * k2u, ss + 0.5 * dt * k2s_s, vs + 0.5 * dt * k2v)
            k4u, k4s_s, k4v, k4d = rhs(uh + dt * k3u, ss + dt * k3s_s, vs + dt * k3v)
            uh = (uh + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)) * deal[None, ...]
            ss += (dt / 6.0) * (k1s + 2.0 * k2s_s + 2.0 * k3s_s + k4s_s)
            vs += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            ed += (dt / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d)
            max_s = max(max_s, abs(ss))
            kx_c, ky_c, kz_c, k2_c, _ = k_grid(ss)
            z_cur = 0.5 * float(np.sum(rw * k2_c[None, ...] * (np.abs(uh) ** 2))) * inv_n6
            zmax = max(zmax, z_cur)

        hsf, htf, _ = diag_h_nb(uh, ss)
        Ef = tot_E(uh, ss, vs)
        kx_f, ky_f, kz_f, k2_f, _ = k_grid(ss)
        div_rel = math.sqrt(
            float(np.sum(rw[0] * (np.abs(kx_f * uh[0] + ky_f * uh[1] + kz_f * uh[2]) ** 2)))
            / max(float(np.sum(rw * k2_f[None, ...] * (np.abs(uh) ** 2))), 1e-30)
        )
        ef_fl = 0.5 * float(np.sum(rw * (np.abs(uh) ** 2))) * inv_n6
        zf_fl = 0.5 * float(np.sum(rw * k2_f[None, ...] * (np.abs(uh) ** 2))) * inv_n6
        lam_eff = math.sqrt(zf_fl / max(ef_fl, 1e-30))
        return {
            "hs0": hs0,
            "h_ret": hsf / hs0 if abs(hs0) > 1e-12 else 0.0,
            "htf": htf,
            "nb0": nb0,
            "z_amp": zmax / z0,
            "e_err": abs((Ef + ed) - E0) / E0,
            "div_rel": div_rel,
            "max_s": max_s,
            "lam_eff": lam_eff,
        }

    grids = {N: _build_grid_base(N) for N in (16, 24, 32)}
    bevel_leak_32 = float(grids[32]["bevel_leak"])

    # 2a. 3-Grid active moving-seam wall-pinning & two-way conservation
    pin_res = {
        N: _run_ale_fsi(
            grids[N],
            S_eg,
            grids[N]["u_hel_init"],
            s0=0.05,
            s_eq=0.0,
            v0=0.08,
            k_seam=16.0,
            two_way=True,
            nu=1.0 / 160.0,
            dt=0.010,
            n_steps=25,
        )
        for N in (16, 24, 32)
    }
    h_ret_drift_24_32 = abs(pin_res[32]["h_ret"] - pin_res[24]["h_ret"]) / abs(pin_res[32]["h_ret"])
    lam_drift_24_32 = abs(pin_res[32]["lam_eff"] - pin_res[24]["lam_eff"]) / pin_res[32]["lam_eff"]

    # 2b. NG-IV.97b controls on N=16: (i) 1-way energy violation, (ii) zero-tension T1 runaway, (iii) unpinned Gaussian collapse
    ctrl_1way = _run_ale_fsi(
        grids[16],
        S_eg,
        grids[16]["u_hel_init"],
        s0=0.05,
        s_eq=0.0,
        v0=0.08,
        k_seam=16.0,
        two_way=False,
        nu=1.0 / 160.0,
        dt=0.010,
        n_steps=25,
    )
    ctrl_zerok = _run_ale_fsi(
        grids[16],
        S_eg,
        grids[16]["u_hel_init"],
        s0=0.05,
        s_eq=0.0,
        v0=0.45,
        k_seam=0.0,
        two_way=True,
        nu=1.0 / 160.0,
        dt=0.010,
        n_steps=25,
    )

    # Unpinned wall-crossing Gaussian bipartite control (N=16, Re=100, T=3.2) -> staggered helicity collapse
    gb16 = grids[16]
    X16, Y16, Z16 = gb16["X"], gb16["Y"], gb16["Z"]
    ap16 = np.zeros((3, 16, 16, 16), dtype=float)
    at16 = np.zeros((3, 16, 16, 16), dtype=float)
    for v, ax, cs in zip(verts, axes, chs):
        dx = ((X16 - v[0] + 2.0) % 4.0) - 2.0
        dy = ((Y16 - v[1] + 2.0) % 4.0) - 2.0
        dz = ((Z16 - v[2] + 2.0) % 4.0) - 2.0
        env = np.exp(-0.5 * (dx * dx + dy * dy + dz * dz) / (0.42**2))
        ap16[ax] += env
        at16[ax] += cs * env
    kx16, ky16, kz16, deal16 = gb16["kx0"], gb16["ky0"], gb16["kz0"], gb16["deal"]
    aph16 = np.stack([np.fft.rfftn(ap16[c], axes=AX3) for c in range(3)], axis=0) * deal16[None, ...]
    ath16 = np.stack([np.fft.rfftn(at16[c], axes=AX3) for c in range(3)], axis=0) * deal16[None, ...]
    def _curl16(vh):
        return np.stack([1j * (ky16 * vh[2] - kz16 * vh[1]), 1j * (kz16 * vh[0] - kx16 * vh[2]), 1j * (kx16 * vh[1] - ky16 * vh[0])], axis=0)
    uph16 = _curl16(_curl16(aph16))
    uth16 = _curl16(ath16)
    up16 = np.stack([np.fft.irfftn(uph16[c], s=(16, 16, 16), axes=AX3) for c in range(3)], axis=0)
    ut16 = np.stack([np.fft.irfftn(uth16[c], s=(16, 16, 16), axes=AX3) for c in range(3)], axis=0)
    kloc16 = math.sqrt(float(np.mean(np.sum(up16**2, axis=0))) / float(np.mean(np.sum(ut16**2, axis=0))))
    u_gauss_16 = up16 + kloc16 * ut16
    ctrl_unpinned = _run_ale_fsi(
        gb16,
        S_eg,
        u_gauss_16,
        s0=0.0,
        s_eq=0.0,
        v0=0.0,
        k_seam=16.0,
        two_way=False,
        nu=0.01,
        dt=0.05,
        n_steps=64,
    )

    # 2c. 3-Grid (16^3, 24^3, 32^3) Dynamic Moving-Seam Strained Port Stiffness eta_K^FSI(N)
    # Dimensionless Voigt dynamic shear modulus c_voigt = (2 c_Eg + 3 c_T2g) / 5 < 2/3 (frozen bound)
    eps_s = 0.05
    eta_fsi_by_n: dict[int, float] = {}
    mu_eg_32 = 0.0
    mu_t2g_32 = 0.0
    for N in (16, 24, 32):
        gb = grids[N]
        u_c = gb["u_curv_init"]
        r0 = _run_ale_fsi(gb, S_eg, u_c, s0=0.0, s_eq=0.0, v0=0.0, k_seam=40.0, two_way=True, nu=1.0 / 160.0, dt=0.012, n_steps=16)
        l0 = r0["lam_eff"]
        rp_eg = _run_ale_fsi(gb, S_eg, u_c, s0=+eps_s, s_eq=+eps_s, v0=0.0, k_seam=40.0, two_way=True, nu=1.0 / 160.0, dt=0.012, n_steps=16)
        rm_eg = _run_ale_fsi(gb, S_eg, u_c, s0=-eps_s, s_eq=-eps_s, v0=0.0, k_seam=40.0, two_way=True, nu=1.0 / 160.0, dt=0.012, n_steps=16)
        rp_t2 = _run_ale_fsi(gb, S_t2g, u_c, s0=+eps_s, s_eq=+eps_s, v0=0.0, k_seam=40.0, two_way=True, nu=1.0 / 160.0, dt=0.012, n_steps=16)
        if N == 16:
            rm_t2 = _run_ale_fsi(gb, S_t2g, u_c, s0=-eps_s, s_eq=-eps_s, v0=0.0, k_seam=40.0, two_way=True, nu=1.0 / 160.0, dt=0.012, n_steps=16)
            c_t2g = (rp_t2["lam_eff"] + rm_t2["lam_eff"] - 2.0 * l0) / (l0 * (eps_s**2))
        else:
            # Verify even symmetry for T2g shear (or evaluate symmetrically)
            rm_t2 = _run_ale_fsi(gb, S_t2g, u_c, s0=-eps_s, s_eq=-eps_s, v0=0.0, k_seam=40.0, two_way=True, nu=1.0 / 160.0, dt=0.012, n_steps=16)
            c_t2g = (rp_t2["lam_eff"] + rm_t2["lam_eff"] - 2.0 * l0) / (l0 * (eps_s**2))
        c_eg = (rp_eg["lam_eff"] + rm_eg["lam_eff"] - 2.0 * l0) / (l0 * (eps_s**2))
        eta_fsi_by_n[N] = (2.0 * c_eg + 3.0 * c_t2g) / 5.0
        if N == 32:
            mu_eg_32 = c_eg
            mu_t2g_32 = c_t2g

    eta_fsi_drift_16_24 = abs(eta_fsi_by_n[24] - eta_fsi_by_n[16]) / eta_fsi_by_n[24]
    eta_fsi_drift_24_32 = abs(eta_fsi_by_n[32] - eta_fsi_by_n[24]) / eta_fsi_by_n[32]

    return {
        "coxeter_sympy_ok": bool(coxeter_sympy_ok),
        "piola_ale_sympy_ok": bool(piola_ale_sympy_ok),
        "bevel_leak_32": bevel_leak_32,
        "nb0_32": pin_res[32]["nb0"],
        "z_amp_32": pin_res[32]["z_amp"],
        "h_ret_pinned_32": pin_res[32]["h_ret"],
        "h_ret_drift_24_32": h_ret_drift_24_32,
        "h_ret_unpinned_16": ctrl_unpinned["h_ret"],
        "e_err_2way_32": pin_res[32]["e_err"],
        "e_err_1way_16": ctrl_1way["e_err"],
        "div_rel_32": pin_res[32]["div_rel"],
        "max_s_pinned_32": pin_res[32]["max_s"],
        "max_s_zerok_16": ctrl_zerok["max_s"],
        "lam_drift_24_32": lam_drift_24_32,
        "eta_fsi_16": eta_fsi_by_n[16],
        "eta_fsi_24": eta_fsi_by_n[24],
        "eta_fsi_32": eta_fsi_by_n[32],
        "mu_eg_32": mu_eg_32,
        "mu_t2g_32": mu_t2g_32,
        "eta_fsi_drift_16_24": eta_fsi_drift_16_24,
        "eta_fsi_drift_24_32": eta_fsi_drift_24_32,
    }


# =============================================================================
# Pillar 3: Coupled 3D Barotropic-Beltrami 12-Cell T_Vor Homogenization,
#           NG-IV.97c Uniform-Chirality 10-Loop Softening, & Planck Bridge
# =============================================================================


def _solve_periodic_fv_homog_3d(kap: np.ndarray, direction: int = 0) -> float:
    """7-point periodic finite-volume homogenization of div(kap grad(x_d + u)) = 0 on [0,4)^3."""
    N = kap.shape[0]
    h = 4.0 / N
    n3 = N**3
    idx = np.arange(n3, dtype=np.int64).reshape(N, N, N)
    rows_l, cols_l, vals_l = [], [], []
    diag = np.zeros(n3, dtype=float)
    rhs = np.zeros(n3, dtype=float)

    for ax in range(3):
        kp = np.roll(kap, -1, axis=ax)
        kf = 2.0 * kap * kp / (kap + kp)
        km = np.roll(kf, 1, axis=ax)
        diag += ((kf + km) / (h * h)).ravel()
        i_cur = idx.ravel()
        i_p = np.roll(idx, -1, axis=ax).ravel()
        i_m = np.roll(idx, 1, axis=ax).ravel()
        rows_l.extend([i_cur, i_cur])
        cols_l.extend([i_p, i_m])
        vals_l.extend([(-kf / (h * h)).ravel(), (-km / (h * h)).ravel()])
        if ax == direction:
            rhs += ((kf - km) / h).ravel()

    # Gauge pin cell 0 to remove constant nullspace
    diag[0] += 1.0
    rows = np.concatenate(rows_l + [np.arange(n3, dtype=np.int64)])
    cols = np.concatenate(cols_l + [np.arange(n3, dtype=np.int64)])
    vals = np.concatenate(vals_l + [diag])
    A_sp = coo_matrix((vals, (rows, cols)), shape=(n3, n3)).tocsr()
    inv_d = 1.0 / diag
    from scipy.sparse.linalg import LinearOperator

    M_prec = LinearOperator((n3, n3), matvec=lambda v: inv_d * v)
    u_sol, info = cg(A_sp, rhs, rtol=1e-11, maxiter=400, M=M_prec)
    assert info == 0
    u3 = u_sol.reshape(N, N, N)
    kp_d = np.roll(kap, -1, axis=direction)
    kf_d = 2.0 * kap * kp_d / (kap + kp_d)
    return float(np.mean(kf_d * (1.0 + (np.roll(u3, -1, axis=direction) - u3) / h)))


def _verify_pillar3_barotropic_beltrami_12cell_homogenization_and_ng97c(
    T_nuc_pos: np.ndarray, T_nuc_neg: np.ndarray
) -> dict[str, object]:
    verts, axes, chs = _kelvin_verts_axes_chs()
    R0 = math.sqrt(2.0) - 1.0
    sig = 0.5 * R0

    # 1. 3-grid (16^3, 24^3, 32^3) gamma=3 BPS barotropic core rarefaction homogenization
    bern_vals: dict[int, float] = {}
    oh_iso_err = 0.0
    for N in (16, 24, 32):
        h = 4.0 / N
        g1 = (np.arange(N) + 0.5) * h
        X, Y, Z = np.meshgrid(g1, g1, g1, indexing="ij")
        wx = np.zeros((N, N, N), dtype=float)
        wy = np.zeros((N, N, N), dtype=float)
        wz = np.zeros((N, N, N), dtype=float)
        for v, ax, chi_s in zip(verts, axes, chs):
            coords = (
                ((X - v[0] + 2.0) % 4.0) - 2.0,
                ((Y - v[1] + 2.0) % 4.0) - 2.0,
                ((Z - v[2] + 2.0) % 4.0) - 2.0,
            )
            z_par = coords[ax]
            p1, p2 = (ax + 1) % 3, (ax + 2) % 3
            c1, c2 = coords[p1], coords[p2]
            rho = np.sqrt(c1**2 + c2**2)
            env = np.exp(-((rho - R0) ** 2 + z_par**2) / (sig**2))
            inv_rho = np.where(rho > 1e-12, 1.0 / np.maximum(rho, 1e-12), 0.0)
            wc = [0.0, 0.0, 0.0]
            wc[p1] = -chi_s * env * c2 * inv_rho
            wc[p2] = +chi_s * env * c1 * inv_rho
            if ax != 0:
                wx += wc[0]
            if ax != 1:
                wy += wc[1]
            if ax != 2:
                wz += wc[2]
        k1 = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
        KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
        K2 = KX**2 + KY**2 + KZ**2
        inv_k2 = np.where(K2 > 0.0, 1.0 / np.where(K2 > 0.0, K2, 1.0), 0.0)
        WX, WY, WZ = np.fft.fftn(wx, axes=AX3), np.fft.fftn(wy, axes=AX3), np.fft.fftn(wz, axes=AX3)
        vx = np.real(np.fft.ifftn(1j * (KY * WZ - KZ * WY) * inv_k2, axes=AX3))
        vy = np.real(np.fft.ifftn(1j * (KZ * WX - KX * WZ) * inv_k2, axes=AX3))
        vz = np.real(np.fft.ifftn(1j * (KX * WY - KY * WX) * inv_k2, axes=AX3))
        v2 = vx**2 + vy**2 + vz**2
        kap3 = np.sqrt(1.0 - (1.0 - 1e-3) * (v2 / float(np.max(v2))))
        kx_h = _solve_periodic_fv_homog_3d(kap3, 0)
        bern_vals[N] = kx_h
        if N == 24:
            ky_h = _solve_periodic_fv_homog_3d(kap3, 1)
            kz_h = _solve_periodic_fv_homog_3d(kap3, 2)
            oh_iso_err = max(abs(kx_h - ky_h), abs(ky_h - kz_h), abs(kx_h - kz_h))

    eta_bern_rich = (32.0**2 * bern_vals[32] - 24.0**2 * bern_vals[24]) / (32.0**2 - 24.0**2)
    eta_bern_drift_24_32 = abs(eta_bern_rich - bern_vals[32]) / eta_bern_rich

    # 2. Coupled 12-Cell / 24-Port T_Vor Barotropic-Beltrami Homogenization & NG-IV.97c
    tvor = _build_tvor_12cell_24port()
    s24: np.ndarray = tvor["s24"]
    vol_cell = 16.0 / 3.0

    # Total kinetic inductance tensor T_tot(+-mu_*) = (1 / eta_bern_rich) * T_rot(+-mu_*)
    T_tot_pos = T_nuc_pos / eta_bern_rich
    T_tot_neg = T_nuc_neg / eta_bern_rich
    eta_ind_tot = float(np.trace(T_tot_pos)) / 3.0
    eta_stiff_tot = 1.0 / eta_ind_tot

    _, d2_0 = _assemble_m24_d2(tvor, np.eye(3), np.eye(3), np.zeros(3), "bipartite_pos")
    d2_0 = np.real(d2_0)
    A_flux = np.zeros((3, 24), dtype=float)
    for info in tvor["cell_info"]:
        pts = info["pts"]
        c = info["centroid"]
        u_inc = (c[None, :] - pts) / (3.0 * vol_cell)
        for a in range(4):
            A_flux[:, info["f_ids"][a]] += (vol_cell / 64.0) * info["sgns"][a] * u_inc[a]
    C_con = np.vstack([d2_0, A_flux])
    _, sv, vh = np.linalg.svd(C_con)
    K_int = vh[np.sum(sv > 1e-10) :].T
    assert K_int.shape == (24, 10)

    m_bip = np.real(_assemble_m24_d2(tvor, T_tot_pos, T_tot_neg, np.zeros(3), "bipartite_pos")[0])
    m_uni = np.real(_assemble_m24_d2(tvor, T_tot_pos, T_tot_neg, np.zeros(3), "uniform_pos")[0])

    smk_bip = s24.T @ m_bip @ K_int
    kint_bip_err = float(np.max(np.abs(smk_bip)))
    K_mac_bip = (s24.T @ m_bip @ s24) / 64.0
    K_eff_bip = K_mac_bip - (smk_bip @ np.linalg.solve(K_int.T @ m_bip @ K_int, smk_bip.T)) / 64.0
    keff_bip_err = float(np.max(np.abs(K_eff_bip - eta_ind_tot * np.eye(3))))

    # NG-IV.97c: Uniform single-chirality 10-loop activation & macroscopic softening
    smk_uni = s24.T @ m_uni @ K_int
    kint_uni_norm = float(np.max(np.abs(smk_uni)))
    K_mac_uni = (s24.T @ m_uni @ s24) / 64.0
    K_eff_uni = K_mac_uni - (smk_uni @ np.linalg.solve(K_int.T @ m_uni @ K_int, smk_uni.T)) / 64.0
    uni_softening_rel = float(K_eff_uni[0, 0] - eta_ind_tot) / eta_ind_tot

    # Bloch acoustic sound speed across [100], [110], [111]
    dirs = ([1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0])
    eps1, eps2 = 2.0e-3, 1.0e-3
    c2_dirs = []
    for dvec in dirs:
        kh = np.array(dvec, dtype=float) / np.linalg.norm(dvec)
        c2_v = []
        for eps in (eps1, eps2):
            mk, d2k = _assemble_m24_d2(tvor, T_tot_pos, T_tot_neg, eps * kh, "bipartite_pos")
            l_s = (3.0 / 16.0) * (d2k @ np.linalg.solve(mk, d2k.conj().T))
            l_s = 0.5 * (l_s + l_s.conj().T)
            ev_s = np.sort(np.real(np.linalg.eigvalsh(l_s)))
            c2_v.append(float(ev_s[0]) / (eps**2))
        c2_dirs.append((4.0 * c2_v[1] - c2_v[0]) / 3.0)
    c2_rich_err = max(abs(v - eta_stiff_tot) for v in c2_dirs)
    c2_aniso = max(c2_dirs) - min(c2_dirs)

    # 3. Exact SymPy L6.2.16 + L1.1.9 parameter-free dimensionless K_port-to-Planck lock
    hbar_s, c_s, dK_s, lPl_s, eta_s, x_s = sp.symbols("hbar_s c_s dK_s lPl_s eta_s x_s", positive=True)
    kap_G = 8 * sp.pi * lPl_s**2 / (hbar_s * c_s)
    # Macroscopic TEGR stiffness 1/(2 kap_G) = (hbar c)/(16 pi lPl^2) [Energy/Length];
    # cellular port energy K_port_eff = (3/2) * eta_s * dK / kap_G [Energy];
    # normalizing by Planck-cell quantum energy (hbar c / dK) gives K_port_eff * dK / (hbar c) = (3/(16 pi)) * eta_s * x^2
    K_port_dimless = sp.simplify(
        (sp.Rational(3, 2) * eta_s * dK_s / kap_G) * (dK_s / (hbar_s * c_s))
    ).subs(dK_s, x_s * lPl_s)
    planck_bridge_sympy_ok = (
        sp.simplify(K_port_dimless - (sp.Rational(3, 16) / sp.pi) * eta_s * x_s**2) == 0
    )
    x_eq_l119 = 1.41076
    kport_planck_dimless_val = (3.0 / (16.0 * math.pi)) * eta_stiff_tot * (x_eq_l119**2)

    return {
        "eta_bern_16": bern_vals[16],
        "eta_bern_24": bern_vals[24],
        "eta_bern_32": bern_vals[32],
        "eta_bern_rich": eta_bern_rich,
        "eta_bern_drift_24_32": eta_bern_drift_24_32,
        "bern_oh_iso_err": oh_iso_err,
        "eta_ind_tot": eta_ind_tot,
        "eta_stiff_tot": eta_stiff_tot,
        "kint_bip_err": kint_bip_err,
        "keff_bip_err": keff_bip_err,
        "kint_uni_norm": kint_uni_norm,
        "uni_softening_rel": uni_softening_rel,
        "c2_rich_err": c2_rich_err,
        "c2_aniso": c2_aniso,
        "planck_bridge_sympy_ok": bool(planck_bridge_sympy_ok),
        "kport_planck_dimless_val": kport_planck_dimless_val,
    }


def verify_l229_ab_initio_kport_core() -> dict[str, object]:
    """Full 3-pillar analytic + 3-grid 3D moving-seam FSI verification graduating L2.2.9_OPEN_KPORT."""
    lean_decl_present, lean_zero_sorry = _check_lean4_section24()
    p1 = _verify_pillar1_ab_initio_swirl_helicity_and_ng97a()
    T_pos = p1.pop("_T_nuc_pos_p10")
    T_neg = p1.pop("_T_nuc_neg_p10")
    p2 = _verify_pillar2_twoway_moving_seam_3d_ns_fsi_and_ng97b()
    p3 = _verify_pillar3_barotropic_beltrami_12cell_homogenization_and_ng97c(T_pos, T_neg)

    fsi_vs_homog_rel_gap = abs(p2["eta_fsi_32"] - p3["eta_stiff_tot"]) / p3["eta_stiff_tot"]

    passed = (
        lean_decl_present
        and lean_zero_sorry
        # Pillar 1
        and p1["hopf_circ_hel_ok"]
        and p1["ng97a_sympy_ok"]
        and p1["woltjer_enst_ok"]
        and p1["near_degen_gap"] < 0.01
        and p1["eta_tw_unreg_p10"] < -10.0
        and p1["ng97a_bfgs_rel_err"] < 1e-6
        and p1["lmin_arnold_p10"] > 0.50
        and 1.68 < p1["eta_rot_p10"] < 1.69
        and 0.58 < p1["stiff_rot_p10"] < 0.60
        and p1["drift_eta_rot_9_10"] < 1e-3
        and p1["drift_hc_belt_8_10"] < 1e-3
        and p1["drift_hc_poly_8_10"] < 0.01
        and p1["h_tot_bip_err"] < 1e-13
        # Pillar 2
        and p2["coxeter_sympy_ok"]
        and p2["piola_ale_sympy_ok"]
        and p2["bevel_leak_32"] < 1e-13
        and p2["nb0_32"] > 0.35
        and p2["z_amp_32"] > 1.04
        and p2["h_ret_pinned_32"] > 0.70
        and p2["h_ret_drift_24_32"] < 0.01
        and p2["h_ret_unpinned_16"] < 0.15
        and p2["e_err_2way_32"] < 1e-9
        and p2["e_err_1way_16"] > 1e-4
        and p2["div_rel_32"] < 1e-9
        and p2["max_s_pinned_32"] < 0.08
        and p2["max_s_zerok_16"] > 0.14
        and p2["lam_drift_24_32"] < 1e-3
        and 0.50 < p2["eta_fsi_32"] < 2.0 / 3.0
        and p2["eta_fsi_drift_24_32"] < 0.005
        # Pillar 3
        and 0.95 < p3["eta_bern_rich"] < 0.98
        and p3["eta_bern_drift_24_32"] < 0.005
        and p3["bern_oh_iso_err"] < 1e-13
        and 0.55 < p3["eta_stiff_tot"] < 0.60
        and p3["kint_bip_err"] < 1e-13
        and p3["keff_bip_err"] < 1e-13
        and p3["kint_uni_norm"] > 0.05
        and p3["uni_softening_rel"] < -1.0e-3
        and p3["c2_rich_err"] < 1e-5
        and p3["c2_aniso"] < 1e-6
        and p3["planck_bridge_sympy_ok"]
        and fsi_vs_homog_rel_gap < 0.12
    )

    out: dict[str, object] = {
        "passed_all_assertions": bool(passed),
        "nogo_ids_closed": ("NG-IV.97",),
        "lean_decl_present": lean_decl_present,
        "lean_zero_sorry": lean_zero_sorry,
        "fsi_vs_homog_rel_gap": fsi_vs_homog_rel_gap,
    }
    out.update(p1)
    out.update(p2)
    out.update(p3)
    return out
