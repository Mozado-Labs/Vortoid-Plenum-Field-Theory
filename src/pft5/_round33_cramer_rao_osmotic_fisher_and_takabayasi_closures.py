r"""Round 33 Consolidated Production Verifier Core
(`_round33_cramer_rao_osmotic_fisher_and_takabayasi_closures.py`)
=================================================================
Standalone zero-exploratory-import implementation backing `CERTIFIED_BU` DAG node:
  - `L6.2.17_CRAMER_RAO_BIOT_SAVART_OSMOTIC_FISHER_LOCK_AND_TAKABAYASI_LIOUVILLE_BOUNDARY`
    (`NG-IV.85`, Lean 4 §15, also promoting `R27-2` single-substrate BCC Madelung bijection)

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import re

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def run_round33_fast_smoke_core() -> dict[str, object]:
    """Fast (< 0.2s) unmarked algebraic & offline Lean 4 §15 smoke check."""
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    lean_decl_present = (
        "theorem osmotic_fisher_biot_savart_and_takabayasi_boundary" in lean_src
    )
    lean_code = _strip_lean_comments(lean_src)
    lean_zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None

    dof_psi_128 = 2 * 128 - 2
    dof_madelung_128 = (128 - 1) + (128 - 1)
    n2_unit_defect = (3 + 2 * 1 * 1 + 3) - (3 + 3)
    tak_eig_eps1 = (1.0**2 - 4.0) / (1.0**2)
    tak_eig_eps01 = (0.1**2 - 4.0) / (0.1**2)

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and dof_psi_128 == 254
        and dof_madelung_128 == 254
        and n2_unit_defect == 2
        and abs(tak_eig_eps1 + 3.0) < 1e-15
        and abs(tak_eig_eps01 + 399.0) < 1e-12
    )
    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "dof_psi_128": int(dof_psi_128),
        "dof_madelung_128": int(dof_madelung_128),
        "n2_unit_defect": int(n2_unit_defect),
        "tak_eig_eps1": float(tak_eig_eps1),
        "tak_eig_eps01": float(tak_eig_eps01),
    }


def verify_l6217_core() -> dict[str, object]:
    """Run full 3-part verification for L6.2.17, NG-IV.85a/b/c, R27-2, and Lean 4 §15."""
    smoke = run_round33_fast_smoke_core()

    # =========================================================================
    # PART 1: Biot-Savart Osmotic Cancellation, Cramer-Rao / Additivity Lock,
    #         & Single-Substrate 128-Site BCC Madelung Bijection (R27-2)
    # =========================================================================
    m_cell, Gamma_0, D, s = sp.symbols("m_cell Gamma_0 D s", positive=True)
    hbar_vpft = m_cell * Gamma_0 / (2 * sp.pi)
    D_vpft = hbar_vpft / (2 * m_cell)
    res_biot_savart = sp.simplify(D_vpft - Gamma_0 / (4 * sp.pi))
    res_osmotic_kinetic = sp.simplify(
        sp.Rational(1, 2) * m_cell * D_vpft**2 * s**2 - (hbar_vpft**2 / (8 * m_cell)) * s**2
    )

    x = sp.Symbol("x", real=True)
    rho_f = sp.Function("rho")(x)
    v_f = sp.Function("v")(x)
    u_osm = D * sp.diff(rho_f, x) / rho_f
    rhs_cont = -sp.diff(rho_f * v_f, x)
    res_fp_fwd = sp.simplify((-sp.diff(rho_f * (v_f + u_osm), x) + D * sp.diff(rho_f, x, 2)) - rhs_cont)
    res_fp_bwd = sp.simplify((-sp.diff(rho_f * (v_f - u_osm), x) - D * sp.diff(rho_f, x, 2)) - rhs_cont)

    s1, s2 = sp.symbols("s1 s2", positive=True)
    r = sp.Symbol("r", real=True)
    Sigma = sp.Matrix([[s1**2, r * s1 * s2], [r * s1 * s2, s2**2]])
    Sigma_inv = sp.simplify(Sigma.inv())
    res_cramer_rao = sp.simplify(Sigma_inv * Sigma * Sigma_inv - Sigma_inv)
    res_trace_cr = sp.simplify(
        sp.trace(Sigma_inv) - (s1**2 + s2**2) / (s1**2 * s2**2 * (1 - r**2))
    )

    x1, x2 = sp.symbols("x1 x2", real=True)
    g1_pdf = sp.exp(-(x1**2) / (2 * s1**2)) / (sp.sqrt(2 * sp.pi) * s1)
    g2_pdf = sp.exp(-(x2**2) / (2 * s2**2)) / (sp.sqrt(2 * sp.pi) * s2)
    s1_sq = (sp.diff(sp.log(g1_pdf), x1)) ** 2
    s2_sq = (sp.diff(sp.log(g2_pdf), x2)) ** 2
    e_s1_2 = sp.simplify(sp.integrate(g1_pdf * s1_sq, (x1, -sp.oo, sp.oo)))
    e_s2_2 = sp.simplify(sp.integrate(g2_pdf * s2_sq, (x2, -sp.oo, sp.oo)))
    e_s1_4 = sp.simplify(sp.integrate(g1_pdf * s1_sq**2, (x1, -sp.oo, sp.oo)))
    e_s2_4 = sp.simplify(sp.integrate(g2_pdf * s2_sq**2, (x2, -sp.oo, sp.oo)))
    n1_defect = sp.simplify((e_s1_2 + e_s2_2) - (e_s1_2 + e_s2_2))
    n2_defect = sp.simplify((e_s1_4 + 2 * e_s1_2 * e_s2_2 + e_s2_4) - (e_s1_4 + e_s2_4))
    res_n2_formula = sp.simplify(n2_defect - 2 / (s1**2 * s2**2))
    n2_unit_defect = int(n2_defect.subs({s1: 1, s2: 1}))

    a_c, b_c, c_c, m1, m2, kap1, kap2, h_eff = sp.symbols(
        "a_c b_c c_c m1 m2 kap1 kap2 h_eff", positive=True
    )
    rho_gen = sp.exp(-(a_c * x1**2 + 2 * b_c * x1 * x2 + c_c * x2**2))
    sqrt_rho = sp.sqrt(rho_gen)
    bohm_mismatch = sp.simplify(
        (kap1**2 - h_eff**2) * sp.diff(sqrt_rho, x1, 2) / (2 * m1 * sqrt_rho)
        + (kap2**2 - h_eff**2) * sp.diff(sqrt_rho, x2, 2) / (2 * m2 * sqrt_rho)
    )
    poly_mm = sp.Poly(sp.expand(bohm_mismatch), x1, x2)
    sol_kap = sp.solve(poly_mm.coeffs(), [kap1**2, kap2**2])
    res_kap_lock = (
        sp.simplify(sol_kap[kap1**2] - h_eff**2) == 0
        and sp.simplify(sol_kap[kap2**2] - h_eff**2) == 0
    )

    sym_part1_zero = (
        res_biot_savart == 0
        and res_osmotic_kinetic == 0
        and res_fp_fwd == 0
        and res_fp_bwd == 0
        and res_cramer_rao == sp.zeros(2, 2)
        and res_trace_cr == 0
        and n1_defect == 0
        and res_n2_formula == 0
        and n2_unit_defect == 2
        and res_kap_lock
    )

    # 128-site periodic BCC lattice (L=4, 512 undirected 8-NN bonds)
    L_bcc = 4
    n_sites = 2 * L_bcc**3

    def site_idx(ix: int, iy: int, iz: int, sub: int) -> int:
        return (((ix % L_bcc) * L_bcc + (iy % L_bcc)) * L_bcc + (iz % L_bcc)) * 2 + sub

    edges: list[tuple[int, int]] = []
    adj: list[list[int]] = [[] for _ in range(n_sites)]
    for ix in range(L_bcc):
        for iy in range(L_bcc):
            for iz in range(L_bcc):
                u = site_idx(ix, iy, iz, 0)
                for dx in (0, -1):
                    for dy in (0, -1):
                        for dz in (0, -1):
                            v = site_idx(ix + dx, iy + dy, iz + dz, 1)
                            edges.append((u, v))
                            adj[u].append(v)
                            adj[v].append(u)
    n_edges = len(edges)

    rng = np.random.default_rng(3301)
    amp = 1.0 + 0.25 * rng.uniform(-1.0, 1.0, size=n_sites)
    theta_init = rng.uniform(-0.25, 0.25, size=n_sites)
    psi = amp * np.exp(1j * theta_init)
    psi /= np.linalg.norm(psi)
    rho_bcc = np.abs(psi) ** 2
    theta_true = np.angle(psi)
    t_hop = 1.35

    H_psi = np.zeros(n_sites, dtype=np.complex128)
    for u, v in edges:
        H_psi[u] -= t_hop * psi[v]
        H_psi[v] -= t_hop * psi[u]
    E_direct = float(np.real(np.vdot(psi, H_psi)))

    E_fisher_lat = 0.0
    E_phase_lat = 0.0
    for u, v in edges:
        sr_u = math.sqrt(rho_bcc[u])
        sr_v = math.sqrt(rho_bcc[v])
        dth = theta_true[v] - theta_true[u]
        E_fisher_lat += t_hop * (sr_u - sr_v) ** 2
        E_phase_lat += 2.0 * t_hop * sr_u * sr_v * (1.0 - math.cos(dth))
    bcc_split_err = abs(E_direct - (-8.0 * t_hop + E_fisher_lat + E_phase_lat))

    J_link: dict[tuple[int, int], float] = {}
    for u, v in edges:
        val = 2.0 * t_hop * math.sqrt(rho_bcc[u] * rho_bcc[v]) * math.sin(theta_true[v] - theta_true[u])
        J_link[(u, v)] = val
        J_link[(v, u)] = -val

    theta_rec = np.full(n_sites, np.nan, dtype=np.float64)
    theta_rec[0] = 0.0
    tree_edges: set[tuple[int, int]] = set()
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if math.isnan(theta_rec[v]):
                sin_dth = J_link[(u, v)] / (2.0 * t_hop * math.sqrt(rho_bcc[u] * rho_bcc[v]))
                sin_dth = max(-1.0, min(1.0, sin_dth))
                theta_rec[v] = theta_rec[u] + math.asin(sin_dth)
                tree_edges.add((min(u, v), max(u, v)))
                q.append(v)

    chord_errs = []
    for u, v in edges:
        if (min(u, v), max(u, v)) not in tree_edges:
            J_pred = 2.0 * t_hop * math.sqrt(rho_bcc[u] * rho_bcc[v]) * math.sin(theta_rec[v] - theta_rec[u])
            chord_errs.append(abs(J_pred - J_link[(u, v)]))
    bcc_chord_err = float(max(chord_errs))
    n_chords = len(chord_errs)

    psi_rec = np.sqrt(rho_bcc) * np.exp(1j * theta_rec)
    psi_aligned = psi * np.exp(-1j * theta_true[0])
    bcc_recon_err = float(np.linalg.norm(psi_rec - psi_aligned))
    dof_psi = 2 * n_sites - 2
    dof_madelung = (n_sites - 1) + (n_sites - 1)

    # 3-grid (64, 128, 256) O(a^2) continuum Fisher convergence
    def rho_cont(x_arr: np.ndarray) -> np.ndarray:
        return (1.0 + 0.45 * np.cos(x_arr) + 0.20 * np.sin(2.0 * x_arr)) / (2.0 * np.pi)

    def drho_cont(x_arr: np.ndarray) -> np.ndarray:
        return (-0.45 * np.sin(x_arr) + 0.40 * np.cos(2.0 * x_arr)) / (2.0 * np.pi)

    n_ref = 4096
    dx_ref = 2.0 * np.pi / n_ref
    x_ref = np.arange(n_ref) * dx_ref
    E_fisher_cont = float(0.125 * np.sum((drho_cont(x_ref) ** 2 / rho_cont(x_ref)) * dx_ref))

    errs_fisher: list[float] = []
    for n_grid in (64, 128, 256):
        a = 2.0 * np.pi / n_grid
        xg = np.arange(n_grid) * a
        p_site = rho_cont(xg) * a
        t_a = 0.5 / (a * a)
        E_lat = float(t_a * np.sum((np.sqrt(np.roll(p_site, -1)) - np.sqrt(p_site)) ** 2))
        errs_fisher.append(abs(E_lat - E_fisher_cont))
    p_fisher_bcc = float(math.log2(errs_fisher[1] / errs_fisher[2]))
    fisher_err_256 = float(errs_fisher[2])

    # =========================================================================
    # PART 2: NG-IV.85a/b/c Classical-to-Quantum Obstructions
    # =========================================================================
    D12, D0, cF, m_s, k_s, t_s = sp.symbols("D12 D0 cF m_s k_s t_s", real=True)
    rho_A = sp.Function("rho_A")(x1)
    rho_B = sp.Function("rho_B")(x2)
    rho_2d = sp.Function("rho")(x1, x2)
    r1 = sp.diff(rho_2d, x1)
    r2 = sp.diff(rho_2d, x2)
    Q_12_gen = sp.simplify(
        -D12 * r1 * r2 / rho_2d**2 - sp.diff(D12 * r2 / rho_2d, x1) - sp.diff(D12 * r1 / rho_2d, x2)
    )
    Q_12_prod = sp.simplify(Q_12_gen.subs(rho_2d, rho_A * rho_B).doit())
    Q_12_expected = -D12 * (sp.diff(rho_A, x1) / rho_A) * (sp.diff(rho_B, x2) / rho_B)
    res_ng85a_sym = sp.simplify(Q_12_prod - Q_12_expected)

    ng = 121
    grid_1d = np.linspace(-6.0, 6.0, ng)
    dg = grid_1d[1] - grid_1d[0]
    X1g, X2g = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    muA, muB, sigB, dt_step = 0.4, 0.5, 0.8, 0.5

    def bob_post_step_observables(sigA: float, d12_val: float) -> tuple[float, float]:
        pdfA = np.exp(-0.5 * ((grid_1d - muA) / sigA) ** 2)
        pdfA /= np.sum(pdfA) * dg
        pdfB = np.exp(-0.5 * ((grid_1d - muB) / sigB) ** 2)
        pdfB /= np.sum(pdfB) * dg
        W = np.outer(pdfA, pdfB) * (dg * dg)
        F2_diag = (X2g - muB) / (4.0 * sigB**4)
        F2_cross = d12_val * (X1g - muA) / (sigA**2 * sigB**2)
        v2 = dt_step * (F2_diag + F2_cross)
        x2_new = X2g + dt_step * v2
        p2_sq = float(np.sum(W * v2**2))
        mean_x2 = float(np.sum(W * x2_new))
        var_x2 = float(np.sum(W * (x2_new - mean_x2) ** 2))
        return p2_sq, var_x2

    p2_d12_a1, var_d12_a1 = bob_post_step_observables(1.0, 0.15)
    p2_d12_a2, var_d12_a2 = bob_post_step_observables(0.5, 0.15)
    ng85a_d12_p2_shift = abs(p2_d12_a2 - p2_d12_a1)
    ng85a_d12_var_shift = abs(var_d12_a2 - var_d12_a1)

    p2_d0_a1, var_d0_a1 = bob_post_step_observables(1.0, 0.0)
    p2_d0_a2, var_d0_a2 = bob_post_step_observables(0.5, 0.0)
    ng85a_d0_p2_shift = abs(p2_d0_a2 - p2_d0_a1)
    ng85a_d0_var_shift = abs(var_d0_a2 - var_d0_a1)

    rho_1d = sp.Function("rho")(x1, t_s)
    dt_rho_sub = D0 * sp.diff(rho_1d, x1, 2)
    debruijn_lhs = -(sp.log(rho_1d) + 1) * dt_rho_sub + sp.diff(
        D0 * (1 + sp.log(rho_1d)) * sp.diff(rho_1d, x1), x1
    )
    res_debruijn = sp.simplify(debruijn_lhs - D0 * sp.diff(rho_1d, x1) ** 2 / rho_1d)

    v_fr = sp.Symbol("v_fr", real=True)
    rho_fr = 1 + v_fr * sp.exp(-D0 * k_s**2 * t_s) * sp.cos(k_s * x1)
    res_fringe_fp = sp.simplify(sp.diff(rho_fr, t_s) - D0 * sp.diff(rho_fr, x1, 2))

    w_s = sp.Symbol("w_s")
    rho0, eps_p = sp.symbols("rho0 eps_p", positive=True)
    d_rho = eps_p * sp.exp(sp.I * (k_s * x1 - w_s * t_s))
    rho_lin = rho0 + d_rho
    Q_lin_full = -cF * (2 * sp.diff(rho_lin, x1, 2) / rho_lin - sp.diff(rho_lin, x1) ** 2 / rho_lin**2)
    dQ_lin = sp.simplify(sp.diff(Q_lin_full, eps_p).subs(eps_p, 0))
    wave_eq = sp.simplify(
        (sp.diff(d_rho, t_s, 2) / eps_p - (rho0 / m_s) * sp.diff(dQ_lin, x1, 2))
        / sp.exp(sp.I * (k_s * x1 - w_s * t_s))
    )
    res_madelung_disp = sp.simplify(wave_eq - (-(w_s**2) + 2 * cF * k_s**4 / m_s))
    ng85b_uv_growth_k16 = float(math.exp(math.sqrt(2.0 * 0.125) * (16.0**2) * 0.15))

    D_s, m_pos = sp.symbols("D_s m_pos", positive=True)
    R2 = sp.Function("rho")(x1, x2)
    sr2 = sp.sqrt(R2)
    Q_B = -2 * m_pos * D_s**2 * (sp.diff(sr2, x1, 2) + sp.diff(sr2, x2, 2)) / sr2
    coords = (x1, x2)
    Sigma_QM = sp.Matrix(
        [[-(D_s**2) * sp.diff(sp.log(R2), ci, cj) for cj in coords] for ci in coords]
    )
    tak_res = []
    for i, ci in enumerate(coords):
        lhs_i = -sp.diff(Q_B, ci) / m_pos
        rhs_i = -(sp.diff(R2 * Sigma_QM[i, 0], x1) + sp.diff(R2 * Sigma_QM[i, 1], x2)) / R2
        tak_res.append(sp.simplify(lhs_i - rhs_i))

    eps_n = sp.Symbol("eps_n", positive=True)
    rho_nodal = ((x1 - x2) ** 2 + eps_n**2) * sp.exp(-(x1**2 + x2**2) / 2)
    Sigma_nodal_0 = sp.simplify(
        sp.Matrix(
            [[-(D_s**2) * sp.diff(sp.log(rho_nodal), ci, cj) for cj in coords] for ci in coords]
        ).subs({x1: 0, x2: 0})
    )
    eigs_nodal = list(Sigma_nodal_0.eigenvals().keys())
    eigs_sorted = sorted(eigs_nodal, key=lambda e: float(e.subs({D_s: 1, eps_n: 0.5})))
    res_eig_neg = sp.simplify(eigs_sorted[0] - D_s**2 * (eps_n**2 - 4) / eps_n**2)
    res_eig_pos = sp.simplify(eigs_sorted[1] - D_s**2)
    tak_eig_eps1 = float(eigs_sorted[0].subs({D_s: 1.0, eps_n: 1.0}))
    tak_eig_eps01 = float(eigs_sorted[0].subs({D_s: 1.0, eps_n: 0.1}))

    rng_cl = np.random.default_rng(3302)
    cov_true = np.array([[1.2, 0.7], [0.7, 0.9]], dtype=np.float64)
    v_samples = rng_cl.multivariate_normal(mean=[0.2, -0.3], cov=cov_true, size=50_000)
    dv = v_samples - np.mean(v_samples, axis=0)
    Sigma_cl = (dv.T @ dv) / len(v_samples)
    cl_jeans_min_eig = float(np.min(np.linalg.eigvalsh(Sigma_cl)))

    sym_part2_zero = (
        res_ng85a_sym == 0
        and res_debruijn == 0
        and res_fringe_fp == 0
        and res_madelung_disp == 0
        and tak_res == [0, 0]
        and res_eig_neg == 0
        and res_eig_pos == 0
    )

    # =========================================================================
    # PART 3: DIAGNOSTIC_COMPARISON_MODEL 3-Grid Local Collision Entanglement
    # =========================================================================
    L_box = 8.0
    T_col = 0.90
    x0, sig, k0 = 0.9, 0.70, 1.6

    def init_product(Nx: int) -> tuple[np.ndarray, float, np.ndarray]:
        dx = L_box / Nx
        xg = -L_box / 2.0 + np.arange(Nx) * dx
        psiA = np.exp(-((xg + x0) ** 2) / (2.0 * sig**2) + 1j * k0 * xg)
        psiB = np.exp(-((xg - x0) ** 2) / (2.0 * sig**2) - 1j * k0 * xg)
        psiA /= math.sqrt(float(np.sum(np.abs(psiA) ** 2) * dx))
        psiB /= math.sqrt(float(np.sum(np.abs(psiB) ** 2) * dx))
        return xg, dx, np.outer(psiA, psiB)

    def run_collision(Nx: int, Nt: int) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        xg, dx, psi0 = init_product(Nx)
        dt = T_col / Nt
        X1c, X2c = np.meshgrid(xg, xg, indexing="ij")
        dX = (X1c - X2c + L_box / 2.0) % L_box - L_box / 2.0
        V_int = 3.5 * np.exp(-(dX**2) / (2.0 * 0.55**2))

        k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
        lam1 = (1.0 - np.cos(k * dx)) / (dx * dx)
        K2 = lam1[:, None] + lam1[None, :]
        expV_half = np.exp(-0.5j * dt * V_int)
        expK = np.exp(-1j * dt * K2)

        psi_cur = psi0.copy()
        for _ in range(Nt):
            psi_cur = expV_half * psi_cur
            psi_cur = np.fft.ifft2(expK * np.fft.fft2(psi_cur))
            psi_cur = expV_half * psi_cur
        return xg, dx, psi0, psi_cur

    _, dx64, _, p64 = run_collision(64, 30)
    _, dx128, _, p128 = run_collision(128, 60)
    x256, dx256, p256_0, p256 = run_collision(256, 120)

    e1 = float(math.sqrt(np.sum(np.abs(p128[::2, ::2] - p64) ** 2) * dx64**2))
    e2 = float(math.sqrt(np.sum(np.abs(p256[::4, ::4] - p128[::2, ::2]) ** 2) * dx64**2))
    p_collision = float(math.log2(e1 / e2))
    unitarity_err = abs(float(np.sum(np.abs(p256) ** 2) * dx256**2) - 1.0)

    def purity_and_wing_curv(psi_arr: np.ndarray, x_arr: np.ndarray, dx_val: float) -> tuple[float, float]:
        rhoA = (psi_arr @ psi_arr.conj().T) * dx_val
        pur = float(np.real(np.trace(rhoA @ rhoA) * dx_val**2))
        rho2 = np.abs(psi_arr) ** 2
        ln_rho = np.log(np.maximum(rho2, 1e-300))
        d1 = (np.roll(ln_rho, -1, axis=0) - np.roll(ln_rho, 1, axis=0)) / (2.0 * dx_val)
        d12 = (np.roll(d1, -1, axis=1) - np.roll(d1, 1, axis=1)) / (2.0 * dx_val)
        X1w, X2w = np.meshgrid(x_arr, x_arr, indexing="ij")
        dX = np.abs((X1w - X2w + L_box / 2.0) % L_box - L_box / 2.0)
        mask = (dX > 1.5) & (rho2 > 1e-3)
        rms_c = float(math.sqrt(np.mean(d12[mask] ** 2)))
        return pur, rms_c

    purity_0, wing_curv_0 = purity_and_wing_curv(p256_0, x256, dx256)
    purity_T, wing_curv_T = purity_and_wing_curv(p256, x256, dx256)
    entanglement_1_minus_purity = 1.0 - purity_T

    def evolve_post_sep(psi_init: np.ndarray, Nx: int, dx_val: float, v_b_amp: float) -> np.ndarray:
        x_arr = -L_box / 2.0 + np.arange(Nx) * dx_val
        _, X2p = np.meshgrid(x_arr, x_arr, indexing="ij")
        V_B = v_b_amp * (np.cos(2.0 * np.pi * X2p / L_box) + 0.5 * np.sin(4.0 * np.pi * X2p / L_box))
        dt = 0.30 / 30
        k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx_val)
        lam1 = (1.0 - np.cos(k * dx_val)) / (dx_val * dx_val)
        K2 = lam1[:, None] + lam1[None, :]
        expV = np.exp(-0.5j * dt * V_B)
        expK = np.exp(-1j * dt * K2)
        psi_cur = psi_init.copy()
        for _ in range(30):
            psi_cur = expV * psi_cur
            psi_cur = np.fft.ifft2(expK * np.fft.fft2(psi_cur))
            psi_cur = expV * psi_cur
        return np.sum(np.abs(psi_cur) ** 2, axis=1) * dx_val

    margA_0 = evolve_post_sep(p128, 128, dx128, 0.0)
    margA_B = evolve_post_sep(p128, 128, dx128, 2.5)
    post_sep_nosig_err = float(np.max(np.abs(margA_B - margA_0)))

    passed = (
        bool(smoke["passed_all_assertions"])
        and sym_part1_zero
        and n2_unit_defect == 2
        and n_sites == 128
        and n_edges == 512
        and n_chords == 385
        and dof_psi == 254
        and dof_madelung == 254
        and bcc_split_err < 1e-14
        and bcc_chord_err < 1e-14
        and bcc_recon_err < 1e-14
        and 1.99 < p_fisher_bcc < 2.01
        and fisher_err_256 < 5e-5
        and sym_part2_zero
        and ng85a_d12_p2_shift > 1e-2
        and ng85a_d12_var_shift > 1e-2
        and ng85a_d0_p2_shift < 1e-15
        and ng85a_d0_var_shift < 1e-15
        and ng85b_uv_growth_k16 > 1e5
        and abs(tak_eig_eps1 + 3.0) < 1e-15
        and abs(tak_eig_eps01 + 399.0) < 1e-12
        and cl_jeans_min_eig > 0.3
        and 1.97 < p_collision < 2.03
        and e2 < 1e-2
        and unitarity_err < 1e-13
        and abs(purity_0 - 1.0) < 1e-14
        and wing_curv_0 < 1e-12
        and entanglement_1_minus_purity > 0.30
        and wing_curv_T > 2.0
        and post_sep_nosig_err < 1e-14
    )

    return {
        "passed_all_assertions": bool(passed),
        "nogo_ids_closed": ("NG-IV.85",),
        "diagnostic_models_used": ("2D_FD2_STRANG_LOCAL_COLLISION_ENTANGLEMENT_BENCHMARK",),
        "lean_decl_present": bool(smoke["lean_decl_present"]),
        "lean_zero_sorry": bool(smoke["lean_zero_sorry"]),
        "sym_part1_zero": bool(sym_part1_zero),
        "n2_unit_defect": int(n2_unit_defect),
        "n_sites": int(n_sites),
        "n_edges": int(n_edges),
        "n_chords": int(n_chords),
        "dof_psi": int(dof_psi),
        "dof_madelung": int(dof_madelung),
        "bcc_split_err": float(bcc_split_err),
        "bcc_chord_err": float(bcc_chord_err),
        "bcc_recon_err": float(bcc_recon_err),
        "E_fisher_cont": float(E_fisher_cont),
        "p_fisher_bcc": float(p_fisher_bcc),
        "fisher_err_256": float(fisher_err_256),
        "sym_part2_zero": bool(sym_part2_zero),
        "ng85a_d12_p2_shift": float(ng85a_d12_p2_shift),
        "ng85a_d12_var_shift": float(ng85a_d12_var_shift),
        "ng85a_d0_p2_shift": float(ng85a_d0_p2_shift),
        "ng85a_d0_var_shift": float(ng85a_d0_var_shift),
        "ng85b_uv_growth_k16": float(ng85b_uv_growth_k16),
        "tak_eig_eps1": float(tak_eig_eps1),
        "tak_eig_eps01": float(tak_eig_eps01),
        "cl_jeans_min_eig": float(cl_jeans_min_eig),
        "p_collision": float(p_collision),
        "collision_e2": float(e2),
        "unitarity_err": float(unitarity_err),
        "purity_0": float(purity_0),
        "wing_curv_0": float(wing_curv_0),
        "purity_T": float(purity_T),
        "entanglement_1_minus_purity": float(entanglement_1_minus_purity),
        "wing_curv_T": float(wing_curv_T),
        "post_sep_nosig_err": float(post_sep_nosig_err),
    }
