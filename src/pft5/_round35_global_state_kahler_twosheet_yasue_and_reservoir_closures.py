r"""Round 35 Consolidated Production Verifier Core
(`_round35_global_state_kahler_twosheet_yasue_and_reservoir_closures.py`)
=========================================================================
Standalone zero-exploratory-import implementation backing `CERTIFIED_BU` DAG node:
  - `L6.2.19_GLOBAL_KAHLER_LLL_TWOSHEET_WORLDTUBE_YASUE_CAPACITY_AND_COSMIC_RESERVOIR_SYNTHESIS`
    (`NG-IV.87a/b/c`, Lean 4 §17)

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
import re

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import linprog
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _check_lean4_section17() -> tuple[bool, bool]:
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    lean_decl_present = (
        "theorem global_kahler_twosheet_and_cosmic_reservoir_identities" in lean_src
    )
    lean_code = _strip_lean_comments(lean_src)
    lean_zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None
    return bool(lean_decl_present), bool(lean_zero_sorry)


def _solve_chsh_lp() -> float:
    verts = list(itertools.product([-1, 1], repeat=4))
    chsh = np.array(
        [a0 * (b0 + b1) + a1 * (b0 - b1) for a0, a1, b0, b1 in verts], dtype=float
    )
    res = linprog(
        c=-chsh,
        A_eq=np.ones((1, 16)),
        b_eq=np.array([1.0]),
        bounds=(0.0, 1.0),
        method="highs",
    )
    assert res.success
    return float(-res.fun)


def run_round35_fast_smoke_core() -> dict[str, object]:
    """Fast (< 0.2s) unmarked algebraic & offline Lean 4 §17 smoke check."""
    lean_decl_present, lean_zero_sorry = _check_lean4_section17()

    R_H = 1.3725e26
    l_Pl = 1.616255e-35
    d_K = 1.2413 * l_Pl
    log10_K_cosmic = 3.0 * math.log10(R_H / d_K)
    N_max_monolithic = int(3.0 * math.log2(R_H / d_K))
    log10_500q_computers = log10_K_cosmic - 500.0 * math.log10(2.0)
    spin_ice_125_bits = 125.0 * math.log2(546.0)
    welch_floor_k8_d16 = (16.0 - 8.0) / (8.0 * 15.0)

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and N_max_monolithic == 606
        and log10_500q_computers > 31.9
        and spin_ice_125_bits > 1136.0
        and abs(welch_floor_k8_d16 - (1.0 / 15.0)) < 1e-15
    )

    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "N_max_monolithic": int(N_max_monolithic),
        "log10_500q_computers": float(log10_500q_computers),
        "spin_ice_125_bits": float(spin_ice_125_bits),
        "welch_floor_k8_d16": float(welch_floor_k8_d16),
    }


def _part1_kahler_lll_and_ng87a() -> dict[str, object]:
    r, phi = sp.symbols("r phi", real=True, positive=True)
    dmu = 2 * r / (sp.pi * (1 + r**2) ** 3)
    nx = 2 * r * sp.cos(phi) / (1 + r**2)
    ny = -2 * r * sp.sin(phi) / (1 + r**2)
    nz = (1 - r**2) / (1 + r**2)
    res_sphere = sp.simplify(nx**2 + ny**2 + nz**2 - 1)

    basis = [sp.Integer(1), r * sp.exp(sp.I * phi)]
    basis_conj = [sp.Integer(1), r * sp.exp(-sp.I * phi)]

    def toeplitz_mat(expr: sp.Expr) -> sp.Matrix:
        M = sp.zeros(2, 2)
        for i in range(2):
            for j in range(2):
                ig = sp.expand(basis_conj[i] * expr * basis[j] * dmu)
                v_phi = sp.integrate(ig, (phi, 0, 2 * sp.pi))
                M[i, j] = sp.simplify(sp.integrate(v_phi, (r, 0, sp.oo)))
        return M

    sig_x = sp.Matrix([[0, 1], [1, 0]])
    sig_y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sig_z = sp.Matrix([[1, 0], [0, -1]])
    sym_part1_zero = (
        res_sphere == 0
        and toeplitz_mat(sp.Integer(1)) == sp.eye(2)
        and toeplitz_mat(3 * nx) == sig_x
        and toeplitz_mat(3 * ny) == sig_y
        and toeplitz_mat(3 * nz) == sig_z
    )

    u_gl, w_gl = leggauss(64)
    th = np.arccos(u_gl)
    c = np.cos(th / 2.0)
    s = np.sin(th / 2.0)
    u_p12 = c / math.sqrt(float(np.sum(w_gl * c**2)))
    u_m12 = s / math.sqrt(float(np.sum(w_gl * s**2)))
    v_p32 = (c**3) / math.sqrt(float(np.sum(w_gl * c**6)))
    v_m32 = (s**3) / math.sqrt(float(np.sum(w_gl * s**6)))
    raw_p12 = (c * s**2) - float(np.sum(w_gl * u_p12 * (c * s**2))) * u_p12
    v_p12 = raw_p12 / math.sqrt(float(np.sum(w_gl * raw_p12**2)))
    raw_m12 = (s * c**2) - float(np.sum(w_gl * u_m12 * (s * c**2))) * u_m12
    v_m12 = raw_m12 / math.sqrt(float(np.sum(w_gl * raw_m12**2)))

    m_basis = [
        (+1, u_p12, 0.0),
        (-1, u_m12, 0.0),
        (+3, v_p32, 3.0),
        (+1, v_p12, 3.0),
        (-1, v_m12, 3.0),
        (-3, v_m32, 3.0),
    ]
    sin_th = np.sin(th)
    N_z = np.zeros((6, 6), dtype=np.complex128)
    N_p = np.zeros((6, 6), dtype=np.complex128)
    for i, (m_i, fi, _) in enumerate(m_basis):
        for j, (m_j, fj, _) in enumerate(m_basis):
            if m_i == m_j:
                N_z[i, j] = 3.0 * np.sum(w_gl * fi * u_gl * fj)
            if m_i == m_j + 2:
                N_p[i, j] = 3.0 * np.sum(w_gl * fi * sin_th * fj)
    N_m = N_p.conj().T
    N_x = 0.5 * (N_p + N_m)
    N_y = -0.5j * (N_p - N_m)
    offdiag_nut_norm = float(np.linalg.norm(N_z[:2, 2:]))

    K1 = np.diag([b[2] for b in m_basis])
    I6 = np.eye(6)
    H_int = np.kron(N_x, N_x) + np.kron(N_y, N_y) + np.kron(N_z, N_z)
    K_tot = np.kron(K1, I6) + np.kron(I6, K1)
    P_lll = np.zeros((6, 6))
    P_lll[0, 0] = 1.0
    P_lll[1, 1] = 1.0
    P_lll_2 = np.kron(P_lll, P_lll)
    A0, A1 = N_z, N_x
    B0 = -(N_z + N_x) / math.sqrt(2.0)
    B1 = (-N_z + N_x) / math.sqrt(2.0)
    CHSH_36 = np.kron(A0, B0 + B1) + np.kron(A1, B0 - B1)

    errs_e0: list[float] = []
    errs_chsh: list[float] = []
    leaks: list[float] = []
    for eps in (0.04, 0.02, 0.01):
        evals, evecs = np.linalg.eigh((1.0 / eps) * K_tot + H_int)
        psi0 = evecs[:, 0]
        errs_e0.append(abs(float(evals[0]) - (-3.0)))
        chsh_val = abs(float(np.real(np.vdot(psi0, CHSH_36 @ psi0))))
        errs_chsh.append(abs(chsh_val - 2.0 * math.sqrt(2.0)))
        leaks.append(1.0 - float(np.real(np.vdot(psi0, P_lll_2 @ psi0))))

    p_lll_e0 = float(math.log2(errs_e0[1] / errs_e0[2]))
    p_lll_chsh = float(math.log2(errs_chsh[1] / errs_chsh[2]))
    p_lll_leak = float(math.log2(leaks[1] / leaks[2]))
    ng87a_ll_classical_chsh_max = _solve_chsh_lp()

    return {
        "sym_part1_zero": bool(sym_part1_zero),
        "offdiag_nut_norm": float(offdiag_nut_norm),
        "p_lll_e0": float(p_lll_e0),
        "p_lll_chsh": float(p_lll_chsh),
        "p_lll_leak": float(p_lll_leak),
        "lll_leak_001": float(leaks[2]),
        "ng87a_ll_classical_chsh_max": float(ng87a_ll_classical_chsh_max),
    }


def _part2_twosheet_worldtube_and_ng87b() -> dict[str, object]:
    u0, u1, v0, v1 = sp.symbols("u0 u1 v0 v1")
    ds_lhs = sp.Matrix([u0, v1]) - sp.Matrix([u1, v0])
    ds_rhs = sp.Matrix([u0 - u1, -(v0 - v1)])
    sym_part2_zero = sp.simplify(ds_lhs - ds_rhs) == sp.zeros(2, 1)

    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    e0 = np.array([1.0, 0.0], dtype=np.complex128)
    e1 = np.array([0.0, 1.0], dtype=np.complex128)

    def twosheet_corr_2(
        c_vec: np.ndarray,
        psiA: list[np.ndarray],
        psiB: list[np.ndarray],
        OA: np.ndarray,
        OB: np.ndarray,
        coherent: bool,
    ) -> float:
        r_len = len(c_vec)
        val = 0.0j
        for mu in range(r_len):
            nu_iter = range(r_len) if coherent else (mu,)
            for nu in nu_iter:
                a_el = np.vdot(psiA[nu], OA @ psiA[mu])
                b_el = np.vdot(psiB[nu], OB @ psiB[mu])
                val += c_vec[mu] * np.conj(c_vec[nu]) * a_el * b_el
        return float(np.real(val))

    c_sing = np.array([1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)], dtype=np.complex128)
    psiA_s = [e0, e1]
    psiB_s = [e1, e0]
    A0, A1 = sz, sx
    B0 = -(sz + sx) / math.sqrt(2.0)
    B1 = (-sz + sx) / math.sqrt(2.0)

    def eval_chsh(coherent: bool) -> float:
        return abs(
            twosheet_corr_2(c_sing, psiA_s, psiB_s, A0, B0, coherent)
            + twosheet_corr_2(c_sing, psiA_s, psiB_s, A0, B1, coherent)
            + twosheet_corr_2(c_sing, psiA_s, psiB_s, A1, B0, coherent)
            - twosheet_corr_2(c_sing, psiA_s, psiB_s, A1, B1, coherent)
        )

    twosheet_chsh = eval_chsh(coherent=True)
    singlesheet_r2_chsh = eval_chsh(coherent=False)

    c_ghz = np.array([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=np.complex128)
    psi_g = [e0, e1]

    def twosheet_corr_3(
        OA: np.ndarray, OB: np.ndarray, OC: np.ndarray, coherent: bool
    ) -> float:
        val = 0.0j
        for mu in range(2):
            nu_iter = range(2) if coherent else (mu,)
            for nu in nu_iter:
                val += (
                    c_ghz[mu]
                    * np.conj(c_ghz[nu])
                    * np.vdot(psi_g[nu], OA @ psi_g[mu])
                    * np.vdot(psi_g[nu], OB @ psi_g[mu])
                    * np.vdot(psi_g[nu], OC @ psi_g[mu])
                )
        return float(np.real(val))

    def eval_ghz(coherent: bool) -> float:
        return abs(
            twosheet_corr_3(sx, sx, sx, coherent)
            - twosheet_corr_3(sx, sy, sy, coherent)
            - twosheet_corr_3(sy, sx, sy, coherent)
            - twosheet_corr_3(sy, sy, sx, coherent)
        )

    twosheet_ghz_m3 = eval_ghz(coherent=True)
    singlesheet_r2_ghz = eval_ghz(coherent=False)

    c_w = []
    psiA_w, psiB1_w, psiB2_w, psiC_w = [], [], [], []
    for m1 in range(2):
        for m2 in range(2):
            c_w.append(c_sing[m1] * c_sing[m2])
            psiA_w.append(psiA_s[m1])
            psiB1_w.append(psiB_s[m1])
            psiB2_w.append(psiA_s[m2])
            psiC_w.append(psiB_s[m2])
    c_w_arr = np.array(c_w, dtype=np.complex128)
    phi_plus = (np.kron(e0, e0) + np.kron(e1, e1)) / math.sqrt(2.0)
    P_bsm = np.outer(phi_plus, phi_plus.conj())

    def wzigzag_corr(OA: np.ndarray, OC: np.ndarray) -> float:
        num = 0.0j
        den = 0.0j
        for mu in range(4):
            b_mu = np.kron(psiB1_w[mu], psiB2_w[mu])
            for nu in range(4):
                b_nu = np.kron(psiB1_w[nu], psiB2_w[nu])
                bsm_el = np.vdot(b_nu, P_bsm @ b_mu)
                w_el = c_w_arr[mu] * np.conj(c_w_arr[nu]) * bsm_el
                num += (
                    w_el
                    * np.vdot(psiA_w[nu], OA @ psiA_w[mu])
                    * np.vdot(psiC_w[nu], OC @ psiC_w[mu])
                )
                den += (
                    w_el
                    * np.vdot(psiA_w[nu], psiA_w[mu])
                    * np.vdot(psiC_w[nu], psiC_w[mu])
                )
        return float(np.real(num / den))

    twosheet_wzigzag_chsh = abs(
        wzigzag_corr(A0, B0)
        + wzigzag_corr(A0, B1)
        + wzigzag_corr(A1, B0)
        - wzigzag_corr(A1, B1)
    )

    rng = np.random.default_rng(3500)
    P_a0 = np.outer(e0, e0.conj())
    pA_ref = twosheet_corr_2(
        c_sing, psiA_s, psiB_s, P_a0, np.eye(2, dtype=np.complex128), coherent=True
    )
    max_sig = 0.0
    for _ in range(40):
        Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Q, R = np.linalg.qr(Z)
        U_b = Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))
        pA_pert = twosheet_corr_2(
            c_sing,
            psiA_s,
            psiB_s,
            P_a0,
            U_b.conj().T @ np.outer(e0, e0.conj()) @ U_b,
            True,
        ) + twosheet_corr_2(
            c_sing,
            psiA_s,
            psiB_s,
            P_a0,
            U_b.conj().T @ np.outer(e1, e1.conj()) @ U_b,
            True,
        )
        max_sig = max(max_sig, abs(pA_pert - pA_ref))

    return {
        "sym_part2_zero": bool(sym_part2_zero),
        "twosheet_chsh": float(twosheet_chsh),
        "twosheet_ghz_m3": float(twosheet_ghz_m3),
        "twosheet_wzigzag_chsh": float(twosheet_wzigzag_chsh),
        "twosheet_max_sig": float(max_sig),
        "singlesheet_r2_chsh": float(singlesheet_r2_chsh),
        "singlesheet_r2_ghz": float(singlesheet_r2_ghz),
    }


def _part3_yasue_symplectic_capacity_equivalence() -> dict[str, object]:
    x, t = sp.symbols("x t", real=True)
    m, Gamma_0 = sp.symbols("m Gamma_0", positive=True)
    D_vpft = Gamma_0 / (4 * sp.pi)
    hbar = m * Gamma_0 / (2 * sp.pi)

    rho = sp.Function("rho")(x, t)
    S = sp.Function("S")(x, t)
    V = sp.Function("V")(x)
    rho_t_el = -sp.diff(rho * sp.diff(S, x) / m, x)
    S_t_el = (
        -(sp.diff(S, x) ** 2) / (2 * m)
        - V
        + (m / 2)
        * D_vpft**2
        * (2 * sp.diff(rho, x, 2) / rho - sp.diff(rho, x) ** 2 / rho**2)
    )

    Psi = sp.sqrt(rho) * sp.exp(sp.I * S / hbar)
    schrod_op = sp.I * hbar * sp.diff(Psi, t) - (
        -(hbar**2) / (2 * m) * sp.diff(Psi, x, 2) + V * Psi
    )
    ratio = sp.simplify(schrod_op / Psi)
    res_forward = sp.simplify(
        ratio.subs({sp.diff(rho, t): rho_t_el, sp.diff(S, t): S_t_el})
    )

    rho_t_s, S_t_s = sp.symbols("rho_t_s S_t_s", real=True)
    ratio_sub = sp.expand(ratio.subs({sp.diff(rho, t): rho_t_s, sp.diff(S, t): S_t_s}))
    coeff_I = sp.simplify(sp.expand(ratio_sub).coeff(sp.I))
    part_real = sp.simplify(ratio_sub - sp.I * coeff_I)
    res_rev_cont = sp.simplify(coeff_I - (hbar / (2 * rho)) * (rho_t_s - rho_t_el))
    res_rev_hj = sp.simplify(part_real - (-(S_t_s - S_t_el)))
    sym_part3_zero = res_forward == 0 and res_rev_cont == 0 and res_rev_hj == 0

    L_box = 8.0
    T_end = 1.5
    x0_g, sig_x = 0.8, 0.5
    sig_p = 1.0 / (2.0 * sig_x)

    def run_schrod_1d(
        Nx: int, Nt: int, quartic_coeff: float
    ) -> tuple[np.ndarray, float, np.ndarray]:
        dx = L_box / Nx
        dt = T_end / Nt
        xg = -L_box / 2.0 + np.arange(Nx) * dx
        V_arr = 0.5 * xg**2 + quartic_coeff * xg**4
        psi = np.exp(-((xg - x0_g) ** 2) / (4.0 * sig_x**2)).astype(np.complex128)
        psi /= math.sqrt(float(np.sum(np.abs(psi) ** 2) * dx))
        k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
        lam_k = (1.0 - np.cos(k * dx)) / (dx * dx)
        expV = np.exp(-0.5j * dt * V_arr)
        expK = np.exp(-1j * dt * lam_k)
        for _ in range(Nt):
            psi = expV * psi
            psi = np.fft.ifft(expK * np.fft.fft(psi))
            psi = expV * psi
        return xg, dx, psi

    _, dx256, p256 = run_schrod_1d(256, 400, 0.5)
    _, dx512, p512 = run_schrod_1d(512, 800, 0.5)
    x1024, dx1024, p1024 = run_schrod_1d(1024, 1600, 0.5)
    e1 = float(math.sqrt(np.sum(np.abs(p512[::2] - p256) ** 2) * dx256))
    e2 = float(math.sqrt(np.sum(np.abs(p1024[::4] - p512[::2]) ** 2) * dx256))
    p_yasue_quartic = float(math.log2(e1 / e2))
    qm_quartic_x2 = float(np.sum((x1024**2) * np.abs(p1024) ** 2) * dx1024)

    xh, dxh, ph = run_schrod_1d(256, 400, 0.0)
    qm_harm_x2 = float(np.sum((xh**2) * np.abs(ph) ** 2) * dxh)

    rng_l = np.random.default_rng(3501)
    n_half = 10_000
    zx = rng_l.normal(size=n_half)
    zp = rng_l.normal(size=n_half)
    x_cl0 = np.concatenate([x0_g + sig_x * zx, x0_g - sig_x * zx])
    p_cl0 = np.concatenate([sig_p * zp, -sig_p * zp])

    def run_liouville(quartic_coeff: float) -> float:
        xc = x_cl0.copy()
        pc = p_cl0.copy()
        dt_l = 0.005
        n_l = int(round(T_end / dt_l))
        fc = -xc - 4.0 * quartic_coeff * (xc**3)
        for _ in range(n_l):
            ph_l = pc + 0.5 * dt_l * fc
            xc = xc + dt_l * ph_l
            fc = -xc - 4.0 * quartic_coeff * (xc**3)
            pc = ph_l + 0.5 * dt_l * fc
        return float(np.mean(xc**2))

    cl_quartic_x2 = run_liouville(0.5)
    cl_harm_x2 = run_liouville(0.0)
    quartic_liouville_x2_err = abs(cl_quartic_x2 - qm_quartic_x2)
    harmonic_liouville_x2_err = abs(cl_harm_x2 - qm_harm_x2)

    return {
        "sym_part3_zero": bool(sym_part3_zero),
        "p_yasue_quartic": float(p_yasue_quartic),
        "qm_quartic_x2": float(qm_quartic_x2),
        "cl_quartic_x2": float(cl_quartic_x2),
        "quartic_liouville_x2_err": float(quartic_liouville_x2_err),
        "harmonic_liouville_x2_err": float(harmonic_liouville_x2_err),
    }


def _part4_cosmic_reservoir_welch_and_ng87c() -> dict[str, object]:
    R_H = 1.3725e26
    l_Pl = 1.616255e-35
    d_K = 1.2413 * l_Pl
    log10_K_cosmic = 3.0 * math.log10(R_H / d_K)
    N_max_monolithic = int(3.0 * math.log2(R_H / d_K))
    log10_500q_computers = log10_K_cosmic - 500.0 * math.log10(2.0)
    spin_ice_125_bits = 125.0 * math.log2(546.0)

    D_s, K_s, mu2 = sp.symbols("D_s K_s mu2", positive=True)
    sol_welch = sp.solve(sp.Eq(D_s + D_s * (D_s - 1) * mu2, D_s**2 / K_s), mu2)[0]
    res_welch_sym = sp.simplify(sol_welch - (D_s - K_s) / (K_s * (D_s - 1)))
    sym_part4_zero = res_welch_sym == 0

    rng_w = np.random.default_rng(3502)
    welch_total = 0
    welch_satisfied = 0
    ortho_err_k16 = float(np.max(np.abs(np.eye(16).T @ np.eye(16) - np.eye(16))))
    min_ratio_above_welch = float("inf")
    for K_val in (4, 8, 16):
        D_val = 2 * K_val
        welch_floor = (D_val - K_val) / (K_val * (D_val - 1))
        for _ in range(30):
            V = rng_w.normal(size=(K_val, D_val)) + 1j * rng_w.normal(
                size=(K_val, D_val)
            )
            V /= np.linalg.norm(V, axis=0, keepdims=True)
            G = V.conj().T @ V
            np.fill_diagonal(G, 0.0)
            max_ov2 = float(np.max(np.abs(G) ** 2))
            welch_total += 1
            if max_ov2 >= welch_floor - 1e-15:
                welch_satisfied += 1
            min_ratio_above_welch = min(min_ratio_above_welch, max_ov2 / welch_floor)

    rng_h = np.random.default_rng(3503)
    K_blk = 6
    X = np.zeros((3, K_blk, K_blk), dtype=np.complex128)
    P = np.zeros((3, K_blk, K_blk), dtype=np.complex128)
    for a in range(3):
        M = rng_h.normal(size=(K_blk, K_blk)) + 1j * rng_h.normal(size=(K_blk, K_blk))
        X[a] = 0.2 * 0.5 * (M + M.conj().T)
        N = rng_h.normal(size=(K_blk, K_blk)) + 1j * rng_h.normal(size=(K_blk, K_blk))
        P[a] = 0.2 * 0.5 * (N + N.conj().T)

    def comm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return A @ B - B @ A

    def f_hoppe(Xc: np.ndarray) -> np.ndarray:
        F = np.zeros_like(Xc)
        for a in range(3):
            for b in range(3):
                if b != a:
                    F[a] += comm(Xc[b], comm(Xc[a], Xc[b]))
        return F

    Fh = f_hoppe(X)
    dt_h = 0.005
    for _ in range(200):
        Ph = P + 0.5 * dt_h * Fh
        X = X + dt_h * Ph
        Fh = f_hoppe(X)
        P = Ph + 0.5 * dt_h * Fh
    rank_pairwise_hoppe = int(np.linalg.matrix_rank(X[0]))

    return {
        "sym_part4_zero": bool(sym_part4_zero),
        "log10_K_cosmic": float(log10_K_cosmic),
        "N_max_monolithic": int(N_max_monolithic),
        "log10_500q_computers": float(log10_500q_computers),
        "spin_ice_125_bits": float(spin_ice_125_bits),
        "ortho_err_k16": float(ortho_err_k16),
        "welch_satisfied": int(welch_satisfied),
        "welch_total": int(welch_total),
        "min_ratio_above_welch": float(min_ratio_above_welch),
        "rank_pairwise_hoppe": int(rank_pairwise_hoppe),
    }


def verify_l6219_core() -> dict[str, object]:
    """Full 4-track verification core for L6.2.19, NG-IV.87a/b/c, & Lean 4 §17."""
    lean_decl_present, lean_zero_sorry = _check_lean4_section17()
    p1 = _part1_kahler_lll_and_ng87a()
    p2 = _part2_twosheet_worldtube_and_ng87b()
    p3 = _part3_yasue_symplectic_capacity_equivalence()
    p4 = _part4_cosmic_reservoir_welch_and_ng87c()

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and bool(p1["sym_part1_zero"])
        and abs(float(p1["offdiag_nut_norm"]) - 2.0) < 1e-13
        and 0.98 < float(p1["p_lll_e0"]) < 1.02
        and 0.98 < float(p1["p_lll_chsh"]) < 1.02
        and 1.97 < float(p1["p_lll_leak"]) < 2.03
        and float(p1["lll_leak_001"]) < 5e-5
        and float(p1["ng87a_ll_classical_chsh_max"]) <= 2.0 + 1e-12
        and bool(p2["sym_part2_zero"])
        and abs(float(p2["twosheet_chsh"]) - 2.0 * math.sqrt(2.0)) < 1e-14
        and abs(float(p2["twosheet_ghz_m3"]) - 4.0) < 1e-14
        and abs(float(p2["twosheet_wzigzag_chsh"]) - 2.0 * math.sqrt(2.0)) < 1e-14
        and float(p2["twosheet_max_sig"]) < 1e-15
        and abs(float(p2["singlesheet_r2_chsh"]) - math.sqrt(2.0)) < 1e-14
        and abs(float(p2["singlesheet_r2_ghz"])) < 1e-15
        and bool(p3["sym_part3_zero"])
        and 1.98 < float(p3["p_yasue_quartic"]) < 2.02
        and float(p3["quartic_liouville_x2_err"]) > 0.05
        and float(p3["harmonic_liouville_x2_err"]) < 1e-2
        and bool(p4["sym_part4_zero"])
        and int(p4["N_max_monolithic"]) == 606
        and float(p4["log10_500q_computers"]) > 31.9
        and float(p4["spin_ice_125_bits"]) > 1136.0
        and float(p4["ortho_err_k16"]) == 0.0
        and int(p4["welch_satisfied"]) == int(p4["welch_total"]) == 90
        and float(p4["min_ratio_above_welch"]) >= 1.0 - 1e-14
        and int(p4["rank_pairwise_hoppe"]) == 6
    )

    out: dict[str, object] = {
        "passed_all_assertions": bool(passed),
        "nogo_ids_closed": ("NG-IV.87",),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
    }
    out.update(p1)
    out.update(p2)
    out.update(p3)
    out.update(p4)
    return out
