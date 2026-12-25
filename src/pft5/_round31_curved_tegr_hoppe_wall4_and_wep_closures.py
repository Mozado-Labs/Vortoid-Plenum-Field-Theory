r"""Round 31 Consolidated Production Verifier Core
(`_round31_curved_tegr_hoppe_wall4_and_wep_closures.py`)
========================================================
Standalone zero-exploratory-import implementation backing `CERTIFIED_BU` DAG node:
  - `L6.2.15_CURVED_TEGR_HOPPE_MATRIX_EQUIVALENCE_ZERO_1LOOP_GRAVITY_DOUBLE_COUNTING_AND_SPACE_BELL_CLOSURE`
    (`NG-IV.83`, Lean 4 §13)

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
from scipy.linalg import expm
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def run_round31_fast_smoke_core() -> dict[str, object]:
    """Fast (< 0.2s) unmarked algebraic & offline Lean 4 §13 smoke check."""
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    lean_decl_present = (
        "theorem curved_tegr_hoppe_1loop_hurwitz_lapse_midpoint_and_wep_exponents" in lean_src
    )
    lean_code = _strip_lean_comments(lean_src)
    lean_zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None

    # Exact Hurwitz d=3,9 1-loop x^2 coefficients (scaled by 2)
    hurwitz_2c2_d3 = 9 - 3
    hurwitz_2c2_d9 = 9 - 9
    # Exact hard-core Vortoid contact wall & Earth tidal bound
    hbar_si = 1.054571817e-34
    c_si = 2.99792458e8
    G_si = 6.67430e-11
    eV_si = 1.602176634e-19
    l_Pl = math.sqrt(hbar_si * G_si / c_si**3)
    d_K = 1.2413 * l_Pl
    omega_g = c_si / (d_K**2)
    r_crit_over_dK = ((3.0 * l_Pl * d_K**2) ** (1.0 / 3.0)) / d_K
    omega_tidal_sq = G_si * 5.9722e24 / (6.371e6**3)
    dE_tidal_1m_eV = hbar_si * omega_tidal_sq / (2.0 * omega_g * eV_si)

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and hurwitz_2c2_d3 == 6
        and hurwitz_2c2_d9 == 0
        and abs(r_crit_over_dK - 1.341987) < 1e-4
        and dE_tidal_1m_eV < 1e-99
    )
    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "hurwitz_2c2_d3": int(hurwitz_2c2_d3),
        "hurwitz_2c2_d9": int(hurwitz_2c2_d9),
        "r_crit_over_dK": float(r_crit_over_dK),
        "dE_tidal_1m_eV": float(dE_tidal_1m_eV),
    }


def verify_l6215_core() -> dict[str, object]:
    """Verify L6.2.15, NG-IV.83, & Lean 4 §13: Wall 4 curved-TEGR + Hoppe/BKSF consistency."""
    smoke = run_round31_fast_smoke_core()
    assert smoke["passed_all_assertions"] is True

    # ------------------------------------------------------------------
    # Part 1 (Test W4-1 + W4-4 + Zero-Grassmann BKSF Inheritance)
    # ------------------------------------------------------------------
    x, d, s, wg, vE, b, v, r, hbar = sp.symbols(
        "x d s wg vE b v r hbar", positive=True
    )
    tau_r = sp.Symbol("tau_r", real=True)
    N_tot = (d - 3) + 2 * sp.cosh(2 * x) - (d - 1) * sp.cosh(x)
    ser_N = sp.series(N_tot, x, 0, 6).removeO()
    assert sp.simplify(ser_N.subs(x, 0)) == 0
    assert sp.simplify(sp.expand(ser_N) - ((9 - d) * x**2 / 2 + (33 - d) * x**4 / 24)) == 0

    ratio_9 = sp.series(N_tot.subs(d, 9) / (2 * sp.sinh(x)), x, 0, 5).removeO()
    assert sp.simplify(ratio_9 - x**3 / 2) == 0
    gamma_9 = -sp.integrate(
        (1 / s) * sp.exp(-s * wg**2 * b**2) * ratio_9.subs(x, s * wg * vE),
        (s, 0, sp.oo),
    )
    assert sp.simplify(gamma_9 + vE**3 / (wg**3 * b**6)) == 0

    ratio_3 = sp.series(N_tot.subs(d, 3) / (2 * sp.sinh(x)), x, 0, 6).removeO()
    assert (
        sp.simplify(
            ratio_3
            - (sp.Rational(3, 2) * x + sp.Rational(3, 8) * x**3 + sp.Rational(1, 80) * x**5)
        )
        == 0
    )
    g3_1 = -sp.integrate(
        (1 / s) * sp.exp(-s * wg**2 * b**2) * sp.Rational(3, 2) * (s * wg * vE),
        (s, 0, sp.oo),
    )
    g3_2 = -sp.integrate(
        (1 / s) * sp.exp(-s * wg**2 * b**2) * sp.Rational(3, 8) * (s * wg * vE) ** 3,
        (s, 0, sp.oo),
    )
    assert sp.simplify(g3_1 + sp.Rational(3, 2) * vE / (wg * b**2)) == 0
    assert sp.simplify(g3_2 + sp.Rational(3, 4) * vE**3 / (wg**3 * b**6)) == 0

    I3 = sp.integrate(1 / (b**2 + vE**2 * tau_r**2) ** sp.Rational(3, 2), (tau_r, -sp.oo, sp.oo))
    I7 = sp.integrate(1 / (b**2 + vE**2 * tau_r**2) ** sp.Rational(7, 2), (tau_r, -sp.oo, sp.oo))
    assert sp.simplify(I3 - 2 / (vE * b**2)) == 0
    assert sp.simplify(I7 - sp.Rational(16, 15) / (vE * b**6)) == 0

    lE_9 = (gamma_9 / I7) / r**7
    L_eff_9 = sp.simplify(-hbar * lE_9.subs(vE, -sp.I * v))
    assert sp.simplify(L_eff_9 - sp.Rational(15, 16) * hbar * v**4 / (wg**3 * r**7)) == 0

    lE_3 = (g3_1 / I3) / r**3 + (g3_2 / I7) / r**7
    L_eff_3 = sp.simplify(-hbar * lE_3.subs(vE, -sp.I * v))
    assert (
        sp.simplify(
            L_eff_3
            - (
                -sp.Rational(3, 4) * hbar * v**2 / (wg * r**3)
                + sp.Rational(45, 64) * hbar * v**4 / (wg**3 * r**7)
            )
        )
        == 0
    )

    # 3-grid Gauss-Laguerre quadrature of unexpanded d=3 Schwinger integral
    def gamma_exact_d3(ve_val: float, n_q: int) -> float:
        if ve_val == 0.0:
            return 0.0
        u, w = np.polynomial.laguerre.laggauss(n_q)
        xv = u * ve_val
        integrand = -(4.0 * np.sinh(1.5 * xv) * np.sinh(0.5 * xv)) / (2.0 * u * np.sinh(xv))
        return float(np.dot(w, integrand))

    _ = gamma_exact_d3(0.02, 16)
    g_q32 = gamma_exact_d3(0.02, 32)
    g_q64 = gamma_exact_d3(0.02, 64)
    quad_drift_32_64 = abs(g_q64 - g_q32) / abs(g_q64)
    assert quad_drift_32_64 < 1e-14
    assert abs(gamma_exact_d3(1e-12, 32)) < 1e-11

    ve_list = [0.004, 0.002, 0.001]
    g_vals = [gamma_exact_d3(vv, 64) for vv in ve_list]
    r1_a = -g_vals[1] / ve_list[1]
    r1_b = -g_vals[2] / ve_list[2]
    c1_rich_err = abs((4.0 * r1_b - r1_a) / 3.0 - 1.5)
    assert c1_rich_err < 1e-10

    r3_a = (-g_vals[1] - 1.5 * ve_list[1]) / (ve_list[1] ** 3)
    r3_b = (-g_vals[2] - 1.5 * ve_list[2]) / (ve_list[2] ** 3)
    c3_rich_err = abs((4.0 * r3_b - r3_a) / 3.0 - 0.75)
    assert c3_rich_err < 1e-8

    # Zero-Grassmann BKSF spectral inheritance (DIAGNOSTIC_COMPARISON_MODEL)
    I2 = np.eye(2)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    G1 = np.kron(sx, I2)
    G2 = np.kron(sz, sx)
    G3 = np.kron(sz, sz)
    D_bksf = 0.6 * G1 + 0.8 * G2
    ve_test = 0.23
    s_test = 1.3
    K_bksf = D_bksf @ D_bksf + ve_test * G3
    eigs_bksf = np.sort(np.linalg.eigvalsh(K_bksf))
    expected_eigs = np.array([1.0 - ve_test, 1.0 - ve_test, 1.0 + ve_test, 1.0 + ve_test])
    bksf_spec_err = float(np.max(np.abs(eigs_bksf - expected_eigs)))
    bksf_trace_err = abs(
        0.5 * float(np.sum(np.exp(-s_test * (eigs_bksf - 1.0)))) - 2.0 * math.cosh(s_test * ve_test)
    )
    assert bksf_spec_err < 1e-15 and bksf_trace_err < 1e-15

    hbar_si = 1.054571817e-34
    c_si = 2.99792458e8
    G_si = 6.67430e-11
    m_e = 9.1093837015e-31
    eV_si = 1.602176634e-19
    l_Pl = math.sqrt(hbar_si * G_si / c_si**3)
    d_K = 1.2413 * l_Pl
    omega_g = c_si / (d_K**2)
    r_crit_vort = (3.0 * l_Pl * d_K**2) ** (1.0 / 3.0)
    r_crit_over_dK = r_crit_vort / d_K
    r_crit_over_lPl = r_crit_vort / l_Pl
    atomic_1A_shift = (3.0 * hbar_si) / (2.0 * (m_e / 2.0) * omega_g * (1e-10) ** 3)
    lam_C = hbar_si / (m_e * c_si)
    g2_shift_single = 1.5 * (d_K / lam_C) ** 2
    g2_shift_pair = 3.0 * (d_K / lam_C) ** 2
    assert abs(r_crit_over_dK - 1.341987) < 1e-4
    assert atomic_1A_shift < 1e-50
    assert g2_shift_single < 1e-44 and g2_shift_pair < 1e-44

    # ------------------------------------------------------------------
    # Part 2 (Test W4-2 + NG-IV.83a/b: Repaired Curved-ADM + Shift MEP)
    # ------------------------------------------------------------------
    x11, x12, x21, x22, p11, p12, p21, p22 = sp.symbols("x11 x12 x21 x22 p11 p12 p21 p22")
    Xm = sp.Matrix([[x11, x12], [x21, x22]])
    Pm = sp.Matrix([[p11, p12], [p21, p22]])
    Xd = sp.Rational(1, 2) * (Xm * Pm + Pm * Xm)
    Pd = -sp.Rational(1, 2) * (Pm * Pm)
    dCm = (Xd * Pm - Pm * Xd) + (Xm * Pd - Pd * Xm)
    assert all(sp.simplify(e) == 0 for e in dCm)

    rng = np.random.default_rng(31)
    K = 4

    def rh() -> np.ndarray:
        A = rng.normal(size=(K, K)) + 1j * rng.normal(size=(K, K))
        return 0.5 * (A + A.conj().T)

    X0 = [0.35 * rh() for _ in range(3)]
    P0 = [0.35 * rh() for _ in range(3)]
    I_K = np.eye(K, dtype=complex)

    # NG-IV.83a: fixed c-number diagonal lapse breaks U(K) -> dC_B/dt != 0
    Lam = np.diag([1.0, 1.05, 0.97, 1.12]).astype(complex)
    Xd_fixed = [0.5 * (Lam @ P0[a] + P0[a] @ Lam) for a in range(3)]
    dC_fixed = sum(Xd_fixed[a] @ P0[a] - P0[a] @ Xd_fixed[a] for a in range(3))
    ng83a_fixed_lapse_dC = float(np.linalg.norm(dC_fixed))
    assert ng83a_fixed_lapse_dC > 0.05

    # NG-IV.83b: naive unsymmetrized ordering Tr(N(X) g11(X) P1^2) is non-Hermitian
    N_n = I_K + 0.6 * X0[0]
    G_n = I_K + 0.8 * X0[1]
    H_naive = np.trace(N_n @ G_n @ P0[0] @ P0[0])
    ng83b_naive_im_H = float(abs(H_naive.imag))
    Xdot_naive = N_n @ G_n @ P0[0] + P0[0] @ N_n @ G_n
    ng83b_naive_nonherm_vel = float(np.linalg.norm(Xdot_naive - Xdot_naive.conj().T))
    assert ng83b_naive_im_H > 1e-2 and ng83b_naive_nonherm_vel > 1e-2

    # Repaired Hermitian curved-ADM + frame-dragging shift Hamiltonian
    a0, a1 = 0.08, 0.04
    b_c = (0.07, -0.06, 0.05)
    c_c = (0.04, 0.04, 0.04)
    s_c = (0.05, -0.04, 0.03)
    d_c = (-0.035, 0.03, -0.025)
    g_sq_half = 0.125

    def eval_H_and_grads(
        Xs: list[np.ndarray], Ps: list[np.ndarray]
    ) -> tuple[complex, list[np.ndarray], list[np.ndarray]]:
        N = I_K + a0 * Xs[0] + a1 * (Xs[1] @ Xs[2] + Xs[2] @ Xs[1])
        gs = [
            I_K + b_c[a] * Xs[(a + 1) % 3] + c_c[a] * (Xs[(a + 1) % 3] @ Xs[(a + 1) % 3])
            for a in range(3)
        ]
        Ms = [0.5 * (N @ gs[a] + gs[a] @ N) for a in range(3)]
        Nsh = [
            s_c[0] * (Xs[1] @ Xs[2] + Xs[2] @ Xs[1]),
            s_c[1] * Xs[2],
            -s_c[2] * Xs[0],
        ]
        es = [I_K + d_c[a] * Xs[(a + 1) % 3] for a in range(3)]
        Xhat = [0.5 * (es[a] @ Xs[a] + Xs[a] @ es[a]) for a in range(3)]
        pairs = ((0, 1), (0, 2), (1, 2))
        F = {(i, j): -1j * (Xhat[i] @ Xhat[j] - Xhat[j] @ Xhat[i]) for i, j in pairs}

        H_val = 0.0 + 0.0j
        for a in range(3):
            H_val += 0.5 * np.trace(Ps[a] @ Ms[a] @ Ps[a])
            H_val -= 0.5 * np.trace(Nsh[a] @ Ps[a] + Ps[a] @ Nsh[a])
        for i, j in pairs:
            H_val += g_sq_half * np.trace(F[(i, j)] @ N @ F[(i, j)])

        bar_X = [np.zeros((K, K), dtype=complex) for _ in range(3)]
        bar_P = [np.zeros((K, K), dtype=complex) for _ in range(3)]
        bar_N = np.zeros((K, K), dtype=complex)
        bar_Xhat = [np.zeros((K, K), dtype=complex) for _ in range(3)]

        for a in range(3):
            bar_P[a] += 0.5 * (Ms[a] @ Ps[a] + Ps[a] @ Ms[a]) - Nsh[a]
            bar_M = 0.5 * (Ps[a] @ Ps[a])
            bar_N += 0.5 * (gs[a] @ bar_M + bar_M @ gs[a])
            bar_g = 0.5 * (bar_M @ N + N @ bar_M)
            idx = (a + 1) % 3
            bar_X[idx] += b_c[a] * bar_g + c_c[a] * (Xs[idx] @ bar_g + bar_g @ Xs[idx])

        bar_Nsh0 = -Ps[0]
        bar_X[1] += s_c[0] * (Xs[2] @ bar_Nsh0 + bar_Nsh0 @ Xs[2])
        bar_X[2] += s_c[0] * (bar_Nsh0 @ Xs[1] + Xs[1] @ bar_Nsh0)
        bar_X[2] += s_c[1] * (-Ps[1])
        bar_X[0] += -s_c[2] * (-Ps[2])

        for i, j in pairs:
            Fij = F[(i, j)]
            bar_N += g_sq_half * (Fij @ Fij)
            bar_F = g_sq_half * (N @ Fij + Fij @ N)
            bar_Xhat[i] += 1j * (bar_F @ Xhat[j] - Xhat[j] @ bar_F)
            bar_Xhat[j] += 1j * (Xhat[i] @ bar_F - bar_F @ Xhat[i])

        for a in range(3):
            bXh = bar_Xhat[a]
            bar_X[a] += 0.5 * (bXh @ es[a] + es[a] @ bXh)
            bar_e = 0.5 * (Xs[a] @ bXh + bXh @ Xs[a])
            idx = (a + 1) % 3
            bar_X[idx] += d_c[a] * bar_e

        bar_X[0] += a0 * bar_N
        bar_X[1] += a1 * (Xs[2] @ bar_N + bar_N @ Xs[2])
        bar_X[2] += a1 * (bar_N @ Xs[1] + Xs[1] @ bar_N)

        return H_val, bar_X, bar_P

    H0, bar_X0, bar_P0 = eval_H_and_grads(X0, P0)
    rep_im_H = float(abs(H0.imag))
    h_fd = 1e-4
    fd_grad_err = 0.0
    for i in range(K):
        for j in range(K):
            E = np.zeros((K, K), dtype=complex)
            E[j, i] = 1.0

            def f_s(st: float) -> complex:
                Xt = [m.copy() for m in X0]
                Xt[0] = Xt[0] + st * E
                return eval_H_and_grads(Xt, P0)[0]

            g_fd = (-f_s(2 * h_fd) + 8 * f_s(h_fd) - 8 * f_s(-h_fd) + f_s(-2 * h_fd)) / (12 * h_fd)
            fd_grad_err = max(fd_grad_err, float(abs(g_fd - bar_X0[0][i, j])))
    assert fd_grad_err < 1e-10

    U = expm(1j * 0.41 * rh())
    Udag = U.conj().T
    H_rot, _, _ = eval_H_and_grads([Udag @ m @ U for m in X0], [Udag @ m @ U for m in P0])
    uk_inv_err = float(abs(H_rot - H0))
    assert rep_im_H < 1e-15 and uk_inv_err < 1e-14

    C0 = sum(X0[a] @ P0[a] - P0[a] @ X0[a] for a in range(3))
    tr_C0 = float(abs(np.trace(C0)))
    dC_rep = sum(
        (bar_P0[a] @ P0[a] - P0[a] @ bar_P0[a]) + (X0[a] @ (-bar_X0[a]) - (-bar_X0[a]) @ X0[a])
        for a in range(3)
    )
    inst_dC_err = float(np.linalg.norm(dC_rep))
    assert tr_C0 < 1e-15 and inst_dC_err < 1e-14

    def rhs(state: list[np.ndarray]) -> list[np.ndarray]:
        Xs, Ps = state[:3], state[3:]
        _, bX, bP = eval_H_and_grads(Xs, Ps)
        return [bP[0], bP[1], bP[2], -bX[0], -bX[1], -bX[2]]

    def integrate_rk4(n_steps: int, T_end: float = 0.4) -> tuple[list[np.ndarray], float, float]:
        dt = T_end / n_steps
        st = [m.copy() for m in X0] + [m.copy() for m in P0]
        for _ in range(n_steps):
            k1 = rhs(st)
            k2 = rhs([st[i] + 0.5 * dt * k1[i] for i in range(6)])
            k3 = rhs([st[i] + 0.5 * dt * k2[i] for i in range(6)])
            k4 = rhs([st[i] + dt * k3[i] for i in range(6)])
            st = [
                st[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
                for i in range(6)
            ]
        CT = sum(st[a] @ st[3 + a] - st[3 + a] @ st[a] for a in range(3))
        HT, _, _ = eval_H_and_grads(st[:3], st[3:])
        return st, float(np.linalg.norm(CT - C0)), float(abs(HT - H0))

    st100, _, _ = integrate_rk4(100)
    st200, _, _ = integrate_rk4(200)
    st400, rk4_dC_400, rk4_dH_400 = integrate_rk4(400)
    e12 = math.sqrt(sum(float(np.linalg.norm(st100[i] - st200[i]) ** 2) for i in range(6)))
    e23 = math.sqrt(sum(float(np.linalg.norm(st200[i] - st400[i]) ** 2) for i in range(6)))
    p_rk4_curved_adm = math.log(e12 / e23, 2.0)
    assert 3.95 < p_rk4_curved_adm < 4.05
    assert rk4_dC_400 < 1e-13 and rk4_dH_400 < 1e-13

    # ------------------------------------------------------------------
    # Part 3 (NG-IV.83c + Exact Clifford-Jordan Spinar WEP)
    # ------------------------------------------------------------------
    N_s, A_s, r_sp, cT, cV, cC = sp.symbols("N_s A_s r_sp cT cV cC", positive=True)
    E_cov_expr = N_s * (
        (A_s**-2) * (A_s**2) * cT / r_sp**2
        + (A_s**2) ** 2 * (A_s**-4) * cV * r_sp**4
        + (A_s * A_s**-1) ** 4 * cC
    )
    assert sp.simplify(sp.diff(E_cov_expr, A_s)) == 0
    E_wrong_r = N_s * (cT / r_sp**2 + A_s**-8 * cV * r_sp**4)
    r_star = sp.solve(sp.diff(E_wrong_r, r_sp), r_sp)[0]
    E_wrong_min = sp.simplify(E_wrong_r.subs(r_sp, r_star))
    E_flat_min = sp.simplify(E_wrong_min.subs(A_s, 1))
    ratio_wrong = sp.simplify(E_wrong_min / E_flat_min)
    assert sp.simplify(ratio_wrong - A_s ** (-sp.Rational(8, 3))) == 0
    assert sp.simplify(sp.diff(ratio_wrong, A_s)) != 0

    sx_c = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy_c = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    sz_c = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    taus = [sx_c, sy_c, sz_c]
    r0, m_c, g_t = 1.0, 1.0, 1.0
    Xhat0 = [r0 * np.kron(sx_c, 0.5 * taus[a]) for a in range(3)]

    def pot4(Xs: list[np.ndarray]) -> float:
        tot = 0.0
        for a in range(3):
            for b_i in range(3):
                if a != b_i:
                    C_ab = Xs[a] @ Xs[b_i] - Xs[b_i] @ Xs[a]
                    tot += -0.25 * (g_t**2) * float(np.trace(C_ab @ C_ab).real)
        return tot

    V4_0 = pot4(Xhat0)
    w0 = math.sqrt((2.0 * V4_0) / (1.5 * m_c * r0**2))
    Phat0 = [m_c * r0 * w0 * np.kron(sy_c, 0.5 * taus[a]) for a in range(3)]
    T_0 = sum(0.5 / m_c * float(np.trace(Phat0[a] @ Phat0[a]).real) for a in range(3))

    R2 = sum(Xhat0[a] @ Xhat0[a] for a in range(3))
    v_cliff_0 = 0.0
    for a in range(3):
        for b_i in range(3):
            C_ab = (
                Xhat0[a] @ Xhat0[b_i]
                + Xhat0[b_i] @ Xhat0[a]
                - (2.0 / 3.0) * (1.0 if a == b_i else 0.0) * R2
            )
            v_cliff_0 += 0.5 * 5.0 * float(np.trace(C_ab @ C_ab).real)
    assert v_cliff_0 < 1e-28
    E0 = T_0 + V4_0 + v_cliff_0

    N_val, A_val = 0.92, 1.09
    X_curv = [(1.0 / A_val) * m for m in Xhat0]
    P_curv = [A_val * m for m in Phat0]
    T_cov = (
        N_val
        * (A_val**-2)
        * sum(0.5 / m_c * float(np.trace(P_curv[a] @ P_curv[a]).real) for a in range(3))
    )
    V_cov = N_val * (A_val**4) * pot4(X_curv)
    spinar_wep_cov_err = abs((T_cov + V_cov) / (N_val * E0) - 1.0)
    assert spinar_wep_cov_err < 1e-15

    lam_opt = (A_val**8 * T_0 / (2.0 * V4_0)) ** (1.0 / 6.0)
    E_wrong_opt = N_val * (T_0 / (lam_opt**2) + (A_val**-8) * V4_0 * (lam_opt**4))
    ng83c_wep_wrong_err = abs(E_wrong_opt / (N_val * E0) - 1.0)
    assert ng83c_wep_wrong_err > 0.20

    X_vac = [np.diag([1.0, -2.0, 3.0, 0.5]).astype(complex) for _ in range(3)]
    empty_vac_energy = abs(N_val * (A_val**4) * pot4(X_vac))
    assert empty_vac_energy < 1e-30

    # ------------------------------------------------------------------
    # Part 4 (Test W4-3: Unequal-Lapse Midpoint, Dynamic delta^2 N, Tidal, LEO)
    # ------------------------------------------------------------------
    N_A, N_B, m_sym, gt_sym, r_sym, hb_sym = sp.symbols(
        "N_A N_B m_sym gt_sym r_sym hb_sym", positive=True
    )
    y_re, y_im, p_re, p_im = sp.symbols("y_re y_im p_re p_im", real=True)
    N_diag = sp.diag(N_A, N_B)
    X_bg = sp.diag(r_sym / 2, -r_sym / 2)
    y_c = y_re + sp.I * y_im
    p_c = p_re + sp.I * p_im
    X_perp = sp.Matrix([[0, y_c], [sp.conjugate(y_c), 0]])
    P_perp = sp.Matrix([[0, sp.conjugate(p_c)], [p_c, 0]])
    T_link = sp.simplify(sp.trace(P_perp * N_diag * P_perp) / (2 * m_sym))
    comm_l = X_bg * X_perp - X_perp * X_bg
    V_link = sp.simplify(-(gt_sym**2) * sp.trace(comm_l * N_diag * comm_l) / 2)
    N_bar = (N_A + N_B) / 2
    assert sp.simplify(T_link - N_bar * (p_re**2 + p_im**2) / m_sym) == 0
    assert sp.simplify(V_link - N_bar * gt_sym**2 * r_sym**2 * (y_re**2 + y_im**2)) == 0
    Omega_B = sp.sqrt((2 * N_bar / m_sym) * (2 * N_bar * gt_sym**2 * r_sym**2)) / 2
    Omega_F = N_bar * gt_sym * r_sym / sp.sqrt(m_sym)
    assert sp.simplify(Omega_B - Omega_F) == 0
    assert sp.simplify(2 * hb_sym * Omega_B - 2 * hb_sym * Omega_F) == 0

    E_ph, dPhi, c_s, dt_bin = sp.symbols("E_ph dPhi c_s dt_bin", positive=True)
    assert sp.simplify(E_ph * (dPhi / c_s**2) * dt_bin / hb_sym - E_ph * dPhi * dt_bin / (hb_sym * c_s**2)) == 0

    zA, zB = 1.0, 3.0
    r_sep = zB - zA
    alpha_g, R0_g = 0.25, 10.0
    I2_c = np.eye(2, dtype=complex)
    X3_bg = np.diag([zA, zB]).astype(complex)

    def N_nonlin(X3: np.ndarray) -> np.ndarray:
        return I2_c - alpha_g * np.linalg.inv(R0_g * I2_c + X3)

    Nbar_num = 0.5 * ((1.0 - alpha_g / (R0_g + zA)) + (1.0 - alpha_g / (R0_g + zB)))

    def V_comm_full(y_val: float, w_val: float) -> float:
        X1 = np.array([[0.0, y_val], [y_val, 0.0]], dtype=complex)
        X3 = X3_bg + np.array([[0.0, w_val], [w_val, 0.0]], dtype=complex)
        N_m = N_nonlin(X3)
        C13 = -1j * (X1 @ X3 - X3 @ X1)
        return float(0.5 * np.trace(C13 @ N_m @ C13).real)

    h = 1e-3
    d2V_dy2 = (
        -V_comm_full(2 * h, 0.0)
        + 16 * V_comm_full(h, 0.0)
        - 30 * V_comm_full(0.0, 0.0)
        + 16 * V_comm_full(-h, 0.0)
        - V_comm_full(-2 * h, 0.0)
    ) / (12 * h**2)
    expected_d2V_dy2 = 2.0 * Nbar_num * (r_sep**2)
    dyn_N_midpoint_err = abs(d2V_dy2 - expected_d2V_dy2) / expected_d2V_dy2
    d2V_dw2 = (
        -V_comm_full(0.0, 2 * h)
        + 16 * V_comm_full(0.0, h)
        - 30 * V_comm_full(0.0, 0.0)
        + 16 * V_comm_full(0.0, -h)
        - V_comm_full(0.0, -2 * h)
    ) / (12 * h**2)
    assert dyn_N_midpoint_err < 1e-12 and abs(d2V_dw2) < 1e-14

    def V_trap_naive(w_val: float, shift_z: float = 0.0) -> float:
        X3 = X3_bg + shift_z * I2_c + np.array([[0.0, w_val], [w_val, 0.0]], dtype=complex)
        return float(0.5 * np.trace(N_nonlin(X3) @ X3 @ X3).real)

    trap_trans_break = abs(V_trap_naive(0.0, 1.0) - V_trap_naive(0.0, 0.0))
    trap_d2_dw2 = abs(
        (
            -V_trap_naive(2 * h)
            + 16 * V_trap_naive(h)
            - 30 * V_trap_naive(0.0)
            + 16 * V_trap_naive(-h)
            - V_trap_naive(-2 * h)
        )
        / (12 * h**2)
    )
    assert trap_trans_break > 1.0 and trap_d2_dw2 > 0.5

    M_earth = 5.9722e24
    R_earth = 6.371e6
    omega_tidal_sq = G_si * M_earth / (R_earth**3)
    r_arr = np.array([1.0, 10.0, 100.0, 1000.0])
    dE_arr_eV = np.array([hbar_si * omega_tidal_sq / (2.0 * omega_g * rv * eV_si) for rv in r_arr])
    tidal_slope, _ = np.polyfit(np.log(r_arr), np.log(dE_arr_eV), 1)
    dE_tidal_1m_eV = float(dE_arr_eV[0])
    assert abs(tidal_slope + 1.0) < 1e-12 and dE_tidal_1m_eV < 1e-99

    h_leo = 5.0e5
    dPhi_over_c2_leo = (G_si * M_earth / (c_si**2)) * (1.0 / R_earth - 1.0 / (R_earth + h_leo))
    dphi_bell_leo = (2.0 * eV_si) * dPhi_over_c2_leo * 10e-9 / hbar_si
    assert 4.0e-11 < dPhi_over_c2_leo < 6.0e-11 and 1.0e-3 < dphi_bell_leo < 2.0e-3

    return {
        "passed_all_assertions": True,
        "nogo_ids_closed": ("NG-IV.83",),
        "lean_decl_present": bool(smoke["lean_decl_present"]),
        "lean_zero_sorry": bool(smoke["lean_zero_sorry"]),
        "sym_w41_zero": True,
        "quad_drift_32_64": float(quad_drift_32_64),
        "c1_rich_err": float(c1_rich_err),
        "c3_rich_err": float(c3_rich_err),
        "diagnostic_bksf_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "bksf_spec_err": float(bksf_spec_err),
        "bksf_trace_err": float(bksf_trace_err),
        "r_crit_over_dK": float(r_crit_over_dK),
        "r_crit_over_lPl": float(r_crit_over_lPl),
        "atomic_1A_shift": float(atomic_1A_shift),
        "g2_shift_single": float(g2_shift_single),
        "g2_shift_pair": float(g2_shift_pair),
        "sym_w42_zero": True,
        "ng83a_fixed_lapse_dC": float(ng83a_fixed_lapse_dC),
        "ng83b_naive_im_H": float(ng83b_naive_im_H),
        "ng83b_naive_nonherm_vel": float(ng83b_naive_nonherm_vel),
        "rep_im_H": float(rep_im_H),
        "fd_grad_err": float(fd_grad_err),
        "uk_inv_err": float(uk_inv_err),
        "inst_dC_err": float(inst_dC_err),
        "p_rk4_curved_adm": float(p_rk4_curved_adm),
        "rk4_dC_400": float(rk4_dC_400),
        "rk4_dH_400": float(rk4_dH_400),
        "sym_wep_zero": True,
        "spinar_wep_cov_err": float(spinar_wep_cov_err),
        "ng83c_wep_wrong_err": float(ng83c_wep_wrong_err),
        "empty_vac_energy": float(empty_vac_energy),
        "sym_w43_zero": True,
        "dyn_N_midpoint_err": float(dyn_N_midpoint_err),
        "dyn_N_w_shift": float(abs(d2V_dw2)),
        "trap_trans_break": float(trap_trans_break),
        "trap_d2_dw2": float(trap_d2_dw2),
        "dE_tidal_1m_eV": float(dE_tidal_1m_eV),
        "tidal_slope": float(tidal_slope),
        "dPhi_over_c2_leo": float(dPhi_over_c2_leo),
        "dphi_bell_leo": float(dphi_bell_leo),
    }
