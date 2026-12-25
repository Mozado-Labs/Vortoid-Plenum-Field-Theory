r"""Round 32 Consolidated Production Verifier Core
(`_round32_large_k_hoppe_tegr_and_dewitt_closures.py`)
======================================================
Standalone zero-exploratory-import implementation backing `CERTIFIED_BU` DAG node:
  - `L6.2.16_LARGE_K_HOPPE_CRYSTAL_TEGR_ELASTICITY_SAKHAROV_LINK_TRACE_AND_DEWITT_CURVATURE_ORDERING_CLOSURE`
    (`NG-IV.84`, Lean 4 §14)

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
from scipy.linalg import eigh_tridiagonal, expm
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def run_round32_fast_smoke_core() -> dict[str, object]:
    """Fast (< 0.2s) unmarked algebraic & offline Lean 4 §14 smoke check."""
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    lean_decl_present = (
        "theorem large_k_hoppe_tegr_selection_sakharov_a1_and_dewitt_exponents" in lean_src
    )
    lean_code = _strip_lean_comments(lean_src)
    lean_zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None

    # Exact Sakharov 12*c_ind values: n0 + 2*nHalf - 4*n1
    sakharov_link_pair = 0 + 2 * 2 - 4 * 2
    sakharov_6field = 4 + 2 * 2 - 4 * 1
    port_ratio_12413 = (1.2413**2) / math.pi

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and sakharov_link_pair == -4
        and sakharov_6field == 4
        and abs(port_ratio_12413 - 0.490460) < 1e-4
    )
    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "sakharov_link_pair": int(sakharov_link_pair),
        "sakharov_6field": int(sakharov_6field),
        "port_ratio_12413": float(port_ratio_12413),
    }


def verify_l6216_core() -> dict[str, object]:
    """Verify L6.2.16, NG-IV.84, & Lean 4 §14: large-K Hoppe->TEGR elasticity & DeWitt ordering."""
    smoke = run_round32_fast_smoke_core()
    assert smoke["passed_all_assertions"] is True

    # ------------------------------------------------------------------
    # Part 1 (NG-IV.84a/b: Diagonal Flat-Valley, BCC Cauchy Wall, & a_1 Deficit)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(32)
    X_diag = [np.diag(rng.normal(size=8)).astype(complex) for _ in range(3)]
    diag_comm_norm = float(
        sum(
            np.linalg.norm(X_diag[a] @ X_diag[b] - X_diag[b] @ X_diag[a])
            for a in range(3)
            for b in range(a + 1, 3)
        )
    )
    assert diag_comm_norm == 0.0

    kap1, kap2, k3 = sp.symbols("kap1 kap2 k3", positive=True)
    h = [sp.Symbol(f"h_{a}_{b}", real=True) for a in range(3) for b in range(3)]

    def H(a: int, b: int) -> sp.Symbol:
        return h[3 * a + b]

    nn = [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]
    nnn = [(2, 0, 0), (0, 2, 0), (0, 0, 2)]
    E_spring = sp.Integer(0)
    for dvec in nn:
        elong = sum(dvec[a] * dvec[b] * H(a, b) for a in range(3) for b in range(3))
        E_spring += sp.Rational(1, 2) * kap1 * elong**2
    for dvec in nnn:
        elong = sum(dvec[a] * dvec[b] * H(a, b) for a in range(3) for b in range(3))
        E_spring += sp.Rational(1, 2) * kap2 * elong**2

    C11 = sp.diff(E_spring, H(0, 0), 2)
    C12 = sp.diff(sp.diff(E_spring, H(0, 0)), H(1, 1))
    C44 = sp.diff(E_spring, H(0, 1), 2)
    assert sp.simplify(C11 - (4 * kap1 + 16 * kap2)) == 0
    assert sp.simplify(C12 - 4 * kap1) == 0
    assert sp.simplify(C44 - 4 * kap1) == 0
    assert sp.simplify(C12 - C44) == 0

    M_spring = np.array(sp.hessian(E_spring, h).subs({kap1: 1.0, kap2: 0.5}), dtype=float)
    spring_n_neg = int(np.sum(np.linalg.eigvalsh(M_spring) < -1e-12))
    assert spring_n_neg == 0

    kv0 = [sp.Integer(0), sp.Integer(0), k3]
    T0 = {(l, m, n): kv0[m] * H(l, n) - kv0[n] * H(l, m) for l in range(3) for m in range(3) for n in range(3)}
    I1_0 = sum(T0[(l, m, n)] ** 2 for l in range(3) for m in range(3) for n in range(3))
    I2_0 = sum(T0[(l, m, n)] * T0[(m, l, n)] for l in range(3) for m in range(3) for n in range(3))
    v_0 = [sum(T0[(m, m, n)] for m in range(3)) for n in range(3)]
    I3_0 = sum(vn**2 for vn in v_0)
    M_tegr0 = sp.hessian(sp.expand(I1_0 + 2 * I2_0 - 4 * I3_0), h)
    assert M_tegr0.eigenvals() == {-8 * k3**2: 1, 8 * k3**2: 2, 0: 6}

    R_s = sp.Symbol("R_s", positive=True)
    a1_scalar = sp.Rational(1, 6) * R_s
    a1_majorana = -(4 * (sp.Rational(1, 6) * R_s - sp.Rational(1, 4) * R_s))
    a1_vector = (4 * sp.Rational(1, 6) * R_s - R_s) - 2 * sp.Rational(1, 6) * R_s
    a1_n1_link_pair = sp.simplify(2 * a1_vector + 2 * a1_majorana)
    a1_vpft_6field_2m = sp.simplify(4 * a1_scalar + 2 * a1_majorana + 1 * a1_vector)
    a1_vpft_6field_4m = sp.simplify(4 * a1_scalar + 4 * a1_majorana + 1 * a1_vector)
    assert sp.simplify(a1_n1_link_pair + sp.Rational(2, 3) * R_s) == 0
    assert sp.simplify(a1_vpft_6field_2m - sp.Rational(2, 3) * R_s) == 0
    assert sp.simplify(a1_vpft_6field_4m - sp.Rational(4, 3) * R_s) == 0

    # ------------------------------------------------------------------
    # Part 2 (Wall-4 Elasticity Bridge, Coupling Lock, & 3-Grid Coframe)
    # ------------------------------------------------------------------
    c1, c2, c3, k1_s, k2_s, k3_s = sp.symbols("c1 c2 c3 k1_s k2_s k3_s", real=True)
    kv = [k1_s, k2_s, k3_s]
    T = {(l, m, n): kv[m] * H(l, n) - kv[n] * H(l, m) for l in range(3) for m in range(3) for n in range(3)}
    I1 = sum(T[(l, m, n)] ** 2 for l in range(3) for m in range(3) for n in range(3))
    I2 = sum(T[(l, m, n)] * T[(m, l, n)] for l in range(3) for m in range(3) for n in range(3))
    v_v = [sum(T[(m, m, n)] for m in range(3)) for n in range(3)]
    I3 = sum(vn**2 for vn in v_v)
    M_3d = sp.hessian(sp.expand(c1 * I1 + c2 * I2 + c3 * I3), h)

    rot_eqs = []
    for p in range(3):
        for q in range(p + 1, 3):
            avec = sp.zeros(9, 1)
            avec[3 * p + q] = 1
            avec[3 * q + p] = -1
            for entry in M_3d * avec:
                if entry != 0:
                    rot_eqs.append(entry)
    sol = sp.solve(rot_eqs, [c2, c3])
    assert sp.simplify(sol[c2] / c1 - 2) == 0 and sp.simplify(sol[c3] / c1 + 4) == 0
    rank_passive = int(M_3d.subs({c1: 2, c2: -1, c3: -4, k1_s: 1, k2_s: 2, k3_s: 3}).rank())
    rank_tegr = int(M_3d.subs({c1: 1, c2: 2, c3: -4, k1_s: 1, k2_s: 2, k3_s: 3}).rank())
    assert rank_passive == 6 and rank_tegr == 3

    dPsi, dN, phi_var = sp.symbols("dPsi dN phi_var", real=True)
    L_weak = dPsi**2 + 2 * dN * dPsi - 2 * phi_var * dN
    assert sp.simplify(L_weak - ((dPsi + dN) ** 2 - dN**2 - 2 * phi_var * dN)) == 0
    sol_w = sp.solve([sp.diff(L_weak, dN), sp.diff(L_weak, dPsi)], [dPsi, dN])
    assert sol_w[dPsi] == phi_var and sol_w[dN] == -phi_var

    hbar_s, c_s, G_s, dK_s = sp.symbols("hbar c G d_K", positive=True)
    l_Pl_s = sp.sqrt(hbar_s * G_s / c_s**3)
    M_Pl_s = sp.sqrt(hbar_s * c_s / G_s)
    omega_g_s = c_s / dK_s**2
    g_tilde_s = sp.sqrt(M_Pl_s) * omega_g_s
    kappa_G_s = 8 * sp.pi * G_s / c_s**4
    assert sp.simplify(kappa_G_s - 8 * sp.pi * hbar_s * c_s / (g_tilde_s**4 * dK_s**8)) == 0

    K_port_s = 4 * dK_s * (c_s**4 / (4 * sp.pi * G_s))
    E_link_dK_s = hbar_s * omega_g_s * dK_s
    assert sp.simplify(K_port_s / E_link_dK_s - (dK_s / l_Pl_s) ** 2 / sp.pi) == 0
    port_ratio_12413 = (1.2413**2) / math.pi
    dK_unit_ratio = math.sqrt(math.pi)

    def build_H16_tegr(qvec: np.ndarray) -> np.ndarray:
        Hmat = np.zeros((16, 16), dtype=float)
        T_basis = np.zeros((16, 4, 4, 4), dtype=float)
        v_basis = np.zeros((16, 4), dtype=float)
        for a in range(4):
            for b in range(4):
                idx = 4 * a + b
                for m in range(4):
                    T_basis[idx, a, m, b] += qvec[m]
                    T_basis[idx, a, b, m] -= qvec[m]
                for n in range(4):
                    v_basis[idx, n] = sum(T_basis[idx, m, m, n] for m in range(4))
        for i in range(16):
            for j in range(16):
                t1 = float(np.sum(T_basis[i] * T_basis[j]))
                t2 = float(np.sum(T_basis[i] * np.swapaxes(T_basis[j], 0, 1)))
                t3 = float(np.dot(v_basis[i], v_basis[j]))
                Hmat[i, j] = 0.125 * t1 + 0.25 * t2 - 0.5 * t3
        return Hmat

    k_phys = np.array([0.7, 1.1, 1.3, 0.5], dtype=float)
    H_cont = build_H16_tegr(k_phys)
    ev_cont = np.sort(np.linalg.eigvalsh(H_cont))
    k2 = float(np.dot(k_phys, k_phys))
    assert abs(ev_cont[0] + k2) < 1e-13
    assert np.max(np.abs(ev_cont[1:11])) < 1e-13
    assert np.max(np.abs(ev_cont[11:] - 0.5 * k2)) < 1e-13

    errs_h = []
    for N_g in (8, 16, 32):
        h_g = 1.0 / N_g
        q_hat = (2.0 / h_g) * np.sin(0.5 * k_phys * h_g)
        H_disc = build_H16_tegr(q_hat)
        ev_d = np.sort(np.linalg.eigvalsh(H_disc))
        qh2 = float(np.dot(q_hat, q_hat))
        assert int(np.sum(ev_d < -1e-10)) == 1
        assert np.max(np.abs(ev_d[1:11])) < 1e-13
        assert np.max(np.abs(ev_d[11:] - 0.5 * qh2)) < 1e-13
        errs_h.append(float(np.linalg.norm(H_disc - H_cont) / np.linalg.norm(H_cont)))
    coframe_p_order = math.log(errs_h[1] / errs_h[2], 2.0)
    assert 1.98 < coframe_p_order < 2.02 and errs_h[2] < 1e-3

    # ------------------------------------------------------------------
    # Part 3 (Planck-Curvature DeWitt Ordering vs. NG-IV.84c Jordan Defect)
    # ------------------------------------------------------------------
    q_s = sp.Symbol("q_s", real=True)
    f_fn = sp.Function("f")(q_s)
    psi_fn = sp.Function("psi")(q_s)
    fp_s = sp.diff(f_fn, q_s)
    g14_s = sp.sqrt(fp_s)
    psi_flat_s = g14_s * psi_fn

    op_true = -(1 / fp_s) * sp.diff((1 / fp_s) * sp.diff(psi_fn, q_s), q_s)
    op_dw = -(1 / g14_s) * (1 / g14_s) * sp.diff((fp_s * (1 / fp_s**2)) * sp.diff(psi_flat_s / g14_s, q_s), q_s)
    op_jordan = -(1 / g14_s) * sp.diff((1 / fp_s**2) * sp.diff(psi_flat_s, q_s), q_s)
    assert sp.simplify(op_dw - op_true) == 0
    defect_jordan = sp.simplify(op_jordan - op_true)
    expected_defect = (5 * sp.diff(f_fn, q_s, 2) ** 2 - 2 * fp_s * sp.diff(f_fn, q_s, 3)) * psi_fn / (4 * fp_s**4)
    assert sp.simplify(defect_jordan - expected_defect) == 0
    kap_s = sp.Symbol("kap_s", positive=True)
    defect_exp = sp.simplify(expected_defect.subs(f_fn, sp.exp(kap_s * q_s)).doit() / psi_fn)
    assert sp.simplify(defect_exp - sp.Rational(3, 4) * sp.exp(-2 * kap_s * q_s)) == 0

    def solve_uniform_x(N_x: int) -> float:
        hx = 1.0 / N_x
        x_mid = (np.arange(N_x) + 0.5) * hx
        a_mid = 0.5 * (1.0 + 0.3 * np.sin(math.pi * x_mid))
        diag = (a_mid[:-1] + a_mid[1:]) / (hx**2)
        off = -a_mid[1:-1] / (hx**2)
        evals = eigh_tridiagonal(diag, off, eigvals_only=True, select="i", select_range=(0, 0))
        return float(evals[0])

    E0_ref = (4.0 * solve_uniform_x(1024) - solve_uniform_x(512)) / 3.0
    kap = 1.5
    ek = math.exp(kap)

    def f_map(qv: np.ndarray) -> np.ndarray:
        return (np.exp(kap * qv) - 1.0) / (ek - 1.0)

    def fp_map(qv: np.ndarray) -> np.ndarray:
        return kap * np.exp(kap * qv) / (ek - 1.0)

    def solve_warped_q(N_q: int, dewitt: bool) -> float:
        hq = 1.0 / N_q
        q_int = np.arange(1, N_q) * hq
        q_mid = (np.arange(N_q) + 0.5) * hq
        N_mid = 1.0 + 0.3 * np.sin(math.pi * f_map(q_mid))
        fp_mid = fp_map(q_mid)
        if dewitt:
            w_mid = 0.5 * N_mid / fp_mid
            g_inv = 1.0 / np.sqrt(fp_map(q_int))
            diag = (g_inv**2) * (w_mid[:-1] + w_mid[1:]) / (hq**2)
            off = -(g_inv[:-1] * g_inv[1:]) * w_mid[1:-1] / (hq**2)
        else:
            w_mid = 0.5 * N_mid / (fp_mid**2)
            diag = (w_mid[:-1] + w_mid[1:]) / (hq**2)
            off = -w_mid[1:-1] / (hq**2)
        evals = eigh_tridiagonal(diag, off, eigvals_only=True, select="i", select_range=(0, 0))
        return float(evals[0])

    dw_errs, jor_errs, dw_vals = [], [], []
    for N_q in (64, 128, 256):
        e_dw = solve_warped_q(N_q, dewitt=True)
        e_jor = solve_warped_q(N_q, dewitt=False)
        dw_vals.append(e_dw)
        dw_errs.append(abs(e_dw - E0_ref))
        jor_errs.append(abs(e_jor - E0_ref))

    dw_p_order = math.log(dw_errs[1] / dw_errs[2], 2.0)
    dw_rich_err = abs((4.0 * dw_vals[2] - dw_vals[1]) / 3.0 - E0_ref)
    assert 1.97 < dw_p_order < 2.03 and dw_rich_err < 1e-6 and jor_errs[2] > 0.15

    # ------------------------------------------------------------------
    # Part 4 (Strong-Curvature U(K)-Covariant DeWitt Matrix Hamiltonian)
    # ------------------------------------------------------------------
    rng4 = np.random.default_rng(320)
    K = 4

    def rh() -> np.ndarray:
        A = rng4.normal(size=(K, K)) + 1j * rng4.normal(size=(K, K))
        return 0.5 * (A + A.conj().T)

    X0 = [0.30 * rh() for _ in range(3)]
    P0 = [0.30 * rh() for _ in range(3)]
    I_K = np.eye(K, dtype=complex)

    eta1, eta2 = 0.22, 0.14
    a0, a1 = 0.12, 0.06
    b_c = (0.09, -0.08, 0.07)
    c_c = (0.06, 0.06, 0.06)
    s_c = (0.06, -0.05, 0.04)
    d_c = (-0.045, 0.04, -0.035)
    g_sq_half = 0.125
    xi_dw = 1.0 / 16.0
    r1_c, r2_c = 0.18, -0.11

    def eval_H_dw_and_grads(
        Xs: list[np.ndarray], Ps: list[np.ndarray]
    ) -> tuple[complex, list[np.ndarray], list[np.ndarray]]:
        Gam = I_K + eta1 * Xs[0] + eta2 * (Xs[0] @ Xs[0])
        Ginv = np.linalg.inv(Gam)
        N = I_K + a0 * Xs[0] + a1 * (Xs[1] @ Xs[2] + Xs[2] @ Xs[1])
        gs = [
            I_K + b_c[a] * Xs[(a + 1) % 3] + c_c[a] * (Xs[(a + 1) % 3] @ Xs[(a + 1) % 3])
            for a in range(3)
        ]
        Ms = [0.5 * (N @ gs[a] + gs[a] @ N) for a in range(3)]
        Ws = [Gam @ Ms[a] @ Gam for a in range(3)]
        Ls = [Ps[a] @ Ginv for a in range(3)]
        Lds = [Ginv @ Ps[a] for a in range(3)]
        Nsh = [
            s_c[0] * (Xs[1] @ Xs[2] + Xs[2] @ Xs[1]),
            s_c[1] * Xs[2],
            -s_c[2] * Xs[0],
        ]
        es = [I_K + d_c[a] * Xs[(a + 1) % 3] for a in range(3)]
        Xhat = [0.5 * (es[a] @ Xs[a] + Xs[a] @ es[a]) for a in range(3)]
        pairs = ((0, 1), (0, 2), (1, 2))
        F = {(i, j): -1j * (Xhat[i] @ Xhat[j] - Xhat[j] @ Xhat[i]) for i, j in pairs}
        R3 = r1_c * (Xs[1] @ Xs[1]) + r2_c * Xs[2]

        H_val = 0.0 + 0.0j
        for a in range(3):
            H_val += 0.5 * np.trace(Lds[a] @ Ws[a] @ Ls[a])
            H_val -= 0.5 * np.trace(Nsh[a] @ Ps[a] + Ps[a] @ Nsh[a])
        for i, j in pairs:
            H_val += g_sq_half * np.trace(F[(i, j)] @ N @ F[(i, j)])
        H_val += xi_dw * np.trace(N @ R3)

        bar_X = [np.zeros((K, K), dtype=complex) for _ in range(3)]
        bar_P = [np.zeros((K, K), dtype=complex) for _ in range(3)]
        bar_N = np.zeros((K, K), dtype=complex)
        bar_Gam = np.zeros((K, K), dtype=complex)
        bar_Ginv = np.zeros((K, K), dtype=complex)
        bar_Xhat = [np.zeros((K, K), dtype=complex) for _ in range(3)]

        for a in range(3):
            bar_W = 0.5 * (Ls[a] @ Lds[a])
            bar_L = 0.5 * (Lds[a] @ Ws[a])
            bar_Ld = 0.5 * (Ws[a] @ Ls[a])

            bar_P[a] += Ginv @ bar_L + bar_Ld @ Ginv - Nsh[a]
            bar_Ginv += bar_L @ Ps[a] + Ps[a] @ bar_Ld

            bar_Gam += Ms[a] @ Gam @ bar_W + bar_W @ Gam @ Ms[a]
            bar_M = Gam @ bar_W @ Gam
            bar_N += 0.5 * (gs[a] @ bar_M + bar_M @ gs[a])
            bar_g = 0.5 * (bar_M @ N + N @ bar_M)
            idx = (a + 1) % 3
            bar_X[idx] += b_c[a] * bar_g + c_c[a] * (Xs[idx] @ bar_g + bar_g @ Xs[idx])

        bar_Gam -= Ginv @ bar_Ginv @ Ginv
        bar_X[0] += eta1 * bar_Gam + eta2 * (Xs[0] @ bar_Gam + bar_Gam @ Xs[0])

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

        bar_N += xi_dw * R3
        bar_R3 = xi_dw * N
        bar_X[1] += r1_c * (Xs[1] @ bar_R3 + bar_R3 @ Xs[1])
        bar_X[2] += r2_c * bar_R3

        bar_X[0] += a0 * bar_N
        bar_X[1] += a1 * (Xs[2] @ bar_N + bar_N @ Xs[2])
        bar_X[2] += a1 * (bar_N @ Xs[1] + Xs[1] @ bar_N)

        return H_val, bar_X, bar_P

    H0, bar_X0, bar_P0 = eval_H_dw_and_grads(X0, P0)
    dw_im_H = float(abs(H0.imag))
    assert dw_im_H < 1e-15

    h_fd = 1e-4
    fd_grad_err = 0.0
    for i in range(K):
        for j in range(K):
            E = np.zeros((K, K), dtype=complex)
            E[j, i] = 1.0

            def f_s(st: float) -> complex:
                Xt = [m.copy() for m in X0]
                Xt[0] = Xt[0] + st * E
                return eval_H_dw_and_grads(Xt, P0)[0]

            g_fd = (-f_s(2 * h_fd) + 8 * f_s(h_fd) - 8 * f_s(-h_fd) + f_s(-2 * h_fd)) / (12 * h_fd)
            fd_grad_err = max(fd_grad_err, float(abs(g_fd - bar_X0[0][i, j])))
    assert fd_grad_err < 1e-10

    U = expm(1j * 0.53 * rh())
    Udag = U.conj().T
    H_u, _, _ = eval_H_dw_and_grads([Udag @ m @ U for m in X0], [Udag @ m @ U for m in P0])
    uk_inv_err = float(abs(H_u - H0))
    perm = np.array([2, 0, 3, 1])
    P_perm = np.eye(K, dtype=complex)[perm]
    H_p, _, _ = eval_H_dw_and_grads([P_perm.T @ m @ P_perm for m in X0], [P_perm.T @ m @ P_perm for m in P0])
    perm_inv_err = float(abs(H_p - H0))
    assert uk_inv_err < 1e-14 and perm_inv_err < 1e-15

    C0 = sum(X0[a] @ P0[a] - P0[a] @ X0[a] for a in range(3))
    dC_inst = sum(
        (bar_P0[a] @ P0[a] - P0[a] @ bar_P0[a]) + (X0[a] @ (-bar_X0[a]) - (-bar_X0[a]) @ X0[a])
        for a in range(3)
    )
    inst_dC_err = float(np.linalg.norm(dC_inst))
    assert abs(np.trace(C0)) < 1e-15 and inst_dC_err < 1e-14

    def rhs(state: list[np.ndarray]) -> list[np.ndarray]:
        Xs, Ps = state[:3], state[3:]
        _, bX, bP = eval_H_dw_and_grads(Xs, Ps)
        return [bP[0], bP[1], bP[2], -bX[0], -bX[1], -bX[2]]

    def integrate_rk4(n_steps: int, T_end: float = 0.3) -> tuple[list[np.ndarray], float, float]:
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
        HT, _, _ = eval_H_dw_and_grads(st[:3], st[3:])
        return st, float(np.linalg.norm(CT - C0)), float(abs(HT - H0))

    st100, _, _ = integrate_rk4(100)
    st200, _, _ = integrate_rk4(200)
    st400, rk4_dC_400, rk4_dH_400 = integrate_rk4(400)
    e12 = math.sqrt(sum(float(np.linalg.norm(st100[i] - st200[i]) ** 2) for i in range(6)))
    e23 = math.sqrt(sum(float(np.linalg.norm(st200[i] - st400[i]) ** 2) for i in range(6)))
    p_rk4_dw = math.log(e12 / e23, 2.0)
    assert 3.95 < p_rk4_dw < 4.05 and rk4_dC_400 < 1e-13 and rk4_dH_400 < 1e-13

    return {
        "passed_all_assertions": True,
        "nogo_ids_closed": ("NG-IV.84",),
        "lean_decl_present": bool(smoke["lean_decl_present"]),
        "lean_zero_sorry": bool(smoke["lean_zero_sorry"]),
        "diag_comm_norm": float(diag_comm_norm),
        "sym_cauchy_and_inertia_zero": True,
        "spring_n_neg": int(spring_n_neg),
        "tegr_3d_n_neg": 1,
        "a1_link_pair_coeff": float(a1_n1_link_pair / R_s),
        "a1_6field_2m_coeff": float(a1_vpft_6field_2m / R_s),
        "a1_6field_4m_coeff": float(a1_vpft_6field_4m / R_s),
        "sym_tegr_bridge_zero": True,
        "rank_passive": int(rank_passive),
        "rank_tegr": int(rank_tegr),
        "port_ratio_12413": float(port_ratio_12413),
        "dK_unit_ratio": float(dK_unit_ratio),
        "coframe_p_order": float(coframe_p_order),
        "coframe_err_32": float(errs_h[2]),
        "sym_dewitt_zero": True,
        "E0_ref": float(E0_ref),
        "dw_p_order": float(dw_p_order),
        "dw_err_256": float(dw_errs[2]),
        "dw_rich_err": float(dw_rich_err),
        "ng84c_jordan_bias_256": float(jor_errs[2]),
        "dw_im_H": float(dw_im_H),
        "fd_grad_err": float(fd_grad_err),
        "uk_inv_err": float(uk_inv_err),
        "perm_inv_err": float(perm_inv_err),
        "inst_dC_err": float(inst_dC_err),
        "p_rk4_dw": float(p_rk4_dw),
        "rk4_dC_400": float(rk4_dC_400),
        "rk4_dH_400": float(rk4_dH_400),
    }
