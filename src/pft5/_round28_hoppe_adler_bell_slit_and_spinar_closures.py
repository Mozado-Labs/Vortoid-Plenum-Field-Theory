r"""Round 28 Internal Engine: Hoppe-Adler Matrix Fluid, L7.1.4 Supertrace & Cartan Zero Modes,
Majorana 76Ge X-Ray Bound, Spinar Condensation, Bell-Bohm-Sudbery Markovian Dilation,
Renou Polycrystalline Grains, Double-Slit G1-G8 / 90-deg TM Global Streamlines, & Wave 5 Bridge Audit
(`_round28_hoppe_adler_bell_slit_and_spinar_closures.py`)
====================================================================================================
Pure-theory bottom-up closure engine backing `L6.2.11` (`NG-IV.74`..`NG-IV.75`) and `L6.2.12`
(`NG-IV.76`..`NG-IV.77`). Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, expm
from scipy.optimize import linprog

I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)


# =============================================================================
# SHARED MATRIX & LINEAR-ALGEBRA HELPERS
# =============================================================================
def _su_basis(K: int) -> List[np.ndarray]:
    basis: List[np.ndarray] = []
    for i in range(K):
        M = np.zeros((K, K), dtype=np.complex128)
        M[i, i] = 1.0
        basis.append(M)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(K):
        for j in range(i + 1, K):
            Mr = np.zeros((K, K), dtype=np.complex128)
            Mr[i, j] = Mr[j, i] = inv_s2
            basis.append(Mr)
            Mi = np.zeros((K, K), dtype=np.complex128)
            Mi[i, j] = -1j * inv_s2
            Mi[j, i] = 1j * inv_s2
            basis.append(Mi)
    return basis


def _kron_list(ops: List[np.ndarray]) -> np.ndarray:
    res = ops[0]
    for op in ops[1:]:
        res = np.kron(res, op)
    return res


def _build_adjoint_weyl_operator(Xs: List[np.ndarray], basis: List[np.ndarray]) -> np.ndarray:
    sigmas = [SX, SY, SZ]
    nb = len(basis)
    D_total = np.zeros((2 * nb, 2 * nb), dtype=np.complex128)
    for a in range(3):
        ad_mat = np.zeros((nb, nb), dtype=np.complex128)
        Xa = Xs[a]
        for j, Bj in enumerate(basis):
            comm_val = Xa @ Bj - Bj @ Xa
            for i, Bi in enumerate(basis):
                ad_mat[i, j] = np.trace(Bi.conj().T @ comm_val)
        D_total += np.kron(sigmas[a], ad_mat)
    return D_total


def _hoppe_accel(Xs: List[np.ndarray], g: float, m: float, mu_H: float) -> List[np.ndarray]:
    K = Xs[0].shape[0]
    acc = [np.zeros((K, K), dtype=np.complex128) for _ in range(3)]
    c_g = (g**2) / m
    c_mu = mu_H**2
    for a in range(3):
        tot = -c_mu * Xs[a]
        for b in range(3):
            if b == a:
                continue
            Mab = Xs[a] @ Xs[b] - Xs[b] @ Xs[a]
            tot = tot + c_g * (Xs[b] @ Mab - Mab @ Xs[b])
        acc[a] = tot
    return acc


def _hoppe_energy_and_C(
    Xs: List[np.ndarray], Ps: List[np.ndarray], g: float, m: float, mu_H: float
) -> Tuple[float, np.ndarray]:
    kin = sum(0.5 / m * float(np.real(np.trace(P @ P))) for P in Ps)
    pot = 0.0
    for a in range(3):
        pot += 0.5 * m * (mu_H**2) * float(np.real(np.trace(Xs[a] @ Xs[a])))
        for b in range(a + 1, 3):
            Mab = Xs[a] @ Xs[b] - Xs[b] @ Xs[a]
            pot -= 0.5 * (g**2) * float(np.real(np.trace(Mab @ Mab)))
    C_B = sum(Xs[a] @ Ps[a] - Ps[a] @ Xs[a] for a in range(3))
    return kin + pot, C_B


def _stormer_verlet_run(
    X0: List[np.ndarray],
    P0: List[np.ndarray],
    g: float,
    m: float,
    mu_H: float,
    dt: float,
    n_steps: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], float, float]:
    Xs = [X.copy() for X in X0]
    Ps = [P.copy() for P in P0]
    E0, C0 = _hoppe_energy_and_C(Xs, Ps, g, m, mu_H)
    max_dE = 0.0
    max_dC = 0.0
    acc = _hoppe_accel(Xs, g, m, mu_H)
    for step in range(n_steps):
        for a in range(3):
            Ps[a] = Ps[a] + 0.5 * dt * m * acc[a]
            Xs[a] = Xs[a] + (dt / m) * Ps[a]
        acc = _hoppe_accel(Xs, g, m, mu_H)
        for a in range(3):
            Ps[a] = Ps[a] + 0.5 * dt * m * acc[a]
        if (step + 1) % max(1, n_steps // 200) == 0 or step == n_steps - 1:
            E, C = _hoppe_energy_and_C(Xs, Ps, g, m, mu_H)
            max_dE = max(max_dE, abs(E - E0))
            max_dC = max(max_dC, float(np.linalg.norm(C - C0)))
    return Xs, Ps, max_dE, max_dC


def _stormer_verlet_batch(
    X0: np.ndarray, P0: np.ndarray, g: float, m: float, dt: float, n_steps: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Stormer-Verlet over batch shape (B, 3, K, K) at mu_H=0."""
    X = X0.copy()
    P = P0.copy()
    c_g = (g**2) / m

    def batch_acc(Xm: np.ndarray) -> np.ndarray:
        A = np.zeros_like(Xm)
        for a in range(3):
            Xa = Xm[:, a]
            for b in range(3):
                if b == a:
                    continue
                Xb = Xm[:, b]
                Mab = Xa @ Xb - Xb @ Xa
                A[:, a] += c_g * (Xb @ Mab - Mab @ Xb)
        return A

    acc = batch_acc(X)
    for _ in range(n_steps):
        P += 0.5 * dt * m * acc
        X += (dt / m) * P
        acc = batch_acc(X)
        P += 0.5 * dt * m * acc
    return X, P


def _solve_2d_townes_integral() -> float:
    def shoot(u0: float) -> Tuple[float, np.ndarray, np.ndarray]:
        r_min, r_max = 1e-4, 14.0
        y0 = [u0 + 0.25 * (u0 - u0**3) * r_min**2, 0.5 * (u0 - u0**3) * r_min]

        def rhs(r, y):
            return [y[1], -y[1] / r + y[0] - y[0] ** 3]

        def hit_zero(r, y):
            return y[0]

        hit_zero.terminal = True
        hit_zero.direction = -1

        def hit_turn(r, y):
            return y[1]

        hit_turn.terminal = True
        hit_turn.direction = 1

        sol = solve_ivp(
            rhs, (r_min, r_max), y0, events=[hit_zero, hit_turn], rtol=1e-10, atol=1e-12, max_step=0.05
        )
        if len(sol.t_events[0]) > 0:
            return -1.0, sol.t, sol.y[0]
        if len(sol.t_events[1]) > 0:
            return +1.0, sol.t, sol.y[0]
        return float(sol.y[0, -1]), sol.t, sol.y[0]

    lo, hi = 2.15, 2.25
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        s, _, _ = shoot(mid)
        if s > 0:
            lo = mid
        else:
            hi = mid
    _, r_grid, u_grid = shoot(0.5 * (lo + hi))
    return 2.0 * math.pi * float(np.trapezoid(r_grid * (u_grid**2), r_grid))


# =============================================================================
# FAST SMOKE VERIFIER (< 0.5s, Tier 2 non-slow)
# =============================================================================
def run_round28_fast_smoke() -> Dict:
    """Fast algebraic & Lean 4 declaration check (< 0.5s)."""
    import re

    lean_path = Path(__file__).resolve().parents[2] / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    # Strip Lean block comments /- ... -/ and line comments -- ...
    clean_lean = re.sub(r"/-.*?-/", "", lean_src, flags=re.DOTALL)
    clean_lean = re.sub(r"--[^\n]*", "", clean_lean)
    lean_decl_present = "theorem hoppe_idempotent_derivation_nogo_and_complex_commutant" in clean_lean
    lean_zero_sorry = not bool(re.search(r"\b(?:sorry|admit|sorryAx)\b", clean_lean))
    assert lean_decl_present and lean_zero_sorry

    # Fast exact K=4 bipartite realizability & cosmic ceiling check
    X_r = np.kron(SX, I2)
    P_r = np.kron(SY, I2)
    C_r = X_r @ P_r - P_r @ X_r
    bip_err = float(np.linalg.norm(C_r - 2j * np.kron(SZ, I2)))
    assert bip_err < 1e-15

    K_cosmic = (8.50e60 / 1.2413) ** 3
    N_max = int(math.floor(math.log2(K_cosmic)))
    assert N_max == 606

    # Majorana prefactor fast check
    alpha_em = 7.2973525693e-3
    hbar = 1.054571817e-34
    c = 2.99792458e8
    m_N = 1.67262192369e-27
    pref = (alpha_em / math.pi) * (32**2 + 30) * ((hbar / (m_N * c)) ** 2) * 7.98e24 * math.log(100.0 / 19.0) * 86400.0
    assert abs(pref - 0.1240) < 0.001

    return {
        "passed_all_assertions": True,
        "lean_decl_present": lean_decl_present,
        "lean_zero_sorry": lean_zero_sorry,
        "bipartite_realizability_err": bip_err,
        "N_max_fundamental_qubits": N_max,
        "majorana_prefactor": pref,
    }


# =============================================================================
# SUITE 1: L6.2.11 — Hoppe Matrix Fluid, Supertrace, Majorana X-Rays, & Spinars
# =============================================================================
def run_l6211_hoppe_supertrace_xray_spinar_suite() -> Dict:
    rng = np.random.default_rng(20261206)

    # --- A1: Derivations H1-H3, Check S1-A, Bosonic Audits 5.1-5.3 ---
    e, De, Di = sp.symbols("e De Di")
    sol_eDe = sp.solve(sp.Eq(e * De, (2 * e**2 * De).subs(e**2, e)), e * De)[0]
    sol_De = sp.solve(sp.Eq(De, 2 * e * De).subs(e * De, sol_eDe), De)[0]
    sol_Di = sp.solve(sp.Eq(2 * sp.I * Di, 0), Di)[0]
    thm1_res = int(not (sol_eDe == 0 and sol_De == 0 and sol_Di == 0))
    assert thm1_res == 0

    entries = sp.symbols("a0:16", real=True)
    A_real = sp.Matrix(4, 4, entries)
    J2 = sp.Matrix([[0, -1], [1, 0]])
    J_bip = sp.diag(J2, -J2)
    assert (J_bip * J_bip + sp.eye(4)) == sp.zeros(4, 4)
    A_cent = A_real.subs(sp.solve(list(A_real * J_bip - J_bip * A_real), entries))
    cent_dim = len(A_cent.free_symbols)
    assert cent_dim == 8

    C1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    C2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))

    def c_to_r(C: np.ndarray) -> np.ndarray:
        return np.kron(C.real, np.eye(2)) + np.kron(C.imag, np.array([[0.0, -1.0], [1.0, 0.0]]))

    iso_prod_err = float(np.linalg.norm(c_to_r(C1 @ C2) - c_to_r(C1) @ c_to_r(C2)))
    assert iso_prod_err < 1e-14

    weyl_errs = []
    for Kv in (16, 32, 64):
        omega = np.exp(2j * math.pi / Kv)
        U = np.diag([omega**j for j in range(Kv)])
        V = np.roll(np.eye(Kv, dtype=np.complex128), -1, axis=1)
        lhs = 2j * math.pi * Kv * (U @ V - V @ U)
        rhs = -4.0 * (math.pi**2) * (U @ V)
        weyl_errs.append(float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs)))
    weyl_order = math.log(weyl_errs[0] / weyl_errs[1], 2)
    assert 0.90 <= weyl_order <= 1.10

    K_sym, m_cell, Gamma_cell = sp.symbols("K m_cell Gamma_cell", positive=True)
    C_B_sym = sp.Symbol("C_B")
    C_B_sol = sp.simplify(
        sp.solve(sp.Eq(-2 * sp.pi * sp.I * K_sym**2 * C_B_sym, K_sym**2 * m_cell * Gamma_cell), C_B_sym)[0]
    )
    kelvin_res = int(sp.simplify(C_B_sol - sp.I * m_cell * Gamma_cell / (2 * sp.pi)) != 0)
    assert kelvin_res == 0

    W_z = np.array(
        [[0, 1 + 0.5j, -0.3 + 0.8j], [-1 + 0.5j, 0, 0.7 - 0.2j], [0.3 + 0.8j, -0.7 - 0.2j, 0]],
        dtype=np.complex128,
    )
    P_z = W_z * np.array([[1.0, 0.5, 0.25], [0.5, 1.0, 0.75], [0.25, 0.75, 1.0]])
    zeitlin_dC_norm = float(np.linalg.norm(W_z @ P_z - P_z @ W_z))
    assert zeitlin_dC_norm > 0.1

    xa = [
        sp.Matrix(
            [
                [
                    sp.Symbol(f"x{a}_0", real=True),
                    sp.Symbol(f"x{a}_r", real=True) + sp.I * sp.Symbol(f"x{a}_i", real=True),
                ],
                [
                    sp.Symbol(f"x{a}_r", real=True) - sp.I * sp.Symbol(f"x{a}_i", real=True),
                    sp.Symbol(f"x{a}_3", real=True),
                ],
            ]
        )
        for a in range(3)
    ]

    def comm(A: sp.Matrix, B: sp.Matrix) -> sp.Matrix:
        return A * B - B * A

    dC_bos_sym = sp.zeros(2, 2)
    for a in range(3):
        for b in range(3):
            dC_bos_sym += comm(xa[a], comm(xa[b], comm(xa[a], xa[b])))
    dC_bos_res = int(sum(sp.simplify(entry) != 0 for entry in dC_bos_sym))
    assert dC_bos_res == 0

    Xn, An, Bn = sp.symbols("X A B", commutative=False)
    ferm_ward_res = int(
        sp.expand(
            (Xn * (An * Bn + Bn * An) - (An * Bn + Bn * An) * Xn)
            - ((Xn * An - An * Xn) * Bn + Bn * (Xn * An - An * Xn))
            - (An * (Xn * Bn - Bn * Xn) + (Xn * Bn - Bn * Xn) * An)
        )
        != 0
    )
    assert ferm_ward_res == 0

    def rand_herm(Kv: int) -> np.ndarray:
        M = rng.normal(size=(Kv, Kv)) + 1j * rng.normal(size=(Kv, Kv))
        return 0.5 * (M + M.conj().T)

    diag_force_max_err = 0.0
    diag_force_sum_max = 0.0
    for Kv in (4, 8):
        Xs = [rand_herm(Kv) for _ in range(3)]
        g_val = 1.3
        for a in range(3):
            Pi_dot = np.zeros((Kv, Kv), dtype=np.complex128)
            for b in range(3):
                Mab = Xs[a] @ Xs[b] - Xs[b] @ Xs[a]
                Pi_dot += (g_val**2) * (Xs[b] @ Mab - Mab @ Xs[b])
            diag_direct = np.real(np.diag(Pi_dot))
            diag_formula = np.zeros(Kv, dtype=np.float64)
            for m in range(Kv):
                acc = 0.0
                for b in range(3):
                    Mab = Xs[a] @ Xs[b] - Xs[b] @ Xs[a]
                    for n in range(Kv):
                        if n != m:
                            acc += np.real(Xs[b][m, n] * np.conj(Mab[m, n]))
                diag_formula[m] = -2.0 * (g_val**2) * acc
            diag_force_max_err = max(diag_force_max_err, float(np.max(np.abs(diag_direct - diag_formula))))
            diag_force_sum_max = max(diag_force_sum_max, float(abs(np.sum(diag_formula))))
    assert diag_force_max_err < 1e-13 and diag_force_sum_max < 1e-13

    x1_s, x2_s, eps_s, g_s = sp.symbols("x1 x2 eps g", real=True)
    dot_Pi1_2 = g_s**2 * comm(sp.Matrix([[0, eps_s], [eps_s, 0]]), comm(sp.diag(x1_s, x2_s), sp.Matrix([[0, eps_s], [eps_s, 0]])))
    pair_res = int(sp.simplify(dot_Pi1_2[0, 0] - (-2 * g_s**2 * eps_s**2 * (x1_s - x2_s))) != 0)
    assert pair_res == 0

    # --- A2: Milestone 1 & Gaps G-1, G-2, G-3 (NG-IV.74b,c) ---
    K_cosmic = (8.50e60 / 1.2413) ** 3
    N_max_fund_qubits = int(math.floor(math.log2(K_cosmic)))
    assert N_max_fund_qubits == 606

    tau_s, m_s, mu0_s, muH_s, x_s = sp.symbols("tau m mu0 muH x", positive=True)
    p_s = sp.symbols("p", real=True)
    X_c = sp.Matrix([[0, x_s], [x_s, 0]])
    Pi_c = sp.Matrix([[0, -sp.I * p_s], [sp.I * p_s, 0]])
    lam_c = sp.I * mu0_s * sp.Matrix([[1, 0], [0, -1]])
    M_comm = lam_c * X_c - X_c * lam_c
    herm_res = int(sum(sp.simplify(entry) != 0 for entry in (M_comm - M_comm.H)))
    expo = sp.expand(
        -tau_s / (2 * m_s) * sp.trace(Pi_c * Pi_c)
        - sp.trace(lam_c * (X_c * Pi_c - Pi_c * X_c))
        - sp.Rational(1, 2) * tau_s * m_s * muH_s**2 * sp.trace(X_c * X_c)
    )
    p_star = sp.solve(sp.diff(expo, p_s), p_s)[0]
    coeff_x2 = sp.simplify(sp.diff(sp.simplify(expo.subs(p_s, p_star)), x_s, 2) / 2)
    tachy_res = int(sp.simplify(coeff_x2 - m_s * (4 * mu0_s**2 - tau_s**2 * muH_s**2) / tau_s) != 0)
    assert herm_res == 0 and tachy_res == 0

    cartan_nullities = {}
    offdiag_det_rel_errs = {}
    for Kv in (4, 8):
        basis_full = _su_basis(Kv)
        X1_gen = np.diag(np.linspace(1.0, float(Kv), Kv)).astype(np.complex128)
        D_gen = _build_adjoint_weyl_operator([X1_gen, np.zeros_like(X1_gen), np.zeros_like(X1_gen)], basis_full)
        nullity_gen = int(np.sum(np.abs(np.linalg.eigvalsh(D_gen)) < 1e-12))
        assert nullity_gen == 2 * Kv
        cartan_nullities[Kv] = nullity_gen

        R_val = 3.5
        X1 = np.zeros((Kv, Kv), dtype=np.complex128)
        X1[0, 0] = R_val
        off_basis = []
        inv_s2 = 1.0 / math.sqrt(2.0)
        for j in range(1, Kv):
            Mr = np.zeros((Kv, Kv), dtype=np.complex128)
            Mr[0, j] = Mr[j, 0] = inv_s2
            Mi = np.zeros((Kv, Kv), dtype=np.complex128)
            Mi[0, j] = -1j * inv_s2
            Mi[j, 0] = 1j * inv_s2
            off_basis.extend([Mr, Mi])
        D_off = _build_adjoint_weyl_operator([X1, np.zeros_like(X1), np.zeros_like(X1)], off_basis)
        tau_v, g_v = 0.7, 1.2
        det_off = np.linalg.det(tau_v * g_v * D_off)
        expected_det = (tau_v * g_v * R_val) ** (4 * (Kv - 1))
        rel_err = float(abs(det_off - expected_det) / expected_det)
        assert abs(det_off.imag) < 1e-12 * expected_det and det_off.real > 0.0 and rel_err < 1e-12
        offdiag_det_rel_errs[Kv] = rel_err

    # su(4) Kramers doublet pairing & zero sign problem (30 random triples)
    rng_k = np.random.default_rng(20261207)
    su4_basis = []
    for k in range(1, 4):
        H = np.zeros((4, 4), dtype=np.complex128)
        for j in range(k):
            H[j, j] = 1.0
        H[k, k] = -float(k)
        H /= math.sqrt(k * (k + 1))
        su4_basis.append(H)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(4):
        for j in range(i + 1, 4):
            Mr = np.zeros((4, 4), dtype=np.complex128)
            Mr[i, j] = Mr[j, i] = inv_s2
            Mi = np.zeros((4, 4), dtype=np.complex128)
            Mi[i, j] = -1j * inv_s2
            Mi[j, i] = 1j * inv_s2
            su4_basis.extend([Mr, Mi])
    min_det_su4 = float("inf")
    max_rel_imag_su4 = 0.0
    kramers_max_split = 0.0
    for _ in range(30):
        Xs_r = []
        for _a in range(3):
            c_v = rng_k.normal(size=15)
            c_v /= np.linalg.norm(c_v)
            Xs_r.append(sum(ci * Bi for ci, Bi in zip(c_v, su4_basis)))
        D30 = _build_adjoint_weyl_operator(Xs_r, su4_basis)
        evals = np.linalg.eigvalsh(D30)
        kramers_max_split = max(kramers_max_split, float(np.max(np.abs(evals[0::2] - evals[1::2]))))
        det_val = np.linalg.det(D30)
        min_det_su4 = min(min_det_su4, float(det_val.real))
        max_rel_imag_su4 = max(max_rel_imag_su4, float(abs(det_val.imag) / max(1e-30, abs(det_val.real))))
    assert kramers_max_split < 1e-12 and min_det_su4 >= -1e-12 and max_rel_imag_su4 < 1e-12

    # --- A3: Milestone 2 (Majorana 76Ge X-Rays -> NG-IV.75) ---
    alpha_em = 7.2973525693e-3
    hbar = 1.054571817e-34
    c_light = 2.99792458e8
    m_N = 1.67262192369e-27
    m_e = 9.1093837015e-31
    e_charge = 1.602176634e-19
    prefactor_Ge = (
        (alpha_em / math.pi)
        * (32**2 + 30)
        * ((hbar / (m_N * c_light)) ** 2)
        * 7.98e24
        * math.log(100.0 / 19.0)
        * 86400.0
    )
    lam_over_rC2_max = 0.0368 / prefactor_Ge
    lam_max_white = lam_over_rC2_max * (1.0e-7**2)
    orders_excl = math.log10(1.0e-8 / lam_max_white)
    f_dom = c_light / 8.1e-4
    supp_19keV = ((2.0 * math.pi * f_dom) / (19.0e3 * e_charge / hbar)) ** 2
    Gamma_e_av = 1.0e-12 * 1.0e6 * ((m_e / m_N) ** 2)
    assert abs(prefactor_Ge - 0.1240) < 0.001 and 6.45 < orders_excl < 6.60 and Gamma_e_av < 1e-12

    # --- A4: Package M3.2 (K=4,8 Symplectic) + Checks MF-1/MF-2 & Gap G-5 ---
    w_s, c_s, th_s, uc_s, X_sym = sp.symbols("omega c theta u_crit X", positive=True)
    k1 = sp.Matrix([w_s / c_s, w_s / c_s * sp.sin(th_s / 2), 0, w_s / c_s * sp.cos(th_s / 2)])
    k2 = sp.Matrix([w_s / c_s, -w_s / c_s * sp.sin(th_s / 2), 0, w_s / c_s * sp.cos(th_s / 2)])
    eta = sp.diag(1, -1, -1, -1)
    P_X = sp.Rational(1, 2) * X_sym + X_sym**2 / (4 * uc_s)
    cs2 = sp.simplify(sp.diff(P_X, X_sym) / (sp.diff(P_X, X_sym) + 2 * X_sym * sp.diff(P_X, X_sym, 2)))
    mf1_res = int(
        sp.simplify((k1.T * eta * k1)[0]) != 0
        or sp.simplify((k1.T * eta * k2)[0] - 2 * (w_s / c_s) ** 2 * sp.sin(th_s / 2) ** 2) != 0
        or sp.simplify((1 - cs2) - 2 * X_sym / (uc_s + 3 * X_sym)) != 0
    )
    dw_s, T_s = sp.symbols("dw T", real=True, nonzero=True)
    dphi_s, t_s = sp.symbols("dphi t", real=True)
    bj_int = sp.trigsimp(sp.integrate(sp.cos(dw_s * t_s - dphi_s), (t_s, -T_s / 2, T_s / 2)) / T_s)
    mf2_res = int(sp.simplify(bj_int - sp.sin(dw_s * T_s / 2) / (dw_s * T_s / 2) * sp.cos(dphi_s)) != 0)
    assert mf1_res == 0 and mf2_res == 0

    G_Townes = _solve_2d_townes_integral()
    assert 11.65 < G_Townes < 11.76

    # 3-grid Stormer-Verlet on balanced (V_+ + V_-)_A + (V_+ + V_-)_B for K=4 and K=8
    sv_results = {}
    for Kv in (4, 8):
        M_half = Kv // 2
        hbar_test = 0.5
        X0 = [np.zeros((Kv, Kv), dtype=np.complex128) for _ in range(3)]
        P0 = [np.zeros((Kv, Kv), dtype=np.complex128) for _ in range(3)]
        for blk in range(M_half):
            i0, i1 = 2 * blk, 2 * blk + 1
            x_center = 2.0 * (blk - 0.5 * (M_half - 1))
            X0[0][i0, i0] = X0[0][i1, i1] = x_center
            X0[0][i0, i1] = X0[0][i1, i0] = 0.5
            P0[0][i0, i1] = -0.5j
            P0[0][i1, i0] = 0.5j
            X0[1][i0, i0] = 0.15 * (blk + 1)
            X0[1][i1, i1] = -0.15 * (blk + 1)
            X0[2][i0, i1] = 0.1j
            X0[2][i1, i0] = -0.1j
        for blk in range(M_half - 1):
            a0, b0 = 2 * blk, 2 * (blk + 1)
            X0[1][a0, b0] = X0[1][b0, a0] = 0.05

        _, C_init = _hoppe_energy_and_C(X0, P0, 0.8, 1.0, 0.05)
        c_eigs = np.sort(np.linalg.eigvalsh(-1j * C_init))
        expected_c_eigs = np.sort(np.concatenate([-hbar_test * np.ones(M_half), hbar_test * np.ones(M_half)]))
        spec_err = float(np.max(np.abs(c_eigs - expected_c_eigs)))
        assert spec_err < 1e-14

        dEs = []
        max_dC_all = 0.0
        for n_steps in (200, 400, 800):
            _, _, dE, dC = _stormer_verlet_run(X0, P0, 0.8, 1.0, 0.05, 1.0 / n_steps, n_steps)
            dEs.append(dE)
            max_dC_all = max(max_dC_all, dC)
        p12 = math.log(dEs[0] / dEs[1], 2)
        p23 = math.log(dEs[1] / dEs[2], 2)
        assert 1.95 <= p12 <= 2.05 and 1.95 <= p23 <= 2.05 and max_dC_all < 1e-13

        long_dC = None
        if Kv == 4:
            _, _, _, long_dC = _stormer_verlet_run(X0, P0, 0.8, 1.0, 0.05, 0.002, 5000)
            assert long_dC < 1e-13
        sv_results[Kv] = {
            "spec_err": spec_err,
            "p12": p12,
            "p23": p23,
            "max_dC": max_dC_all,
            "long_dC": long_dC,
        }

    # Vectorized 96x96 Floquet monodromy of bipartite spinning fuzzy sphere in M_4(C)
    J_ops = [0.5 * SX, 0.5 * SY, 0.5 * SZ]
    r0, g_sp, m_sp = 1.0, 1.0, 1.0
    w0 = math.sqrt(2.0) * g_sp * r0 / math.sqrt(m_sp)
    T_orb = 2.0 * math.pi / w0
    X_orb0 = [r0 * np.kron(SX, J_ops[a]) for a in range(3)]
    P_orb0 = [m_sp * r0 * w0 * np.kron(SY, J_ops[a]) for a in range(3)]
    acc_orb0 = _hoppe_accel(X_orb0, g_sp, m_sp, 0.0)
    orb_balance_err = max(float(np.linalg.norm(acc_orb0[a] + (w0**2) * X_orb0[a])) for a in range(3))
    _, C_orb0 = _hoppe_energy_and_C(X_orb0, P_orb0, g_sp, m_sp, 0.0)
    orb_C_err = float(np.linalg.norm(C_orb0 - 1.5j * m_sp * (r0**2) * w0 * np.kron(SZ, I2)))
    assert orb_balance_err < 1e-14 and orb_C_err < 1e-14

    basis4 = _su_basis(4)
    B_arr = np.stack(basis4, axis=0)  # (16, 4, 4)
    n_dof = 48
    X_base = np.stack(X_orb0, axis=0)  # (3, 4, 4)
    P_base = np.stack(P_orb0, axis=0)  # (3, 4, 4)
    eps_fd = 1e-6
    X_batch = np.repeat(X_base[None, ...], 2 * (2 * n_dof) + 1, axis=0)
    P_batch = np.repeat(P_base[None, ...], 2 * (2 * n_dof) + 1, axis=0)
    for k in range(2 * n_dof):
        idx_p = 1 + 2 * k
        idx_m = 2 + 2 * k
        if k < n_dof:
            a, b_idx = divmod(k, 16)
            X_batch[idx_p, a] += eps_fd * B_arr[b_idx]
            X_batch[idx_m, a] -= eps_fd * B_arr[b_idx]
        else:
            a, b_idx = divmod(k - n_dof, 16)
            P_batch[idx_p, a] += eps_fd * B_arr[b_idx]
            P_batch[idx_m, a] -= eps_fd * B_arr[b_idx]

    Xf_b, Pf_b = _stormer_verlet_batch(X_batch, P_batch, g_sp, m_sp, T_orb / 160, 160)
    # Pack batch onto basis4 via einsum: coeff[n, a, b] = Re Tr(B_b @ M[n, a])
    X_coeff = np.real(np.einsum("bij,naji->nab", B_arr, Xf_b)).reshape(-1, n_dof)
    P_coeff = np.real(np.einsum("bij,naji->nab", B_arr, Pf_b)).reshape(-1, n_dof)
    Y_coeff = np.concatenate([X_coeff, P_coeff], axis=1)
    y0_coeff = np.concatenate(
        [
            np.real(np.einsum("bij,aji->ab", B_arr, X_base)).reshape(n_dof),
            np.real(np.einsum("bij,aji->ab", B_arr, P_base)).reshape(n_dof),
        ]
    )
    period_closure_err = float(np.linalg.norm(Y_coeff[0] - y0_coeff))
    M_mono = np.zeros((2 * n_dof, 2 * n_dof), dtype=np.float64)
    for k in range(2 * n_dof):
        M_mono[:, k] = (Y_coeff[1 + 2 * k] - Y_coeff[2 + 2 * k]) / (2.0 * eps_fd)
    floquet_moduli = np.sort(np.abs(np.linalg.eigvals(M_mono)))
    max_floquet_mod = float(floquet_moduli[-1])
    lyapunov_max = math.log(max_floquet_mod) / T_orb
    n_unstable_modes = int(np.sum(floquet_moduli > 1.05))
    symp_det_err = abs(abs(float(np.linalg.det(M_mono))) - 1.0)
    assert symp_det_err < 1e-4 and n_unstable_modes == 18

    # Landau-Zener adiabatic cutoff for off-diagonal link excitation
    lz_energies = {}
    for R_sep in (1.0, 5.0):
        def lz_rhs(t, y, Om=R_sep):
            return [y[1], -(Om**2) * y[0] + 0.1 * math.cos(t) * math.exp(-0.5 * (t / 2.0) ** 2)]
        sol = solve_ivp(lz_rhs, (-12.0, 12.0), [0.0, 0.0], rtol=1e-10, atol=1e-13, max_step=0.05)
        lz_energies[R_sep] = 0.5 * (sol.y[1, -1] ** 2 + (R_sep**2) * (sol.y[0, -1] ** 2))
    lz_ratio = lz_energies[5.0] / lz_energies[1.0]
    assert lz_ratio < 1e-15

    return {
        "passed_all_assertions": True,
        "nogo_ids_closed": ("NG-IV.74", "NG-IV.75"),
        "thm1_idempotent_derivation_res": thm1_res,
        "thm2_real_J_commutant_dim": cent_dim,
        "thm2_iso_product_err": iso_prod_err,
        "weyl_convergence_order": weyl_order,
        "kelvin_C_B_K2_cancel_res": kelvin_res,
        "zeitlin_dC_norm_nonzero": zeitlin_dC_norm,
        "hoppe_bosonic_jacobi_dC_res": dC_bos_res,
        "hoppe_fermionic_ward_res": ferm_ward_res,
        "native_diag_force_max_err": diag_force_max_err,
        "native_diag_force_sum_max": diag_force_sum_max,
        "pair_2x2_confining_res": pair_res,
        "K_cosmic": K_cosmic,
        "N_max_fundamental_qubits": N_max_fund_qubits,
        "canonical_tachyonic_hermitian_res": herm_res,
        "canonical_tachyonic_x2_coeff_res": tachy_res,
        "cartan_nullity_K4": cartan_nullities[4],
        "cartan_nullity_K8": cartan_nullities[8],
        "offdiag_berezin_rel_err_K4": offdiag_det_rel_errs[4],
        "offdiag_berezin_rel_err_K8": offdiag_det_rel_errs[8],
        "su4_kramers_max_split": kramers_max_split,
        "su4_min_real_det": min_det_su4,
        "su4_max_rel_imag_det": max_rel_imag_su4,
        "majorana_76Ge_prefactor": prefactor_Ge,
        "lam_max_white_at_rC_1e7": lam_max_white,
        "white_csl_exclusion_orders": orders_excl,
        "f_dom_Hz": f_dom,
        "colored_xray_suppression_19keV": supp_19keV,
        "electron_only_avalanche_rate_Hz": Gamma_e_av,
        "mf1_null_shutoff_and_subluminal_res": mf1_res,
        "mf2_bjerknes_sinc_res": mf2_res,
        "townes_2d_exact_G_T": G_Townes,
        "sv_K4_p12": sv_results[4]["p12"],
        "sv_K4_p23": sv_results[4]["p23"],
        "sv_K4_long_dC": sv_results[4]["long_dC"],
        "sv_K8_p12": sv_results[8]["p12"],
        "sv_K8_p23": sv_results[8]["p23"],
        "sv_K8_max_dC": sv_results[8]["max_dC"],
        "fuzzy_sphere_balance_err": orb_balance_err,
        "fuzzy_sphere_C_B_err": orb_C_err,
        "fuzzy_sphere_period_closure_err": period_closure_err,
        "fuzzy_sphere_symp_det_err": symp_det_err,
        "fuzzy_sphere_max_floquet_mod": max_floquet_mod,
        "fuzzy_sphere_lyapunov_max": lyapunov_max,
        "fuzzy_sphere_n_unstable_modes": n_unstable_modes,
        "adiabatic_lz_suppression_R5_vs_R1": lz_ratio,
    }


# =============================================================================
# SUITE 2: L6.2.12 — Conditional-Slice Guidance, Bell-Bohm GHZ, Renou, & Bridges
# =============================================================================
def _bell_bohm_rate_matrix(H: np.ndarray, psi: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    J = np.imag(H * np.outer(np.conj(psi), psi))
    np.fill_diagonal(J, 0.0)
    W = 2.0 * np.maximum(0.0, J) / ((np.abs(psi) ** 2)[None, :] + eps)
    np.fill_diagonal(W, 0.0)
    Q = W.copy()
    np.fill_diagonal(Q, -np.sum(W, axis=0))
    return Q


def _rk4_bell_bohm_ode(
    psi0: np.ndarray, p0: np.ndarray, H_func: Callable[[float], np.ndarray], T: float, n_steps: int
) -> Tuple[np.ndarray, np.ndarray]:
    dt = T / n_steps
    psi = psi0.astype(np.complex128).copy()
    p = p0.astype(np.float64).copy()

    def rhs(t: float, ps: np.ndarray, pv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Ht = H_func(t)
        return -1j * (Ht @ ps), _bell_bohm_rate_matrix(Ht, ps) @ pv

    for step in range(n_steps):
        t = step * dt
        k1_psi, k1_p = rhs(t, psi, p)
        k2_psi, k2_p = rhs(t + 0.5 * dt, psi + 0.5 * dt * k1_psi, p + 0.5 * dt * k1_p)
        k3_psi, k3_p = rhs(t + 0.5 * dt, psi + 0.5 * dt * k2_psi, p + 0.5 * dt * k2_p)
        k4_psi, k4_p = rhs(t + dt, psi + dt * k3_psi, p + dt * k3_p)
        psi += (dt / 6.0) * (k1_psi + 2.0 * k2_psi + 2.0 * k3_psi + k4_psi)
        p += (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    return psi, p


def _expm_bell_bohm_propagate(
    psi0: np.ndarray, p0: np.ndarray, H_func: Callable[[float], np.ndarray], T: float, n_steps: int
) -> Tuple[np.ndarray, np.ndarray, float]:
    dt = T / n_steps
    psi = psi0.astype(np.complex128).copy()
    p = p0.astype(np.float64).copy()
    max_eq = float(np.sum(np.abs(p - np.abs(psi) ** 2)))
    for step in range(n_steps):
        Ht = H_func((step + 0.5) * dt)
        U_half = expm(-0.5j * dt * Ht)
        psi_mid = U_half @ psi
        p = expm(dt * _bell_bohm_rate_matrix(Ht, psi_mid)) @ p
        psi = U_half @ psi_mid
        max_eq = max(max_eq, float(np.sum(np.abs(p - np.abs(psi) ** 2))))
    return psi, p, max_eq


def _smooth_pulse(t: float, t0: float, t1: float) -> float:
    if t <= t0 or t >= t1:
        return 0.0
    s = (t - t0) / (t1 - t0)
    return 2.0 * (math.sin(math.pi * s) ** 2) / (t1 - t0)


def _mc_bell_bohm_trajectories(
    psi0: np.ndarray,
    H_func: Callable[[float], np.ndarray],
    T: float,
    n_steps: int,
    n_traj: int,
    rng: np.random.Generator,
) -> np.ndarray:
    d = len(psi0)
    dt = T / n_steps
    psi = psi0.astype(np.complex128).copy()
    p0 = np.abs(psi) ** 2
    p0 /= np.sum(p0)
    states = rng.choice(d, size=n_traj, p=p0)
    for step in range(n_steps):
        Ht = H_func((step + 0.5) * dt)
        psi_half = expm(-0.5j * dt * Ht) @ psi
        Q = _bell_bohm_rate_matrix(Ht, psi_half)
        P_trans = np.maximum(0.0, dt * Q)
        np.fill_diagonal(P_trans, 0.0)
        col_sum = np.sum(P_trans, axis=0)
        scale = np.where(col_sum > 1.0, 1.0 / np.maximum(col_sum, 1e-30), 1.0)
        P_trans *= scale[None, :]
        P_full = P_trans.copy()
        np.fill_diagonal(P_full, 1.0 - np.sum(P_trans, axis=0))
        cdf = np.cumsum(P_full, axis=0)
        u = rng.random(size=n_traj)
        states = np.minimum(np.sum(u[None, :] > cdf[:, states], axis=0), d - 1)
        psi = expm(-1j * dt * Ht) @ psi
    return np.bincount(states, minlength=d) / float(n_traj)


def run_l6212_guidance_bell_ghz_bridge_suite() -> Dict:
    rng = np.random.default_rng(20261209)
    psi_singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    p0_singlet = np.abs(psi_singlet) ** 2
    A_angles = [0.0, 0.5 * math.pi]
    B_angles = [0.25 * math.pi, 0.75 * math.pi]

    def corr_from_p(p: np.ndarray) -> float:
        return float(p[0] - p[1] - p[2] + p[3])

    def marg_B_plus(p: np.ndarray) -> float:
        return float(p[0] + p[2])

    # --- B1: Bell-Bohm-Sudbery 4 Timings, RK4 3-Grid, 30k MC, GHZ, G=50, LP, Avalanche ---
    schedules = {
        "simultaneous": ((0.0, 1.0), (0.0, 1.0)),
        "alice_first": ((0.0, 0.5), (0.5, 1.0)),
        "bob_first": ((0.5, 1.0), (0.0, 0.5)),
        "boosted_before_before": ((0.0, 0.6), (0.4, 1.0)),
    }
    max_S_ode_err = 0.0
    max_sig_ode = 0.0
    max_eq_ode = 0.0
    rk4_p12 = rk4_p23 = 0.0
    for sname, ((ta0, ta1), (tb0, tb1)) in schedules.items():
        E_ode, mB = {}, {}
        for ia, thA in enumerate(A_angles):
            for ib, thB in enumerate(B_angles):
                def H_fn(t: float, tA=thA, tB=thB, a0=ta0, a1=ta1, b0=tb0, b1=tb1) -> np.ndarray:
                    return (-0.5 * tA * _smooth_pulse(t, a0, a1)) * np.kron(SY, I2) + (
                        -0.5 * tB * _smooth_pulse(t, b0, b1)
                    ) * np.kron(I2, SY)
                _, p_f, eq_d = _expm_bell_bohm_propagate(psi_singlet, p0_singlet, H_fn, 1.0, 120)
                max_eq_ode = max(max_eq_ode, eq_d)
                E_ode[(ia, ib)] = corr_from_p(p_f)
                mB[(ia, ib)] = marg_B_plus(p_f)
                if sname == "simultaneous" and ia == 1 and ib == 0:
                    H_c = (-0.5 * thA) * np.kron(SY, I2) + (-0.5 * thB) * np.kron(I2, SY)
                    psi_m = expm(-0.3j * H_c) @ psi_singlet
                    p_m = np.abs(psi_m) ** 2
                    p_ex = np.abs(expm(-0.7j * H_c) @ psi_m) ** 2
                    errs = [float(np.sum(np.abs(_rk4_bell_bohm_ode(psi_m, p_m, lambda _t, H=H_c: H, 0.7, n)[1] - p_ex))) for n in (8, 16, 32)]
                    rk4_p12 = math.log(errs[0] / errs[1], 2)
                    rk4_p23 = math.log(errs[1] / errs[2], 2)
                    assert 3.90 <= rk4_p12 <= 4.10 and 3.90 <= rk4_p23 <= 4.10
        S_v = abs(E_ode[(0, 0)] - E_ode[(0, 1)] + E_ode[(1, 0)] + E_ode[(1, 1)])
        sig_v = max(abs(mB[(0, 0)] - mB[(1, 0)]), abs(mB[(0, 1)] - mB[(1, 1)]))
        max_S_ode_err = max(max_S_ode_err, abs(S_v - 2.0 * math.sqrt(2.0)))
        max_sig_ode = max(max_sig_ode, sig_v)
    assert max_S_ode_err < 3e-4 and max_sig_ode < 1e-12

    E_mc, mB_mc = {}, {}
    for ia, thA in enumerate(A_angles):
        for ib, thB in enumerate(B_angles):
            def H_sim(t: float, tA=thA, tB=thB) -> np.ndarray:
                fa = _smooth_pulse(t, 0.0, 1.0)
                return (-0.5 * tA * fa) * np.kron(SY, I2) + (-0.5 * tB * fa) * np.kron(I2, SY)
            p_emp = _mc_bell_bohm_trajectories(psi_singlet, H_sim, 1.0, 100, 30000, rng)
            E_mc[(ia, ib)] = corr_from_p(p_emp)
            mB_mc[(ia, ib)] = marg_B_plus(p_emp)
    S_mc = abs(E_mc[(0, 0)] - E_mc[(0, 1)] + E_mc[(1, 0)] + E_mc[(1, 1)])
    sig_mc = max(abs(mB_mc[(0, 0)] - mB_mc[(1, 0)]), abs(mB_mc[(0, 1)] - mB_mc[(1, 1)]))
    assert abs(S_mc - 2.0 * math.sqrt(2.0)) < 0.02 and sig_mc < 0.015

    # N = 3 GHZ + G = 50 sequential gates
    psi_ghz = np.zeros(8, dtype=np.complex128)
    psi_ghz[0] = psi_ghz[7] = 1.0 / math.sqrt(2.0)
    p0_ghz = np.abs(psi_ghz) ** 2
    parity3 = np.array([1, -1, -1, 1, -1, 1, 1, -1], dtype=np.float64)

    def ghz_H(axes: Tuple[str, str, str]) -> Callable[[float], np.ndarray]:
        ops = [-0.25 * math.pi * SY if ax == "X" else (+0.25 * math.pi * SX if ax == "Y" else np.zeros((2, 2))) for ax in axes]
        Hs = _kron_list([ops[0], I2, I2]) + _kron_list([I2, ops[1], I2]) + _kron_list([I2, I2, ops[2]])
        return lambda t: _smooth_pulse(t, 0.0, 1.0) * Hs

    ghz_terms = {}
    for lbl, ax in (("XXX", ("X", "X", "X")), ("XYY", ("X", "Y", "Y")), ("YXY", ("Y", "X", "Y")), ("YYX", ("Y", "Y", "X"))):
        _, pf, _ = _expm_bell_bohm_propagate(psi_ghz, p0_ghz, ghz_H(ax), 1.0, 100)
        ghz_terms[lbl] = float(np.dot(parity3, pf))
    M_ghz = ghz_terms["XXX"] - ghz_terms["XYY"] - ghz_terms["YXY"] - ghz_terms["YYX"]

    E_bc_Z, E_bc_X = {}, {}
    for ib, thB in enumerate(A_angles):
        for ic, thC in enumerate(B_angles):
            H_bc = _kron_list([I2, -0.5 * thB * SY, I2]) + _kron_list([I2, I2, -0.5 * thC * SY])
            _, pf_z, _ = _expm_bell_bohm_propagate(psi_ghz, p0_ghz, lambda t, H=H_bc: _smooth_pulse(t, 0.0, 1.0) * H, 1.0, 100)
            E_bc_Z[(ib, ic)] = corr_from_p(pf_z[:4] / np.sum(pf_z[:4]))
            H_xbc = _kron_list([-0.25 * math.pi * SY, I2, I2]) + H_bc
            _, pf_x, _ = _expm_bell_bohm_propagate(psi_ghz, p0_ghz, lambda t, H=H_xbc: _smooth_pulse(t, 0.0, 1.0) * H, 1.0, 100)
            E_bc_X[(ib, ic)] = corr_from_p(pf_x[:4] / np.sum(pf_x[:4]))
    S_bc_Zcut = abs(E_bc_Z[(0, 0)] - E_bc_Z[(0, 1)] + E_bc_Z[(1, 0)] + E_bc_Z[(1, 1)])
    S_bc_Xtwist = abs(E_bc_X[(0, 0)] - E_bc_X[(0, 1)] + E_bc_X[(1, 0)] + E_bc_X[(1, 1)])
    assert abs(M_ghz - 4.0) < 5e-4 and S_bc_Zcut <= math.sqrt(2.0) + 5e-4 and abs(S_bc_Xtwist - 2.0 * math.sqrt(2.0)) < 5e-4

    psi_g, p_g = psi_ghz.copy(), p0_ghz.copy()
    g50_max_err = 0.0
    for _ in range(50):
        c1, c2, c3, c12 = rng.uniform(-0.4, 0.4, size=4)
        Hg = c1 * _kron_list([SY, I2, I2]) + c2 * _kron_list([I2, SX, I2]) + c3 * _kron_list([I2, I2, SY]) + c12 * _kron_list([SX, SX, I2])
        psi_g, p_g, _ = _expm_bell_bohm_propagate(psi_g, p_g, lambda _t, H=Hg: H, 0.25, 10)
        g50_max_err = max(g50_max_err, float(np.sum(np.abs(p_g - np.abs(psi_g) ** 2))))
    assert g50_max_err < 2e-3

    # Barandes Indivisibility HiGHS LP
    U1 = np.array([[1, 0, 0, 0], [0, 1 / math.sqrt(2), 1 / math.sqrt(2), 0], [0, -1 / math.sqrt(2), 1 / math.sqrt(2), 0], [0, 0, 0, 1]], dtype=np.complex128)
    U2 = np.kron(expm(0.25j * math.pi * SY), expm(0.25j * math.pi * SY))
    Gamma1, Gamma2 = np.abs(U1) ** 2, np.abs(U2 @ U1) ** 2
    nM = 16
    c_lp = np.concatenate([np.zeros(nM), np.ones(nM)])
    A_ub_l, b_ub_l = [], []
    for i in range(4):
        for j in range(4):
            rp, rn = np.zeros(2 * nM), np.zeros(2 * nM)
            for k in range(4):
                rp[4 * i + k] = Gamma1[k, j]
                rn[4 * i + k] = -Gamma1[k, j]
            rp[nM + 4 * i + j] = rn[nM + 4 * i + j] = -1.0
            A_ub_l.extend([rp, rn])
            b_ub_l.extend([Gamma2[i, j], -Gamma2[i, j]])
    A_eq = np.zeros((4, 2 * nM))
    for k in range(4):
        for i in range(4):
            A_eq[k, 4 * i + k] = 1.0
    res_lp = linprog(c_lp, A_ub=np.array(A_ub_l), b_ub=np.array(b_ub_l), A_eq=A_eq, b_eq=np.ones(4), bounds=(0, None), method="highs")
    assert res_lp.success and abs(res_lp.fun - 2.0) < 1e-10

    # Detector-avalanche branch lock
    theta_av = 0.7
    c0_av = -math.log(math.cos(theta_av))
    q0 = np.array([1.0, 0.0], dtype=np.complex128)
    q_av = np.array([math.cos(theta_av), math.sin(theta_av)], dtype=np.complex128)
    av_err = 0.0
    av_ratio_12 = 0.0
    for Nav in (1, 2, 4, 6, 12):
        ov = abs(np.vdot(_kron_list([q0] * Nav), _kron_list([q_av] * Nav))) ** 2 if Nav <= 6 else math.cos(theta_av) ** (2 * Nav)
        av_err = max(av_err, abs(ov - math.exp(-2.0 * c0_av * Nav)))
        if Nav == 12:
            av_ratio_12 = float(ov)
    assert av_err < 1e-14 and av_ratio_12 < 2e-3

    # --- B2: Renou Network Across 500 Random SO(3) Grain Rotations ---
    rng_r = np.random.default_rng(20261210)
    inv_s2 = 1.0 / math.sqrt(2.0)
    A_ops = [SZ, SX, SY]
    C_ops = [inv_s2 * (SZ + SX), inv_s2 * (SZ - SX), inv_s2 * (SZ + SY), inv_s2 * (SZ - SY), inv_s2 * (SX + SY), inv_s2 * (SX - SY)]

    def eval_T(conj_C: bool, Ug: np.ndarray) -> float:
        Ar = [Ug @ op @ Ug.conj().T for op in A_ops]
        Cr = [Ug @ (op.conj() if conj_C else op) @ Ug.conj().T for op in C_ops]
        def E(iA: int, jC: int) -> float:
            return float(-0.5 * np.real(np.trace(Ar[iA] @ Cr[jC])))
        return -(E(0, 0) + E(0, 1) + E(1, 0) - E(1, 1)) - (E(0, 2) + E(0, 3) + E(2, 2) - E(2, 3)) - (E(1, 4) + E(1, 5) + E(2, 4) - E(2, 5))

    T_glob_err = T_z2_err = 0.0
    for _ in range(500):
        q = rng_r.normal(size=4)
        q /= np.linalg.norm(q)
        Ug = q[0] * I2 + 1j * (q[1] * SX + q[2] * SY + q[3] * SZ)
        T_glob_err = max(T_glob_err, abs(eval_T(False, Ug) - 6.0 * math.sqrt(2.0)))
        T_z2_err = max(T_z2_err, abs(0.5 * (eval_T(False, Ug) + eval_T(True, Ug)) - 4.0 * math.sqrt(2.0)))
    assert T_glob_err < 1e-13 and T_z2_err < 1e-13

    # --- B3: Tests G1-G8, Callen-Welton FDT No-Go (NG-IV.76), & Vectorized 90-deg TM 3D Funnel ---
    E0, eps0, c_s, alpha, phi = sp.symbols("E0 eps0 c alpha phi", positive=True)
    Sz = 2 * eps0 * c_s * E0**2 * sp.cos(alpha) * sp.cos(phi) ** 2
    ug = eps0 * E0**2 * (sp.sin(alpha) ** 2 + 2 * sp.cos(alpha) ** 2 * sp.cos(phi) ** 2)
    g1_res = int(
        sp.simplify(ug.subs(sp.cos(phi), 0) - eps0 * E0**2 * sp.sin(alpha) ** 2) != 0
        or sp.simplify((sp.integrate(Sz, (phi, 0, 2 * sp.pi)) / sp.integrate(ug, (phi, 0, 2 * sp.pi))) - c_s * sp.cos(alpha)) != 0
    )
    assert g1_res == 0

    P_leak_1m = 0.25 * (2.0 * (1.0 / 8.1e-4) * (1.0e-15**2))
    vis_loss_4km = 0.5 * (2.0 * (4000.0 / 8.1e-4) * (1.0e-15**2))
    U_bs = np.array([[1, 1j], [1j, 1]], dtype=np.complex128) / math.sqrt(2.0)
    psi_bs1 = U_bs @ np.array([1.0, 0.0], dtype=np.complex128)
    psi_cond = U_bs @ np.array([psi_bs1[0], 0.0])
    assert abs(abs(psi_cond[0]) ** 2 - 0.25) < 1e-15 and abs(abs(psi_bs1[1]) ** 2 - 0.50) < 1e-15

    # Callen-Welton FDT swamping (NG-IV.76)
    hbar_si, k_B_si, c_si = 1.054571817e-34, 1.380649e-23, 2.99792458e8
    w_opt = 2.0 * math.pi * c_si / 500e-9
    fdt_swamp_ratio = (1.0 / (math.exp(hbar_si * w_opt / (k_B_si * 300.0)) - 1.0) + 0.5) / 1e-56
    assert fdt_swamp_ratio > 0.49e56

    # Vectorized 90-deg TM dipole funnel (local Gauss sphere + 48 backward RK4 streamlines)
    alpha_im = 0.02
    s2 = math.sqrt(2.0)
    x0 = math.pi / s2
    pz = s2 * alpha_im

    def S_tot_batch(pts: np.ndarray) -> np.ndarray:
        """Vectorized cycle-averaged Poynting vector on (N, 3) points."""
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        ep = np.exp(1j * (z / s2))
        cphi, sphi = np.cos(x / s2), np.sin(x / s2)
        Eg = np.stack([s2 * cphi * ep, np.zeros_like(ep), -1j * s2 * sphi * ep], axis=-1)
        Bg = np.stack([np.zeros_like(ep), 2.0 * cphi * ep, np.zeros_like(ep)], axis=-1)

        dx, dy, dz = x - x0, y, z
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        r_safe = np.maximum(r, 1e-12)
        ekr = np.exp(1j * r_safe)
        b_fac = (-1j * pz / (4.0 * math.pi * (r_safe**3))) * (1.0 - 1j * r_safe) * ekr
        Bdip = np.stack([-b_fac * dy, b_fac * dx, np.zeros_like(b_fac)], axis=-1)

        rhat = np.stack([dx / r_safe, dy / r_safe, dz / r_safe], axis=-1)
        pvec = np.array([0.0, 0.0, pz])[None, :]
        p_dot_r = (pz * dz / r_safe)[:, None]
        Edip = (ekr / (4.0 * math.pi * (r_safe**3)))[:, None] * (
            (1.0 - 1j * r_safe)[:, None] * (3.0 * p_dot_r * rhat - pvec) + (r_safe**2)[:, None] * (pvec - p_dot_r * rhat)
        )
        return 0.5 * np.real(np.cross(Eg + Edip, np.conj(Bg + Bdip)))

    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx_q = np.arange(600)
    zq = 1.0 - 2.0 * (idx_q + 0.5) / 600.0
    rq = np.sqrt(np.maximum(0.0, 1.0 - zq * zq))
    thq = golden * idx_q
    n_q = np.stack([rq * np.cos(thq), rq * np.sin(thq), zq], axis=-1)
    pts_q = np.array([x0, 0.0, 0.0])[None, :] + 0.05 * n_q
    phi_in_num = float(-np.mean(np.sum(S_tot_batch(pts_q) * n_q, axis=-1)) * (4.0 * math.pi * 0.05 * 0.05))
    phi_in_exact = alpha_im - (alpha_im**2) / (6.0 * math.pi)
    g7_local_rel_err = abs(phi_in_num - phi_in_exact) / phi_in_exact
    assert g7_local_rel_err < 1e-4

    # 48 vectorized backward RK4 streamlines from delta_r = 0.08 to z <= -1.2
    idx_r = np.arange(48)
    zr = 1.0 - 2.0 * (idx_r + 0.5) / 48.0
    rr = np.sqrt(np.maximum(0.0, 1.0 - zr * zr))
    thr = golden * idx_r
    n_r = np.stack([rr * np.cos(thr), rr * np.sin(thr), zr], axis=-1)
    pts_r = np.array([x0, 0.0, 0.0])[None, :] + 0.08 * n_r
    inward_mask = np.sum(S_tot_batch(pts_r) * n_r, axis=-1) < 0.0
    pos_r = pts_r[inward_mask].copy()
    ds = 0.05
    for _ in range(120):
        active = pos_r[:, 2] > -1.2
        if not np.any(active):
            break
        pa = pos_r[active]
        def vel(P: np.ndarray) -> np.ndarray:
            Sv = S_tot_batch(P)
            return -Sv / np.maximum(np.linalg.norm(Sv, axis=-1, keepdims=True), 1e-12)
        k1 = vel(pa)
        k2 = vel(pa + 0.5 * ds * k1)
        k3 = vel(pa + 0.5 * ds * k2)
        k4 = vel(pa + ds * k3)
        pos_r[active] = pa + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    n_captured = int(np.sum(pos_r[:, 2] <= -1.19))
    max_up_dx = float(np.max(np.abs(pos_r[pos_r[:, 2] <= -1.19, 0] - x0)))
    assert n_captured >= 40 and max_up_dx > 0.1

    # Test G8: N=3 Jacobi CM factorization + Fein visibility
    m1, m2, m3 = sp.symbols("m1 m2 m3", positive=True)
    x1, x2, x3, u_cm = sp.symbols("x1 x2 x3 u_cm", real=True)
    M_tot = m1 + m2 + m3
    X_cm = (m1 * x1 + m2 * x2 + m3 * x3) / M_tot
    S_cm_fn, S_int_fn = sp.Function("S_cm"), sp.Function("S_int")
    S_tot_g8 = S_cm_fn(X_cm) + S_int_fn(x1 - x2, (m1 * x1 + m2 * x2) / (m1 + m2) - x3)
    jacobi_res = int(
        sp.simplify(
            (sp.diff(S_tot_g8, x1) + sp.diff(S_tot_g8, x2) + sp.diff(S_tot_g8, x3)) / M_tot
            - sp.diff(S_cm_fn(u_cm), u_cm).subs(u_cm, X_cm) / M_tot
        )
        != 0
    )
    assert jacobi_res == 0
    V_th_10um = abs(math.sin(2.0 * math.pi * 266e-9 / 10e-6) / (2.0 * math.pi * 266e-9 / 10e-6))

    # --- B4: Wave 5 Bridge Audit (NG-IV.77) & Benchmark A (H2 / Parahelium) ---
    rng_b = np.random.default_rng(20261211)
    n_coll = 250
    X_c0 = np.zeros((n_coll, 3, 4, 4), dtype=np.complex128)
    P_c0 = np.zeros((n_coll, 3, 4, 4), dtype=np.complex128)
    thA0 = rng_b.uniform(0, math.pi, size=n_coll)
    phA0 = rng_b.uniform(0, 2 * math.pi, size=n_coll)
    uA = np.stack([np.sin(thA0) * np.cos(phA0), np.sin(thA0) * np.sin(phA0), np.cos(thA0)], axis=-1)
    X_c0[:, 0, 0, 0] = X_c0[:, 0, 1, 1] = -0.6
    X_c0[:, 0, 2, 2] = X_c0[:, 0, 3, 3] = +0.6
    P_c0[:, 0, 0, 0] = P_c0[:, 0, 1, 1] = +1.0
    P_c0[:, 0, 2, 2] = P_c0[:, 0, 3, 3] = -1.0
    for a in range(3):
        X_c0[:, a, :2, :2] += (0.25 * uA[:, a])[:, None, None] * SX[None, :, :]
        P_c0[:, a, :2, :2] += (0.25 * uA[:, a])[:, None, None] * SY[None, :, :]
        X_c0[:, a, 2:, 2:] += (-0.25 * uA[:, a])[:, None, None] * SX[None, :, :]
        P_c0[:, a, 2:, 2:] += (-0.25 * uA[:, a])[:, None, None] * SY[None, :, :]
    seeds = rng_b.normal(scale=0.05, size=n_coll) + 1j * rng_b.normal(scale=0.05, size=n_coll)
    X_c0[:, 1, :2, 2:] = seeds[:, None, None] * I2[None, :, :]
    X_c0[:, 1, 2:, :2] = np.conj(seeds)[:, None, None] * I2[None, :, :]

    X_cf, P_cf = _stormer_verlet_batch(X_c0, P_c0, math.sqrt(0.6), 1.0, 0.02, 40)
    mean_link_amp = float(
        np.mean(np.linalg.norm(X_cf[:, 1, :2, 2:], axis=(1, 2)) + np.linalg.norm(X_cf[:, 2, :2, 2:], axis=(1, 2)))
    )
    vA = np.real(np.einsum("ij,naji->na", SY, P_cf[:, :, :2, :2]))
    vB = np.real(np.einsum("ij,naji->na", SY, P_cf[:, :, 2:, 2:]))
    nA = vA / np.maximum(np.linalg.norm(vA, axis=-1, keepdims=True), 1e-12)
    nB = vB / np.maximum(np.linalg.norm(vB, axis=-1, keepdims=True), 1e-12)
    E_cl = {}
    for ia, thA in enumerate(A_angles):
        sA = np.where(nA @ np.array([math.sin(thA), 0.0, math.cos(thA)]) >= 0.0, 1.0, -1.0)
        for ib, thB in enumerate(B_angles):
            sB = np.where(nB @ np.array([math.sin(thB), 0.0, math.cos(thB)]) >= 0.0, 1.0, -1.0)
            E_cl[(ia, ib)] = float(np.mean(sA * sB))
    S_classical_coll = abs(E_cl[(0, 0)] - E_cl[(0, 1)] + E_cl[(1, 0)] + E_cl[(1, 1)])
    assert mean_link_amp > 0.05 and S_classical_coll <= 2.0 + 1e-12

    x1s, x2s, p1s, p2s, gs, es = sp.symbols("x1 x2 p1 p2 g eps", real=True)
    V_BO = sp.Rational(1, 2) * gs**2 * es**2 * (x1s - x2s) ** 2
    F1_a = -gs**2 * es**2 * (x1s - x2s)
    bo_liouville_res = int(
        sp.simplify(F1_a + sp.diff(V_BO, x1s)) != 0
        or sp.simplify(sp.diff(p1s, x1s) + sp.diff(p2s, x2s) + sp.diff(F1_a, p1s)) != 0
    )
    assert bo_liouville_res == 0

    # Bridge 5B: Reducible N=2 KL plateau vs Chaotic N=4 exponential Born relaxation
    def kl_div(p: np.ndarray, q: np.ndarray) -> float:
        m = p > 1e-15
        return float(np.sum(p[m] * np.log(p[m] / np.maximum(q[m], 1e-30))))

    psi2_f = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.complex128)
    p2_n = np.array([0.45, 0.05, 0.05, 0.45], dtype=np.float64)
    H_red = 0.7 * np.kron(SX, SX) + 0.4 * np.kron(SZ, SZ)
    ps_c, pv_c = psi2_f.copy(), p2_n.copy()
    for _ in range(20):
        ps_c, pv_c, _ = _expm_bell_bohm_propagate(ps_c, pv_c, lambda _t, H=H_red: H, 0.25, 12)
    kl_red_final = kl_div(pv_c, np.abs(ps_c) ** 2)
    assert kl_red_final > 0.20

    A_gue = rng_b.normal(size=(16, 16)) + 1j * rng_b.normal(size=(16, 16))
    H_ch = 0.5 * (A_gue + A_gue.conj().T) / 4.0
    psi4 = rng_b.normal(size=16) + 1j * rng_b.normal(size=16)
    psi4 /= np.linalg.norm(psi4)
    p4 = np.full(16, 0.15 / 15.0)
    p4[0] = 0.85
    kl_prev = kl_div(p4, np.abs(psi4) ** 2)
    n_kl_viol = 0
    for _ in range(30):
        psi4, p4, _ = _expm_bell_bohm_propagate(psi4, p4, lambda _t, H=H_ch: H, 0.5, 20)
        kl_now = kl_div(p4, np.abs(psi4) ** 2)
        if kl_now > kl_prev + 1e-6:
            n_kl_viol += 1
        kl_prev = kl_now
    assert n_kl_viol == 0 and kl_prev < 1e-4

    # Benchmark A: Stretched H2 (STO-3G) & 6-term Hylleraas Parahelium (DIAGNOSTIC_COMPARISON_MODEL)
    sto3g_a = np.array([0.109818, 0.405771, 2.22766])
    sto3g_d = np.array([0.444635, 0.535328, 0.154329])

    def boys0(x: float) -> float:
        return 1.0 - x / 3.0 + x * x / 10.0 if x < 1e-10 else 0.5 * math.sqrt(math.pi / x) * math.erf(math.sqrt(x))

    def h2_rhf_fci(R_bohr: float) -> Tuple[float, float]:
        co = sto3g_d * ((2.0 * sto3g_a / math.pi) ** 0.75)
        centers = [0.0, R_bohr]
        S = np.zeros((2, 2))
        Hc = np.zeros((2, 2))
        for p in range(2):
            for q in range(2):
                Rpq2 = (centers[p] - centers[q]) ** 2
                for i in range(3):
                    for j in range(3):
                        ai, aj = sto3g_a[i], sto3g_a[j]
                        g = ai + aj
                        mu = ai * aj / g
                        Pc = (ai * centers[p] + aj * centers[q]) / g
                        ov = co[i] * co[j] * ((math.pi / g) ** 1.5) * math.exp(-mu * Rpq2)
                        S[p, q] += ov
                        Hc[p, q] += ov * mu * (3.0 - 2.0 * mu * Rpq2)
                        for Rc in centers:
                            Hc[p, q] -= co[i] * co[j] * (2.0 * math.pi / g) * math.exp(-mu * Rpq2) * boys0(g * (Pc - Rc) ** 2)
        eri = np.zeros((2, 2, 2, 2))
        for p in range(2):
            for q in range(2):
                Rpq2 = (centers[p] - centers[q]) ** 2
                for r in range(2):
                    for s in range(2):
                        Rrs2 = (centers[r] - centers[s]) ** 2
                        val = 0.0
                        for i in range(3):
                            for j in range(3):
                                g1 = sto3g_a[i] + sto3g_a[j]
                                P1 = (sto3g_a[i] * centers[p] + sto3g_a[j] * centers[q]) / g1
                                c1 = co[i] * co[j] * math.exp(-(sto3g_a[i] * sto3g_a[j] / g1) * Rpq2)
                                for k in range(3):
                                    for l in range(3):
                                        g2 = sto3g_a[k] + sto3g_a[l]
                                        P2 = (sto3g_a[k] * centers[r] + sto3g_a[l] * centers[s]) / g2
                                        c2 = co[k] * co[l] * math.exp(-(sto3g_a[k] * sto3g_a[l] / g2) * Rrs2)
                                        val += c1 * c2 * (2.0 * (math.pi**2.5) / (g1 * g2 * math.sqrt(g1 + g2))) * boys0(
                                            (g1 * g2 / (g1 + g2)) * (P1 - P2) ** 2
                                        )
                        eri[p, q, r, s] = val
        C = np.array(
            [[1.0 / math.sqrt(2.0 * (1.0 + S[0, 1])), 1.0 / math.sqrt(2.0 * (1.0 - S[0, 1]))],
             [1.0 / math.sqrt(2.0 * (1.0 + S[0, 1])), -1.0 / math.sqrt(2.0 * (1.0 - S[0, 1]))]]
        )
        h_mo = C.T @ Hc @ C
        eri_mo = np.einsum("pi,qj,rk,sl,pqrs->ijkl", C, C, C, C, eri)
        E_nuc = 1.0 / R_bohr
        E_rhf = 2.0 * h_mo[0, 0] + eri_mo[0, 0, 0, 0] + E_nuc
        H_ci = np.array([[2.0 * h_mo[0, 0] + eri_mo[0, 0, 0, 0], eri_mo[0, 1, 0, 1]], [eri_mo[0, 1, 0, 1], 2.0 * h_mo[1, 1] + eri_mo[1, 1, 1, 1]]])
        return float(E_rhf), float(np.linalg.eigvalsh(H_ci)[0]) + E_nuc

    E_rhf_6, E_fci_6 = h2_rhf_fci(6.0 * 1.889726125)
    E_2H = h2_rhf_fci(20.0)[1]
    h2_rhf_err = E_rhf_6 - E_2H
    h2_fci_err = abs(E_fci_6 - E_2H)
    assert h2_rhf_err > 0.25 and h2_fci_err < 1e-4

    # 6-term Hylleraas Parahelium
    sh, th_h, uh = sp.symbols("s t u", positive=True)
    basis_h = [sp.Integer(1), uh, th_h**2, sh, uh**2, sh * uh]
    nb_h = len(basis_h)
    S_h, T_h, V_h = np.zeros((nb_h, nb_h)), np.zeros((nb_h, nb_h)), np.zeros((nb_h, nb_h))

    def int_stu(expr) -> float:
        tot = 0.0
        for (ps, pt, pu), coeff in sp.expand(expr).as_poly(sh, th_h, uh).terms():
            if pt % 2 == 0:
                tot += float(coeff) * math.factorial(ps + pt + pu + 2) / ((pt + 1) * (pt + pu + 2))
        return tot

    for i in range(nb_h):
        fi = basis_h[i]
        fis, fit, fiu = sp.diff(fi, sh) - sp.Rational(1, 2) * fi, sp.diff(fi, th_h), sp.diff(fi, uh)
        for j in range(i, nb_h):
            fj = basis_h[j]
            fjs, fjt, fju = sp.diff(fj, sh) - sp.Rational(1, 2) * fj, sp.diff(fj, th_h), sp.diff(fj, uh)
            S_h[i, j] = S_h[j, i] = int_stu(uh * (sh**2 - th_h**2) * fi * fj)
            T_h[i, j] = T_h[j, i] = int_stu(
                uh * (sh**2 - th_h**2) * (fis * fjs + fit * fjt + fiu * fju)
                + sh * (uh**2 - th_h**2) * (fis * fju + fiu * fjs)
                + th_h * (sh**2 - uh**2) * (fit * fju + fiu * fjt)
            )
            V_h[i, j] = V_h[j, i] = int_stu((-8 * sh * uh + (sh**2 - th_h**2)) * fi * fj)
    best_E_he = min(float(eigh(kv * kv * T_h + kv * V_h, S_h, eigvals_only=True)[0]) for kv in np.linspace(3.4, 4.0, 31))
    dE_corr_he = best_E_he - (-2.86168)
    he_corr_rel_err = abs(dE_corr_he - (-2.903724377 - (-2.86168))) / abs(-2.903724377 - (-2.86168))
    assert he_corr_rel_err < 0.01

    return {
        "passed_all_assertions": True,
        "nogo_ids_closed": ("NG-IV.76", "NG-IV.77"),
        "bell_bohm_model_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "rk4_p12": rk4_p12,
        "rk4_p23": rk4_p23,
        "chsh_4timings_max_S_err": max_S_ode_err,
        "chsh_4timings_max_sig": max_sig_ode,
        "chsh_4timings_max_eq_drift": max_eq_ode,
        "chsh_mc_abs_S": S_mc,
        "chsh_mc_max_sig": sig_mc,
        "ghz_M_ode": M_ghz,
        "ghz_S_BC_Zcut": S_bc_Zcut,
        "ghz_S_BC_Xtwist": S_bc_Xtwist,
        "ghz_G50_max_eq_err": g50_max_err,
        "barandes_lp_indivisibility_L1": float(res_lp.fun),
        "avalanche_exp_law_err": av_err,
        "avalanche_J_ratio_N12": av_ratio_12,
        "renou_model_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "renou_T_global_err": T_glob_err,
        "renou_T_z2flip_err": T_z2_err,
        "g1_and_g7b_sympy_res": g1_res,
        "g2_1m_seam_P_leak": P_leak_1m,
        "g2_4km_seam_vis_loss": vis_loss_4km,
        "g6a_fdt_swamp_ratio": fdt_swamp_ratio,
        "g7_local_flux_rel_err": g7_local_rel_err,
        "g7_global_rays_captured": n_captured,
        "g7_global_max_upstream_dx": max_up_dx,
        "g8_jacobi_cm_res": jacobi_res,
        "g8_fein_V_th_10um": V_th_10um,
        "bridge5a_mean_link_amp": mean_link_amp,
        "bridge5a_classical_S_CHSH": S_classical_coll,
        "bridge5a_bo_liouville_res": bo_liouville_res,
        "bridge5b_N2_reducible_kl_final": kl_red_final,
        "bridge5b_N4_chaotic_kl_final": kl_prev,
        "bridge5b_N4_kl_violations": n_kl_viol,
        "chemistry_model_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "h2_R6A_rhf_err_Ha": h2_rhf_err,
        "h2_R6A_fci_err_Ha": h2_fci_err,
        "parahelium_E_Ha": best_E_he,
        "parahelium_dE_corr_Ha": dE_corr_he,
        "parahelium_corr_rel_err": he_corr_rel_err,
    }
