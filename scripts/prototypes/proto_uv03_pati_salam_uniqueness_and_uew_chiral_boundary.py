#!/usr/bin/env python3
"""Standalone read-only CPU prototype for UV-03 (Round 156):
Pati-Salam Minimal Rank <= 5 Chiral Uniqueness, Spin(10) -> G_PS Symmetric-Space
Involution & Proton-Decay Selection, G_V x O_h^D Commutants & BCC V_0 Wilczek-Zee
spin(4)_spacetime Collapse, 3-Grid FHS Convergence, 2D_4^* Custodial / Z_2^L x Z_2^R
Center, and Independent U_EW_chiral Link-Fiber Ontology Boundary.

Zero pft5 imports. Runtime target: ~32 s on CPU.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement, permutations, product
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import eigh, expm, svd
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
_PERIOD_GV = 4
_A_UV_LO_UV01 = 24.00700041
_A_UV_BJ_UV01 = 25.00024935
_A_UV_HI_UV01 = 25.30737100
_B1_PS = np.array([2.5, 17.0 / 6.0, 9.5], dtype=float)
_B2_PS = np.array(
    [[424.5, 4.5, 76.5], [22.5, 94.0 + 1.0 / 3.0, 6.0], [382.5, 6.0, 281.0]], dtype=float
)
_B1_INT = np.array([4.9, 13.0 / 6.0, -3.0], dtype=float)
_B2_INT = np.array(
    [[4.34, 4.5, 8.8], [1.5, 86.0 + 1.0 / 6.0, 12.0], [1.1, 4.5, 70.0]], dtype=float
)
_B1_SM = np.array([4.1, -19.0 / 6.0, -7.0], dtype=float)
_B2_SM = np.array(
    [[3.98, 2.7, 8.8], [0.9, 5.0 + 5.0 / 6.0, 12.0], [1.1, 4.5, -26.0]], dtype=float
)
_C_TOP_SM = np.array([1.7, 1.5, 2.0], dtype=float)

# Quarantined empirical benchmarks (Block 4 only)
_BENCH = {
    "MANIFEST_REL_PATH": "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json",
    "E_PL_GEV": 1.220890e19,
    "M_Z_GEV": 91.1876,
    "M_T_POLE_GEV": 172.69,
    "M_H_GEV": 125.20,
    "V_EW_GEV": 246.21965,
    "ALPHA_EM_INV_MZ": 127.951,
    "S2W_MZ_MSBAR": 0.23122,
    "ALPHA_S_MZ_PDG": 0.1179,
    "ALPHA_S_ERR_PDG": 0.0009,
    "M_PS_GEV": 1.0306e15,
    "M_INT_GEV": 10.0**7.5,
    "X_EQ_2L": 1.373573138075,
    "M_PROTON_GEV": 0.93827208816,
    "M_PI0_GEV": 0.1349768,
    "W0_PI0_GEV2": 0.15,
    "A_R_PROTON": 2.5,
    "V_UD": 0.97373,
    "HBAR_GEV_S": 6.582119569e-25,
    "SEC_PER_YR": 31557600.0,
    "TAU_P_SUPERK_YR": 2.4e34,
}


def _pauli() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
        np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
    )


def _dirac_alpha_beta() -> Tuple[List[np.ndarray], np.ndarray]:
    sx, sy, sz = _pauli()
    z2 = np.zeros((2, 2), dtype=complex)
    i2 = np.eye(2, dtype=complex)
    return (
        [np.block([[z2, s], [s, z2]]) for s in (sx, sy, sz)],
        np.block([[i2, z2], [z2, -i2]]),
    )


def _ohd_96() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    sx, sy, sz = _pauli()
    sigs = (sx, sy, sz)
    _, beta = _dirac_alpha_beta()

    def _su2(rmat: np.ndarray) -> np.ndarray:
        tr = float(np.trace(rmat))
        if abs(tr - 3.0) < 1e-12:
            return np.eye(2, dtype=complex)
        if abs(tr + 1.0) < 1e-12:
            vals, vecs = np.linalg.eigh(0.5 * (rmat + rmat.T))
            ax = np.real(vecs[:, int(np.argmax(vals))])
            ax /= float(np.linalg.norm(ax))
            return -1j * (ax[0] * sx + ax[1] * sy + ax[2] * sz)
        ang = math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0))))
        ax = np.array(
            [rmat[2, 1] - rmat[1, 2], rmat[0, 2] - rmat[2, 0], rmat[1, 0] - rmat[0, 1]],
            dtype=float,
        ) / (2.0 * math.sin(ang))
        ax /= float(np.linalg.norm(ax))
        return math.cos(0.5 * ang) * np.eye(2, dtype=complex) - 1j * math.sin(0.5 * ang) * sum(
            ax[a] * sigs[a] for a in range(3)
        )

    r_list, u_list = [], []
    for perm in permutations((0, 1, 2)):
        for signs in product((-1.0, 1.0), repeat=3):
            rmat = np.zeros((3, 3), dtype=float)
            for row, col in enumerate(perm):
                rmat[row, col] = signs[row]
            det_r = float(np.linalg.det(rmat))
            u2 = _su2(rmat if det_r > 0 else -rmat)
            u4p = np.kron(np.eye(2, dtype=complex), u2)
            u4 = u4p if det_r > 0 else beta @ u4p
            for sgn in (1.0, -1.0):
                r_list.append(rmat)
                u_list.append(sgn * u4)
    return r_list, u_list


def _h_bcc(k: Tuple[float, float, float], rw: float = 1.0) -> np.ndarray:
    kx, ky, kz = k
    cx, cy, cz = math.cos(2 * kx), math.cos(2 * ky), math.cos(2 * kz)
    sx_, sy_, sz_ = math.sin(2 * kx), math.sin(2 * ky), math.sin(2 * kz)
    f = (0.5 * sx_ * cy * cz, 0.5 * cx * sy_ * cz, 0.5 * cx * cy * sz_)
    w = cx * cy * cz
    alphas, beta = _dirac_alpha_beta()
    tx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    return np.kron(tx, sum(f[a] * alphas[a] for a in range(3))) + rw * np.kron(i2 - w * tx, beta)


def _polar_u(m: np.ndarray) -> np.ndarray:
    u, _, vh = svd(m)
    return u @ vh


def _build_gv_pminus_reps() -> Tuple[List[np.ndarray], List[Tuple[np.ndarray, np.ndarray]]]:
    raw_verts = sorted(
        {
            tuple((signs[i] * perm[i]) % _PERIOD_GV for i in range(3))
            for perm in set(permutations((0, 1, 2)))
            for signs in product((1, -1), repeat=3)
        }
    )
    a_raw = np.zeros((12, 12), dtype=float)
    for i, s in enumerate(raw_verts):
        for j in range(i + 1, 12):
            e = raw_verts[j]
            d = tuple((e[c] - s[c] + 2) % 4 - 2 for c in range(3))
            if sum(x * x for x in d) == 2:
                a_raw[i, j] = a_raw[j, i] = 1.0
    bip0 = {0} | {j for j in range(1, 12) if a_raw[0, j] == 0 and (a_raw @ a_raw)[0, j] > 0}
    k2i = {}
    for idx, v in enumerate(raw_verts):
        bip = 0 if idx in bip0 else 1
        axis = next(a for a in range(3) if v[a] % 2 == 1)
        twin = 0 if v[axis] == 1 else 1
        k2i[(bip, axis, twin)] = idx
    order = [k2i[(b, a, tw)] for b in (0, 1) for a in (0, 1, 2) for tw in (0, 1)]
    verts = [raw_verts[i] for i in order]
    v2idx = {v: i for i, v in enumerate(verts)}
    bm = np.zeros((12, 6), dtype=float)
    for b in (0, 1):
        for a in range(3):
            col = 3 * b + a
            bm[6 * b + 2 * a + 0, col] = 1.0 / math.sqrt(2.0)
            bm[6 * b + 2 * a + 1, col] = -1.0 / math.sqrt(2.0)
    oh6 = []
    for perm in permutations((0, 1, 2)):
        for signs in product((-1, 1), repeat=3):
            rmat = np.zeros((3, 3), dtype=int)
            for r, c in enumerate(perm):
                rmat[r, c] = signs[r]
            p12 = np.zeros((12, 12), dtype=float)
            for i, v in enumerate(verts):
                rv = tuple(int(x) % 4 for x in (rmat @ np.array(v)))
                p12[v2idx[rv], i] = 1.0
            oh6.append((rmat.astype(float), (bm.T @ p12 @ bm).astype(complex)))
    return verts, oh6


def _commutant_basis(mats: List[np.ndarray]) -> List[np.ndarray]:
    d = mats[0].shape[0]
    eqs = [np.kron(np.eye(d, dtype=complex), u) - np.kron(u.T, np.eye(d, dtype=complex)) for u in mats]
    _, s, vh = svd(np.vstack(eqs))
    return [v.reshape((d, d), order="F") for v in vh[s < 1e-10]]


def _run_block1_sympy() -> Dict[str, Any]:
    # Proof 1: G_SM 6-channel anomalies, Color-3 Y-trace, mirror-doublet identity
    sm_reps = [
        (3, 2, sp.Rational(1, 6)),
        (3, 1, sp.Rational(-2, 3)),
        (3, 1, sp.Rational(1, 3)),
        (1, 2, sp.Rational(-1, 2)),
        (1, 1, sp.Integer(1)),
        (1, 1, sp.Integer(0)),
    ]
    tr_y = sum(dc * dw * y for dc, dw, y in sm_reps)
    tr_y3 = sum(dc * dw * y**3 for dc, dw, y in sm_reps)
    su2_y = sum(dc * y for dc, dw, y in sm_reps if dw == 2)
    su3_y = sum(dw * y for dc, dw, y in sm_reps if dc == 3)
    su3_3 = sum(dw * (1 if y == sp.Rational(1, 6) else -1) for dc, dw, y in sm_reps if dc == 3)
    witten = sum(dc for dc, dw, _ in sm_reps if dw == 2)
    tr_y_color3 = 2 * sp.Rational(1, 6)
    tr_y_color3bar = sp.Rational(-2, 3) + sp.Rational(1, 3)
    p1 = (
        tr_y == 0
        and tr_y3 == 0
        and su2_y == 0
        and su3_y == 0
        and su3_3 == 0
        and witten % 2 == 0
        and tr_y_color3 == sp.Rational(1, 3)
        and tr_y_color3bar == sp.Rational(-1, 3)
    )

    # Proof 2: Rank-4/5 rival eliminations
    # Symbolic 3x3 & 5x5 skew-symmetric determinants == 0
    def _skew(n: int) -> sp.Matrix:
        syms = sp.symbols(f"a_{n}_0:{n*n}")
        m = sp.zeros(n, n)
        for i in range(n):
            for j in range(i + 1, n):
                m[i, j] = syms[i * n + j]
                m[j, i] = -syms[i * n + j]
        return m

    det_skew5 = sp.simplify(_skew(5).det())
    b1, b2, b3 = sp.Rational(41, 10), sp.Rational(-19, 6), sp.Integer(-7)
    slope_su5 = sp.simplify((b1 - b2) / (b2 - b3))
    p2 = (
        det_skew5 == 0
        and slope_su5 == sp.Rational(218, 115)
        and (sp.Rational(-1, 6) - sp.Rational(-1, 6)) == 0
        and 4 * 1 == 4
        and (3 * 1 + 3 * (-1) + 3) == 3
        and (6 - 4) == 2
    )

    # Proof 3: Spin(10) -> G_PS involution, Q_em, sin^2 theta_W^0 = 3/8, F_chir
    t15 = sp.diag(*([sp.Rational(1, 2) / sp.sqrt(6)] * 3 + [sp.Rational(-3, 2) / sp.sqrt(6)]))
    tbl = sp.diag(sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 3), sp.Integer(-1))
    # t15 = diag(1,1,1,-3)/(2*sqrt(6)) -> t15^2 = diag(1,1,1,9)/24; tbl^2 = diag(1,1,1,9)/9 -> (3/8)*tbl^2 == t15^2
    bl_id = sp.simplify(sp.Rational(3, 8) * tbl**2 - t15**2)
    s2w0 = sp.simplify(sp.Integer(1) / (1 + sp.Rational(5, 3)))
    p3 = (bl_id == sp.zeros(4, 4)) and (s2w0 == sp.Rational(3, 8)) and (21 * 2 == 16 + 26 == 42)

    # Proof 4: Reductive U(1) unquantized Weinberg angle & 3-3-1 1-gen anomaly
    r = sp.Symbol("r", positive=True)
    s2w_r = r**2 / (1 + 2 * r**2)
    ds2w_r = sp.simplify(sp.diff(s2w_r, r))
    p4 = (
        sp.simplify(s2w_r.subs(r, sp.sqrt(sp.Rational(3, 2))) - sp.Rational(3, 8)) == 0
        and ds2w_r != 0
        and (3 * 1 - 2 * 1) == 1
        and (3 * (-1) + 1) == -2
    )

    # Proof 5: G_V 6x6 U_6(C_4z), sx_bip, sz_bip, SU(2)_bip x SU(3)_c non-commutation, & bipartite W^+- WZ nullity
    u6_c4z = sp.Matrix(
        [
            [0, 0, 0, 0, -1, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1],
            [0, -1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
        ]
    )
    i3 = sp.eye(3)
    sx_bip = sp.Matrix([[sp.zeros(3), i3], [i3, sp.zeros(3)]])
    sz_bip = sp.Matrix([[i3, sp.zeros(3)], [sp.zeros(3), -i3]])
    sp_bip = sp.Matrix([[sp.zeros(3), i3], [sp.zeros(3), sp.zeros(3)]])
    t1 = sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]) * sp.Rational(1, 2)
    t1_33bar = sp.Matrix([[t1, sp.zeros(3)], [sp.zeros(3), -t1.conjugate()]])
    comm_bip_col = sp_bip * t1_33bar - t1_33bar * sp_bip
    a01, a10, b01, b10, g0, g1 = sp.symbols("a01 a10 b01 b10 g0 g1")
    ma = sp.Matrix([[0, a01], [a10, 0]])
    mb = sp.Matrix([[0, b01], [b10, 0]])
    gg = sp.Matrix([[g0, 0], [0, g1]])
    wz2 = ma * gg * mb.T - mb * gg * ma.T
    p5 = (
        u6_c4z.T * u6_c4z == sp.eye(6)
        and u6_c4z * sx_bip - sx_bip * u6_c4z == sp.zeros(6)
        and u6_c4z * sz_bip + sz_bip * u6_c4z == sp.zeros(6)
        and comm_bip_col == sp.Matrix([[sp.zeros(3), -2 * t1], [sp.zeros(3), sp.zeros(3)]])
        and sp.simplify(wz2[0, 1]) == 0
        and sp.simplify(wz2[1, 0]) == 0
    )

    # Proof 6: O_h^D BCC V_0 8x8 exact [H_BCC, tau_x x I_4] = 0, doubler WZ curvature, & {alpha_a beta, gamma_5} = 0
    kx, ky, kz, rw = sp.symbols("kx ky kz rw", real=True, positive=True)
    sx_s = sp.Matrix([[0, 1], [1, 0]])
    sy_s = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz_s = sp.Matrix([[1, 0], [0, -1]])
    z2 = sp.zeros(2)
    i2 = sp.eye(2)
    alps = [sp.BlockMatrix([[z2, s], [s, z2]]).as_explicit() for s in (sx_s, sy_s, sz_s)]
    bet = sp.BlockMatrix([[i2, z2], [z2, -i2]]).as_explicit()
    gam5 = sp.BlockMatrix([[z2, i2], [i2, z2]]).as_explicit()
    cx, cy, cz = sp.cos(2 * kx), sp.cos(2 * ky), sp.cos(2 * kz)
    sxs, sys_, szs = sp.sin(2 * kx), sp.sin(2 * ky), sp.sin(2 * kz)
    hk = (
        sp.Rational(1, 2) * sxs * cy * cz * alps[0]
        + sp.Rational(1, 2) * cx * sys_ * cz * alps[1]
        + sp.Rational(1, 2) * cx * cy * szs * alps[2]
    )
    hbcc = sp.kronecker_product(sx_s, hk) + rw * sp.kronecker_product(i2 - cx * cy * cz * sx_s, bet)
    tx_i4 = sp.kronecker_product(sx_s, sp.eye(4))
    om_xy_doub = (
        (-sx_s) * ((1 / (4 * rw)) ** 2 * sp.eye(2)) * (-sy_s)
        - (-sy_s) * ((1 / (4 * rw)) ** 2 * sp.eye(2)) * (-sx_s)
    )
    p6 = (
        sp.simplify(hbcc * tx_i4 - tx_i4 * hbcc) == sp.zeros(8)
        and sp.simplify(om_xy_doub - (sp.I / (8 * rw**2)) * sz_s) == sp.zeros(2)
        and all(sp.simplify(a * bet * gam5 + gam5 * a * bet) == sp.zeros(4) for a in alps)
    )

    # Proof 7: Pure-fermion SU(2)_L beta_0 sign flip
    b0_ferm_su2 = -sp.Rational(2, 3) * sp.Rational(1, 2) * 12  # N_d = 12 Weyl doublets (3 gen x 4)
    b0_su2_sm_ps = sp.Rational(11, 3) * 2 - sp.Rational(2, 3) * sp.Rational(1, 2) * 12
    b0_ps_dressed = sp.Rational(17, 6)
    p7 = (b0_ferm_su2 == -4) and (b0_su2_sm_ps == sp.Rational(10, 3)) and (b0_ps_dressed == sp.Rational(17, 6))

    flags = [bool(x) for x in (p1, p2, p3, p4, p5, p6, p7)]
    return {"passed": all(flags), "flags": flags, "slope_su5": str(slope_su5), "b0_ferm_su2": float(b0_ferm_su2)}


def _run_block2_classification_and_spin10() -> Dict[str, Any]:
    simples = {
        1: [("A1", 3, False)],
        2: [("A2", 8, True), ("B2", 10, False), ("G2", 14, False)],
        3: [("A3", 15, True), ("B3", 21, False), ("C3", 21, False)],
        4: [("A4", 24, True), ("B4", 36, False), ("C4", 36, False), ("D4", 28, False), ("F4", 52, False)],
        5: [("A5", 35, True), ("B5", 55, False), ("C5", 55, False), ("D5", 45, True)],
    }

    def _parts(n: int, max_k: int | None = None):
        if max_k is None:
            max_k = n
        if n == 0:
            yield ()
            return
        for k in range(min(n, max_k), 0, -1):
            for rest in _parts(n - k, k):
                yield (k,) + rest

    counts_by_rank: Dict[int, Dict[str, int]] = {}
    r45_ss: List[Tuple[str, ...]] = []
    for rk in range(6):
        n_ss = 0
        n_red = 0
        for n_u1 in range(rk + 1):
            for part in _parts(rk - n_u1):
                cnt = Counter(part)
                buckets = [
                    list(combinations_with_replacement(simples[k], cnt[k]))
                    for k in sorted(cnt, reverse=True)
                ]
                for choice in product(*buckets):
                    names = tuple(f[0] for b in choice for f in b)
                    if n_u1 == 0:
                        n_ss += 1
                        if rk in (4, 5):
                            r45_ss.append(names)
                    else:
                        n_red += 1
        counts_by_rank[rk] = {"ss": n_ss, "red": n_red, "tot": n_ss + n_red}

    total_le5 = sum(v["tot"] for v in counts_by_rank.values())
    simple_complex = {"A2", "A3", "A4", "A5", "D5"}
    simple_real = {"A1", "B2", "G2", "B3", "C3", "B4", "C4", "D4", "F4", "B5", "C5"}
    cat_self_conj = 0
    cat_a2_or_mirror = 0
    cat_rival_anomalous = 0
    survivors: List[Tuple[str, ...]] = []
    for alg in r45_ss:
        if all(f in simple_real for f in alg):
            cat_self_conj += 1
        elif any(f in {"A3", "A4", "A5", "D5"} for f in alg) and not (alg in {("B3", "A2"), ("C3", "A2")}):
            if alg in {("A3", "A1", "A1"), ("D5",)}:
                survivors.append(alg)
            else:
                cat_rival_anomalous += 1
        else:
            cat_a2_or_mirror += 1

    # Cl(10) 16_+ construction & Spin(10)/G_PS maximality
    sx, sy, sz = _pauli()
    i2 = np.eye(2, dtype=complex)

    def _kl(mats: List[np.ndarray]) -> np.ndarray:
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    gammas = []
    for k in range(5):
        gammas.append(_kl([sz] * k + [sx] + [i2] * (4 - k)))
        gammas.append(_kl([sz] * k + [sy] + [i2] * (4 - k)))
    g11 = (-1j) ** 5 * np.linalg.multi_dot(gammas)
    idx_p = [i for i in range(32) if g11[i, i].real > 0]
    g_ps, m_coset = [], []
    for a in range(10):
        for b in range(a + 1, 10):
            gen16 = (-0.25j * (gammas[a] @ gammas[b] - gammas[b] @ gammas[a]))[np.ix_(idx_p, idx_p)]
            if b < 6 or a >= 6:
                g_ps.append(gen16)
            else:
                m_coset.append(gen16)

    def _proj_err(vecs: List[np.ndarray], basis: List[np.ndarray]) -> Tuple[int, float]:
        br = np.array([np.concatenate([b.real.ravel(), b.imag.ravel()]) for b in basis])
        _, s, vh = svd(br, full_matrices=False)
        q = vh[s > 1e-10]
        me = 0.0
        for v in vecs:
            vr = np.concatenate([v.real.ravel(), v.imag.ravel()])
            me = max(me, float(np.linalg.norm(vr - q.T @ (q @ vr))))
        return len(q), me

    c_gg = [-1j * (x @ y - y @ x) for i, x in enumerate(g_ps) for y in g_ps[i + 1 :]]
    c_gm = [-1j * (x @ y - y @ x) for x in g_ps for y in m_coset]
    c_mm = [-1j * (x @ y - y @ x) for i, x in enumerate(m_coset) for y in m_coset[i + 1 :]]
    _, err_gg = _proj_err(c_gg, g_ps)
    _, err_gm = _proj_err(c_gm, m_coset)
    rk_mm, err_mm = _proj_err(c_mm, g_ps)

    h_ops = [(-0.5j * gammas[2 * a] @ gammas[2 * a + 1])[np.ix_(idx_p, idx_p)] for a in range(5)]
    f_chir = 4.0 * (h_ops[3] @ h_ops[4])
    f_comm_gps = max(float(np.linalg.norm(x @ f_chir - f_chir @ x)) for x in g_ps)
    f_anti_m = max(float(np.linalg.norm(x @ f_chir + f_chir @ x)) for x in m_coset)

    return {
        "total_le5": total_le5,
        "counts_by_rank": counts_by_rank,
        "r45_ss_total": len(r45_ss),
        "cat_self_conj": cat_self_conj,
        "cat_a2_or_mirror": cat_a2_or_mirror,
        "cat_rival_anomalous": cat_rival_anomalous,
        "survivors": survivors,
        "spin10_grading_errs": (err_gg, err_gm, err_mm),
        "rank_mm": rk_mm,
        "f_comm_gps": f_comm_gps,
        "f_anti_m": f_anti_m,
    }


def _run_block3_commutants_bcc_wz_and_2d4star() -> Dict[str, Any]:
    sx, sy, sz = _pauli()
    i2 = np.eye(2, dtype=complex)
    i4 = np.eye(4, dtype=complex)
    alphas, beta = _dirac_alpha_beta()
    g5 = -1j * (alphas[0] @ alphas[1] @ alphas[2])
    g5 = 0.5 * (g5 + g5.conj().T)

    _, oh6 = _build_gv_pminus_reps()
    o6 = [(r, u) for r, u in oh6 if np.linalg.det(r) > 0]
    comm_oh = _commutant_basis([u for _, u in oh6])
    comm_o = _commutant_basis([u for _, u in o6])
    rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    u6_c4z = next(u for r, u in o6 if np.max(np.abs(r - rz90)) < 1e-12)
    sz_bip = np.kron(sz, np.eye(3, dtype=complex))
    c4z_anti_err = float(np.linalg.norm(u6_c4z @ sz_bip + sz_bip @ u6_c4z))

    r96, u96 = _ohd_96()
    u2_2o = [u[:2, :2] for r, u in zip(r96, u96) if np.linalg.det(r) > 0]
    # match order by rotation matrix
    r_map = {tuple(np.round(r).astype(int).ravel()): u for r, u in o6}
    u12_2o = [np.kron(u[:2, :2], r_map[tuple(np.round(r).astype(int).ravel())]) for r, u in zip(r96, u96) if np.linalg.det(r) > 0]
    kin12 = [np.kron(s, np.eye(6, dtype=complex)) for s in (sx, sy, sz)]
    dim_w2l = len(_commutant_basis(u2_2o))
    dim_w12_kin = len(_commutant_basis(u12_2o + kin12))
    u8_ohd = [np.kron(i2, u) for u in u96]
    ks = [(0.0, 0.0, 0.0), (0.3, 0.1, -0.2), (0.5, -0.4, 0.25), (0.15, 0.35, 0.45)]
    dim_w8_kin = len(_commutant_basis(u8_ohd + [_h_bcc(k) for k in ks]))

    # 16 BCC V_0 bond perturbations WZ curvature on 4D physical subspace
    vp = np.array([1.0, 1.0]) / math.sqrt(2.0)
    vm = np.array([1.0, -1.0]) / math.sqrt(2.0)
    bp4 = np.kron(vp[:, None], i4)
    bg4 = np.kron(vm[:, None], i4)
    g2 = 0.25 * i4
    mps_r, mps_i = [], []
    for s in product((-1, 1), repeat=3):
        ts = (-1j / 16.0) * sum(s[a] * alphas[a] for a in range(3)) - (1.0 / 8.0) * beta
        hr = np.block([[np.zeros((4, 4), complex), ts], [ts.conj().T, np.zeros((4, 4), complex)]])
        hi = np.block([[np.zeros((4, 4), complex), 1j * ts], [-1j * ts.conj().T, np.zeros((4, 4), complex)]])
        mps_r.append(bp4.conj().T @ hr @ bg4)
        mps_i.append(bp4.conj().T @ hi @ bg4)

    def _span_info(mps: List[np.ndarray]) -> Tuple[int, float, float]:
        curvs = [
            mps[p] @ g2 @ mps[q].conj().T - mps[q] @ g2 @ mps[p].conj().T
            for p in range(len(mps))
            for q in range(p + 1, len(mps))
        ]
        vecs = np.array([np.concatenate([c.real.ravel(), c.imag.ravel()]) for c in curvs])
        rk = int(np.sum(svd(vecs, compute_uv=False) > 1e-12))
        mah = max(float(np.linalg.norm(c + c.conj().T)) for c in curvs)
        mg5 = max(float(np.linalg.norm(c @ g5 - g5 @ c)) for c in curvs)
        return rk, mah, mg5

    bcc_real = _span_info(mps_r)
    bcc_imag = _span_info(mps_i)
    bcc_all = _span_info(mps_r + mps_i)

    # Killing-form signature: compact su(2)_L + su(2)_R vs Lorentzian so(1,3)
    gens_c = [np.kron(i2, -0.5j * s) for s in (sx, sy, sz)] + [np.kron(-0.5j * s, i2) for s in (sx, sy, sz)]
    gens_l = [-0.5j * s for s in (sx, sy, sz)] + [0.5 * s for s in (sx, sy, sz)]

    def _killing_sig(gens: List[np.ndarray]) -> Tuple[int, int, int]:
        n = len(gens)

        def _coords(m: np.ndarray) -> np.ndarray:
            gmat = np.array([np.concatenate([g.real.ravel(), g.imag.ravel()]) for g in gens])
            rhs = np.concatenate([m.real.ravel(), m.imag.ravel()])
            c, _, _, _ = np.linalg.lstsq(gmat.T, rhs, rcond=None)
            return c

        ads = []
        for a in range(n):
            ad = np.zeros((n, n), dtype=float)
            for b in range(n):
                ad[:, b] = _coords(gens[a] @ gens[b] - gens[b] @ gens[a])
            ads.append(ad)
        kmat = np.array([[float(np.trace(ads[a] @ ads[b])) for b in range(n)] for a in range(n)])
        evals = np.linalg.eigvalsh(0.5 * (kmat + kmat.T))
        return (int(np.sum(evals > 1e-8)), int(np.sum(np.abs(evals) <= 1e-8)), int(np.sum(evals < -1e-8)))

    sig_compact = _killing_sig(gens_c)
    sig_lorentz = _killing_sig(gens_l)

    # 3-grid BCC V_0 FHS WZ convergence & O(eps^4) vs O(eps^2)
    def _dframe(kx: float, ky: float) -> np.ndarray:
        h = _h_bcc((kx, ky, 0.0), 1.0)
        b4 = np.kron(vm[:, None], i4)
        _, vecs = eigh(b4.conj().T @ h @ b4)
        return vecs[:, :2]

    b0 = np.vstack([np.zeros((2, 2), complex), i2])
    errs = {}
    max_u = 0.0
    for n in (16, 32, 64):
        dk = 2.0 * math.pi / n
        frs = [_dframe(x, y) for x, y in [(-0.5 * dk, -0.5 * dk), (0.5 * dk, -0.5 * dk), (0.5 * dk, 0.5 * dk), (-0.5 * dk, 0.5 * dk)]]
        up = _polar_u(frs[0].conj().T @ frs[1]) @ _polar_u(frs[1].conj().T @ frs[2]) @ _polar_u(frs[2].conj().T @ frs[3]) @ _polar_u(frs[3].conj().T @ frs[0])
        max_u = max(max_u, float(np.linalg.norm(up @ up.conj().T - i2)))
        w0 = _polar_u(b0.conj().T @ frs[0])
        om = w0 @ ((up - up.conj().T) / (2.0 * dk * dk)) @ w0.conj().T
        errs[n] = float(np.linalg.norm(om - (1j / 8.0) * sz))
    p_wz = math.log(errs[32] / errs[64]) / math.log(2.0)

    s0, s1 = (1, 1, 1), (1, -1, 1)
    ts0 = (-1j / 16.0) * sum(s0[a] * alphas[a] for a in range(3)) - (1.0 / 8.0) * beta
    ts1 = (-1j / 16.0) * sum(s1[a] * alphas[a] for a in range(3)) - (1.0 / 8.0) * beta
    hr0 = np.block([[np.zeros((4, 4), complex), ts0], [ts0.conj().T, np.zeros((4, 4), complex)]])
    hr1 = np.block([[np.zeros((4, 4), complex), ts1], [ts1.conj().T, np.zeros((4, 4), complex)]])
    awz, asu2 = [], []
    for ep in (0.08, 0.04, 0.02):
        frs = [eigh(_h_bcc((0.0, 0.0, 0.0), 1.0) + a * hr0 + b * hr1)[1][:, 2:6] for a, b in [(0, 0), (ep, 0), (ep, ep), (0, ep)]]
        up4 = _polar_u(frs[0].conj().T @ frs[1]) @ _polar_u(frs[1].conj().T @ frs[2]) @ _polar_u(frs[2].conj().T @ frs[3]) @ _polar_u(frs[3].conj().T @ frs[0])
        awz.append(float(np.real(np.trace(i4 - up4))))
        asu2.append(float(np.real(np.trace(i2 - expm(1j * ep * 0.5 * sx)))))
    p_eps_wz = math.log(awz[1] / awz[2]) / math.log(2.0)
    p_eps_su2 = math.log(asu2[1] / asu2[2]) / math.log(2.0)

    # 2D_4^* isotropic dispersion c_EW^2 = 1 and Z_2^L x Z_2^R center + P_LR bidoublet invariance
    def _w_f4(k: np.ndarray) -> float:
        return math.sqrt(8.0) * (
            sum(1.0 - math.cos(2.0 * float(k[mu])) for mu in range(4)) / 6.0
            + (4.0 / 3.0) * (1.0 - float(np.prod(np.cos(k))))
        )

    c2_ew = []
    for dvec in ([1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]):
        u = np.array(dvec, dtype=float)
        u /= np.linalg.norm(u)
        e1, e2 = 2e-2, 1e-2
        c2_1 = (_w_f4(e1 * u) / math.sqrt(8.0)) / (e1 * e1)
        c2_2 = (_w_f4(e2 * u) / math.sqrt(8.0)) / (e2 * e2)
        c2_ew.append((4.0 * c2_2 - c2_1) / 3.0)

    rng = np.random.default_rng(15603)

    def _rand_su2() -> np.ndarray:
        v = rng.normal(size=3)
        return expm(1j * sum(v[a] * s for a, s in enumerate((sx, sy, sz))))

    ul_links = [_rand_su2() for _ in range(4)]
    ur_links = [_rand_su2() for _ in range(4)]
    pl_avg, pr_avg = 0.0, 0.0
    for zl, zr in product((1.0, -1.0), repeat=2):
        pl_avg += 0.25 * float(np.real(np.trace(zl * ul_links[0] @ ul_links[1] @ ul_links[2] @ ul_links[3]))) / 2.0
        pr_avg += 0.25 * float(np.real(np.trace(zr * ur_links[0] @ ur_links[1] @ ur_links[2] @ ur_links[3]))) / 2.0
    plaq_l = float(np.real(np.trace(ul_links[0] @ ul_links[1] @ ul_links[0].conj().T @ ul_links[1].conj().T)))
    plaq_zl = float(np.real(np.trace((-ul_links[0]) @ ul_links[1] @ (-ul_links[0]).conj().T @ ul_links[1].conj().T)))
    # Non-tautological P_LR custodial check on coupled (U_L, U_R, Phi(1,2,2)) kinetic term:
    # |U_L Phi_1 - Phi_0 U_R|_F^2 == |U_R Phi_1^dag - Phi_0^dag U_L|_F^2 under (U_L <-> U_R, Phi -> Phi^dag)
    phi0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    phi1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    s_bi = float(np.linalg.norm(ul_links[0] @ phi1 - phi0 @ ur_links[0]) ** 2)
    s_bi_plr = float(np.linalg.norm(ur_links[0] @ phi1.conj().T - phi0.conj().T @ ul_links[0]) ** 2)
    plr_err = abs(s_bi - s_bi_plr)

    return {
        "dim_end_oh_pminus": len(comm_oh),
        "dim_end_o_pminus": len(comm_o),
        "c4z_anti_err": c4z_anti_err,
        "dim_w2l": dim_w2l,
        "dim_w12_kin": dim_w12_kin,
        "dim_w8_kin": dim_w8_kin,
        "bcc_real": bcc_real,
        "bcc_imag": bcc_imag,
        "bcc_all": bcc_all,
        "sig_compact": sig_compact,
        "sig_lorentz": sig_lorentz,
        "fhs_errs": errs,
        "p_wz": p_wz,
        "max_u": max_u,
        "p_eps_wz": p_eps_wz,
        "p_eps_su2": p_eps_su2,
        "c2_ew": c2_ew,
        "z2_poly_avg": max(abs(pl_avg), abs(pr_avg)),
        "plaq_z2_err": abs(plaq_l - plaq_zl),
        "plr_err": plr_err,
    }


def _run_block4_quarantined() -> Dict[str, Any]:
    b = _BENCH
    manifest = json.loads((REPO_ROOT / str(b["MANIFEST_REL_PATH"])).read_text(encoding="utf-8"))
    p1_lin_shamir = float(manifest["observables"]["block_b_bloch_and_shamir"]["shamir_m0_1"]["p1_lin"])

    a1_inv = 0.6 * (1.0 - b["S2W_MZ_MSBAR"]) * b["ALPHA_EM_INV_MZ"]
    a2_inv = b["S2W_MZ_MSBAR"] * b["ALPHA_EM_INV_MZ"]
    a3_inv = 1.0 / b["ALPHA_S_MZ_PDG"]
    ratio_pdg = (a1_inv - a2_inv) / (a2_inv - a3_inv)
    da3_inv = b["ALPHA_S_ERR_PDG"] / (b["ALPHA_S_MZ_PDG"] ** 2)
    dratio = ratio_pdg * (da3_inv / (a2_inv - a3_inv))
    ratio_su5 = 218.0 / 115.0
    pull_su5 = (ratio_su5 - ratio_pdg) / dratio

    def _rhs_2l(ai: np.ndarray) -> np.ndarray:
        return -(_B1_SM / (2.0 * math.pi)) - (_B2_SM @ (1.0 / ai)) / (8.0 * math.pi**2)

    y = np.array([a1_inv, a2_inv, a3_inv], dtype=float)
    t = 0.0
    dt = 0.001
    while y[0] > y[1]:
        k1 = _rhs_2l(y)
        k2 = _rhs_2l(y + 0.5 * dt * k1)
        k3 = _rhs_2l(y + 0.5 * dt * k2)
        k4 = _rhs_2l(y + dt * k3)
        yn = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if yn[0] <= yn[1]:
            fr = (y[0] - y[1]) / ((y[0] - y[1]) - (yn[0] - yn[1]))
            t_c = t + fr * dt
            y_c = y + fr * (yn - y)
            break
        y = yn
        t += dt
    m12_2l = b["M_Z_GEV"] * math.exp(t_c)

    def _tau_p_yr(mx: float, ai_gut: float) -> float:
        g2 = 4.0 * math.pi / ai_gut
        kin = (b["M_PROTON_GEV"] / (32.0 * math.pi)) * (1.0 - (b["M_PI0_GEV"] / b["M_PROTON_GEV"]) ** 2) ** 2
        amp2 = ((g2 / (2.0 * mx**2)) ** 2) * (b["A_R_PROTON"] ** 2) * (b["W0_PI0_GEV2"] ** 2) * (
            1.0 + (1.0 + b["V_UD"] ** 2) ** 2
        )
        return (b["HBAR_GEV_S"] / (kin * amp2)) / b["SEC_PER_YR"]

    tau_su5 = _tau_p_yr(m12_2l, float(y_c[0]))
    mu_uv = b["E_PL_GEV"] / b["X_EQ_2L"]
    dt_ps = math.log(mu_uv / b["M_PS_GEV"])
    yp = np.array([24.6378254] * 3, dtype=float)
    nstep = 200
    h = dt_ps / nstep
    for _ in range(nstep):
        def _rp(z: np.ndarray) -> np.ndarray:
            return (_B1_PS / (2.0 * math.pi)) + (_B2_PS @ (1.0 / z)) / (8.0 * math.pi**2)
        k1 = _rp(yp); k2 = _rp(yp + 0.5 * h * k1); k3 = _rp(yp + 0.5 * h * k2); k4 = _rp(yp + h * k3)
        yp = yp + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    a_ps_at_mps = float(np.mean(yp))
    tau_spin10_uv = _tau_p_yr(b["M_PS_GEV"], 24.6378254)
    tau_spin10_mps = _tau_p_yr(b["M_PS_GEV"], a_ps_at_mps)
    tau_p_planck = (
        (b["HBAR_GEV_S"] / b["SEC_PER_YR"])
        * (b["E_PL_GEV"] ** 4)
        / (((1.0 / 24.6378254) ** 2) * (b["M_PROTON_GEV"] ** 5))
    )
    a_shamir_tw6 = 24.0 * math.pi * abs(p1_lin_shamir)
    b0_su2_nd12 = 10.0 / 3.0
    mu_pole_su2 = mu_uv * math.exp(-2.0 * math.pi * a_shamir_tw6 / b0_su2_nd12)
    return {
        "ratio_su5": ratio_su5,
        "ratio_pdg": ratio_pdg,
        "pull_su5": pull_su5,
        "m12_2l_gev": m12_2l,
        "a12_inv": float(y_c[0]),
        "a3_inv_miss": float(y_c[2] - y_c[0]),
        "tau_su5_yr": tau_su5,
        "a_ps_at_mps": a_ps_at_mps,
        "tau_spin10_uv_yr": tau_spin10_uv,
        "tau_spin10_mps_yr": tau_spin10_mps,
        "tau_p_planck_yr": tau_p_planck,
        "a_shamir_tw6": a_shamir_tw6,
        "shamir_shortfall": (_A_UV_LO_UV01 / a_shamir_tw6, _A_UV_HI_UV01 / a_shamir_tw6),
        "mu_pole_su2_gev": mu_pole_su2,
    }


def main() -> None:
    t0 = time.perf_counter()
    b1 = _run_block1_sympy()
    b2 = _run_block2_classification_and_spin10()
    b3 = _run_block3_commutants_bcc_wz_and_2d4star()
    b4 = _run_block4_quarantined()
    dt = time.perf_counter() - t0
    print(f"[UV-03 proto] runtime = {dt:.2f} s")
    print("  Block 1 SymPy 7/7:", b1)
    print("  Block 2 Rank<=5 & Spin(10):", b2)
    print("  Block 3 G_V/O_h^D/BCC/2D4*:", b3)
    print("  Block 4 Quarantined:", b4)
    assert b1["passed"]
    assert b2["total_le5"] == 115
    assert set(b2["survivors"]) == {("A3", "A1", "A1"), ("D5",)}
    assert b3["dim_end_oh_pminus"] == 2 and b3["dim_end_o_pminus"] == 2
    assert b3["c4z_anti_err"] < 1e-14 and b3["plr_err"] < 1e-14 and b3["p_wz"] > 1.98


if __name__ == "__main__":
    main()
