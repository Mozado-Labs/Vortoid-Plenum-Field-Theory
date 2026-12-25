#!/usr/bin/env python3
"""Standalone CPU Prototype for Round 159 (UV-07):
Semiclassical / 1-Loop Collective Vortex-Core Quantization on T_Vor,
Rasetti-Regge Coadjoint Casimir Nullspace, DEC 1-Loop Impedance Cancellation,
Sub-Cell H^1 Casimir Dichotomy, Kelvin-Wave Sub-Nyquist Mode Census,
and Covariant 1D Rayleigh-Plesset Collective Core-Breathing Delocalization BVP.

Strictly read-only (zero writes to repository). Portable REPO_ROOT.
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from itertools import permutations, product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.spatial import Voronoi
from scipy.special import erfc, kv, kvp

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json"

_PERIOD = 4
_V_REF = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 2.0], [2.0, -2.0, 2.0]], dtype=float)
_D2_PERMS = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))
_R0_HORN = math.sqrt(2.0) - 1.0
_ETA_H_HORN = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
_X_EQ_2L = 1.373573138075
_EULER_GAMMA = 0.5772156649015329
_A_UV_THIN = 4.0 * (17.0 + 12.0 * math.sqrt(2.0)) / (3.0 * (_X_EQ_2L**2))
_A_UV_BJ_PORT = 25.0002492576
_A_UV_DIFFUSE = 25.3073707938

# Pure-BU 1L/2L beta arrays (same canonical baseline as R154/DC-05)
_C1_0_2D4 = 0.100474
_C1_M1_2D4 = -0.030427
_C2_OVER_C1_SU4 = 0.05323747770936555
_B1_PS = np.array([2.5, 17.0 / 6.0, 9.5], dtype=float)
_B2_PS = np.array([[424.5, 4.5, 76.5], [22.5, 94.0 + 1.0 / 3.0, 6.0], [382.5, 6.0, 281.0]], dtype=float)
_B1_INT = np.array([4.9, 13.0 / 6.0, -3.0], dtype=float)
_B2_INT = np.array([[4.34, 4.5, 8.8], [1.5, 86.0 + 1.0 / 6.0, 12.0], [1.1, 4.5, 70.0]], dtype=float)
_B1_SM = np.array([4.1, -19.0 / 6.0, -7.0], dtype=float)
_B2_SM = np.array([[3.98, 2.7, 8.8], [0.9, 5.0 + 5.0 / 6.0, 12.0], [1.1, 4.5, -26.0]], dtype=float)


def _simplex_multi_indices(deg: int) -> List[Tuple[int, int, int, int]]:
    return [
        (a0, a1, a2, deg - a0 - a1 - a2)
        for a0 in range(deg + 1)
        for a1 in range(deg - a0 + 1)
        for a2 in range(deg - a0 - a1 + 1)
    ]


def _tet_gl_rule(n: int) -> Tuple[np.ndarray, np.ndarray]:
    xi, wi = leggauss(n)
    tq, wt = 0.5 * (xi + 1.0), 0.5 * wi
    pts = np.array(
        [[a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)] for a in tq for b in tq for c in tq],
        dtype=float,
    )
    wts = np.array(
        [wa * wb * wc * ((1.0 - a) ** 2) * (1.0 - b) * 6.0 for a, wa in zip(tq, wt) for b, wb in zip(tq, wt) for _c, wc in zip(tq, wt)],
        dtype=float,
    )
    return pts, wts


def _solve_disphenoid_beltrami_p9() -> Dict[str, Any]:
    p_rem = 9
    vol = abs(float(np.linalg.det(_V_REF[1:] - _V_REF[0]))) / 6.0
    inv_m = np.linalg.inv(np.hstack([_V_REF, np.ones((4, 1), dtype=float)]))
    grads = inv_m[:3, :].T
    cross_g = np.array([[np.cross(grads[k], grads[i]) for i in range(4)] for k in range(4)], dtype=float)
    fact = np.array([float(math.factorial(k)) for k in range(2 * (p_rem + 3) + 6)], dtype=float)
    gens = [(i, tuple(al[j] + (0 if j == i else 1) for j in range(4))) for i in range(4) for al in _simplex_multi_indices(p_rem)]
    n_gen = len(gens)
    u_exps = np.zeros((n_gen, 3, 4), dtype=int)
    u_vecs = np.zeros((n_gen, 3, 3), dtype=float)
    a_exps = np.zeros((n_gen, 4), dtype=int)
    a_vecs = np.zeros((n_gen, 3), dtype=float)
    for m, (i, a) in enumerate(gens):
        a_exps[m], a_vecs[m] = a, grads[i]
        slot = 0
        for k in range(4):
            if k == i:
                continue
            if a[k] > 0:
                eu = list(a)
                eu[k] -= 1
                u_exps[m, slot], u_vecs[m, slot] = eu, a[k] * cross_g[k, i]
            slot += 1
    e_mat = np.zeros((n_gen, n_gen), dtype=float)
    b_mat = np.zeros((n_gen, n_gen), dtype=float)
    for s1 in range(3):
        v1, e1 = u_vecs[:, s1, :], u_exps[:, s1, :]
        ex = a_exps[:, None, :] + e1[None, :, :]
        b_mat += (a_vecs @ v1.T) * (6.0 * vol) * (fact[ex[..., 0]] * fact[ex[..., 1]] * fact[ex[..., 2]] * fact[ex[..., 3]]) / fact[ex[..., 0] + ex[..., 1] + ex[..., 2] + ex[..., 3] + 3]
        for s2 in range(s1, 3):
            v2, e2 = u_vecs[:, s2, :], u_exps[:, s2, :]
            ex2 = e1[:, None, :] + e2[None, :, :]
            blk = (v1 @ v2.T) * (6.0 * vol) * (fact[ex2[..., 0]] * fact[ex2[..., 1]] * fact[ex2[..., 2]] * fact[ex2[..., 3]]) / fact[ex2[..., 0] + ex2[..., 1] + ex2[..., 2] + ex2[..., 3] + 3]
            e_mat += blk if s1 == s2 else (blk + blk.T)
    e_mat = 0.5 * (e_mat + e_mat.T)
    b_mat = 0.5 * (b_mat + b_mat.T)
    inv_ds = 1.0 / np.sqrt(np.maximum(np.diag(e_mat), 1.0e-30))
    ev_e, ec_e = eigh((inv_ds[:, None] * e_mat) * inv_ds[None, :])
    keep = ev_e > 1.0e-11 * float(ev_e[-1])
    wb = inv_ds[:, None] * (ec_e[:, keep] / np.sqrt(ev_e[keep])[None, :])
    bred = 0.5 * (wb.T @ b_mat @ wb + (wb.T @ b_mat @ wb).T)
    gams, vg = eigh(bred)
    c_vec = wb @ vg[:, -1]
    monoms = sorted({tuple(int(x) for x in u_exps[m, s]) for m in range(n_gen) for s in range(3) if np.any(u_vecs[m, s])})
    m_idx = {e: i for i, e in enumerate(monoms)}
    u_coeff = np.zeros((len(monoms), 3), dtype=float)
    for m in range(n_gen):
        for s in range(3):
            if np.any(u_vecs[m, s]):
                u_coeff[m_idx[tuple(int(x) for x in u_exps[m, s])]] += float(c_vec[m]) * u_vecs[m, s]
    ex_arr = np.array(monoms, dtype=int)
    return {"lam1": 1.0 / float(gams[-1]), "vol": vol, "u_rms": 1.0 / math.sqrt(vol), "ex_arr": ex_arr, "u_coeff": u_coeff, "max_deg": int(np.max(ex_arr))}


def _eval_u(lq: np.ndarray, md: Dict[str, Any]) -> np.ndarray:
    ex_arr, u_coeff, mx = md["ex_arr"], md["u_coeff"], md["max_deg"]
    nq = len(lq)
    p = [np.ones((nq, mx + 1), dtype=float) for _ in range(4)]
    for d in range(4):
        for k in range(1, mx + 1):
            p[d][:, k] = p[d][:, k - 1] * lq[:, d]
    mon = p[0][:, ex_arr[:, 0]] * p[1][:, ex_arr[:, 1]] * p[2][:, ex_arr[:, 2]] * p[3][:, ex_arr[:, 3]]
    return (mon @ u_coeff) / md["u_rms"]


def _build_tvor_cells() -> List[np.ndarray]:
    verts = sorted({tuple((sg[i] * pm[i]) % _PERIOD for i in range(3)) for pm in set(permutations((0, 1, 2))) for sg in product((1, -1), repeat=3)})
    adj: List[List[int]] = [[] for _ in range(len(verts))]
    for i, a in enumerate(verts):
        for j in range(i + 1, len(verts)):
            d = tuple(((verts[j][k] - a[k]) + 2) % 4 - 2 for k in range(3))
            if sum(v * v for v in d) == 2:
                adj[i].append(j)
                adj[j].append(i)
    col = [0] * len(verts)
    col[0] = 1
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if col[v] == 0:
                col[v] = -col[u]
                q.append(v)
    shifts = [np.asarray(s, dtype=float) * _PERIOD for s in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([np.asarray(verts, dtype=float) + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))
    pinv_ref = np.linalg.pinv((_V_REF - np.mean(_V_REF, axis=0)[None, :]).T)
    aligned: List[np.ndarray] = []
    for ci, idx in enumerate(range(orig * 12, (orig + 1) * 12)):
        pts = np.array(sorted((int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in vor.vertices[vor.regions[vor.point_region[idx]]]), dtype=float)
        lp = [(i, j) for i in range(4) for j in range(i + 1, 4) if abs(float(np.linalg.norm(pts[i] - pts[j])) - 4.0) < 1.0e-8]
        ez = (0.5 * (pts[lp[1][0]] + pts[lp[1][1]]) - 0.5 * (pts[lp[0][0]] + pts[lp[0][1]])) / 2.0
        z_ax = int(np.argmax(np.abs(ez)))
        rel = pts - np.mean(pts, axis=0)[None, :]
        ch = float(col[ci])
        for perm in permutations(range(4)):
            qi = rel[list(perm)].T @ pinv_ref
            if np.allclose(qi.T @ qi, np.eye(3), atol=1.0e-10) and abs(float(np.linalg.det(qi)) - ch) < 1.0e-10 and abs(abs(float((qi @ np.array([0.0, 0.0, 1.0]))[z_ax])) - 1.0) < 1.0e-10:
                aligned.append(pts[list(perm)])
                break
    return aligned


def _build_tkel_dec_complex() -> Tuple[List[List[Tuple[int, int, Tuple[int, int, int]]]], Dict[Tuple[int, int, Tuple[int, int, int]], int], List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]]]:
    raw_verts = sorted({tuple(v) for p in set(permutations((0, 1, 2))) for s in product((1, -1), repeat=3) for v in (tuple((s[k] * p[k]) % 4 for k in range(3)),)})
    raw_edges = []
    for i, s in enumerate(raw_verts):
        for j in range(i + 1, len(raw_verts)):
            raw = tuple(raw_verts[j][k] - s[k] for k in range(3))
            delta = tuple((raw[k] + 2) % 4 - 2 for k in range(3))
            if sum(v * v for v in delta) == 2:
                raw_edges.append((i, j, tuple((delta[k] - raw[k]) // 4 for k in range(3)), delta))
    edge_lookup = {(u, v, d): ei for ei, (u, v, _, d) in enumerate(raw_edges)}
    adj: Dict[int, List[Tuple[int, Tuple[int, int, int]]]] = {i: [] for i in range(12)}
    for u, v, _, d in raw_edges:
        adj[u].append((v, d))
        adj[v].append((u, (-d[0], -d[1], -d[2])))

    def _cycles(normal: Tuple[int, int, int], length: int) -> List[List[Tuple[int, int, Tuple[int, int, int]]]]:
        found: Dict[Tuple[int, ...], List[Tuple[int, int, Tuple[int, int, int]]]] = {}
        na = np.array(normal, dtype=int)
        for st in range(12):
            stk = [(st, [st], [], (0, 0, 0))]
            while stk:
                cur, pv, pe, dp = stk.pop()
                for nxt, d in adj[cur]:
                    if int(np.dot(na, np.array(d, dtype=int))) != 0:
                        continue
                    nd = (dp[0] + d[0], dp[1] + d[1], dp[2] + d[2])
                    if len(pv) == length:
                        if nxt == st and nd == (0, 0, 0):
                            cyc = pe + [(cur, nxt, d)]
                            eids = [edge_lookup[(a, b, dv)] if (a, b, dv) in edge_lookup else edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))] for a, b, dv in cyc]
                            if len(set(eids)) == length:
                                found.setdefault(tuple(sorted(eids)), cyc)
                    elif nxt not in pv and (not pe or nxt != pv[-2]):
                        stk.append((nxt, pv + [nxt], pe + [(cur, nxt, d)], nd))
        return list(found.values())

    sq = _cycles((1, 0, 0), 4) + _cycles((0, 1, 0), 4) + _cycles((0, 0, 1), 4)
    hx = []
    for s1, s2 in product((1, -1), repeat=2):
        hx.extend(_cycles((1, s1, s2), 6))
    dedup: Dict[Tuple[int, ...], List[Tuple[int, int, Tuple[int, int, int]]]] = {}
    for cyc in sq + hx:
        eids = [edge_lookup[(a, b, dv)] if (a, b, dv) in edge_lookup else edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))] for a, b, dv in cyc]
        dedup[tuple(sorted(eids))] = cyc
    return list(dedup.values()), edge_lookup, raw_edges


def _build_h1_km_cache(lq: np.ndarray, cells: List[np.ndarray], p_fe: int) -> Dict[str, Any]:
    bt = _simplex_multi_indices(p_fe)
    n_loc = len(bt)
    b_ref = np.array(bt, dtype=float) / float(p_fe)
    exps = np.array(bt, dtype=int)
    vm = np.ones((n_loc, n_loc), dtype=float)
    for m in range(n_loc):
        for d in range(4):
            if exps[m, d] > 0:
                vm[:, m] *= b_ref[:, d] ** exps[m, d]
    inv_v = np.linalg.inv(vm)
    mon_q = np.ones((len(lq), n_loc), dtype=float)
    dl_mon = np.zeros((len(lq), n_loc, 4), dtype=float)
    for m in range(n_loc):
        for d in range(4):
            if exps[m, d] > 0:
                mon_q[:, m] *= lq[:, d] ** exps[m, d]
        for j in range(4):
            if exps[m, j] > 0:
                term = float(exps[m, j]) * np.ones(len(lq), dtype=float)
                for d in range(4):
                    pw = exps[m, d] - (1 if d == j else 0)
                    if pw > 0:
                        term *= lq[:, d] ** pw
                dl_mon[:, m, j] = term
    phi_q = mon_q @ inv_v
    dphi_dl = np.tensordot(dl_mon, inv_v, axes=([1], [0])).transpose(0, 2, 1)
    nmap: Dict[Tuple[int, int, int], int] = {}
    cdofs = np.zeros((12, n_loc), dtype=int)
    cdphi: List[np.ndarray] = []
    for cid, cv in enumerate(cells):
        gl = np.linalg.inv(np.hstack([cv, np.ones((4, 1), dtype=float)]))[:3, :].T
        cdphi.append(dphi_dl @ gl)
        for li, pt in enumerate(b_ref @ cv):
            key = tuple(int(round(pt[a] * p_fe)) % (_PERIOD * p_fe) for a in range(3))
            if key not in nmap:
                nmap[key] = len(nmap)
            cdofs[cid, li] = nmap[key]
    return {"n_dof": len(nmap), "n_loc": n_loc, "phi_q": phi_q, "cell_dofs": cdofs, "cell_dphi_x": cdphi}


def _casimir_h1(cache: Dict[str, Any], w_q: np.ndarray, wts_q: np.ndarray, weighted_m: bool) -> float:
    nd, nl, phi_q = cache["n_dof"], cache["n_loc"], cache["phi_q"]
    ww = wts_q * w_q
    wm = ww if weighted_m else wts_q
    sq_wk = np.sqrt(np.maximum(ww, 0.0))
    sq_wm = np.sqrt(np.maximum(wm, 0.0))
    pw = phi_q * sq_wm[:, None]
    ml = pw.T @ pw
    k_mat = np.zeros((nd, nd), dtype=float)
    m_mat = np.zeros((nd, nd), dtype=float)
    for cid in range(12):
        dx = cache["cell_dphi_x"][cid]
        dsw = (dx * sq_wk[:, None, None]).transpose(1, 0, 2).reshape(nl, -1)
        dofs = cache["cell_dofs"][cid]
        np.add.at(k_mat, (dofs[:, None], dofs[None, :]), dsw @ dsw.T)
        np.add.at(m_mat, (dofs[:, None], dofs[None, :]), ml)
    k_mat = 0.5 * (k_mat + k_mat.T)
    m_mat = 0.5 * (m_mat + m_mat.T)
    ev = eigh(k_mat, m_mat, eigvals_only=True)
    pos = ev[ev > 1.0e-10]
    return 0.5 * float(np.sum(np.sqrt(pos)))


def _xi_of_a(a: float) -> float:
    cm = 2.0 * math.pi * math.sqrt(_R0_HORN)
    if a <= 0.0:
        return 0.0
    if a >= 1.0:
        return cm * math.sqrt(2.0 * math.pi) / 8.0
    lv = math.log(1.0 / a)
    return cm * ((math.sqrt(2.0 * math.pi) / 8.0) * float(erfc(math.sqrt(2.0 * lv))) + 0.5 * a * a * math.sqrt(lv))


def _kw_sum_at_a(a_hat: float, n_kw: int) -> float:
    if n_kw <= 0:
        return 0.0
    tot = 0.0
    om0 = 1.0 / (2.0 * math.pi * max(a_hat, 1.0e-8) ** 2)
    for n in range(1, n_kw + 1):
        x = min(max(n * a_hat / _R0_HORN, 1.0e-7), 200.0)
        sf = math.sqrt(max(-x * float(kvp(1, x)) / float(kv(1, x)), 0.0))
        tot += 0.5 * _ETA_H_HORN * om0 * ((1.0 + sf) + abs(1.0 - sf))
    return tot


def _solve_core_bvp(a_max: float, n_kw: int = 0, n_grid: int = 512, bc: str = "dirichlet") -> Tuple[float, float, float, float]:
    xi_max = _xi_of_a(a_max)
    if bc == "dirichlet":
        h = xi_max / float(n_grid + 1)
        xis = np.linspace(h, xi_max - h, n_grid)
    else:
        h = xi_max / (float(n_grid) - 0.5)
        xis = np.linspace(h, xi_max - 0.5 * h, n_grid)
    av = np.empty_like(xis)
    for i, xt in enumerate(xis):
        lo, hi = 1.0e-12, a_max
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            if _xi_of_a(mid) < xt:
                lo = mid
            else:
                hi = mid
        av[i] = 0.5 * (lo + hi)
    vcl = 0.5 * _R0_HORN * (np.log(1.0 / av) + 0.5 * (av / _R0_HORN) ** 2)
    vtot = vcl + (np.array([_kw_sum_at_a(float(x), n_kw) for x in av]) if n_kw > 0 else 0.0)
    ks = 0.5 * (_ETA_H_HORN**2) / (h * h)
    diag = 2.0 * ks + vtot
    if bc == "neumann":
        diag[-1] = ks + vtot[-1]
    ev, ec = eigh_tridiagonal(diag, -ks * np.ones(n_grid - 1), select="i", select_range=(0, 1))
    w2 = ec[:, 0] ** 2
    w2 /= np.sum(w2)
    am = float(np.sum(w2 * av))
    arms = math.sqrt(float(np.sum(w2 * av * av)))
    return float(ev[0]), am / _R0_HORN, arms / _R0_HORN, math.sqrt(max(arms * arms - am * am, 0.0)) / _R0_HORN


def main() -> None:
    t0 = time.perf_counter()
    print("=== Round 159 (UV-07) Prototype: Semiclassical / 1-Loop Vortex-Core Quantization on T_Vor ===")

    # Block 1: Rasetti-Regge coadjoint Casimir nullspace & solid-core a_UV collapse
    print("\n[Block 1] Rasetti-Regge coadjoint impulse & solid-core collapse:")
    for lbl, c_imp in (("hollow/centerline", 0.0), ("Rankine uniform", 0.25), ("Fraenkel-Norbury", 0.75)):
        eta = _ETA_H_HORN * (1.0 + c_imp)
        auv = _A_UV_THIN / ((1.0 + c_imp) ** 2)
        print(f"  {lbl:18s} c_imp={c_imp:.2f}: dPz/dR_factor={2.0-c_imp:.2f} eta_hbar={eta:.6f} a_UV={auv:.6f} ({(auv/_A_UV_THIN-1)*100:+.2f}%)")

    # Block 2: DEC 12-band Z-invariance + Hodge isospectrality + Sub-cell H^1 Casimir dichotomy
    all_faces, elook, raw_edges = _build_tkel_dec_complex()
    w_sq, w_hex, s1_kel = 16.0 / 11.0, 8.0 / 11.0, 128.0 / 33.0
    wf = np.array([w_sq if len(c) == 4 else w_hex for c in all_faces], dtype=float)

    def _dec_b1(kvec: np.ndarray, z_imp: float = 1.0) -> np.ndarray:
        d1 = np.zeros((len(all_faces), 24), dtype=complex)
        for fi, cyc in enumerate(all_faces):
            dp = np.zeros(3, dtype=float)
            for a, b, dv in cyc:
                ph = np.exp(1j * float(np.dot(kvec, dp)))
                if (a, b, dv) in elook:
                    d1[fi, elook[(a, b, dv)]] += ph
                else:
                    d1[fi, elook[(b, a, (-dv[0], -dv[1], -dv[2]))]] -= ph * np.exp(1j * float(np.dot(kvec, dv)))
                dp += np.array(dv, dtype=float)
        return (np.diag(np.sqrt(z_imp * wf)) @ d1) / math.sqrt(z_imp * s1_kel)

    k_test = np.array([0.31, -0.47, 0.73])
    b1_0 = _dec_b1(k_test, 1.0)
    ev_1 = np.sort(np.real(np.linalg.eigvalsh(b1_0.conj().T @ b1_0)))
    ev_dual = np.sort(np.real(np.linalg.eigvalsh(b1_0 @ b1_0.conj().T)))
    hodge_err = float(np.max(np.abs(ev_1[12:] - ev_dual[2:])))
    z_err_thin = float(np.max(np.abs(np.sort(np.real(np.linalg.eigvalsh(_dec_b1(k_test, _A_UV_THIN).conj().T @ _dec_b1(k_test, _A_UV_THIN)))) - ev_1)))
    z_err_diff = float(np.max(np.abs(np.sort(np.real(np.linalg.eigvalsh(_dec_b1(k_test, _A_UV_DIFFUSE).conj().T @ _dec_b1(k_test, _A_UV_DIFFUSE)))) - ev_1)))
    print(f"\n[Block 2A] DEC 12-band Hodge err={hodge_err:.2e}, Z-invariance thin={z_err_thin:.2e}, diff={z_err_diff:.2e}")
    for nk in (6, 8, 12):
        k1d = (np.arange(nk, dtype=float) + 0.5) / nk * (0.5 * math.pi) - 0.25 * math.pi
        cs, lnw = 0.0, []
        for kx, ky, kz in product(k1d, repeat=3):
            b1 = _dec_b1(np.array([kx, ky, kz]))
            ev = np.sort(np.real(np.linalg.eigvalsh(0.5 * (b1.conj().T @ b1 + (b1.conj().T @ b1).conj().T))))[12:]
            cs += 0.5 * float(np.sum(np.sqrt(ev)))
            lnw.extend(np.log(ev).tolist())
        print(f"  N_k={nk:2d}: E_Cas_12band={cs/(nk**3):.8f} w_geom={math.exp(0.5*float(np.mean(lnw))):.8f}")

    md9 = _solve_disphenoid_beltrami_p9()
    cells = _build_tvor_cells()
    lq10, wq10 = _tet_gl_rule(10)
    wp10 = wq10 * md9["vol"]
    um10 = np.linalg.norm(_eval_u(lq10, md9), axis=1)
    w_um = um10 / float(np.sum(wq10 * um10))
    w_u2 = (um10**2) / float(np.sum(wq10 * (um10**2)))
    c4 = _build_h1_km_cache(lq10, cells, 4)
    e_um, e_u2, e_mid = _casimir_h1(c4, w_um, wp10, False), _casimir_h1(c4, w_u2, wp10, False), _casimir_h1(c4, 0.5 * (w_um + w_u2), wp10, False)
    print(f"[Block 2B] Static (K(w), M_0) p_FE=4 Klein concavity excess={e_mid - 0.5*(e_um+e_u2):+.6f}")
    gam_m0 = []
    for gam in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        wg = (um10**gam) / float(np.sum(wq10 * (um10**gam))) if gam > 0.0 else np.ones_like(um10)
        gam_m0.append(_casimir_h1(c4, wg, wp10, False))
    print("  M_0 gamma=0..2.5:", [round(x, 3) for x in gam_m0])
    print("  Acoustic/Liouville (K(w), M(w)) dE_Cas = E(w_g) - E(1):")
    for pf in (2, 3, 4, 5, 6):
        cp = _build_h1_km_cache(lq10, cells, pf)
        e0 = _casimir_h1(cp, np.ones_like(um10), wp10, True)
        ds = [_casimir_h1(cp, (um10**g) / float(np.sum(wq10 * (um10**g))), wp10, True) - e0 for g in (0.5, 1.0, 1.5, 2.0)]
        gmin = (0.5, 1.0, 1.5, 2.0)[int(np.argmin(ds))]
        print(f"    p_FE={pf} (ndof={cp['n_dof']:3d}): {[round(x, 3) for x in ds]}  g_min={gmin}")

    # Block 3: Kelvin-wave dispersion, kappa_loop, N_Nyq=1, UV divergence
    print("\n[Block 3] Kelvin-wave dispersion & Planck-cell loop ratio:")
    for x in (1.0e-1, 3.0e-2, 1.0e-2, 3.0e-3):
        f1 = -x * float(kvp(1, x)) / float(kv(1, x))
        om_ex = (1.0 - math.sqrt(f1)) / (x * x)
        om_as = -0.5 * (math.log(2.0 / x) - _EULER_GAMMA)
        print(f"  x={x:.0e}: exact={om_ex:.6f} Kelvin1880={om_as:.6f} rel_err={abs(om_ex-om_as)/abs(om_ex):.3e}")
    kap = math.sqrt(2.0) + 1.0
    print(f"  kappa_loop(R_0)={kap:.8f} (>2), N_Nyq=floor(pi*R_0)={int(math.floor(math.pi*_R0_HORN))}, k_1*d_K={kap:.6f}, k_2*d_K={2*kap:.6f}")
    print("  N_UV=1..32 longitudinal E_1L(R_0):", [round(_kw_sum_at_a(_R0_HORN, n), 4) for n in (1, 2, 4, 8, 16, 32)])

    # Block 4: Covariant 1D Rayleigh-Plesset BVP + Pillar 4 1L Landau pole check
    print("\n[Block 4] Covariant 1D Rayleigh-Plesset core-breathing BVP:")
    e128, e256, e512, e1024 = [_solve_core_bvp(1.0, 0, n, "dirichlet")[0] for n in (128, 256, 512, 1024)]
    print(f"  E0(128..1024)={[round(x, 6) for x in (e128, e256, e512, e1024)]}, p_256_1024={math.log2((e256-e512)/(e512-e1024)):.4f}")
    for lbl, am, bc in (("R0 dir", _R0_HORN, "dirichlet"), ("R0 neu", _R0_HORN, "neumann"), ("r_in dir", 1.0 / math.sqrt(2.0), "dirichlet"), ("r_in neu", 1.0 / math.sqrt(2.0), "neumann"), ("d_K dir", 1.0, "dirichlet"), ("d_K neu", 1.0, "neumann")):
        e0, amn, rms, std = _solve_core_bvp(am, 0, 512, bc)
        print(f"  {lbl:9s}: E0={e0:.6f} <a_c>/R0={amn:.6f} rms/R0={rms:.6f} std/R0={std:.6f}")
    for nkw in (0, 1, 2, 4):
        e0, amn, _, _ = _solve_core_bvp(1.0, nkw, 512, "dirichlet")
        print(f"  N_KW={nkw}: E0={e0:.6f} <a_c>/R0={amn:.6f}")

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mb = man["observables"]["block_b_bloch_and_shamir"]
    mu_uv = 1.220890e19 / _X_EQ_2L
    m_ps, m_int, m_z = 1.0306e15, 10.0**7.5, 91.1876
    print("\n[Pillar 4] 1-loop QCD Landau-pole check on solid-core impulse vs c_imp=0:")
    for lbl, c_imp in (("c_imp=0", 0.0), ("c_imp=1/4", 0.25), ("c_imp=3/4", 0.75)):
        auv = _A_UV_THIN / ((1.0 + c_imp) ** 2)
        g0_sq = 4.0 * math.pi / auv
        t1_4 = (_C1_0_2D4 * 4.0 + _C1_M1_2D4 / 4.0) - (1.0 + _C2_OVER_C1_SU4 * g0_sq) * (15.0 / 16.0) * float(mb["f_tri_inf"])
        a4_uv = auv - 4.0 * math.pi * t1_4 + 4.0 * math.pi * 6.0 * (float(mb["shamir_m0_1"]["p1_lin"]) + float(mb["p2_f_ti_su4"]) * g0_sq)
        a4_ps = a4_uv - (2.5 / (2.0 * math.pi)) * math.log(m_ps / mu_uv)
        a3_sm0 = a4_ps - 1.0 / (12.0 * math.pi)
        a3_int = a3_sm0 - (-3.0 / (2.0 * math.pi)) * math.log(m_int / m_ps)
        a3_mz = a3_int - (-7.0 / (2.0 * math.pi)) * math.log(m_z / m_int)
        mu_pole = m_ps * math.exp(-a3_sm0 * (2.0 * math.pi / 3.0)) if a3_int <= 0.0 else m_int * math.exp(-a3_int * (2.0 * math.pi / 7.0))
        print(f"  {lbl:9s}: a_UV={auv:.6f} a3_1L(M_Z)={a3_mz:+.4f} mu_pole_1L={mu_pole:.4e} GeV")

    print(f"\nElapsed: {time.perf_counter() - t0:.2f}s (PASS)")


if __name__ == "__main__":
    main()
