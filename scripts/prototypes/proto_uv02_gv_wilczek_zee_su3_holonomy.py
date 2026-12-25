#!/usr/bin/env python3
"""Standalone CPU Prototype — UV-02 (Round 155):
G_V Bloch Wilczek-Zee / Berry Link Holonomy, Spatial-Inversion Strain Neutrality,
3-Regime Lie-Algebra Rank Classification, 3-Grid SVD-Polar Plaquette Convergence,
Vacuum Perturbation Scaling (O(eps^4) vs. O(eps^2)), Dual-Kelvin T_Kel Gluon Kinetic
Matrix, and Independent SU(3)_c UV Link-Fiber Ontology Boundary.

Strictly read-only (zero file writes). Portable REPO_ROOT discovery.
"""
from __future__ import annotations

import json
import math
import time
from itertools import permutations, product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import expm, svd
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_REL_PATH = "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json"
PERIOD = 4

# Canonical 12-vertex G_V in Kronecker order (bip, axis, twin)
def _build_gv_geometry() -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]], np.ndarray, Dict[int, int]]:
    raw_verts = sorted(
        {
            tuple((signs[i] * perm[i]) % PERIOD for i in range(3))
            for perm in set(permutations((0, 1, 2)))
            for signs in product((1, -1), repeat=3)
        }
    )
    raw_edges = []
    for i, s in enumerate(raw_verts):
        for j in range(i + 1, len(raw_verts)):
            e = raw_verts[j]
            raw = tuple(e[k] - s[k] for k in range(3))
            delta = tuple((raw[k] + 2) % 4 - 2 for k in range(3))
            if sum(v * v for v in delta) == 2:
                shift = tuple((delta[k] - raw[k]) // 4 for k in range(3))
                raw_edges.append((i, j, shift, delta))
    a_raw = np.zeros((12, 12), dtype=float)
    for i, j, _, _ in raw_edges:
        a_raw[i, j] = a_raw[j, i] = 1.0
    bip0 = {0} | {j for j in range(1, 12) if a_raw[0, j] == 0 and (a_raw @ a_raw)[0, j] > 0}
    k2i: Dict[Tuple[int, int, int], int] = {}
    for idx, v in enumerate(raw_verts):
        bip = 0 if idx in bip0 else 1
        axis = next(a for a in range(3) if v[a] % 2 == 1)
        twin = 0 if v[axis] == 1 else 1
        k2i[(bip, axis, twin)] = idx
    order = [k2i[(b, a, tw)] for b in (0, 1) for a in (0, 1, 2) for tw in (0, 1)]
    inv_ord = {orig: new for new, orig in enumerate(order)}
    verts_ord = [raw_verts[i] for i in order]
    a_ord = a_raw[np.ix_(order, order)]
    edges_ord = [(inv_ord[i], inv_ord[j], sh, delta) for i, j, sh, delta in raw_edges]
    return verts_ord, edges_ord, a_ord, inv_ord


def _gell_mann_generators() -> List[np.ndarray]:
    return [
        0.5 * np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex),
        0.5 * np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex),
        0.5 * np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex),
        0.5 * np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex),
        0.5 * np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=complex),
        0.5 * np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex),
        0.5 * np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex),
        0.5 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / math.sqrt(3.0),
    ]


def _polar_unitary(m: np.ndarray) -> np.ndarray:
    u, _, vh = svd(m)
    return u @ vh


def main() -> None:
    t0 = time.perf_counter()
    verts, edges, a0, _ = _build_gv_geometry()
    u_tw = np.kron(np.eye(6), np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0))
    odd_idx = [2 * m + 1 for m in range(6)]
    even_idx = [2 * m for m in range(6)]
    t_gms = _gell_mann_generators()

    print("=== BLOCK A: Exact G_V Bloch Wilczek-Zee Curvature & 3-Regime Lie Rank ===")
    kx, ky, kz = sp.symbols("kx ky kz", real=True)
    ak_sp = sp.zeros(12, 12)
    for ii, jj, _, delta in edges:
        arg = kx * delta[0] + ky * delta[1] + kz * delta[2]
        ph = sp.cos(arg) + sp.I * sp.sin(arg)
        ak_sp[ii, jj] += ph
        ak_sp[jj, ii] += sp.cos(arg) - sp.I * sp.sin(arg)
    h2 = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    u_sp = sp.kronecker_product(sp.eye(6), h2)
    ak_tw = u_sp.T * ak_sp * u_sp
    a_mm_sp = ak_tw.extract(odd_idx, odd_idx)
    a_mp_sp = ak_tw.extract(odd_idx, even_idx)
    a_pp_sp = ak_tw.extract(even_idx, even_idx)

    cx, cy, cz = sp.cos(kx), sp.cos(ky), sp.cos(kz)
    sx, sy, sz = sp.sin(kx), sp.sin(ky), sp.sin(kz)
    c_vec = sp.Matrix([cx, cy, cz])
    s_vec = sp.Matrix([sx, sy, sz])
    sig_x = sp.Matrix([[0, 1], [1, 0]])
    a_pp_closed = 2 * sp.kronecker_product(sig_x, c_vec * c_vec.T - sp.diag(cx**2, cy**2, cz**2))
    a_mm_closed = 2 * sp.kronecker_product(sig_x, s_vec * s_vec.T - sp.diag(sx**2, sy**2, sz**2))
    m01_closed = 2 * sp.I * sp.Matrix(
        [[0, sx * cy, -sx * cz], [-sy * cx, 0, sy * cz], [sz * cx, -sz * cy, 0]]
    )
    a_mp_closed = sp.zeros(6, 6)
    a_mp_closed[0:3, 3:6] = m01_closed
    a_mp_closed[3:6, 0:3] = -m01_closed

    assert all(sp.simplify(a_pp_sp[r, c] - a_pp_closed[r, c]) == 0 for r in range(6) for c in range(6))
    assert all(sp.simplify(a_mm_sp[r, c] - a_mm_closed[r, c]) == 0 for r in range(6) for c in range(6))
    assert all(sp.simplify(a_mp_sp[r, c] - a_mp_closed[r, c]) == 0 for r in range(6) for c in range(6))

    a_pp0 = a_pp_closed.subs({kx: 0, ky: 0, kz: 0})
    det_app0 = int(a_pp0.det())
    g_pp0 = a_pp0.inv()
    g2_sp = g_pp0 * g_pp0
    d_amp = [sp.diff(a_mp_closed, kv).subs({kx: 0, ky: 0, kz: 0}) for kv in (kx, ky, kz)]
    om_sp = {
        lbl: sp.simplify(d_amp[a] * g2_sp * d_amp[b].H - d_amp[b] * g2_sp * d_amp[a].H)
        for a, b, lbl in ((0, 1, "xy"), (1, 2, "yz"), (2, 0, "zx"))
    }
    print(f"  144/144 closed-form Bloch trig residual = 0; det(A_++(0)) = {det_app0}")
    print(f"  Omega_xy(0)[0,1]={om_sp['xy'][0,1]}, Omega_yz(0)[1,2]={om_sp['yz'][1,2]}, Omega_zx(0)[0,2]={om_sp['zx'][0,2]}")

    def ak_num(kvec: np.ndarray) -> np.ndarray:
        a = np.zeros((12, 12), dtype=complex)
        for ii, jj, _, delta in edges:
            ph = np.exp(1j * float(np.dot(kvec, delta)))
            a[ii, jj] += ph
            a[jj, ii] += np.conj(ph)
        return a

    def p6_num(kvec: np.ndarray) -> np.ndarray:
        ev, v = np.linalg.eigh(ak_num(kvec))
        idx = np.argsort(np.abs(ev))[:6]
        v6 = v[:, idx]
        return v6 @ v6.conj().T

    eps_fd = 1.0e-6
    p0 = p6_num(np.zeros(3))
    dp = []
    for a in range(3):
        ek = np.zeros(3)
        ek[a] = eps_fd
        dp.append((p6_num(ek) - p6_num(-ek)) / (2.0 * eps_fd))
    om_fd_xy = (u_tw.T @ (p0 @ (dp[0] @ dp[1] - dp[1] @ dp[0]) @ p0) @ u_tw)[np.ix_(odd_idx, odd_idx)]
    fd_err = float(np.linalg.norm(om_fd_xy - np.array(om_sp["xy"].tolist(), dtype=complex)))
    print(f"  Finite-diff spectral-projector vs. exact Omega_xy(0) err = {fd_err:.3e}")

    # 3-regime Lie-algebra rank classification
    g2_num = np.array(g2_sp.tolist(), dtype=float)

    def get_mp(h: np.ndarray) -> np.ndarray:
        htw = u_tw.T @ h @ u_tw
        return htw[np.ix_(odd_idx, even_idx)]

    def classify(name: str, mps: List[np.ndarray]) -> None:
        clist = [
            mps[p] @ g2_num @ mps[q].conj().T - mps[q] @ g2_num @ mps[p].conj().T
            for p in range(len(mps))
            for q in range(p + 1, len(mps))
        ]
        if not clist:
            print(f"  {name}: empty")
            return
        v00 = np.array([np.concatenate([m[:3, :3].real.ravel(), m[:3, :3].imag.ravel()]) for m in clist])
        vf = np.array([np.concatenate([m.real.ravel(), m.imag.ravel()]) for m in clist])
        r00 = int(np.sum(svd(v00, compute_uv=False) > 1.0e-10))
        rf = int(np.sum(svd(vf, compute_uv=False) > 1.0e-10))
        off_bip = max(float(np.linalg.norm(m[:3, 3:])) for m in clist)
        tr_max = max(abs(complex(np.trace(m[:3, :3]))) for m in clist)
        conj_def = max(float(np.linalg.norm(m[3:, 3:] - m[:3, :3].conj())) for m in clist)
        gm_proj = [max(abs(complex(np.trace((-1j * t) @ m[:3, :3]))) for m in clist) for t in t_gms]
        n_gm_zero = sum(1 for v in gm_proj if v < 1.0e-12)
        print(
            f"  {name:34s}: rank_00={r00:2d}, rank_full={rf:2d}, off_bip={off_bip:.1e}, "
            f"max|Tr|={tr_max:.4f}, ||M11-M00*||={conj_def:.4f}, zero_GM={n_gm_zero}/8"
        )

    strain_mps = []
    for a in range(3):
        for b in range(a, 3):
            h = np.zeros((12, 12), dtype=complex)
            for ii, jj, _, delta in edges:
                w = float(delta[a] * delta[b])
                h[ii, jj] += w
                h[jj, ii] += w
            strain_mps.append(get_mp(h))
    print(f"  Uniform metric strain (6/6) max ||H_-+|| = {max(np.linalg.norm(m) for m in strain_mps):.3e}")

    real_bond_mps, imag_bond_mps = [], []
    for ii, jj, _, _ in edges:
        hr = np.zeros((12, 12), dtype=complex)
        hr[ii, jj] = hr[jj, ii] = 1.0
        hi = np.zeros((12, 12), dtype=complex)
        hi[ii, jj] = 1j
        hi[jj, ii] = -1j
        real_bond_mps.append(get_mp(hr))
        imag_bond_mps.append(get_mp(hi))

    strain_grad_mps = []
    for c in range(3):
        for a in range(3):
            for b in range(a, 3):
                h = np.zeros((12, 12), dtype=complex)
                for ii, jj, _, delta in edges:
                    mc = math.sin(0.5 * math.pi * (verts[ii][c] + 0.5 * delta[c]))
                    w = mc * delta[a] * delta[b]
                    h[ii, jj] += w
                    h[jj, ii] += w
                strain_grad_mps.append(get_mp(h))

    peierls_mps = []
    for a in range(3):
        h = np.zeros((12, 12), dtype=complex)
        for ii, jj, _, delta in edges:
            h[ii, jj] += 1j * delta[a]
            h[jj, ii] -= 1j * delta[a]
        peierls_mps.append(get_mp(h))
    for c in range(3):
        for a in range(3):
            h = np.zeros((12, 12), dtype=complex)
            for ii, jj, _, delta in edges:
                mc = math.cos(0.5 * math.pi * (verts[ii][c] + 0.5 * delta[c]))
                h[ii, jj] += 1j * mc * delta[a]
                h[jj, ii] -= 1j * mc * delta[a]
            peierls_mps.append(get_mp(h))

    classify("24 real bond weights", real_bond_mps)
    classify("24 Peierls bond phases", imag_bond_mps)
    classify("48 real + Peierls bonds", real_bond_mps + imag_bond_mps)
    classify("18 periodic strain grads", strain_grad_mps)
    classify("12 Peierls + KR grads", peierls_mps)
    classify("30 macro (strain-grad + KR)", strain_grad_mps + peierls_mps)

    print("\n=== BLOCK B: 3-Grid SVD-Polar WZ Plaquette & Vacuum Scaling ===")
    h1_op = np.zeros((12, 12), dtype=complex)
    h2_op = np.zeros((12, 12), dtype=complex)
    for ii, jj, _, delta in edges:
        mx = math.sin(0.5 * math.pi * (verts[ii][0] + 0.5 * delta[0]))
        my = math.cos(0.5 * math.pi * (verts[ii][1] + 0.5 * delta[1]))
        wr = mx * (delta[0] * delta[1] + 0.7 * delta[0] * delta[2] + 0.3 * delta[0] ** 2)
        wi = delta[1] + 0.6 * my * delta[2]
        h1_op[ii, jj] += wr
        h1_op[jj, ii] += wr
        h2_op[ii, jj] += 1j * wi
        h2_op[jj, ii] -= 1j * wi

    def v6_and_p6(x: float, y: float, eps: float = 0.25, b_on: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
        h_mat = -a0 + eps * math.sin(x) * h1_op + (eps * math.sin(y) * h2_op if b_on else 0.0)
        ev, v = np.linalg.eigh(h_mat)
        order_idx = np.argsort(np.abs(ev))
        v6 = v[:, order_idx[:6]]
        gap = float(np.min(np.abs(ev[order_idx[6:]])) - np.max(np.abs(ev[order_idx[:6]])))
        return v6, v6 @ v6.conj().T, gap

    x0, y0 = 0.37, 0.61
    v0, p0_xy, gap0 = v6_and_p6(x0, y0)
    dh = 1.0e-5
    dx_p = (v6_and_p6(x0 + dh, y0)[1] - v6_and_p6(x0 - dh, y0)[1]) / (2.0 * dh)
    dy_p = (v6_and_p6(x0, y0 + dh)[1] - v6_and_p6(x0, y0 - dh)[1]) / (2.0 * dh)
    om_ex_xy = v0.conj().T @ (dx_p @ dy_p - dy_p @ dx_p) @ v0
    frob_ex = float(np.linalg.norm(om_ex_xy))

    errs_wz = []
    f_num = None
    for n_g in (16, 32, 64):
        h_step = 2.0 * math.pi / float(n_g)
        v_sw, _, _ = v6_and_p6(x0 - 0.5 * h_step, y0 - 0.5 * h_step)
        v_se, _, _ = v6_and_p6(x0 + 0.5 * h_step, y0 - 0.5 * h_step)
        v_ne, _, _ = v6_and_p6(x0 + 0.5 * h_step, y0 + 0.5 * h_step)
        v_nw, _, _ = v6_and_p6(x0 - 0.5 * h_step, y0 + 0.5 * h_step)
        u_p = (
            _polar_unitary(v_sw.conj().T @ v_se)
            @ _polar_unitary(v_se.conj().T @ v_ne)
            @ _polar_unitary(v_ne.conj().T @ v_nw)
            @ _polar_unitary(v_nw.conj().T @ v_sw)
        )
        f_num = 0.5 * (u_p - u_p.conj().T) / (h_step * h_step)
        err = abs(float(np.linalg.norm(f_num)) - frob_ex)
        errs_wz.append(err)
        print(f"  N={n_g:2d}: ||F_plaq||_F = {np.linalg.norm(f_num):.10f}, exact = {frob_ex:.10f}, err = {err:.3e}")
    print(f"  Gap={gap0:.4f}, p_WZ = {math.log2(errs_wz[1] / errs_wz[2]):.4f}")

    # Vacuum scaling: composite WZ O(eps^4) vs independent SU(3) link O(eps^2)
    h_sc = 2.0 * math.pi / 32.0
    s_wz_vals, s_su3_vals = [], []
    a1_su3 = 0.8 * t_gms[2] + 0.6 * t_gms[0]
    a2_su3 = 0.7 * t_gms[5] - 0.5 * t_gms[7]
    for eps_v in (0.08, 0.04, 0.02):
        vs = [
            v6_and_p6(x0 - 0.5 * h_sc, y0 - 0.5 * h_sc, eps_v)[0],
            v6_and_p6(x0 + 0.5 * h_sc, y0 - 0.5 * h_sc, eps_v)[0],
            v6_and_p6(x0 + 0.5 * h_sc, y0 + 0.5 * h_sc, eps_v)[0],
            v6_and_p6(x0 - 0.5 * h_sc, y0 + 0.5 * h_sc, eps_v)[0],
        ]
        up = (
            _polar_unitary(vs[0].conj().T @ vs[1])
            @ _polar_unitary(vs[1].conj().T @ vs[2])
            @ _polar_unitary(vs[2].conj().T @ vs[3])
            @ _polar_unitary(vs[3].conj().T @ vs[0])
        )
        s_wz_vals.append(float(np.real(np.trace(np.eye(6) - up))))
        # Independent SU(3) plaquette with smooth non-zero curl A_1(x,y) = eps sin(y) a1, A_2(x,y) = eps sin(x) a2
        u1 = expm(1j * eps_v * h_sc * math.sin(y0 - 0.5 * h_sc) * a1_su3)
        u2 = expm(1j * eps_v * h_sc * math.sin(x0 + 0.5 * h_sc) * a2_su3)
        u3 = expm(-1j * eps_v * h_sc * math.sin(y0 + 0.5 * h_sc) * a1_su3)
        u4 = expm(-1j * eps_v * h_sc * math.sin(x0 - 0.5 * h_sc) * a2_su3)
        s_su3_vals.append(float(np.real(np.trace(np.eye(3) - (u1 @ u2 @ u3 @ u4)))))
    p_eps_wz = math.log2(s_wz_vals[1] / s_wz_vals[2])
    p_eps_su3 = math.log2(s_su3_vals[1] / s_su3_vals[2])
    print(f"  Vacuum action scaling: p_eps(WZ) = {p_eps_wz:.4f} (~4), p_eps(SU3) = {p_eps_su3:.4f} (~2)")

    print("\n=== BLOCK C: Dual-Kelvin T_Kel Coboundary Complex, Symanzik Gluon, & Z_3 Center ===")
    # Construct the 14 faces of T_Kel (6 square 4-cycles + 8 hexagonal 6-cycles) directly on G_V!
    adj_map: Dict[int, List[Tuple[int, Tuple[int, int, int]]]] = {i: [] for i in range(12)}
    edge_lookup: Dict[Tuple[int, int, Tuple[int, int, int]], int] = {}
    for e_i, (u, v, sh, delta) in enumerate(edges):
        adj_map[u].append((v, delta))
        adj_map[v].append((u, (-delta[0], -delta[1], -delta[2])))
        edge_lookup[(u, v, delta)] = e_i

    # 6 square faces: 4-cycles lying in planes perpendicular to x, y, or z with sum(delta) = 0
    # 8 hexagonal faces: 6-cycles lying in planes perpendicular to (+-1, +-1, +-1) with sum(delta) = 0
    def find_planar_cycles(normal: Tuple[int, int, int], length: int) -> List[List[Tuple[int, int, Tuple[int, int, int]]]]:
        found = {}
        n_arr = np.array(normal, dtype=int)
        for start in range(12):
            stack = [(start, [start], [], (0, 0, 0))]
            while stack:
                cur, path_v, path_e, disp = stack.pop()
                for nxt, d in adj_map[cur]:
                    if int(np.dot(n_arr, np.array(d, dtype=int))) != 0:
                        continue
                    nd = (disp[0] + d[0], disp[1] + d[1], disp[2] + d[2])
                    if len(path_v) == length:
                        if nxt == start and nd == (0, 0, 0):
                            # Canonical undirected face key by sorted edge indices
                            e_ids = []
                            for a, b, dv in path_e + [(cur, nxt, d)]:
                                if (a, b, dv) in edge_lookup:
                                    e_ids.append(edge_lookup[(a, b, dv)])
                                else:
                                    e_ids.append(edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))])
                            key = tuple(sorted(e_ids))
                            if key not in found and len(set(e_ids)) == length:
                                found[key] = path_e + [(cur, nxt, d)]
                    elif nxt not in path_v:
                        # Avoid trivial backtrack
                        if not path_e or nxt != path_v[-2]:
                            stack.append((nxt, path_v + [nxt], path_e + [(cur, nxt, d)], nd))
        return list(found.values())

    sq_faces = []
    for n3 in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        sq_faces.extend(find_planar_cycles(n3, 4))
    hex_faces = []
    for s1, s2 in product((1, -1), repeat=2):
        hex_faces.extend(find_planar_cycles((1, s1, s2), 6))
    # Deduplicate by sorted edge indices
    def dedup_faces(flist):
        d = {}
        for cyc in flist:
            eids = []
            for a, b, dv in cyc:
                if (a, b, dv) in edge_lookup:
                    eids.append(edge_lookup[(a, b, dv)])
                else:
                    eids.append(edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))])
            d[tuple(sorted(eids))] = cyc
        return list(d.values())

    sq_faces = dedup_faces(sq_faces)
    hex_faces = dedup_faces(hex_faces)
    all_faces = sq_faces + hex_faces
    print(f"  T_Kel cell counts: V* = 12, E* = {len(edges)}, F* = {len(all_faces)} ({len(sq_faces)} sq + {len(hex_faces)} hex), C* = 2")

    w_sq, w_hex, s1_kel = 16.0 / 11.0, 8.0 / 11.0, 128.0 / 33.0
    def tkel_mats(kvec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d0 = np.zeros((24, 12), dtype=complex)
        for e_i, (u, v, _, delta) in enumerate(edges):
            d0[e_i, v] += np.exp(1j * float(np.dot(kvec, delta)))
            d0[e_i, u] -= 1.0
        d1 = np.zeros((len(all_faces), 24), dtype=complex)
        for f_i, cyc in enumerate(all_faces):
            disp = np.zeros(3, dtype=float)
            for a, b, dv in cyc:
                ph = np.exp(1j * float(np.dot(kvec, disp)))
                if (a, b, dv) in edge_lookup:
                    d1[f_i, edge_lookup[(a, b, dv)]] += ph
                else:
                    d1[f_i, edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))]] -= ph * np.exp(1j * float(np.dot(kvec, dv)))
                disp += np.array(dv, dtype=float)
        wf = np.array([w_sq] * len(sq_faces) + [w_hex] * len(hex_faces), dtype=float)
        b1 = np.diag(np.sqrt(wf)) @ d1 / math.sqrt(s1_kel)
        return d0, d1, b1.conj().T @ b1

    k_rand = np.array([0.31, -0.47, 0.73])
    d0_r, d1_r, k_mat = tkel_mats(k_rand)
    nilp_err = float(np.linalg.norm(d1_r @ d0_r))
    ev_k = np.sort(np.real(np.linalg.eigvalsh(k_mat)))
    rank_k = int(np.sum(ev_k > 1.0e-10))
    print(f"  ||d1_Kel d0_Kel|| = {nilp_err:.3e}, rank(K_Kel(k)) = {rank_k} (x8 colors = {8 * rank_k})")
    for lbl, uvec in (("[100]", [1, 0, 0]), ("[110]", [1, 1, 0]), ("[111]", [1, 1, 1])):
        u = np.array(uvec, dtype=float)
        u /= np.linalg.norm(u)
        e1, e2 = 2.0e-2, 1.0e-2
        ev1 = np.sort(np.real(np.linalg.eigvalsh(tkel_mats(e1 * u)[2])))
        ev2 = np.sort(np.real(np.linalg.eigvalsh(tkel_mats(e2 * u)[2])))
        c2_1 = ev1[ev1 > 1.0e-10][:2] / (e1 * e1)
        c2_2 = ev2[ev2 > 1.0e-10][:2] / (e2 * e2)
        c2_rich = (4.0 * c2_2 - c2_1) / 3.0
        z4_rich = (4.0 * ((1.0 - c2_2) / (e2 * e2)) - ((1.0 - c2_1) / (e1 * e1))) / 3.0
        print(f"  Acoustic gluon {lbl}: c^2_rich = {c2_rich[0]:.10f}, {c2_rich[1]:.10f} | zeta_4 = {z4_rich[0]:.8f}, {z4_rich[1]:.8f}")

    # Exact Z_3 center average
    u_test = expm(1j * (0.4 * t_gms[0] + 0.7 * t_gms[2] - 0.3 * t_gms[7]))
    z3_tr = sum(np.trace(np.exp(2j * math.pi * k / 3.0) * u_test) for k in range(3)) / 3.0
    print(f"  Exact Z_3 center Polyakov avg |<Tr U>_Z3| = {abs(z3_tr):.3e}")

    print("\n=== BLOCK D (QUARANTINED L5.2.24b_EFT cl. 17): Induced SU(3) Shortfall & UV-01 ===")
    manifest = json.loads((REPO_ROOT / MANIFEST_REL_PATH).read_text(encoding="utf-8"))
    p1_sh12 = float(manifest["observables"]["block_b_bloch_and_shamir"]["shamir_m0_1"]["p1_lin"])
    # Exact T_Weyl = 6 (N_f = 6 Dirac quarks = 12 Weyl triplets) matching L1.1.13 / DC-05: 4*pi*6*|p1_lin|
    a_shamir = 24.0 * math.pi * abs(p1_sh12)
    a_cc = 2.0 / math.pi
    mu_uv = 1.220890e19 / 1.373573138075
    mu_pole_sh = mu_uv * math.exp(-2.0 * math.pi * a_shamir / 7.0)
    mu_pole_cc = mu_uv * math.exp(-2.0 * math.pi * a_cc / 7.0)
    print(f"  a_s_ind(Shamir L_s=12, T_W=6) = {a_shamir:.6f} ({24.007000/a_shamir:.2f}x..{25.307371/a_shamir:.2f}x below UV-01, mu_pole={mu_pole_sh:.3e} GeV)")
    print(f"  a_s_ind(CC f0=1, T_W=6)       = {a_cc:.6f} ({24.007000/a_cc:.2f}x..{25.307371/a_cc:.2f}x below UV-01, mu_pole={mu_pole_cc:.3e} GeV)")
    print(f"  Elapsed: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
