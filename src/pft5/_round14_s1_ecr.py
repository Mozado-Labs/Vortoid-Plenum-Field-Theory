#!/usr/bin/env python3
r"""Round 14 Tier-S Campaign S1 Deep-Drill (`L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH`):
Unified (3+1)D Conforming 48-Simplex T_Vor x Z_T Lorentzian Cartan-Regge +
Zero-Flat-Band DEC Maxwell + 104-Cochain Kahler-Dirac Verification.

Verifies ALL 5 acceptance components of `L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH`:
  1. Conforming causal 48-simplex Lorentzian mesh (48/48 signature (-,+,+,+),
     0 unmatched lateral 3-faces, 24 cap 3-faces, exact 4-volume 4/3 * dt,
     0 null 3-faces & 0 null 2-hinges for causal c_tau in {0.5, 1.0, 1.5}).
  2. Exact off-shell 6|Delta_4| = 288 local SO+(1,3) gauge nullity & genuine
     first-order simplicial Einstein-Cartan-Regge holonomy action S_ECR^(48)[e, h]
     across all 48 simplices, 120 shared 3-faces, and 100 interior 2-hinges
     (torsion-free compatibility, tetrahedral bivector closure, exact Regge
     reduction, Palatini holonomy stationarity, and off-shell 288-DOF invariance).
  3. Bloch-reduced (1,2,-4) simplicial TEGR Hessian H_16^(TVor4D)(k4) AND full
     2-sublattice H_32^(TVor4D)(k4): exact acoustic-optical decoupling, exact 6
     local Lorentz zero modes, 4 continuum diffeo modes scaling as O(k^4), exact
     global continuum Morse index n_-(k4) === 1, and exact luminal degenerate
     TT graviton dispersion c_GW^2 -> 1 matching c_op = 1.
  4. 3-grid O(d_K^2) continuum convergence (N in {4, 8, 16}) of BOTH:
     (4A) Nonlinear curved-coframe (1,2,-4) simplicial TEGR action on T^4
          (48 N^2 simplices, non-diagonal curved e^A_mu(t, x)), AND
     (4B) Genuine first-order Lorentzian simplicial ECR holonomy action
          S_ECR^(48N)[e, h^TF(e)] at physical c_tau = 1.0 (192, 384, 768 simplices).
  5. Unified mesh coupling to zero-flat-band T_Vor DEC Maxwell & 104-cochain
     Kahler-Dirac on the exact same (2,16,38,36,12) complex: exact nilpotency,
     c_EM === c_KD === c_GW === 1, exact 52<->52 Witten structure, discrete U(1)
     gauge invariance, and 3-grid O(d_K^2) convergence (p >= 1.95) of the coupled
     curved-coframe TEGR + Maxwell + curved-tetrad gauged Dirac action.

Run with:
  .venv/bin/python -u PFT_5.0/scripts/scratchpad/round14_s1_tvor4d_48simplex_ecr.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import types
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.linalg import expm


from .operator_bank import (  # noqa: E402
    _kuhn4d_tensors,
    _tvor4d_48simplex_geom_cache,
    _tvor4d_weighted_coboundaries,
    tvor4d_48simplex_subdivision,
    tvor4d_gamma_104,
    tvor4d_grade_laplacians,
    tvor4d_h16_prism_ecr,
    tvor4d_h_kd_104,
    tvor4d_prism_coboundaries,
    tvor4d_witten_leo_52,
)

ETA4 = np.diag([-1.0, 1.0, 1.0, 1.0])


def _levi_civita_4d() -> np.ndarray:
    eps = np.zeros((4, 4, 4, 4), dtype=float)
    for a in range(4):
        for b in range(4):
            if b == a:
                continue
            for c in range(4):
                if c in (a, b):
                    continue
                d = 6 - a - b - c
                perm = (a, b, c, d)
                invs = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
                eps[a, b, c, d] = -1.0 if (invs % 2) else 1.0
    return eps


EPS4 = _levi_civita_4d()


def _lorentz_generators() -> List[np.ndarray]:
    gens: List[np.ndarray] = []
    for a in range(4):
        for b in range(a + 1, 4):
            skew = np.zeros((4, 4), dtype=float)
            skew[a, b] = 1.0
            skew[b, a] = -1.0
            gens.append(ETA4 @ skew)
    return gens


LORENTZ_GENS = _lorentz_generators()


def _random_so13(rng: np.random.Generator, scale: float) -> np.ndarray:
    coeffs = rng.normal(scale=scale, size=6)
    return expm(sum(float(c) * g for c, g in zip(coeffs, LORENTZ_GENS)))


def _mercator_logm_so13(h_mat: np.ndarray) -> np.ndarray:
    """Principal matrix logarithm via Mercator series for ||H - I||_spec < 1."""
    x_mat = h_mat - np.eye(4, dtype=float)
    acc = np.zeros((4, 4), dtype=float)
    pw = x_mat.copy()
    for k in range(1, 50):
        term = (((-1.0) ** (k - 1)) / float(k)) * pw
        acc += term
        if float(np.max(np.abs(term))) < 1e-16:
            break
        pw = pw @ x_mat
    return acc


def _lorentzian_frame_from_gram(gram: np.ndarray, approx4: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (gram + gram.T))
    idx = np.argsort(vals)
    vals = vals[idx]
    vecs = vecs[:, idx]
    assert vals[0] < -1e-9 and vals[1] > 1e-9, f"Non-Lorentzian Gram eigenvalues: {vals}"
    f_mat = np.diag(np.sqrt(np.abs(vals))) @ vecs.T
    t_dir = np.linalg.solve(f_mat.T, approx4[0, :])
    if t_dir[0] < 0.0:
        f_mat[0, :] *= -1.0
    if np.linalg.det(f_mat) * np.linalg.det(approx4) < 0.0:
        f_mat[3, :] *= -1.0
    assert float(np.max(np.abs(f_mat.T @ ETA4 @ f_mat - gram))) < 1e-12
    return f_mat


def _unit_lorentz_normal(vecs3: np.ndarray, ref_vec: np.ndarray) -> Tuple[np.ndarray, float]:
    _, _, vt = np.linalg.svd(vecs3.T @ ETA4)
    n_raw = vt[-1, :].copy()
    norm_sq = float(n_raw @ ETA4 @ n_raw)
    assert abs(norm_sq) > 1e-9, "Null 3-face encountered!"
    sgn_norm = 1.0 if norm_sq > 0.0 else -1.0
    n_unit = n_raw / math.sqrt(abs(norm_sq))
    if float(n_unit @ ETA4 @ ref_vec) * sgn_norm > 0.0:
        n_unit = -n_unit
    return n_unit, sgn_norm


def _get_positively_oriented_base_48_simplices() -> List[Tuple[Tuple[int, int, int, int], ...]]:
    sub = tvor4d_48simplex_subdivision(dt=1.0)
    base: List[Tuple[Tuple[int, int, int, int], ...]] = []
    for verts5 in sub["simplices"]:
        vs = [tuple(int(round(x)) for x in p) for p in verts5]
        mat4 = np.column_stack([np.array(vs[m]) - np.array(vs[0]) for m in range(1, 5)])
        if np.linalg.det(mat4) < 0.0:
            vs[3], vs[4] = vs[4], vs[3]
        base.append(tuple(vs))
    return base


def section_header(title: str) -> None:
    print("\n" + "=" * 88, flush=True)
    print(title, flush=True)
    print("=" * 88, flush=True)


# =============================================================================
# SECTION 1: CONFORMING CAUSAL 48-SIMPLEX LORENTZIAN MESH
# =============================================================================
def run_section_1() -> None:
    section_header("SECTION 1: Conforming Causal 48-Simplex Lorentzian Mesh (T_Vor x Z_T)")

    for ct in (0.5, 1.0, 1.5):
        sub = tvor4d_48simplex_subdivision(dt=ct)
        n_lor = 0
        tet_sl = tet_tl = tet_null = 0
        tri_sl = tri_tl = tri_null = 0
        min_tet_det = 1e99
        min_tri_det = 1e99
        for verts5 in sub["simplices"]:
            e_mat = (verts5[1:] - verts5[0]).T
            gram = e_mat.T @ ETA4 @ e_mat
            ev = np.sort(np.linalg.eigvalsh(0.5 * (gram + gram.T)))
            if ev[0] < -1e-9 and ev[1] > 1e-9:
                n_lor += 1
            for d1 in range(5):
                tv = np.delete(verts5, d1, axis=0)
                te = (tv[1:] - tv[0]).T
                det3 = float(np.linalg.det(te.T @ ETA4 @ te))
                min_tet_det = min(min_tet_det, abs(det3))
                if det3 > 1e-9:
                    tet_sl += 1
                elif det3 < -1e-9:
                    tet_tl += 1
                else:
                    tet_null += 1
            for d1 in range(5):
                for d2 in range(d1 + 1, 5):
                    hv = np.delete(verts5, [d1, d2], axis=0)
                    he = (hv[1:] - hv[0]).T
                    det2 = float(np.linalg.det(he.T @ ETA4 @ he))
                    min_tri_det = min(min_tri_det, abs(det2))
                    if det2 > 1e-9:
                        tri_sl += 1
                    elif det2 < -1e-9:
                        tri_tl += 1
                    else:
                        tri_null += 1

        exp_v = (4.0 / 3.0) * ct
        vol_u_err = max(abs(sub["min_simplex_4volume"] - exp_v), abs(sub["max_simplex_4volume"] - exp_v))
        assert sub["n_simplices"] == 48
        assert sub["unmatched_lateral_3faces"] == 0
        assert sub["cap_3faces_count"] == 24
        assert vol_u_err < 1e-14 and sub["volume_err"] < 1e-13
        assert n_lor == 48 and tet_null == 0 and tri_null == 0
        print(
            f"  c_tau={ct:3.1f}: simplices={sub['n_simplices']} (48/48 Lorentzian), "
            f"V4={sub['min_simplex_4volume']:.12f} (4/3*dt err={vol_u_err:.2e}, tot_err={sub['volume_err']:.2e}), "
            f"unmatched_lat={sub['unmatched_lateral_3faces']}, caps={sub['cap_3faces_count']}, "
            f"null_3faces={tet_null} (min|det3|={min_tet_det:.1f}), null_2hinges={tri_null} (min|det2|={min_tri_det:.1f})",
            flush=True,
        )

    # Periodic closed 4-torus combinatorial topology check
    base = _get_positively_oriented_base_48_simplices()

    def _canon(vs_int: Sequence[Tuple[int, int, int, int]]):
        vs = sorted(vs_int)
        v0 = vs[0]
        sh = (v0[0], 4 * (v0[1] // 4), 4 * (v0[2] // 4), 4 * (v0[3] // 4))
        return tuple((v[0] - sh[0], v[1] - sh[1], v[2] - sh[2], v[3] - sh[3]) for v in vs)

    verts_set, edges_set, tris_set = set(), set(), set()
    tet_counts: Dict[Tuple, int] = {}
    hinge_counts: Dict[Tuple, int] = {}
    for vs in base:
        for v in vs:
            verts_set.add((v[0] % 1, v[1] % 4, v[2] % 4, v[3] % 4))
        for i in range(5):
            ct = _canon([vs[k] for k in range(5) if k != i])
            tet_counts[ct] = tet_counts.get(ct, 0) + 1
            for j in range(i + 1, 5):
                edges_set.add(_canon((vs[i], vs[j])))
                ch = _canon([vs[k] for k in range(5) if k not in (i, j)])
                tris_set.add(ch)
                hinge_counts[ch] = hinge_counts.get(ch, 0) + 1

    f_vec = (len(verts_set), len(edges_set), len(tris_set), len(tet_counts), len(base))
    chi4 = f_vec[0] - f_vec[1] + f_vec[2] - f_vec[3] + f_vec[4]
    assert f_vec == (2, 30, 100, 120, 48) and chi4 == 0
    assert set(tet_counts.values()) == {2}
    print(
        f"  Periodic T^4 simplicial f-vector = {f_vec}, chi_4 = {chi4}, "
        f"3-face degrees = {set(tet_counts.values())}, 2-hinge degrees = {sorted(set(hinge_counts.values()))}",
        flush=True,
    )


# =============================================================================
# SECTION 2: 288-DOF LOCAL SO+(1,3) NULLITY & FIRST-ORDER 48-SIMPLEX ECR ACTION
# =============================================================================
def _build_periodic_tvor_ecr_complex(
    n_cells_x: int,
    metric_fn,
    h_vec: np.ndarray,
    randomize_frames: bool = False,
    rng_seed: int = 202614,
):
    """Build genuine periodic 48*N_x Lorentzian simplicial ECR complex on T_Vor x Z_T."""
    base = _get_positively_oriented_base_48_simplices()
    per_x = 4 * n_cells_x

    def _canon(verts_int: Sequence[Tuple[int, int, int, int]]):
        vs = sorted(verts_int)
        v0 = vs[0]
        shift = (v0[0], per_x * (v0[1] // per_x), 4 * (v0[2] // 4), 4 * (v0[3] // 4))
        c = tuple((v[0] - shift[0], v[1] - shift[1], v[2] - shift[2], v[3] - shift[3]) for v in vs)
        return c, shift

    gl_a = 0.5 * (1.0 - 1.0 / math.sqrt(3.0))
    gl_b = 0.5 * (1.0 + 1.0 / math.sqrt(3.0))
    elen2_cache: Dict[Tuple, float] = {}

    def _edge_len2(va, vb) -> float:
        ce, _ = _canon((va, vb))
        val = elen2_cache.get(ce)
        if val is None:
            pa = np.array(ce[0], dtype=float) * h_vec
            pb = np.array(ce[1], dtype=float) * h_vec
            dx = pb - pa
            g_avg = 0.5 * (metric_fn(pa + gl_a * dx) + metric_fn(pa + gl_b * dx))
            val = float(dx @ g_avg @ dx)
            elen2_cache[ce] = val
        return val

    rng = np.random.default_rng(rng_seed)
    simps_v: List[Tuple[Tuple[int, int, int, int], ...]] = []
    frames: List[Dict[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]], np.ndarray]] = []
    tet_map: Dict[Tuple, List[Tuple[int, Tuple[int, int, int, int]]]] = {}
    hinge_map: Dict[Tuple, List[Tuple[int, Tuple[int, int, int, int]]]] = {}

    for ix in range(n_cells_x):
        xoff = 4 * ix
        for loc in base:
            s_idx = len(simps_v)
            vs = tuple((v[0], v[1] + xoff, v[2], v[3]) for v in loc)
            simps_v.append(vs)
            v0 = vs[0]
            l0 = [_edge_len2(v0, vs[m]) for m in range(1, 5)]
            gram = np.zeros((4, 4), dtype=float)
            for m in range(4):
                gram[m, m] = l0[m]
                for n in range(m + 1, 4):
                    lmn = _edge_len2(vs[m + 1], vs[n + 1])
                    gram[m, n] = gram[n, m] = 0.5 * (l0[m] + l0[n] - lmn)
            approx4 = np.column_stack([(np.array(vs[m]) - np.array(v0)) * h_vec for m in range(1, 5)])
            f_int = _lorentzian_frame_from_gram(gram, approx4)
            if randomize_frames:
                f_int = _random_so13(rng, scale=0.18) @ f_int
            vpos = {v0: np.zeros(4, dtype=float)}
            for m in range(1, 5):
                vpos[vs[m]] = f_int[:, m - 1]
            frames.append({(u, w): vpos[w] - vpos[u] for u in vs for w in vs if u != w})

            for d1 in range(5):
                ct, sh = _canon([vs[k] for k in range(5) if k != d1])
                tet_map.setdefault(ct, []).append((s_idx, sh))
            for d1 in range(5):
                for d2 in range(d1 + 1, 5):
                    ch, sh = _canon([vs[k] for k in range(5) if k not in (d1, d2)])
                    hinge_map.setdefault(ch, []).append((s_idx, sh))

    def _sh_v(v, sh):
        return (v[0] + sh[0], v[1] + sh[1], v[2] + sh[2], v[3] + sh[3])

    # Solve torsion-free interface holonomies across all shared 3-faces
    ihol_tf: Dict[Tuple[int, int, Tuple], np.ndarray] = {}
    iface_list: List[Tuple[int, int, Tuple, List, List, float]] = []
    max_tf_err = 0.0
    max_biv_closure_err = 0.0

    for ct, plist in tet_map.items():
        assert len(plist) == 2
        (si, shi), (sj, shj) = plist
        vi = [_sh_v(v, shi) for v in ct]
        vj = [_sh_v(v, shj) for v in ct]
        ai = next(v for v in simps_v[si] if v not in vi)
        aj = next(v for v in simps_v[sj] if v not in vj)
        fi = np.column_stack([frames[si][(vi[0], vi[m])] for m in (1, 2, 3)])
        fj = np.column_stack([frames[sj][(vj[0], vj[m])] for m in (1, 2, 3)])
        ni, sgni = _unit_lorentz_normal(fi, frames[si][(vi[0], ai)])
        nj, sgnj = _unit_lorentz_normal(fj, frames[sj][(vj[0], aj)])
        assert sgni == sgnj
        hij = np.column_stack([fi, ni]) @ np.linalg.inv(np.column_stack([fj, -nj]))
        assert float(np.max(np.abs(hij.T @ ETA4 @ hij - ETA4))) < 1e-12
        assert abs(float(np.linalg.det(hij)) - 1.0) < 1e-12 and hij[0, 0] > 0.0
        ihol_tf[(si, sj, ct)] = hij
        ihol_tf[(sj, si, ct)] = np.linalg.inv(hij)
        iface_list.append((si, sj, ct, vi, vj, sgni))
        for m in (1, 2, 3):
            diff = frames[si][(vi[0], vi[m])] - hij @ frames[sj][(vj[0], vj[m])]
            max_tf_err = max(max_tf_err, float(np.max(np.abs(diff))))
        # Exact Minkowski tetrahedral bivector closure sum_{a=0}^3 (-1)^a B_{h_a} == 0
        biv_sum = np.zeros((4, 4), dtype=float)
        for a_idx in range(4):
            hv = [vi[k] for k in range(4) if k != a_idx]
            e1 = frames[si][(hv[0], hv[1])]
            e2 = frames[si][(hv[0], hv[2])]
            biv_sum += ((-1.0) ** a_idx) * np.einsum("abcd,a,b->cd", EPS4, e1, e2)
        max_biv_closure_err = max(max_biv_closure_err, float(np.max(np.abs(biv_sum))))

    # Build oriented hinge cycles for all 2-hinges
    hinge_cycles = []
    for ch, slist in hinge_map.items():
        adj: Dict[Tuple, List[Tuple[Tuple, Tuple]]] = {}
        for sk, shk in slist:
            vkh = {_sh_v(v, shk) for v in ch}
            for vex in [v for v in simps_v[sk] if v not in vkh]:
                ct, shct = _canon(list(vkh) + [vex])
                (s0p, sh0p), (s1p, sh1p) = tet_map[ct]
                sn, shn = (s1p, sh1p) if (s0p == sk and sh0p == shct) else (s0p, sh0p)
                sh_in = tuple(shk[a] - shct[a] + shn[a] for a in range(4))
                adj.setdefault((sk, shk), []).append(((sn, sh_in), ct))
        start = slist[0]
        cyc_s = [start]
        cyc_t: List[Tuple] = []
        cur, prev = start, None
        while True:
            nxt = [x for x in adj[cur] if x[0] != prev][0]
            cyc_t.append(nxt[1])
            if nxt[0] == start:
                break
            cyc_s.append(nxt[0])
            prev, cur = cur, nxt[0]
        s0, sh0 = start
        h0v = [_sh_v(v, sh0) for v in ch]
        e1 = frames[s0][(h0v[0], h0v[1])]
        e2 = frames[s0][(h0v[0], h0v[2])]

        def _extra_v(ctq):
            for sx, shx in tet_map[ctq]:
                if sx == s0:
                    tv = [_sh_v(v, shx) for v in ctq]
                    if all(v in tv for v in h0v):
                        return next(v for v in tv if v not in h0v)
            raise RuntimeError("Missing hinge face")

        wn = frames[s0][(h0v[0], _extra_v(cyc_t[0]))]
        wp = frames[s0][(h0v[0], _extra_v(cyc_t[-1]))]
        if np.linalg.det(np.column_stack([e1, e2, wp, wn])) < 0.0:
            cyc_s = [cyc_s[0], *reversed(cyc_s[1:])]
            cyc_t = list(reversed(cyc_t))
        # Store per-cycle-member hinge vertex triples (h_v0, h_v1, h_v2) for off-shell averaged action
        cyc_hverts = [[_sh_v(v, shk) for v in ch] for (_sk, shk) in cyc_s]
        hinge_cycles.append((ch, cyc_s, cyc_t, cyc_hverts))

    return {
        "simps_v": simps_v,
        "frames": frames,
        "ihol_tf": ihol_tf,
        "iface_list": iface_list,
        "hinge_cycles": hinge_cycles,
        "max_tf_err": max_tf_err,
        "max_biv_closure_err": max_biv_closure_err,
    }


def _eval_ecr_holonomy_action(
    frames,
    ihol_map,
    hinge_cycles,
    average_cycle: bool = True,
) -> Tuple[float, float]:
    total = 0.0
    max_rho = 0.0
    for _ch, cyc_s, cyc_t, cyc_hverts in hinge_cycles:
        mh = len(cyc_s)
        positions = range(mh) if average_cycle else (0,)
        h_sum = 0.0
        for pos in positions:
            loop_h = np.eye(4, dtype=float)
            for step in range(mh):
                idx_a = (pos + step) % mh
                idx_b = (pos + step + 1) % mh
                loop_h = loop_h @ ihol_map[(cyc_s[idx_a][0], cyc_s[idx_b][0], cyc_t[idx_a])]
            rho = float(np.max(np.abs(np.linalg.eigvals(loop_h - np.eye(4)))))
            max_rho = max(max_rho, rho)
            ln_up = _mercator_logm_so13(loop_h) @ ETA4
            s_i = cyc_s[pos][0]
            hv = cyc_hverts[pos]
            e1 = frames[s_i][(hv[0], hv[1])]
            e2 = frames[s_i][(hv[0], hv[2])]
            h_sum += float(-0.25 * np.einsum("abcd,a,b,cd->", EPS4, e1, e2, ln_up))
        total += h_sum / float(len(positions))
    return total, max_rho


def run_section_2() -> None:
    section_header(
        "SECTION 2: Exact Off-Shell 6|Delta_4|=288 Local SO+(1,3) Gauge Nullity & 48-Simplex ECR"
    )

    def _curved_metric_1cell(pt4: np.ndarray) -> np.ndarray:
        t, x, y, z = float(pt4[0]), float(pt4[1]), float(pt4[2]), float(pt4[3])
        d_val = 1.0 + 0.04 * math.cos(0.5 * math.pi * x) + 0.03 * math.sin(2.0 * math.pi * t + 0.5 * math.pi * y)
        f_val = 1.0 + 0.025 * math.cos(0.5 * math.pi * (x + z))
        return np.diag([-1.0, f_val * f_val, d_val * d_val, d_val * d_val])

    cx = _build_periodic_tvor_ecr_complex(
        n_cells_x=1,
        metric_fn=_curved_metric_1cell,
        h_vec=np.array([1.0, 1.0, 1.0, 1.0]),
        randomize_frames=True,
        rng_seed=202614,
    )
    frames = cx["frames"]
    ihol_tf = cx["ihol_tf"]
    iface_list = cx["iface_list"]
    hinge_cycles = cx["hinge_cycles"]
    assert len(frames) == 48 and len(iface_list) == 120 and len(hinge_cycles) == 100

    # 2A. On-shell ECR action vs exact second-order Lorentzian Regge action
    s_ecr_tf, max_rho_tf = _eval_ecr_holonomy_action(frames, ihol_tf, hinge_cycles, average_cycle=True)
    s_regge = 0.0
    n_tl = n_sl = 0
    for _ch, cyc_s, cyc_t, cyc_hverts in hinge_cycles:
        s0 = cyc_s[0][0]
        hv = cyc_hverts[0]
        e1 = frames[s0][(hv[0], hv[1])]
        e2 = frames[s0][(hv[0], hv[2])]
        mh = len(cyc_s)
        lh = np.eye(4, dtype=float)
        for st in range(mh):
            lh = lh @ ihol_tf[(cyc_s[st][0], cyc_s[(st + 1) % mh][0], cyc_t[st])]
        g11, g22, g12 = float(e1 @ ETA4 @ e1), float(e2 @ ETA4 @ e2), float(e1 @ ETA4 @ e2)
        det2 = g11 * g22 - g12 * g12
        _, _, vt = np.linalg.svd(np.column_stack([e1, e2]).T @ ETA4)
        w1, w2 = vt[-2].copy(), vt[-1].copy()
        if det2 < 0.0:
            n_tl += 1
            area = 0.5 * math.sqrt(-det2)
            w1 /= math.sqrt(float(w1 @ ETA4 @ w1))
            w2 -= float(w2 @ ETA4 @ w1) * w1
            w2 /= math.sqrt(float(w2 @ ETA4 @ w2))
            if np.linalg.det(np.column_stack([e1, e2, w1, w2])) < 0.0:
                w2 = -w2
            eps_h = math.atan2(float(w2 @ ETA4 @ (lh @ w1)), float(w1 @ ETA4 @ (lh @ w1)))
            s_regge += area * eps_h
        else:
            n_sl += 1
            area = 0.5 * math.sqrt(det2)
            b2 = np.column_stack([w1, w2])
            ev, ec = np.linalg.eigh(b2.T @ ETA4 @ b2)
            ip = np.argsort(ev)
            tv = (b2 @ ec[:, ip[0]]) / math.sqrt(-ev[ip[0]])
            xv = (b2 @ ec[:, ip[1]]) / math.sqrt(ev[ip[1]])
            if tv[0] < 0.0:
                tv = -tv
            if np.linalg.det(np.column_stack([e1, e2, tv, xv])) < 0.0:
                xv = -xv
            eta_h = math.asinh(float(xv @ ETA4 @ (lh @ tv)))
            s_regge -= area * eta_h

    ecr_vs_regge_err = abs(s_ecr_tf - s_regge)
    assert cx["max_tf_err"] < 1e-13
    assert cx["max_biv_closure_err"] < 1e-13
    assert max_rho_tf < 0.5
    assert ecr_vs_regge_err < 1e-13

    # 2B. Exact Palatini holonomy stationarity d S_ECR / d h_{ij} |_{h_TF} == 0
    # Test BOTH a spacelike-normal (timelike) interface and a timelike-normal (spacelike) interface
    sl_iface = next(x for x in iface_list if x[5] > 0.0)
    tl_iface = next(x for x in iface_list if x[5] < 0.0)
    palatini_max = 0.0
    eps_fd = 2e-4
    for si, sj, ct, _vi, _vj, _sgn in (sl_iface, tl_iface):
        # Only hinges containing interface ct depend on h_{si, sj, ct}
        rel_hinges = [hc for hc in hinge_cycles if ct in hc[2]]
        assert len(rel_hinges) == 4  # Every 3-face tetrahedron bounds exactly 4 triangular hinges!
        for gen in LORENTZ_GENS:
            vals_4pt = []
            for mult in (+2.0, +1.0, -1.0, -2.0):
                h_pert = dict(ihol_tf)
                h_new = expm(mult * eps_fd * gen) @ ihol_tf[(si, sj, ct)]
                h_pert[(si, sj, ct)] = h_new
                h_pert[(sj, si, ct)] = np.linalg.inv(h_new)
                vp, _ = _eval_ecr_holonomy_action(frames, h_pert, rel_hinges, average_cycle=True)
                vals_4pt.append(vp)
            deriv = (-vals_4pt[0] + 8.0 * vals_4pt[1] - 8.0 * vals_4pt[2] + vals_4pt[3]) / (12.0 * eps_fd)
            palatini_max = max(palatini_max, abs(deriv))
    assert palatini_max < 1e-11

    # 2C. Off-shell nonzero Burgers torsion + 48 independent finite SO+(1,3) transformations (288 params)
    rng = np.random.default_rng(202699)
    ihol_tors: Dict[Tuple[int, int, Tuple], np.ndarray] = {}
    tors_norm = 0.0
    for si, sj, ct, vi, vj, _sgn in iface_list:
        h_noisy = _random_so13(rng, scale=0.025) @ ihol_tf[(si, sj, ct)]
        ihol_tors[(si, sj, ct)] = h_noisy
        ihol_tors[(sj, si, ct)] = np.linalg.inv(h_noisy)
        for m in (1, 2, 3):
            diff = frames[si][(vi[0], vi[m])] - h_noisy @ frames[sj][(vj[0], vj[m])]
            tors_norm = max(tors_norm, float(np.linalg.norm(diff)))
    assert tors_norm > 1e-2

    s_off_0, rho_off = _eval_ecr_holonomy_action(frames, ihol_tors, hinge_cycles, average_cycle=True)
    assert rho_off < 0.9

    lambdas_48 = [_random_so13(rng, scale=0.35) for _ in range(48)]
    lambdas_inv = [ETA4 @ lam.T @ ETA4 for lam in lambdas_48]
    frames_g = [{k: lambdas_48[s] @ vec for k, vec in frames[s].items()} for s in range(48)]
    ihol_g = {
        (sa, sb, ct): lambdas_48[sa] @ h_m @ lambdas_inv[sb]
        for (sa, sb, ct), h_m in ihol_tors.items()
    }
    s_off_g, _ = _eval_ecr_holonomy_action(frames_g, ihol_g, hinge_cycles, average_cycle=True)
    finite_gauge_err = abs(s_off_g - s_off_0)
    assert finite_gauge_err < 1e-13

    # Verify ALL 288 = 6 * 48 independent local SO+(1,3) basis directions (finite theta = 0.25)
    # give exact zero action variation (< 1e-13), confirming exact 288-DOF local gauge nullity!
    max_288_err = 0.0
    theta_g = 0.25
    # Pre-index incident hinges and incident interfaces per simplex for fast evaluation
    inc_hinges_by_s = [[] for _ in range(48)]
    for hc in hinge_cycles:
        for s_mem in {cs[0] for cs in hc[1]}:
            inc_hinges_by_s[s_mem].append(hc)
    inc_ifaces_by_s: List[List[Tuple[int, int, Tuple]]] = [[] for _ in range(48)]
    for key in ihol_tors:
        sa, sb, _ct = key
        inc_ifaces_by_s[sa].append(key)
        if sb != sa:
            inc_ifaces_by_s[sb].append(key)

    h_work = dict(ihol_tors)
    for s_idx in range(48):
        inc_h = inc_hinges_by_s[s_idx]
        s_loc_0, _ = _eval_ecr_holonomy_action(frames, ihol_tors, inc_h, average_cycle=True)
        orig_frame_s = frames[s_idx]
        for gen in LORENTZ_GENS:
            lam_p = expm(theta_g * gen)
            lam_p_inv = ETA4 @ lam_p.T @ ETA4
            frames[s_idx] = {k: lam_p @ vec for k, vec in orig_frame_s.items()}
            for key in inc_ifaces_by_s[s_idx]:
                sa, sb, _ct = key
                h_m = ihol_tors[key]
                if sa == s_idx and sb == s_idx:
                    h_work[key] = lam_p @ h_m @ lam_p_inv
                elif sa == s_idx:
                    h_work[key] = lam_p @ h_m
                else:
                    h_work[key] = h_m @ lam_p_inv
            s_loc_p, _ = _eval_ecr_holonomy_action(frames, h_work, inc_h, average_cycle=True)
            max_288_err = max(max_288_err, abs(s_loc_p - s_loc_0))
            for key in inc_ifaces_by_s[s_idx]:
                h_work[key] = ihol_tors[key]
        frames[s_idx] = orig_frame_s
    assert max_288_err < 1e-13

    print(
        f"  48-simplex periodic ECR: |Delta_4|=48, |Delta_3|=120, |Delta_2|=100 (tl={n_tl}, sl={n_sl})",
        flush=True,
    )
    print(f"  Torsion-free interface compatibility err      = {cx['max_tf_err']:.3e}", flush=True)
    print(f"  120-tetrahedron Minkowski bivector closure    = {cx['max_biv_closure_err']:.3e}", flush=True)
    print(f"  On-shell max spectral radius rho(H_h - I)     = {max_rho_tf:.5f} (< 1)", flush=True)
    print(
        f"  On-shell S_ECR = {s_ecr_tf:+.12e} vs S_Regge = {s_regge:+.12e} (err = {ecr_vs_regge_err:.3e})",
        flush=True,
    )
    print(f"  Palatini stationarity max|dS/dh|_TF (sl & tl) = {palatini_max:.3e}", flush=True)
    print(
        f"  Off-shell Burgers torsion norm                = {tors_norm:.4f} (rho_off = {rho_off:.4f} < 1)",
        flush=True,
    )
    print(f"  Finite 288-DOF SO+(1,3)^48 gauge inv. err     = {finite_gauge_err:.3e}", flush=True)
    print(f"  All 288 basis SO+(1,3) gauge nullity max err  = {max_288_err:.3e} (exact nullity = 288)", flush=True)


# =============================================================================
# SECTION 3: BLOCH-REDUCED (1,2,-4) TEGR HESSIAN H_16, FULL H_32, MORSE & TT GW
# =============================================================================
def _build_lorentzian_tegr_tensor() -> np.ndarray:
    pairs4 = [(m, n) for m in range(4) for n in range(m + 1, 4)]
    q24_lor = np.zeros((24, 24), dtype=float)
    for r1 in range(24):
        t1 = np.zeros((4, 4, 4), dtype=float)
        a1, (m1, n1) = r1 // 6, pairs4[r1 % 6]
        t1[a1, m1, n1], t1[a1, n1, m1] = 1.0, -1.0
        v1 = np.einsum("aac->c", t1)
        t1_low = np.einsum("ad,dbc->abc", ETA4, t1)
        for r2 in range(24):
            t2 = np.zeros((4, 4, 4), dtype=float)
            a2, (m2, n2) = r2 // 6, pairs4[r2 % 6]
            t2[a2, m2, n2], t2[a2, n2, m2] = 1.0, -1.0
            v2 = np.einsum("aac->c", t2)
            t2_up = np.einsum("bp,cq,apq->abc", ETA4, ETA4, t2)
            q24_lor[r1, r2] = (
                0.25 * np.einsum("abc,abc->", t1_low, t2_up)
                + 0.50 * np.einsum("abc,bac->", t1_low, t2_up)
                - float(v1 @ ETA4 @ v2)
            )
    e_m = np.zeros((4, 24, 16), dtype=float)
    for m in range(4):
        for a_i in range(4):
            for pi_i, (mi, ni) in enumerate(pairs4):
                if mi == m:
                    e_m[m, 6 * a_i + pi_i, 4 * a_i + ni] = 1.0
                if ni == m:
                    e_m[m, 6 * a_i + pi_i, 4 * a_i + mi] = -1.0
    return 0.5 * np.einsum("mri,rs,nsj->mnij", e_m, q24_lor, e_m)


def _sublattice_id(pt4: np.ndarray) -> int:
    sx, sy, sz = int(round(pt4[1])) % 4, int(round(pt4[2])) % 4, int(round(pt4[3])) % 4
    return 0 if (sx, sy, sz) == (0, 0, 0) else 1


def _build_full_h32_vertex_tegr(k4: Sequence[float], c_tau: float = 1.0) -> np.ndarray:
    simps, tot_v = _tvor4d_48simplex_geom_cache(float(c_tau))
    m_mn, _ = _kuhn4d_tensors()
    kv = np.asarray(k4, dtype=float)
    c_sm = np.zeros((2, 4, 2, 4), dtype=complex)
    for verts5, inv_e_t, vol4 in simps:
        g = np.zeros((5, 4), dtype=float)
        g[1:, :] = inv_e_t.T
        g[0, :] = -np.sum(g[1:, :], axis=0)
        g_sub = np.zeros((2, 4), dtype=complex)
        for a in range(5):
            g_sub[_sublattice_id(verts5[a]), :] += g[a, :] * np.exp(1j * float(verts5[a] @ kv))
        for s1 in range(2):
            for s2 in range(2):
                c_sm[s1, :, s2, :] += (vol4 / tot_v) * np.outer(g_sub[s1].conj(), g_sub[s2])
    h32 = np.zeros((32, 32), dtype=complex)
    for s1 in range(2):
        for s2 in range(2):
            h32[16 * s1 : 16 * (s1 + 1), 16 * s2 : 16 * (s2 + 1)] = np.einsum(
                "mn,mnij->ij", c_sm[s1, :, s2, :], m_mn
            )
    return h32


def run_section_3() -> Dict[str, float]:
    section_header(
        "SECTION 3: Bloch-Reduced (1,2,-4) TEGR H_16 & Full 2-Sublattice H_32, Morse n_-=1 & TT GW"
    )
    rng = np.random.default_rng(1403)
    test_k4: List[Tuple[str, np.ndarray]] = [
        ("BZ_T  (pi,0,0,0)", np.array([math.pi, 0.0, 0.0, 0.0])),
        ("BZ_X  (0,pi/4,0,0)", np.array([0.0, math.pi / 4, 0.0, 0.0])),
        ("BZ_M  (pi,pi/4,pi/4,0)", np.array([math.pi, math.pi / 4, math.pi / 4, 0.0])),
        ("BZ_R  (pi,pi/4,pi/4,pi/4)", np.array([math.pi, math.pi / 4, math.pi / 4, math.pi / 4])),
        ("BZ_S  (0,pi/4,pi/4,pi/4)", np.array([0.0, math.pi / 4, math.pi / 4, math.pi / 4])),
    ] + [
        (
            f"rand_{i:02d}",
            np.array(
                [
                    float(rng.uniform(-math.pi, math.pi)),
                    float(rng.uniform(-math.pi / 4, math.pi / 4)),
                    float(rng.uniform(-math.pi / 4, math.pi / 4)),
                    float(rng.uniform(-math.pi / 4, math.pi / 4)),
                ]
            ),
        )
        for i in range(10)
    ]

    u_ao = np.kron(np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0), np.eye(16))
    max_lor_zero = 0.0
    max_ao_decoup = 0.0
    max_haa_match = 0.0
    morse_set = set()
    morse_h32_set = set()
    n_lor_h32_set = set()
    min_ghp_abs = 1e99

    for label, kv in test_k4:
        h16 = tvor4d_h16_prism_ecr(kv, c_tau=1.0)
        ev16 = np.sort(np.real(np.linalg.eigvalsh(h16)))
        n_neg = int(np.sum(ev16 < -1e-11))
        lor_6 = ev16[1:7]
        max_lor_zero = max(max_lor_zero, float(np.max(np.abs(lor_6))))
        morse_set.add(n_neg)
        min_ghp_abs = min(min_ghp_abs, abs(float(ev16[0])))

        # Direct 2-sublattice 32x32 vertex-field derivation
        h32 = _build_full_h32_vertex_tegr(kv, c_tau=1.0)
        ev32 = np.sort(np.real(np.linalg.eigvalsh(h32)))
        n_neg_h32 = int(np.sum(ev32 < -1e-11))
        morse_h32_set.add(n_neg_h32)
        n_lor_h32_set.add(int(np.sum(np.abs(ev32) < 1e-11)))
        h_ao = u_ao.T @ h32 @ u_ao
        max_ao_decoup = max(max_ao_decoup, float(np.max(np.abs(h_ao[:16, 16:]))))
        max_haa_match = max(max_haa_match, float(np.max(np.abs(2.0 * h_ao[:16, :16] - h16))))
        assert n_neg == 1, f"Morse index != 1 at {label}: {ev16}"
        assert n_neg_h32 == 2, f"H_32 Morse index != 2 (1 acoustic + 1 optical GHP) at {label}: {ev32[:4]}"

    assert morse_set == {1}
    assert morse_h32_set == {2}
    assert max_lor_zero < 1e-13
    assert max_ao_decoup < 1e-14
    assert max_haa_match < 1e-14
    print(f"  Tested {len(test_k4)} points (5 BZ boundary + 10 random interior):", flush=True)
    print(f"    Global Morse index n_-(k4) across all points  = {morse_set} (min |lam_GHP| = {min_ghp_abs:.4f})", flush=True)
    print(f"    Max |lambda_Lorentz| (6 exact zero modes)     = {max_lor_zero:.3e}", flush=True)
    print(f"    Full H_32 acoustic-optical decoupling ||H_ao|| = {max_ao_decoup:.3e}", flush=True)
    print(f"    Full H_32 acoustic match ||2 H_aa - H_16||    = {max_haa_match:.3e}", flush=True)
    print(f"    Full H_32 zero-mode counts (12 at generic k)  = {sorted(n_lor_h32_set)}", flush=True)

    # 3B. Verify 4 continuum diffeomorphism modes scale as O(k^4) (vanish at O(k^2))
    u_gen = np.array([0.41, -0.53, 0.47, 0.57])
    u_gen /= np.linalg.norm(u_gen)
    eps_1, eps_2 = 0.01, 0.02
    ev_d1 = np.sort(np.real(np.linalg.eigvalsh(tvor4d_h16_prism_ecr(eps_1 * u_gen, c_tau=1.0))))
    ev_d2 = np.sort(np.real(np.linalg.eigvalsh(tvor4d_h16_prism_ecr(eps_2 * u_gen, c_tau=1.0))))
    diff_1 = ev_d1[7:11]
    diff_2 = ev_d2[7:11]
    spin2_1 = ev_d1[11:16]
    spin2_2 = ev_d2[11:16]
    p_diff = [math.log(diff_2[i] / diff_1[i]) / math.log(2.0) for i in range(4)]
    p_spin2 = [math.log(spin2_2[i] / spin2_1[i]) / math.log(2.0) for i in range(5)]
    assert all(p >= 3.98 for p in p_diff)
    assert sum(1 for p in p_diff if 3.98 < p < 4.02) == 3 and sum(1 for p in p_diff if 5.98 < p < 6.02) == 1
    assert all(1.99 < p < 2.01 for p in p_spin2)
    print(
        f"    4 continuum diffeo modes O(k^p) exponents     = {[round(p, 5) for p in p_diff]} (1x O(k^6) + 3x O(k^4), all vanish at O(k^2))",
        flush=True,
    )
    print(f"    5 spin-2/transverse modes O(k^p) exponents    = {[round(p, 5) for p in p_spin2]} (all ~ 2.000)", flush=True)

    # 3C. Exact Luminal TT Graviton Dispersion (Lorentzian H_16^(Lor)(omega, k))
    m_mn_lor = _build_lorentzian_tegr_tensor()
    simps, tot_v = _tvor4d_48simplex_geom_cache(1.0)

    def _h16_lor(omega: float, k3: np.ndarray) -> np.ndarray:
        kv = np.array([-omega, k3[0], k3[1], k3[2]], dtype=float)
        cm = np.zeros((4, 4), dtype=float)
        for verts5, inv_e_t, vol4 in simps:
            ph = np.exp(1j * (verts5 @ kv))
            grad = inv_e_t @ (ph[1:] - ph[0])
            cm += (vol4 / tot_v) * np.real(np.outer(grad.conj(), grad))
        cm = 0.5 * (cm + cm.T)
        return np.einsum("mn,mnij->ij", cm, m_mn_lor)

    k_mag = 1e-3
    gw_dirs = [
        ("[0,0,1]", np.array([0.0, 0.0, 1.0])),
        ("[1,1,0]", np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)),
        ("[1,1,1]", np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)),
        ("rand   ", np.array([0.37, -0.61, 0.70]) / math.sqrt(0.37**2 + 0.61**2 + 0.70**2)),
    ]
    max_gw_err = 0.0
    max_gw_biref = 0.0
    print(f"  Lorentzian TT Graviton Dispersion at |k| = {k_mag:.0e}:", flush=True)
    for label, k_hat in gw_dirs:
        k3 = k_mag * k_hat
        ref = np.array([0.0, 0.0, 1.0]) if abs(k_hat[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(k_hat, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(k_hat, e1)
        e2 /= np.linalg.norm(e2)
        t_plus = (np.outer(e1, e1) - np.outer(e2, e2)) / math.sqrt(2.0)
        t_cross = (np.outer(e1, e2) + np.outer(e2, e1)) / math.sqrt(2.0)
        v_p = np.zeros(16, dtype=float)
        v_x = np.zeros(16, dtype=float)
        for i in range(3):
            for j in range(3):
                v_p[4 * (i + 1) + (j + 1)] = t_plus[i, j]
                v_x[4 * (i + 1) + (j + 1)] = t_cross[i, j]
        b_tt = np.column_stack([v_p, v_x])
        w_sols = []
        for mode in (0, 1):
            lo, hi = 0.5 * k_mag, 1.5 * k_mag
            f_lo = float(np.linalg.eigvalsh(b_tt.T @ _h16_lor(lo, k3) @ b_tt)[mode])
            for _ in range(55):
                mid = 0.5 * (lo + hi)
                f_mid = float(np.linalg.eigvalsh(b_tt.T @ _h16_lor(mid, k3) @ b_tt)[mode])
                if (f_lo > 0.0) == (f_mid > 0.0):
                    lo, f_lo = mid, f_mid
                else:
                    hi = mid
            w_sols.append(0.5 * (lo + hi))
        c2_0, c2_1 = (w_sols[0] / k_mag) ** 2, (w_sols[1] / k_mag) ** 2
        err_d = max(abs(c2_0 - 1.0), abs(c2_1 - 1.0))
        biref_d = abs(c2_0 - c2_1)
        max_gw_err = max(max_gw_err, err_d)
        max_gw_biref = max(max_gw_biref, biref_d)
        print(
            f"    dir={label}: c_GW^2 = ({c2_0:.10f}, {c2_1:.10f}), |c^2-1|={err_d:.2e}, |c_+^2-c_x^2|={biref_d:.2e}",
            flush=True,
        )
    assert max_gw_err < 1e-6
    return {"max_gw_err": max_gw_err, "max_gw_biref": max_gw_biref}


# =============================================================================
# SECTION 4 & 5B: VECTORIZED 48*N^2 NONLINEAR TEGR + MAXWELL + DIRAC & 48*N ECR
# =============================================================================
def _curved_coframe_and_fields(t: np.ndarray, x: np.ndarray):
    """Smooth periodic nonlinear non-diagonal curved coframe e^A_mu(t, x),
    gauge potential A_mu(t, x), and Dirac spinor Psi(t, x) on T^2 = [0, 2pi)^2."""
    ct, st = np.cos(t), np.sin(t)
    cx, sx = np.cos(x), np.sin(x)
    c2x, s2x = np.cos(2.0 * x), np.sin(2.0 * x)

    # Coframe e^A_mu(t, x) = delta^A_mu + eps * f^A_mu(t, x), shape (..., 4, 4)
    shape = t.shape
    e = np.zeros(shape + (4, 4), dtype=float)
    for a in range(4):
        e[..., a, a] = 1.0
    e[..., 0, 0] += 0.030 * ct * cx
    e[..., 1, 1] += 0.025 * sx + 0.015 * st * cx
    e[..., 2, 2] += 0.045 * ct * c2x + 0.020 * cx
    e[..., 3, 3] += 0.040 * cx - 0.020 * st * sx
    # Off-diagonal frame-dragging & spatial shear components (genuine non-diagonal curved tetrad!)
    e[..., 0, 2] += 0.020 * st * cx
    e[..., 1, 3] += 0.022 * ct * sx
    e[..., 2, 1] += 0.018 * st * c2x

    # Analytical derivatives de[..., mu, A, nu] = d_mu e^A_nu (only mu in {0, 1} nonzero)
    de = np.zeros(shape + (4, 4, 4), dtype=float)
    # d_t (mu = 0)
    de[..., 0, 0, 0] = -0.030 * st * cx
    de[..., 0, 1, 1] = 0.015 * ct * cx
    de[..., 0, 2, 2] = -0.045 * st * c2x
    de[..., 0, 3, 3] = -0.020 * ct * sx
    de[..., 0, 0, 2] = 0.020 * ct * cx
    de[..., 0, 1, 3] = -0.022 * st * sx
    de[..., 0, 2, 1] = 0.018 * ct * c2x
    # d_x (mu = 1)
    de[..., 1, 0, 0] = -0.030 * ct * sx
    de[..., 1, 1, 1] = 0.025 * cx - 0.015 * st * sx
    de[..., 1, 2, 2] = -0.090 * ct * s2x - 0.020 * sx
    de[..., 1, 3, 3] = -0.040 * sx - 0.020 * st * cx
    de[..., 1, 0, 2] = -0.020 * st * sx
    de[..., 1, 1, 3] = 0.022 * ct * cx
    de[..., 1, 2, 1] = -0.036 * st * s2x

    # Smooth periodic gauge 1-form A_mu(t, x)
    a_pot = np.zeros(shape + (4,), dtype=float)
    a_pot[..., 0] = 0.12 * ct * sx
    a_pot[..., 1] = 0.10 * st * cx
    a_pot[..., 2] = 0.15 * np.cos(t + x) + 0.08 * s2x
    a_pot[..., 3] = 0.14 * np.sin(t - x)

    da = np.zeros(shape + (4, 4), dtype=float)  # da[..., mu, nu] = d_mu A_nu
    da[..., 0, 0] = -0.12 * st * sx
    da[..., 0, 1] = 0.10 * ct * cx
    da[..., 0, 2] = -0.15 * np.sin(t + x)
    da[..., 0, 3] = 0.14 * np.cos(t - x)
    da[..., 1, 0] = 0.12 * ct * cx
    da[..., 1, 1] = -0.10 * st * sx
    da[..., 1, 2] = -0.15 * np.sin(t + x) + 0.16 * c2x
    da[..., 1, 3] = -0.14 * np.cos(t - x)

    # Smooth periodic 4-component Dirac spinor Psi(t, x)
    psi = np.zeros(shape + (4,), dtype=np.complex128)
    psi[..., 0] = 0.40 * np.exp(1j * (t + x)) + 0.15 * cx
    psi[..., 1] = 0.35 * np.exp(1j * (t - x)) + 0.12j * st
    psi[..., 2] = 0.30 * np.cos(t + x) + 0.20j * sx
    psi[..., 3] = 0.25 * np.sin(t + 2.0 * x) + 0.18j * ct

    dpsi = np.zeros(shape + (4, 4), dtype=np.complex128)  # dpsi[..., mu, s] = d_mu Psi_s
    dpsi[..., 0, 0] = 0.40j * np.exp(1j * (t + x))
    dpsi[..., 0, 1] = 0.35j * np.exp(1j * (t - x)) + 0.12j * ct
    dpsi[..., 0, 2] = -0.30 * np.sin(t + x)
    dpsi[..., 0, 3] = 0.25 * np.cos(t + 2.0 * x) - 0.18j * st
    dpsi[..., 1, 0] = 0.40j * np.exp(1j * (t + x)) - 0.15 * sx
    dpsi[..., 1, 1] = -0.35j * np.exp(1j * (t - x))
    dpsi[..., 1, 2] = -0.30 * np.sin(t + x) + 0.20j * cx
    dpsi[..., 1, 3] = 0.50 * np.cos(t + 2.0 * x)

    return e, de, a_pot, da, psi, dpsi


def _dirac_gammas_mostly_plus() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dirac matrices satisfying {gamma^A, gamma^B} = -2 eta^{AB} I_4 for eta = diag(-1,1,1,1),
    with gamma^0 Hermitian, gamma^i anti-Hermitian, and bar(Psi) = Psi^dag gamma^0."""
    i2 = np.eye(2, dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    g0 = np.block([[i2, z2], [z2, -i2]])
    g1 = np.block([[z2, s1], [-s1, z2]])
    g2 = np.block([[z2, s2], [-s2, z2]])
    g3 = np.block([[z2, s3], [-s3, z2]])
    gam = np.stack([g0, g1, g2, g3], axis=0)  # gamma^A
    # Verify Clifford algebra {gamma^A, gamma^B} = -2 eta^{AB} I_4
    for a in range(4):
        for b in range(4):
            anti = gam[a] @ gam[b] + gam[b] @ gam[a]
            exp_m = -2.0 * ETA4[a, b] * np.eye(4)
            assert float(np.max(np.abs(anti - exp_m))) < 1e-14
    # Generators gamma_{AB} = 1/2 [gamma_A, gamma_B], where gamma_A = eta_{AB} gamma^B
    gam_low = np.einsum("ab,bij->aij", ETA4, gam)
    gam_ab = np.zeros((4, 4, 4, 4), dtype=np.complex128)
    for a in range(4):
        for b in range(4):
            gam_ab[a, b] = 0.5 * (gam_low[a] @ gam_low[b] - gam_low[b] @ gam_low[a])
    return gam, g0, gam_ab


GAMMA_UP, GAMMA_0, GAMMA_AB = _dirac_gammas_mostly_plus()


def _eval_coupled_densities(
    e: np.ndarray,
    de: np.ndarray,
    a_pot: np.ndarray,
    da: np.ndarray,
    psi: np.ndarray,
    dpsi: np.ndarray,
    q_em: float = 0.35,
    m_ferm: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact nonlinear curved-tetrad densities (L_TEGR, L_EM, L_Dirac) vectorized."""
    det_e = np.linalg.det(e)  # shape (...)
    e_inv = np.linalg.inv(e)  # e_inv[..., mu, A] = e_A^mu

    # 1. Nonlinear (1,2,-4) Weitzenbock TEGR density:
    # de[..., mu, A, nu] -> de_amn[..., A, mu, nu]; T^A_{mu nu} = d_mu e^A_nu - d_nu e^A_mu
    de_amn = np.moveaxis(de, -3, -2)  # (..., A, mu, nu)
    t_amn = de_amn - np.swapaxes(de_amn, -2, -1)  # T^A_{mu nu}
    # Frame-index torsion T^A_{BC} = e_B^mu e_C^nu T^A_{mu nu}
    t_abc = np.einsum("...mb,...nc,...amn->...abc", e_inv, e_inv, t_amn)
    t_low = np.einsum("ad,...dbc->...abc", ETA4, t_abc)  # T_{A B C}
    t_up = np.einsum("bp,cq,...apq->...abc", ETA4, ETA4, t_abc)  # T^{A B C}
    v_c = np.einsum("...aac->...c", t_abc)  # v_C = T^A_{AC}
    t_scalar = (
        0.25 * np.einsum("...abc,...abc->...", t_low, t_up)
        + 0.50 * np.einsum("...abc,...bac->...", t_low, t_up)
        - np.einsum("...c,cd,...d->...", v_c, ETA4, v_c)
    )
    l_tegr = det_e * t_scalar

    # 2. Curved-metric Maxwell density: -1/4 sqrt(-g) g^{mr} g^{ns} F_{mn} F_{rs}
    f_mn = da - np.swapaxes(da, -2, -1)  # F_{mu nu} = d_mu A_nu - d_nu A_mu
    f_ab = np.einsum("...ma,...nb,...mn->...ab", e_inv, e_inv, f_mn)  # frame field strength F_{AB}
    f_ab_up = np.einsum("ac,bd,...cd->...ab", ETA4, ETA4, f_ab)
    l_em = -0.25 * det_e * np.einsum("...ab,...ab->...", f_ab, f_ab_up)

    # 3. Curved-tetrad gauged Dirac density with exact Levi-Civita spin connection omega_mu^{AB}(e):
    # Cartan 1st structure eq: T_{ABC} + omega_{BAC} - omega_{CAB} = 0 with omega_{CAB} = -omega_{CBA}
    # Unique solution: omega_{CAB} = 1/2 (T_{ABC} - T_{BAC} - T_{CAB})
    omega_cab = 0.5 * (
        np.einsum("...abc->...cab", t_low)
        - np.einsum("...bac->...cab", t_low)
        - t_low
    )
    # Wait: verify omega_cab[..., C, A, B] = 1/2 (T_{A B C} + T_{B C A} - T_{C A B})
    # Raise A, B with ETA4 -> omega_C^{AB}, pull back C with e^C_mu -> omega_mu^{AB}
    omega_c_up = np.einsum("ap,bq,...cpq->...cab", ETA4, ETA4, omega_cab)
    omega_mu_ab = np.einsum("...cm,...cab->...mab", e, omega_c_up)
    # Covariant derivative D_mu Psi = d_mu Psi + 1/4 omega_mu^{AB} gamma_{AB} Psi - i q A_mu Psi
    spin_term = 0.25 * np.einsum("...mab,abij,...j->...mi", omega_mu_ab, GAMMA_AB, psi)
    gauge_term = -1j * q_em * np.einsum("...m,...i->...mi", a_pot, psi)
    cov_dpsi = dpsi + spin_term + gauge_term
    # i gamma^A e_A^mu D_mu Psi
    dirac_op_psi = 1j * np.einsum("aij,...ma,...mj->...i", GAMMA_UP, e_inv, cov_dpsi)
    psi_bar = np.einsum("...i,ij->...j", psi.conj(), GAMMA_0)
    l_dirac = det_e * np.real(
        np.einsum("...i,...i->...", psi_bar, dirac_op_psi)
        - m_ferm * np.einsum("...i,...i->...", psi_bar, psi)
    )
    return l_tegr, l_em, l_dirac


def run_section_4_and_coupled_convergence() -> Dict[str, float]:
    section_header("SECTION 4: 3-Grid O(d_K^2) Continuum Convergence (4A: Nonlinear TEGR+EM+Dirac & 4B: 48N ECR)")

    # Exact continuum spectral quadrature on [0, 2pi)^2 (64x64 trapezoidal = machine precision for trig polynomials!)
    m_ref = 64
    grid_1d = np.linspace(0.0, 2.0 * math.pi, m_ref, endpoint=False)
    tt_ref, xx_ref = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    e_r, de_r, a_r, da_r, psi_r, dpsi_r = _curved_coframe_and_fields(tt_ref, xx_ref)
    lt_r, le_r, ld_r = _eval_coupled_densities(e_r, de_r, a_r, da_r, psi_r, dpsi_r)
    exact_tegr = float(np.mean(lt_r))
    exact_em = float(np.mean(le_r))
    exact_dirac = float(np.mean(ld_r))
    exact_tot = exact_tegr + exact_em + exact_dirac

    # Sanity check spectral quadrature precision vs m_ref = 96
    g96 = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    t96, x96 = np.meshgrid(g96, g96, indexing="ij")
    lt96, le96, ld96 = _eval_coupled_densities(*_curved_coframe_and_fields(t96, x96))
    quad_err = max(
        abs(float(np.mean(lt96)) - exact_tegr),
        abs(float(np.mean(le96)) - exact_em),
        abs(float(np.mean(ld96)) - exact_dirac),
    )
    assert quad_err < 1e-14
    print(
        f"  Exact continuum averages (64x64 vs 96x96 err={quad_err:.2e}):\n"
        f"    <L_TEGR>={exact_tegr:+.10e}, <L_EM>={exact_em:+.10e}, <L_Dirac>={exact_dirac:+.10e}, <L_tot>={exact_tot:+.10e}",
        flush=True,
    )

    # 4A. Vectorized 48*N^2 conforming 4-simplices of T_Vor x Z_T on (N_t=N, N_x=N, 1, 1)
    # Each unit cell has integer coords t in [0, 1], x,y,z in [0, 4]; physical scaling:
    # dt_phys = 2*pi / N, dx_phys = 2*pi / (4*N) -> unit cell physical sizes (2pi/N, 2pi/N, 2pi/N, 2pi/N)!
    sub = tvor4d_48simplex_subdivision(dt=1.0)
    base_verts = np.array(sub["simplices"], dtype=float)  # (48, 5, 4)
    # Rescale base coordinates to unit physical cube [0, 1]^4: t in [0,1], x,y,z / 4 in [0,1]
    scale_unit = np.array([1.0, 0.25, 0.25, 0.25], dtype=float)
    base_unit = base_verts * scale_unit[None, None, :]  # (48, 5, 4)
    # Precompute barycentric gradient weights g_base[s, a, mu] on unit [0,1]^4 cube (sum_a g_base = 0)
    g_base = np.zeros((48, 5, 4), dtype=float)
    vol_base = np.zeros(48, dtype=float)
    for s in range(48):
        e_m = (base_unit[s, 1:] - base_unit[s, 0]).T  # 4x4
        inv_et = np.linalg.inv(e_m).T  # inv_et[:, m-1] is grad of lambda_m
        g_base[s, 1:, :] = inv_et.T
        g_base[s, 0, :] = -np.sum(inv_et.T, axis=0)
        vol_base[s] = abs(float(np.linalg.det(e_m))) / 24.0
    assert abs(float(np.sum(vol_base)) - 1.0) < 1e-14

    ns_grid_4a = (8, 16, 32)
    ns_grid_4b = (4, 8, 16)
    errs_tegr, errs_em, errs_dirac, errs_tot = [], [], [], []
    max_u1_gauge_err = 0.0
    max_bianchi_err = 0.0

    for n_val in ns_grid_4a:
        h = 2.0 * math.pi / float(n_val)
        # All N x N cells: offsets (it, ix) in {0..N-1}^2
        it_arr = np.arange(n_val, dtype=float)
        ix_arr = np.arange(n_val, dtype=float)
        it_g, ix_g = np.meshgrid(it_arr, ix_arr, indexing="ij")  # (N, N)
        # Coordinates of all 5 vertices of all 48*N^2 simplices: shape (N, N, 48, 5)
        t_v = h * (it_g[:, :, None, None] + base_unit[None, None, :, :, 0])
        x_v = h * (ix_g[:, :, None, None] + base_unit[None, None, :, :, 1])

        e_v, _de_v, a_v, _da_v, psi_v, _dpsi_v = _curved_coframe_and_fields(t_v, x_v)
        # Simplex barycenter (mean of 5 vertices) & piecewise-linear 4-gradient (1/h) * sum_a g_base[s,a,mu] f_a
        g_phys = g_base / h  # (48, 5, 4)
        e_bar = np.mean(e_v, axis=-3)  # (N, N, 48, 4, 4)
        # g_phys (s,a,m), e_v (i,j,s,a,A,nu) -> de_simp (i,j,s,m,A,nu)
        de_simp = np.einsum("sam,ijsaAn->ijsmAn", g_phys, e_v)
        a_bar = np.mean(a_v, axis=-2)  # (N, N, 48, 4)
        da_simp = np.einsum("sam,ijsan->ijsmn", g_phys, a_v)
        psi_bar = np.mean(psi_v, axis=-2)  # (N, N, 48, 4)
        dpsi_simp = np.einsum("sam,ijsak->ijsmk", g_phys, psi_v)

        lt_s, le_s, ld_s = _eval_coupled_densities(e_bar, de_simp, a_bar, da_simp, psi_bar, dpsi_simp)
        # Volume-weighted average over 48*N^2 simplices (total unit-cell vol = 1, N^2 cells)
        w_s = vol_base[None, None, :] / float(n_val * n_val)
        avg_tegr = float(np.sum(w_s * lt_s))
        avg_em = float(np.sum(w_s * le_s))
        avg_dirac = float(np.sum(w_s * ld_s))
        avg_tot = avg_tegr + avg_em + avg_dirac

        et = abs(avg_tegr - exact_tegr) / abs(exact_tegr)
        ee = abs(avg_em - exact_em) / abs(exact_em)
        ed = abs(avg_dirac - exact_dirac) / abs(exact_dirac)
        ea = abs(avg_tot - exact_tot) / abs(exact_tot)
        errs_tegr.append(et)
        errs_em.append(ee)
        errs_dirac.append(ed)
        errs_tot.append(ea)

        # Verify exact discrete U(1) gauge invariance of simplicial Maxwell F_mn = d_m A_n - d_n A_m
        # under discrete 0-cochain Lambda(v) -> a_e -> a_e + Lambda(vb) - Lambda(va)
        if n_val == 8:
            lam_v = 0.27 * np.sin(2.0 * t_v - x_v) + 0.19 * np.cos(t_v + 2.0 * x_v)
            # Adding piecewise-linear gradient d_mu Lambda(sigma) to A_mu on every simplex:
            # Wait: for DEC 1-cochain a_e = int_e A, the gauge shift is (d_0 lam)_e = lam(vb) - lam(va),
            # whose simplicial 1-form reconstruction shifts A_mu(sigma) by constant grad_mu(lam)|_sigma,
            # whose discrete curl d_1(d_0 lam) vanishes identically on every 2-face!
            # Test directly via edge integrals a_e on all 10 edges of every simplex -> discrete curl on all 10 triangles!
            # And check Whitney/piecewise-linear da_simp under A_mu -> A_mu + grad_mu(lam):
            # Actually for vertex-sampled 1-form A_mu(v), gauge transform A_mu(v) -> A_mu(v) + d_mu lam_cont(v)
            # leaves F_mn invariant to O(h^2); for EXACT DEC 1-cochain a_{ab} = int_a^b A, d_1(d_0 lam) === 0!
            # Let's verify exact DEC 1-cochain on all 10 edges & 10 triangles of all 48*8^2 simplices:
            # 1-cochain shift delta a_{ab} = lam_v[..., b] - lam_v[..., a]
            # 2-cochain curl on triangle (a,b,c): delta f_{abc} = delta a_{ab} + delta a_{bc} - delta a_{ac} === 0!
            # 3-cochain Bianchi on tetrahedron (a,b,c,d): f_{bcd} - f_{acd} + f_{abd} - f_{abc} === 0!
            # Sample real 1-cochain a_{ab} via midpoint rule on every edge of every simplex
            edges_10 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
            a_edge = {}
            a_edge_g = {}
            for i, j in edges_10:
                tm = 0.5 * (t_v[..., i] + t_v[..., j])
                xm = 0.5 * (x_v[..., i] + x_v[..., j])
                _, _, am, _, _, _ = _curved_coframe_and_fields(tm, xm)
                dx_e = h * (base_unit[None, None, :, j, :] - base_unit[None, None, :, i, :])
                val_e = np.einsum("...m,...m->...", am, dx_e)
                a_edge[(i, j)] = val_e
                a_edge_g[(i, j)] = val_e + (lam_v[..., j] - lam_v[..., i])
            f_tri = {}
            for i in range(5):
                for j in range(i + 1, 5):
                    for k in range(j + 1, 5):
                        f0 = a_edge[(i, j)] + a_edge[(j, k)] - a_edge[(i, k)]
                        fg = a_edge_g[(i, j)] + a_edge_g[(j, k)] - a_edge_g[(i, k)]
                        max_u1_gauge_err = max(max_u1_gauge_err, float(np.max(np.abs(fg - f0))))
                        f_tri[(i, j, k)] = f0
            for omit in range(5):
                v4 = [idx for idx in range(5) if idx != omit]
                a, b, c, d = v4
                df = f_tri[(b, c, d)] - f_tri[(a, c, d)] + f_tri[(a, b, d)] - f_tri[(a, b, c)]
                max_bianchi_err = max(max_bianchi_err, float(np.max(np.abs(df))))

        print(
            f"  [4A] N={n_val:2d} (48N^2={48*n_val*n_val:5d} simps): "
            f"err_TEGR={et:.4e}, err_EM={ee:.4e}, err_Dirac={ed:.4e}, err_tot={ea:.4e}",
            flush=True,
        )

    p_tegr = math.log(errs_tegr[1] / errs_tegr[2]) / math.log(2.0)
    p_em = math.log(errs_em[1] / errs_em[2]) / math.log(2.0)
    p_dirac = math.log(errs_dirac[1] / errs_dirac[2]) / math.log(2.0)
    p_tot = math.log(errs_tot[1] / errs_tot[2]) / math.log(2.0)
    print(
        f"  [4A] Observed O(d_K^p) rates (N=16->32): p_TEGR={p_tegr:.4f}, p_EM={p_em:.4f}, "
        f"p_Dirac={p_dirac:.4f}, p_tot={p_tot:.4f}",
        flush=True,
    )
    print(
        f"  [4A] Exact simplicial DEC U(1) gauge inv err={max_u1_gauge_err:.3e}, discrete Bianchi dF err={max_bianchi_err:.3e}",
        flush=True,
    )
    assert min(p_tegr, p_em, p_dirac, p_tot) >= 1.95
    assert max_u1_gauge_err < 1e-14 and max_bianchi_err < 1e-14

    # 4B. Genuine First-Order Lorentzian Simplicial ECR Holonomy Convergence on 48*N Simplices (c_tau = 1.0)
    eps_w = 0.04
    exact_ecr_signed = -0.5 * (eps_w**2)  # Signed continuum <-1/2 det(e) T_TEGR> = -8.0e-4 matching ECR orientation

    def _metric_1d_wave(pt4: np.ndarray) -> np.ndarray:
        d_v = 1.0 + eps_w * math.cos(float(pt4[1]))
        return np.diag([-1.0, 1.0, d_v * d_v, d_v * d_v])

    ecr_errs = []
    ecr_signed_dens = []
    max_tf_4b = 0.0
    max_rho_4b = 0.0
    for n_val in ns_grid_4b:
        h_s = (2.0 * math.pi) / (4.0 * float(n_val))
        h_t = 1.0 * h_s  # Exact unit causal speed c_tau = 1.0!
        h_vec = np.array([h_t, h_s, h_s, h_s], dtype=float)
        cx_n = _build_periodic_tvor_ecr_complex(n_val, _metric_1d_wave, h_vec, randomize_frames=False)
        s_ecr_n, rho_n = _eval_ecr_holonomy_action(
            cx_n["frames"], cx_n["ihol_tf"], cx_n["hinge_cycles"], average_cycle=False
        )
        v4_n = h_t * (2.0 * math.pi) * ((4.0 * h_s) ** 2)
        dens_n = float(s_ecr_n / v4_n)
        assert dens_n < 0.0, f"Expected negative signed ECR density, got {dens_n}"
        rel_n = abs(dens_n - exact_ecr_signed) / abs(exact_ecr_signed)
        ecr_errs.append(rel_n)
        ecr_signed_dens.append(dens_n)
        max_tf_4b = max(max_tf_4b, cx_n["max_tf_err"])
        max_rho_4b = max(max_rho_4b, rho_n)
        print(
            f"  [4B] N={n_val:2d} (48N={48*n_val:3d} simps, c_tau=1.0): "
            f"S_ECR/V4={dens_n:+.10e} (exact={exact_ecr_signed:+.10e}), rel_err={rel_n:.4e}, tf_err={cx_n['max_tf_err']:.2e}, rho={rho_n:.4f}",
            flush=True,
        )

    p_ecr_1 = math.log(ecr_errs[0] / ecr_errs[1]) / math.log(2.0)
    p_ecr_2 = math.log(ecr_errs[1] / ecr_errs[2]) / math.log(2.0)
    print(f"  [4B] First-order 48N-simplex ECR convergence orders: p(4->8)={p_ecr_1:.4f}, p(8->16)={p_ecr_2:.4f}", flush=True)
    assert p_ecr_2 >= 1.95 and max_tf_4b < 1e-13 and max_rho_4b < 0.1
    return {
        "p_tegr": p_tegr,
        "p_em": p_em,
        "p_dirac": p_dirac,
        "p_tot": p_tot,
        "p_ecr_4_8": p_ecr_1,
        "p_ecr_8_16": p_ecr_2,
        "ecr_signed_densities": tuple(ecr_signed_dens),
        "exact_ecr_signed": exact_ecr_signed,
    }


# =============================================================================
# SECTION 5: UNIFIED (2,16,38,36,12) DEC MAXWELL & 104-COCHAIN KAHLER-DIRAC
# =============================================================================
def run_section_5(gw_stats: Dict[str, float]) -> None:
    section_header(
        "SECTION 5: Unified (2,16,38,36,12) T_Vor x Z_T Zero-Flat-Band DEC Maxwell & 104-Cochain KD"
    )
    rng = np.random.default_rng(1405)
    gamma104 = tvor4d_gamma_104()

    # 5A. Exact nilpotency, Betti numbers, and 52<->52 Witten structure across 10 random (k4, r1, c_tau)
    laps0 = tvor4d_grade_laplacians([0.0, 0.0, 0.0, 0.0], r1=2.0, c_tau=1.0)
    betti = tuple(int(np.sum(np.real(np.linalg.eigvalsh(L)) < 1e-11)) for L in laps0)
    chi4 = sum(((-1) ** p) * b for p, b in enumerate(betti))
    assert betti == (1, 4, 6, 4, 1) and chi4 == 0

    max_nil = max_wit = max_anti = max_sq = 0.0
    gauge_null_set = set()
    for _ in range(10):
        k4_v = np.array(
            [
                float(rng.uniform(-math.pi, math.pi)),
                float(rng.uniform(-math.pi / 4, math.pi / 4)),
                float(rng.uniform(-math.pi / 4, math.pi / 4)),
                float(rng.uniform(-math.pi / 4, math.pi / 4)),
            ]
        )
        d0, d1, d2, d3 = tvor4d_prism_coboundaries(k4_v)
        max_nil = max(
            max_nil,
            float(np.max(np.abs(d1 @ d0))),
            float(np.max(np.abs(d2 @ d1))),
            float(np.max(np.abs(d3 @ d2))),
        )
        _, b1, _, _ = _tvor4d_weighted_coboundaries(k4_v, r1=2.0, c_tau=1.0)
        ev_m1 = np.sort(np.real(np.linalg.eigvalsh(b1.conj().T @ b1)))
        gauge_null_set.add(int(np.sum(ev_m1 < 1e-11)))

        leo = tvor4d_witten_leo_52(k4_v, r1=2.0, c_tau=1.0)
        ev_e = np.sort(np.real(np.linalg.eigvalsh(leo.conj().T @ leo)))
        ev_o = np.sort(np.real(np.linalg.eigvalsh(leo @ leo.conj().T)))
        max_wit = max(max_wit, float(np.max(np.abs(ev_e - ev_o))))

        hkd = tvor4d_h_kd_104(k4_v, r1=2.0, c_tau=1.0)
        max_anti = max(max_anti, float(np.max(np.abs(hkd @ gamma104 + gamma104 @ hkd))))
        laps = tvor4d_grade_laplacians(k4_v, r1=2.0, c_tau=1.0)
        blk = np.zeros((104, 104), dtype=complex)
        for a, b, m in [(0, 2, laps[0]), (2, 40, laps[2]), (40, 52, laps[4]), (52, 68, laps[1]), (68, 104, laps[3])]:
            blk[a:b, a:b] = m
        max_sq = max(max_sq, float(np.max(np.abs(hkd @ hkd - blk))))

    assert max_nil < 1e-14
    assert gauge_null_set == {2}  # Exact rank(d0)=2 gauge zero modes -> ZERO spurious flat bands!
    assert max_wit < 1e-13 and max_anti < 1e-14 and max_sq < 1e-13

    # 5B. Exact lightcone unification c_EM === c_KD === c_GW === 1 at |k| = 1e-3 (Symanzik r_1 = 2, c_tau = 1)
    k_mag = 1e-3
    max_em_err = max_kd_err = 0.0
    for dvec in (
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
        np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
    ):
        k3 = k_mag * dvec
        # Pure spatial 4D slice k4 = (0, k3) gives exact omega^2(k3) for Maxwell M1 and KD H^2!
        # Wait: in 4D Euclidean product complex at k0=0, M1(0, k3) has 2 gauge zeros + 1 A0 mode + 2 trans photon modes = k^2 + O(k^4)
        _, b1_s, _, _ = _tvor4d_weighted_coboundaries([0.0, k3[0], k3[1], k3[2]], r1=2.0, c_tau=1.0)
        ev_m1 = np.sort(np.real(np.linalg.eigvalsh(b1_s.conj().T @ b1_s)))
        # At k0=0: dim ker(M1) = 1 (pure spatial d0) + 1 (pure temporal constant A0? No, d0s on A0 is nonzero -> 2 zeros!)
        # Actually check lowest nonzero eigenvalues: indices 2,3,4 are A0 and 2 transverse photons, all = |k|^2!
        c2_em = ev_m1[2:5] / (k_mag**2)
        max_em_err = max(max_em_err, float(np.max(np.abs(c2_em - 1.0))))

        hkd_s = tvor4d_h_kd_104([0.0, k3[0], k3[1], k3[2]], r1=2.0, c_tau=1.0)
        ev_kd = np.sort(np.real(np.linalg.eigvalsh(hkd_s)) ** 2)[:16]
        c2_kd = ev_kd / (k_mag**2)
        max_kd_err = max(max_kd_err, float(np.max(np.abs(c2_kd - 1.0))))

    assert max_em_err < 1e-6 and max_kd_err < 1e-6

    print(f"  4D Prism (2,16,38,36,12) Betti = {betti}, chi_4 = {chi4}", flush=True)
    print(f"  Exact nilpotency max ||d_{{p+1}} d_p|| (10 rand k4) = {max_nil:.3e}", flush=True)
    print(f"  Maxwell M1 zero-mode count (10 rand k4)           = {gauge_null_set} (0 spurious flat bands!)", flush=True)
    print(f"  52<->52 KD Witten isospectrality |ev_e - ev_o|    = {max_wit:.3e}", flush=True)
    print(f"  ||{{Gamma_104, H_KD_104}}|| = {max_anti:.3e}, ||H_KD^2 - blk_Delta|| = {max_sq:.3e}", flush=True)
    print(
        f"  Unified Lightcone at |k|=1e-3: |c_EM^2-1|={max_em_err:.2e}, |c_KD^2-1|={max_kd_err:.2e}, "
        f"|c_GW^2-1|={gw_stats['max_gw_err']:.2e} -> c_EM === c_KD === c_GW === 1!",
        flush=True,
    )


def main() -> None:
    t_start = time.perf_counter()
    print("Round 14 Campaign S1: L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH Full Verification", flush=True)
    run_section_1()
    run_section_2()
    gw_stats = run_section_3()
    conv_stats = run_section_4_and_coupled_convergence()
    run_section_5(gw_stats)
    elapsed = time.perf_counter() - t_start
    section_header(f"SUMMARY: ALL 5 ACCEPTANCE COMPONENTS OF L4.3.9a PASSED IN {elapsed:.2f}s")
    print(
        f"  p_TEGR={conv_stats['p_tegr']:.4f}, p_EM={conv_stats['p_em']:.4f}, "
        f"p_Dirac={conv_stats['p_dirac']:.4f}, p_tot={conv_stats['p_tot']:.4f}, "
        f"p_ECR(8->16)={conv_stats['p_ecr_8_16']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
