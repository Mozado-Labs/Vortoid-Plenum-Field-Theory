"""Phase 1 Scratch Prototype: Exact h-Refined 12-Cell T_Vor (12 -> 96 -> 768 -> 6144 tets)
Bey 1-to-8 Subdivision, Periodic H^1 & H(curl) Convergence, Two-Sided [sigma_curl_dual,
sigma_curl_primal] Sandwich, & Round 50/62 a_UV Provenance Audit.

Standalone read-only CPU prototype preserved in scripts/prototypes/ (not imported by src/pft5/__init__.py; predates Round 150 DAG promotion).
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csc_matrix, eye as sp_eye
from scipy.sparse.linalg import spsolve

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pft5._round50_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures import (
    _DisphenoidCurlSpectralSolver,
    _V_REF_DISP,
    _build_tvor_12cell_24port,
    _eval_beltrami_solver,
    _run_pillar1_alpha_em_and_chiral_projection,
)
from pft5._round139_dc05_twoloop_2d4star_matching_3loop_rg_mw_and_alpha_gew_closure import (
    _C1_0_2D4_SYM_BU,
    _C1_M1_2D4_SYM_BU,
    _C2_OVER_C1_SU4_F07_BU,
    _G_RHO_KSRF_BU,
    _IMP_ROUND139_DC05_BENCHMARKS,
    _integrate_3loop_segment_rk4_bu,
    _riccati_t_cross_bu,
    _solve_ab_initio_mw_sirlin_acfw,
    verify_pillar1_dc05_sympy_identities_bu,
)


def _keast_tet_quad(order: str = "deg4") -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric positive-weight barycentric quadrature rules on a tetrahedron (sum w = 1)."""
    if order == "deg2":
        # 4-point Gauss rule (exact through degree 2)
        a = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
        b = (5.0 - math.sqrt(5.0)) / 20.0
        lq = np.array(
            [
                [a, b, b, b],
                [b, a, b, b],
                [b, b, a, b],
                [b, b, b, a],
            ],
            dtype=float,
        )
        wq = np.full(4, 0.25, dtype=float)
        return lq, wq
    # High-accuracy 64-pt tensor-product Gauss-Legendre mapped to tet (exact through degree 7!)
    xi, wi = leggauss(4)
    tq, wt = 0.5 * (xi + 1.0), 0.5 * wi
    pts = []
    wts = []
    for a, wa in zip(tq, wt):
        for b, wb in zip(tq, wt):
            for c, wc in zip(tq, wt):
                pts.append([a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)])
                wts.append(wa * wb * wc * ((1.0 - a) ** 2) * (1.0 - b) * 6.0)
    return np.array(pts, dtype=float), np.array(wts, dtype=float)


def _build_base_12cell_mesh() -> Tuple[List[Tuple[np.ndarray, np.ndarray, int]], _DisphenoidCurlSpectralSolver, np.ndarray, float, float, float]:
    """Build exact level-0 12-cell T_Vor mesh with integer coords on [0,4)^3 and exact p=7 Beltrami."""
    sol7 = _DisphenoidCurlSpectralSolver(_V_REF_DISP, 7)
    c7 = sol7.W @ sol7.v_gam[:, -1]

    # Exact D_2-symmetrized degree-11 reference quadrature for exact normalization constants u_rms, mean(|u|)
    xi6, wi6 = leggauss(6)
    tq6, wt6 = 0.5 * (xi6 + 1.0), 0.5 * wi6
    lq_base = np.array(
        [[a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)]
         for a in tq6 for b in tq6 for c in tq6],
        dtype=float,
    )
    wq_base = np.array(
        [wa * wb * wc * ((1.0 - a) ** 2) * (1.0 - b) * 6.0 * sol7.vol
         for a, wa in zip(tq6, wt6) for b, wb in zip(tq6, wt6) for _c, wc in zip(tq6, wt6)],
        dtype=float,
    )
    d2_perms = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))
    lq = np.vstack([lq_base[:, list(perm)] for perm in d2_perms])
    wq = np.concatenate([0.25 * wq_base for _ in d2_perms])
    u_q, _ = _eval_beltrami_solver(sol7, c7, lq)
    u_rms = math.sqrt(float(np.sum(wq * np.sum(u_q ** 2, axis=1))) / sol7.vol)
    umag_mean = float(np.sum(wq * np.linalg.norm(u_q / u_rms, axis=1)) / sol7.vol)
    u2_mean = 1.0  # since divided by u_rms^2

    ctr_ref = np.mean(_V_REF_DISP, axis=0)
    rel_ref = _V_REF_DISP - ctr_ref[None, :]
    pinv_ref = np.linalg.pinv(rel_ref.T)
    geom_12 = _build_tvor_12cell_24port()
    tets_lvl0: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for cid, cv in enumerate(geom_12["tets"]):
        cv_arr = np.asarray(cv, dtype=float)
        ctr_v = np.mean(cv_arr, axis=0)
        rel_v = cv_arr - ctr_v[None, :]
        ch_v = float(geom_12["chs"][cid])
        z_ax = int(geom_12["cell_info"][cid]["z_axis"])
        matched_v = None
        for perm in permutations(range(4)):
            q_iso = rel_v[list(perm)].T @ pinv_ref
            if (
                np.allclose(q_iso.T @ q_iso, np.eye(3), atol=1e-10)
                and abs(float(np.linalg.det(q_iso)) - ch_v) < 1e-10
                and abs(abs(float((q_iso @ np.array([0.0, 0.0, 1.0]))[z_ax])) - 1.0) < 1e-10
            ):
                matched_v = cv_arr[list(perm)]
                break
        assert matched_v is not None
        iv = np.rint(matched_v).astype(np.int64)
        assert np.allclose(iv.astype(float), matched_v, atol=1e-12)
        tets_lvl0.append((iv, np.eye(4, dtype=float), cid))
    return tets_lvl0, sol7, c7, u_rms, umag_mean, u2_mean


def _bey_subdivide_once(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    period: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, int]], int]:
    """Exact Bey 1-to-8 uniform tetrahedral subdivision on periodic integer torus [0, period)^3."""
    new_period = period * 2
    out: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for iv, bmat, cid in tets:
        v = iv * 2  # scale coords by 2 so all midpoints are exact integers
        m = {}
        bm = {}
        for i in range(4):
            for j in range(i + 1, 4):
                m[(i, j)] = (v[i] + v[j]) // 2
                bm[(i, j)] = 0.5 * (bmat[i] + bmat[j])
        # 4 corner tets
        corners = [
            ((v[0], m[(0, 1)], m[(0, 2)], m[(0, 3)]), (bmat[0], bm[(0, 1)], bm[(0, 2)], bm[(0, 3)])),
            ((m[(0, 1)], v[1], m[(1, 2)], m[(1, 3)]), (bm[(0, 1)], bmat[1], bm[(1, 2)], bm[(1, 3)])),
            ((m[(0, 2)], m[(1, 2)], v[2], m[(2, 3)]), (bm[(0, 2)], bm[(1, 2)], bmat[2], bm[(2, 3)])),
            ((m[(0, 3)], m[(1, 3)], m[(2, 3)], v[3]), (bm[(0, 3)], bm[(1, 3)], bm[(2, 3)], bmat[3])),
        ]
        for cv, cb in corners:
            out.append((np.stack(cv, axis=0), np.stack(cb, axis=0), cid))

        # Interior octahedron: choose shortest diagonal (tie-break deterministically by periodic keys)
        diags = [
            ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)),
            ((0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)),
            ((0, 3), (1, 2), (0, 1), (2, 3), (0, 2), (1, 3)),
        ]
        best = None
        for d_idx, (a, b, c, d, e, f) in enumerate(diags):
            pa, pb = m[a], m[b]
            length2 = int(np.sum((pa - pb) ** 2))
            ka = tuple(int(x % new_period) for x in pa)
            kb = tuple(int(x % new_period) for x in pb)
            key = (length2, min(ka, kb), max(ka, kb), d_idx)
            if best is None or key < best[0]:
                best = (key, (a, b, c, d, e, f))
        a, b, c, d, e, f = best[1]
        # 4 tets sharing diagonal (m[a], m[b]) around equatorial 4-cycle c -> e -> d -> f -> c
        eq = [c, e, d, f]
        for k in range(4):
            p1, p2 = eq[k], eq[(k + 1) % 4]
            out.append((
                np.stack([m[a], m[b], m[p1], m[p2]], axis=0),
                np.stack([bm[a], bm[b], bm[p1], bm[p2]], axis=0),
                cid,
            ))
    return out, new_period


def _build_periodic_topology(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    period: int,
) -> Dict[str, object]:
    """Build exact periodic vertex/edge/face topology using (vkey, integer displacement) keys."""
    vert_map: Dict[Tuple[int, int, int], int] = {}
    edge_map: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int] = {}
    face_map: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]], int] = {}

    cell_verts: List[Tuple[int, int, int, int]] = []
    cell_edges: List[List[Tuple[int, int, int]]] = []  # (eid, la, lb) oriented la -> lb
    cell_faces: List[List[Tuple[int, Tuple[int, int, int]]]] = []
    face_count: Counter = Counter()
    total_vol = 0.0
    scale = 4.0 / float(period)

    for iv, _, _ in tets:
        pts_f = iv.astype(float) * scale
        det = float(np.linalg.det(pts_f[1:] - pts_f[0]))
        total_vol += abs(det) / 6.0

        vkeys = [tuple(int(x % period) for x in iv[i]) for i in range(4)]
        vids = []
        for vk in vkeys:
            if vk not in vert_map:
                vert_map[vk] = len(vert_map)
            vids.append(vert_map[vk])
        cell_verts.append((vids[0], vids[1], vids[2], vids[3]))

        el = []
        for i in range(4):
            for j in range(i + 1, 4):
                da = tuple(int(iv[j, k] - iv[i, k]) for k in range(3))
                db = tuple(-x for x in da)
                k_ij = (vkeys[i], da)
                k_ji = (vkeys[j], db)
                if k_ij < k_ji:
                    ek, la, lb = k_ij, i, j
                else:
                    ek, la, lb = k_ji, j, i
                if ek not in edge_map:
                    edge_map[ek] = len(edge_map)
                el.append((edge_map[ek], la, lb))
        cell_edges.append(el)

        fl = []
        for opp in range(4):
            idxs = [i for i in range(4) if i != opp]
            best = None
            for base in idxs:
                others = [x for x in idxs if x != base]
                d1 = tuple(int(iv[others[0], k] - iv[base, k]) for k in range(3))
                d2 = tuple(int(iv[others[1], k] - iv[base, k]) for k in range(3))
                if d1 <= d2:
                    cand = ((vkeys[base], d1, d2), (base, others[0], others[1]))
                else:
                    cand = ((vkeys[base], d2, d1), (base, others[1], others[0]))
                if best is None or cand[0] < best[0]:
                    best = cand
            fk, ordered = best
            if fk not in face_map:
                face_map[fk] = len(face_map)
            fid = face_map[fk]
            face_count[fid] += 1
            fl.append((fid, ordered))
        cell_faces.append(fl)

    n_v, n_e, n_f, n_t = len(vert_map), len(edge_map), len(face_map), len(tets)
    euler = n_v - n_e + n_f - n_t
    assert abs(total_vol - 64.0) < 1e-10, f"Volume={total_vol}"
    assert all(c == 2 for c in face_count.values()), f"Non-conforming face counts: {Counter(face_count.values())}"
    assert euler == 0, f"Euler={euler} (V={n_v}, E={n_e}, F={n_f}, T={n_t})"
    return {
        "n_v": n_v,
        "n_e": n_e,
        "n_f": n_f,
        "n_t": n_t,
        "euler": euler,
        "vol": total_vol,
        "scale": scale,
        "edge_map": edge_map,
        "cell_verts": cell_verts,
        "cell_edges": cell_edges,
        "cell_faces": cell_faces,
    }


def _eval_weights_on_mesh(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    lq: np.ndarray,
    wq_unit: np.ndarray,
    sol7: _DisphenoidCurlSpectralSolver,
    c7: np.ndarray,
    u_rms: float,
    umag_mean: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """Evaluate exact p=7 Beltrami w_u2 and w_umag on every sub-tet quadrature point."""
    n_t = len(tets)
    q_n = len(lq)
    # Batch evaluate parent barycentric coords in one call for speed!
    lq_parent_all = np.empty((n_t, q_n, 4), dtype=float)
    for tid, (_, bmat, _) in enumerate(tets):
        lq_parent_all[tid] = lq @ bmat
    u_all, _ = _eval_beltrami_solver(sol7, c7, lq_parent_all.reshape(-1, 4))
    u_all = u_all / u_rms
    umag = np.linalg.norm(u_all, axis=1).reshape(n_t, q_n)
    w_u2 = (umag ** 2)
    w_umag = umag / umag_mean
    # Compute actual cell volumes
    cell_vols = np.empty(n_t, dtype=float)
    # Scale will be applied outside; return raw w_u2, w_umag, w_one
    mean_u2 = float(np.mean(w_u2 @ wq_unit))
    mean_um = float(np.mean(w_umag @ wq_unit))
    return w_u2, w_umag, np.ones_like(w_u2), mean_u2, mean_um, float(np.min(w_u2)), float(np.min(w_umag))


def _solve_h1_sparse(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    topo: Dict[str, object],
    lq: np.ndarray,
    wq_unit: np.ndarray,
    w_field: np.ndarray,  # (n_t, q_n)
    p_fe: int = 1,
) -> Tuple[float, float, int]:
    """Sparse periodic H^1(T_Vor) homogenization (p=1 or p=2)."""
    scale: float = topo["scale"]
    n_t: int = topo["n_t"]
    cell_verts = topo["cell_verts"]
    cell_edges = topo["cell_edges"]
    n_v: int = topo["n_v"]
    n_e: int = topo["n_e"]

    if p_fe == 1:
        n_dof = n_v
        n_loc = 4
        # grad phi_i = grad lambda_i (constant per tet)
        dphi_dl = np.broadcast_to(np.eye(4)[None, :, :], (len(lq), 4, 4)).copy()
    elif p_fe == 2:
        n_dof = n_v + n_e
        n_loc = 10
        # P2 Lagrange: 4 vertex nodes (li*(2*li-1)), 6 edge nodes (4*la*lb)
        # Derivatives wrt lambda_j:
        #   vertex i: d/dl_j = (4*l_i - 1) * delta_ij
        #   edge (a,b): d/dl_j = 4*l_b*delta_aj + 4*l_a*delta_bj
        dphi_dl = np.zeros((len(lq), 10, 4), dtype=float)
        for i in range(4):
            dphi_dl[:, i, i] = 4.0 * lq[:, i] - 1.0
        for e_loc, (a, b) in enumerate(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))):
            dphi_dl[:, 4 + e_loc, a] = 4.0 * lq[:, b]
            dphi_dl[:, 4 + e_loc, b] = 4.0 * lq[:, a]
    else:
        raise ValueError(p_fe)

    rows = []
    cols = []
    vals = []
    rhs = np.zeros((n_dof, 3), dtype=float)
    a_voigt = 0.0

    for tid, (iv, _, _) in enumerate(tets):
        pts_f = iv.astype(float) * scale
        m_aff = np.hstack([pts_f, np.ones((4, 1), dtype=float)])
        gl = np.linalg.inv(m_aff)[:3, :].T  # (4, 3)
        vol_t = abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
        ww = wq_unit * vol_t * w_field[tid]
        a_voigt += float(np.sum(ww))

        if p_fe == 1:
            dofs = np.array(cell_verts[tid], dtype=np.int32)
            k_loc = float(np.sum(ww)) * (gl @ gl.T)
            r_loc = -float(np.sum(ww)) * gl
        else:
            # Map edge DOFs via cell_edges
            edge_map_loc = {}
            for eid, la, lb in cell_edges[tid]:
                edge_map_loc[(min(la, lb), max(la, lb))] = n_v + eid
            dofs = np.array(
                list(cell_verts[tid]) + [edge_map_loc[p] for p in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))],
                dtype=np.int32,
            )
            dphi_x = np.einsum("qkj,ja->qka", dphi_dl, gl)
            k_loc = np.einsum("q,qia,qja->ij", ww, dphi_x, dphi_x)
            r_loc = -np.einsum("q,qia->ia", ww, dphi_x)

        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(k_loc.ravel())
        np.add.at(rhs, (dofs, slice(None)), r_loc)

    k_csc = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_dof, n_dof))
    # Fix node 0 = 0
    keep = np.arange(1, n_dof)
    k_red = k_csc[keep, :][:, keep]
    chi = np.zeros((n_dof, 3), dtype=float)
    chi[keep, :] = spsolve(k_red, rhs[keep, :])
    a_eff = (a_voigt * np.eye(3) - rhs.T @ chi) / 64.0
    iso_val = float(np.trace(a_eff) / 3.0)
    iso_err = float(np.max(np.abs(a_eff - iso_val * np.eye(3))))
    return iso_val, iso_err, n_dof


def _solve_hcurl_sparse(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    topo: Dict[str, object],
    lq: np.ndarray,
    wq_unit: np.ndarray,
    w_field: np.ndarray,
    kind: str = "N1_1",
    eps_gauge: float = 1.0e-10,
) -> Tuple[float, float, int]:
    """Sparse periodic H(curl)(T_Vor) homogenization (N1_1 Whitney 1-forms or N1_2 2nd order).
    Uses tiny L^2 mass gauge regularization eps_gauge * M_L2 (checked independent of eps_gauge!).
    """
    scale: float = topo["scale"]
    n_e: int = topo["n_e"]
    n_f: int = topo["n_f"]
    cell_edges = topo["cell_edges"]
    cell_faces = topo["cell_faces"]
    q_n = len(lq)

    n_dof = n_e if kind == "N1_1" else (2 * n_e + 2 * n_f)
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    rhs = np.zeros((n_dof, 3), dtype=float)
    a_voigt = 0.0

    for tid, (iv, _, _) in enumerate(tets):
        pts_f = iv.astype(float) * scale
        m_aff = np.hstack([pts_f, np.ones((4, 1), dtype=float)])
        gl = np.linalg.inv(m_aff)[:3, :].T
        vol_t = abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
        ww = wq_unit * vol_t * w_field[tid]
        w_vol = wq_unit * vol_t
        a_voigt += float(np.sum(ww))

        dofs: List[int] = []
        curls: List[np.ndarray] = []
        bases: List[np.ndarray] = []

        for eid, la, lb in cell_edges[tid]:
            ga, gb = gl[la], gl[lb]
            gab = np.cross(ga, gb)
            w0 = lq[:, la, None] * gb[None, :] - lq[:, lb, None] * ga[None, :]
            if kind == "N1_1":
                dofs.append(eid)
                curls.append(np.broadcast_to((2.0 * gab)[None, :], (q_n, 3)).copy())
                bases.append(w0)
            else:
                dofs.extend([2 * eid, 2 * eid + 1])
                curls.append(np.broadcast_to((2.0 * gab)[None, :], (q_n, 3)).copy())
                bases.append(w0)
                curls.append((3.0 * (lq[:, la] - lq[:, lb]))[:, None] * gab[None, :])
                bases.append((lq[:, la] - lq[:, lb])[:, None] * w0)

        if kind == "N1_2":
            for fid, (fi, fj, fk) in cell_faces[tid]:
                gi, gj, gk = gl[fi], gl[fj], gl[fk]
                gij = np.cross(gi, gj)
                gjk = np.cross(gj, gk)
                gki = np.cross(gk, gi)
                c_fb0 = -lq[:, fi, None] * gjk[None, :] - lq[:, fj, None] * gki[None, :] + 2.0 * lq[:, fk, None] * gij[None, :]
                c_fb1 = -lq[:, fj, None] * gki[None, :] - lq[:, fk, None] * gij[None, :] + 2.0 * lq[:, fi, None] * gjk[None, :]
                b_fb0 = lq[:, fk, None] * (lq[:, fi, None] * gj[None, :] - lq[:, fj, None] * gi[None, :])
                b_fb1 = lq[:, fi, None] * (lq[:, fj, None] * gk[None, :] - lq[:, fk, None] * gj[None, :])
                base = 2 * n_e + 2 * fid
                dofs.extend([base, base + 1])
                curls.extend([c_fb0, c_fb1])
                bases.extend([b_fb0, b_fb1])

        curl_arr = np.stack(curls, axis=1)  # (Q, n_loc, 3)
        base_arr = np.stack(bases, axis=1)
        k_loc = np.einsum("q,qia,qja->ij", ww, curl_arr, curl_arr)
        if eps_gauge > 0.0:
            k_loc += eps_gauge * np.einsum("q,qia,qja->ij", w_vol, base_arr, base_arr)
        r_loc = -np.einsum("q,qia->ia", ww, curl_arr)

        dofs_arr = np.array(dofs, dtype=np.int32)
        rr, cc = np.meshgrid(dofs_arr, dofs_arr, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(k_loc.ravel())
        np.add.at(rhs, (dofs_arr, slice(None)), r_loc)

    k_csc = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_dof, n_dof))
    a_sol = spsolve(k_csc, rhs)
    a_eff = (a_voigt * np.eye(3) - rhs.T @ a_sol) / 64.0
    iso_val = float(np.trace(a_eff) / 3.0)
    iso_err = float(np.max(np.abs(a_eff - iso_val * np.eye(3))))
    return iso_val, iso_err, n_dof


def main() -> None:
    t_all = time.perf_counter()
    print("=== PHASE 1: h-REFINED 12-CELL T_Vor AUDIT & ROUND 50/62 a_UV PROVENANCE ===")

    # Part 0: Audit exact Round 50 vs Round 62 a_UV provenance
    r50 = _run_pillar1_alpha_em_and_chiral_projection()
    print("\n[0] Provenance Audit: Round 50 (L5.2.11) vs. Round 62 (L5.2.12)")
    print(f"    _round50 a0_dec_uv        = {r50['a0_dec_uv']:.10f}")
    print(f"    _round50 sigma_u2(p=4)    = {r50['sigma_u2_by_p'][4]:.10f}")
    print(f"    _round50 sigma_umag(p=4)  = {r50['sigma_umag_by_p'][4]:.10f}")
    print(f"    _round50 a0_dec*sigma_u2  = {r50['a0_dec_uv'] * r50['sigma_u2_by_p'][4]:.10f}")
    print(f"    _round50 a0_homog_mid_uv  = {r50['a0_homog_mid_uv']:.10f}  (WAIT: literally 24.637828 == R62 _A0_HOMOG_U2_L5211!)")
    print(f"    _round50 a0_dec*sigma_umg = {r50['a0_dec_uv'] * r50['sigma_umag_by_p'][4]:.10f}")
    # Infer exact a0_pure3d_uv = 2 * a0_homog_mid_uv - a0_homog_u2_uv
    a0_u2_r50 = r50["a0_dec_uv"] * r50["sigma_u2_by_p"][4]
    a0_p3d_r50 = 2.0 * r50["a0_homog_mid_uv"] - a0_u2_r50
    print(f"    _round50 a0_pure3d_uv     = {a0_p3d_r50:.10f}  (0.5*(u2+p3d) = {r50['a0_homog_mid_uv']:.10f})")
    print(f"    _round62 _A0_HOMOG_U2     = 24.6378254000  (matches _round50's a0_homog_mid_uv, NOT a0_dec*sigma_u2!)")
    print(f"    _round62 _A0_HOMOG_MID    = 25.4952040000  (= 0.5*(24.6378254 + 26.3525826) where 26.3526 = a0_p3d + ...)")

    # Build base level-0 mesh and quadrature
    tets0, sol7, c7, u_rms, umag_mean, _ = _build_base_12cell_mesh()
    lq_hi, wq_hi = _keast_tet_quad("deg7")  # 64-pt exact through deg 7

    # Refine L = 0, 1, 2, 3 (12, 96, 768, 6144 tets)
    meshes = [(0, tets0, 4)]
    cur_tets, cur_p = tets0, 4
    for lvl in (1, 2, 3):
        cur_tets, cur_p = _bey_subdivide_once(cur_tets, cur_p)
        meshes.append((lvl, cur_tets, cur_p))

    results = {}
    print("\n[1] Bey 1-to-8 Uniform Refinement Convergence on T_Vor (Exact Periodic Conformity Verified)")
    for lvl, tets, period in meshes:
        t0 = time.perf_counter()
        topo = _build_periodic_topology(tets, period)
        # Use 64-pt rule for L<=2, 4-pt rule would be too coarse for deg-7 Beltrami on L=3?
        # Wait: on L=3 each sub-tet has h=1/8 so 64-pt is super fast? Check: 6144*64 = 393k pts!
        w_u2, w_umag, w_one, mean_u2, mean_um, min_u2, min_um = _eval_weights_on_mesh(
            tets, lq_hi, wq_hi, sol7, c7, u_rms, umag_mean
        )
        print(
            f"\n  --- Level L={lvl}: T={topo['n_t']:4d}, F={topo['n_f']:5d}, E={topo['n_e']:4d}, V={topo['n_v']:4d} "
            f"(chi={topo['euler']}, vol={topo['vol']:.12f}, <u2>={mean_u2:.6f}, <|u|>={mean_um:.6f}, min_u2={min_u2:.2e}) ---"
        )
        # Normalize weights slightly by actual quadrature mean to keep exact 1.000000 comparison
        w_u2_n = w_u2 / mean_u2
        w_um_n = w_umag / mean_um
        # Constant-field verification on L<=2 (L=3 N1_1 takes ~2s)
        g1_one, e_g1_one, _ = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, w_one, p_fe=1)
        c1_one, e_c1_one, _ = _solve_hcurl_sparse(tets, topo, lq_hi, wq_hi, w_one, kind="N1_1", eps_gauge=1e-10)
        assert abs(g1_one - 1.0) < 1e-12 and e_g1_one < 1e-12, f"H1 w=1 failed: {g1_one}, {e_g1_one}"
        assert abs(c1_one - 1.0) < 1e-9 and e_c1_one < 1e-9, f"Hcurl w=1 failed: {c1_one}, {e_c1_one}"

        row = {"n_t": topo["n_t"], "n_v": topo["n_v"], "n_e": topo["n_e"], "min_u2": min_u2}
        # Primal H^1 (p=1, and p=2 for L<=2)
        sg1_u2, eg1_u2, _ = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, w_u2_n, p_fe=1)
        sg1_um, eg1_um, _ = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, w_um_n, p_fe=1)
        print(f"    H^1 p=1 (nd={topo['n_v']:4d}): sg(u2)={sg1_u2:.8f} (iso={eg1_u2:.1e}) | sg(umag)={sg1_um:.8f} (iso={eg1_um:.1e})")
        row["sg1_u2"], row["sg1_um"] = sg1_u2, sg1_um

        if lvl <= 2:
            sg2_u2, eg2_u2, nd2 = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, w_u2_n, p_fe=2)
            sg2_um, eg2_um, _ = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, w_um_n, p_fe=2)
            print(f"    H^1 p=2 (nd={nd2:4d}): sg(u2)={sg2_u2:.8f} (iso={eg2_u2:.1e}) | sg(umag)={sg2_um:.8f} (iso={eg2_um:.1e})")
            row["sg2_u2"], row["sg2_um"] = sg2_u2, sg2_um

        # Primal H(curl) N1_1 (and N1_2 for L<=1)
        sc1_u2, ec1_u2, _ = _solve_hcurl_sparse(tets, topo, lq_hi, wq_hi, w_u2_n, kind="N1_1", eps_gauge=1e-10)
        sc1_um, ec1_um, _ = _solve_hcurl_sparse(tets, topo, lq_hi, wq_hi, w_um_n, kind="N1_1", eps_gauge=1e-10)
        print(f"    N1_1    (nd={topo['n_e']:4d}): sc(u2)={sc1_u2:.8f} (iso={ec1_u2:.1e}) | sc(umag)={sc1_um:.8f} (iso={ec1_um:.1e})")
        row["sc1_u2"], row["sc1_um"] = sc1_u2, sc1_um

        if lvl == 2:
            # Verify eps_gauge independence on N1_1 at L=2!
            sc_e9, _, _ = _solve_hcurl_sparse(tets, topo, lq_hi, wq_hi, w_u2_n, kind="N1_1", eps_gauge=1e-9)
            sc_e11, _, _ = _solve_hcurl_sparse(tets, topo, lq_hi, wq_hi, w_u2_n, kind="N1_1", eps_gauge=1e-11)
            print(f"      eps_gauge check (1e-9 vs 1e-11): {abs(sc_e9 - sc_e11):.2e}")

        if lvl <= 1:
            sc2_u2, ec2_u2, ndc2 = _solve_hcurl_sparse(tets, topo, lq_hi, wq_hi, w_u2_n, kind="N1_2", eps_gauge=1e-10)
            sc2_um, ec2_um, _ = _solve_hcurl_sparse(tets, topo, lq_hi, wq_hi, w_um_n, kind="N1_2", eps_gauge=1e-10)
            print(f"    N1_2    (nd={ndc2:4d}): sc(u2)={sc2_u2:.8f} (iso={ec2_u2:.1e}) | sc(umag)={sc2_um:.8f} (iso={ec2_um:.1e})")
            row["sc2_u2"], row["sc2_um"] = sc2_u2, sc2_um

        # Dual H^1 lower bound on sigma_curl: [sigma_grad(1/w)]^-1
        inv_u2 = 1.0 / w_u2_n
        inv_um = 1.0 / w_um_n
        d1_u2_inv, ed1_u2, _ = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, inv_u2, p_fe=1)
        d1_um_inv, ed1_um, _ = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, inv_um, p_fe=1)
        sd1_u2, sd1_um = 1.0 / d1_u2_inv, 1.0 / d1_um_inv
        print(f"    Dual p=1         : sd(u2)={sd1_u2:.8f} (iso={ed1_u2:.1e}) | sd(umag)={sd1_um:.8f} (iso={ed1_um:.1e})")
        row["sd1_u2"], row["sd1_um"] = sd1_u2, sd1_um

        if lvl <= 2:
            d2_u2_inv, ed2_u2, _ = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, inv_u2, p_fe=2)
            d2_um_inv, ed2_um, _ = _solve_h1_sparse(tets, topo, lq_hi, wq_hi, inv_um, p_fe=2)
            sd2_u2, sd2_um = 1.0 / d2_u2_inv, 1.0 / d2_um_inv
            print(f"    Dual p=2         : sd(u2)={sd2_u2:.8f} (iso={ed2_u2:.1e}) | sd(umag)={sd2_um:.8f} (iso={ed2_um:.1e})")
            row["sd2_u2"], row["sd2_um"] = sd2_u2, sd2_um

        print(f"    (Level L={lvl} elapsed: {time.perf_counter() - t0:.2f} s)")
        results[lvl] = row

    # Print tightened two-sided sandwiches!
    fin = results[3]
    f2 = results[2]
    sg_u2_best = f2["sg2_u2"]
    sg_um_best = f2["sg2_um"]
    sc_u2_lo, sc_u2_hi = f2["sd2_u2"], min(fin["sc1_u2"], results[1]["sc2_u2"])
    sc_um_lo, sc_um_hi = f2["sd2_um"], min(fin["sc1_um"], results[1]["sc2_um"])
    # Also note L=3 p=1 if tighter
    sc_u2_lo = max(sc_u2_lo, fin["sd1_u2"])
    sc_um_lo = max(sc_um_lo, fin["sd1_um"])
    sc_u2_mid = 0.5 * (sc_u2_lo + sc_u2_hi)
    sc_um_mid = 0.5 * (sc_um_lo + sc_um_hi)
    print("\n[2] Tightened Variational Sandwiches (Best h-Refined Bounds)")
    print(f"    w_u2   : sigma_grad = {sg_u2_best:.6f} | sigma_curl in [{sc_u2_lo:.6f}, {sc_u2_hi:.6f}] (mid {sc_u2_mid:.6f}, half-width {0.5*(sc_u2_hi-sc_u2_lo):.6f})")
    print(f"    w_umag : sigma_grad = {sg_um_best:.6f} | sigma_curl in [{sc_um_lo:.6f}, {sc_um_hi:.6f}] (mid {sc_um_mid:.6f}, half-width {0.5*(sc_um_hi-sc_um_lo):.6f})")

    # Part 3: DC-05 3L+WH RG readout with exact converged values!
    a0_dec = r50["a0_dec_uv"]
    b = _IMP_ROUND139_DC05_BENCHMARKS
    m_data = json.loads((REPO_ROOT / b["MANIFEST_REL_PATH"]).read_text(encoding="utf-8"))
    ba = m_data["observables"]["block_a_momentum_grids"]
    bb = m_data["observables"]["block_b_bloch_and_shamir"]
    bc = m_data["observables"]["block_c_su2_mc"]
    p1 = verify_pillar1_dc05_sympy_identities_bu()

    f_tri_inf = float(bb["f_tri_inf"])
    p1_sh12 = float(bb["shamir_m0_1"]["p1_lin"])
    p2_f_su4 = float(bb["p2_f_ti_su4"])
    p2_f_su2 = float(bb["p2_f_ti_su2"])
    c2_over_c1_su2_gpu = float(bc["c2_over_c1_su2_final"])
    c2_over_c1_su4_f07 = _C2_OVER_C1_SU4_F07_BU
    x_eq_2l = float(ba["x_eq_2l_gold"])
    e_pl, m_z, m_t_pole, m_h = float(b["E_PL_GEV"]), float(b["M_Z_GEV"]), float(b["M_T_POLE_GEV"]), float(b["M_H_GEV"])
    v_ew, g_f = float(b["V_EW_GEV"]), float(b["G_F_GEV_M2"])
    aem0_obs, s2w_obs, as_obs = float(b["ALPHA_EM_CODATA_INV"]), float(b["SIN2_TW_MSBAR_PDG"]), float(b["ALPHA_S_MZ_PDG"])
    m_ps, m_int, f_ew_star = float(b["M_PS_GEV"]), float(b["M_INT_GEV"]), float(b["F_EW_STAR_GEV"])
    mu_uv = e_pl / x_eq_2l
    as_mt = as_obs / (1.0 + ((23.0 / 3.0) * as_obs / (2.0 * math.pi)) * math.log(m_t_pole / m_z))
    x_qcd = as_mt / math.pi
    mt_msbar = m_t_pole / (1.0 + (4.0 / 3.0) * x_qcd + 10.95 * (x_qcd ** 2))
    yt_mt, lam_mt = math.sqrt(2.0) * mt_msbar / v_ew, (m_h * m_h) / (2.0 * v_ew * v_ew)
    b3_ps = np.array(p1["b3_ps_pgj_2b2"], dtype=float)
    b3_int = np.array([0.0, p1["b3_int_pgj_su2_2b2"], p1["b3_int_pgj_su3_2b2"]], dtype=float)
    ln_uv_ps, ln_ps_int, ln_int_mz = math.log(m_ps / mu_uv), math.log(m_int / m_ps), math.log(m_z / m_int)
    xi_star = (v_ew / f_ew_star) ** 2
    m_rho_minus = 0.5 * math.sqrt(3.0 - math.sqrt(5.0)) * _G_RHO_KSRF_BU * f_ew_star
    ds_np = 28.0 * math.pi * xi_star / (_G_RHO_KSRF_BU ** 2) + (xi_star / (12.0 * math.pi)) * math.log((m_rho_minus / m_h) ** 2)
    dt_np = -(3.0 * xi_star / (16.0 * math.pi * (1.0 - s2w_obs))) * math.log((m_rho_minus / m_h) ** 2) + float(b["L5228_DT_FERM_PHYS"])
    d_lep_mz = (1.0 / (3.0 * math.pi * aem0_obs)) * sum(
        math.log((m_z * m_z) / (ml * ml)) - 5.0 / 3.0
        for ml in (float(b["M_E_GEV"]), float(b["M_MU_GEV"]), float(b["M_TAU_GEV"]))
    )

    def _run_phys(a_uv: float) -> Dict[str, float]:
        g0_sq = 4.0 * math.pi / a_uv
        t1_4 = (_C1_0_2D4_SYM_BU * 4.0 + _C1_M1_2D4_SYM_BU / 4.0) - (1.0 + c2_over_c1_su4_f07 * g0_sq) * (15.0 / 16.0) * f_tri_inf
        t1_2 = (_C1_0_2D4_SYM_BU * 2.0 + _C1_M1_2D4_SYM_BU / 2.0) - (1.0 + c2_over_c1_su2_gpu * g0_sq) * (3.0 / 8.0) * f_tri_inf
        d_vec = np.array([
            -4.0 * math.pi * t1_4 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su4 * g0_sq),
            -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
            -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
        ], dtype=float)
        y_ps = _integrate_3loop_segment_rk4_bu(np.array([a_uv + d_vec[0], a_uv + d_vec[1], a_uv + d_vec[2], 0.0, 0.0]), ln_uv_ps, 128, "PS", b3_int, b3_ps, 3, False)
        a_sm0 = np.array([0.6 * y_ps[2] + 0.4 * y_ps[0], y_ps[1], y_ps[0]]) + np.array([p1["da_wh_mps"]["U1_GUT"], p1["da_wh_mps"]["SU2L"], p1["da_wh_mps"]["SU3"]])
        yt_int, lam_int = 0.56, 0.02
        for _ in range(2):
            y_int = _integrate_3loop_segment_rk4_bu(np.array([a_sm0[0], a_sm0[1], a_sm0[2], yt_int, lam_int]), ln_ps_int, 128, "INT", b3_int, b3_ps, 3, True)
            y_mz = _integrate_3loop_segment_rk4_bu(np.array([y_int[0], y_int[1], y_int[2], yt_mt, lam_mt]), ln_int_mz, 128, "SM", b3_int, b3_ps, 3, True)
            y_up = _integrate_3loop_segment_rk4_bu(np.array([y_mz[0], y_mz[1], y_mz[2], yt_mt, lam_mt]), -ln_int_mz, 128, "SM", b3_int, b3_ps, 3, True)
            yt_int, lam_int = float(y_up[3]), float(y_up[4])
        as_mz = 1.0 / float(y_mz[2])
        a_em_mz = float(y_mz[1] + (5.0 / 3.0) * y_mz[0])
        s2w = float(y_mz[1] / a_em_mz)
        mw_res = _solve_ab_initio_mw_sirlin_acfw(m_t_pole, m_h, m_z, g_f, aem0_obs, as_mz, float(b["DELTA_ALPHA_HAD5"]), d_lep_mz, ds_np, dt_np, alpha_mz_np=1.0 / a_em_mz)
        mw_gev = float(mw_res["mw_acfw_vpft_gev"])
        msbar_os_w = (5.0 / (9.0 * math.pi)) * (20.0 / 3.0) - (1.0 / (6.0 * math.pi)) - (7.0 / (2.0 * math.pi)) * math.log(m_z / mw_gev)
        d_had5 = float(b["DELTA_ALPHA_HAD5"]) * ((1.0 + as_mz / math.pi) / (1.0 + as_obs / math.pi))
        aem0_inv = (a_em_mz + msbar_os_w) / (1.0 - (d_lep_mz + d_had5 + float(b["DELTA_ALPHA_TOP"])))
        tc_2l = _riccati_t_cross_bu(a_uv, loop_order=2)
        return {"aem": aem0_inv, "s2w": s2w, "as": as_mz, "mw": mw_gev, "pull": (mw_gev - float(b["M_W_PDG_GEV"])) / float(b["M_W_PDG_ERR_GEV"]), "few": mu_uv * math.exp(-4.0 * tc_2l)}

    cands = [
        ("R50/R62 a_u2 (actually mid)", 24.6378254),
        ("R62 a_mid", 25.4952040),
        ("TRUE a0*sg(u2, L=2 p=2)", a0_dec * sg_u2_best),
        ("TRUE a0*sg(umag, L=2 p=2)", a0_dec * sg_um_best),
        ("TRUE a0*sqrt(sg*sc_mid) u2", a0_dec * math.sqrt(sg_u2_best * sc_u2_mid)),
        ("TRUE a0*sqrt(sg*sc_lo) u2", a0_dec * math.sqrt(sg_u2_best * sc_u2_lo)),
        ("TRUE a0*sqrt(sg*sc_mid) umag", a0_dec * math.sqrt(sg_um_best * sc_um_mid)),
    ]
    print(f"\n[3] DC-05 Exact 3L + WH Readout (a0_DEC = {a0_dec:.6f})")
    print(f"    {'Prescription':28s} | {'a_UV':>8s} | {'1/a_EM(0)':>8s} ({'err':>6s}) | {'sin2tW':>7s} ({'err':>6s}) | {'a_s(MZ)':>7s} ({'err':>6s}) | {'MW GeV':>7s} ({'pull':>6s}) | {'f_EW 2L':>9s}")
    print("    " + "-" * 124)
    for name, a_uv in cands:
        r = _run_phys(a_uv)
        print(
            f"    {name:28s} | {a_uv:8.4f} | {r['aem']:8.3f} ({(r['aem']/aem0_obs-1)*100:+5.2f}%) | "
            f"{r['s2w']:7.5f} ({(r['s2w']/s2w_obs-1)*100:+5.2f}%) | {r['as']:7.5f} ({(r['as']/as_obs-1)*100:+5.2f}%) | "
            f"{r['mw']:7.4f} ({r['pull']:+5.2f}s) | {r['few']:7.1f} GeV"
        )
    print(f"\nTotal Phase 1 wall time: {time.perf_counter() - t_all:.2f} s")


if __name__ == "__main__":
    main()
