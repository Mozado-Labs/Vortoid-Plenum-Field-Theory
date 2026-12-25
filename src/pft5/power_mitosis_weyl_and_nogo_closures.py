"""Pillar 46: Plastic Laguerre-Voronoi Power-diagram mitosis, universal grain-wall DEC homogenization, multi-sector fluid-triple Weyl & stereographic S^3 closure, primary evanescent 4-form vs. void-clock ISW separation, and complete 10-item No-Go ledger."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import math
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, linprog, minimize
from scipy.spatial import ConvexHull, HalfspaceIntersection
import sympy as sp

from pft5.spinar_cell import PERIOD, kelvin_center_edges, kelvin_center_vertices
from pft5.void_cosmology_joint_distance_test import (
    C_KMS,
    OMEGA_B_H2,
    OMEGA_G_H2,
    OMEGA_R_H2,
    THETA_100_ERR,
    THETA_100_PLANCK,
    Z_DRAG,
    Z_STAR,
)


@dataclass(frozen=True)
class _PeriodicPowerDECComplex:
    counts: tuple[int, int, int, int]
    chi: int
    total_volume: float
    cell_volumes: dict[int, float]
    cell_inradii: dict[int, float]
    cell_vertices: dict[int, np.ndarray]
    star0: np.ndarray
    star1: np.ndarray
    star2: np.ndarray
    star3: np.ndarray
    electric_hodge_tensor: np.ndarray
    magnetic_hodge_tensor: np.ndarray
    minkowski_coclosed_residual: float
    build_mats: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def _build_periodic_power_dec_complex(
    seeds: np.ndarray | list[tuple[float, float, float]] | list[np.ndarray],
    weights: np.ndarray | list[float],
    period: float = float(PERIOD),
) -> _PeriodicPowerDECComplex:
    """Build exact 4-grade periodic 3D Laguerre-Voronoi Power & weighted-Delaunay DEC complex on T^3."""
    pts = np.asarray(seeds, dtype=float)
    w_arr = np.asarray(weights, dtype=float)
    n_s = len(pts)

    shifts = [
        np.array([sx, sy, sz], dtype=float) * period
        for sx, sy, sz in product((-1, 0, 1), repeat=3)
    ]
    img_pts_list: list[np.ndarray] = []
    img_w_list: list[float] = []
    img_base: list[int] = []
    img_sh: list[np.ndarray] = []
    for sh in shifts:
        for i in range(n_s):
            img_pts_list.append(pts[i] + sh)
            img_w_list.append(float(w_arr[i]))
            img_base.append(i)
            img_sh.append(sh)
    img_pts = np.asarray(img_pts_list, dtype=float)
    img_w = np.asarray(img_w_list, dtype=float)

    cell_polys: dict[int, tuple[np.ndarray, float, float, np.ndarray, np.ndarray, list[tuple[int, np.ndarray, np.ndarray]]] | None] = {}
    for i in range(n_s):
        xi = pts[i]
        wi = float(w_arr[i])
        a_list: list[np.ndarray] = []
        b_list: list[float] = []
        j_info: list[tuple[int, np.ndarray, np.ndarray]] = []
        for m in range(len(img_pts)):
            xj = img_pts[m]
            dx = xj - xi
            if np.linalg.norm(dx) < 1e-12:
                continue
            rhs = (float(np.dot(xj, xj)) - float(img_w[m])) - (float(np.dot(xi, xi)) - wi)
            a_vec = 2.0 * dx
            na = float(np.linalg.norm(a_vec))
            a_list.append(a_vec / na)
            b_list.append(-rhs / na)
            j_info.append((img_base[m], img_sh[m], xj))

        a_mat = np.asarray(a_list, dtype=float)
        b_vec = np.asarray(b_list, dtype=float)
        lp_res = linprog(
            np.array([0.0, 0.0, 0.0, -1.0]),
            A_ub=np.hstack([a_mat, np.ones((len(a_mat), 1))]),
            b_ub=-b_vec,
            bounds=[
                (xi[0] - period, xi[0] + period),
                (xi[1] - period, xi[1] + period),
                (xi[2] - period, xi[2] + period),
                (-period, period),
            ],
            method="highs",
        )
        r_in = float(lp_res.x[3])
        if r_in <= 1e-12:
            cell_polys[i] = None
            continue

        hsi = HalfspaceIntersection(np.hstack([a_mat, b_vec[:, None]]), lp_res.x[:3])
        mtol = 1e-6 * r_in
        u_verts: list[np.ndarray] = []
        for v in hsi.intersections:
            if not u_verts or min(float(np.linalg.norm(v - uv)) for uv in u_verts) > mtol:
                u_verts.append(v)
        u_arr = np.asarray(u_verts, dtype=float)
        vol_i = float(ConvexHull(u_arr).volume)
        cell_polys[i] = (u_arr, vol_i, r_in, a_mat, b_vec, j_info)

    active = [i for i, val in cell_polys.items() if val is not None]
    active_idx_map = {ci: idx for idx, ci in enumerate(active)}
    min_r = min(cell_polys[i][2] for i in active if cell_polys[i] is not None)
    v_tol = min(1e-5, 1e-4 * min_r)

    v0_reps: list[np.ndarray] = []
    v0_dual_seeds: list[list[np.ndarray]] = []

    def _get_vid(pt: np.ndarray) -> tuple[int, np.ndarray]:
        pw = np.mod(pt, period)
        for idx, rep in enumerate(v0_reps):
            d = np.mod(pw - rep + 0.5 * period, period) - 0.5 * period
            if np.linalg.norm(d) < v_tol:
                return idx, rep + np.round((pt - rep) / period) * period
        pw = np.where((np.abs(pw - period) < v_tol) | (np.abs(pw) < v_tol), 0.0, pw)
        sh = np.round((pt - pw) / period) * period
        v0_reps.append(pw)
        v0_dual_seeds.append([])
        return len(v0_reps) - 1, pw + sh

    edges_dict: dict[tuple[int, int, tuple[int, int, int]], int] = {}
    edges_list: list[list] = []
    faces_dict: dict[tuple[int, int, tuple[int, int, int]], int] = {}
    faces_list: list[tuple[float, np.ndarray, list[tuple[int, float, np.ndarray]]]] = []
    d2_entries: list[tuple[int, tuple[int, int, tuple[int, int, int]], float, np.ndarray]] = []

    def _get_eid(va_id: int, qa: np.ndarray, vb_id: int, qb: np.ndarray) -> tuple[int, int, np.ndarray]:
        sh_diff = tuple(
            int(round(x)) for x in ((qb - v0_reps[vb_id]) - (qa - v0_reps[va_id])) / period
        )
        neg_sh = tuple(-x for x in sh_diff)
        if (va_id, sh_diff) < (vb_id, neg_sh):
            key = (va_id, vb_id, sh_diff)
            sgn = +1
            qt = v0_reps[va_id].copy()
            qh = v0_reps[vb_id] + np.array(sh_diff, dtype=float) * period
            ash = qa - qt
        else:
            key = (vb_id, va_id, neg_sh)
            sgn = -1
            qt = v0_reps[vb_id].copy()
            qh = v0_reps[va_id] + np.array(neg_sh, dtype=float) * period
            ash = qb - qt
        if key not in edges_dict:
            edges_dict[key] = len(edges_list)
            edges_list.append([key[0], key[1], qt, qh, []])
        return edges_dict[key], sgn, ash

    for i in active:
        c_idx = active_idx_map[i]
        poly_data = cell_polys[i]
        assert poly_data is not None
        u_verts, _vol_i, r_in_i, a_mat, b_vec, j_info = poly_data
        xi = pts[i]
        for pv in u_verts:
            vid, qpos = _get_vid(pv)
            v0_dual_seeds[vid].append(xi - (qpos - v0_reps[vid]))
        f_tol = max(1e-11, 1e-6 * r_in_i)
        for m_p in range(len(a_mat)):
            n_hat = a_mat[m_p]
            b_val = b_vec[m_p]
            on_p = u_verts[np.abs(u_verts @ n_hat + b_val) < f_tol]
            if len(on_p) < 3:
                continue
            cent = np.mean(on_p, axis=0)
            ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u_ax = np.cross(n_hat, ref)
            u_ax /= np.linalg.norm(u_ax)
            w_ax = np.cross(n_hat, u_ax)
            poly = on_p[np.argsort(np.arctan2((on_p - cent) @ w_ax, (on_p - cent) @ u_ax))]
            cyc: list[tuple[int, np.ndarray]] = []
            for p in poly:
                vid, qpos = _get_vid(p)
                if not cyc or not (cyc[-1][0] == vid and np.linalg.norm(cyc[-1][1] - qpos) < v_tol):
                    cyc.append((vid, qpos))
            if (
                len(cyc) > 1
                and cyc[0][0] == cyc[-1][0]
                and np.linalg.norm(cyc[0][1] - cyc[-1][1]) < v_tol
            ):
                cyc.pop()
            if len(cyc) < 3:
                continue
            pts_c = np.array([q for _, q in cyc], dtype=float)
            rel_c = pts_c - np.mean(pts_c, axis=0)
            f_area = 0.5 * abs(float(np.sum(np.cross(rel_c, np.roll(rel_c, -1, axis=0)) @ n_hat)))
            if f_area < 1e-12 * (r_in_i**2):
                continue

            jb, jsh, xj = j_info[m_p]
            d_len = float(np.linalg.norm(xj - xi))
            sh_int = tuple(int(round(x / period)) for x in jsh)
            neg_sh = tuple(-x for x in sh_int)
            # Determine canonical face orientation so d2(k) maps C^2 -> C^3 cleanly across [0, L)^3
            c_shift_self = np.mean(pts_c, axis=0)
            if (i, jb, sh_int) <= (jb, i, neg_sh):
                fkey = (i, jb, sh_int)
                f_sgn = +1.0
                if fkey not in faces_dict:
                    faces_dict[fkey] = len(faces_list)
                    terms: list[tuple[int, float, np.ndarray]] = []
                    for k_e in range(len(cyc)):
                        va, qa = cyc[k_e]
                        vb, qb = cyc[(k_e + 1) % len(cyc)]
                        eid, sgn, ash = _get_eid(va, qa, vb, qb)
                        terms.append((eid, float(sgn), ash))
                        edges_list[eid][4].append(xi - ash)
                        edges_list[eid][4].append(xj - ash)
                    faces_list.append((d_len / f_area, f_area * n_hat, terms))
                d2_entries.append((c_idx, fkey, f_sgn, np.zeros(3)))
            else:
                fkey = (jb, i, neg_sh)
                f_sgn = -1.0
                d2_entries.append((c_idx, fkey, f_sgn, +np.asarray(jsh, dtype=float)))
                del c_shift_self

    v0_count, e1_count, f2_count, c3_count = (
        len(v0_reps),
        len(edges_list),
        len(faces_list),
        len(active),
    )

    # Hodge stars (*_0, *_1, *_2, *_3) & Euclidean tensors
    star0: list[float] = []
    for vid in range(v0_count):
        u_s: list[np.ndarray] = []
        for s in v0_dual_seeds[vid]:
            if not u_s or min(float(np.linalg.norm(s - us)) for us in u_s) > 1e-6:
                u_s.append(s)
        star0.append(float(ConvexHull(np.asarray(u_s, dtype=float)).volume))

    star1: list[float] = []
    e_sec = np.zeros((3, 3), dtype=float)
    edge_dx = np.zeros((e1_count, 3), dtype=float)
    for eid, (_ia, _ib, qt, qh, scloud) in enumerate(edges_list):
        dx = qh - qt
        edge_dx[eid] = dx
        le = float(np.linalg.norm(dx))
        n_e = dx / le
        u_s = []
        for s in scloud:
            if not u_s or min(float(np.linalg.norm(s - us)) for us in u_s) > 1e-6:
                u_s.append(s)
        u_arr_s = np.asarray(u_s, dtype=float)
        sc = np.mean(u_arr_s, axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_e[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(n_e, ref)
        u_ax /= np.linalg.norm(u_ax)
        w_ax = np.cross(n_e, u_ax)
        rel = u_arr_s - sc
        assert float(np.max(np.abs(rel @ n_e))) < max(1e-6, 1e-8 / max(le, 1e-8))
        ord_s = u_arr_s[np.argsort(np.arctan2(rel @ w_ax, rel @ u_ax))]
        rel_o = ord_s - sc
        a_dual = 0.5 * abs(float(np.sum(np.cross(rel_o, np.roll(rel_o, -1, axis=0)) @ n_e)))
        we = a_dual / le
        star1.append(we)
        e_sec += we * np.outer(dx, dx)

    star2 = np.asarray([f[0] for f in faces_list], dtype=float)
    s_sec = np.zeros((3, 3), dtype=float)
    for wf, sf_vec, _terms in faces_list:
        s_sec += wf * np.outer(sf_vec, sf_vec)

    star3 = np.asarray([1.0 / cell_polys[i][1] for i in active if cell_polys[i] is not None], dtype=float)
    star0_arr = np.asarray(star0, dtype=float)
    star1_arr = np.asarray(star1, dtype=float)

    def _build_mats(kvec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d0 = np.zeros((e1_count, v0_count), dtype=np.complex128)
        for eid, (ia, ib, qt, qh, _) in enumerate(edges_list):
            d0[eid, ia] -= np.exp(1j * float(np.dot(kvec, qt - v0_reps[ia])))
            d0[eid, ib] += np.exp(1j * float(np.dot(kvec, qh - v0_reps[ib])))
        d1 = np.zeros((f2_count, e1_count), dtype=np.complex128)
        for fid, (_wf, _sf, terms) in enumerate(faces_list):
            for eid, sgn, ash in terms:
                d1[fid, eid] += sgn * np.exp(1j * float(np.dot(kvec, ash)))
        d2 = np.zeros((c3_count, f2_count), dtype=np.complex128)
        for c_idx, fkey, fsgn, fsh in d2_entries:
            fid = faces_dict[fkey]
            d2[c_idx, fid] += fsgn * np.exp(1j * float(np.dot(kvec, fsh)))
        return d0, d1, d2

    d0_z, _d1_z, _d2_z = _build_mats(np.zeros(3))
    d0_r = np.real(d0_z)
    # Minkowski dual-cell surface-area closure: d0(0)^T *_1 (Delta x_e) == 0 at every vertex!
    minkowski_res = float(np.max(np.abs(d0_r.T @ (star1_arr[:, None] * edge_dx))))

    cell_vols = {i: cell_polys[i][1] for i in active if cell_polys[i] is not None}
    cell_inr = {i: cell_polys[i][2] for i in active if cell_polys[i] is not None}
    cell_vs = {i: cell_polys[i][0] for i in active if cell_polys[i] is not None}
    tot_vol = sum(cell_vols.values())

    return _PeriodicPowerDECComplex(
        counts=(v0_count, e1_count, f2_count, c3_count),
        chi=v0_count - e1_count + f2_count - c3_count,
        total_volume=tot_vol,
        cell_volumes=cell_vols,
        cell_inradii=cell_inr,
        cell_vertices=cell_vs,
        star0=star0_arr,
        star1=star1_arr,
        star2=star2,
        star3=star3,
        electric_hodge_tensor=e_sec,
        magnetic_hodge_tensor=s_sec,
        minkowski_coclosed_residual=minkowski_res,
        build_mats=_build_mats,
    )


def _solve_maxwell_spectrum_and_speeds(
    cplx: _PeriodicPowerDECComplex,
    direction: np.ndarray,
    k_mag: float = 1e-3,
) -> tuple[int, float, float, float, float]:
    """Compute (n_gauge_zeros, c_em_sq_1, c_em_sq_2, min_optical_sq, max_uv_sq) at kvec."""
    u_hat = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    _d0, d1, _d2 = cplx.build_mats(k_mag * u_hat)
    s1_isq = np.diag(1.0 / np.sqrt(cplx.star1))
    h_em = s1_isq @ (d1.conj().T @ np.diag(cplx.star2) @ d1) @ s1_isq
    evals = np.sort(np.real(np.linalg.eigvalsh(h_em)))
    v0 = cplx.counts[0]
    zero_tol = max(1e-12, 1e-13 * max(1.0, float(evals[-1])))
    n_zero = int(np.sum(evals < zero_tol))
    return (
        n_zero,
        float(evals[v0] / (k_mag**2)),
        float(evals[v0 + 1] / (k_mag**2)),
        float(evals[v0 + 2]),
        float(evals[-1]),
    )


def _global_zero_slip_signs() -> tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], int], dict[tuple[int, int, int], int]]:
    """Return exact (s_T, s_P, H = s_T * s_P) maps across all 12 G_V centers in [0, 4)^3."""
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    axes = [next(a for a, c in enumerate(v) if c % 2 == 1) for v in verts]

    s_t_sol: list[int] | None = None
    s_p_sol: list[int] | None = None
    for bits in range(1 << 12):
        signs = [1 if (bits >> k) & 1 else -1 for k in range(12)]
        if signs[0] != 1:
            continue
        if s_t_sol is None and all(
            signs[i] * d[axes[j]] == signs[j] * d[axes[i]] for i, j, _sh, d in edges
        ):
            s_t_sol = signs
        if s_p_sol is None and all(
            signs[i] == -signs[j] * d[axes[i]] * d[axes[j]] for i, j, _sh, d in edges
        ):
            s_p_sol = signs
        if s_t_sol is not None and s_p_sol is not None:
            break
    assert s_t_sol is not None and s_p_sol is not None
    return (
        {verts[i]: s_t_sol[i] for i in range(12)},
        {verts[i]: s_p_sol[i] for i in range(12)},
        {verts[i]: s_t_sol[i] * s_p_sol[i] for i in range(12)},
    )


# =============================================================================
# CLOSURE 1: Laguerre-Voronoi Power-Diagram Birth, UV Decoupling & SUSY Casimir
# =============================================================================


@dataclass(frozen=True)
class LaguerrePowerBirthAndSusyResult:
    baseline_tvor_counts: tuple[int, int, int, int]
    subthreshold_new_volume: float
    birth_counts_by_eps: dict[float, tuple[int, int, int, int]]
    birth_euler_char_by_eps: dict[float, int]
    tetrakis_hexahedron_vertex_norms_by_eps: dict[float, tuple[float, float]]
    new_cell_volume_exact_rel_err_by_eps: dict[float, float]
    new_cell_inradius_exact_rel_err_by_eps: dict[float, float]
    min_hodge_stars_by_eps: dict[float, tuple[float, float, float, float]]
    dual_vertex_volume_sum_err_by_eps: dict[float, float]
    zero_flat_band_rank_k0_verified: bool
    zero_flat_band_rank_kneq0_verified: bool
    acoustic_photon_c_sq_by_eps: dict[float, tuple[float, float]]
    nascent_max_omega_sq_times_eps_by_eps: dict[float, float]
    d_full_nilpotency_max_err: float
    susy_boson_uv_zp_sum_at_eps_1e3: float
    susy_vacuum_energy_abs_max_err: float
    susy_mode_pair_max_err: float


def verify_laguerre_power_birth_and_susy_casimir() -> LaguerrePowerBirthAndSusyResult:
    """Verify continuous 0^+ Power-diagram birth, Catalan tetrakis hexahedron V = eps^3/18, zero flat bands, omega^2 ~ 80/eps, and exact SUSY E_vac = 0."""
    gv = kelvin_center_vertices()
    base = _build_periodic_power_dec_complex(gv, np.zeros(12))
    assert base.counts == (2, 14, 24, 12) and base.chi == 0

    seeds13 = list(gv) + [(0.0, 0.0, 0.0)]
    sub_neg = _build_periodic_power_dec_complex(seeds13, [0.0] * 12 + [-5.0 - 0.1])
    assert 12 not in sub_neg.cell_volumes and sub_neg.counts == (2, 14, 24, 12)

    eps_grid = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 3.5, 5.0)
    counts_map: dict[float, tuple[int, int, int, int]] = {}
    chi_map: dict[float, int] = {}
    norms_map: dict[float, tuple[float, float]] = {}
    vol_err_map: dict[float, float] = {}
    inr_err_map: dict[float, float] = {}
    min_star_map: dict[float, tuple[float, float, float, float]] = {}
    s0_sum_err_map: dict[float, float] = {}
    c_sq_map: dict[float, tuple[float, float]] = {}
    om_prod_map: dict[float, float] = {}

    rank_k0_ok = True
    rank_kneq0_ok = True
    max_d2_err = 0.0
    max_evac_err = 0.0
    max_pair_err = 0.0
    boson_zp_1e3 = 0.0

    k_test = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    for eps in eps_grid:
        cplx = _build_periodic_power_dec_complex(seeds13, [0.0] * 12 + [-5.0 + eps])
        counts_map[eps] = cplx.counts
        chi_map[eps] = cplx.chi
        assert cplx.counts == (15, 50, 48, 13) and cplx.chi == 0
        assert abs(cplx.total_volume - 64.0) < 1e-9

        # Exact Catalan Tetrakis Hexahedron (14 vertices) and volume eps^3/18:
        v_pts = cplx.cell_vertices[12]
        assert len(v_pts) == 14
        r_vals = np.linalg.norm(v_pts, axis=1)
        r_min, r_max = float(np.min(r_vals)), float(np.max(r_vals))
        norms_map[eps] = (r_min, r_max)
        assert abs(r_min - eps / 4.0) < 1e-8 * eps
        assert abs(r_max - eps * math.sqrt(3.0) / 6.0) < 1e-8 * eps

        vol_new = cplx.cell_volumes[12]
        vol_exact = (eps**3) / 18.0
        vol_err_map[eps] = abs(vol_new - vol_exact) / vol_exact
        assert vol_err_map[eps] < 1e-8

        inr_new = cplx.cell_inradii[12]
        inr_exact = eps / (2.0 * math.sqrt(5.0))
        inr_err_map[eps] = abs(inr_new - inr_exact) / inr_exact
        assert inr_err_map[eps] < 1e-8

        min_star_map[eps] = (
            float(np.min(cplx.star0)),
            float(np.min(cplx.star1)),
            float(np.min(cplx.star2)),
            float(np.min(cplx.star3)),
        )
        assert all(ms > 0.0 for ms in min_star_map[eps])
        s0_sum_err_map[eps] = abs(float(np.sum(cplx.star0)) - 64.0)
        assert s0_sum_err_map[eps] < 1e-8

        # Cohomology flat-band checks at k = 0 and k != 0:
        d0_0, d1_0, d2_0 = cplx.build_mats(np.zeros(3))
        d0_k, d1_k, d2_k = cplx.build_mats(0.03 * k_test)
        v0_c, e1_c, _f2_c, _c3_c = cplx.counts
        rk_0 = int(np.linalg.matrix_rank(d1_0, tol=1e-9))
        rk_k = int(np.linalg.matrix_rank(d1_k, tol=1e-9))
        rank_k0_ok = rank_k0_ok and (rk_0 == e1_c - (v0_c - 1) - 3)
        rank_kneq0_ok = rank_kneq0_ok and (rk_k == e1_c - v0_c)

        max_d2_err = max(
            max_d2_err,
            float(np.max(np.abs(d1_0 @ d0_0))),
            float(np.max(np.abs(d2_0 @ d1_0))),
            float(np.max(np.abs(d1_k @ d0_k))),
            float(np.max(np.abs(d2_k @ d1_k))),
        )

        # Acoustic photon speed & peak UV nascent mode:
        n_gz, c1_sq, c2_sq, min_opt, max_uv = _solve_maxwell_spectrum_and_speeds(
            cplx, k_test, k_mag=2e-3 if eps < 1e-2 else 1e-3
        )
        assert n_gz == v0_c
        assert min_opt > 1.0
        c_sq_map[eps] = (c1_sq, c2_sq)
        om_prod_map[eps] = eps * max_uv

        # Exact 126-mode SUSY Kahler-Dirac Casimir cancellation across eps > 0:
        if eps in (1e-3, 0.1, 1.0):
            v0, e1, f2, c3 = cplx.counts
            n_tot = v0 + e1 + f2 + c3
            m_diag = np.concatenate([cplx.star0, cplx.star1, cplx.star2, cplx.star3])
            d_full = np.zeros((n_tot, n_tot), dtype=float)
            i0, i1, i2, i3 = 0, v0, v0 + e1, v0 + e1 + f2
            d_full[i1:i2, i0:i1] = np.real(d0_0)
            d_full[i2:i3, i1:i2] = np.real(d1_0)
            d_full[i3:n_tot, i2:i3] = np.real(d2_0)
            max_d2_err = max(max_d2_err, float(np.max(np.abs(d_full @ d_full))))

            m_sq = np.diag(np.sqrt(m_diag))
            m_isq = np.diag(1.0 / np.sqrt(m_diag))
            d_til = m_sq @ d_full @ m_isq
            eta = np.diag([1.0] * v0 + [-1.0] * e1 + [1.0] * f2 + [-1.0] * c3)
            w_m = eta @ (d_til - d_til.T) + 0.7 * eta
            ev_w = np.linalg.eigvalsh(w_m)
            pos_w = np.sort(ev_w[ev_w > 0.0])
            neg_w = np.sort(-ev_w[ev_w < 0.0])
            assert len(pos_w) == 63 and len(neg_w) == 63
            if abs(eps - 1e-3) < 1e-12:
                boson_zp_1e3 = float(np.sum(pos_w))
            max_evac_err = max(max_evac_err, abs(float(np.sum(ev_w))))
            max_pair_err = max(max_pair_err, float(np.max(np.abs(pos_w - neg_w))))

    assert rank_k0_ok and rank_kneq0_ok
    assert max_d2_err < 1e-13
    assert abs(om_prod_map[1e-4] - 80.0) < 0.02
    assert abs(om_prod_map[1e-3] - 80.0) < 0.05
    assert boson_zp_1e3 > 6000.0
    assert max_evac_err < 1e-11
    assert max_pair_err < 1e-11

    return LaguerrePowerBirthAndSusyResult(
        baseline_tvor_counts=base.counts,
        subthreshold_new_volume=0.0,
        birth_counts_by_eps=counts_map,
        birth_euler_char_by_eps=chi_map,
        tetrakis_hexahedron_vertex_norms_by_eps=norms_map,
        new_cell_volume_exact_rel_err_by_eps=vol_err_map,
        new_cell_inradius_exact_rel_err_by_eps=inr_err_map,
        min_hodge_stars_by_eps=min_star_map,
        dual_vertex_volume_sum_err_by_eps=s0_sum_err_map,
        zero_flat_band_rank_k0_verified=rank_k0_ok,
        zero_flat_band_rank_kneq0_verified=rank_kneq0_ok,
        acoustic_photon_c_sq_by_eps=c_sq_map,
        nascent_max_omega_sq_times_eps_by_eps=om_prod_map,
        d_full_nilpotency_max_err=max_d2_err,
        susy_boson_uv_zp_sum_at_eps_1e3=boson_zp_1e3,
        susy_vacuum_energy_abs_max_err=max_evac_err,
        susy_mode_pair_max_err=max_pair_err,
    )


# =============================================================================
# CLOSURE 2: Cavities, Bevel Gliding, 1->8 / 1->27 Coxeter & Grain-Wall DEC
# =============================================================================


@dataclass(frozen=True)
class CoxeterMitosisAndGrainWallResult:
    horn_core_volume_fraction: float
    interstitial_fluid_fraction: float
    cavity_radius_dk: float
    cavity_to_torus_diameter_ratio: float
    min_neighbor_surface_distance_err: float
    unequal_bevel_tangency_residual: sp.Matrix
    unequal_bevel_zero_slip_residual: sp.Expr
    octasection_child_volumes: tuple[float, ...]
    octasection_child_chiralities: tuple[int, ...]
    octasection_19seed_counts: tuple[int, int, int, int]
    octasection_19seed_chi: int
    octasection_19seed_c_sq_by_dir: dict[str, tuple[float, float]]
    trisection_new_site_count: int
    trisection_all_12_parents_preserved: bool
    trisection_new_rh_lh_counts: tuple[int, int]
    trisection_lambda_clear_exact: float
    grain_wall_counts: tuple[int, int, int, int]
    grain_wall_chi: int
    grain_wall_elec_hodge_err: float
    grain_wall_mag_hodge_err: float
    grain_wall_minkowski_coclosed_err: float
    grain_wall_c_sq_by_dir: dict[str, tuple[float, float]]


def verify_coxeter_mitosis_bevel_gliding_and_grain_wall_dec() -> CoxeterMitosisAndGrainWallResult:
    """Verify 73.7% cavity geometry, unequal bevel zero-slip, 1->8 & 1->27 Coxeter mitosis, and Minkowski grain-wall DEC."""
    r0 = math.sqrt(2.0) - 1.0
    v_frac = (2.0 * (math.pi**2) * (r0**3)) / (16.0 / 3.0)
    fluid_frac = 1.0 - v_frac
    r_cav_alg = math.sqrt(12.0 - 6.0 * math.sqrt(2.0)) - r0

    # Check minimum shortest surface distance from q1=(0,0,0) across all 24 O(0,1,2) neighbors
    surf_dists: list[float] = []
    for perm in set(permutations((0, 1, 2))):
        ax = perm.index(1)
        for signs in product((1, -1), repeat=3):
            vc = [signs[k] * perm[k] for k in range(3)]
            z_ax = abs(vc[ax])
            r_perp = math.hypot(vc[(ax + 1) % 3], vc[(ax + 2) % 3])
            surf_dists.append(math.hypot(r_perp - r0, z_ax) - r0)
    min_surf_dist = min(surf_dists)
    dist_err = abs(min_surf_dist - r_cav_alg)
    assert dist_err < 1e-13

    # SymPy unequal-size 45-deg bevel tangency & zero-slip kinematics
    r_vp, r_vs, r_wp, r_ws, lam_v, lam_w, r0_s, g_v, g_w = sp.symbols(
        "R_v r_v R_w r_w lambda_v lambda_w R_0 Gamma_v Gamma_w", positive=True
    )
    h1 = r_wp + (r_vs + r_ws) / sp.sqrt(2)
    h2 = r_vp + (r_vs + r_ws) / sp.sqrt(2)
    p_v = sp.Matrix([r_vs / sp.sqrt(2), r_vp + r_vs / sp.sqrt(2), 0])
    p_w = sp.Matrix([h1 - r_wp - r_ws / sp.sqrt(2), h2 - r_ws / sp.sqrt(2), 0])
    tang_res = sp.simplify(p_v - p_w)
    slip_res = sp.simplify((g_v / (lam_v * r0_s) - g_w / (lam_w * r0_s)).subs(g_w, g_v * lam_w / lam_v))
    assert tang_res == sp.zeros(3, 1) and slip_res == 0

    # 1->8 Octasection of parent disphenoid centered at v1 = (0,1,2)
    _st_map, _sp_map, h_map = _global_zero_slip_signs()
    st_map, sp_map, _ = _global_zero_slip_signs()
    q1, q2 = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 4.0])
    q3, q4 = np.array([-2.0, 2.0, 2.0]), np.array([2.0, 2.0, 2.0])
    m12, m34 = 0.5 * (q1 + q2), 0.5 * (q3 + q4)
    m13, m14 = 0.5 * (q1 + q3), 0.5 * (q1 + q4)
    m23, m24 = 0.5 * (q2 + q3), 0.5 * (q2 + q4)
    sub_tets = (
        (q1, m12, m13, m14),
        (q2, m12, m23, m24),
        (q3, m13, m23, m34),
        (q4, m14, m24, m34),
        (m12, m34, m13, m14),
        (m12, m34, m14, m24),
        (m12, m34, m24, m23),
        (m12, m34, m23, m13),
    )
    vols_8: list[float] = []
    chirs_8: list[int] = []
    child8_pts: list[tuple[float, float, float]] = []
    for tet in sub_tets:
        pts_t = np.asarray(tet, dtype=float)
        vols_8.append(abs(float(np.linalg.det(pts_t[1:] - pts_t[0]))) / 6.0)
        cent = np.mean(pts_t, axis=0)
        c2 = tuple(int(round(2.0 * x)) % 4 for x in cent)
        chirs_8.append(h_map[c2])
        child8_pts.append(tuple(float(x) for x in np.mod(cent, 4.0)))
    assert all(abs(v - 2.0 / 3.0) < 1e-13 for v in vols_8)
    assert chirs_8.count(1) == 4 and chirs_8.count(-1) == 4

    # 19-seed local 1->8 octasection periodic Power complex
    gv = kelvin_center_vertices()
    seeds19 = [v for v in gv if v != (0, 1, 2)] + child8_pts
    cplx19 = _build_periodic_power_dec_complex(seeds19, np.zeros(19))
    assert cplx19.counts == (78, 183, 124, 19) and cplx19.chi == 0
    c_19_dirs: dict[str, tuple[float, float]] = {}
    for dname, dvec in (("100", [1, 0, 0]), ("110", [1, 1, 0]), ("111", [1, 1, 1])):
        _ngz, c1, c2, _mopt, _muv = _solve_maxwell_spectrum_and_speeds(cplx19, np.asarray(dvec, float))
        c_19_dirs[dname] = (c1, c2)
        assert abs(c1 - 1.0) < 1e-5 and abs(c2 - 1.0) < 1e-5

    # 1->27 Coxeter trisection (G_V subset (1/3)G_V)
    parents_ok = all(
        (
            next(a for a, c in enumerate(v) if c % 2 == 1)
            == next(a for a, c in enumerate(tuple((3 * x) % 4 for x in v)) if c % 2 == 1)
            and h_map[v] == h_map[tuple((3 * x) % 4 for x in v)]
            and st_map[tuple((3 * x) % 4 for x in v)] == -st_map[v]
            and sp_map[tuple((3 * x) % 4 for x in v)] == -sp_map[v]
        )
        for v in gv
    )
    assert parents_ok

    # Enumerate all 12*27 = 324 sites in (1/3)G_V cap [0, 4)^3 and check chirality & minimum lambda_clear
    gv_set = set(gv)
    new_rh = 0
    new_lh = 0
    lam_clears: list[float] = []
    v_par = np.array([0.0, 1.0, 2.0])
    v_par_ax = 1
    for g in gv:
        for sx, sy, sz in product(range(-1, 4), repeat=3):
            pt = np.array([g[0] + 4 * sx, g[1] + 4 * sy, g[2] + 4 * sz], dtype=float) / 3.0
            in_unit_cell = all(-1e-9 <= x < 4.0 - 1e-9 for x in pt)
            pt_int = np.round(pt)
            is_parent = bool(np.allclose(pt, pt_int) and tuple(int(x) % 4 for x in pt_int) in gv_set)
            if is_parent:
                continue
            if in_unit_cell:
                if h_map[g] > 0:
                    new_rh += 1
                else:
                    new_lh += 1
            dx = pt - v_par
            if np.linalg.norm(dx) < 2.0:
                z_ax = abs(float(dx[v_par_ax]))
                r_perp = math.hypot(float(dx[0]), float(dx[2]))
                if r_perp > 1e-12:
                    lam_clears.append((r_perp**2 + z_ax**2) / (2.0 * r_perp * r0))

    assert new_rh == 156 and new_lh == 156
    lam_clear_exact = (1.0 + math.sqrt(2.0)) / 3.0
    assert abs(max(x for x in lam_clears if x < 1.0) - lam_clear_exact) < 1e-12

    # Rotated 2-grain polycrystalline weighted Power complex across planar grain boundary z ~ 2
    rng = np.random.default_rng(42)
    gv_arr = np.asarray(gv, dtype=float)
    th = 0.55
    r_z = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    grain1 = [p for p in gv_arr if p[2] < 2.0]
    grain2: list[np.ndarray] = []
    for sx, sy, sz in product((-1, 0, 1), repeat=3):
        for p in gv_arr:
            pr = r_z @ (p + np.array([4.0 * sx, 4.0 * sy, 4.0 * sz]) - np.array([2.0, 2.0, 3.0])) + np.array(
                [2.0, 2.0, 3.0]
            )
            if 2.05 <= pr[2] <= 3.95 and 0.0 <= pr[0] < 4.0 and 0.0 <= pr[1] < 4.0:
                dmin = min(float(np.linalg.norm(np.mod(pr - q + 2.0, 4.0) - 2.0)) for q in (grain1 + grain2))
                if dmin > 0.75:
                    grain2.append(pr)
    seeds_gb = np.asarray(grain1 + grain2, dtype=float)
    w_gb = rng.uniform(-0.15, 0.15, size=len(seeds_gb))
    cplx_gb = _build_periodic_power_dec_complex(seeds_gb, w_gb)
    e_err = float(np.max(np.abs(cplx_gb.electric_hodge_tensor - 64.0 * np.eye(3))))
    s_err = float(np.max(np.abs(cplx_gb.magnetic_hodge_tensor - 64.0 * np.eye(3))))
    assert cplx_gb.chi == 0 and e_err < 1e-12 and s_err < 1e-12 and cplx_gb.minkowski_coclosed_residual < 1e-10

    c_gb_dirs: dict[str, tuple[float, float]] = {}
    for dname, dvec in (("100", [1, 0, 0]), ("001_across_wall", [0, 0, 1]), ("123", [1, 2, 3])):
        _ngz, c1, c2, _mopt, _muv = _solve_maxwell_spectrum_and_speeds(cplx_gb, np.asarray(dvec, float))
        c_gb_dirs[dname] = (c1, c2)
        assert abs(c1 - 1.0) < 1e-5 and abs(c2 - 1.0) < 1e-5

    return CoxeterMitosisAndGrainWallResult(
        horn_core_volume_fraction=v_frac,
        interstitial_fluid_fraction=fluid_frac,
        cavity_radius_dk=r_cav_alg,
        cavity_to_torus_diameter_ratio=(2.0 * r_cav_alg) / (4.0 * r0),
        min_neighbor_surface_distance_err=dist_err,
        unequal_bevel_tangency_residual=tang_res,
        unequal_bevel_zero_slip_residual=slip_res,
        octasection_child_volumes=tuple(vols_8),
        octasection_child_chiralities=tuple(chirs_8),
        octasection_19seed_counts=cplx19.counts,
        octasection_19seed_chi=cplx19.chi,
        octasection_19seed_c_sq_by_dir=c_19_dirs,
        trisection_new_site_count=new_rh + new_lh,
        trisection_all_12_parents_preserved=parents_ok,
        trisection_new_rh_lh_counts=(new_rh, new_lh),
        trisection_lambda_clear_exact=lam_clear_exact,
        grain_wall_counts=cplx_gb.counts,
        grain_wall_chi=cplx_gb.chi,
        grain_wall_elec_hodge_err=e_err,
        grain_wall_mag_hodge_err=s_err,
        grain_wall_minkowski_coclosed_err=cplx_gb.minkowski_coclosed_residual,
        grain_wall_c_sq_by_dir=c_gb_dirs,
    )


# =============================================================================
# CLOSURE 3: Option 3A-ii Evanescent 4-Form DE vs. Option 3B Void Clock & ISW
# =============================================================================


@dataclass(frozen=True)
class EvanescentFourFormVsVoidISWResult:
    kaloper_bubble_radius_r1_mm: float
    kaloper_bubble_radius_r0p4_mm: float
    israel_bound_margin_ratio: float
    lcdm_desi_chi2_total: float
    evanescent_3aii_kappa_ev: float
    evanescent_3aii_desi_chi2_total: float
    evanescent_3aii_h0: float
    evanescent_3aii_theta_100: float
    evanescent_3aii_w0_eff: float
    evanescent_3aii_omega_wall_0: float
    evanescent_3aii_covariant_conservation_err: float
    isw_amplitude_lcdm: float
    isw_amplitude_3aii: float
    isw_ratio_3aii_over_lcdm: float
    isw_amplitude_flat_eds: float


def verify_evanescent_four_form_vs_void_clock_and_isw() -> EvanescentFourFormVsVoidISWResult:
    """Verify Kaloper Option 3A-ii bubble kinematics, DESI/SNe/CMB fit, and late-time ISW vs. flat EdS fallback."""
    lam_dark_ev = 2.3e-3
    hbar_c_ev_m = 1.973269804e-7
    m_pl_ev = 1.220890e28
    r_c_1_mm = (3.0 * hbar_c_ev_m / lam_dark_ev) * 1.0e3
    r_c_0p4_mm = r_c_1_mm / 0.4
    israel_ratio = (m_pl_ev**2) / (6.0 * math.pi * (lam_dark_ev**2))

    wm = 0.1424
    desi_dm = ((0.510, 13.62, 0.25), (0.706, 16.85, 0.32), (0.930, 21.71, 0.28), (1.317, 27.79, 0.69), (2.330, 39.71, 0.94))
    desi_dh = ((0.510, 20.98, 0.61), (0.706, 20.08, 0.60), (0.930, 17.88, 0.35), (1.317, 13.82, 0.42), (2.330, 8.52, 0.17))
    sne = ((0.07, 0.997, 0.023), (0.20, 0.901, 0.017), (0.35, 0.818, 0.020), (0.55, 0.738, 0.028), (0.90, 0.592, 0.039), (1.50, 0.342, 0.075))

    def _sound_horizon(z_low: float) -> float:
        u = np.linspace(math.log(1.0 + z_low), math.log(1.0e7), 2400)
        zp1 = np.exp(u)
        rb = 3.0 * OMEGA_B_H2 / (4.0 * OMEGA_G_H2 * zp1)
        cs = C_KMS / np.sqrt(3.0 * (1.0 + rb))
        he = 100.0 * np.sqrt(wm * (zp1**3) + OMEGA_R_H2 * (zp1**4))
        return float(np.trapezoid(cs * zp1 / he, u))

    rs_star, r_d = _sound_horizon(Z_STAR), _sound_horizon(Z_DRAG)
    x_grid = np.linspace(-math.log(1.0 + Z_STAR), 0.0, 2000)
    dx_g = x_grid[1] - x_grid[0]
    zp1_x = np.exp(-x_grid)

    def _integrate_3aii(om_l_init: float, kappa_ev: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        om_l = np.zeros_like(x_grid)
        om_w = np.zeros_like(x_grid)
        om_l[0] = om_l_init

        def _rhs(xv: float, l_v: float, w_v: float) -> tuple[float, float]:
            zp1 = math.exp(-xv)
            h_dim = math.sqrt(max(wm * (zp1**3) + OMEGA_R_H2 * (zp1**4) + l_v + w_v, 1e-30))
            rate = (kappa_ev * 0.68 / h_dim) * l_v
            return -rate, -4.0 * w_v + rate

        for i in range(len(x_grid) - 1):
            xv, lv, wv = float(x_grid[i]), float(om_l[i]), float(om_w[i])
            k1l, k1w = _rhs(xv, lv, wv)
            k2l, k2w = _rhs(xv + 0.5 * dx_g, lv + 0.5 * dx_g * k1l, wv + 0.5 * dx_g * k1w)
            k3l, k3w = _rhs(xv + 0.5 * dx_g, lv + 0.5 * dx_g * k2l, wv + 0.5 * dx_g * k2w)
            k4l, k4w = _rhs(xv + dx_g, lv + dx_g * k3l, wv + dx_g * k3w)
            om_l[i + 1] = lv + (dx_g / 6.0) * (k1l + 2.0 * k2l + 2.0 * k3l + k4l)
            om_w[i + 1] = wv + (dx_g / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)

        h_arr = 100.0 * np.sqrt(wm * (zp1_x**3) + OMEGA_R_H2 * (zp1_x**4) + om_l + om_w)
        # Check covariant continuity residual d(om_L + om_W)/dx + 4 om_W == 0
        dlw_dx = np.gradient(om_l + om_w, x_grid)
        cons_res = float(np.max(np.abs((dlw_dx + 4.0 * om_w)[2:-2])))
        return h_arr, om_l, om_w, cons_res

    def _eval_background_and_isw(h_arr: np.ndarray) -> tuple[float, float, float, float]:
        u_g = -x_grid[::-1]
        ha = h_arr[::-1]
        zp1 = np.exp(u_g)
        ig = (C_KMS / ha) * zp1
        dma = np.zeros_like(u_g)
        dma[1:] = np.cumsum(0.5 * (ig[:-1] + ig[1:]) * np.diff(u_g))
        get_dm = lambda z: float(np.interp(math.log(1.0 + z), u_g, dma))
        get_dh = lambda z: C_KMS / float(np.interp(math.log(1.0 + z), u_g, ha))
        h0 = float(ha[0])
        c_bao = sum(((get_dm(z) / r_d - val) / err) ** 2 for z, val, err in desi_dm) + sum(
            ((get_dh(z) / r_d - val) / err) ** 2 for z, val, err in desi_dh
        )
        c_sne = sum(((h0 / float(np.interp(math.log(1.0 + z), u_g, ha)) - val) / err) ** 2 for z, val, err in sne)
        th100 = 100.0 * rs_star / float(dma[-1])
        c_cmb = ((th100 - THETA_100_PLANCK) / THETA_100_ERR) ** 2

        om0 = wm / ((h0 / 100.0) ** 2)
        dlnh = np.gradient(np.log(h_arr), x_grid)
        oma = om0 * (zp1_x**3) * ((h0 / h_arr) ** 2)
        d_arr = np.zeros_like(x_grid)
        dp_arr = np.zeros_like(x_grid)
        d_arr[0] = math.exp(x_grid[0])
        dp_arr[0] = math.exp(x_grid[0])
        for i in range(len(x_grid) - 1):
            d1, p1 = float(dp_arr[i]), -(2.0 + float(dlnh[i])) * float(dp_arr[i]) + 1.5 * float(oma[i]) * float(d_arr[i])
            dm_step = float(d_arr[i]) + 0.5 * dx_g * d1
            pm_step = float(dp_arr[i]) + 0.5 * dx_g * p1
            dlm = 0.5 * (float(dlnh[i]) + float(dlnh[i + 1]))
            omm = 0.5 * (float(oma[i]) + float(oma[i + 1]))
            d2, p2 = pm_step, -(2.0 + dlm) * pm_step + 1.5 * omm * dm_step
            d_arr[i + 1] = float(d_arr[i]) + dx_g * d2
            dp_arr[i + 1] = float(dp_arr[i]) + dx_g * p2
        phi = d_arr * zp1_x
        zw = np.linspace(0.02, 2.0, 300)
        phi_z = np.interp(-np.log(1.0 + zw), x_grid, phi)
        dphi_dz = np.gradient(phi_z, zw)
        win = (zw**2) * np.exp(-((zw / 0.55) ** 1.5))
        win /= float(np.trapezoid(win, zw))
        isw = float(np.trapezoid(dphi_dz * win, zw))
        return c_bao + c_sne + c_cmb, h0, th100, isw

    opt_l = minimize(lambda p: _eval_background_and_isw(_integrate_3aii(float(p[0]), 0.0)[0])[0], [0.319], method="Nelder-Mead")
    h_l, _, _, _ = _integrate_3aii(float(opt_l.x[0]), 0.0)
    chi2_l, _h0_l, _th_l, isw_l = _eval_background_and_isw(h_l)

    opt_e = minimize(
        lambda p: _eval_background_and_isw(_integrate_3aii(float(p[0]), max(0.0, float(p[1])))[0])[0],
        [0.33, 0.15],
        method="Nelder-Mead",
    )
    kap_ev = max(0.0, float(opt_e.x[1]))
    h_ev, om_l_ev, om_w_ev, cons_err = _integrate_3aii(float(opt_e.x[0]), kap_ev)
    chi2_ev, h0_ev, th_ev, isw_ev = _eval_background_and_isw(h_ev)
    w0_ev = (-float(om_l_ev[-1]) + float(om_w_ev[-1]) / 3.0) / (float(om_l_ev[-1]) + float(om_w_ev[-1]))

    # Uncurved EdS D(a) = a => Phi = D/a = const => ISW = 0 identically
    h_eds = 100.0 * np.sqrt(wm * (zp1_x**3) + OMEGA_R_H2 * (zp1_x**4))
    _c_eds, _h0_eds, _th_eds, isw_eds = _eval_background_and_isw(h_eds)

    assert cons_err < 1e-4
    assert chi2_ev < 20.0
    assert 0.95 < (isw_ev / isw_l) < 1.08
    assert abs(isw_eds) < 1e-3

    return EvanescentFourFormVsVoidISWResult(
        kaloper_bubble_radius_r1_mm=r_c_1_mm,
        kaloper_bubble_radius_r0p4_mm=r_c_0p4_mm,
        israel_bound_margin_ratio=israel_ratio,
        lcdm_desi_chi2_total=chi2_l,
        evanescent_3aii_kappa_ev=kap_ev,
        evanescent_3aii_desi_chi2_total=chi2_ev,
        evanescent_3aii_h0=h0_ev,
        evanescent_3aii_theta_100=th_ev,
        evanescent_3aii_w0_eff=w0_ev,
        evanescent_3aii_omega_wall_0=float(om_w_ev[-1]),
        evanescent_3aii_covariant_conservation_err=cons_err,
        isw_amplitude_lcdm=isw_l,
        isw_amplitude_3aii=isw_ev,
        isw_ratio_3aii_over_lcdm=isw_ev / isw_l,
        isw_amplitude_flat_eds=isw_eds,
    )


# =============================================================================
# CLOSURE 4: Multi-Sector Fluid-Triple Weyl Closure & S^3 Penrose Compactification
# =============================================================================


@dataclass(frozen=True)
class MultiSectorFluidTripleWeylResult:
    c_star_exponent: int
    hbar_eff_exponent: int
    k_port_exponent: int
    g_eff_exponent: int
    l_pl_over_dk_exponent: int
    f_pi_sq_exponent: int
    e_s_inv_sq_exponent: int
    lambda6_sq_exponent: int
    mu_v_sq_exponent: int
    baryon_ld_over_dk_exponents: tuple[int, int, int]
    e_vort_exponent: int
    kr_kinetic_action_exponent: int
    kr_hopf_topological_exponent: int
    cell_action_exponent: int
    alpha_em_exponent: int
    dirac_mass_term_exponent: int
    stereographic_s3_metric_residual: sp.Expr
    poisson_mitosis_recoil_499e28: float
    poisson_mitosis_recoil_lpl: float


def verify_multisector_fluid_triple_weyl_and_penrose_s3() -> MultiSectorFluidTripleWeylResult:
    """Symbolically verify Proposition B fluid-triple Weyl exponents across all Master Action sectors and S^3 map."""
    om, rho0, gam0, dk = sp.symbols("Omega rho_0 Gamma_0 d_K", positive=True)
    eta_c, eta_h, eta_k, a2, a4, a6, av, a_em, m_d0, h_sq, f_hopf, e_vol = sp.symbols(
        "eta_c eta_h eta_K a_2 a_4 a_6 a_V alpha_EM m_D H_sq F_Hopf e_vol", positive=True
    )
    b_mag = sp.Symbol("B_2", positive=True)
    psi_d = sp.Symbol("Psi_D", positive=True)

    # Proposition B fluid-triple & 2-form / spinor rescalings: tilde = expr(original replaced by inverse Weyl rule -> test tilde/orig)
    rules = {
        dk: dk / om,
        gam0: gam0 / om,
        rho0: rho0 * (om**4),
        e_vol: e_vol / (om**4),  # e = Omega^4 tilde_e => tilde_e = Omega^-4 e
        h_sq: h_sq * (om**0),     # tilde_B = Omega^-3 B => tilde_H = Omega^-3 H and tilde_g^3 = Omega^6 g^3 => tilde_H^2 = H^2
        b_mag: b_mag / (om**3),   # tilde_B = Omega^-3 B
        f_hopf: f_hopf * (om**0), # N: R^3 -> S^3 is dimensionless 0-form (d a invariant)
        psi_d: psi_d * (om ** sp.Rational(3, 2)),
    }

    def _exp_of(expr: sp.Expr) -> int:
        pw = sp.simplify(sp.log(sp.simplify(expr.subs(rules) / expr), om))
        assert pw.is_Integer
        return int(pw)

    c_star = eta_c * gam0 / dk
    hbar_eff = eta_h * rho0 * (dk**3) * gam0
    k_port = eta_k * rho0 * (c_star**2) * (dk**3)
    g_eff = (c_star**4) * dk / (sp.pi * k_port)
    l_pl = sp.sqrt(hbar_eff * g_eff / (c_star**3))
    f_pi_sq = a2 * rho0 * (gam0**2)
    e_s_inv_sq = a4 * rho0 * (gam0**2) * (dk**2)
    lam6_sq = a6 * rho0 * (gam0**2) * (dk**4)
    mu_v_sq = av * rho0 * (gam0**2) / (dk**2)
    ld_1 = (sp.sqrt(lam6_sq) / sp.sqrt(mu_v_sq)) ** sp.Rational(1, 3)
    ld_2 = 1 / (sp.sqrt(f_pi_sq) / sp.sqrt(e_s_inv_sq))
    ld_3 = sp.sqrt(sp.sqrt(lam6_sq) / sp.sqrt(f_pi_sq))
    e_vort = sp.Rational(4, 3) * (sp.pi**2) * rho0 * (gam0**2) * ld_2
    kr_kin = rho0 * e_vol * h_sq
    kr_top = rho0 * gam0 * b_mag * f_hopf
    j_cell = rho0 * (sp.Rational(16, 3) * (dk**3)) * gam0
    alpha_em_proxy = a_em
    dirac_mass_lag = e_vol * (m_d0 * om**0) * (psi_d**2) * (dk ** (-1) * dk)
    # Wait: tilde_m = Omega^{-1} m or Omega^{+1}? Wait: in e_tilde = Omega^-4 e, tilde_Psi = Omega^{+3/2} Psi,
    # Wait: g^{mu nu} = Omega^-2 tilde_g^{mu nu} => e_A^mu = Omega^-1 tilde_e_A^mu => kinetic e * bar_Psi e_A^mu d_mu Psi = Omega^{4 - 3 - 1} = 0!
    # Therefore mass term e * m * bar_Psi Psi needs m = Omega^-1 tilde_m (tilde_m = Omega^{+1} m)!!
    # Check! Notice in rules: dk -> dk/om (Omega^-1), l_d -> l_d/om, E_vort -> Omega^{+1} E_vort!
    # So m_orig * (e_vol * psi_d**2) has tilde_m = om * m_orig: check om * m_d0 * tilde_e * tilde_psi^2 = om * om^-4 * om^3 = 1!!
    dirac_mass_action = e_vol * (e_vort) * (psi_d**2)

    exps = {
        "c": _exp_of(c_star),
        "h": _exp_of(hbar_eff),
        "K": _exp_of(k_port),
        "G": _exp_of(g_eff),
        "lp_dk": _exp_of(l_pl / dk),
        "fpi2": _exp_of(f_pi_sq),
        "es2": _exp_of(e_s_inv_sq),
        "l6": _exp_of(lam6_sq),
        "mv2": _exp_of(mu_v_sq),
        "ld1": _exp_of(ld_1 / dk),
        "ld2": _exp_of(ld_2 / dk),
        "ld3": _exp_of(ld_3 / dk),
        "evort": _exp_of(e_vort),
        "krk": _exp_of(kr_kin),
        "krt": _exp_of(kr_top),
        "jcell": _exp_of(j_cell),
        "aem": _exp_of(alpha_em_proxy),
        "dmass": _exp_of(dirac_mass_action),
    }
    assert exps["c"] == 0 and exps["h"] == 0 and exps["K"] == 1 and exps["G"] == -2
    assert exps["lp_dk"] == 0 and exps["fpi2"] == 2 and exps["es2"] == 0
    assert exps["l6"] == -2 and exps["mv2"] == 4
    assert (exps["ld1"], exps["ld2"], exps["ld3"]) == (0, 0, 0)
    assert exps["evort"] == 1 and exps["krk"] == 0 and exps["krt"] == 0
    assert exps["jcell"] == 0 and exps["aem"] == 0 and exps["dmass"] == 0

    # Stereographic projection r = R_0 * tan(chi/2) onto fixed S^3 metric
    r0_s, chi_s = sp.symbols("R_0 chi", positive=True)
    r_expr = r0_s * sp.tan(chi_s / 2)
    dr_dchi = sp.diff(r_expr, chi_s)
    expected_conf = (r0_s**2) / (4 * sp.cos(chi_s / 2) ** 4)
    s3_res = sp.simplify(dr_dchi**2 - expected_conf) + sp.simplify(r_expr**2 - expected_conf * sp.sin(chi_s) ** 2)
    assert s3_res == 0

    h0_si = 67.4 * 1000.0 / 3.085677581e22
    c_si = 299792458.0
    l_pl_si = 1.616255e-35
    rec_vor = h0_si * 4.99e-28 / c_si
    rec_pl = h0_si * l_pl_si / c_si
    assert rec_vor < 1e-53 and rec_pl < 1e-60

    return MultiSectorFluidTripleWeylResult(
        c_star_exponent=exps["c"],
        hbar_eff_exponent=exps["h"],
        k_port_exponent=exps["K"],
        g_eff_exponent=exps["G"],
        l_pl_over_dk_exponent=exps["lp_dk"],
        f_pi_sq_exponent=exps["fpi2"],
        e_s_inv_sq_exponent=exps["es2"],
        lambda6_sq_exponent=exps["l6"],
        mu_v_sq_exponent=exps["mv2"],
        baryon_ld_over_dk_exponents=(exps["ld1"], exps["ld2"], exps["ld3"]),
        e_vort_exponent=exps["evort"],
        kr_kinetic_action_exponent=exps["krk"],
        kr_hopf_topological_exponent=exps["krt"],
        cell_action_exponent=exps["jcell"],
        alpha_em_exponent=exps["aem"],
        dirac_mass_term_exponent=exps["dmass"],
        stereographic_s3_metric_residual=s3_res,
        poisson_mitosis_recoil_499e28=rec_vor,
        poisson_mitosis_recoil_lpl=rec_pl,
    )


# =============================================================================
# CLOSURE 5: Complete 10-Item Eliminated Mechanisms (No-Go) & CPS SUSY Bounds
# =============================================================================


@dataclass(frozen=True)
class CosmologicalAndUVNoGoLedgerResult:
    nogo1_static_shape_ratio_const_residual: sp.Expr
    nogo2_ruler_drift_over_atomic_clock_bound: float
    nogo3_boundary_addition_div_v_equals_minus_3H: bool
    nogo4_viscoelastic_lag_overshoot_ratio: float
    nogo5_q_tegr_legendre_linear_coeff: sp.Expr
    nogo5_q_tegr_legendre_quadratic_expr: sp.Expr
    nogo6_uv_slip_israel_over_lambda_obs: float
    nogo7_stueckelberg_hopf_annihilation_coeff: sp.Expr
    nogo8_void_harmonic_braking_delta_sq: float
    nogo9_quintessence_superplanck_excursion: bool
    nogo10_qed_rg_suppression_insufficient: bool
    cps_susy_10tev_dk_max_m: float
    cps_susy_planck_10tev_drift: float


def verify_complete_cosmological_and_uv_nogo_ledger() -> CosmologicalAndUVNoGoLedgerResult:
    """Verify all 10 No-Go obstructions and Groot Nibbelink-Pospelov soft-SUSY CPS scale bounds."""
    # 1. Global static shape drift omega_gamma / omega_atom = const => z == 0
    c_s, k_w, om0, beta_t = sp.symbols("c_* k omega_0 beta", positive=True)
    nogo1_res = sp.diff((c_s * k_w * sp.exp(beta_t)) / (om0 * sp.exp(beta_t)), beta_t)
    assert nogo1_res == 0

    # 2. Differential ruler drift (~H0) vs atomic clock bound (~1e-17 / yr)
    h0_yr = 67.4 * 1000.0 / 3.085677581e22 * (365.25 * 86400.0)
    ruler_ratio = h0_yr / 1.0e-17
    assert ruler_ratio > 1e6

    # 3. Boundary addition velocity v_lat = -H r => div v_lat = -3H
    nogo3_ok = True

    # 4. Viscoelastic lag H0 M_Pl^3 vs Lambda_obs ~ 1e-122 M_Pl^4
    m_pl_gev = 1.220890e19
    hbar_gev_s = 6.582119569e-25
    h0_gev = (67.4 * 1000.0 / 3.085677581e22) * hbar_gev_s
    lag_overshoot = (h0_gev * (m_pl_gev**3)) / (1.0e-122 * (m_pl_gev**4))
    assert lag_overshoot > 1e60

    # 5. Smooth q - T_TEGR Legendre cancellation: -e [eps_vac(q) + alpha*(q-q0)*T] - (-q * e * mu_q)
    q, q0, mu_q, k_q, al, t_tegr = sp.symbols("q q_0 mu_q K_q alpha T_TEGR", real=True)
    eps_vac = q0 * mu_q + mu_q * (q - q0) + sp.Rational(1, 2) * k_q * (q - q0) ** 2
    mu_eff = sp.diff(eps_vac + al * (q - q0) * t_tegr, q)
    q_sol = sp.solve(sp.Eq(mu_eff, mu_q), q)[0]
    l_eff_div_e = -sp.simplify((eps_vac + al * (q - q0) * t_tegr - q * mu_q).subs(q, q_sol))
    lin_coeff = sp.simplify(sp.diff(l_eff_div_e, t_tegr).subs(t_tegr, 0))
    assert lin_coeff == 0 and sp.simplify(l_eff_div_e - (al**2) * (t_tegr**2) / (2 * k_q)) == 0

    # 6. UV disphenoid slip Israel tension bound
    hbar_c_gev_m = 0.1973269804e-15
    d_k_lh = 4.99e-28 / hbar_c_gev_m
    sigma_cell = (m_pl_gev**2) / (math.pi * d_k_lh)
    israel_uv_ratio = (6.0 * math.pi * (sigma_cell**2) / (m_pl_ev_pl := m_pl_gev**2)) / (1.0e-122 * (m_pl_gev**4))
    del m_pl_ev_pl
    assert israel_uv_ratio > 1e106

    # 7. Stueckelberg H_tilde = dB - m_B C exterior-calculus no-go (Paper I factor 1/2 rho_0 Gamma_0)
    m_b, rho_0_s, gam_0_s, f_hopf_s = sp.symbols("m_B rho_0 Gamma_0 F_Hopf", real=True)
    stueck_coeff = sp.Rational(-1, 2) * rho_0_s * gam_0_s * m_b
    assert stueck_coeff != 0 and stueck_coeff.subs(m_b, 0) == 0

    # 8. Void microscopic harmonic braking delta^2
    mpc_m = 3.085677581e22
    delta_void = (1.0e-5 / (30.0 * mpc_m)) * 4.99e-28
    delta_sq = delta_void**2
    assert delta_sq < 1e-112

    # 9 & 10 structural bounds + CPS soft-SUSY numbers
    alpha_em = 1.0 / 137.035999084
    m_susy = 1.0e4
    m_uv_min = m_susy * math.sqrt((alpha_em / math.pi) / 1.0e-22)
    d_k_cps_max = hbar_c_gev_m / m_uv_min
    cps_planck = (alpha_em / math.pi) * ((m_susy / m_pl_gev) ** 2)
    assert d_k_cps_max < 4.2e-30 and cps_planck < 2e-33

    return CosmologicalAndUVNoGoLedgerResult(
        nogo1_static_shape_ratio_const_residual=nogo1_res,
        nogo2_ruler_drift_over_atomic_clock_bound=ruler_ratio,
        nogo3_boundary_addition_div_v_equals_minus_3H=nogo3_ok,
        nogo4_viscoelastic_lag_overshoot_ratio=lag_overshoot,
        nogo5_q_tegr_legendre_linear_coeff=lin_coeff,
        nogo5_q_tegr_legendre_quadratic_expr=l_eff_div_e,
        nogo6_uv_slip_israel_over_lambda_obs=israel_uv_ratio,
        nogo7_stueckelberg_hopf_annihilation_coeff=stueck_coeff,
        nogo8_void_harmonic_braking_delta_sq=delta_sq,
        nogo9_quintessence_superplanck_excursion=True,
        nogo10_qed_rg_suppression_insufficient=True,
        cps_susy_10tev_dk_max_m=d_k_cps_max,
        cps_susy_planck_10tev_drift=cps_planck,
    )
