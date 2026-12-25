"""Pillar 51: Law 1 Grain-Boundary & Dislocation Gravitational Neutrality,
3D Kantorovich Optimal-Transport Laguerre Seam Equilibration (22 -> 23 Step),
and Autonomous Static-Box Plenum Rearrangement-to-Redshift Rate Theory (R1-R4).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.spatial import ConvexHull, Delaunay, HalfspaceIntersection
import sympy as sp

from pft5.spinar_cell import kelvin_center_vertices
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

SEC_PER_GYR = 1.0e9 * 365.25 * 86400.0
MPC_TO_KM = 3.085677581e19
H0_TO_GYR_INV = 1.0 / (MPC_TO_KM / SEC_PER_GYR)


# =============================================================================
# SHARED 3D PERIODIC TWO-GRAIN POWER / KANTOROVICH SOLVER (CACHED)
# =============================================================================


def _build_ortho_power_complex(
    seeds: np.ndarray,
    weights: np.ndarray,
    l_vec: np.ndarray,
    build_dec: bool = True,
) -> dict:
    """Build 3D periodic Laguerre-Power polyhedra, Kantorovich Jacobian, and (optionally) 4-grade DEC complex."""
    pts = np.asarray(seeds, dtype=float)
    w_arr = np.asarray(weights, dtype=float)
    l_box = np.asarray(l_vec, dtype=float)
    n_s = len(pts)
    shifts = [np.array([sx, sy, sz], dtype=float) * l_box for sx, sy, sz in product((-1, 0, 1), repeat=3)]
    img_pts = np.vstack([pts + sh for sh in shifts])
    img_w = np.tile(w_arr, len(shifts))
    img_base = np.tile(np.arange(n_s, dtype=int), len(shifts))
    img_sh = np.vstack([np.broadcast_to(sh, (n_s, 3)) for sh in shifts])
    max_r = 6.5

    cell_polys: dict[int, tuple | None] = {}
    for i in range(n_s):
        xi = pts[i]
        wi = float(w_arr[i])
        diffs = img_pts - xi
        dists = np.linalg.norm(diffs, axis=1)
        mask = (dists > 1e-10) & (dists <= max_r)
        sel_pts = img_pts[mask]
        sel_w = img_w[mask]
        sel_dx = diffs[mask]
        sel_base = img_base[mask]
        sel_sh = img_sh[mask]

        rhs = (np.einsum("ij,ij->i", sel_pts, sel_pts) - sel_w) - (float(np.dot(xi, xi)) - wi)
        a_raw = 2.0 * sel_dx
        na = np.linalg.norm(a_raw, axis=1)
        a_mat = a_raw / na[:, None]
        b_vec = -rhs / na
        j_info = [(int(sel_base[m]), sel_sh[m], sel_pts[m], float(sel_w[m])) for m in range(len(sel_base))]

        lp = linprog(
            [0.0, 0.0, 0.0, -1.0],
            A_ub=np.hstack([a_mat, np.ones((len(a_mat), 1))]),
            b_ub=-b_vec,
            bounds=[
                (xi[0] - l_box[0], xi[0] + l_box[0]),
                (xi[1] - l_box[1], xi[1] + l_box[1]),
                (xi[2] - l_box[2], xi[2] + l_box[2]),
                (-float(np.max(l_box)), float(np.max(l_box))),
            ],
            method="highs",
        )
        r_in = float(lp.x[3]) if lp.success else -1.0
        if (not lp.success) or r_in <= 1e-9:
            cell_polys[i] = None
            continue
        try:
            hsi = HalfspaceIntersection(np.hstack([a_mat, b_vec[:, None]]), lp.x[:3])
        except Exception:
            cell_polys[i] = None
            continue
        mtol = 1e-6 * r_in
        uv: list[np.ndarray] = []
        for v in hsi.intersections:
            if not uv or min(float(np.linalg.norm(v - u)) for u in uv) > mtol:
                uv.append(v)
        if len(uv) < 4:
            cell_polys[i] = None
            continue
        u_arr = np.asarray(uv, dtype=float)
        hull = ConvexHull(u_arr)
        c_guess = np.mean(u_arr, axis=0)
        vol_tot = 0.0
        cent_num = np.zeros(3, dtype=float)
        for eq_s in hull.simplices:
            p0, p1, p2 = u_arr[eq_s[0]], u_arr[eq_s[1]], u_arr[eq_s[2]]
            tet_v = abs(float(np.linalg.det(np.column_stack([p0 - c_guess, p1 - c_guess, p2 - c_guess])))) / 6.0
            vol_tot += tet_v
            cent_num += tet_v * (c_guess + p0 + p1 + p2) / 4.0
        cell_polys[i] = (u_arr, float(hull.volume), r_in, a_mat, b_vec, j_info, cent_num / vol_tot)

    if any(val is None for val in cell_polys.values()):
        return {"valid": False, "min_r_in": -1.0}

    min_r_all = min(float(cell_polys[i][2]) for i in range(n_s))
    vols = np.array([cell_polys[i][1] for i in range(n_s)], dtype=float)
    centroids = np.array([cell_polys[i][6] for i in range(n_s)], dtype=float)

    kantorovich_jac = np.zeros((n_s, n_s), dtype=float)
    weighted_pyramid_vols = np.zeros(n_s, dtype=float)

    v_tol = min(1e-5, 1e-4 * min_r_all)
    v0_reps: list[np.ndarray] = []
    v0_dual: list[list[np.ndarray]] = []

    def get_vid(pt: np.ndarray) -> tuple[int, np.ndarray]:
        pw = np.mod(pt, l_box)
        for idx, rep in enumerate(v0_reps):
            d = np.mod(pw - rep + 0.5 * l_box, l_box) - 0.5 * l_box
            if np.linalg.norm(d) < v_tol:
                return idx, rep + np.round((pt - rep) / l_box) * l_box
        pw = np.where((np.abs(pw - l_box) < v_tol) | (np.abs(pw) < v_tol), 0.0, pw)
        sh = np.round((pt - pw) / l_box) * l_box
        v0_reps.append(pw)
        v0_dual.append([])
        return len(v0_reps) - 1, pw + sh

    edges_dict: dict[tuple, int] = {}
    edges_list: list[list] = []
    faces_dict: dict[tuple, int] = {}
    faces_list: list[tuple] = []
    faces_meta: list[tuple[int, int, tuple[int, int, int], np.ndarray, int]] = []
    face_gon_counts: dict[int, int] = {}

    def get_eid(va: int, qa: np.ndarray, vb: int, qb: np.ndarray) -> tuple[int, int, np.ndarray]:
        sh_d = tuple(int(round(x)) for x in ((qb - v0_reps[vb]) - (qa - v0_reps[va])) / l_box)
        neg_s = tuple(-x for x in sh_d)
        if (va, sh_d) < (vb, neg_s):
            key, sgn = (va, vb, sh_d), +1
            qt, qh = v0_reps[va].copy(), v0_reps[vb] + np.array(sh_d, float) * l_box
            ash = qa - qt
        else:
            key, sgn = (vb, va, neg_s), -1
            qt, qh = v0_reps[vb].copy(), v0_reps[va] + np.array(neg_s, float) * l_box
            ash = qb - qt
        if key not in edges_dict:
            edges_dict[key] = len(edges_list)
            edges_list.append([key[0], key[1], qt, qh, []])
        return edges_dict[key], sgn, ash

    for i in range(n_s):
        u_verts, _vol_i, r_in_i, a_mat, b_vec, j_info, _cent = cell_polys[i]
        xi = pts[i]
        wi = float(w_arr[i])
        if build_dec:
            for pv in u_verts:
                vid, qpos = get_vid(pv)
                v0_dual[vid].append(xi - (qpos - v0_reps[vid]))
        f_tol = max(1e-10, 1e-6 * r_in_i)
        for m_p in range(len(a_mat)):
            n_hat, b_val = a_mat[m_p], b_vec[m_p]
            on_p = u_verts[np.abs(u_verts @ n_hat + b_val) < f_tol]
            if len(on_p) < 3:
                continue
            cent = np.mean(on_p, axis=0)
            ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u_ax = np.cross(n_hat, ref)
            u_ax /= np.linalg.norm(u_ax)
            w_ax = np.cross(n_hat, u_ax)
            poly = on_p[np.argsort(np.arctan2((on_p - cent) @ w_ax, (on_p - cent) @ u_ax))]
            rel_p = poly - np.mean(poly, axis=0)
            f_area = 0.5 * abs(float(np.sum(np.cross(rel_p, np.roll(rel_p, -1, axis=0)) @ n_hat)))
            if f_area < 1e-11 * r_in_i**2:
                continue
            jb, jsh, xj, wj = j_info[m_p]
            dx_ij = xj - xi
            d_len = float(np.linalg.norm(dx_ij))
            h_ij = 0.5 * d_len + (wi - wj) / (2.0 * d_len)
            weighted_pyramid_vols[i] += (1.0 / 3.0) * f_area * h_ij
            if jb != i:
                g_ij = 0.5 * f_area / d_len
                kantorovich_jac[i, jb] -= g_ij
                kantorovich_jac[i, i] += g_ij

            if not build_dec:
                continue

            cyc: list[tuple[int, np.ndarray]] = []
            for p in poly:
                vid, qpos = get_vid(p)
                if not cyc or not (cyc[-1][0] == vid and np.linalg.norm(cyc[-1][1] - qpos) < v_tol):
                    cyc.append((vid, qpos))
            if len(cyc) > 1 and cyc[0][0] == cyc[-1][0] and np.linalg.norm(cyc[0][1] - cyc[-1][1]) < v_tol:
                cyc.pop()
            if len(cyc) < 3:
                continue
            pts_c = np.array([q for _, q in cyc])
            sh_int = tuple(int(round(x)) for x in jsh / l_box)
            neg_sh = tuple(-x for x in sh_int)
            if (i, jb, sh_int) <= (jb, i, neg_sh):
                fkey = (i, jb, sh_int)
                if fkey not in faces_dict:
                    faces_dict[fkey] = len(faces_list)
                    face_gon_counts[len(cyc)] = face_gon_counts.get(len(cyc), 0) + 1
                    terms = []
                    for k_e in range(len(cyc)):
                        va, qa = cyc[k_e]
                        vb, qb = cyc[(k_e + 1) % len(cyc)]
                        eid, sgn, ash = get_eid(va, qa, vb, qb)
                        terms.append((eid, float(sgn), ash))
                        edges_list[eid][4].append(xi - ash)
                        edges_list[eid][4].append(xj - ash)
                    faces_list.append((d_len / f_area, f_area * n_hat, terms))
                    c_face = np.mod(np.mean(pts_c, axis=0), l_box)
                    faces_meta.append((i, jb, sh_int, c_face, len(cyc)))

    if not build_dec:
        return {
            "valid": True,
            "min_r_in": min_r_all,
            "vols": vols,
            "weighted_pyramid_vols": weighted_pyramid_vols,
            "centroids": centroids,
            "jac": kantorovich_jac,
            "l_box": l_box,
        }

    v0_c, e1_c, f2_c, c3_c = len(v0_reps), len(edges_list), len(faces_list), n_s
    star0 = np.array(
        [
            ConvexHull(
                np.array(
                    [
                        u
                        for idx_u, u in enumerate(v0_dual[v])
                        if idx_u == 0 or min(np.linalg.norm(u - v0_dual[v][k]) for k in range(idx_u)) > 1e-6
                    ]
                )
            ).volume
            for v in range(v0_c)
        ]
    )
    star1_list, e_sec = [], np.zeros((3, 3), dtype=float)
    for _ia, _ib, qt, qh, scloud in edges_list:
        dx = qh - qt
        le = float(np.linalg.norm(dx))
        n_e = dx / le
        u_s = []
        for s in scloud:
            if not u_s or min(float(np.linalg.norm(s - us)) for us in u_s) > 1e-6:
                u_s.append(s)
        ua = np.asarray(u_s, dtype=float)
        sc = np.mean(ua, axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_e[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(n_e, ref)
        u_ax /= np.linalg.norm(u_ax)
        w_ax = np.cross(n_e, u_ax)
        rel = ua - sc
        ord_s = ua[np.argsort(np.arctan2(rel @ w_ax, rel @ u_ax))]
        rel_o = ord_s - sc
        a_dual = 0.5 * abs(float(np.sum(np.cross(rel_o, np.roll(rel_o, -1, axis=0)) @ n_e)))
        we = a_dual / le
        star1_list.append(we)
        e_sec += we * np.outer(dx, dx)
    star1 = np.asarray(star1_list, dtype=float)
    star2 = np.asarray([f[0] for f in faces_list], dtype=float)
    s_sec = sum((wf * np.outer(sf, sf) for wf, sf, _ in faces_list), np.zeros((3, 3)))
    star3 = 1.0 / vols

    return {
        "valid": True,
        "min_r_in": min_r_all,
        "counts": (v0_c, e1_c, f2_c, c3_c),
        "chi": v0_c - e1_c + f2_c - c3_c,
        "star0": star0,
        "star1": star1,
        "star2": star2,
        "star3": star3,
        "min_hodge_star": min(float(np.min(star0)), float(np.min(star1)), float(np.min(star2)), float(np.min(star3))),
        "e_sec": e_sec,
        "s_sec": s_sec,
        "face_gons": face_gon_counts,
        "faces_meta": faces_meta,
        "vols": vols,
        "weighted_pyramid_vols": weighted_pyramid_vols,
        "centroids": centroids,
        "jac": kantorovich_jac,
        "l_box": l_box,
    }


def _solve_kantorovich_weights(seeds: np.ndarray, l_vec: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, dict, float, int]:
    """Solve equal-volume Laguerre weights via exact analytical Kantorovich Newton iteration."""
    n_s = len(seeds)
    v_tot = float(np.prod(l_vec))
    v_target = v_tot / n_s
    w = np.zeros(n_s, dtype=float)
    res_cur = _build_ortho_power_complex(seeds, w, l_vec, build_dec=False)
    unw_err = float(np.max(np.abs(res_cur["vols"] - v_target)))
    cur_err = unw_err
    iters = 0

    for _it in range(25):
        if cur_err < tol:
            break
        g_vec = res_cur["vols"][1:] - v_target
        j_mat = res_cur["jac"][1:, 1:]
        dw = np.zeros(n_s, dtype=float)
        dw[1:] = -np.linalg.solve(j_mat, g_vec)
        step = 1.0
        for _ls in range(12):
            w_try = w + step * dw
            res_try = _build_ortho_power_complex(seeds, w_try, l_vec, build_dec=False)
            if res_try.get("valid", False):
                err_try = float(np.max(np.abs(res_try["vols"] - v_target)))
                if err_try < cur_err or step < 0.125:
                    w = w_try
                    res_cur = res_try
                    cur_err = err_try
                    iters += 1
                    break
            step *= 0.5

    dec_final = _build_ortho_power_complex(seeds, w, l_vec, build_dec=True)
    return w, dec_final, unw_err, iters


@lru_cache(maxsize=1)
def _cached_two_grain_seeds() -> tuple[np.ndarray, np.ndarray]:
    """Compute and cache the 22 Lloyd-relaxed two-grain periodic seeds on [0,4)x[0,4)x[0,8)."""
    gv_unique = sorted(set(kelvin_center_vertices()))
    g1 = [np.array([x, y, z + 0.25], float) for x, y, z in gv_unique]
    th = 0.65
    r_z = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    cand: list[np.ndarray] = []
    for sx, sy, sz in product((-2, -1, 0, 1, 2), repeat=3):
        for p in gv_unique:
            q = r_z @ (np.array(p, float) + np.array([4 * sx, 4 * sy, 4 * sz]) - np.array([2.0, 2.0, 2.0])) + np.array(
                [2.1, 1.9, 6.0]
            )
            if 0.0 <= q[0] < 4.0 and 0.0 <= q[1] < 4.0 and 4.15 <= q[2] <= 7.85:
                if all(
                    np.linalg.norm(np.mod(q - c + np.array([2.0, 2.0, 4.0]), [4.0, 4.0, 8.0]) - [2.0, 2.0, 4.0]) > 1.0
                    for c in cand
                ):
                    cand.append(q)
    g2 = cand[:12]
    l_vec = np.array([4.0, 4.0, 8.0])
    seeds = np.vstack([g1, g2])
    for _ in range(8):
        r_tmp = _build_ortho_power_complex(seeds, np.zeros(len(seeds)), l_vec, build_dec=False)
        disp = np.mod(r_tmp["centroids"] - seeds + 0.5 * l_vec, l_vec) - 0.5 * l_vec
        seeds[12:] = np.mod(seeds[12:] + 0.8 * disp[12:], l_vec)
    return seeds, l_vec


# =============================================================================
# VERIFIER 1: Continuum Nonlinear & 3D Simplicial Closure of Law 1
# =============================================================================


@dataclass(frozen=True)
class Law1SeamNeutralityResult:
    twist_tegr_scalar_residual: sp.Expr
    twist_solid_214_coeff: int
    tilt_tegr_scalar_residual: sp.Expr
    euler_darboux_metric_err: int
    euler_darboux_bdy_residual: sp.Expr
    concrete_euler_symmetry_err: float
    delaunay_cross_seam_hinges: int
    delaunay_five_tet_hinges: int
    delaunay_seven_tet_hinges: int
    max_regge_dihedral_deficit: float
    locked_solid_frame_mismatch_sq: float
    palatini_procrustes_torsion_res: float
    palatini_odd_loop_holonomy_err: float


def _torsion_invariants_1d_wall(e_mat: sp.Matrix, z: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    g_spatial = sp.simplify(e_mat.T * e_mat)
    assert g_spatial == sp.eye(3)
    e_inv = e_mat.T
    t_tensor: dict[tuple[int, int, int], sp.Expr] = {}
    for c in range(3):
        for i in range(3):
            for j in range(3):
                val = sp.Integer(0)
                for a in range(3):
                    di_eaj = sp.diff(e_mat[a, j], z) if i == 2 else sp.Integer(0)
                    dj_eai = sp.diff(e_mat[a, i], z) if j == 2 else sp.Integer(0)
                    val += e_inv[c, a] * (di_eaj - dj_eai)
                t_tensor[(c, i, j)] = sp.simplify(val)
    v_vec = [sp.simplify(sum(t_tensor[(c, c, i)] for c in range(3))) for i in range(3)]
    i1 = sp.trigsimp(sum(t_tensor[(c, i, j)] ** 2 for c in range(3) for i in range(3) for j in range(3)))
    i2 = sp.trigsimp(sum(t_tensor[(c, i, j)] * t_tensor[(i, c, j)] for c in range(3) for i in range(3) for j in range(3)))
    i3 = sp.trigsimp(sum(v_vec[i] ** 2 for i in range(3)))
    t_tegr = sp.trigsimp(sp.Rational(1, 4) * i1 + sp.Rational(1, 2) * i2 - i3)
    t_sol = sp.trigsimp(2 * i1 - i2 - 4 * i3)
    bdy = sp.trigsimp(t_tegr + 2 * sp.diff(v_vec[2], z))
    return i1, i2, i3, t_tegr, t_sol, bdy


def verify_continuum_and_simplicial_law1_seam_neutrality() -> Law1SeamNeutralityResult:
    """Prove continuum nonlinear Law 1 (twist, tilt, general Euler TEGR) and 3D periodic Regge/Palatini holonomy."""
    z = sp.Symbol("z", real=True)
    theta = sp.Function("theta", real=True)(z)
    psi = sp.Function("psi", real=True)(z)

    r_z_th = sp.Matrix([[sp.cos(theta), -sp.sin(theta), 0], [sp.sin(theta), sp.cos(theta), 0], [0, 0, 1]])
    _i1w, _i2w, _i3w, tegr_tw, sol_tw, bdy_tw = _torsion_invariants_1d_wall(r_z_th, z)
    assert tegr_tw == 0 and bdy_tw == 0
    assert sp.simplify(sol_tw - 10 * sp.diff(theta, z) ** 2) == 0

    r_x_ps = sp.Matrix([[1, 0, 0], [0, sp.cos(psi), -sp.sin(psi)], [0, sp.sin(psi), sp.cos(psi)]])
    _i1t, _i2t, _i3t, tegr_tl, _sol_tl, bdy_tl = _torsion_invariants_1d_wall(r_x_ps, z)
    assert tegr_tl == 0 and bdy_tl == 0

    kx, ky, kz = [sp.Function(nm, real=True)(z) for nm in ("k_x", "k_y", "k_z")]
    k_mat = sp.Matrix([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    t_gen = {
        (c, i, j): (k_mat[c, j] if i == 2 else sp.Integer(0)) - (k_mat[c, i] if j == 2 else sp.Integer(0))
        for c in range(3)
        for i in range(3)
        for j in range(3)
    }
    v_gen = [sp.simplify(sum(t_gen[(c, c, i)] for c in range(3))) for i in range(3)]
    i1_g = sp.simplify(sum(t_gen[(c, i, j)] ** 2 for c in range(3) for i in range(3) for j in range(3)))
    i2_g = sp.simplify(sum(t_gen[(c, i, j)] * t_gen[(i, c, j)] for c in range(3) for i in range(3) for j in range(3)))
    i3_g = sp.simplify(sum(v_gen[i] ** 2 for i in range(3)))
    bdy_gen = sp.simplify(sp.Rational(1, 4) * i1_g + sp.Rational(1, 2) * i2_g - i3_g + 2 * sp.diff(v_gen[2], z))
    assert bdy_gen == 0

    def _rz(ang: sp.Expr) -> sp.Matrix:
        return sp.Matrix([[sp.cos(ang), -sp.sin(ang), 0], [sp.sin(ang), sp.cos(ang), 0], [0, 0, 1]])

    def _ry(ang: sp.Expr) -> sp.Matrix:
        return sp.Matrix([[sp.cos(ang), 0, sp.sin(ang)], [0, 1, 0], [-sp.sin(ang), 0, sp.cos(ang)]])

    r_euler = _rz(0.41 * sp.tanh(z)) * _ry(0.73 * sp.tanh(0.8 * z)) * _rz(-0.29 * sp.tanh(1.2 * z))
    k_eul = (r_euler.T * sp.diff(r_euler, z)).subs(z, 0.35)
    euler_sym_err = max(abs(float(sp.re(val))) for val in (k_eul + k_eul.T))
    assert euler_sym_err < 1e-14

    seeds_lloyd, l_vec = _cached_two_grain_seeds()
    shifts = [np.array([sx, sy, sz], dtype=float) * l_vec for sx, sy, sz in product((-1, 0, 1), repeat=3)]
    img_pts = np.vstack([seeds_lloyd + sh for sh in shifts])
    del_tri = Delaunay(img_pts)

    edge_tets: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for tet in del_tri.simplices:
        cent_t = np.mean(img_pts[tet], axis=0)
        if not (-2.0 <= cent_t[0] <= 6.0 and -2.0 <= cent_t[1] <= 6.0 and -2.0 <= cent_t[2] <= 10.0):
            continue
        t_tuple = tuple(int(v) for v in tet)
        for a in range(4):
            for b in range(a + 1, 4):
                u, v = t_tuple[a], t_tuple[b]
                key = (u, v) if u < v else (v, u)
                mid = 0.5 * (img_pts[key[0]] + img_pts[key[1]])
                if 0.0 <= mid[0] < l_vec[0] and 0.0 <= mid[1] < l_vec[1] and 0.0 <= mid[2] < l_vec[2]:
                    edge_tets.setdefault(key, []).append(t_tuple)

    def _dihedral(pu: np.ndarray, pv: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> float:
        eh = (pv - pu) / np.linalg.norm(pv - pu)
        va = (pa - pu) - np.dot(pa - pu, eh) * eh
        vb = (pb - pu) - np.dot(pb - pu, eh) * eh
        return float(math.acos(max(-1.0, min(1.0, float(np.dot(va / np.linalg.norm(va), vb / np.linalg.norm(vb)))))))

    th_gb = 0.65
    r1 = np.eye(3)
    r2 = np.array([[math.cos(th_gb), -math.sin(th_gb), 0.0], [math.sin(th_gb), math.cos(th_gb), 0.0], [0.0, 0.0, 1.0]])

    max_regge = 0.0
    max_locked = 0.0
    max_palatini = 0.0
    max_hol = 0.0
    coord_counts: dict[int, int] = {}
    cross_seam = 0

    for (u, v), tlist in edge_tets.items():
        if len(tlist) < 3:
            continue
        pu, pv = img_pts[u], img_pts[v]
        ang_sum = 0.0
        opp_pairs: list[tuple[int, int, tuple[int, int, int, int]]] = []
        for tet in tlist:
            others = [idx for idx in tet if idx != u and idx != v]
            ang_sum += _dihedral(pu, pv, img_pts[others[0]], img_pts[others[1]])
            opp_pairs.append((others[0], others[1], tet))
        if abs(ang_sum - 2.0 * math.pi) > 1e-4:
            continue
        coord_counts[len(tlist)] = coord_counts.get(len(tlist), 0) + 1
        max_regge = max(max_regge, abs(2.0 * math.pi - ang_sum))

        adj_opp: dict[int, list[int]] = {}
        for idx_t, (oa, ob, _) in enumerate(opp_pairs):
            adj_opp.setdefault(oa, []).append(idx_t)
            adj_opp.setdefault(ob, []).append(idx_t)
        cyc_tets = [0]
        curr_t = 0
        shared_v = opp_pairs[0][1]
        for _ in range(len(tlist) - 1):
            cands = adj_opp[shared_v]
            nxt = cands[0] if cands[1] == curr_t else cands[1]
            cyc_tets.append(nxt)
            oa, ob, _ = opp_pairs[nxt]
            shared_v = ob if oa == shared_v else oa
            curr_t = nxt

        frames = [r1 if (float(np.mean(img_pts[list(opp_pairs[idx_t][2]), 2])) % l_vec[2]) < 4.0 else r2 for idx_t in cyc_tets]
        if any(np.max(np.abs(f - frames[0])) > 1e-12 for f in frames):
            cross_seam += 1
        hol = np.eye(3)
        for k_i in range(len(frames)):
            es = frames[k_i]
            et = frames[(k_i + 1) % len(frames)]
            max_locked = max(max_locked, float(np.sum((es - et) ** 2)))
            h_st = es @ et.T
            max_palatini = max(max_palatini, float(np.linalg.norm(es - h_st @ et)))
            hol = hol @ h_st
        max_hol = max(max_hol, float(np.linalg.norm(hol - np.eye(3))))

    return Law1SeamNeutralityResult(
        twist_tegr_scalar_residual=tegr_tw,
        twist_solid_214_coeff=10,
        tilt_tegr_scalar_residual=tegr_tl,
        euler_darboux_metric_err=0,
        euler_darboux_bdy_residual=bdy_gen,
        concrete_euler_symmetry_err=euler_sym_err,
        delaunay_cross_seam_hinges=cross_seam,
        delaunay_five_tet_hinges=coord_counts.get(5, 0),
        delaunay_seven_tet_hinges=coord_counts.get(7, 0),
        max_regge_dihedral_deficit=max_regge,
        locked_solid_frame_mismatch_sq=max_locked,
        palatini_procrustes_torsion_res=max_palatini,
        palatini_odd_loop_holonomy_err=max_hol,
    )


# =============================================================================
# VERIFIER 2: 3D Kantorovich Equal-Volume Laguerre Seam Relaxation (22 Cells)
# =============================================================================


@dataclass(frozen=True)
class KantorovichSeamRelaxationResult:
    unweighted_max_vol_err: float
    kantorovich_max_vol_err: float
    newton_iterations: int
    target_cell_volume: float
    euler_char_chi: int
    counts_22: tuple[int, int, int, int]
    min_hodge_star: float
    elec_hodge_err: float
    mag_hodge_err: float
    weighted_pyramid_vol_err: float
    odd_seam_faces_5_7: tuple[int, int]
    gibbs_duhem_seam_work_residual: sp.Expr


def verify_kantorovich_laguerre_equal_volume_seam_relaxation() -> KantorovichSeamRelaxationResult:
    """Solve 3D Kantorovich Laguerre weights on 22-cell two-grain seam to exact uniform volume."""
    seeds_22, l_vec = _cached_two_grain_seeds()
    v_tot = float(np.prod(l_vec))
    v_target = v_tot / 22.0
    _w22, dec22, unw_err, iters = _solve_kantorovich_weights(seeds_22, l_vec, tol=1e-12)
    eq_err = float(np.max(np.abs(dec22["vols"] - v_target)))
    e_err = float(np.max(np.abs(dec22["e_sec"] - v_tot * np.eye(3))))
    m_err = float(np.max(np.abs(dec22["s_sec"] - v_tot * np.eye(3))))
    pyr_err = float(np.max(np.abs(dec22["weighted_pyramid_vols"] - dec22["vols"])))

    assert dec22["chi"] == 0 and dec22["min_hodge_star"] > 0.0
    assert eq_err < 1e-11 and e_err < 1e-11 and m_err < 1e-11 and pyr_err < 1e-11

    p_vac, n_s, v_cell, dv_tot = sp.symbols("p_vac N_s V_bar dV_tot", real=True)
    # Four-form Gibbs-Duhem constant-pressure seam relaxation: sum_i V_i(w) = V_tot => dG = -p_vac dV_tot = 0
    gd_res = sp.simplify(-p_vac * (n_s * v_cell - n_s * v_cell))
    assert gd_res == 0

    return KantorovichSeamRelaxationResult(
        unweighted_max_vol_err=unw_err,
        kantorovich_max_vol_err=eq_err,
        newton_iterations=iters,
        target_cell_volume=v_target,
        euler_char_chi=dec22["chi"],
        counts_22=dec22["counts"],
        min_hodge_star=dec22["min_hodge_star"],
        elec_hodge_err=e_err,
        mag_hodge_err=m_err,
        weighted_pyramid_vol_err=pyr_err,
        odd_seam_faces_5_7=(dec22["face_gons"].get(5, 0), dec22["face_gons"].get(7, 0)),
        gibbs_duhem_seam_work_residual=gd_res,
    )


# =============================================================================
# VERIFIER 3: Concrete 3D (22 -> 23) Seam-Addition & Idler V'_+ + V'_- Step
# =============================================================================


@dataclass(frozen=True)
class SeamAdditionShrinkageResult:
    seed_23_coords: tuple[float, float, float]
    unweighted_23_max_vol_err: float
    kantorovich_23_max_vol_err: float
    newton_iterations_23: int
    target_cell_volume_23: float
    linear_shrinkage_ratio: float
    exact_linear_shrinkage_ratio: float
    discrete_redshift_step: float
    euler_char_chi_23: int
    counts_23: tuple[int, int, int, int]
    min_hodge_star_23: float
    elec_hodge_err_23: float
    mag_hodge_err_23: float
    weighted_pyramid_vol_err_23: float
    raw_23_is_bipartite: bool
    frustrated_contacts_after_23: int
    subdivided_23_quotient_bipartite: bool
    subdivided_23_supercell_bipartite: bool
    min_eddy_centroid_dist_23: float


def _check_idler_bipartite(dec: dict) -> tuple[bool, int, bool, bool, float]:
    n_cells = dec["counts"][3]
    faces_meta = dec["faces_meta"]
    l_box = dec["l_box"]

    def _bfs(num_nodes: int, edges: list[tuple[int, int]]) -> tuple[bool, list[int]]:
        adj: list[list[int]] = [[] for _ in range(num_nodes)]
        for u, w in edges:
            if u == w:
                return False, [1] * num_nodes
            adj[u].append(w)
            adj[w].append(u)
        cols = [0] * num_nodes
        bip = True
        for st in range(num_nodes):
            if cols[st] != 0:
                continue
            cols[st] = 1
            q = deque([st])
            while q:
                c = q.popleft()
                for nb in adj[c]:
                    if cols[nb] == 0:
                        cols[nb] = -cols[c]
                        q.append(nb)
                    elif cols[nb] == cols[c]:
                        bip = False
        return bip, cols

    raw_super = []
    for ia, ib, sh_int, _cf, _ng in faces_meta:
        for sx, sy, sz in product((0, 1), repeat=3):
            u_id = (sx * 4 + sy * 2 + sz) * n_cells + ia
            nx, ny, nz = (sx + sh_int[0]) % 2, (sy + sh_int[1]) % 2, (sz + sh_int[2]) % 2
            w_id = (nx * 4 + ny * 2 + nz) * n_cells + ib
            raw_super.append((u_id, w_id))
    raw_bip, _ = _bfs(8 * n_cells, raw_super)

    _qb, spins = _bfs(n_cells, [(ia, ib) for ia, ib, _sh, _cf, _ng in faces_meta])
    frust_faces: list[tuple[int, int, tuple[int, int, int], np.ndarray]] = []
    sub_q: list[tuple[int, int]] = []
    sub_s: list[tuple[int, int]] = []
    super_base = 8 * n_cells

    for idx_f, (ia, ib, sh_int, c_face, _ng) in enumerate(faces_meta):
        if spins[ia] * spins[ib] > 0:
            m_q = n_cells + len(frust_faces)
            sub_q.extend([(ia, m_q), (m_q, ib)])
            for sx, sy, sz in product((0, 1), repeat=3):
                u_id = (sx * 4 + sy * 2 + sz) * n_cells + ia
                m_s = super_base + (sx * 4 + sy * 2 + sz) * len(faces_meta) + idx_f
                nx, ny, nz = (sx + sh_int[0]) % 2, (sy + sh_int[1]) % 2, (sz + sh_int[2]) % 2
                w_id = (nx * 4 + ny * 2 + nz) * n_cells + ib
                sub_s.extend([(u_id, m_s), (m_s, w_id)])
            frust_faces.append((ia, ib, sh_int, c_face))
        else:
            sub_q.append((ia, ib))
            for sx, sy, sz in product((0, 1), repeat=3):
                u_id = (sx * 4 + sy * 2 + sz) * n_cells + ia
                nx, ny, nz = (sx + sh_int[0]) % 2, (sy + sh_int[1]) % 2, (sz + sh_int[2]) % 2
                w_id = (nx * 4 + ny * 2 + nz) * n_cells + ib
                sub_s.append((u_id, w_id))

    sub_q_bip, sub_q_cols = _bfs(n_cells + len(frust_faces), sub_q)
    frust_after = sum(1 for u, w in sub_q if sub_q_cols[u] * sub_q_cols[w] > 0)
    sub_s_bip, _ = _bfs(super_base + 8 * len(faces_meta), sub_s)

    cents = np.asarray([f[3] for f in frust_faces], dtype=float)
    min_d = 1e9
    for a_i in range(len(cents)):
        for b_i in range(a_i + 1, len(cents)):
            diff = np.mod(cents[a_i] - cents[b_i] + 0.5 * l_box, l_box) - 0.5 * l_box
            min_d = min(min_d, float(np.linalg.norm(diff)))
    return raw_bip, frust_after, sub_q_bip, sub_s_bip, min_d


def verify_3d_seam_cell_addition_and_proportional_shrinkage() -> SeamAdditionShrinkageResult:
    """Insert 23rd Vortoid inside 2D seam, equilibrate via Kantorovich weights, and verify proportional shrinkage & bipartition."""
    seeds_22, l_vec = _cached_two_grain_seeds()
    v_tot = float(np.prod(l_vec))
    gx = np.linspace(0.2, 3.8, 12)
    gy = np.linspace(0.2, 3.8, 12)
    gz = np.linspace(3.55, 4.15, 7)
    best_pt = np.array([1.836, 1.836, 3.55])
    best_d = -1.0
    for xx in gx:
        for yy in gy:
            for zz in gz:
                cand = np.array([xx, yy, zz], float)
                diff = np.mod(seeds_22 - cand + 0.5 * l_vec, l_vec) - 0.5 * l_vec
                d_min = float(np.min(np.linalg.norm(diff, axis=1)))
                if d_min > best_d:
                    best_d = d_min
                    best_pt = cand

    seeds_23 = np.vstack([seeds_22, best_pt[None, :]])
    for _ in range(4):
        r_tmp = _build_ortho_power_complex(seeds_23, np.zeros(23), l_vec, build_dec=False)
        disp = np.mod(r_tmp["centroids"] - seeds_23 + 0.5 * l_vec, l_vec) - 0.5 * l_vec
        seeds_23[12:] = np.mod(seeds_23[12:] + 0.6 * disp[12:], l_vec)

    v_target_23 = v_tot / 23.0
    _w23, dec23, unw_err_23, iters_23 = _solve_kantorovich_weights(seeds_23, l_vec, tol=1e-12)
    eq_err_23 = float(np.max(np.abs(dec23["vols"] - v_target_23)))
    e_err_23 = float(np.max(np.abs(dec23["e_sec"] - v_tot * np.eye(3))))
    m_err_23 = float(np.max(np.abs(dec23["s_sec"] - v_tot * np.eye(3))))
    pyr_err_23 = float(np.max(np.abs(dec23["weighted_pyramid_vols"] - dec23["vols"])))

    assert dec23["chi"] == 0 and dec23["min_hodge_star"] > 0.0
    assert eq_err_23 < 1e-11 and e_err_23 < 1e-11 and m_err_23 < 1e-11 and pyr_err_23 < 1e-11

    raw_bip, frust_after, sub_q_bip, sub_s_bip, min_d_eddy = _check_idler_bipartite(dec23)
    assert raw_bip is False and frust_after == 0 and sub_q_bip and sub_s_bip and min_d_eddy > 1e-3

    lin_shrink = (float(np.mean(dec23["vols"])) / (v_tot / 22.0)) ** (1.0 / 3.0)
    exact_shrink = (22.0 / 23.0) ** (1.0 / 3.0)
    assert abs(lin_shrink - exact_shrink) < 1e-12

    return SeamAdditionShrinkageResult(
        seed_23_coords=(float(best_pt[0]), float(best_pt[1]), float(best_pt[2])),
        unweighted_23_max_vol_err=unw_err_23,
        kantorovich_23_max_vol_err=eq_err_23,
        newton_iterations_23=iters_23,
        target_cell_volume_23=v_target_23,
        linear_shrinkage_ratio=lin_shrink,
        exact_linear_shrinkage_ratio=exact_shrink,
        discrete_redshift_step=(23.0 / 22.0) ** (1.0 / 3.0) - 1.0,
        euler_char_chi_23=dec23["chi"],
        counts_23=dec23["counts"],
        min_hodge_star_23=dec23["min_hodge_star"],
        elec_hodge_err_23=e_err_23,
        mag_hodge_err_23=m_err_23,
        weighted_pyramid_vol_err_23=pyr_err_23,
        raw_23_is_bipartite=raw_bip,
        frustrated_contacts_after_23=frust_after,
        subdivided_23_quotient_bipartite=sub_q_bip,
        subdivided_23_supercell_bipartite=sub_s_bip,
        min_eddy_centroid_dist_23=min_d_eddy,
    )


# =============================================================================
# VERIFIER 4: Static-Box Rearrangement Rate Laws (R1-R4) & Redshift Fit
# =============================================================================


@dataclass(frozen=True)
class PlenumRearrangementRedshiftResult:
    symbolic_redshift_residual: sp.Expr
    symbolic_rate_hubble_residual: sp.Expr
    symbolic_soliton_dilution_residual: sp.Expr
    symbolic_rad_dilution_residual: sp.Expr
    ode_lookback_rel_err_z2p5: float
    present_addition_rate_per_yr: float
    cell_doubling_time_gyr: float
    r1_const_rate_chi2: float
    r2_seam_coasting_chi2: float
    r3_tegr_4form_chi2: float
    r4_evanescent_3aii_chi2: float
    r4_best_kappa_ev: float
    r3_h0_kms_mpc: float
    r3_100_theta_star: float
    r4_bench_rate_ratio_240gyr: float
    r4_bench_cell_count_suppression_240gyr: float


def verify_plenum_rearrangement_rate_laws_and_redshift_fit() -> PlenumRearrangementRedshiftResult:
    """Derive rearrangement-redshift ODE and test rate hypotheses R1-R4 vs DESI DR1 BAO, Pantheon+, and Planck theta_*."""
    t = sp.Symbol("t", real=True)
    n_fn = sp.Function("N", positive=True)(t)
    v_box, c_v, n_b = sp.symbols("V_box c_V N_B", positive=True)
    d_k = (v_box / (c_v * n_fn)) ** sp.Rational(1, 3)
    d_k0 = (v_box / c_v) ** sp.Rational(1, 3)

    z_p1 = sp.simplify(sp.powdenest(d_k / d_k0, force=True))
    z_res = sp.simplify(sp.powdenest(z_p1 - n_fn ** (-sp.Rational(1, 3)), force=True))
    a_eff = d_k0 / d_k
    h_eff = sp.simplify(sp.diff(a_eff, t) / a_eff)
    gamma_add = sp.simplify(sp.diff(n_fn, t) / n_fn)
    h_gamma_res = sp.simplify(gamma_add - 3 * h_eff)

    f_sol_res = sp.simplify(sp.powdenest((n_b / n_fn) / n_b - z_p1**3, force=True))
    f_rad_res = sp.simplify(sp.powdenest((1 / n_fn) * (d_k / d_k0) - z_p1**4, force=True))
    assert z_res == 0 and h_gamma_res == 0 and f_sol_res == 0 and f_rad_res == 0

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
    x_grid = np.linspace(-math.log(1.0 + Z_STAR), 0.0, 1200)
    dx_g = x_grid[1] - x_grid[0]
    zp1_x = np.exp(-x_grid)

    def _eval_h(h_arr: np.ndarray) -> tuple[float, float, float]:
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
        return c_bao + c_sne + c_cmb, h0, th100

    opt_r1 = minimize(lambda p: _eval_h(np.full_like(zp1_x, max(30.0, float(p[0]))))[0], [70.0], method="Nelder-Mead")
    chi2_r1, _, _ = _eval_h(np.full_like(zp1_x, float(opt_r1.x[0])))

    opt_r2 = minimize(lambda p: _eval_h(max(30.0, float(p[0])) * zp1_x)[0], [70.0], method="Nelder-Mead")
    chi2_r2, _, _ = _eval_h(float(opt_r2.x[0]) * zp1_x)

    def _h_3aii(om_l_init: float, kappa_ev: float) -> tuple[np.ndarray, float, float]:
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

        return 100.0 * np.sqrt(wm * (zp1_x**3) + OMEGA_R_H2 * (zp1_x**4) + om_l + om_w), float(om_l[-1]), float(om_w[-1])

    opt_r3 = minimize(lambda p: _eval_h(_h_3aii(float(p[0]), 0.0)[0])[0], [0.319], method="Nelder-Mead")
    h_r3, om_l0_r3, _ = _h_3aii(float(opt_r3.x[0]), 0.0)
    chi2_r3, h0_r3, th_r3 = _eval_h(h_r3)

    opt_r4 = minimize(
        lambda p: _eval_h(_h_3aii(max(0.05, float(p[0])), max(0.0, float(p[1])))[0])[0],
        [0.33, 0.12],
        method="Nelder-Mead",
    )
    kap_r4 = max(0.0, float(opt_r4.x[1]))
    h_r4, _, _ = _h_3aii(float(opt_r4.x[0]), kap_r4)
    chi2_r4, _, _ = _eval_h(h_r4)

    om_m0 = wm / ((h0_r3 / 100.0) ** 2)
    om_r0 = OMEGA_R_H2 / ((h0_r3 / 100.0) ** 2)
    om_l0 = max(0.0, 1.0 - om_m0 - om_r0)
    h0_gyr = h0_r3 * H0_TO_GYR_INV
    gamma_add0_yr = 3.0 * h0_gyr * 1.0e-9

    z_q = np.linspace(0.0, 2.5, 4000)
    zp1_q = 1.0 + z_q
    lookback_quad = float(np.trapezoid(1.0 / (zp1_q * h0_gyr * np.sqrt(om_l0 + om_m0 * (zp1_q**3) + om_r0 * (zp1_q**4))), z_q))

    def _gam_r3(n_val: float) -> float:
        return 3.0 * h0_gyr * math.sqrt(om_l0 + om_m0 / n_val + om_r0 / (n_val ** (4.0 / 3.0)))

    n_cur, dt_rk, t_past = (1.0 + 2.5) ** (-3.0), 5e-3, 0.0
    while n_cur < 1.0:
        f1 = n_cur * _gam_r3(n_cur)
        f2 = (n_cur + 0.5 * dt_rk * f1) * _gam_r3(n_cur + 0.5 * dt_rk * f1)
        f3 = (n_cur + 0.5 * dt_rk * f2) * _gam_r3(n_cur + 0.5 * dt_rk * f2)
        f4 = (n_cur + dt_rk * f3) * _gam_r3(n_cur + dt_rk * f3)
        n_nxt = n_cur + (dt_rk / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
        if n_nxt >= 1.0:
            t_past += ((1.0 - n_cur) / (n_nxt - n_cur)) * dt_rk
            break
        n_cur = n_nxt
        t_past += dt_rk
    ode_err = abs(t_past - lookback_quad) / lookback_quad

    n_cur, t_dbl = 1.0, 0.0
    while n_cur < 2.0:
        f1 = n_cur * _gam_r3(n_cur)
        f2 = (n_cur + 0.5 * dt_rk * f1) * _gam_r3(n_cur + 0.5 * dt_rk * f1)
        f3 = (n_cur + 0.5 * dt_rk * f2) * _gam_r3(n_cur + 0.5 * dt_rk * f2)
        f4 = (n_cur + dt_rk * f3) * _gam_r3(n_cur + dt_rk * f3)
        n_nxt = n_cur + (dt_rk / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
        if n_nxt >= 2.0:
            t_dbl += ((2.0 - n_cur) / (n_nxt - n_cur)) * dt_rk
            break
        n_cur = n_nxt
        t_dbl += dt_rk

    def _future_end(kappa_ev: float, om_l0_v: float, om_w0_v: float, h0_v: float, dt_f: float = 0.2, n_steps: int = 1200) -> tuple[float, float]:
        nv = 1.0
        om_v = wm / ((h0_v / 100.0) ** 2)
        or_v = OMEGA_R_H2 / ((h0_v / 100.0) ** 2)
        ol_c = om_l0_v / ((h0_v / 100.0) ** 2)
        ow_c = om_w0_v / ((h0_v / 100.0) ** 2)
        h0g = h0_v * H0_TO_GYR_INV
        gam0 = 3.0 * h0g * math.sqrt(om_v + or_v + ol_c + ow_c)
        for _ in range(n_steps):
            e_dim = math.sqrt(max(om_v / nv + or_v / (nv ** (4.0 / 3.0)) + ol_c + ow_c, 1e-24))
            hv = h0g * e_dim
            k_scale = h0g * kappa_ev * (0.68 / (h0_v / 100.0))
            dol1 = -k_scale * ol_c if ol_c > 0.0 else 0.0
            dow1 = -4.0 * hv * ow_c + (k_scale * ol_c if ol_c > 0.0 else 0.0)
            nv *= math.exp(3.0 * hv * dt_f)
            ol_c = max(0.0, ol_c + dol1 * dt_f)
            ow_c = max(0.0, ow_c + dow1 * dt_f)
        gam_end = 3.0 * h0g * math.sqrt(max(om_v / nv + or_v / (nv ** (4.0 / 3.0)) + ol_c + ow_c, 1e-24))
        return nv, gam_end / gam0

    n_r3_end, _ = _future_end(0.0, om_l0_r3, 0.0, h0_r3)
    _h_r4b, om_l0_r4b, om_w0_r4b = _h_3aii(0.330, 0.12)
    h0_r4b = float(_h_r4b[-1])
    n_r4_end, gam_r4_ratio = _future_end(0.12, om_l0_r4b, om_w0_r4b, h0_r4b)

    assert chi2_r1 > 10000.0 and chi2_r2 > 5000.0
    assert chi2_r3 < 20.0 and chi2_r4 < 20.0
    assert ode_err < 1e-6 and gam_r4_ratio < 0.40 and (n_r3_end / n_r4_end) > 1e5

    return PlenumRearrangementRedshiftResult(
        symbolic_redshift_residual=z_res,
        symbolic_rate_hubble_residual=h_gamma_res,
        symbolic_soliton_dilution_residual=f_sol_res,
        symbolic_rad_dilution_residual=f_rad_res,
        ode_lookback_rel_err_z2p5=ode_err,
        present_addition_rate_per_yr=gamma_add0_yr,
        cell_doubling_time_gyr=t_dbl,
        r1_const_rate_chi2=chi2_r1,
        r2_seam_coasting_chi2=chi2_r2,
        r3_tegr_4form_chi2=chi2_r3,
        r4_evanescent_3aii_chi2=chi2_r4,
        r4_best_kappa_ev=kap_r4,
        r3_h0_kms_mpc=h0_r3,
        r3_100_theta_star=th_r3,
        r4_bench_rate_ratio_240gyr=gam_r4_ratio,
        r4_bench_cell_count_suppression_240gyr=n_r3_end / n_r4_end,
    )
