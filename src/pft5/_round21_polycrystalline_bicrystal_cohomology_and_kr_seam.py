#!/usr/bin/env python3
r"""Round 21 Production Solver Module
(`_round21_polycrystalline_bicrystal_cohomology_and_kr_seam.py`)
================================================================
Standalone, zero-exploratory-import production module distilling the verified
Round 21 Gate 3 polycrystalline Voronoi bicrystal seam cohomology, Z_2 2-form
Bianchi closure, Hodge bystander orthogonality, and cross-seam Kalb-Ramond
linking transparency proofs:

  SECTION 1 (`section1_periodic_rotated_bicrystal_voronoi_bianchi`):
    - Builds and verifies 9 genuine 3D periodic rotated BCC Voronoi-Delaunay
      bicrystals on [0, L)^3 across 3 cell counts N_c in {16, 32, 64} and
      3 grain misorientation angles theta in {0.35, 0.65, 1.05} rad, plus
      the 16-cell BCC monocrystal baseline (100% 14-face Kelvin cells) and
      exact operator-bank projector verifications:
        * `operator_bank.seam_pentagonal_prism_cycle_projector_15()`
          (V=10, E=15, F=7 irregular seam polyhedron: P^2 = P, P^dag = P,
          Tr(P) = 6, d_0^T P = 0, exact oriented & Z_2 3-cell Bianchi closure),
        * `operator_bank.tkel_bulk_z2_cycle_projector_24()` (Tr = 13, P^2 = P).
    - Verifies across all 9 bicrystals:
        * Exact Euler characteristic chi = V - E + F - C === 0,
        * Exact space-filling Delaunay & dual Voronoi volume conservation
          (< 1e-14),
        * Exact oriented coboundary nilpotency ||d_1 d_0||_inf = 0 and
          ||d_2 d_1||_inf = 0,
        * Exact 3-torus Betti numbers (b_0, b_1, b_2, b_3) = (1, 3, 3, 1)
          over BOTH R and F_2,
        * > 50% genuine non-Kelvin irregular seam polyhedra (spanning 10-to-21
          faces) with 100% signed & Z_2 2-form plaquette Bianchi syzygy closure
          on every cell and every irregular seam polyhedron.

  SECTION 2 (`section2_hodge_bystander_orthogonality_and_cross_seam_linking`):
    - Verifies exact discrete Hodge decomposition & bystander orthogonality
      (<= 1e-14 over 100 random seam-localized exact + co-exact perturbations
      per bicrystal) under BOTH:
        (a) the exact geometric Voronoi Hodge star (*_1^geom, *_2^geom), and
        (b) a +/-40% seam-idler impedance perturbation (*_1^pert, *_2^pert
            spanning [0.60, 1.40] on seam edges/faces),
      together with exact H^1(T^3) cohomology class invariance under the +/-40%
      seam-idler rescaling.
    - Verifies 3-grid (N_seg in {64, 128, 256}) cross-seam Gauss-Whitehead
      Kalb-Ramond linking integral Lk(Gamma_A, Gamma_B) = 1 across all 3 grain
      angles (clean and seam-corrugated + 8 exterior seam-localized dipoles):
      |Lk - 1| < 1e-8 at N_seg = 256 with 4th-order Richardson convergence
      p >= 3.9 (p ~ 4.00) and R^0 probe-radius scale invariance, contrasted
      against O(1/R^3) far-field decay (log-log slope ~ -3.000) of local
      seam-dipole bystander fields.

Imports ONLY Python stdlib, numpy, scipy, and `from . import operator_bank`.
Not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

from functools import lru_cache
import math
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.linalg import cholesky, eigh, eigvalsh, solve_triangular
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, diags
from scipy.sparse.linalg import eigsh, spsolve
from scipy.spatial import Delaunay

from . import operator_bank


MASTER_SEED = 20260421
BICRYSTAL_CELL_COUNTS: Tuple[int, ...] = (16, 32, 64)
BICRYSTAL_ANGLES_RAD: Tuple[float, ...] = (0.35, 0.65, 1.05)


# =============================================================================
# 1. ROTATED BCC BICRYSTAL SEED GENERATOR ON PERIODIC [0, L)^3
# =============================================================================


def _rot_axis_angle(axis: Sequence[float], theta: float) -> np.ndarray:
    """Rodrigues 3x3 rotation matrix around unit axis by angle theta (rad)."""
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    ux, uy, uz = u
    c = math.cos(theta)
    s = math.sin(theta)
    k = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
        dtype=float,
    )
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(u, u)


def _periodic_min_dist_slab(pts: np.ndarray, box_l: float) -> float:
    """Minimum pairwise distance among points periodic in x, y and open in z."""
    n = len(pts)
    if n < 2:
        return box_l
    diff = pts[:, None, :] - pts[None, :, :]
    diff[:, :, 0] -= box_l * np.round(diff[:, :, 0] / box_l)
    diff[:, :, 1] -= box_l * np.round(diff[:, :, 1] / box_l)
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    np.fill_diagonal(d2, np.inf)
    return float(math.sqrt(float(np.min(d2))))


def _periodic_min_dist_3d(pts: np.ndarray, box_l: float) -> float:
    """Minimum pairwise Euclidean distance on 3-torus [0, L)^3."""
    n = len(pts)
    if n < 2:
        return box_l
    diff = pts[:, None, :] - pts[None, :, :]
    diff -= box_l * np.round(diff / box_l)
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    np.fill_diagonal(d2, np.inf)
    return float(math.sqrt(float(np.min(d2))))


@lru_cache(maxsize=1)
def _raw_bcc_points() -> np.ndarray:
    """Unit-spacing BCC lattice points in [-5, 5]^3."""
    grid = np.arange(-5, 6, dtype=float)
    gx, gy, gz = np.meshgrid(grid, grid, grid, indexing="ij")
    c0 = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    c1 = c0 + 0.5
    return np.vstack([c0, c1])


def _select_rotated_bcc_slab(
    n_target: int,
    box_l: float,
    z_low: float,
    z_high: float,
    rot: np.ndarray,
    z_margin: float = 0.05,
) -> np.ndarray:
    """Deterministically slice exactly n_target rotated BCC sites in [0,L)^2 x [z_low,z_high)."""
    pts_rot = _raw_bcc_points() @ rot.T
    best_pts: np.ndarray | None = None
    best_score = -1.0

    scales = (1.0, 0.99, 1.01, 0.975, 1.025, 0.96, 1.04, 0.94, 1.06, 0.91, 1.09, 0.88, 1.12)
    t_vals = np.linspace(0.03, 0.97, 8)
    z_mid = 0.5 * (z_low + z_high)
    z_min_req = z_low + z_margin
    z_max_req = z_high - z_margin

    for sc in scales:
        scaled = sc * pts_rot
        # Exact bounding pre-filter before the shift sweep (zero missed candidates)
        x_lo, x_hi = -sc, box_l
        y_lo, y_hi = -sc, box_l
        z_lo, z_hi = z_min_req - z_mid - sc, z_max_req - z_mid
        pre_mask = (
            (scaled[:, 0] >= x_lo)
            & (scaled[:, 0] < x_hi)
            & (scaled[:, 1] >= y_lo)
            & (scaled[:, 1] < y_hi)
            & (scaled[:, 2] >= z_lo)
            & (scaled[:, 2] < z_hi)
        )
        sub = scaled[pre_mask]
        if len(sub) < n_target:
            continue

        sx = sub[:, 0]
        sy = sub[:, 1]
        sz = sub[:, 2]

        for tz in t_vals:
            z_sh = sz + tz * sc + z_mid
            z_mask = (z_sh >= z_min_req) & (z_sh < z_max_req)
            if int(np.count_nonzero(z_mask)) < n_target:
                continue
            sx_z = sx[z_mask]
            sy_z = sy[z_mask]
            z_cand = z_sh[z_mask]
            for tx in t_vals:
                x_sh = sx_z + tx * sc
                x_mask = (x_sh >= 0.0) & (x_sh < box_l)
                if int(np.count_nonzero(x_mask)) < n_target:
                    continue
                sy_xz = sy_z[x_mask]
                x_cand = x_sh[x_mask]
                z_cand2 = z_cand[x_mask]
                for ty in t_vals:
                    y_sh = sy_xz + ty * sc
                    y_mask = (y_sh >= 0.0) & (y_sh < box_l)
                    if int(np.count_nonzero(y_mask)) != n_target:
                        continue
                    pts = np.column_stack([x_cand[y_mask], y_sh[y_mask], z_cand2[y_mask]])
                    dmin = _periodic_min_dist_slab(pts, box_l)
                    score = dmin - 0.15 * abs(sc - 1.0)
                    if score > best_score:
                        best_score = score
                        best_pts = pts
        if best_pts is not None and best_score > 0.52:
            break

    if best_pts is None:
        raise RuntimeError(
            f"Failed to find exact {n_target}-site rotated BCC slab in [{z_low}, {z_high})"
        )
    return best_pts


def _generate_bicrystal_seeds(
    n_cells: int,
    theta_grain: float,
    seed: int = MASTER_SEED,
    eps_perturb: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate exact n_cells periodic rotated BCC bicrystal seeds on [0, L)^3."""
    assert n_cells % 2 == 0
    box_l = (n_cells / 2.0) ** (1.0 / 3.0)
    n_half = n_cells // 2

    rot_a = _rot_axis_angle((0.12, -0.08, 1.0), -0.5 * theta_grain)
    rot_b = _rot_axis_angle((0.12, -0.08, 1.0), +0.5 * theta_grain)

    pts_a = _select_rotated_bcc_slab(n_half, box_l, 0.0, 0.5 * box_l, rot_a, z_margin=0.05)
    pts_b_base = _select_rotated_bcc_slab(
        n_half, box_l, 0.5 * box_l, box_l, rot_b, z_margin=0.05
    )

    # Optimize lateral (dx, dy) registration of Grain B to maximize full 3D periodic dmin
    best_b = pts_b_base
    best_dmin = -1.0
    shifts = np.linspace(0.0, box_l, 8, endpoint=False)
    for dx in shifts:
        for dy in shifts:
            cand_b = pts_b_base.copy()
            cand_b[:, 0] = (cand_b[:, 0] + dx) % box_l
            cand_b[:, 1] = (cand_b[:, 1] + dy) % box_l
            dmin = _periodic_min_dist_3d(np.vstack([pts_a, cand_b]), box_l)
            if dmin > best_dmin:
                best_dmin = dmin
                best_b = cand_b

    pts = np.vstack([pts_a, best_b])
    rng = np.random.default_rng(seed + int(round(theta_grain * 1000)) + 17 * n_cells)
    pts = (pts + rng.uniform(-eps_perturb, eps_perturb, size=pts.shape)) % box_l
    grain_id = np.array([0] * n_half + [1] * n_half, dtype=int)
    return pts, grain_id, float(box_l)


def _generate_monocrystal_bcc_seeds(
    n_side: int = 2,
    seed: int = MASTER_SEED,
    eps_perturb: float = 1e-3,
) -> Tuple[np.ndarray, float]:
    """Generate exact periodic BCC monocrystal (N_c = 2 * n_side^3) on [0, L)^3."""
    box_l = float(n_side)
    pts_list = []
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                pts_list.append([ix + 0.25, iy + 0.25, iz + 0.25])
                pts_list.append([ix + 0.75, iy + 0.75, iz + 0.75])
    pts = np.array(pts_list, dtype=float)
    rng = np.random.default_rng(seed)
    pts = (pts + rng.uniform(-eps_perturb, eps_perturb, size=pts.shape)) % box_l
    return pts, box_l


# =============================================================================
# 2. EXACT VECTORIZED PERIODIC 3D DELAUNAY & DUAL VORONOI 3-COMPLEX EXTRACTOR
# =============================================================================


def _canon_simplex(
    verts: Sequence[Tuple[int, Tuple[int, int, int]]],
) -> Tuple[Tuple[Tuple[int, Tuple[int, int, int]], ...], Tuple[int, int, int], int]:
    """Canonicalize an ordered simplex by sorting site IDs and shifting s0 -> (0,0,0)."""
    arr = list(verts)
    swaps = 0
    for i in range(1, len(arr)):
        j = i
        while j > 0 and arr[j][0] < arr[j - 1][0]:
            arr[j], arr[j - 1] = arr[j - 1], arr[j]
            swaps += 1
            j -= 1
    sgn = -1 if (swaps % 2 == 1) else 1
    m0 = arr[0][1]
    canon = tuple(
        (s, (m[0] - m0[0], m[1] - m0[1], m[2] - m0[2]))
        for s, m in arr
    )
    return canon, m0, sgn


def _rank_f2_sparse(mat_csr: csr_matrix) -> int:
    """Exact matrix rank over GF(2) via bit-packed Gaussian elimination on CSR rows."""
    indptr = mat_csr.indptr
    indices = mat_csr.indices
    data = mat_csr.data
    pivots: Dict[int, int] = {}
    for r in range(mat_csr.shape[0]):
        start, end = int(indptr[r]), int(indptr[r + 1])
        val = 0
        for p in range(start, end):
            if int(data[p]) & 1:
                val ^= 1 << int(indices[p])
        while val:
            msb = val.bit_length() - 1
            piv = pivots.get(msb)
            if piv is not None:
                val ^= piv
            else:
                pivots[msb] = val
                break
    return len(pivots)


def _build_periodic_voronoi_complex(
    pts: np.ndarray,
    box_l: float,
    grain_id: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Build exact periodic 3D Delaunay & dual Voronoi 3-complex on [0, L)^3.

    Dual Voronoi cellular complex:
      - V_Vor = N_tet   (0-cells = circumcenters of periodic Delaunay tetrahedra)
      - E_Vor = N_tri   (1-cells = Voronoi edges dual to Delaunay triangles)
      - F_Vor = N_edge  (2-cells = Voronoi faces dual to Delaunay edges)
      - C_Vor = N_vert  (3-cells = Voronoi polyhedra dual to seed sites)

    Exact integer coboundary matrices (positive Euclidean orientation on every
    Delaunay tetrahedron so d0 @ 1 == 0):
      - d0_Vor = bd3_Del  shape (E_Vor, V_Vor)
      - d1_Vor = bd2_Del  shape (F_Vor, E_Vor)
      - d2_Vor = bd1_Del  shape (C_Vor, F_Vor)
    """
    n_sites = len(pts)
    shifts = np.array(
        [(mx, my, mz) for mx in (-1, 0, 1) for my in (-1, 0, 1) for mz in (-1, 0, 1)],
        dtype=int,
    )
    tiled_pts_all = (pts[None, :, :] + shifts[:, None, :] * box_l).reshape(-1, 3)
    tiled_site_all = np.tile(np.arange(n_sites, dtype=int), len(shifts))
    tiled_shift_all = np.repeat(shifts, n_sites, axis=0)

    # Retain every periodic image within a safe Delaunay circumsphere collar of [0, L)^3
    pad = min(box_l, 1.9)
    collar_mask = np.all((tiled_pts_all >= -pad) & (tiled_pts_all <= box_l + pad), axis=1)
    tiled_pts_arr = tiled_pts_all[collar_mask]
    tiled_site = tiled_site_all[collar_mask]
    tiled_shift = tiled_shift_all[collar_mask]

    tri = Delaunay(tiled_pts_arr)
    simplices = tri.simplices

    # Fast vectorized barycenter pre-filter safely retains every simplex that could
    # have a circumcenter inside [0, L)^3
    bary = np.mean(tiled_pts_arr[simplices], axis=1)
    near_mask = np.all((bary >= -0.6 * box_l) & (bary <= 1.6 * box_l), axis=1)
    cand_simplices = simplices[near_mask]

    # Exact vectorized circumcenter and signed volume for all candidate tetrahedra
    c_arr = tiled_pts_arr[cand_simplices]  # (M, 4, 3)
    p0 = c_arr[:, 0, :]
    va = c_arr[:, 1, :] - p0
    vb = c_arr[:, 2, :] - p0
    vc = c_arr[:, 3, :] - p0
    bxc = np.cross(vb, vc)
    det = np.einsum("ij,ij->i", va, bxc)
    nondeg = np.abs(det) >= 1e-12

    cand_simplices = cand_simplices[nondeg]
    p0 = p0[nondeg]
    va = va[nondeg]
    vb = vb[nondeg]
    vc = vc[nondeg]
    bxc = bxc[nondeg]
    det = det[nondeg]

    cxa = np.cross(vc, va)
    axb = np.cross(va, vb)
    a2 = np.einsum("ij,ij->i", va, va)[:, None]
    b2 = np.einsum("ij,ij->i", vb, vb)[:, None]
    c2 = np.einsum("ij,ij->i", vc, vc)[:, None]
    cc_all = p0 + (a2 * bxc + b2 * cxa + c2 * axb) / (2.0 * det[:, None])
    in_box = np.all((cc_all >= 0.0) & (cc_all < box_l), axis=1)

    in_simplices = cand_simplices[in_box]
    in_cc = cc_all[in_box]
    in_svol = det[in_box] / 6.0

    canon_tets: Dict[Tuple[Tuple[int, Tuple[int, int, int]], ...], Dict[str, Any]] = {}
    for row_idx in range(len(in_simplices)):
        simplex = in_simplices[row_idx]
        verts = [
            (
                int(tiled_site[idx]),
                (
                    int(tiled_shift[idx, 0]),
                    int(tiled_shift[idx, 1]),
                    int(tiled_shift[idx, 2]),
                ),
            )
            for idx in simplex
        ]
        site_ids = (verts[0][0], verts[1][0], verts[2][0], verts[3][0])
        assert len(set(site_ids)) == 4, (
            f"Degenerate periodic simplex sharing site IDs: {site_ids}"
        )
        canon_t, m0, perm_sgn = _canon_simplex(verts)
        if canon_t in canon_tets:
            continue
        svol_canon = perm_sgn * float(in_svol[row_idx])
        cc_canon = in_cc[row_idx] - np.array(m0, dtype=float) * box_l
        orient_sgn = 1 if svol_canon > 0.0 else -1
        canon_tets[canon_t] = {
            "cc": cc_canon,
            "vol": abs(svol_canon),
            "orient": orient_sgn,
        }

    tets_list = sorted(canon_tets.keys())
    n_tet = len(tets_list)

    # Exact space-filling Delaunay volume = L^3
    total_del_vol = sum(canon_tets[t]["vol"] for t in tets_list)
    del_vol_rel_err = abs(total_del_vol - box_l**3) / (box_l**3)
    assert del_vol_rel_err < 1e-14, f"Delaunay volume mismatch: rel_err={del_vol_rel_err:.3e}"

    # Collect canonical triangles, edges and build sparse integer coboundary matrices
    tris_set = set()
    edges_set = set()
    for t in tets_list:
        for j in range(4):
            sub = tuple(t[k] for k in range(4) if k != j)
            c_tri, _, _ = _canon_simplex(sub)
            tris_set.add(c_tri)
        for a in range(4):
            for b in range(a + 1, 4):
                c_edge, _, _ = _canon_simplex((t[a], t[b]))
                edges_set.add(c_edge)

    tris_list = sorted(tris_set)
    edges_list = sorted(edges_set)
    tri_idx = {tr: i for i, tr in enumerate(tris_list)}
    edge_idx = {ed: i for i, ed in enumerate(edges_list)}

    n_tri = len(tris_list)
    n_edge = len(edges_list)
    n_vert = n_sites

    # Sparse coboundary d0 = bd3_Del: (n_tri, n_tet)
    d0_rows: List[int] = []
    d0_cols: List[int] = []
    d0_vals: List[int] = []
    tri_incident_cc: List[List[np.ndarray]] = [[] for _ in range(n_tri)]
    edge_incident_cc: List[List[np.ndarray]] = [[] for _ in range(n_edge)]

    for ti, t in enumerate(tets_list):
        orient = canon_tets[t]["orient"]
        cc_canon = canon_tets[t]["cc"]
        for j in range(4):
            sub = tuple(t[k] for k in range(4) if k != j)
            c_tri, shift_m, _ = _canon_simplex(sub)
            fi = tri_idx[c_tri]
            sgn = orient * (1 if (j % 2 == 0) else -1)
            d0_rows.append(fi)
            d0_cols.append(ti)
            d0_vals.append(sgn)
            tri_incident_cc[fi].append(cc_canon - np.array(shift_m, dtype=float) * box_l)
        for a in range(4):
            for b in range(a + 1, 4):
                c_edge, shift_m, _ = _canon_simplex((t[a], t[b]))
                ei = edge_idx[c_edge]
                edge_incident_cc[ei].append(cc_canon - np.array(shift_m, dtype=float) * box_l)

    d0_sp = coo_matrix((d0_vals, (d0_rows, d0_cols)), shape=(n_tri, n_tet), dtype=np.int32).tocsr()
    d0_sp.sum_duplicates()

    # Sparse coboundary d1 = bd2_Del: (n_edge, n_tri)
    d1_rows: List[int] = []
    d1_cols: List[int] = []
    d1_vals: List[int] = []
    for fi, tr in enumerate(tris_list):
        for j in range(3):
            sub = tuple(tr[k] for k in range(3) if k != j)
            c_edge, _, _ = _canon_simplex(sub)
            ei = edge_idx[c_edge]
            sgn = 1 if (j % 2 == 0) else -1
            d1_rows.append(ei)
            d1_cols.append(fi)
            d1_vals.append(sgn)
    d1_sp = coo_matrix((d1_vals, (d1_rows, d1_cols)), shape=(n_edge, n_tri), dtype=np.int32).tocsr()
    d1_sp.sum_duplicates()

    # Sparse coboundary d2 = bd1_Del: (n_vert, n_edge)
    d2_rows: List[int] = []
    d2_cols: List[int] = []
    d2_vals: List[int] = []
    for ei, ed in enumerate(edges_list):
        s0 = ed[0][0]
        s1 = ed[1][0]
        d2_rows.append(s1)
        d2_cols.append(ei)
        d2_vals.append(1)
        d2_rows.append(s0)
        d2_cols.append(ei)
        d2_vals.append(-1)
    d2_sp = coo_matrix((d2_vals, (d2_rows, d2_cols)), shape=(n_vert, n_edge), dtype=np.int32).tocsr()
    d2_sp.sum_duplicates()

    # Manifoldness check: every Delaunay triangle shared by exactly 2 tets (+1 and -1)
    d0_abs = abs(d0_sp)
    assert np.all(np.asarray(d0_abs.sum(axis=1)).ravel() == 2), "Non-manifold triangle detected!"
    assert np.all(np.asarray(d0_sp.sum(axis=1)).ravel() == 0), "Orientation mismatch on triangle!"

    # Exact integer coboundary nilpotency checks
    prod_10 = d1_sp @ d0_sp
    prod_10.eliminate_zeros()
    prod_21 = d2_sp @ d1_sp
    prod_21.eliminate_zeros()
    nil_10 = int(np.max(np.abs(prod_10.data))) if prod_10.nnz > 0 else 0
    nil_21 = int(np.max(np.abs(prod_21.data))) if prod_21.nnz > 0 else 0
    assert nil_10 == 0 and nil_21 == 0

    # Exact geometric Hodge stars *_1 (on Voronoi edges) and *_2 (on Voronoi faces)
    star1_geom = np.zeros(n_tri, dtype=float)
    ortho_err_max = 0.0
    for fi, tr in enumerate(tris_list):
        tp0 = pts[tr[0][0]] + np.array(tr[0][1], dtype=float) * box_l
        tp1 = pts[tr[1][0]] + np.array(tr[1][1], dtype=float) * box_l
        tp2 = pts[tr[2][0]] + np.array(tr[2][1], dtype=float) * box_l
        n_vec = np.cross(tp1 - tp0, tp2 - tp0)
        area_del = 0.5 * float(np.linalg.norm(n_vec))
        cc_pair = tri_incident_cc[fi]
        assert len(cc_pair) == 2
        vor_edge_vec = cc_pair[1] - cc_pair[0]
        len_vor = float(np.linalg.norm(vor_edge_vec))
        assert len_vor > 1e-12 and area_del > 1e-12
        cos_ang = abs(
            float(np.dot(vor_edge_vec, tp1 - tp0)) / (len_vor * float(np.linalg.norm(tp1 - tp0)))
        )
        if cos_ang > ortho_err_max:
            ortho_err_max = cos_ang
        star1_geom[fi] = area_del / len_vor

    star2_geom = np.zeros(n_edge, dtype=float)
    vor_vol_sum = 0.0
    for ei, ed in enumerate(edges_list):
        ep0 = pts[ed[0][0]] + np.array(ed[0][1], dtype=float) * box_l
        ep1 = pts[ed[1][0]] + np.array(ed[1][1], dtype=float) * box_l
        e_vec = ep1 - ep0
        len_del = float(np.linalg.norm(e_vec))
        n_hat = e_vec / len_del
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(n_hat, ref)
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(n_hat, u1)

        poly_pts = np.asarray(edge_incident_cc[ei], dtype=float)
        rel = poly_pts - np.mean(poly_pts, axis=0)
        x2 = rel @ u1
        y2 = rel @ u2
        order = np.argsort(np.arctan2(y2, x2))
        x2 = x2[order]
        y2 = y2[order]
        area_vor = 0.5 * abs(float(np.dot(x2, np.roll(y2, -1)) - np.dot(y2, np.roll(x2, -1))))
        assert area_vor > 1e-12
        star2_geom[ei] = len_del / area_vor
        vor_vol_sum += (1.0 / 3.0) * len_del * area_vor

    vor_vol_rel_err = abs(vor_vol_sum - box_l**3) / (box_l**3)
    assert vor_vol_rel_err < 1e-14, f"Voronoi volume mismatch: rel_err={vor_vol_rel_err:.3e}"

    # Exact ranks over R:
    # - r0 via SPD Cholesky of gauge-fixed lap0[1:, 1:] (exact when b0=1, also yields
    #   backward-stable orthonormal basis Q of im(d0) for P_cycle = I - Q Q^T)
    # - r1, r2 via symmetric PSD Gram eigenspectra
    d0_f = d0_sp.astype(float)
    d1_f = d1_sp.astype(float)
    d2_f = d2_sp.astype(float)

    lap0 = (d0_f.T @ d0_f).toarray()
    # Confirm d0 @ 1 == 0 and check connectedness via Cholesky on lap0[1:, 1:]
    assert float(np.max(np.abs(d0_f @ np.ones(n_tet, dtype=float)))) == 0.0
    l_chol = cholesky(lap0[1:, 1:], lower=True)
    r0 = int(n_tet - 1)
    q_im = solve_triangular(l_chol, d0_f[:, 1:].toarray().T, lower=True).T
    qtq = q_im.T @ q_im
    tr_p_cycle = float(n_tri - np.trace(qtq))
    idem_err_p_cycle = float(np.max(np.abs(qtq - np.eye(qtq.shape[0]))))

    gram1 = (d1_f @ d1_f.T).toarray()
    w1 = eigvalsh(gram1)
    tol1 = max(gram1.shape) * np.finfo(float).eps * float(w1[-1]) * 100.0
    r1 = int(np.count_nonzero(w1 > tol1))

    gram2 = (d2_f @ d2_f.T).toarray()
    w2 = eigvalsh(gram2)
    tol2 = max(gram2.shape) * np.finfo(float).eps * float(w2[-1]) * 100.0
    r2 = int(np.count_nonzero(w2 > tol2))

    b0 = n_tet - r0
    b1 = (n_tri - r1) - r0
    b2 = (n_edge - r2) - r1
    b3 = n_vert - r2

    # Exact ranks over GF(2)
    r0_f2 = _rank_f2_sparse(d0_sp)
    r1_f2 = _rank_f2_sparse(d1_sp)
    r2_f2 = _rank_f2_sparse(d2_sp)
    betti_f2 = (
        int(n_tet - r0_f2),
        int((n_tri - r1_f2) - r0_f2),
        int((n_edge - r2_f2) - r1_f2),
        int(n_vert - r2_f2),
    )

    # Voronoi cell face counts & Z_2 2-form plaquette Bianchi syzygy closure
    bd3_vor = d2_sp.T.tocsr()  # shape (F_Vor, C_Vor)
    bd2_vor = d1_sp.T.tocsr()  # shape (E_Vor, F_Vor)
    bd1_vor = d0_sp.T.tocsr()  # shape (V_Vor, E_Vor)
    face_counts = np.asarray(abs(bd3_vor).sum(axis=0)).ravel().astype(int)
    face_hist: Dict[int, int] = {}
    for fc in face_counts:
        face_hist[int(fc)] = face_hist.get(int(fc), 0) + 1

    irregular_cells = np.flatnonzero(face_counts != 14)

    syzygy_int = bd2_vor @ bd3_vor
    syzygy_int.eliminate_zeros()
    signed_syzygy_max = int(np.max(np.abs(syzygy_int.data))) if syzygy_int.nnz > 0 else 0

    edge_inc_per_cell = abs(bd2_vor) @ abs(bd3_vor)
    edge_inc_per_cell.eliminate_zeros()
    valid_edge_inc = bool(np.all(edge_inc_per_cell.data == 2))
    z2_vals = edge_inc_per_cell.data % 2
    z2_syzygy_max = int(np.max(z2_vals)) if len(z2_vals) > 0 else 0

    # Per-cell Z_2 closure count
    z2_mat = edge_inc_per_cell.copy()
    z2_mat.data = z2_mat.data % 2
    z2_mat.eliminate_zeros()
    col_nnz = np.diff(z2_mat.tocsc().indptr)
    n_cells_z2_closed = int(np.count_nonzero(col_nnz == 0))
    n_irreg_z2_closed = (
        int(np.count_nonzero(col_nnz[irregular_cells] == 0))
        if len(irregular_cells) > 0
        else 0
    )

    # Identify seam faces, seam edges, and seam vertices for Section 2
    seam_face_mask = np.zeros(n_edge, dtype=bool)
    if grain_id is not None:
        for ei, ed in enumerate(edges_list):
            if grain_id[ed[0][0]] != grain_id[ed[1][0]]:
                seam_face_mask[ei] = True
    if len(irregular_cells) > 0:
        irreg_face_sum = np.asarray(abs(bd3_vor[:, irregular_cells]).sum(axis=1)).ravel()
        seam_face_mask = seam_face_mask | (irreg_face_sum > 0)

    seam_edge_sum = np.asarray(abs(bd2_vor[:, seam_face_mask]).sum(axis=1)).ravel()
    seam_edge_mask = seam_edge_sum > 0
    seam_vert_sum = np.asarray(abs(bd1_vor[:, seam_edge_mask]).sum(axis=1)).ravel()
    seam_vert_mask = seam_vert_sum > 0

    return {
        "V": int(n_tet),
        "E": int(n_tri),
        "F": int(n_edge),
        "C": int(n_vert),
        "chi": int(n_tet - n_tri + n_edge - n_vert),
        "del_vol_rel_err": float(del_vol_rel_err),
        "vor_vol_rel_err": float(vor_vol_rel_err),
        "vor_del_ortho_err": float(ortho_err_max),
        "nil_d1_d0": int(nil_10),
        "nil_d2_d1": int(nil_21),
        "betti_R": (int(b0), int(b1), int(b2), int(b3)),
        "betti_F2": betti_f2,
        "ranks_R": (int(r0), int(r1), int(r2)),
        "face_hist": {int(k): int(v) for k, v in sorted(face_hist.items())},
        "n_irregular_cells": int(len(irregular_cells)),
        "irregular_frac": float(len(irregular_cells) / n_vert),
        "z2_syzygy_max_abs": int(z2_syzygy_max),
        "signed_syzygy_max_abs": int(signed_syzygy_max),
        "edge_inc_0_or_2": valid_edge_inc,
        "n_cells_z2_closed": n_cells_z2_closed,
        "n_irreg_z2_closed": n_irreg_z2_closed,
        "tr_p_cycle": tr_p_cycle,
        "expected_tr_p_cycle": int(n_tri - n_tet + 1),
        "p_cycle_idem_err": idem_err_p_cycle,
        # Sparse operators & masks for Section 2 (not exported directly in JSON)
        "d0_f": d0_f,
        "d1_f": d1_f,
        "d2_f": d2_f,
        "star1_geom": star1_geom,
        "star2_geom": star2_geom,
        "seam_face_mask": seam_face_mask,
        "seam_edge_mask": seam_edge_mask,
        "seam_vert_mask": seam_vert_mask,
        "box_l": float(box_l),
    }


@lru_cache(maxsize=None)
def _cached_bicrystal_complex(n_cells: int, theta_grain: float) -> Dict[str, Any]:
    """Build and cache a periodic rotated BCC bicrystal complex across Sections 1 & 2."""
    pts, gid, box_l = _generate_bicrystal_seeds(n_cells, theta_grain)
    return _build_periodic_voronoi_complex(pts, box_l, grain_id=gid)


# =============================================================================
# 3. CANONICAL IRREGULAR SEAM POLYHEDRON OPERATOR VERIFICATION (P_15 & P_24)
# =============================================================================


def _verify_seam_pentagonal_prism_operator() -> Dict[str, Any]:
    """Verify `operator_bank.seam_pentagonal_prism_cycle_projector_15()` and 3-cell Bianchi."""
    p15 = operator_bank.seam_pentagonal_prism_cycle_projector_15()
    assert p15.shape == (15, 15)

    herm_err = float(np.max(np.abs(p15 - p15.conj().T)))
    idem_err = float(np.max(np.abs(p15 @ p15 - p15)))
    tr_p15 = float(np.real(np.trace(p15)))
    tr_err = abs(tr_p15 - 6.0)

    # Exact V=10, E=15, F=7 pentagonal-prism cellular complex matching operator_bank ordering
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),  # bottom pentagon (0..4)
        (5, 6), (6, 7), (7, 8), (8, 9), (9, 5),  # top pentagon (5..9)
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),  # vertical seam edges (10..14)
    )
    d0 = np.zeros((15, 10), dtype=float)
    for e_idx, (u, v) in enumerate(edges):
        d0[e_idx, u] = -1.0
        d0[e_idx, v] = 1.0

    # Outward-oriented face boundary matrix bd2_prism: shape (15, 7)
    bd2 = np.zeros((15, 7), dtype=int)
    # Face 0: bottom pentagon (outward normal -z)
    for k in range(5):
        bd2[k, 0] = -1
    # Face 1: top pentagon (outward normal +z)
    for k in range(5):
        bd2[5 + k, 1] = 1
    # Faces 2..6: 5 rectangular side faces (outward normal radial)
    for k in range(5):
        kn = (k + 1) % 5
        f_idx = 2 + k
        bd2[k, f_idx] = 1
        bd2[10 + kn, f_idx] = 1
        bd2[5 + k, f_idx] = -1
        bd2[10 + k, f_idx] = -1

    bd3 = np.ones((7, 1), dtype=int)
    nil_d0t_bd2 = int(np.max(np.abs(d0.astype(int).T @ bd2)))
    oriented_bianchi_max = int(np.max(np.abs(bd2 @ bd3)))
    edge_inc = np.abs(bd2) @ np.abs(bd3)
    z2_bianchi_max = int(np.max(edge_inc % 2))
    every_edge_inc_2 = bool(np.all(edge_inc == 2))

    d0t_p_err = float(np.max(np.abs(d0.T @ p15)))
    face_in_cycle_err = float(np.max(np.abs((np.eye(15) - p15) @ bd2.astype(float))))
    bd2_rank = int(np.linalg.matrix_rank(bd2.astype(float)))
    chi_s2 = 10 - 15 + 7

    assert herm_err < 1e-14
    assert idem_err < 1e-14
    assert tr_err < 1e-14
    assert d0t_p_err < 1e-14
    assert face_in_cycle_err < 1e-14
    assert nil_d0t_bd2 == 0
    assert oriented_bianchi_max == 0
    assert z2_bianchi_max == 0
    assert every_edge_inc_2
    assert bd2_rank == 6
    assert chi_s2 == 2

    return {
        "operator_name": "seam_pentagonal_prism_cycle_projector_15",
        "VEFC_shell": [10, 15, 7, 1],
        "chi_S2": chi_s2,
        "trace": tr_p15,
        "trace_err": float(tr_err),
        "herm_err": herm_err,
        "idem_err": idem_err,
        "d0T_P_err": d0t_p_err,
        "face_cycles_in_imP_err": face_in_cycle_err,
        "face_cycle_rank": bd2_rank,
        "nil_d0T_bd2_max": nil_d0t_bd2,
        "oriented_3cell_bianchi_max": oriented_bianchi_max,
        "z2_3cell_bianchi_max": z2_bianchi_max,
        "every_edge_shared_by_2_faces": every_edge_inc_2,
    }


# =============================================================================
# 4. SECTION 1: PERIODIC ROTATED BICRYSTAL VORONOI & BIANCHI CLOSURE
# =============================================================================


def section1_periodic_rotated_bicrystal_voronoi_bianchi() -> Dict[str, Any]:
    """Build and verify 9 periodic rotated BCC Voronoi bicrystals + seam prism operator."""
    t0 = time.perf_counter()

    # Operator-bank checks: irregular pentagonal-prism seam projector (Tr=6) & Kelvin bulk (Tr=13)
    seam_prism_check = _verify_seam_pentagonal_prism_operator()
    p_tkel = operator_bank.tkel_bulk_z2_cycle_projector_24()
    tkel_tr = float(np.real(np.trace(p_tkel)))
    tkel_idem_err = float(np.max(np.abs(p_tkel @ p_tkel - p_tkel)))
    assert abs(tkel_tr - 13.0) < 1e-14 and tkel_idem_err < 1e-14

    # Monocrystal BCC baseline (N_c = 16, 100% 14-face Kelvin cells)
    mono_pts, mono_l = _generate_monocrystal_bcc_seeds(n_side=2)
    mono_cplx = _build_periodic_voronoi_complex(mono_pts, mono_l, grain_id=None)
    assert mono_cplx["chi"] == 0
    assert mono_cplx["betti_R"] == (1, 3, 3, 1)
    assert mono_cplx["betti_F2"] == (1, 3, 3, 1)
    assert mono_cplx["n_irregular_cells"] == 0

    configs: List[Dict[str, Any]] = []
    worst_del_vol_err = 0.0
    worst_vor_vol_err = 0.0
    worst_ortho_err = 0.0
    worst_p_cycle_idem_err = 0.0
    min_irreg_frac = 1.0
    max_irreg_frac = 0.0
    global_min_faces = 10**9
    global_max_faces = 0
    total_irreg_cells = 0
    total_irreg_z2_closed = 0

    for nc in BICRYSTAL_CELL_COUNTS:
        for theta in BICRYSTAL_ANGLES_RAD:
            cplx = _cached_bicrystal_complex(nc, theta)

            assert cplx["chi"] == 0
            assert cplx["del_vol_rel_err"] < 1e-14
            assert cplx["vor_vol_rel_err"] < 1e-14
            assert cplx["nil_d1_d0"] == 0 and cplx["nil_d2_d1"] == 0
            assert cplx["betti_R"] == (1, 3, 3, 1)
            assert cplx["betti_F2"] == (1, 3, 3, 1)
            assert cplx["irregular_frac"] > 0.50
            assert cplx["z2_syzygy_max_abs"] == 0
            assert cplx["signed_syzygy_max_abs"] == 0
            assert cplx["edge_inc_0_or_2"]
            assert cplx["n_cells_z2_closed"] == cplx["C"]
            assert cplx["n_irreg_z2_closed"] == cplx["n_irregular_cells"]
            assert abs(cplx["tr_p_cycle"] - cplx["expected_tr_p_cycle"]) < 1e-10
            assert cplx["p_cycle_idem_err"] < 1e-12

            worst_del_vol_err = max(worst_del_vol_err, cplx["del_vol_rel_err"])
            worst_vor_vol_err = max(worst_vor_vol_err, cplx["vor_vol_rel_err"])
            worst_ortho_err = max(worst_ortho_err, cplx["vor_del_ortho_err"])
            worst_p_cycle_idem_err = max(worst_p_cycle_idem_err, cplx["p_cycle_idem_err"])
            min_irreg_frac = min(min_irreg_frac, cplx["irregular_frac"])
            max_irreg_frac = max(max_irreg_frac, cplx["irregular_frac"])
            f_min = min(cplx["face_hist"].keys())
            f_max = max(cplx["face_hist"].keys())
            global_min_faces = min(global_min_faces, f_min)
            global_max_faces = max(global_max_faces, f_max)
            total_irreg_cells += cplx["n_irregular_cells"]
            total_irreg_z2_closed += cplx["n_irreg_z2_closed"]

            configs.append(
                {
                    "N_c": int(nc),
                    "theta_rad": float(theta),
                    "VEFC": [cplx["V"], cplx["E"], cplx["F"], cplx["C"]],
                    "chi": int(cplx["chi"]),
                    "del_vol_rel_err": float(cplx["del_vol_rel_err"]),
                    "vor_vol_rel_err": float(cplx["vor_vol_rel_err"]),
                    "nil_d1_d0": int(cplx["nil_d1_d0"]),
                    "nil_d2_d1": int(cplx["nil_d2_d1"]),
                    "betti_R": list(cplx["betti_R"]),
                    "betti_F2": list(cplx["betti_F2"]),
                    "n_irregular_cells": int(cplx["n_irregular_cells"]),
                    "irregular_frac": round(cplx["irregular_frac"], 6),
                    "face_count_range": [int(f_min), int(f_max)],
                    "face_hist": {str(k): int(v) for k, v in cplx["face_hist"].items()},
                    "all_cells_z2_closed": f"{cplx['n_cells_z2_closed']}/{cplx['C']}",
                    "irreg_cells_z2_closed": (
                        f"{cplx['n_irreg_z2_closed']}/{cplx['n_irregular_cells']}"
                    ),
                    "tr_p_cycle": round(cplx["tr_p_cycle"], 6),
                    "expected_tr_p_cycle": int(cplx["expected_tr_p_cycle"]),
                    "p_cycle_idem_err": float(cplx["p_cycle_idem_err"]),
                }
            )

    assert len(configs) == 9
    assert global_min_faces <= 10 and global_max_faces >= 19
    assert total_irreg_cells == total_irreg_z2_closed and total_irreg_cells > 0

    elapsed = time.perf_counter() - t0
    return {
        "n_bicrystal_configs": len(configs),
        "cell_counts": list(BICRYSTAL_CELL_COUNTS),
        "misorientation_angles_rad": list(BICRYSTAL_ANGLES_RAD),
        "all_chi_zero": True,
        "all_nilpotency_exact_zero": True,
        "all_betti_1331_R_and_F2": True,
        "all_irreg_frac_gt_half": bool(min_irreg_frac > 0.50),
        "irregular_cell_frac_range": [round(min_irreg_frac, 6), round(max_irreg_frac, 6)],
        "global_face_count_range": [int(global_min_faces), int(global_max_faces)],
        "total_irregular_cells_z2_closed": f"{total_irreg_z2_closed}/{total_irreg_cells}",
        "worst_del_vol_rel_err": float(worst_del_vol_err),
        "worst_vor_vol_rel_err": float(worst_vor_vol_err),
        "worst_vor_del_ortho_err": float(worst_ortho_err),
        "worst_p_cycle_idem_err": float(worst_p_cycle_idem_err),
        "seam_pentagonal_prism_operator_check": seam_prism_check,
        "monocrystal_and_tkel_baseline": {
            "tkel_bulk_z2_cycle_projector_24_trace": tkel_tr,
            "tkel_idem_err": float(tkel_idem_err),
            "bcc_mono_16_VEFC": [
                mono_cplx["V"],
                mono_cplx["E"],
                mono_cplx["F"],
                mono_cplx["C"],
            ],
            "bcc_mono_16_face_hist": {
                str(k): int(v) for k, v in mono_cplx["face_hist"].items()
            },
            "bcc_mono_16_betti_R": list(mono_cplx["betti_R"]),
            "bcc_mono_16_tr_p_cycle": round(mono_cplx["tr_p_cycle"], 6),
        },
        "configs": configs,
        "passed_all_assertions": True,
        "runtime_sec": round(elapsed, 4),
    }


# =============================================================================
# 5. SECTION 2A: HODGE BYSTANDER ORTHOGONALITY & +/-40% SEAM-IDLER PROTECTION
# =============================================================================


def _compute_harmonic_1forms_and_orthogonality(
    cplx: Dict[str, Any],
    star1: np.ndarray,
    star2: np.ndarray,
    n_trials: int = 100,
    seed: int = MASTER_SEED,
) -> Dict[str, Any]:
    """Compute exact *_1-harmonic 1-form basis and test 100 seam-localized perturbations."""
    d0_f: csr_matrix = cplx["d0_f"]
    d1_f: csr_matrix = cplx["d1_f"]
    s1_sqrt = np.sqrt(star1)
    s1_inv_sqrt = 1.0 / s1_sqrt
    s2_sqrt = np.sqrt(star2)

    # Sparse symmetrized Hodge 1-Laplacian L1_tilde = d0_t d0_t^T + d1_t^T d1_t
    d0_t = diags(s1_sqrt) @ d0_f
    d1_t = diags(s2_sqrt) @ d1_f @ diags(s1_inv_sqrt)
    l1_sp = (d0_t @ d0_t.T + d1_t.T @ d1_t).tocsc()
    n_edges = l1_sp.shape[0]
    k_eigs = min(6, n_edges - 1)
    if n_edges > 250:
        l1_sym = 0.5 * (l1_sp + l1_sp.T)
        v0_init = np.random.default_rng(seed + 101).standard_normal(n_edges)
        evals, evecs = eigsh(l1_sym.tocsc(), k=k_eigs, sigma=-1e-2, which="LM", v0=v0_init)
        order = np.argsort(evals)
        evals = evals[order]
        evecs = evecs[:, order]
    else:
        l1_dense = l1_sp.toarray()
        l1_dense = 0.5 * (l1_dense + l1_dense.T)
        evals, evecs = eigh(l1_dense, subset_by_index=[0, k_eigs - 1])
    h_basis = s1_inv_sqrt[:, None] * evecs[:, :3]  # shape (E_Vor, 3)

    # Verify *_1-orthonormality, curl-free, and *_1-coclosedness
    s1_h = star1[:, None] * h_basis
    gram = h_basis.T @ s1_h
    gram_err = float(np.max(np.abs(gram - np.eye(3))))
    curl_err = float(np.max(np.abs(d1_f @ h_basis)))
    cocurl_err = float(np.max(np.abs(d0_f.T @ s1_h)))

    # Vectorized 100 random seam-localized exact (d0 alpha) + co-exact (*_1^-1 d1^T *_2 beta) trials
    rng = np.random.default_rng(seed)
    seam_v = np.flatnonzero(cplx["seam_vert_mask"])
    seam_f = np.flatnonzero(cplx["seam_face_mask"])
    n_v = cplx["V"]
    n_f = cplx["F"]

    alpha_mat = np.zeros((n_v, n_trials), dtype=float)
    alpha_mat[seam_v, :] = rng.standard_normal((len(seam_v), n_trials))
    beta_mat = np.zeros((n_f, n_trials), dtype=float)
    beta_mat[seam_f, :] = rng.standard_normal((len(seam_f), n_trials))

    w_exact = d0_f @ alpha_mat
    w_coexact = (1.0 / star1)[:, None] * (d1_f.T @ (star2[:, None] * beta_mat))
    w_tot = w_exact + w_coexact

    n_ex = np.sqrt(np.sum(w_exact * (star1[:, None] * w_exact), axis=0))
    n_co = np.sqrt(np.sum(w_coexact * (star1[:, None] * w_coexact), axis=0))
    n_tot = np.sqrt(np.sum(w_tot * (star1[:, None] * w_tot), axis=0))

    inn_ex = np.max(np.abs(s1_h.T @ w_exact), axis=0) / np.where(n_ex > 0, n_ex, 1.0)
    inn_co = np.max(np.abs(s1_h.T @ w_coexact), axis=0) / np.where(n_co > 0, n_co, 1.0)
    inn_tot = np.max(np.abs(s1_h.T @ w_tot), axis=0) / np.where(n_tot > 0, n_tot, 1.0)

    return {
        "harmonic_dim": int(np.count_nonzero(evals < 1e-10)),
        "lambda_0_to_2_max": float(np.max(np.abs(evals[:3]))),
        "spectral_gap_lambda3": float(evals[3]),
        "gram_err": gram_err,
        "curl_err": curl_err,
        "cocurl_err": cocurl_err,
        "max_exact_inner": float(np.max(inn_ex[n_ex > 0])),
        "max_coexact_inner": float(np.max(inn_co[n_co > 0])),
        "max_total_bystander_inner": float(np.max(inn_tot[n_tot > 0])),
        "h_basis": h_basis,
    }


def _check_cohomology_class_invariance(
    cplx: Dict[str, Any],
    h_geom: np.ndarray,
    h_idler: np.ndarray,
) -> Dict[str, float]:
    """Verify h_idler spans the exact same H^1(T^3) cohomology classes as h_geom.

    Uses exact *_1^geom-orthogonality of H^1_harm and im(d_0) to project
    C = h_geom^T *_1^geom h_idler, then solves the gauge-fixed sparse SPD
    graph-Laplacian system for phi such that h_idler = h_geom @ C + d_0 @ phi.
    """
    d0_f: csr_matrix = cplx["d0_f"]
    d1_f: csr_matrix = cplx["d1_f"]
    s1 = cplx["star1_geom"]

    c_mat = h_geom.T @ (s1[:, None] * h_idler)  # (3, 3)
    det_c = float(np.linalg.det(c_mat))
    diff_exact = h_idler - h_geom @ c_mat
    curl_diff = float(np.max(np.abs(d1_f @ diff_exact)))

    # Gauge-fix phi[0] = 0 and solve sparse SPD (d0_sub^T *_1 d0_sub) phi_sub = d0_sub^T *_1 diff
    d0_sub = d0_f[:, 1:].tocsc()
    lhs = (d0_sub.T @ diags(s1) @ d0_sub).tocsc()
    rhs = d0_sub.T @ (s1[:, None] * diff_exact)
    phi_sub = spsolve(lhs, rhs)
    if phi_sub.ndim == 1:
        phi_sub = phi_sub[:, None]
    recon_exact = d0_sub @ phi_sub
    recon_err = float(np.max(np.abs(diff_exact - recon_exact)))

    return {
        "exact_decomp_residual": recon_err,
        "cohomology_transition_det": det_c,
        "curl_of_exact_shift": curl_diff,
    }


# =============================================================================
# 6. SECTION 2B: CROSS-SEAM GAUSS-WHITEHEAD LINKING & SEAM-DIPOLE O(1/R^3) DECAY
# =============================================================================


def _cross_seam_linked_loops(
    n_seg: int,
    theta_grain: float,
    box_l: float,
    corrugation_amp: float = 0.05,
    probe_radius_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate closed linked loops Gamma_A (vortex) & Gamma_B (probe) straddling z = L/2."""
    c0 = np.array([0.5 * box_l, 0.5 * box_l, 0.5 * box_l], dtype=float)
    e1 = np.array([math.cos(theta_grain), math.sin(theta_grain), 0.0], dtype=float)
    e2 = np.array([-math.sin(theta_grain), math.cos(theta_grain), 0.0], dtype=float)
    e3 = np.array([0.0, 0.0, 1.0], dtype=float)

    r_a = 0.65
    r_b = 0.36 * probe_radius_scale
    z_wobble = 0.14

    s = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    z_rel_a = r_a * np.sin(s)
    seam_env = np.exp(-0.5 * (z_rel_a / 0.22) ** 2)
    pts_a = (
        c0[None, :]
        + (r_a * np.cos(s))[:, None] * e1[None, :]
        + z_rel_a[:, None] * e3[None, :]
        + (corrugation_amp * seam_env * np.sin(2.0 * s + theta_grain))[:, None] * e2[None, :]
    )

    t = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    pts_b = (
        (c0 + r_a * e1)[None, :]
        + (r_b * np.cos(t))[:, None] * e1[None, :]
        + (r_b * np.sin(t))[:, None] * e2[None, :]
        + (z_wobble * np.sin(2.0 * t + 0.5 * theta_grain))[:, None] * e3[None, :]
    )
    return pts_a, pts_b


def _dipole_b_field(
    eval_pts: np.ndarray,
    dip_pos: np.ndarray,
    dip_mom: np.ndarray,
) -> np.ndarray:
    """Exact magnetic/KR dipole bystander field B_dip(x) = sum_j [3(m.rhat)rhat - m]/(4 pi r^3)."""
    diff = eval_pts[:, None, :] - dip_pos[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", diff, diff)
    r = np.sqrt(r2)
    r3 = r2 * r
    r5 = r3 * r2
    mdotr = np.einsum("ijk,jk->ij", diff, dip_mom)
    term = (3.0 * mdotr[:, :, None] * diff) / r5[:, :, None] - dip_mom[None, :, :] / r3[:, :, None]
    return np.sum(term, axis=1) / (4.0 * math.pi)


def _gauss_whitehead_linking_gl2(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    dip_pos: np.ndarray | None = None,
    dip_mom: np.ndarray | None = None,
) -> Tuple[float, float]:
    """4th-order 2-point Gauss-Legendre polygonal Gauss-Whitehead linking + optional dipoles."""
    a_next = np.roll(pts_a, -1, axis=0)
    b_next = np.roll(pts_b, -1, axis=0)
    da = a_next - pts_a
    db = b_next - pts_b

    u_minus = 0.5 - 0.5 / math.sqrt(3.0)
    u_plus = 0.5 + 0.5 / math.sqrt(3.0)

    qa = np.vstack([pts_a + u_minus * da, pts_a + u_plus * da])
    qb = np.vstack([pts_b + u_minus * db, pts_b + u_plus * db])
    wa = np.vstack([0.5 * da, 0.5 * da])
    wb = np.vstack([0.5 * db, 0.5 * db])

    diff = qa[:, None, :] - qb[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", diff, diff)
    inv_r3 = 1.0 / (r2 * np.sqrt(r2))
    # Scalar triple product (wa x wb) . diff without allocating an extra (2Na, 2Nb, 3) cross array
    num = (
        (wa[:, None, 1] * wb[None, :, 2] - wa[:, None, 2] * wb[None, :, 1]) * diff[:, :, 0]
        + (wa[:, None, 2] * wb[None, :, 0] - wa[:, None, 0] * wb[None, :, 2]) * diff[:, :, 1]
        + (wa[:, None, 0] * wb[None, :, 1] - wa[:, None, 1] * wb[None, :, 0]) * diff[:, :, 2]
    )
    lk_pure = float(np.sum(num * inv_r3) / (4.0 * math.pi))

    dip_circ = 0.0
    if dip_pos is not None and dip_mom is not None and len(dip_pos) > 0:
        b_dip = _dipole_b_field(qb, dip_pos, dip_mom)
        dip_circ = float(np.sum(b_dip * wb))
    return lk_pure + dip_circ, dip_circ


def _run_cross_seam_linking_and_dipole_decay(
    angles: Sequence[float],
    box_l: float = 2.0,
) -> Dict[str, Any]:
    """Run 3-grid cross-seam Gauss-Whitehead linking & seam-dipole O(1/R^3) decay study."""
    n_grid = [64, 128, 256]
    c0 = np.array([0.5 * box_l, 0.5 * box_l, 0.5 * box_l], dtype=float)

    angle_results: Dict[str, Any] = {}
    all_orders: List[float] = []
    max_err_256 = 0.0

    for idx_a, theta in enumerate(angles):
        rng = np.random.default_rng(7700 + idx_a * 31)
        e1 = np.array([math.cos(theta), math.sin(theta), 0.0])
        e2 = np.array([-math.sin(theta), math.cos(theta), 0.0])
        e3 = np.array([0.0, 0.0, 1.0])
        dip_pos = np.array(
            [
                c0
                + 1.55
                * (
                    math.cos(2.0 * math.pi * k / 8.0 + 0.17) * e1
                    + math.sin(2.0 * math.pi * k / 8.0 + 0.17) * e2
                )
                + rng.uniform(-0.04, 0.04) * e3
                for k in range(8)
            ],
            dtype=float,
        )
        dip_mom = rng.uniform(-1.0, 1.0, size=(8, 3))
        dip_mom[0] += np.array([1.2, -0.7, 0.9])

        lks_clean: List[float] = []
        lks_pert: List[float] = []
        errs_clean: List[float] = []
        errs_pert: List[float] = []
        dip_circs: List[float] = []

        for n_seg in n_grid:
            pa_clean, pb_clean = _cross_seam_linked_loops(
                n_seg, theta, box_l, corrugation_amp=0.0
            )
            lk_c, _ = _gauss_whitehead_linking_gl2(pa_clean, pb_clean)

            pa_pert, pb_pert = _cross_seam_linked_loops(
                n_seg, theta, box_l, corrugation_amp=0.06
            )
            lk_p, d_circ = _gauss_whitehead_linking_gl2(
                pa_pert, pb_pert, dip_pos=dip_pos, dip_mom=dip_mom
            )

            lks_clean.append(lk_c)
            lks_pert.append(lk_p)
            errs_clean.append(abs(lk_c - 1.0))
            errs_pert.append(abs(lk_p - 1.0))
            dip_circs.append(abs(d_circ))

        p_clean_1 = math.log2(errs_clean[0] / errs_clean[1])
        p_clean_2 = math.log2(errs_clean[1] / errs_clean[2])
        p_pert_1 = math.log2(errs_pert[0] / errs_pert[1])
        p_pert_2 = math.log2(errs_pert[1] / errs_pert[2])
        all_orders.extend([p_clean_1, p_clean_2, p_pert_1, p_pert_2])
        max_err_256 = max(max_err_256, errs_clean[2], errs_pert[2])

        angle_results[f"theta_{theta:.2f}"] = {
            "theta_rad": float(theta),
            "N_seg": list(n_grid),
            "Lk_clean": [round(x, 12) for x in lks_clean],
            "Lk_seam_perturbed": [round(x, 12) for x in lks_pert],
            "abs_err_clean": [float(x) for x in errs_clean],
            "abs_err_perturbed": [float(x) for x in errs_pert],
            "dipole_circ_abs": [float(x) for x in dip_circs],
            "order_clean": [round(p_clean_1, 6), round(p_clean_2, 6)],
            "order_perturbed": [round(p_pert_1, 6), round(p_pert_2, 6)],
        }

    # Far-field O(1/R^3) decay of local seam-dipole bystander cluster vs R^0 topological linking
    rng_d = np.random.default_rng(9911)
    local_dip_pos = c0[None, :] + np.column_stack(
        [
            rng_d.uniform(-0.25, 0.25, size=12),
            rng_d.uniform(-0.25, 0.25, size=12),
            rng_d.uniform(-0.04, 0.04, size=12),
        ]
    )
    local_dip_mom = rng_d.uniform(-0.5, 0.5, size=(12, 3))
    local_dip_mom[0] += np.array([2.0, -1.3, 1.7])

    radii = np.array([100.0, 200.0, 400.0, 800.0, 1600.0], dtype=float)
    dir_hat = np.array([0.4, -0.3, 1.0], dtype=float)
    dir_hat /= np.linalg.norm(dir_hat)
    probe_pts = c0[None, :] + radii[:, None] * dir_hat[None, :]
    b_vals = _dipole_b_field(probe_pts, local_dip_pos, local_dip_mom)
    b_norms = np.linalg.norm(b_vals, axis=1)

    log_r = np.log(radii)
    log_b = np.log(b_norms)
    slope_ols = float(np.polyfit(log_r, log_b, 1)[0])
    pairwise_slopes = [
        float((log_b[k + 1] - log_b[k]) / (log_r[k + 1] - log_r[k]))
        for k in range(len(radii) - 1)
    ]

    # Scale-invariant R^0 topological linking across probe loop scale factors
    scale_factors = [0.70, 1.00, 1.35]
    lk_vs_scale: List[float] = []
    for sf in scale_factors:
        pa_s, pb_s = _cross_seam_linked_loops(
            256, 0.65, box_l, corrugation_amp=0.05, probe_radius_scale=sf
        )
        lk_s, _ = _gauss_whitehead_linking_gl2(pa_s, pb_s)
        lk_vs_scale.append(float(lk_s))
    lk_scale_slope = float(np.polyfit(np.log(scale_factors), np.log(lk_vs_scale), 1)[0])

    min_p = float(min(all_orders))
    max_p = float(max(all_orders))
    asymptotic_slope_err = abs(pairwise_slopes[-1] - (-3.0))

    assert min_p >= 3.9
    assert max_err_256 < 1e-8
    assert abs(slope_ols - (-3.0)) < 1e-2
    assert asymptotic_slope_err < 1e-3
    assert abs(lk_scale_slope) < 1e-6

    return {
        "n_grid": list(n_grid),
        "by_angle": angle_results,
        "min_measured_order_p": round(min_p, 6),
        "max_measured_order_p": round(max_p, 6),
        "max_abs_err_at_N256": float(max_err_256),
        "convergence_order_verified": True,
        "dipole_decay": {
            "radii": [float(r) for r in radii],
            "B_dip_norms": [float(x) for x in b_norms],
            "ols_log_log_slope": round(slope_ols, 6),
            "pairwise_slopes": [round(x, 6) for x in pairwise_slopes],
            "asymptotic_slope_err": float(asymptotic_slope_err),
        },
        "topological_linking_scale_invariance": {
            "probe_radius_scales": list(scale_factors),
            "Lk_N256": [round(x, 12) for x in lk_vs_scale],
            "log_log_slope_R0": float(lk_scale_slope),
        },
    }


# =============================================================================
# 7. SECTION 2: HODGE BYSTANDER ORTHOGONALITY & CROSS-SEAM LINKING
# =============================================================================


def section2_hodge_bystander_orthogonality_and_cross_seam_linking() -> Dict[str, Any]:
    """Verify Hodge bystander orthogonality (+/-40% seam-idler protected) & cross-seam KR linking."""
    t0 = time.perf_counter()

    hodge_configs: List[Dict[str, Any]] = []
    worst_hodge_geom = 0.0
    worst_hodge_idler = 0.0
    worst_cohom_decomp_err = 0.0
    worst_curl_err = 0.0
    worst_cocurl_err = 0.0
    worst_gram_err = 0.0

    for nc in BICRYSTAL_CELL_COUNTS:
        for theta in BICRYSTAL_ANGLES_RAD:
            cplx = _cached_bicrystal_complex(nc, theta)

            hodge_geom = _compute_harmonic_1forms_and_orthogonality(
                cplx,
                cplx["star1_geom"],
                cplx["star2_geom"],
                n_trials=100,
                seed=4000 + nc * 10 + int(round(theta * 100)),
            )

            # Deterministic +/-40% seam-idler perturbation spanning [0.60, 1.40]
            rng_id = np.random.default_rng(5000 + nc * 10 + int(round(theta * 100)))
            star1_pert = cplx["star1_geom"].copy()
            star2_pert = cplx["star2_geom"].copy()
            se_idx = np.flatnonzero(cplx["seam_edge_mask"])
            sf_idx = np.flatnonzero(cplx["seam_face_mask"])
            f1 = rng_id.uniform(0.60, 1.40, size=len(se_idx))
            f1[0], f1[-1] = 0.60, 1.40
            f2 = rng_id.uniform(0.60, 1.40, size=len(sf_idx))
            f2[0], f2[-1] = 0.60, 1.40
            star1_pert[se_idx] *= f1
            star2_pert[sf_idx] *= f2

            hodge_idler = _compute_harmonic_1forms_and_orthogonality(
                cplx,
                star1_pert,
                star2_pert,
                n_trials=100,
                seed=6000 + nc * 10 + int(round(theta * 100)),
            )

            cohom_inv = _check_cohomology_class_invariance(
                cplx, hodge_geom["h_basis"], hodge_idler["h_basis"]
            )

            assert hodge_geom["harmonic_dim"] == 3
            assert hodge_idler["harmonic_dim"] == 3
            assert hodge_geom["max_total_bystander_inner"] <= 1e-14
            assert hodge_idler["max_total_bystander_inner"] <= 1e-14
            assert hodge_geom["gram_err"] < 1e-13 and hodge_idler["gram_err"] < 1e-13
            assert hodge_geom["curl_err"] < 1e-13 and hodge_idler["curl_err"] < 1e-13
            assert hodge_geom["cocurl_err"] < 1e-12 and hodge_idler["cocurl_err"] < 1e-12
            assert cohom_inv["exact_decomp_residual"] < 1e-12
            assert cohom_inv["curl_of_exact_shift"] < 1e-13
            assert abs(cohom_inv["cohomology_transition_det"]) > 0.1

            worst_hodge_geom = max(worst_hodge_geom, hodge_geom["max_total_bystander_inner"])
            worst_hodge_idler = max(worst_hodge_idler, hodge_idler["max_total_bystander_inner"])
            worst_cohom_decomp_err = max(
                worst_cohom_decomp_err, cohom_inv["exact_decomp_residual"]
            )
            worst_curl_err = max(worst_curl_err, hodge_geom["curl_err"], hodge_idler["curl_err"])
            worst_cocurl_err = max(
                worst_cocurl_err, hodge_geom["cocurl_err"], hodge_idler["cocurl_err"]
            )
            worst_gram_err = max(worst_gram_err, hodge_geom["gram_err"], hodge_idler["gram_err"])

            hodge_configs.append(
                {
                    "N_c": int(nc),
                    "theta_rad": float(theta),
                    "harmonic_dim_geom": int(hodge_geom["harmonic_dim"]),
                    "harmonic_dim_idler_pm40": int(hodge_idler["harmonic_dim"]),
                    "hodge_geom_max_inner": float(hodge_geom["max_total_bystander_inner"]),
                    "hodge_idler_pm40_max_inner": float(
                        hodge_idler["max_total_bystander_inner"]
                    ),
                    "hodge_geom_gap": float(hodge_geom["spectral_gap_lambda3"]),
                    "hodge_idler_gap": float(hodge_idler["spectral_gap_lambda3"]),
                    "cohom_exact_shift_err": float(cohom_inv["exact_decomp_residual"]),
                    "cohom_transition_det": float(cohom_inv["cohomology_transition_det"]),
                    "cohom_curl_shift_err": float(cohom_inv["curl_of_exact_shift"]),
                }
            )

    linking_results = _run_cross_seam_linking_and_dipole_decay(
        angles=BICRYSTAL_ANGLES_RAD, box_l=2.0
    )

    elapsed = time.perf_counter() - t0
    return {
        "hodge_bystander_orthogonality": {
            "n_configs": len(hodge_configs),
            "n_random_trials_per_config": 100,
            "seam_idler_perturbation_range": [0.60, 1.40],
            "all_harmonic_dim_3": True,
            "worst_hodge_orthogonality_geom": float(worst_hodge_geom),
            "worst_hodge_orthogonality_idler_pm40": float(worst_hodge_idler),
            "worst_cohomology_class_shift_err": float(worst_cohom_decomp_err),
            "worst_curl_err": float(worst_curl_err),
            "worst_cocurl_err": float(worst_cocurl_err),
            "worst_gram_err": float(worst_gram_err),
            "configs": hodge_configs,
        },
        "cross_seam_linking_and_dipole_decay": linking_results,
        "convergence_order_verified": True,
        "passed_all_assertions": True,
        "runtime_sec": round(elapsed, 4),
    }


# =============================================================================
# 8. MASTER BUNDLE ENTRYPOINT
# =============================================================================


def run_round21_bicrystal_seam_bundle() -> Dict[str, Any]:
    """Run the complete Round 21 polycrystalline bicrystal cohomology & KR seam bundle."""
    t0 = time.perf_counter()
    sec1 = section1_periodic_rotated_bicrystal_voronoi_bianchi()
    sec2 = section2_hodge_bystander_orthogonality_and_cross_seam_linking()

    # Cross-section scientific assertions
    assert sec1["passed_all_assertions"] is True
    assert sec2["passed_all_assertions"] is True
    assert sec1["n_bicrystal_configs"] == 9
    assert sec1["all_chi_zero"] is True
    assert sec1["all_nilpotency_exact_zero"] is True
    assert sec1["all_betti_1331_R_and_F2"] is True
    assert sec1["all_irreg_frac_gt_half"] is True
    assert sec1["worst_del_vol_rel_err"] < 1e-14
    assert sec1["worst_vor_vol_rel_err"] < 1e-14
    assert sec1["seam_pentagonal_prism_operator_check"]["trace_err"] < 1e-14
    assert sec1["seam_pentagonal_prism_operator_check"]["idem_err"] < 1e-14
    assert sec1["seam_pentagonal_prism_operator_check"]["z2_3cell_bianchi_max"] == 0

    hbo = sec2["hodge_bystander_orthogonality"]
    lnk = sec2["cross_seam_linking_and_dipole_decay"]
    assert hbo["worst_hodge_orthogonality_geom"] <= 1e-14
    assert hbo["worst_hodge_orthogonality_idler_pm40"] <= 1e-14
    assert hbo["worst_cohomology_class_shift_err"] < 1e-12
    assert lnk["max_abs_err_at_N256"] < 1e-8
    assert lnk["min_measured_order_p"] >= 3.9
    assert abs(lnk["dipole_decay"]["ols_log_log_slope"] - (-3.0)) < 1e-2
    assert lnk["dipole_decay"]["asymptotic_slope_err"] < 1e-3

    elapsed = time.perf_counter() - t0
    return {
        "section1": sec1,
        "section2": sec2,
        "passed_all_assertions": True,
        "runtime_sec": round(elapsed, 4),
    }
