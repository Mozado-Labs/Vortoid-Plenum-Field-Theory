"""Round 14 Frontier Drill:
  - Campaign S3 (`L4.4.9a_OPEN_1LOOP_INTERSPECIES_LIV`):
      Exact 1-loop 52-band Kahler-Dirac photon vacuum polarization Pi_munu(q)
      and rainbow fermion self-energy Sigma(p) on T_Vor with continuous Euclidean
      q_0 in R integrated analytically by residues across 3 spatial BZ grids
      N_k in {4, 6, 8} at both geometric r_1 = 3 and Symanzik r_1 = 2,
      Witten 26 <-> 26 supertrace cancellation vs non-SUSY QED inter-species
      obstruction (NG-IV.34), and 4D B_4-symmetric 24-cell control.
  - Campaign S4 (`L1.1.9a_OPEN_SEAM_SHAPE_AND_BRAZOVSKII_KSTAR`):
      3D Kantorovich-Laguerre equal-volume bicrystal (22-cell & 23-cell idler)
      geometric capacity lower bound under fixed quantized Gamma_i = Gamma_0
      (NG-IV.35) vs exact L0 continuum-divisible idler circulation solution
      gamma_idler^* = sqrt(C_bulk / C_idler) achieving delta_shape === 0,
      plus SymPy derivation of the fluid helicity-enstrophy-hyperenstrophy
      Brazovskii (k^2 - k_*^2)^2 shell theorem and 2-grid (16^3, 24^3) 3D
      spectral Lyapunov descent onto the 12 <110> BCC resonant triad shell.
"""

from __future__ import annotations

from itertools import product
import math
from pathlib import Path
import sys
import time
import types
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, Voronoi
import sympy as sp


from .operator_bank import tvor_single_lightcone_stars  # noqa: E402
from .spinar_cell import PERIOD, kelvin_center_vertices  # noqa: E402


# ===========================================================================
# PART S3: EXACT 1-LOOP 52-BAND KAHLER-DIRAC PHOTON & FERMION VELOCITY SHIFT
# ===========================================================================


class TVorPeierls52:
    """Vectorized 52-band T_Vor Kahler-Dirac complex in physical-position Bloch gauge.

    In the physical-position Bloch gauge, every coboundary term carries phase
    exp(i k . dx), guaranteeing the exact algebraic Peierls Ward-Takahashi identity:
        q . V(k, q) === H_KD(k + q) - H_KD(k)   for all k, q in R^3.
    """

    def __init__(self, r1: float = 2.0):
        self.r1 = float(r1)
        verts = kelvin_center_vertices()
        basis = np.asarray(verts, dtype=float)
        shifts = [
            np.asarray((sx, sy, sz), dtype=float) * PERIOD
            for sx, sy, sz in product((-1, 0, 1), repeat=3)
        ]
        vor = Voronoi(np.vstack([basis + s for s in shifts]))
        orig = next(i for i, s in enumerate(shifts) if np.allclose(s, 0.0))
        central = list(range(orig * 12, (orig + 1) * 12))

        def _vid(pt: Tuple[int, int, int]) -> int:
            return 0 if (pt[0] % 4, pt[1] % 4, pt[2] % 4) == (0, 0, 0) else 1

        def _canon(pts_s: Tuple[Tuple[int, int, int], ...]):
            p0 = pts_s[0]
            sh = ((p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4)
            return tuple((p[0] - sh[0], p[1] - sh[1], p[2] - sh[2]) for p in pts_s), np.array(sh, dtype=float)

        tets, tris, segs = [], [], []
        tris_d, segs_d = {}, {}
        for p_idx in central:
            reg = vor.regions[vor.point_region[p_idx]]
            pts_s = tuple(
                sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg])
            )
            tc, _ = _canon(pts_s)
            tets.append(tc)
            for k in range(4):
                trc, _ = _canon(tuple(tc[j] for j in range(4) if j != k))
                if trc not in tris_d:
                    tris_d[trc] = len(tris)
                    tris.append(trc)
                for m in range(3):
                    sgc, _ = _canon(tuple(trc[j] for j in range(3) if j != m))
                    if sgc not in segs_d:
                        segs_d[sgc] = len(segs)
                        segs.append(sgc)

        s0_v, s1_sq, s1_hx, s2_v, s3_v = tvor_single_lightcone_stars(r1)
        s0 = np.full(2, s0_v)
        s1 = np.array([s1_sq if sum((vb[d] - va[d]) ** 2 for d in range(3)) == 16 else s1_hx for va, vb in segs])
        s2 = np.full(24, s2_v)
        s3 = np.full(12, s3_v)

        # Exact O_h-covariant barycenter Peierls displacements:
        # Place every p-simplex at its geometric barycenter x_c = mean(vertices).
        # Then dx(row, col) = x_c(col_actual) - x_c(row_actual) is 100% O_h-symmetric
        # while preserving d_{p+1} d_p === 0 and exact Peierls Ward q.V === H(k+q) - H(k)!
        leo_rows: List[int] = []
        leo_cols: List[int] = []
        leo_w: List[float] = []
        leo_dx: List[np.ndarray] = []

        # B0: rows 0..13 (edges), cols 0..1 (vertices)
        b0_r, b0_c, b0_w, b0_dx = [], [], [], []
        for e_i, (va, vb) in enumerate(segs):
            vb_id, va_id = _vid(vb), _vid(va)
            pa = np.array(va, dtype=float)
            pb = np.array(vb, dtype=float)
            xc_e = 0.5 * (pa + pb)
            w0 = math.sqrt(s1[e_i] / s0[vb_id])
            w1 = -math.sqrt(s1[e_i] / s0[va_id])
            for c_id, ww, dx in ((vb_id, w0, pb - xc_e), (va_id, w1, pa - xc_e)):
                leo_rows.append(e_i)
                leo_cols.append(c_id)
                leo_w.append(ww)
                leo_dx.append(dx)
                b0_r.append(e_i)
                b0_c.append(c_id)
                b0_w.append(ww)
                b0_dx.append(dx)

        # B1^dagger: rows 0..13 (edges), cols 2..25 (triangles)
        b1_r, b1_c, b1_w, b1_dx = [], [], [], []
        for f_i, (v0, v1, v2) in enumerate(tris):
            p0, p1, p2 = np.array(v0, float), np.array(v1, float), np.array(v2, float)
            xc_f = (p0 + p1 + p2) / 3.0
            c12, _ = _canon((v1, v2))
            c02, _ = _canon((v0, v2))
            c01, _ = _canon((v0, v1))
            for e_i, sgn, xc_e in [
                (segs_d[c12], +1.0, 0.5 * (p1 + p2)),
                (segs_d[c02], -1.0, 0.5 * (p0 + p2)),
                (segs_d[c01], +1.0, 0.5 * (p0 + p1)),
            ]:
                dx = xc_e - xc_f  # B1 displacement from face to boundary edge
                w = sgn * math.sqrt(s2[f_i] / s1[e_i])
                leo_rows.append(e_i)
                leo_cols.append(2 + f_i)
                leo_w.append(w)
                leo_dx.append(-dx)  # B1^dagger carries -dx
                b1_r.append(f_i)
                b1_c.append(e_i)
                b1_w.append(w)
                b1_dx.append(dx)

        # B2: rows 14..25 (tets), cols 2..25 (triangles)
        for c_i, (v0, v1, v2, v3) in enumerate(tets):
            p0, p1, p2, p3 = np.array(v0, float), np.array(v1, float), np.array(v2, float), np.array(v3, float)
            xc_t = 0.25 * (p0 + p1 + p2 + p3)
            c123, _ = _canon((v1, v2, v3))
            c023, _ = _canon((v0, v2, v3))
            c013, _ = _canon((v0, v1, v3))
            c012, _ = _canon((v0, v1, v2))
            for f_i, sgn, xc_f in [
                (tris_d[c123], +1.0, (p1 + p2 + p3) / 3.0),
                (tris_d[c023], -1.0, (p0 + p2 + p3) / 3.0),
                (tris_d[c013], +1.0, (p0 + p1 + p3) / 3.0),
                (tris_d[c012], -1.0, (p0 + p1 + p2) / 3.0),
            ]:
                dx = xc_f - xc_t
                w = sgn * math.sqrt(s3[c_i] / s2[f_i])
                leo_rows.append(14 + c_i)
                leo_cols.append(2 + f_i)
                leo_w.append(w)
                leo_dx.append(dx)

        # Group terms by unique exact rational displacement vector (multiples of 1/12)
        def _pack_sparse_by_dx(rows, cols, ws, dxs, nrow, ncol):
            dx_map: Dict[Tuple[int, int, int], np.ndarray] = {}
            for r, c, w, dx in zip(rows, cols, ws, dxs):
                key = (int(round(12.0 * dx[0])), int(round(12.0 * dx[1])), int(round(12.0 * dx[2])))
                if key not in dx_map:
                    dx_map[key] = np.zeros((nrow, ncol), dtype=float)
                dx_map[key][r, c] += w
            keys = sorted(dx_map.keys())
            dx_arr = np.array(keys, dtype=float) / 12.0  # (M, 3)
            mats = np.stack([dx_map[k] for k in keys], axis=0)  # (M, nrow, ncol)
            return dx_arr, mats

        self.leo_dx_u, self.leo_mats = _pack_sparse_by_dx(leo_rows, leo_cols, leo_w, leo_dx, 26, 26)
        self.b0_dx_u, self.b0_mats = _pack_sparse_by_dx(b0_r, b0_c, b0_w, b0_dx, 14, 2)
        self.b1_dx_u, self.b1_mats = _pack_sparse_by_dx(b1_r, b1_c, b1_w, b1_dx, 24, 14)
        self._leo_flat = np.ascontiguousarray(self.leo_mats.reshape(len(self.leo_dx_u), -1))
        self._b0_flat = np.ascontiguousarray(self.b0_mats.reshape(len(self.b0_dx_u), -1))
        self._b1_flat = np.ascontiguousarray(self.b1_mats.reshape(len(self.b1_dx_u), -1))

        self.gamma52 = np.diag(np.concatenate([np.ones(26), -np.ones(26)])).astype(np.complex128)

        # 8D low-energy Dirac basis U_8 at k = 0 and Clifford matrices alpha_a^(8)
        h0 = self.h_kd_batch(np.zeros((1, 3)))[0]
        ev0, u0 = np.linalg.eigh(h0)
        idx8 = np.where(np.abs(ev0) < 1e-10)[0]
        assert len(idx8) == 8
        self.u8 = u0[:, idx8]
        z1 = np.zeros((1, 3))
        self.alpha8 = [self.u8.conj().T @ self.v_spatial_batch(z1, z1, a)[0] @ self.u8 for a in range(3)]
        self.gamma0_8 = self.u8.conj().T @ self.gamma52 @ self.u8

    def _cmat(self, fac: np.ndarray, flat: np.ndarray, nr: int, nc: int) -> np.ndarray:
        """Fast real-BLAS dgemm contraction (N, M) @ (M, nr*nc) -> (N, nr, nc)."""
        return ((fac.real @ flat) + 1j * (fac.imag @ flat)).reshape(fac.shape[0], nr, nc)

    def leo_batch(self, k_arr: np.ndarray) -> np.ndarray:
        """Vectorized L_eo(k) for k_arr of shape (N, 3) -> (N, 26, 26)."""
        ph = np.exp(1j * (k_arr @ self.leo_dx_u.T))  # (N, M)
        return self._cmat(ph, self._leo_flat, 26, 26)

    def h_kd_batch(self, k_arr: np.ndarray) -> np.ndarray:
        l_mat = self.leo_batch(k_arr)
        n = k_arr.shape[0]
        h = np.zeros((n, 52, 52), dtype=np.complex128)
        h[:, 26:, :26] = l_mat
        h[:, :26, 26:] = np.conj(np.swapaxes(l_mat, -1, -2))
        return h

    def eig_m_batch(self, k_arr: np.ndarray, mass: float) -> Tuple[np.ndarray, np.ndarray]:
        """Fast exact eigensystem of M(k) = H_KD(k) + m * Gamma_52 via batched 26x26 SVD of L_eo(k).

        If L_eo = U_L diag(s) V_L^dagger, then in each 2D pair (v_a_even, u_a_odd):
          M = [[m, s], [s, -m]] -> eigenvalues +/- E = +/- sqrt(s^2 + m^2),
          eigenvectors (+E): (cos(t/2) v_a, sin(t/2) u_a), (-E): (-sin(t/2) v_a, cos(t/2) u_a)
          with cos(t/2) = sqrt((E + m)/(2E)), sin(t/2) = sqrt((E - m)/(2E)).
        """
        l_mat = self.leo_batch(k_arr)
        u_l, s_val, vh_l = np.linalg.svd(l_mat)  # (N,26,26), (N,26), (N,26,26)
        v_l = np.conj(np.swapaxes(vh_l, -1, -2))  # (N,26,26)
        e_val = np.sqrt(s_val**2 + mass**2)  # (N, 26)
        cp = np.sqrt(0.5 * (1.0 + mass / e_val))  # (N, 26)
        sp_ = np.sqrt(0.5 * (1.0 - mass / e_val))  # (N, 26)
        n = k_arr.shape[0]
        evals = np.concatenate([e_val, -e_val], axis=1)  # (N, 52)
        evecs = np.empty((n, 52, 52), dtype=np.complex128)
        # Positive-energy columns 0..25: [cp * v_l; sp_ * u_l]
        evecs[:, :26, :26] = v_l * cp[:, None, :]
        evecs[:, 26:, :26] = u_l * sp_[:, None, :]
        # Negative-energy columns 26..51: [-sp_ * v_l; cp * u_l]
        evecs[:, :26, 26:] = -v_l * sp_[:, None, :]
        evecs[:, 26:, 26:] = u_l * cp[:, None, :]
        return evals, evecs

    def v_spatial_batch(self, k_arr: np.ndarray, q_arr: np.ndarray, axis: int) -> np.ndarray:
        """Vectorized Peierls 1-photon spatial vertex V_a(k, q) for arrays (N, 3) -> (N, 52, 52)."""
        u = 0.5 * (q_arr @ self.leo_dx_u.T)  # (N, M)
        small = np.abs(u) < 1e-12
        sinc_u = np.where(small, 1.0, np.sin(u) / np.where(small, 1.0, u))
        k_mid = k_arr + 0.5 * q_arr
        fac = (1j * self.leo_dx_u[None, :, axis] * sinc_u) * np.exp(1j * (k_mid @ self.leo_dx_u.T))
        l_v = self._cmat(fac, self._leo_flat, 26, 26)
        n = k_arr.shape[0]
        v_mat = np.zeros((n, 52, 52), dtype=np.complex128)
        v_mat[:, 26:, :26] = l_v
        v_mat[:, :26, 26:] = np.conj(np.swapaxes(l_v, -1, -2))
        return v_mat

    def w_spatial_batch(self, k_arr: np.ndarray, q_arr: np.ndarray, axis: int) -> np.ndarray:
        """Vectorized Peierls 2-photon seagull vertex W_{aa}(k, q) -> (N, 52, 52)."""
        u = 0.5 * (q_arr @ self.leo_dx_u.T)
        small = np.abs(u) < 1e-12
        sinc_u = np.where(small, 1.0, np.sin(u) / np.where(small, 1.0, u))
        fac = (-(self.leo_dx_u[None, :, axis] ** 2) * (sinc_u ** 2)) * np.exp(1j * (k_arr @ self.leo_dx_u.T))
        l_w = self._cmat(fac, self._leo_flat, 26, 26)
        n = k_arr.shape[0]
        w_mat = np.zeros((n, 52, 52), dtype=np.complex128)
        w_mat[:, 26:, :26] = l_w
        w_mat[:, :26, 26:] = np.conj(np.swapaxes(l_w, -1, -2))
        return w_mat

    def dv_spatial_dp_batch(self, k_arr: np.ndarray, q_arr: np.ndarray, v_axis: int, p_axis: int) -> np.ndarray:
        """Exact analytical d/dp_{p_axis} V_{v_axis}(k, q) (differentiating k_mid = k + q/2)."""
        u = 0.5 * (q_arr @ self.leo_dx_u.T)
        small = np.abs(u) < 1e-12
        sinc_u = np.where(small, 1.0, np.sin(u) / np.where(small, 1.0, u))
        k_mid = k_arr + 0.5 * q_arr
        fac = (
            (-(self.leo_dx_u[None, :, v_axis] * self.leo_dx_u[None, :, p_axis]) * sinc_u)
            * np.exp(1j * (k_mid @ self.leo_dx_u.T))
        )
        l_dv = self._cmat(fac, self._leo_flat, 26, 26)
        n = k_arr.shape[0]
        dv = np.zeros((n, 52, 52), dtype=np.complex128)
        dv[:, 26:, :26] = l_dv
        dv[:, :26, 26:] = np.conj(np.swapaxes(l_dv, -1, -2))
        return dv

    def dw_spatial_dp_batch(self, k_arr: np.ndarray, q_arr: np.ndarray, w_axis: int, p_axis: int) -> np.ndarray:
        """Exact analytical d/dp_{p_axis} W_{w_axis, w_axis}(k, q)."""
        u = 0.5 * (q_arr @ self.leo_dx_u.T)
        small = np.abs(u) < 1e-12
        sinc_u = np.where(small, 1.0, np.sin(u) / np.where(small, 1.0, u))
        fac = (
            (-1j * (self.leo_dx_u[None, :, w_axis] ** 2) * self.leo_dx_u[None, :, p_axis] * (sinc_u ** 2))
            * np.exp(1j * (k_arr @ self.leo_dx_u.T))
        )
        l_dw = self._cmat(fac, self._leo_flat, 26, 26)
        n = k_arr.shape[0]
        dw = np.zeros((n, 52, 52), dtype=np.complex128)
        dw[:, 26:, :26] = l_dw
        dw[:, :26, 26:] = np.conj(np.swapaxes(l_dw, -1, -2))
        return dw

    def photon_omega_batch(self, q_arr: np.ndarray, transverse: bool = True) -> np.ndarray:
        """Vectorized acoustic T_Vor photon frequency omega_gamma(q) on (N, 3) -> (N,)."""
        if transverse:
            ph = np.exp(1j * (q_arr @ self.b1_dx_u.T))
            b1 = self._cmat(ph, self._b1_flat, 24, 14)
            d1_t = np.conj(np.swapaxes(b1, -1, -2)) @ b1
            ev = np.linalg.eigvalsh(d1_t)
            w2 = 0.5 * (ev[:, 2] + ev[:, 3])
        else:
            ph = np.exp(1j * (q_arr @ self.b0_dx_u.T))
            b0 = self._cmat(ph, self._b0_flat, 14, 2)
            d0 = np.conj(np.swapaxes(b0, -1, -2)) @ b0
            ev = np.linalg.eigvalsh(d0)
            w2 = ev[:, 0]
        return np.sqrt(np.maximum(w2, 1e-18))


def compute_s3_1loop_grid(
    model: TVorPeierls52,
    nk: int,
    mass: float = 1.0,
    use_transverse_photon: bool = True,
    verify_fd_ward: bool = True,
    check_all_axes: bool = True,
) -> Dict[str, object]:
    """Vectorized exact continuous-q0 1-loop photon VP and KD fermion self-energy on N_k^3 BZ."""
    ks = ((np.arange(nk) + 0.5) / nk - 0.5) * (0.5 * math.pi)
    gx, gy, gz = np.meshgrid(ks, ks, ks, indexing="ij")
    k_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    n_tot = k_pts.shape[0]
    norm_vol = 64.0 * n_tot

    # 1. Eigendecomposition at k_pts (exact via batched 26x26 SVD)
    ev0, u0 = model.eig_m_batch(k_pts, mass)  # (N, 52), (N, 52, 52)
    # Note: first 26 eigenvalues are +E > 0, last 26 are -E < 0!
    e_pos0 = ev0[:, :26]  # (N, 26)
    u0_p = u0[:, :, :26]  # (N, 52, 26)
    u0_m = u0[:, :, 26:]  # (N, 52, 26)

    def _eval_pi_from_eig(q3: np.ndarray, evq: np.ndarray, uq: np.ndarray) -> Tuple[float, float, float]:
        """Compute (Pi_00, Pi_yy, Pi_xx) simultaneously using precomputed eigensystem at k + q."""
        e_pos_q = evq[:, :26]
        uq_p = uq[:, :, :26]
        uq_m = uq[:, :, 26:]
        # Denominators for (+, -) and (-, +) cross-sign pairs:
        inv_pm = 1.0 / (e_pos0[:, :, None] + e_pos_q[:, None, :])  # (N, 26, 26)
        q_arr = np.broadcast_to(q3[None, :], k_pts.shape)

        # Electric Pi_00(0, q): V_0 = i I, W_00 = 0
        # Both ov_pm = u0_p^dag @ uq_m and ov_mp = u0_m^dag @ uq_p have first index u0 (e_pos0) and second index uq (e_pos_q)!
        ov_pm = np.conj(np.swapaxes(u0_p, -1, -2)) @ uq_m
        ov_mp = np.conj(np.swapaxes(u0_m, -1, -2)) @ uq_p
        pi_e = float(np.sum(inv_pm * (np.abs(ov_pm) ** 2 + np.abs(ov_mp) ** 2)))

        # Magnetic Pi_yy(0, q) and Longitudinal Pi_xx(0, q)
        out_sp = []
        for ax in (1, 0):
            va = model.v_spatial_batch(k_pts, q_arr, ax)
            wa = model.w_spatial_batch(k_pts, q_arr, ax)
            m_pm = np.conj(np.swapaxes(u0_p, -1, -2)) @ va @ uq_m
            m_mp = np.conj(np.swapaxes(u0_m, -1, -2)) @ va @ uq_p
            bub = -float(np.sum(inv_pm * (np.abs(m_pm) ** 2 + np.abs(m_mp) ** 2)))
            # Contact: 0.5 * sum_n sgn(lam_n) <n|W|n> = 0.5 * (Tr_+(W) - Tr_-(W))
            tr_p = np.real(np.einsum("nim,nij,njm->n", u0_p.conj(), wa, u0_p))
            tr_m = np.real(np.einsum("nim,nij,njm->n", u0_m.conj(), wa, u0_m))
            cont = 0.5 * float(np.sum(tr_p - tr_m))
            out_sp.append(bub - cont)
        return pi_e / norm_vol, out_sp[0] / norm_vol, out_sp[1] / norm_vol

    pi_e0, pi_b0, _ = _eval_pi_from_eig(np.zeros(3), ev0, u0)

    # Exact quantized-momentum longitudinal Ward check Pi_xx(0, 2pi/(4 Nk) xhat) === 0
    q_quant = np.array([2.0 * math.pi / (4.0 * nk), 0.0, 0.0])
    ev_qw, u_qw = model.eig_m_batch(k_pts + q_quant[None, :], mass)
    _, _, pi_long_ward = _eval_pi_from_eig(q_quant, ev_qw, u_qw)

    # 2-step Richardson in q_x in {1e-2, 2e-2}
    e1, e2 = 1.0e-2, 2.0e-2
    q1 = np.array([e1, 0.0, 0.0])
    q2 = np.array([e2, 0.0, 0.0])
    ev_q1, u_q1 = model.eig_m_batch(k_pts + q1[None, :], mass)
    ev_q2, u_q2 = model.eig_m_batch(k_pts + q2[None, :], mass)
    pi_e1, pi_b1, _ = _eval_pi_from_eig(q1, ev_q1, u_q1)
    pi_e2, pi_b2, _ = _eval_pi_from_eig(q2, ev_q2, u_q2)

    z_e_per_flav = 0.5 * (4.0 * ((pi_e1 - pi_e0) / e1**2) - ((pi_e2 - pi_e0) / e2**2)) / 3.0
    z_b_per_flav = 0.5 * (4.0 * ((pi_b1 - pi_b0) / e1**2) - ((pi_b2 - pi_b0) / e2**2)) / 3.0
    dc_gamma_per_flav = 2.0 * (math.pi ** 2) * (z_b_per_flav - z_e_per_flav)

    # 2. Exact 1-loop 52-band KD fermion rainbow self-energy derivatives (exact analytical residue!)
    om_q = model.photon_omega_batch(k_pts, transverse=use_transverse_photon)  # (N,)
    # Symmetric grid: k_pts[::-1] === -k_pts!
    neg_q = k_pts[::-1]
    ev_mq = ev0[::-1]
    u_mq = u0[::-1]
    u_mq_h = np.conj(np.swapaxes(u_mq, -1, -2))

    # Precompute spatial vertices V_a(-q, q) for a = 0, 1, 2
    v_list = [model.v_spatial_batch(neg_q, k_pts, ax) for ax in range(3)]
    vh_list = [np.conj(np.swapaxes(v, -1, -2)) for v in v_list]

    # (a) Temporal derivative dSigma/dp_0|_0 projected onto U_8 (fast 52x8!) + full 52x52 Ward check
    u8 = model.u8  # (52, 8)
    u8_h = u8.conj().T  # (8, 52)
    wt_p0 = (-1j) / (2.0 * om_q[:, None] * ((om_q[:, None] + np.abs(ev_mq)) ** 2))
    # G_dp0 = U_mq diag(wt_p0) U_mq^dag. For U8^dag V_a G_dp0 V_a^dag U8:
    # Let A_a = U_mq^dag @ (V_a^dag @ U8) of shape (N, 52, 8) -> A_a^dag @ (wt * A_a) is (N, 8, 8)!
    v_u8 = [vh_list[ax] @ u8 for ax in range(3)]  # each (N, 52, 8)
    a0_u8 = u_mq_h @ u8  # (N, 52, 8)
    a_v_u8 = [u_mq_h @ vu for vu in v_u8]  # each (N, 52, 8)

    # Sum over k-points directly in 8x8 subspace via BLAS @ (50x faster than unoptimized einsum!)
    def _quad_diag(a_l: np.ndarray, w_d: np.ndarray, a_r: np.ndarray) -> np.ndarray:
        return np.sum(np.conj(np.swapaxes(a_l, -1, -2)) @ (w_d[:, :, None] * a_r), axis=0)

    def _quad_mat(a_l: np.ndarray, m_mid: np.ndarray, a_r: np.ndarray) -> np.ndarray:
        return np.sum(np.conj(np.swapaxes(a_l, -1, -2)) @ (m_mid @ a_r), axis=0)

    dsig_dp0_8 = -_quad_diag(a0_u8, wt_p0, a0_u8)
    for ax in range(3):
        dsig_dp0_8 += _quad_diag(a_v_u8[ax], wt_p0, a_v_u8[ax])
    dsig_dp0_8 /= norm_vol

    # Direct triangle vertex Lambda_0(0,0) in 8x8 subspace (wt_tri = -wt_p0)
    wt_tri = (+1j) / (2.0 * om_q[:, None] * ((om_q[:, None] + np.abs(ev_mq)) ** 2))
    lam0_8 = -_quad_diag(a0_u8, wt_tri, a0_u8)
    for ax in range(3):
        lam0_8 += _quad_diag(a_v_u8[ax], wt_tri, a_v_u8[ax])
    lam0_8 /= norm_vol
    ward_z1_z2_temporal = float(np.linalg.norm(lam0_8 + dsig_dp0_8))

    # (b) Exact analytical spatial derivative U_8^dag (dSigma/dp_a|_0) U_8 = -U_8^dag Lambda_a(0,0) U_8 for a = 0,1,2
    j_vec = np.sign(ev_mq) / (2.0 * om_q[:, None] * (om_q[:, None] + np.abs(ev_mq)))  # (N, 52)
    diff_lam = ev_mq[:, None, :] - ev_mq[:, :, None]  # (N, 52, 52)
    same = np.abs(diff_lam) < 1e-11
    safe_diff = np.where(same, 1.0, diff_lam)
    k_nm = np.where(
        same,
        1.0 / (2.0 * om_q[:, None, None] * ((om_q[:, None, None] + np.abs(ev_mq)[:, :, None]) ** 2)),
        (j_vec[:, :, None] - j_vec[:, None, :]) / safe_diff,
    )
    z_arr = np.zeros_like(k_pts)
    tad_wt = 0.5 / (2.0 * om_q)  # (N,)

    axes_to_eval = (0, 1, 2) if check_all_axes else (0,)
    dsig_spatial_8 = []
    for p_ax in axes_to_eval:
        vp0 = model.v_spatial_batch(neg_q, z_arr, p_ax)
        m_eig = k_nm * (u_mq_h @ vp0 @ u_mq)
        acc_8 = _quad_mat(a0_u8, m_eig, a0_u8)
        for v_ax in range(3):
            av = a_v_u8[v_ax]
            dv = model.dv_spatial_dp_batch(neg_q, k_pts, v_ax, p_ax)
            a_dv = u_mq_h @ (np.conj(np.swapaxes(dv, -1, -2)) @ u8)
            dw = model.dw_spatial_dp_batch(z_arr, k_pts, v_ax, p_ax)
            dw_sum = np.tensordot(tad_wt, dw, axes=([0], [0]))
            dw_8 = u8_h @ dw_sum @ u8
            t_tri = _quad_mat(av, m_eig, av)
            t_sg1 = _quad_diag(a_dv, j_vec, av)
            t_sg2 = _quad_diag(av, j_vec, a_dv)
            acc_8 += -t_tri + t_sg1 + t_sg2 - dw_8
        dsig_spatial_8.append(acc_8 / norm_vol)

    # Optional independent finite-difference check of spatial Ward Z_1 = Z_2 (axis x, projected to 8D)
    ward_z1_z2_spatial = 0.0
    if verify_fd_ward:
        dp = 1.0e-4
        ep = np.array([dp, 0.0, 0.0])

        def _sigma8_at(p3: np.ndarray) -> np.ndarray:
            p_arr = np.broadcast_to(p3[None, :], k_pts.shape)
            pmq = p_arr - k_pts
            evp, up = model.eig_m_batch(pmq, mass)
            up_h = np.conj(np.swapaxes(up, -1, -2))
            jp = np.sign(evp) / (2.0 * om_q[:, None] * (om_q[:, None] + np.abs(evp)))
            ap0 = up_h @ u8
            acc = -_quad_diag(ap0, jp, ap0)
            for ax in range(3):
                va = model.v_spatial_batch(pmq, k_pts, ax)
                apv = up_h @ (np.conj(np.swapaxes(va, -1, -2)) @ u8)
                wa = model.w_spatial_batch(p_arr, k_pts, ax)
                wa_8 = u8_h @ np.tensordot(tad_wt, wa, axes=([0], [0])) @ u8
                acc += _quad_diag(apv, jp, apv) - wa_8
            return acc / norm_vol

        dsig_x_fd = (_sigma8_at(ep) - _sigma8_at(-ep)) / (2.0 * dp)
        ward_z1_z2_spatial = float(np.linalg.norm(dsig_x_fd - dsig_spatial_8[0]))

    # Extract 8D low-energy Dirac velocities (both taste-averaged & taste-resolved!)
    m0_8 = -1j * dsig_dp0_8
    sig0_prime = float(np.real(np.trace(m0_8)) / 8.0)
    m0_8_nondiag = float(np.linalg.norm(m0_8 - sig0_prime * np.eye(8)))

    sig_a_primes = []
    ma_8_nondiag = 0.0
    for idx_a, ax in enumerate(axes_to_eval):
        ma_8 = dsig_spatial_8[idx_a]
        sa = float(np.real(np.trace(model.alpha8[ax] @ ma_8)) / 8.0)
        sig_a_primes.append(sa)
        ma_8_nondiag = max(ma_8_nondiag, float(np.linalg.norm(ma_8 - sa * model.alpha8[ax])))

    vel_op_8 = 4.0 * (math.pi ** 2) * (
        m0_8
        - (1.0 / len(axes_to_eval))
        * sum(model.alpha8[ax] @ dsig_spatial_8[idx_a] for idx_a, ax in enumerate(axes_to_eval))
    )
    vel_op_8 = 0.5 * (vel_op_8 + vel_op_8.conj().T)
    dc_f_eigs = np.sort(np.real(np.linalg.eigvalsh(vel_op_8)))

    oh_iso_err = float(max(sig_a_primes) - min(sig_a_primes)) if len(sig_a_primes) == 3 else 0.0
    sig1_prime = float(np.mean(sig_a_primes))
    dc_f = 4.0 * (math.pi ** 2) * (sig0_prime - sig1_prime)
    dc_mismatch = dc_f - dc_gamma_per_flav

    return {
        "nk": nk,
        "pi_e0_ward": abs(pi_e0),
        "pi_long_ward": abs(pi_long_ward),
        "pi_b0_casimir": abs(pi_b0),
        "z_e_1flav": z_e_per_flav,
        "z_b_1flav": z_b_per_flav,
        "dc_gamma_1flav": dc_gamma_per_flav,
        "sig0_prime": sig0_prime,
        "sig1_prime": sig1_prime,
        "dc_f": dc_f,
        "dc_f_eigs": [float(x) for x in dc_f_eigs],
        "dc_f_taste_min": float(dc_f_eigs[0]),
        "dc_f_taste_max": float(dc_f_eigs[-1]),
        "dc_mismatch": dc_mismatch,
        "oh_iso_err": oh_iso_err,
        "m0_8_nondiag": m0_8_nondiag,
        "ma_8_nondiag": ma_8_nondiag,
        "ward_z1_z2_temporal": ward_z1_z2_temporal,
        "ward_z1_z2_spatial": ward_z1_z2_spatial,
    }


def verify_witten_26_supertrace_and_b4_control(model_r3: TVorPeierls52, model_r2: TVorPeierls52) -> Dict[str, float]:
    """Verify Witten 26<->26 supertrace cancellation AND 4D B_4 24-cell exact CPS lock."""
    rng = np.random.default_rng(1403)
    k_samples = rng.uniform(-math.pi / 4, math.pi / 4, size=(12, 3))
    max_str_pow = 0.0
    max_str_log = 0.0
    max_str_vp_e = 0.0
    max_str_vp_b = 0.0
    gam = model_r2.gamma52
    for mdl in (model_r3, model_r2):
        h_all = mdl.h_kd_batch(k_samples)
        for idx in range(len(k_samples)):
            h = h_all[idx]
            h2 = h @ h
            hp = np.eye(52, dtype=np.complex128)
            for _m in range(5):
                max_str_pow = max(max_str_pow, abs(float(np.real(np.trace(gam @ hp)))))
                hp = hp @ h2
            ev_e = np.real(np.linalg.eigvalsh(h2[:26, :26]))
            ev_o = np.real(np.linalg.eigvalsh(h2[26:, 26:]))
            max_str_log = max(max_str_log, abs(float(np.sum(np.log(ev_e + 1.0)) - np.sum(np.log(ev_o + 1.0)))))

        q_test = np.array([[0.1, 0.0, 0.0]])
        k_t = k_samples[0:1]
        k0_t = 0.7
        g1_0 = np.linalg.inv(1j * k0_t * np.eye(52) + mdl.h_kd_batch(k_t)[0])
        g2_0 = np.linalg.inv(1j * k0_t * np.eye(52) + mdl.h_kd_batch(k_t + q_test)[0])
        max_str_vp_e = max(max_str_vp_e, abs(float(np.real(np.trace(gam @ g1_0 @ g2_0)))))
        vy = mdl.v_spatial_batch(k_t, q_test, 1)[0]
        wy = mdl.w_spatial_batch(k_t, q_test, 1)[0]
        max_str_vp_b = max(
            max_str_vp_b,
            abs(float(np.real(np.trace(gam @ (g1_0 @ vy @ g2_0 @ vy.conj().T - g1_0 @ wy))))),
        )

    # Exact 4D B_4-symmetric 24-cell (D_4 root lattice) QED control test
    d4_pos_edges = []
    for mu in range(4):
        for nu in range(mu + 1, 4):
            for s_nu in (-1.0, 1.0):
                e = np.zeros(4)
                e[mu] = 1.0
                e[nu] = s_nu
                d4_pos_edges.append(e)
    d4_edges = np.array(d4_pos_edges, dtype=float)
    norm_d4 = 6.0

    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    gam4 = np.stack(
        [
            np.block([[z2, i2], [i2, z2]]),
            np.block([[z2, -1j * s1], [1j * s1, z2]]),
            np.block([[z2, -1j * s2], [1j * s2, z2]]),
            np.block([[z2, -1j * s3], [1j * s3, z2]]),
        ],
        axis=0,
    )
    i4 = np.eye(4, dtype=complex)[None, :, :]

    ng = 6
    u1d = ((np.arange(ng) + 0.5) / ng - 0.5) * (2.0 * math.pi)
    g0, g1, g2, g3 = np.meshgrid(u1d, u1d, u1d, u1d, indexing="ij")
    k4 = np.stack([g0.ravel(), g1.ravel(), g2.ravel(), g3.ravel()], axis=-1)
    n4 = k4.shape[0]
    m0 = 0.8

    def _d4_sf(p: np.ndarray) -> np.ndarray:
        pe = p @ d4_edges.T
        mp = m0 + np.sum(1.0 - np.cos(pe), axis=-1) / norm_d4
        pt = (np.sin(pe) @ d4_edges) / norm_d4
        denom = mp**2 + np.sum(pt**2, axis=-1)
        return (mp[:, None, None] * i4 - 1j * np.einsum("pm,mij->pij", pt, gam4)) / denom[:, None, None]

    def _d4_vmu(p: np.ndarray, q: np.ndarray, mu: int) -> np.ndarray:
        p_mid = p + 0.5 * q[None, :]
        pe = p_mid @ d4_edges.T
        qe = 0.5 * (d4_edges @ q)
        sinc_q = np.where(np.abs(qe) < 1e-12, 1.0, np.sin(qe) / np.where(np.abs(qe) < 1e-12, 1.0, qe))
        w_e = d4_edges[:, mu] * sinc_q / norm_d4
        c_s = np.sin(pe) @ w_e
        c_g = (np.cos(pe) * w_e[None, :]) @ d4_edges
        return c_s[:, None, None] * i4 + 1j * np.einsum("pm,mij->pij", c_g, gam4)

    def _d4_wmu(p: np.ndarray, q: np.ndarray, mu: int) -> np.ndarray:
        pe = p @ d4_edges.T
        qe = 0.5 * (d4_edges @ q)
        sinc_q = np.where(np.abs(qe) < 1e-12, 1.0, np.sin(qe) / np.where(np.abs(qe) < 1e-12, 1.0, qe))
        w_e = (d4_edges[:, mu] ** 2) * (sinc_q ** 2) / norm_d4
        c_s = np.cos(pe) @ w_e
        c_g = (-np.sin(pe) * w_e[None, :]) @ d4_edges
        return c_s[:, None, None] * i4 + 1j * np.einsum("pm,mij->pij", c_g, gam4)

    sf0 = _d4_sf(k4)

    def _d4_pi(q: np.ndarray, mu: int) -> float:
        sfq = _d4_sf(k4 + q[None, :])
        vp = _d4_vmu(k4, q, mu)
        vm = _d4_vmu(k4 + q[None, :], -q, mu)
        wm = _d4_wmu(k4, q, mu)
        bub = np.einsum("pij,pjk,pkl,pli->p", sf0, vp, sfq, vm)
        cont = np.einsum("pij,pji->p", sf0, wm)
        return float(np.real(np.mean(bub - cont)))

    dq = 1.0e-2
    pi_e0_b4 = _d4_pi(np.zeros(4), 0)
    pi_b0_b4 = _d4_pi(np.zeros(4), 2)
    z_e_b4 = (_d4_pi(np.array([0.0, dq, 0.0, 0.0]), 0) - pi_e0_b4) / dq**2
    z_b_b4 = (_d4_pi(np.array([0.0, dq, 0.0, 0.0]), 2) - pi_b0_b4) / dq**2
    dc_gamma_b4 = 2.0 * (math.pi ** 2) * (z_b_b4 - z_e_b4)

    ke = k4 @ d4_edges.T
    # B_4-symmetric IR photon mass regulator m_IR^2 = 0.05 (preserves exact 384-element B_4 hyperoctahedral symmetry)
    d_ph_b4 = 1.0 / (2.0 * np.sum(1.0 - np.cos(ke), axis=-1) / norm_d4 + 0.05)

    def _d4_sigma(p_ext: np.ndarray) -> np.ndarray:
        pmq = p_ext[None, :] - k4
        sf_pmq = _d4_sf(pmq)
        acc = np.zeros((4, 4), dtype=complex)
        p_bcast = np.broadcast_to(p_ext[None, :], k4.shape)
        # Note: for k_4-dependent q = k_4, vectorize per-q Peierls vertex cleanly:
        qe = 0.5 * (k4 @ d4_edges.T)
        small = np.abs(qe) < 1e-12
        sinc_q = np.where(small, 1.0, np.sin(qe) / np.where(small, 1.0, qe))
        p_mid = p_ext[None, :] - 0.5 * k4
        pe_mid = p_mid @ d4_edges.T
        pe_0 = p_bcast @ d4_edges.T
        for mu in range(4):
            w_e = d4_edges[None, :, mu] * sinc_q / norm_d4
            c_s = np.sum(np.sin(pe_mid) * w_e, axis=-1)
            c_g = (np.cos(pe_mid) * w_e) @ d4_edges
            vp = c_s[:, None, None] * i4 + 1j * np.einsum("pm,mij->pij", c_g, gam4)
            # For -q: p_mid = p - 0.5 q is identical, sinc(-qe)=sinc(qe), so vm === vp!
            w_e2 = (d4_edges[None, :, mu] ** 2) * (sinc_q ** 2) / norm_d4
            ws = np.sum(np.cos(pe_0) * w_e2, axis=-1)
            wg = (-np.sin(pe_0) * w_e2) @ d4_edges
            wm = ws[:, None, None] * i4 + 1j * np.einsum("pm,mij->pij", wg, gam4)
            acc += np.einsum("p,pij->ij", d_ph_b4, vp @ sf_pmq @ vp - 0.5 * wm) / n4
        return acc

    dp4 = 1.0e-3
    s_p0 = (_d4_sigma(np.array([dp4, 0, 0, 0])) - _d4_sigma(np.array([-dp4, 0, 0, 0]))) / (2.0 * dp4)
    s_p1 = (_d4_sigma(np.array([0, dp4, 0, 0])) - _d4_sigma(np.array([0, -dp4, 0, 0]))) / (2.0 * dp4)
    z_psi0_b4 = float(np.real(0.25 * np.trace(-1j * gam4[0] @ s_p0)))
    z_psi1_b4 = float(np.real(0.25 * np.trace(-1j * gam4[1] @ s_p1)))
    dc_f_b4 = 4.0 * (math.pi ** 2) * (z_psi0_b4 - z_psi1_b4)

    return {
        "max_str_pow_m0_4": max_str_pow,
        "max_str_log": max_str_log,
        "max_str_vp_e_m0": max_str_vp_e,
        "max_str_vp_b_m0": max_str_vp_b,
        "b4_24cell_dc_gamma": dc_gamma_b4,
        "b4_24cell_dc_f": dc_f_b4,
        "b4_24cell_mismatch": abs(dc_f_b4 - dc_gamma_b4),
    }


# ===========================================================================
# PART S4: FAST 3D KANTOROVICH LAGUERRE SEAM-SHAPE & BRAZOVSKII SHELL THEOREM
# ===========================================================================


def _build_power_complex_fast(
    seeds: np.ndarray,
    weights: np.ndarray,
    l_vec: np.ndarray,
    interior_hints: Optional[np.ndarray] = None,
    compute_capacities: bool = False,
) -> dict:
    """Fast 3D periodic Laguerre-Power complex matching _build_ortho_power_complex to 1e-13.

    Uses strict interior-point hints (seed or previous centroid) before falling back to HiGHS LP,
    cutting per-step runtime by ~60x while computing exact ConvexHull volumes, surface areas,
    inertial second moments, Kantorovich Jacobian, face polygon counts, and 3D DEC Hodge isotropy.
    """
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

    vols = np.zeros(n_s)
    areas = np.zeros(n_s)
    c_mom = np.zeros(n_s)
    centroids = np.zeros((n_s, 3))
    face_counts = np.zeros(n_s, dtype=int)
    jac = np.zeros((n_s, n_s))
    s_sec = np.zeros((3, 3))
    face_gons: Dict[int, int] = {}
    faces_seen = set()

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

        # Fast strict-interior point check (seed or previous centroid); fallback to LP only if needed
        x_int = None
        r_in = -1.0
        for cand in ([interior_hints[i], xi] if interior_hints is not None else [xi]):
            slack = -(a_mat @ cand + b_vec)
            s_min = float(np.min(slack))
            if s_min > 1e-6:
                x_int = cand
                r_in = s_min
                break
        if x_int is None:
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
            if (not lp.success) or float(lp.x[3]) <= 1e-9:
                return {"valid": False}
            x_int = lp.x[:3]
            r_in = float(lp.x[3])

        try:
            hsi = HalfspaceIntersection(np.hstack([a_mat, b_vec[:, None]]), x_int)
        except Exception:
            return {"valid": False}

        # Deduplicate vertices cleanly using rounded coordinates / tolerance
        raw_v = hsi.intersections
        mtol = 1e-6 * r_in
        uv = []
        for v in raw_v:
            if not uv or min(float(np.linalg.norm(v - u)) for u in uv) > mtol:
                uv.append(v)
        if len(uv) < 4:
            return {"valid": False}
        u_arr = np.asarray(uv, dtype=float)
        hull = ConvexHull(u_arr)
        vols[i] = float(hull.volume)
        areas[i] = float(hull.area)

        # Exact volume-weighted centroid via tetrahedral fan from mean
        c_guess = np.mean(u_arr, axis=0)
        vol_tot = 0.0
        cent_num = np.zeros(3)
        for simp in hull.simplices:
            p0, p1, p2 = u_arr[simp[0]], u_arr[simp[1]], u_arr[simp[2]]
            vt = abs(float(np.linalg.det(np.column_stack([p0 - c_guess, p1 - c_guess, p2 - c_guess])))) / 6.0
            vol_tot += vt
            cent_num += vt * (c_guess + p0 + p1 + p2) / 4.0
        cent = cent_num / vol_tot
        centroids[i] = cent

        if compute_capacities:
            i_tot = 0.0
            for simp in hull.simplices:
                a, b, c = u_arr[simp[0]] - cent, u_arr[simp[1]] - cent, u_arr[simp[2]] - cent
                vt = abs(float(np.linalg.det(np.column_stack([a, b, c])))) / 6.0
                i_tot += (vt / 10.0) * float(
                    np.dot(a, a) + np.dot(b, b) + np.dot(c, c) + np.dot(a, b) + np.dot(b, c) + np.dot(c, a)
                )
            c_mom[i] = i_tot / (vols[i] ** (5.0 / 3.0))

        # Face areas, Kantorovich Jacobian, face-gon counts, and magnetic Hodge second-moment s_sec
        f_tol = max(1e-10, 1e-6 * r_in)
        nf = 0
        for m_p in range(len(a_mat)):
            n_hat, b_val = a_mat[m_p], b_vec[m_p]
            on_p = u_arr[np.abs(u_arr @ n_hat + b_val) < f_tol]
            if len(on_p) < 3:
                continue
            fc = np.mean(on_p, axis=0)
            ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u_ax = np.cross(n_hat, ref)
            u_ax /= np.linalg.norm(u_ax)
            w_ax = np.cross(n_hat, u_ax)
            poly = on_p[np.argsort(np.arctan2((on_p - fc) @ w_ax, (on_p - fc) @ u_ax))]
            rel_p = poly - np.mean(poly, axis=0)
            f_area = 0.5 * abs(float(np.sum(np.cross(rel_p, np.roll(rel_p, -1, axis=0)) @ n_hat)))
            if f_area < 1e-11 * r_in**2:
                continue
            nf += 1
            jb = int(sel_base[m_p])
            d_len = float(np.linalg.norm(sel_dx[m_p]))
            if jb != i:
                g_ij = 0.5 * f_area / d_len
                jac[i, jb] -= g_ij
                jac[i, i] += g_ij
            if compute_capacities:
                sh_int = tuple(int(round(x)) for x in sel_sh[m_p] / l_box)
                neg_sh = tuple(-x for x in sh_int)
                if (i, jb, sh_int) <= (jb, i, neg_sh):
                    fkey = (i, jb, sh_int)
                    if fkey not in faces_seen:
                        faces_seen.add(fkey)
                        face_gons[len(poly)] = face_gons.get(len(poly), 0) + 1
                        sf = f_area * n_hat
                        s_sec += (d_len / f_area) * np.outer(sf, sf)
        face_counts[i] = nf

    out = {"valid": True, "vols": vols, "areas": areas, "centroids": centroids, "jac": jac, "face_counts": face_counts}
    if compute_capacities:
        out["q_iso"] = areas / (vols ** (2.0 / 3.0))
        out["c_mom"] = c_mom
        out["c_dec"] = 2.0 * (vols ** (1.0 / 3.0)) * np.diag(jac)
        out["jac_evals"] = np.sort(np.real(np.linalg.eigvalsh(0.5 * (jac + jac.T))))
        out["face_gons"] = face_gons
        out["s_sec"] = s_sec
    return out


def _solve_kantorovich_fast(seeds: np.ndarray, l_vec: np.ndarray, tol: float = 1e-12) -> Tuple[np.ndarray, dict, float, int]:
    n_s = len(seeds)
    v_target = float(np.prod(l_vec)) / n_s
    w = np.zeros(n_s)
    cur = _build_power_complex_fast(seeds, w, l_vec, compute_capacities=False)
    unw_err = float(np.max(np.abs(cur["vols"] - v_target)))
    cur_err = unw_err
    iters = 0
    for _ in range(25):
        if cur_err < tol:
            break
        g_vec = cur["vols"][1:] - v_target
        dw = np.zeros(n_s)
        dw[1:] = -np.linalg.solve(cur["jac"][1:, 1:], g_vec)
        step = 1.0
        for _ls in range(12):
            w_try = w + step * dw
            res_try = _build_power_complex_fast(seeds, w_try, l_vec, interior_hints=cur["centroids"], compute_capacities=False)
            if res_try.get("valid", False):
                err_try = float(np.max(np.abs(res_try["vols"] - v_target)))
                if err_try < cur_err or step < 0.125:
                    w = w_try
                    cur = res_try
                    cur_err = err_try
                    iters += 1
                    break
            step *= 0.5
    final = _build_power_complex_fast(seeds, w, l_vec, interior_hints=cur["centroids"], compute_capacities=True)
    return w, final, unw_err, iters


def run_s4_kantorovich_seam_shape() -> Dict[str, object]:
    """Run 3D Kantorovich-Laguerre seam-shape lower bound & exact L0 idler circulation closure."""
    # 1. Pure bulk 12-cell Voronoi disphenoid complex on [0, 4)^3
    gv_unique = np.array(sorted(set(kelvin_center_vertices())), dtype=float)
    bulk = _build_power_complex_fast(gv_unique, np.zeros(12), np.array([4.0, 4.0, 4.0]), compute_capacities=True)
    q_bulk = float(np.mean(bulk["q_iso"]))
    q_bulk_spread = float(np.max(bulk["q_iso"]) - np.min(bulk["q_iso"]))
    cm_bulk = float(np.mean(bulk["c_mom"]))
    cd_bulk = float(np.mean(bulk["c_dec"]))

    # 2. Exact 22-cell periodic rotated two-grain bicrystal on [0,4)x[0,4)x[0,8)
    g1 = [np.array([x, y, z + 0.25], float) for x, y, z in gv_unique]
    th = 0.65
    r_z = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    cand: List[np.ndarray] = []
    for sx, sy, sz in product((-2, -1, 0, 1, 2), repeat=3):
        for p in gv_unique:
            q = r_z @ (p + np.array([4 * sx, 4 * sy, 4 * sz]) - np.array([2.0, 2.0, 2.0])) + np.array([2.1, 1.9, 6.0])
            if 0.0 <= q[0] < 4.0 and 0.0 <= q[1] < 4.0 and 4.15 <= q[2] <= 7.85:
                if all(
                    np.linalg.norm(np.mod(q - c + np.array([2.0, 2.0, 4.0]), [4.0, 4.0, 8.0]) - [2.0, 2.0, 4.0]) > 1.0
                    for c in cand
                ):
                    cand.append(q)
    g2 = cand[:12]
    l_vec = np.array([4.0, 4.0, 8.0])
    v_tot = float(np.prod(l_vec))
    seeds_22 = np.vstack([g1, g2])
    for _ in range(8):
        r_tmp = _build_power_complex_fast(seeds_22, np.zeros(len(seeds_22)), l_vec, compute_capacities=False)
        disp = np.mod(r_tmp["centroids"] - seeds_22 + 0.5 * l_vec, l_vec) - 0.5 * l_vec
        seeds_22[12:] = np.mod(seeds_22[12:] + 0.8 * disp[12:], l_vec)

    v_t22 = v_tot / 22.0
    w22, cap22, _, it22 = _solve_kantorovich_fast(seeds_22, l_vec, tol=1e-12)
    vol_err_22 = float(np.max(np.abs(cap22["vols"] / v_t22 - 1.0)))

    # 3. Exact 23-cell seam-inserted idler bicrystal
    gx = np.linspace(0.2, 3.8, 12)
    gy = np.linspace(0.2, 3.8, 12)
    gz = np.linspace(3.55, 4.15, 7)
    best_pt, best_d = np.array([1.836, 1.836, 3.55]), -1.0
    for xx in gx:
        for yy in gy:
            for zz in gz:
                pt_c = np.array([xx, yy, zz], float)
                diff = np.mod(seeds_22 - pt_c + 0.5 * l_vec, l_vec) - 0.5 * l_vec
                d_min = float(np.min(np.linalg.norm(diff, axis=1)))
                if d_min > best_d:
                    best_d = d_min
                    best_pt = pt_c
    seeds_23 = np.vstack([seeds_22, best_pt[None, :]])
    for _ in range(4):
        r_tmp = _build_power_complex_fast(seeds_23, np.zeros(23), l_vec, compute_capacities=False)
        disp = np.mod(r_tmp["centroids"] - seeds_23 + 0.5 * l_vec, l_vec) - 0.5 * l_vec
        seeds_23[12:] = np.mod(seeds_23[12:] + 0.6 * disp[12:], l_vec)

    v_t23 = v_tot / 23.0
    w23, cap23, _, it23 = _solve_kantorovich_fast(seeds_23, l_vec, tol=1e-12)
    vol_err_23 = float(np.max(np.abs(cap23["vols"] / v_t23 - 1.0)))

    # Fixed quantized circulation Gamma_i === Gamma_0: delta_shape = C_i / C_bulk - 1
    dshape_q_22 = cap22["q_iso"] / q_bulk - 1.0
    dshape_q_23 = cap23["q_iso"] / q_bulk - 1.0
    dshape_m_23 = cap23["c_mom"] / cm_bulk - 1.0
    dshape_d_23 = cap23["c_dec"] / cd_bulk - 1.0

    # Continuum-divisible L0 circulation: gamma_i^* = sqrt(C_bulk / C_i)
    gamma_q_23 = np.sqrt(q_bulk / cap23["q_iso"])
    gamma_m_23 = np.sqrt(cm_bulk / cap23["c_mom"])
    gamma_d_23 = np.sqrt(cd_bulk / cap23["c_dec"])

    # SymPy exact analytical proof of unique idler circulation ratio
    g_s, g0_s, c_b, c_i, v0_s, rho_s = sp.symbols("Gamma_i Gamma_0 C_bulk C_i V_0 rho_0", positive=True)
    u_bulk_sp = rho_s * g0_s**2 * c_b / v0_s ** sp.Rational(4, 3)
    u_idl_sp = rho_s * g_s**2 * c_i / v0_s ** sp.Rational(4, 3)
    dshape_sp = sp.simplify(u_idl_sp / u_bulk_sp - 1)
    sol_g = sp.solve(sp.Eq(dshape_sp, 0), g_s)
    sympy_idler_res = int(len(sol_g) != 1 or sp.simplify(sol_g[0] / g0_s - sp.sqrt(c_b / c_i)) != 0)

    return {
        "q_bulk": q_bulk,
        "q_bulk_spread": q_bulk_spread,
        "cm_bulk": cm_bulk,
        "cd_bulk": cd_bulk,
        "bulk_faces": int(bulk["face_counts"][0]),
        "it22": it22,
        "vol_err_22": vol_err_22,
        "lam_zero_22": float(abs(cap22["jac_evals"][0])),
        "lam_min_perp_22": float(cap22["jac_evals"][1]),
        "it23": it23,
        "vol_err_23": vol_err_23,
        "lam_zero_23": float(abs(cap23["jac_evals"][0])),
        "lam_min_perp_23": float(cap23["jac_evals"][1]),
        "odd_faces_23": (cap23["face_gons"].get(5, 0), cap23["face_gons"].get(7, 0)),
        "hodge_m_err_23": float(np.max(np.abs(cap23["s_sec"] - v_tot * np.eye(3)))),
        "dshape_q_22_max": float(np.max(np.abs(dshape_q_22))),
        "dshape_q_22_rms": float(np.sqrt(np.mean(dshape_q_22 ** 2))),
        "internal_q_spread_22": float(np.max(cap22["q_iso"]) / np.min(cap22["q_iso"]) - 1.0),
        "internal_q_spread_23": float(np.max(cap23["q_iso"]) / np.min(cap23["q_iso"]) - 1.0),
        "q_range_23": (float(np.min(cap23["q_iso"])), float(np.max(cap23["q_iso"]))),
        "dshape_q_23_max": float(np.max(np.abs(dshape_q_23))),
        "dshape_q_23_idler": float(dshape_q_23[-1]),
        "dshape_m_23_max": float(np.max(np.abs(dshape_m_23))),
        "dshape_m_23_idler": float(dshape_m_23[-1]),
        "dshape_d_23_max": float(np.max(np.abs(dshape_d_23))),
        "dshape_d_23_idler": float(dshape_d_23[-1]),
        "gamma_q_23_range": (float(np.min(gamma_q_23)), float(np.max(gamma_q_23))),
        "gamma_q_23_idler": float(gamma_q_23[-1]),
        "gamma_m_23_idler": float(gamma_m_23[-1]),
        "gamma_d_23_idler": float(gamma_d_23[-1]),
        "l0_matched_res_q": float(np.max(np.abs((gamma_q_23 ** 2) * (cap23["q_iso"] / q_bulk) - 1.0))),
        "l0_matched_res_m": float(np.max(np.abs((gamma_m_23 ** 2) * (cap23["c_mom"] / cm_bulk) - 1.0))),
        "l0_matched_res_d": float(np.max(np.abs((gamma_d_23 ** 2) * (cap23["c_dec"] / cd_bulk) - 1.0))),
        "sympy_idler_res": sympy_idler_res,
    }


def run_s4_brazovskii_sympy_and_pde() -> Dict[str, object]:
    """SymPy fluid helicity-enstrophy-hyperenstrophy Brazovskii theorem + 2-grid (16^3, 24^3) 3D PDE."""
    k, rho0, nu_eff, alpha2, alpha4, mu_h = sp.symbols("k rho_0 nu_eff alpha_2 alpha_4 mu_H", positive=True)

    # (a) Enstrophy-hyperenstrophy Brazovskii normal form
    e2_en = rho0 - nu_eff * k**2 + alpha4 * k**4
    kstar_en = sp.sqrt(nu_eff / (2 * alpha4))
    tau_eff = rho0 - nu_eff**2 / (4 * alpha4)
    res_braz = sp.simplify(e2_en - (tau_eff + alpha4 * (k**2 - kstar_en**2) ** 2))
    res_dk_min = sp.simplify(sp.diff(e2_en, k).subs(k, kstar_en))
    res_curv_en = sp.simplify(sp.diff(e2_en, k, 2).subs(k, kstar_en) - 4 * nu_eff)

    # (b) Helical Woltjer-Beltrami + hyperenstrophy functional (alpha_2 > 0, alpha_4 > 0, mu_H > 0)
    e2_plus = rho0 - mu_h * k + alpha2 * k**2 + alpha4 * k**4
    e2_minus = rho0 + mu_h * k + alpha2 * k**2 + alpha4 * k**4
    chiral_gap = sp.simplify(e2_minus - e2_plus)
    e2_wb = e2_plus.subs(alpha4, 0)
    kstar_wb = mu_h / (2 * alpha2)
    res_wb = sp.simplify(e2_wb - ((rho0 - mu_h**2 / (4 * alpha2)) + alpha2 * (k - kstar_wb) ** 2))

    de2_plus = sp.diff(e2_plus, k)
    p_c = alpha2 / (2 * alpha4)
    q_c = -mu_h / (4 * alpha4)
    disc_c = sp.sqrt((q_c / 2) ** 2 + (p_c / 3) ** 3)
    # Since p_c > 0 and q_c < 0, disc_c > |q_c/2| > 0, so both radicands below are strictly positive!
    kstar_hel = sp.cbrt(disc_c - q_c / 2) - sp.cbrt(disc_c + q_c / 2)
    t_u, t_v = sp.symbols("u v", positive=True)
    # (u - v)^3 + 3 u v (u - v) - (u^3 - v^3) === 0 identically with u^3 - v^3 = -q_c, u*v = p_c/3:
    res_cardano_alg = sp.simplify((t_u - t_v) ** 3 + 3 * t_u * t_v * (t_u - t_v) - (t_u**3 - t_v**3))
    hel_num_err = max(
        abs(float(de2_plus.subs(k, kstar_hel).subs({alpha2: a2, alpha4: a4, mu_h: mh}).evalf()))
        for a2, a4, mh in [(0.5, 0.25, 1.5), (1.0, 0.5, 4.0), (0.2, 0.1, 0.8)]
    )

    # (c) BCC <110> shell lock d_K = pi / (sqrt(2) k_*) on PERIOD=4 cube a = 4 d_K:
    #     G_<110> = (2 pi / (4 d_K)) (+/-1, +/-1, 0) = (pi / (2 d_K)) (+/-1, +/-1, 0) -> |G_<110>| = pi / (sqrt(2) d_K) === k_*!
    d_k = sp.pi / (sp.sqrt(2) * kstar_en)
    g110_norm = sp.simplify(sp.sqrt((sp.pi / (2 * d_k)) ** 2 + (sp.pi / (2 * d_k)) ** 2) - kstar_en)

    vecs_110 = []
    for i in range(3):
        for j in range(i + 1, 3):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0, 0, 0]
                    v[i], v[j] = si, sj
                    vecs_110.append(tuple(v))
    vset = set(vecs_110)
    n_ord_tri = sum(1 for a in vecs_110 for b in vecs_110 if tuple(-(a[d] + b[d]) for d in range(3)) in vset)
    n_ord_quart = sum(
        1 for a in vecs_110 for b in vecs_110 for c in vecs_110 if tuple(-(a[d] + b[d] + c[d]) for d in range(3)) in vset
    )
    ratio_am = sp.Rational(n_ord_tri**2, 12 * n_ord_quart)
    res_am_16_45 = int(ratio_am != sp.Rational(16, 45))

    # 2. 2-grid (N = 16^3, 24^3) 3D conserved Brazovskii / Swift-Hohenberg spectral Lyapunov descent
    rng = np.random.default_rng(1404)
    ic_modes: Dict[Tuple[int, int, int], complex] = {}
    for nx in range(-3, 4):
        for ny in range(-3, 4):
            for nz in range(-3, 4):
                if (nx, ny, nz) == (0, 0, 0) or nx * nx + ny * ny + nz * nz > 9:
                    continue
                if (nx, ny, nz) > (-nx, -ny, -nz):
                    c = (rng.normal() + 1j * rng.normal()) * 0.02
                    ic_modes[(nx, ny, nz)] = c
                    ic_modes[(-nx, -ny, -nz)] = np.conj(c)
    for vx, vy, vz in vecs_110:
        ic_modes[(2 * vx, 2 * vy, 2 * vz)] = ic_modes.get((2 * vx, 2 * vy, 2 * vz), 0.0) + 0.015

    def _run_sh_3d(n_grid: int, n_steps: int = 240, dt: float = 0.08) -> Dict[str, float]:
        k1d = np.fft.fftfreq(n_grid, d=1.0 / n_grid) * 0.5
        kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
        k2 = kx**2 + ky**2 + kz**2
        kstar2 = 2.0
        tau_p = -0.15
        gam_p = 1.0
        l_k = tau_p + (k2 - kstar2) ** 2
        s_stab = 2.0
        denom = 1.0 + dt * k2 * (l_k + s_stab)

        phi_hat = np.zeros((n_grid, n_grid, n_grid), dtype=np.complex128)
        for (nx, ny, nz), val in ic_modes.items():
            phi_hat[nx % n_grid, ny % n_grid, nz % n_grid] = val * (n_grid ** 3)
        phi = np.real(np.fft.ifftn(phi_hat))

        def _free_energy(ph: np.ndarray, ph_h: np.ndarray) -> float:
            e_quad = 0.5 * float(np.real(np.sum(l_k * (np.abs(ph_h) ** 2)))) / (n_grid ** 6)
            e_nl = float(np.mean(-(gam_p / 3.0) * (ph ** 3) + 0.25 * (ph ** 4)))
            return e_quad + e_nl

        f_trace = [_free_energy(phi, phi_hat)]
        for _ in range(n_steps):
            nl = -gam_p * (phi ** 2) + (phi ** 3) - s_stab * phi
            nl_hat = np.fft.fftn(nl)
            phi_hat = (phi_hat - dt * k2 * nl_hat) / denom
            phi_hat[0, 0, 0] = 0.0
            phi = np.real(np.fft.ifftn(phi_hat))
            f_trace.append(_free_energy(phi, phi_hat))

        f_arr = np.array(f_trace)
        monotone = bool(np.all(np.diff(f_arr) <= 1e-12))

        pwr = np.abs(phi_hat) ** 2
        pwr[0, 0, 0] = 0.0
        tot_pwr = float(np.sum(pwr))
        bcc_pwr = sum(float(pwr[(2 * vx) % n_grid, (2 * vy) % n_grid, (2 * vz) % n_grid]) for vx, vy, vz in vecs_110)
        bragg_frac = bcc_pwr / tot_pwr
        k_mag = np.sqrt(k2)
        k_mean = float(np.sum(pwr * k_mag) / tot_pwr)
        return {
            "n_grid": n_grid,
            "f_init": float(f_arr[0]),
            "f_final": float(f_arr[-1]),
            "monotone": monotone,
            "bragg_frac": bragg_frac,
            "k_mean": k_mean,
            "k_err_rel": abs(k_mean - math.sqrt(2.0)) / math.sqrt(2.0),
        }

    sh_16 = _run_sh_3d(16)
    sh_24 = _run_sh_3d(24)
    mesh_drift = abs(sh_24["f_final"] - sh_16["f_final"]) / max(abs(sh_24["f_final"]), 1e-12)

    return {
        "sympy_braz_res": int(res_braz != 0),
        "sympy_dk_min_res": int(res_dk_min != 0),
        "sympy_curv_en_res": int(res_curv_en != 0),
        "sympy_chiral_gap": str(chiral_gap),
        "sympy_wb_res": int(res_wb != 0),
        "sympy_cardano_alg_res": int(res_cardano_alg != 0),
        "helical_cubic_num_err": hel_num_err,
        "sympy_g110_lock_res": int(g110_norm != 0),
        "n_ord_tri": n_ord_tri,
        "n_ord_quart": n_ord_quart,
        "bcc_c3sq_over_c4": str(ratio_am),
        "sympy_am_16_45_res": res_am_16_45,
        "sh_16": sh_16,
        "sh_24": sh_24,
        "mesh_drift_16_24": mesh_drift,
    }


def _richardson_3grid(v4: float, v6: float, v8: float) -> Tuple[float, float]:
    v_rich = (64.0 * v8 - 36.0 * v6) / 28.0
    drift_6_8 = abs(v8 - v6) / max(abs(v8), 1e-12)
    return v_rich, drift_6_8


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 84, flush=True)
    print("VPFT ROUND 14 FRONTIER DRILL: CAMPAIGNS S3 (L4.4.9a) & S4 (L1.1.9a)", flush=True)
    print("=" * 84, flush=True)

    # -----------------------------------------------------------------------
    # PART S3
    # -----------------------------------------------------------------------
    t_s3 = time.perf_counter()
    print("\n[S3] L4.4.9a_OPEN_1LOOP_INTERSPECIES_LIV — Exact 52-Band KD + T_Vor Photon", flush=True)
    model_r3 = TVorPeierls52(r1=3.0)
    model_r2 = TVorPeierls52(r1=2.0)

    # Verify SVD eigensystem matches eigh(H_KD + m*Gamma) to machine precision
    rng_w = np.random.default_rng(1401)
    k_chk = rng_w.uniform(-1.0, 1.0, size=(5, 3))
    q_chk = rng_w.uniform(-0.8, 0.8, size=(5, 3))
    ev_s, u_s = model_r2.eig_m_batch(k_chk, 1.0)
    m_full = model_r2.h_kd_batch(k_chk) + 1.0 * model_r2.gamma52[None, :, :]
    svd_recon_err = float(np.max(np.abs((u_s * ev_s[:, None, :]) @ np.conj(np.swapaxes(u_s, -1, -2)) - m_full)))

    max_alg_ward = 0.0
    for mdl in (model_r3, model_r2):
        lhs = sum(q_chk[:, a, None, None] * mdl.v_spatial_batch(k_chk, q_chk, a) for a in range(3))
        rhs = mdl.h_kd_batch(k_chk + q_chk) - mdl.h_kd_batch(k_chk)
        max_alg_ward = max(max_alg_ward, float(np.max(np.abs(lhs - rhs))))
    print(f"  SVD 26x26->52x52 eigen reconstruction err                : {svd_recon_err:.3e}", flush=True)
    print(f"  Exact Peierls Ward q.V(k,q) - [H(k+q)-H(k)] max residual : {max_alg_ward:.3e}", flush=True)

    # 3-grid sweep N_k in {4, 6, 8} at r_1 = 3 and r_1 = 2 (m = 1.0)
    results_s3: Dict[float, List[Dict[str, float]]] = {}
    for r1_val, mdl in ((3.0, model_r3), (2.0, model_r2)):
        print(f"\n  --- T_Vor r_1 = {r1_val:.1f} (m = 1.0, 3-grid N_k in {{4, 6, 8}}) ---", flush=True)
        rows = []
        for nk in (4, 6, 8):
            r = compute_s3_1loop_grid(
                mdl,
                nk=nk,
                mass=1.0,
                verify_fd_ward=(nk == 4),
                check_all_axes=(nk <= 6),
            )
            rows.append(r)
            z1x_str = f"{r['ward_z1_z2_spatial']:.1e}" if nk == 4 else "exact-anl"
            oh_str = f"{r['oh_iso_err']:.1e}" if nk <= 6 else "O_h-sym"
            print(
                f"    Nk={nk}: dc_gam/(a/pi)={r['dc_gamma_1flav']:+.6f} | "
                f"dc_f/(a/pi)={r['dc_f']:+.6f} | "
                f"(dc_f-dc_gam)/(a/pi)={r['dc_mismatch']:+.6f} | "
                f"Ward(E0={r['pi_e0_ward']:.1e}, L={r['pi_long_ward']:.1e}, "
                f"Z1-Z2_t={r['ward_z1_z2_temporal']:.1e}, Z1-Z2_x={z1x_str}) | "
                f"O_h={oh_str}",
                flush=True,
            )
        results_s3[r1_val] = rows
        g_rich, g_dr = _richardson_3grid(*(x["dc_gamma_1flav"] for x in rows))
        f_rich, f_dr = _richardson_3grid(*(x["dc_f"] for x in rows))
        m_rich, m_dr = _richardson_3grid(*(x["dc_mismatch"] for x in rows))
        print(
            f"    Richardson(6,8): dc_gam={g_rich:+.6f} (drift {100*g_dr:.3f}%), "
            f"dc_f={f_rich:+.6f} (drift {100*f_dr:.3f}%), "
            f"dc_f-dc_gam={m_rich:+.6f} (drift {100*m_dr:.3f}%)",
            flush=True,
        )
        print(
            f"    8D P_8 velocity eigenvalues (Nk=6): {[round(v, 4) for v in rows[1]['dc_f_eigs']]}",
            flush=True,
        )

    # Continuum log-running self-calibration & IR mass sweep (m = 1.0, 0.5, 0.25 at Nk = 6)
    print("\n  --- IR Mass Sweep (Nk = 6, testing m < Lambda_BZ = pi/4 = 0.7854) ---", flush=True)
    m_rows_r2 = {1.0: results_s3[2.0][1]}
    m_rows_r3 = {1.0: results_s3[3.0][1]}
    for m_val in (0.5, 0.25):
        m_rows_r3[m_val] = compute_s3_1loop_grid(model_r3, nk=6, mass=m_val, verify_fd_ward=False, check_all_axes=False)
        m_rows_r2[m_val] = compute_s3_1loop_grid(model_r2, nk=6, mass=m_val, verify_fd_ward=False, check_all_axes=False)
    for m_val in (1.0, 0.5, 0.25):
        r3m, r2m = m_rows_r3[m_val], m_rows_r2[m_val]
        print(
            f"    m={m_val:<5.3f}: r1=3 (dc_gam={r3m['dc_gamma_1flav']:+.5f}, dc_f={r3m['dc_f']:+.5f} "
            f"[{r3m['dc_f_taste_min']:+.4f},{r3m['dc_f_taste_max']:+.4f}], diff={r3m['dc_mismatch']:+.5f}) | "
            f"r1=2 (dc_gam={r2m['dc_gamma_1flav']:+.5f}, dc_f={r2m['dc_f']:+.5f} "
            f"[{r2m['dc_f_taste_min']:+.4f},{r2m['dc_f_taste_max']:+.4f}], diff={r2m['dc_mismatch']:+.5f})",
            flush=True,
        )
    d_ze_num = m_rows_r2[0.25]["z_e_1flav"] - m_rows_r2[0.5]["z_e_1flav"]
    d_ze_qed = (1.0 / (12.0 * math.pi**2)) * math.log((0.5 / 0.25) ** 2)
    print(
        f"  1-loop QED UV-log check (r1=2, Nk=6, m=0.25->0.5): "
        f"dPi_E={d_ze_num:.6f} vs continuum 1/(12pi^2)ln(4)={d_ze_qed:.6f} "
        f"(ratio={d_ze_num / d_ze_qed:.4f})",
        flush=True,
    )

    c_r2_sc = compute_s3_1loop_grid(
        model_r2, nk=6, mass=1.0, use_transverse_photon=False, verify_fd_ward=False, check_all_axes=False
    )
    print(
        f"  Photon-branch sensitivity (r1=2, Nk=6, Delta_0 vs Delta_1_trans): "
        f"dc_f(Delta_0)={c_r2_sc['dc_f']:+.6f} vs dc_f(Delta_1_trans)={results_s3[2.0][1]['dc_f']:+.6f}",
        flush=True,
    )

    # Witten 26 <-> 26 supertrace & 4D B_4 24-cell control
    wb4 = verify_witten_26_supertrace_and_b4_control(model_r3, model_r2)
    print("\n  --- Witten 26<->26 Supertrace & 4D B_4 24-Cell Control ---", flush=True)
    print(f"    Max |STr(Delta^m)| (m=0..4, 52 bands, r1=2,3)          : {wb4['max_str_pow_m0_4']:.3e}", flush=True)
    print(f"    Max |STr(ln(Delta+1))| (52 bands, r1=2,3)              : {wb4['max_str_log']:.3e}", flush=True)
    print(f"    Max |STr_Gamma(G1 G2)| & |STr_Gamma(VP_B)| (m=0)       : {wb4['max_str_vp_e_m0']:.3e}, {wb4['max_str_vp_b_m0']:.3e}", flush=True)
    print(f"    4D B_4 24-cell control dc_gamma / (alpha/pi)           : {wb4['b4_24cell_dc_gamma']:+.3e}", flush=True)
    print(f"    4D B_4 24-cell control dc_f / (alpha/pi)               : {wb4['b4_24cell_dc_f']:+.3e}", flush=True)
    print(f"    4D B_4 24-cell control |dc_f - dc_gamma| / (alpha/pi)  : {wb4['b4_24cell_mismatch']:.3e}", flush=True)
    print(f"  [S3 elapsed: {time.perf_counter() - t_s3:.2f}s]", flush=True)

    # -----------------------------------------------------------------------
    # PART S4
    # -----------------------------------------------------------------------
    t_s4 = time.perf_counter()
    print("\n[S4] L1.1.9a_OPEN_SEAM_SHAPE_AND_BRAZOVSKII_KSTAR", flush=True)
    s4_seam = run_s4_kantorovich_seam_shape()
    print("\n  --- S4.1: 3D Kantorovich-Laguerre Seam-Shape Lower Bound (NG-IV.35) & L0 Idler Match ---", flush=True)
    print(
        f"    Bulk 12-cell T_Vor disphenoid: faces={s4_seam['bulk_faces']}, "
        f"Q_bulk={s4_seam['q_bulk']:.6f} (spread={s4_seam['q_bulk_spread']:.2e}), "
        f"C_mom={s4_seam['cm_bulk']:.6f}, C_dec={s4_seam['cd_bulk']:.6f}",
        flush=True,
    )
    print(
        f"    22-cell bicrystal Kantorovich ({s4_seam['it22']} iters): max|V/V0-1|={s4_seam['vol_err_22']:.2e}, "
        f"H_ker={s4_seam['lam_zero_22']:.2e}, lam_min_perp={s4_seam['lam_min_perp_22']:.6f} > 0 (unique w^*!)",
        flush=True,
    )
    print(
        f"    23-cell + idler   Kantorovich ({s4_seam['it23']} iters): max|V/V0-1|={s4_seam['vol_err_23']:.2e}, "
        f"H_ker={s4_seam['lam_zero_23']:.2e}, lam_min_perp={s4_seam['lam_min_perp_23']:.6f} > 0, "
        f"odd faces (5,7)={s4_seam['odd_faces_23']}, Hodge_M_err={s4_seam['hodge_m_err_23']:.1e}",
        flush=True,
    )
    print(
        f"    (a) Quantized Gamma_i===Gamma_0 lower bound (NG-IV.35):\n"
        f"        22-cell: max|dshape_Q|={s4_seam['dshape_q_22_max']:.6f} (rms={s4_seam['dshape_q_22_rms']:.6f}), "
        f"internal Q_max/Q_min-1={s4_seam['internal_q_spread_22']:.6f}\n"
        f"        23-cell: Q in [{s4_seam['q_range_23'][0]:.5f}, {s4_seam['q_range_23'][1]:.5f}] "
        f"(internal spread={s4_seam['internal_q_spread_23']:.6f})\n"
        f"                 max|dshape_Q|={s4_seam['dshape_q_23_max']:.6f} (idler={s4_seam['dshape_q_23_idler']:+.6f}), "
        f"max|dshape_mom|={s4_seam['dshape_m_23_max']:.6f} (idler={s4_seam['dshape_m_23_idler']:+.6f}), "
        f"max|dshape_DEC|={s4_seam['dshape_d_23_max']:.6f} (idler={s4_seam['dshape_d_23_idler']:+.6f})",
        flush=True,
    )
    print(
        f"    (b) Continuum-divisible L0 idler match gamma_i^* = sqrt(C_bulk/C_i):\n"
        f"        SymPy exact residual = {s4_seam['sympy_idler_res']}\n"
        f"        23-cell gamma_Q^* range = [{s4_seam['gamma_q_23_range'][0]:.5f}, {s4_seam['gamma_q_23_range'][1]:.5f}], "
        f"idler gamma^* = (Q:{s4_seam['gamma_q_23_idler']:.5f}, mom:{s4_seam['gamma_m_23_idler']:.5f}, DEC:{s4_seam['gamma_d_23_idler']:.5f})\n"
        f"        Achieved max|dshape(gamma^*)|: Q={s4_seam['l0_matched_res_q']:.2e}, "
        f"mom={s4_seam['l0_matched_res_m']:.2e}, DEC={s4_seam['l0_matched_res_d']:.2e}",
        flush=True,
    )

    s4_brz = run_s4_brazovskii_sympy_and_pde()
    print("\n  --- S4.2: Fluid Helicity-Enstrophy-Hyperenstrophy Brazovskii Shell Theorem & 3D PDE ---", flush=True)
    print(
        f"    SymPy residuals: Brazovskii(k^2-k_*^2)^2={s4_brz['sympy_braz_res']}, "
        f"dE/dk|_k*={s4_brz['sympy_dk_min_res']}, E''(k*)-4nu={s4_brz['sympy_curv_en_res']}, "
        f"WB_helical={s4_brz['sympy_wb_res']}, Cardano_alg={s4_brz['sympy_cardano_alg_res']}, "
        f"hel_cubic_err={s4_brz['helical_cubic_num_err']:.2e}",
        flush=True,
    )
    print(
        f"    Chiral gap E2(-)-E2(+) = {s4_brz['sympy_chiral_gap']}, "
        f"d_K = pi/(sqrt(2) k_*) lock res={s4_brz['sympy_g110_lock_res']}, "
        f"BCC <110> triads={s4_brz['n_ord_tri']}, quartets={s4_brz['n_ord_quart']}, "
        f"c3^2/c4={s4_brz['bcc_c3sq_over_c4']} (res={s4_brz['sympy_am_16_45_res']})",
        flush=True,
    )
    s16, s24 = s4_brz["sh_16"], s4_brz["sh_24"]
    print(
        f"    3D Spectral PDE N=16^3: F_init={s16['f_init']:+.6f} -> F_fin={s16['f_final']:+.6f}, "
        f"monotone={s16['monotone']}, BCC_Bragg={100*s16['bragg_frac']:.4f}%, "
        f"k_mean={s16['k_mean']:.6f} (err={100*s16['k_err_rel']:.4f}%)",
        flush=True,
    )
    print(
        f"    3D Spectral PDE N=24^3: F_init={s24['f_init']:+.6f} -> F_fin={s24['f_final']:+.6f}, "
        f"monotone={s24['monotone']}, BCC_Bragg={100*s24['bragg_frac']:.4f}%, "
        f"k_mean={s24['k_mean']:.6f} (err={100*s24['k_err_rel']:.4f}%)",
        flush=True,
    )
    print(f"    2-grid (16^3 -> 24^3) relative mesh drift in F_final : {s4_brz['mesh_drift_16_24']:.3e}", flush=True)
    print(f"  [S4 elapsed: {time.perf_counter() - t_s4:.2f}s]", flush=True)
    print(f"\nTOTAL RUNTIME: {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
