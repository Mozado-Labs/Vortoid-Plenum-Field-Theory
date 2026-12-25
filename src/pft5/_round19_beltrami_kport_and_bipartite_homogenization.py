#!/usr/bin/env python
r"""Round 19 Master Key #1 Production Solver (`_round19_beltrami_kport_and_bipartite_homogenization.py`)
========================================================================================================
Standalone, zero-exploratory-import production module synthesizing the verified Round 19
Master Key #1 results (`L2.2.9_OPEN_KPORT` & `L4.1.9_OPEN_NS_COLLAR`):

  Section 1 (`section1_unpinned_beltrami_triad_and_bipartite_nogo`):
    1.1 Exact Arnold <100> quadratic stability Hessian eigenvalue on the periodic [0, 4)^3
        <110> BCC Beltrami state (k_min = pi/2, k_* = pi/sqrt(2)):
        lambda_Arnold(<100>, s=+1) = k_min (k_min - k_*) = -1.022031 < 0, plus isovortical
        E - H/(2 k_*) eigenvalues and exact linearized 3D Euler spectral growth rate
        max Re(lambda) = +0.417820 > 0.
    1.2 2-grid (24^3 & 32^3) 2/3-dealiased pseudo-spectral 3D nonlinear Euler and Re=200
        Navier-Stokes DNS starting from the identical deterministic divergence-free Fourier
        perturbation, proving catastrophic <100> helical-triad amplification (> 1e4x) and
        <110> Beltrami collapse (< 5% retention).
    1.3 Unpinned bipartite V_+ (+) V_- zero-net-helicity (H_tot = 0) 12-cell array:
        large non-equilibrium Lamb-vector Euler residual ||P_perp(u x w)||/||u x w|| ~ 57.26%
        and rapid staggered-helicity collapse under T=4.0 Euler (<= 25%) and Re=100 NS (<= 0%).

  Section 2 (`section2_confined_disphenoid_homogenization_and_helicity_lock`):
    2.1 Full p = 6..10 exact closed-form H_0(curl, Omega_disp) cap P_p^3 spectral convergence
        on the canonical tetragonal disphenoid Omega_disp (V_cell = 16/3):
        lambda_1^curl * d_K = 4.542088 (p=9->10 drift < 0.15%), driven RT_0 port stiffness
        eta_K^iso(mu) (p=9->10 drift < 0.1%), and exact Arnold coercivity
        lambda_min(I - mu B) = 1 - |mu|/lambda_1^curl > 0 for |mu| < lambda_1^curl.
    2.2 Single-cell 4x4 face-port Gram matrix M_{ab}^{(cell)}(+-mu) exact D_{2d} B_1-irrep
        decomposition (even axial/same-edge entries, odd cross-edge chiral shear
        M_{ab}^{odd} = +-gamma_xy/12), direct cross-check against
        `operator_bank.disphenoid_bipartite_port_4` (< 1e-13), and mirror conjugation
        P_m M(+mu) P_m === M(-mu).
    2.3 12-cell periodic T_Vor (24-port) bipartite V_+ (+) V_- cubic O_h homogenization:
        exact zero 10D internal flux-loop coupling ||K_int^T M_24^{bip} S_24|| < 1e-13,
        exact Voigt = Reuss K_eff^{bip} === eta_K^iso * I_3, exact V_+ <-> V_- spectral
        invariance, isotropic Bloch acoustic dispersion c_sound^2 === 1/eta_K^iso along
        [100], [110], [111], contrasted against uniform single-chirality internal-loop
        softening at 0.6 and 0.8 lambda_1^curl.
    2.4 Bijective Moffatt helicity lock H_cell <-> mu_*:
        exact oddness H(-mu) === -H(+mu), zero 12-cell bipartite net helicity H_tot === 0
        with positive staggered helicity H_stag = 12 |H(mu)|, strict global monotonicity
        min(dH_belt/dmu) >= 2 E_pot = 16/3 > 0 (and polynomial min(dH_poly/dmu) > 0), and
        bijective root inversion mu_*(h_cell) plus L2.2.3 barotropic compensation points.

Imports ONLY stdlib, numpy, scipy, and `from . import operator_bank` (ZERO exploratory
`pft5.*` imports; not eagerly imported in `pft5/__init__.py`).
"""

from __future__ import annotations

from collections import deque
from itertools import permutations, product
import math
import os
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy.fft import irfftn, rfftn
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.spatial import Voronoi

from . import operator_bank


# =============================================================================
# SHARED T_VOR 12-DISPHENOID / 24-PORT GEOMETRY HELPERS
# =============================================================================

PERIOD = 4
_V_REF_DISP = np.array(
    [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 2.0], [2.0, -2.0, 2.0]],
    dtype=float,
)


def _kelvin_center_vertices() -> List[Tuple[int, int, int]]:
    pts = {
        tuple((signs[i] * perm[i]) % PERIOD for i in range(3))
        for perm in set(permutations((0, 1, 2)))
        for signs in product((1, -1), repeat=3)
    }
    return sorted(pts)


def _bipartite_chiralities(verts: List[Tuple[int, int, int]]) -> List[float]:
    adj: List[List[int]] = [[] for _ in range(len(verts))]
    for i, a in enumerate(verts):
        for j in range(i + 1, len(verts)):
            b = verts[j]
            delta = tuple(((b[k] - a[k]) + PERIOD // 2) % PERIOD - PERIOD // 2 for k in range(3))
            if sum(v * v for v in delta) == 2:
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
    assert all(c in (-1, 1) for c in col) and sum(col) == 0
    return [float(c) for c in col]


def _canon_face_shift(
    pts_t: Tuple[Tuple[int, int, int], ...],
) -> Tuple[Tuple[Tuple[int, int, int], ...], np.ndarray]:
    pts_t = tuple(sorted(pts_t))
    p0 = pts_t[0]
    sh = np.array(
        [(p0[0] // PERIOD) * PERIOD, (p0[1] // PERIOD) * PERIOD, (p0[2] // PERIOD) * PERIOD],
        dtype=float,
    )
    canon = tuple((q[0] - int(sh[0]), q[1] - int(sh[1]), q[2] - int(sh[2])) for q in pts_t)
    return canon, sh


def _build_tvor_12cell_24port() -> Dict[str, Any]:
    """Construct the exact 12-disphenoid / 24-port periodic T_Vor mesh in [0, 4)^3."""
    verts = _kelvin_center_vertices()
    chs = _bipartite_chiralities(verts)
    basis = np.asarray(verts, dtype=float)
    shifts = [np.asarray(s, dtype=float) * PERIOD for s in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([basis + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))

    tris: List[Tuple[Tuple[int, int, int], ...]] = []
    tris_d: Dict[Tuple[Tuple[int, int, int], ...], int] = {}
    tets: List[np.ndarray] = []
    for idx in range(orig * 12, (orig + 1) * 12):
        reg = vor.regions[vor.point_region[idx]]
        pts = np.array(
            sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg]),
            dtype=float,
        )
        tets.append(pts)
        for k in range(4):
            tr, _ = _canon_face_shift(tuple(tuple(int(x) for x in pts[j]) for j in range(4) if j != k))
            if tr not in tris_d:
                tris_d[tr] = len(tris)
                tris.append(tr)

    assert len(tets) == 12 and len(tris) == 24
    s24 = np.array(
        [
            0.5
            * np.cross(
                np.array(tr[1], dtype=float) - np.array(tr[0], dtype=float),
                np.array(tr[2], dtype=float) - np.array(tr[0], dtype=float),
            )
            for tr in tris
        ],
        dtype=float,
    )

    c_ref = np.mean(_V_REF_DISP, axis=0)
    cell_info: List[Dict[str, Any]] = []
    axis_counts = [0, 0, 0]
    bipartite_axis_counts = {+1: [0, 0, 0], -1: [0, 0, 0]}

    for ci, pts in enumerate(tets):
        c = np.mean(pts, axis=0)
        long_pairs = [
            (i, j)
            for i in range(4)
            for j in range(i + 1, 4)
            if abs(float(np.linalg.norm(pts[i] - pts[j])) - 4.0) < 1e-8
        ]
        assert len(long_pairs) == 2
        i, j = long_pairs[0]
        k, l = long_pairs[1]
        ex = (pts[j] - pts[i]) / 4.0
        ey = (pts[k] - pts[l]) / 4.0
        ez = (0.5 * (pts[k] + pts[l]) - 0.5 * (pts[i] + pts[j])) / 2.0
        R = np.column_stack([ex, ey, ez])
        det_r = float(np.linalg.det(R))
        assert abs(abs(det_r) - 1.0) < 1e-12
        assert np.max(np.abs(R.T @ R - np.eye(3))) < 1e-12
        v_mapped = c + ((_V_REF_DISP - c_ref) @ R.T)
        for p in v_mapped:
            assert min(float(np.linalg.norm(p - q)) for q in pts) < 1e-10

        z_ax = int(np.argmax(np.abs(ez)))
        axis_counts[z_ax] += 1
        bipartite_axis_counts[int(chs[ci])][z_ax] += 1

        f_ids: List[int] = []
        sgns: List[float] = []
        f_shifts: List[np.ndarray] = []
        for f_loc in range(4):
            sub = [pts[m] for m in range(4) if m != f_loc]
            n_out = 0.5 * np.cross(sub[1] - sub[0], sub[2] - sub[0])
            if np.dot(n_out, pts[f_loc] - sub[0]) > 0.0:
                n_out = -n_out
            tr, sh = _canon_face_shift(tuple(tuple(int(x) for x in q) for q in sub))
            fi = tris_d[tr]
            sgn = 1.0 if np.dot(n_out, s24[fi]) > 0.0 else -1.0
            f_ids.append(fi)
            sgns.append(sgn)
            f_shifts.append(sh)

        cell_info.append(
            {
                "idx": ci,
                "pts": pts,
                "centroid": c,
                "chirality": chs[ci],
                "R": R,
                "detR": det_r,
                "z_axis": z_ax,
                "f_ids": f_ids,
                "sgns": sgns,
                "f_shifts": f_shifts,
            }
        )

    assert axis_counts == [4, 4, 4]
    assert bipartite_axis_counts[+1] == [2, 2, 2] and bipartite_axis_counts[-1] == [2, 2, 2]
    return {
        "verts": verts,
        "chs": chs,
        "tets": tets,
        "tris": tris,
        "s24": s24,
        "cell_info": cell_info,
        "axis_counts": axis_counts,
        "bipartite_axis_counts": bipartite_axis_counts,
    }


# =============================================================================
# SECTION 1: UNPINNED [0, 4)^3 BELTRAMI TRIAD & BIPARTITE NO-GO ENGINE
# =============================================================================


class _PseudoSpectral3DBox:
    """Batched 2/3-dealiased real-FFT pseudo-spectral Euler/NS solver on [0, 4)^3."""

    def __init__(self, n: int, length: float = 4.0) -> None:
        self.n = n
        self.length = length
        self.h = length / n
        self.inv_n3 = 1.0 / (n**3)

        k1 = 2.0 * math.pi * np.fft.fftfreq(n, d=self.h)
        k1_r = 2.0 * math.pi * np.fft.rfftfreq(n, d=self.h)
        n1 = np.round(k1 * length / (2.0 * math.pi)).astype(int)
        n1_r = np.round(k1_r * length / (2.0 * math.pi)).astype(int)

        k1_d = k1.copy()
        k1_d[n // 2] = 0.0
        k1_rd = k1_r.copy()
        k1_rd[-1] = 0.0

        self.kx, self.ky, self.kz = np.meshgrid(k1_d, k1_d, k1_rd, indexing="ij")
        self.nx, self.ny, self.nz = np.meshgrid(n1, n1, n1_r, indexing="ij")
        self.k2 = self.kx**2 + self.ky**2 + self.kz**2
        self.inv_k2 = np.where(self.k2 > 0.0, 1.0 / np.where(self.k2 > 0.0, self.k2, 1.0), 0.0)

        n_cut = (n - 1) // 3
        self.dealias = (
            (np.abs(self.nx) <= n_cut) & (np.abs(self.ny) <= n_cut) & (np.abs(self.nz) <= n_cut)
        ).astype(float)

        w_z = np.full(k1_r.shape, 2.0, dtype=float)
        w_z[0] = 1.0
        if n % 2 == 0:
            w_z[-1] = 1.0
        self.rfft_w = w_z[None, None, :] * (self.inv_n3**2)

        n2 = self.nx**2 + self.ny**2 + self.nz**2
        self.mask_100 = n2 == 1
        self.mask_110 = n2 == 2
        self.mask_111 = n2 == 3

        self._buf_uw_h = np.empty((6, n, n, n // 2 + 1), dtype=np.complex128)
        self._buf_lamb = np.empty((3, n, n, n), dtype=np.float64)
        self._buf_kd = np.empty((n, n, n // 2 + 1), dtype=np.complex128)
        self._ikx = 1j * self.kx
        self._iky = 1j * self.ky
        self._ikz = 1j * self.kz
        self._kx_invk2 = self.kx * self.inv_k2
        self._ky_invk2 = self.ky * self.inv_k2
        self._kz_invk2 = self.kz * self.inv_k2

    def rfft_vec(self, u: np.ndarray) -> np.ndarray:
        return rfftn(u, axes=(-3, -2, -1))

    def irfft_vec(self, uh: np.ndarray) -> np.ndarray:
        return irfftn(uh, s=(self.n, self.n, self.n), axes=(-3, -2, -1))

    def leray(self, fh: np.ndarray) -> np.ndarray:
        kd = self._buf_kd
        np.multiply(self.kx, fh[0], out=kd)
        kd += self.ky * fh[1]
        kd += self.kz * fh[2]
        fh[0] -= self._kx_invk2 * kd
        fh[1] -= self._ky_invk2 * kd
        fh[2] -= self._kz_invk2 * kd
        return fh

    def curl_hat(self, uh: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                self._iky * uh[2] - self._ikz * uh[1],
                self._ikz * uh[0] - self._ikx * uh[2],
                self._ikx * uh[1] - self._iky * uh[0],
            ],
            axis=0,
        )

    def diagnostics(self, uh: np.ndarray) -> Dict[str, float]:
        wh = self.curl_hat(uh)
        u2 = np.sum(np.abs(uh) ** 2, axis=0)
        w2 = np.sum(np.abs(wh) ** 2, axis=0)
        uw = np.real(np.sum(np.conj(uh) * wh, axis=0))
        return {
            "E": 0.5 * float(np.sum(self.rfft_w * u2)),
            "E_100": 0.5 * float(np.sum(self.rfft_w * u2 * self.mask_100)),
            "E_110": 0.5 * float(np.sum(self.rfft_w * u2 * self.mask_110)),
            "E_111": 0.5 * float(np.sum(self.rfft_w * u2 * self.mask_111)),
            "Z": 0.5 * float(np.sum(self.rfft_w * w2)),
            "H": float(np.sum(self.rfft_w * uw)),
        }

    def lamb_residual(self, uh: np.ndarray) -> Tuple[float, float]:
        wh = self.curl_hat(uh)
        uw = self.irfft_vec(np.concatenate([uh, wh], axis=0))
        u, w = uw[:3], uw[3:]
        lamb = np.stack(
            [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]],
            axis=0,
        )
        lh = self.rfft_vec(lamb)
        lh *= self.dealias[None, ...]
        ph = self.leray(lh)
        p_norm = math.sqrt(float(np.sum(self.rfft_w * np.sum(np.abs(ph) ** 2, axis=0))))
        l_norm = math.sqrt(float(np.mean(np.sum(lamb**2, axis=0))))
        return p_norm, (p_norm / l_norm if l_norm > 1e-15 else 0.0)

    def rhs_euler(self, uh: np.ndarray) -> np.ndarray:
        buf = self._buf_uw_h
        buf[0] = uh[0]
        buf[1] = uh[1]
        buf[2] = uh[2]
        np.multiply(self._iky, uh[2], out=buf[3])
        buf[3] -= self._ikz * uh[1]
        np.multiply(self._ikz, uh[0], out=buf[4])
        buf[4] -= self._ikx * uh[2]
        np.multiply(self._ikx, uh[1], out=buf[5])
        buf[5] -= self._iky * uh[0]
        uw = irfftn(buf, s=(self.n, self.n, self.n), axes=(-3, -2, -1), overwrite_x=True)
        lamb = self._buf_lamb
        np.multiply(uw[1], uw[5], out=lamb[0])
        lamb[0] -= uw[2] * uw[4]
        np.multiply(uw[2], uw[3], out=lamb[1])
        lamb[1] -= uw[0] * uw[5]
        np.multiply(uw[0], uw[4], out=lamb[2])
        lamb[2] -= uw[1] * uw[3]
        lh = rfftn(lamb, axes=(-3, -2, -1), overwrite_x=True)
        lh *= self.dealias[None, ...]
        return self.leray(lh)

    def evolve_rk4(
        self,
        u0_hat: np.ndarray,
        nu: float,
        dt: float,
        t_end: float,
        sample_every: int = 10,
    ) -> Tuple[np.ndarray, List[Tuple[float, Dict[str, float]]]]:
        """2/3-dealiased Integrating-Factor RK4 (exact viscous step, 4th-order nonlinear)."""
        uh = u0_hat.copy()
        n_steps = int(round(t_end / dt))
        if nu > 0.0:
            e_half = np.exp(-0.5 * nu * self.k2 * dt)[None, ...]
            e_full = np.exp(-nu * self.k2 * dt)[None, ...]
        else:
            e_half = 1.0
            e_full = 1.0

        history: List[Tuple[float, Dict[str, float]]] = [(0.0, self.diagnostics(uh))]
        for step in range(1, n_steps + 1):
            k1 = self.rhs_euler(uh)
            k2 = self.rhs_euler(e_half * (uh + 0.5 * dt * k1))
            k3 = self.rhs_euler(e_half * uh + 0.5 * dt * k2)
            k4 = self.rhs_euler(e_full * uh + dt * e_half * k3)
            uh = e_full * uh + (dt / 6.0) * (e_full * k1 + 2.0 * e_half * (k2 + k3) + k4)
            if step % sample_every == 0 or step == n_steps:
                history.append((step * dt, self.diagnostics(uh)))
        return uh, history

    def evolve_leapfrog_raw(
        self,
        u0_hat: np.ndarray,
        dt: float,
        t_end: float,
        nu_ra: float = 0.002,
        alpha: float = 0.53,
        sample_every: int = 30,
    ) -> Tuple[np.ndarray, List[Tuple[float, Dict[str, float]]]]:
        """2/3-dealiased inviscid Euler Williams (2009) RAW-filtered Leapfrog (1 RHS/step)."""
        n_steps = int(round(t_end / dt))
        u_prev = u0_hat.copy()
        k1 = self.rhs_euler(u_prev)
        k2 = self.rhs_euler(u_prev + 0.5 * dt * k1)
        k3 = self.rhs_euler(u_prev + 0.5 * dt * k2)
        k4 = self.rhs_euler(u_prev + dt * k3)
        u_curr = u_prev + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)

        history: List[Tuple[float, Dict[str, float]]] = [(0.0, self.diagnostics(u_prev))]
        two_dt = 2.0 * dt
        half_nu = 0.5 * nu_ra
        am1 = alpha - 1.0
        for step in range(2, n_steps + 1):
            u_next = u_prev + two_dt * self.rhs_euler(u_curr)
            d = half_nu * (u_prev - 2.0 * u_curr + u_next)
            u_prev = u_curr + alpha * d
            u_curr = u_next + am1 * d
            if step % sample_every == 0 or step == n_steps:
                history.append((step * dt, self.diagnostics(u_curr)))
        return u_curr, history


def _build_bcc_110_beltrami(box: _PseudoSpectral3DBox) -> np.ndarray:
    """Exact +1-chirality <110> BCC Beltrami state (k_* = pi/sqrt(2), u_rms = 1)."""
    pairs = [
        ((1, 1, 0), (0.0, 0.0, 1.0)),
        ((1, -1, 0), (0.0, 0.0, 1.0)),
        ((1, 0, 1), (0.0, 1.0, 0.0)),
        ((1, 0, -1), (0.0, 1.0, 0.0)),
        ((0, 1, 1), (1.0, 0.0, 0.0)),
        ((0, 1, -1), (1.0, 0.0, 0.0)),
    ]
    g1 = np.arange(box.n) * box.h
    X, Y, Z = np.meshgrid(g1, g1, g1, indexing="ij")
    u = np.zeros((3, box.n, box.n, box.n), dtype=float)
    for nvec, ref in pairs:
        kvec = (2.0 * math.pi / box.length) * np.array(nvec, dtype=float)
        khat = kvec / np.linalg.norm(kvec)
        a_hat = np.array(ref, dtype=float)
        a_hat -= np.dot(a_hat, khat) * khat
        a_hat /= np.linalg.norm(a_hat)
        b_hat = np.cross(khat, a_hat)
        e_plus = (a_hat + 1j * b_hat) / math.sqrt(2.0)
        phase = np.exp(1j * (kvec[0] * X + kvec[1] * Y + kvec[2] * Z))
        for c in range(3):
            u[c] += 2.0 * np.real(e_plus[c] * phase)
    u_rms = math.sqrt(float(np.mean(np.sum(u**2, axis=0))))
    u /= u_rms
    uh = box.rfft_vec(u) * box.dealias[None, ...]
    return box.leray(uh)


def _build_shared_fourier_noise(
    box: _PseudoSpectral3DBox,
    seed: int = 202619,
    n_max_shell: int = 4,
) -> np.ndarray:
    """Grid-independent deterministic divergence-free Fourier perturbation (u_rms = 1).

    Populates identical low-wavenumber modes 0 < |n|^2 <= n_max_shell^2 across resolutions
    so 24^3 and 32^3 DNS solve the exact same initial-value problem.
    """
    rng = np.random.default_rng(seed)
    n = box.n
    uh = np.zeros((3, n, n, n // 2 + 1), dtype=np.complex128)
    for ix in range(-n_max_shell, n_max_shell + 1):
        for iy in range(-n_max_shell, n_max_shell + 1):
            for iz in range(0, n_max_shell + 1):
                r2 = ix * ix + iy * iy + iz * iz
                if r2 == 0 or r2 > n_max_shell * n_max_shell:
                    continue
                re = rng.standard_normal(3)
                im = rng.standard_normal(3)
                if iz == 0:
                    if ix < 0 or (ix == 0 and iy < 0):
                        continue
                    val = re + 1j * im
                    uh[:, ix % n, iy % n, 0] = val
                    uh[:, (-ix) % n, (-iy) % n, 0] = np.conj(val)
                else:
                    uh[:, ix % n, iy % n, iz] = re + 1j * im
    uh = box.leray(uh * box.dealias[None, ...])
    uh[:, 0, 0, 0] = 0.0
    # Enforce exact Hermitian reality on the discrete rfft grid
    uh = box.leray(box.rfft_vec(box.irfft_vec(uh)) * box.dealias[None, ...])
    d = box.diagnostics(uh)
    return uh / math.sqrt(2.0 * d["E"])


def _compute_linearized_beltrami_growth_rate(n_max: int = 2) -> Tuple[float, float]:
    """Exact spectral linearized Euler stability of the <110> BCC Beltrami state on [0, 4)^3."""
    k_scale = math.pi / 2.0
    k_star = math.pi / math.sqrt(2.0)

    pairs = [
        ((1, 1, 0), (0.0, 0.0, 1.0)),
        ((1, -1, 0), (0.0, 0.0, 1.0)),
        ((1, 0, 1), (0.0, 1.0, 0.0)),
        ((1, 0, -1), (0.0, 1.0, 0.0)),
        ((0, 1, 1), (1.0, 0.0, 0.0)),
        ((0, 1, -1), (1.0, 0.0, 0.0)),
    ]
    u_bg: Dict[Tuple[int, int, int], np.ndarray] = {}
    for nvec, ref in pairs:
        kvec = k_scale * np.array(nvec, dtype=float)
        khat = kvec / np.linalg.norm(kvec)
        a_hat = np.array(ref, dtype=float)
        a_hat -= np.dot(a_hat, khat) * khat
        a_hat /= np.linalg.norm(a_hat)
        b_hat = np.cross(khat, a_hat)
        e_plus = (a_hat + 1j * b_hat) / math.sqrt(2.0)
        u_bg[nvec] = e_plus
        u_bg[(-nvec[0], -nvec[1], -nvec[2])] = np.conj(e_plus)
    norm_bg = math.sqrt(sum(float(np.vdot(v, v).real) for v in u_bg.values()))
    for k in u_bg:
        u_bg[k] = u_bg[k] / norm_bg

    q_list = [
        (nx, ny, nz)
        for nx in range(-n_max, n_max + 1)
        for ny in range(-n_max, n_max + 1)
        for nz in range(-n_max, n_max + 1)
        if 0 < nx * nx + ny * ny + nz * nz <= n_max * n_max + 1
    ]
    basis: List[Tuple[Tuple[int, int, int], int, float, np.ndarray]] = []
    idx_map: Dict[Tuple[Tuple[int, int, int], int], int] = {}
    for q in q_list:
        qvec = k_scale * np.array(q, dtype=float)
        qmag = float(np.linalg.norm(qvec))
        qhat = qvec / qmag
        ref = np.array([1.0, 0.0, 0.0]) if abs(qhat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        a = ref - np.dot(ref, qhat) * qhat
        a /= np.linalg.norm(a)
        b = np.cross(qhat, a)
        for s in (+1, -1):
            e_s = (a + 1j * s * b) / math.sqrt(2.0)
            idx_map[(q, s)] = len(basis)
            basis.append((q, s, qmag, e_s))

    dim = len(basis)
    L_mat = np.zeros((dim, dim), dtype=complex)
    for col, (q, s, qmag, e_s) in enumerate(basis):
        fac = s * qmag - k_star
        if abs(fac) < 1e-14:
            continue
        for k_bg, u_k in u_bg.items():
            p = (q[0] + k_bg[0], q[1] + k_bg[1], q[2] + k_bg[2])
            if (p, +1) not in idx_map:
                continue
            cross_v = np.cross(u_k, e_s) * fac
            for sp_s in (+1, -1):
                row = idx_map[(p, sp_s)]
                L_mat[row, col] += np.vdot(basis[row][3], cross_v)

    max_re_full = float(np.max(np.real(np.linalg.eigvals(L_mat))))
    odd_idx = [i for i, (q, _, _, _) in enumerate(basis) if (q[0] + q[1] + q[2]) % 2 != 0]
    max_re_odd = float(np.max(np.real(np.linalg.eigvals(L_mat[np.ix_(odd_idx, odd_idx)]))))
    return max_re_full, max_re_odd


def _build_bipartite_12cell_helical(
    box: _PseudoSpectral3DBox,
    sigma: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth reflection-symmetric 12-cell bipartite helical array (+Gamma on V_+, -Gamma on V_-, H_tot=0)."""
    verts = _kelvin_center_vertices()
    axes = [next(i for i in range(3) if v[i] % 2 == 1) for v in verts]
    chs = _bipartite_chiralities(verts)

    g1 = (np.arange(box.n) + 0.5) * box.h
    X, Y, Z = np.meshgrid(g1, g1, g1, indexing="ij")

    dist2_all = np.empty((12, box.n, box.n, box.n), dtype=float)
    a_p = np.zeros((3, box.n, box.n, box.n), dtype=float)
    a_t = np.zeros((3, box.n, box.n, box.n), dtype=float)
    for idx, (v, ax, chi_s) in enumerate(zip(verts, axes, chs)):
        dx = ((X - v[0] + 2.0) % 4.0) - 2.0
        dy = ((Y - v[1] + 2.0) % 4.0) - 2.0
        dz = ((Z - v[2] + 2.0) % 4.0) - 2.0
        r2 = dx**2 + dy**2 + dz**2
        dist2_all[idx] = r2
        env = np.exp(-0.5 * r2 / (sigma**2))
        a_p[ax] += env
        a_t[ax] += chi_s * env

    nearest = np.argmin(dist2_all, axis=0)
    cell_sign = np.array(chs, dtype=float)[nearest]

    ap_h = box.rfft_vec(a_p)
    at_h = box.rfft_vec(a_t)
    up_h = box.curl_hat(box.curl_hat(ap_h))
    ut_h = box.curl_hat(at_h)

    ep = box.diagnostics(up_h)["E"]
    et = box.diagnostics(ut_h)["E"]
    k_loc = math.sqrt(ep / et)

    uh = box.leray((up_h + k_loc * ut_h) * box.dealias[None, ...])
    e0 = box.diagnostics(uh)["E"]
    return uh / math.sqrt(2.0 * e0), cell_sign


def _staggered_helicity_and_overlap(
    box: _PseudoSpectral3DBox,
    u_hat: np.ndarray,
    u0_phys: np.ndarray,
    cell_sign: np.ndarray,
) -> Tuple[float, float, float]:
    """Return (staggered_helicity, pattern_cosine_overlap, cell_boundary_flux_rms_ratio)."""
    wh = box.curl_hat(u_hat)
    uw = box.irfft_vec(np.concatenate([u_hat, wh], axis=0))
    u, w = uw[:3], uw[3:]
    h_dens = np.sum(u * w, axis=0)
    h_stag = float(np.mean(cell_sign * h_dens))

    num = float(np.mean(np.sum(u * u0_phys, axis=0)))
    den = math.sqrt(float(np.mean(np.sum(u**2, axis=0))) * float(np.mean(np.sum(u0_phys**2, axis=0))))
    overlap = num / den if den > 1e-15 else 0.0

    u_rms = math.sqrt(float(np.mean(np.sum(u**2, axis=0))))
    face_flux_sq = []
    for axis in range(3):
        shifted_sign = np.roll(cell_sign, -1, axis=axis)
        boundary_mask = shifted_sign != cell_sign
        u_face = 0.5 * (u[axis] + np.roll(u[axis], -1, axis=axis))
        face_flux_sq.append(u_face[boundary_mask] ** 2)
    flux_rms = math.sqrt(float(np.mean(np.concatenate(face_flux_sq))))
    return h_stag, overlap, (flux_rms / u_rms if u_rms > 1e-15 else 0.0)


def section1_unpinned_beltrami_triad_and_bipartite_nogo() -> Dict[str, Any]:
    """Verify the unpinned [0,4)^3 <110> Beltrami triad instability and bipartite Euler/NS no-go."""
    t0 = time.perf_counter()

    k_min = math.pi / 2.0
    k_star = math.pi / math.sqrt(2.0)
    k_111 = math.pi * math.sqrt(3.0) / 2.0

    arnold_100_neg_eig = k_min * (k_min - k_star)
    arnold_100_pos_eig = k_min * (k_min + k_star)
    arnold_isovortical_100 = 1.0 - k_min / k_star
    arnold_isovortical_111 = 1.0 - k_111 / k_star

    arnold_100_exact = -((math.sqrt(2.0) - 1.0) * (math.pi**2) / 4.0)
    assert arnold_100_neg_eig < -1.02 and abs(arnold_100_neg_eig - arnold_100_exact) < 1e-14
    assert arnold_100_pos_eig > 5.95
    assert arnold_isovortical_100 > 0.0 and arnold_isovortical_111 < 0.0

    lin_growth_full, lin_growth_odd = _compute_linearized_beltrami_growth_rate(n_max=2)
    assert abs(lin_growth_full - 0.417820) < 1e-4
    assert abs(lin_growth_odd - lin_growth_full) < 1e-10

    # 1.2 Streamlined 24^3 (Euler + Re=200 NS) & 32^3 (Euler refinement) nonlinear DNS
    # Identical deterministic divergence-free broadband Fourier perturbation (n_max_shell=4,
    # eps=4.2e-3) triggers nonlinear saturation cleanly with > 2e4x E_100 amplification
    # and < 5% <110> retention across both grids and viscosities.
    eps_noise = 4.2e-3
    beltrami_dns: Dict[str, Dict[str, float]] = {}

    for n_grid, dt_eul, t_eul, do_ns in (
        (24, 0.042, 14.4, True),
        (32, 0.033, 15.51, False),
    ):
        box = _PseudoSpectral3DBox(n_grid)
        ub_hat = _build_bcc_110_beltrami(box)

        div_h = 1j * (box.kx * ub_hat[0] + box.ky * ub_hat[1] + box.kz * ub_hat[2])
        div_err = math.sqrt(float(np.sum(box.rfft_w * (np.abs(div_h) ** 2))))
        wh = box.curl_hat(ub_hat)
        curl_diff = math.sqrt(float(np.sum(box.rfft_w * np.sum(np.abs(wh - k_star * ub_hat) ** 2, axis=0))))
        lamb_p_norm, _ = box.lamb_residual(ub_hat)

        assert div_err < 1e-14, f"div_err too large on {n_grid}^3: {div_err}"
        assert curl_diff < 1e-14, f"curl_diff too large on {n_grid}^3: {curl_diff}"
        assert lamb_p_norm < 1e-13, f"lamb_p_norm too large on {n_grid}^3: {lamb_p_norm}"

        noise_hat = _build_shared_fourier_noise(box, seed=202619, n_max_shell=4)
        u_init = ub_hat + eps_noise * noise_hat
        d0 = box.diagnostics(u_init)

        # Inviscid 3D Euler (single-phase Williams RAW-filtered Leapfrog, 1 RHS/step)
        _, hist_eul = box.evolve_leapfrog_raw(u_init, dt=dt_eul, t_end=t_eul, sample_every=30)
        e100_growth_eul = max(d["E_100"] for _, d in hist_eul) / d0["E_100"]
        e100_peak_frac_eul = max(d["E_100"] / d["E"] for _, d in hist_eul)
        e110_ret_eul = hist_eul[-1][1]["E_110"] / d0["E_110"]
        z_max_eul = max(d["Z"] for _, d in hist_eul) / d0["Z"]
        dE_eul = max(abs(d["E"] - d0["E"]) / d0["E"] for _, d in hist_eul)
        dH_eul = max(abs(d["H"] - d0["H"]) / abs(d0["H"]) for _, d in hist_eul)

        assert e100_growth_eul > 1.0e4, f"{n_grid}^3 Euler E_100 growth too small: {e100_growth_eul}"
        assert e110_ret_eul < 0.05, f"{n_grid}^3 Euler E_110 retention >= 5%: {e110_ret_eul}"
        assert dE_eul < 2.0e-2, f"{n_grid}^3 Euler energy drift too large: {dE_eul}"
        assert dH_eul < 2.0e-2, f"{n_grid}^3 Euler helicity drift too large: {dH_eul}"

        entry_b: Dict[str, float] = {
            "div_err": div_err,
            "curl_diff": curl_diff,
            "lamb_p_norm": lamb_p_norm,
            "euler_t_end": t_eul,
            "euler_dt": dt_eul,
            "euler_e100_growth": e100_growth_eul,
            "euler_e100_peak_frac": e100_peak_frac_eul,
            "euler_e110_retention": e110_ret_eul,
            "euler_z_max_ratio": z_max_eul,
            "euler_max_dE_rel": dE_eul,
            "euler_max_dH_rel": dH_eul,
        }

        # Unforced Re=200 Navier-Stokes (nu = 1/200; 2-phase IF-RK4 tracking viscous u_rms decay)
        if do_ns:
            nu_200 = 1.0 / 200.0
            u_ns_mid, hist_ns_1 = box.evolve_rk4(u_init, nu=nu_200, dt=0.18, t_end=10.8, sample_every=20)
            _, hist_ns_2 = box.evolve_rk4(u_ns_mid, nu=nu_200, dt=0.26, t_end=18.2, sample_every=15)
            hist_ns = hist_ns_1 + [(10.8 + t_s, d_s) for t_s, d_s in hist_ns_2[1:]]
            e100_growth_ns = max(d["E_100"] for _, d in hist_ns) / d0["E_100"]
            e100_peak_frac_ns = max(d["E_100"] / d["E"] for _, d in hist_ns)
            e110_ret_ns = hist_ns[-1][1]["E_110"] / d0["E_110"]
            z_max_ns = max(d["Z"] for _, d in hist_ns) / d0["Z"]

            assert e100_growth_ns > 1.0e4, f"{n_grid}^3 NS200 E_100 growth too small: {e100_growth_ns}"
            assert e110_ret_ns < 0.05, f"{n_grid}^3 NS200 E_110 retention >= 5%: {e110_ret_ns}"
            entry_b.update(
                {
                    "ns200_t_end": 29.0,
                    "ns200_dt": 0.18,
                    "ns200_e100_growth": e100_growth_ns,
                    "ns200_e100_peak_frac": e100_peak_frac_ns,
                    "ns200_e110_retention": e110_ret_ns,
                    "ns200_z_max_ratio": z_max_ns,
                }
            )

        beltrami_dns[f"grid_{n_grid}"] = entry_b

    # 1.3 Unpinned 12-cell bipartite V_+ (+) V_- zero-net-helicity (H_tot = 0) Euler & Re=100 NS DNS
    bipartite_dns: Dict[str, Dict[str, float]] = {}
    for n_grid, dt_eul, dt_ns, t_bip in ((24, 0.025, 0.08, 4.0), (32, 0.025, 0.0, 2.0)):
        box = _PseudoSpectral3DBox(n_grid)
        u_bip_hat, cell_sign = _build_bipartite_12cell_helical(box, sigma=0.42)
        u0_phys = box.irfft_vec(u_bip_hat)
        d0 = box.diagnostics(u_bip_hat)
        _, lamb_ratio = box.lamb_residual(u_bip_hat)
        h_stag0, _, flux0 = _staggered_helicity_and_overlap(box, u_bip_hat, u0_phys, cell_sign)

        assert abs(d0["H"]) < 1e-12, f"Bipartite H_tot nonzero on {n_grid}^3: {d0['H']}"
        assert abs(lamb_ratio - 0.5726) < 0.01, f"Unexpected bipartite Lamb ratio: {lamb_ratio}"

        u_end_e, hist_be = box.evolve_leapfrog_raw(u_bip_hat, dt=dt_eul, t_end=t_bip, sample_every=40)
        h_stag_e, ov_e, flux_e = _staggered_helicity_and_overlap(box, u_end_e, u0_phys, cell_sign)
        h_stag_ret_e = h_stag_e / h_stag0
        z_max_be = max(d["Z"] for _, d in hist_be) / d0["Z"]
        e_ret_be = hist_be[-1][1]["E"] / d0["E"]

        assert h_stag_ret_e <= 0.25, f"{n_grid}^3 bipartite Euler H_stag retention > 25%: {h_stag_ret_e}"

        entry: Dict[str, float] = {
            "t_end": t_bip,
            "h_tot_init": float(d0["H"]),
            "h_stag_init": h_stag0,
            "lamb_residual_ratio": lamb_ratio,
            "face_flux_rms_init": flux0,
            "euler_e_retention": e_ret_be,
            "euler_z_max_ratio": z_max_be,
            "euler_h_stag_retention": h_stag_ret_e,
            "euler_pattern_overlap": ov_e,
            "euler_face_flux_rms": flux_e,
        }

        if dt_ns > 0.0:
            u_end_n, hist_bn = box.evolve_rk4(u_bip_hat, nu=0.01, dt=dt_ns, t_end=t_bip, sample_every=20)
            h_stag_n, ov_n, flux_n = _staggered_helicity_and_overlap(box, u_end_n, u0_phys, cell_sign)
            h_stag_ret_n = h_stag_n / h_stag0
            z_max_bn = max(d["Z"] for _, d in hist_bn) / d0["Z"]
            e_ret_bn = hist_bn[-1][1]["E"] / d0["E"]

            assert h_stag_ret_n <= 0.0, f"{n_grid}^3 bipartite NS100 H_stag retention > 0%: {h_stag_ret_n}"
            entry.update(
                {
                    "ns100_e_retention": e_ret_bn,
                    "ns100_z_max_ratio": z_max_bn,
                    "ns100_h_stag_retention": h_stag_ret_n,
                    "ns100_pattern_overlap": ov_n,
                    "ns100_face_flux_rms": flux_n,
                }
            )

        bipartite_dns[f"grid_{n_grid}"] = entry

    return {
        "k_min_100": k_min,
        "k_star_110": k_star,
        "arnold_100_neg_eig": arnold_100_neg_eig,
        "arnold_100_pos_eig": arnold_100_pos_eig,
        "arnold_isovortical_100": arnold_isovortical_100,
        "arnold_isovortical_111": arnold_isovortical_111,
        "lin_growth_rate_full": lin_growth_full,
        "lin_growth_rate_odd": lin_growth_odd,
        "beltrami_dns": beltrami_dns,
        "bipartite_dns": bipartite_dns,
        "elapsed_s": time.perf_counter() - t0,
        "passed_assertions": True,
    }


# =============================================================================
# SECTION 2: CONFINED DISPHENOID HOMOGENIZATION & BIJECTIVE HELICITY LOCK
# =============================================================================


def _simplex_multi_indices(deg: int) -> List[Tuple[int, int, int, int]]:
    out = []
    for a0 in range(deg + 1):
        for a1 in range(deg - a0 + 1):
            for a2 in range(deg - a0 - a1 + 1):
                out.append((a0, a1, a2, deg - a0 - a1 - a2))
    return out


class _DisphenoidCurlSpectralSolver:
    """Exact polynomial H_0(curl, Omega_disp) cap P_p^3 solver via analytic barycentric integration."""

    def __init__(self, verts: np.ndarray, p_deg: int, build_helicity_ops: bool = False) -> None:
        self.verts = np.asarray(verts, dtype=float)
        self.p_deg = p_deg
        self.vol = abs(float(np.linalg.det(self.verts[1:] - self.verts[0]))) / 6.0

        mat = np.hstack([self.verts, np.ones((4, 1), dtype=float)])
        inv_mat = np.linalg.inv(mat)
        self.grads = inv_mat[:3, :].T
        assert np.max(np.abs(np.sum(self.grads, axis=0))) < 1e-14

        self.cross_g = np.zeros((4, 4, 3), dtype=float)
        for k in range(4):
            for i in range(4):
                self.cross_g[k, i] = np.cross(self.grads[k], self.grads[i])

        max_f = 2 * p_deg + 6
        self.fact = np.array([float(math.factorial(k)) for k in range(max_f)], dtype=float)

        alphas = _simplex_multi_indices(p_deg - 3)
        self.gens: List[Tuple[int, Tuple[int, int, int, int]]] = []
        for i in range(4):
            for al in alphas:
                a = [al[j] + (0 if j == i else 1) for j in range(4)]
                self.gens.append((i, (a[0], a[1], a[2], a[3])))
        self.n_gen = len(self.gens)

        self.u_exps = np.zeros((self.n_gen, 3, 4), dtype=int)
        self.u_vecs = np.zeros((self.n_gen, 3, 3), dtype=float)
        self.a_exps = np.zeros((self.n_gen, 4), dtype=int)
        self.a_vecs = np.zeros((self.n_gen, 3), dtype=float)

        for m, (i, a) in enumerate(self.gens):
            self.a_exps[m] = a
            self.a_vecs[m] = self.grads[i]
            slot = 0
            for k in range(4):
                if k == i:
                    continue
                if a[k] > 0:
                    exp_u = list(a)
                    exp_u[k] -= 1
                    self.u_exps[m, slot] = exp_u
                    self.u_vecs[m, slot] = a[k] * self.cross_g[k, i]
                slot += 1

        self._assemble()
        self._build_port_drive_basis()
        if build_helicity_ops:
            self._build_exact_helicity_operators()
        else:
            self.g_hel_eig: np.ndarray | None = None
            self.c_hel_eig: np.ndarray | None = None
            self._om_eig: np.ndarray | None = None
            self._g_ww: np.ndarray | None = None

    def _int_monomial_array(self, exps: np.ndarray) -> np.ndarray:
        f = self.fact
        e0 = exps[..., 0]
        e1 = exps[..., 1]
        e2 = exps[..., 2]
        e3 = exps[..., 3]
        deg = e0 + e1 + e2 + e3
        return (6.0 * self.vol) * (f[e0] * f[e1] * f[e2] * f[e3]) / f[deg + 3]

    def _assemble(self) -> None:
        n = self.n_gen
        E = np.zeros((n, n), dtype=float)
        B = np.zeros((n, n), dtype=float)

        for s1 in range(3):
            v1 = self.u_vecs[:, s1, :]
            e1 = self.u_exps[:, s1, :]
            B += (self.a_vecs @ v1.T) * self._int_monomial_array(self.a_exps[:, None, :] + e1[None, :, :])
            for s2 in range(s1, 3):
                v2 = self.u_vecs[:, s2, :]
                e2 = self.u_exps[:, s2, :]
                blk = (v1 @ v2.T) * self._int_monomial_array(e1[:, None, :] + e2[None, :, :])
                if s1 == s2:
                    E += blk
                else:
                    E += blk + blk.T

        self.b_sym_err = float(np.max(np.abs(B - B.T)) / max(1.0, float(np.max(np.abs(B)))))
        E = 0.5 * (E + E.T)
        B = 0.5 * (B + B.T)

        diag_scale = np.sqrt(np.maximum(np.diag(E), 1e-30))
        inv_ds = 1.0 / diag_scale
        E_s = (inv_ds[:, None] * E) * inv_ds[None, :]

        evals_e, evecs_e = eigh(E_s)
        tol = 1e-11 * float(evals_e[-1])
        keep = evals_e > tol
        self.eff_dim = int(np.sum(keep))
        expected_dim = 3 * math.comb(self.p_deg, 3) - math.comb(self.p_deg - 1, 3)
        assert self.eff_dim == expected_dim, f"Rank mismatch at p={self.p_deg}: {self.eff_dim} vs {expected_dim}"
        self.cond_e = float(evals_e[-1] / evals_e[keep][0])

        self.W = inv_ds[:, None] * (evecs_e[:, keep] / np.sqrt(evals_e[keep])[None, :])
        self.E_raw = E
        self.B_raw = B
        b_red = self.W.T @ B @ self.W
        self.B_red = 0.5 * (b_red + b_red.T)

        gammas, v_gam = eigh(self.B_red)
        self.gammas = gammas
        self.v_gam = v_gam
        self.gamma_max = float(gammas[-1])
        self.gamma_min = float(gammas[0])
        self.lambda1_curl = 1.0 / self.gamma_max
        self.pair_sym_err = abs(self.gamma_max + self.gamma_min) / self.gamma_max

        pos_g = gammas[gammas > 1e-10][::-1]
        self.pos_mus = 1.0 / pos_g

    def _build_port_drive_basis(self) -> None:
        a_ints = self._int_monomial_array(self.a_exps)
        f_gen_3 = self.a_vecs * a_ints[:, None]
        self.F_red = self.W.T @ f_gen_3
        self.F_eig = self.v_gam.T @ self.F_red

    def _build_exact_helicity_operators(self) -> None:
        """Precompute exact polynomial Moffatt helicity operators <u_0, curl u_int> & <u_int, curl u_int>."""
        mon_u = _simplex_multi_indices(self.p_deg - 1)
        mon_w = _simplex_multi_indices(self.p_deg - 2)
        idx_u = {e: i for i, e in enumerate(mon_u)}
        idx_w = {e: i for i, e in enumerate(mon_w)}
        n_u = len(mon_u)
        n_w = len(mon_w)

        U_gen = np.zeros((self.n_gen, n_u, 3), dtype=float)
        Om_gen = np.zeros((self.n_gen, n_w, 3), dtype=float)
        for m in range(self.n_gen):
            for s in range(3):
                v_ms = self.u_vecs[m, s]
                if not np.any(v_ms):
                    continue
                e_ms = self.u_exps[m, s]
                et = (int(e_ms[0]), int(e_ms[1]), int(e_ms[2]), int(e_ms[3]))
                U_gen[m, idx_u[et]] += v_ms
                for k in range(4):
                    ak = int(e_ms[k])
                    if ak > 0:
                        ek = list(et)
                        ek[k] -= 1
                        Om_gen[m, idx_w[(ek[0], ek[1], ek[2], ek[3])]] += ak * np.cross(self.grads[k], v_ms)

        eu_arr = np.array(mon_u, dtype=int)
        ew_arr = np.array(mon_w, dtype=int)
        G_uw = self._int_monomial_array(eu_arr[:, None, :] + ew_arr[None, :, :])
        G_ww = self._int_monomial_array(ew_arr[:, None, :] + ew_arr[None, :, :])
        G_0w = self._int_monomial_array(ew_arr)

        W_eig = self.W @ self.v_gam
        U_eig = (W_eig.T @ U_gen.reshape(self.n_gen, -1)).reshape(self.eff_dim, n_u, 3)
        Om_eig = (W_eig.T @ Om_gen.reshape(self.n_gen, -1)).reshape(self.eff_dim, n_w, 3)

        self.g_hel_eig = np.einsum("egc,g->ec", Om_eig, G_0w)
        c_hel = np.zeros((self.eff_dim, self.eff_dim), dtype=float)
        for comp in range(3):
            c_hel += U_eig[:, :, comp] @ (G_uw @ Om_eig[:, :, comp].T)
        self.c_hel_eig = c_hel
        self._om_eig = Om_eig
        self._g_ww = G_ww

    def _fast_eig_curl_residual(
        self, c_eig: np.ndarray, mu: float, u_const: np.ndarray | None = None
    ) -> float:
        """Exact L2 residual ||curl u_int - mu (u_const + u_int)||_L2 / (|mu| ||u_const + u_int||_L2)
        in the precomputed B_red eigenbasis using <u_const, u_int> === 0."""
        assert self._om_eig is not None and self._g_ww is not None
        assert self.g_hel_eig is not None and self.c_hel_eig is not None
        w_mon = np.einsum("e,egc->gc", c_eig, self._om_eig)
        curl_sq = 0.0
        for comp in range(3):
            wc = w_mon[:, comp]
            curl_sq += float(wc @ (self._g_ww @ wc))
        u_int_sq = float(np.dot(c_eig, c_eig))
        u_const_sq = self.vol * float(np.dot(u_const, u_const)) if u_const is not None else 0.0
        uu = u_int_sq + u_const_sq
        cross = float(c_eig @ (self.c_hel_eig @ c_eig))
        if u_const is not None:
            cross += float(np.dot(self.g_hel_eig @ u_const, c_eig))
        res2 = max(0.0, curl_sq + (mu**2) * uu - 2.0 * mu * cross)
        return math.sqrt(res2 / ((mu**2) * uu))

    def _poly_l2_curl_residual(self, c_gen: np.ndarray, mu: float, u_const: np.ndarray | None = None) -> float:
        poly_r: Dict[Tuple[int, int, int, int], np.ndarray] = {}

        def _add(exp_t: Tuple[int, int, int, int], vec: np.ndarray) -> None:
            if exp_t in poly_r:
                poly_r[exp_t] = poly_r[exp_t] + vec
            else:
                poly_r[exp_t] = vec.copy()

        for m in range(self.n_gen):
            cm = float(c_gen[m])
            if abs(cm) < 1e-18:
                continue
            for s in range(3):
                v_ms = self.u_vecs[m, s]
                if not np.any(v_ms):
                    continue
                e_ms = self.u_exps[m, s]
                et = (int(e_ms[0]), int(e_ms[1]), int(e_ms[2]), int(e_ms[3]))
                _add(et, -mu * cm * v_ms)
                for k in range(4):
                    ak = int(e_ms[k])
                    if ak > 0:
                        ek = list(et)
                        ek[k] -= 1
                        _add((ek[0], ek[1], ek[2], ek[3]), cm * ak * np.cross(self.grads[k], v_ms))

        if u_const is not None:
            _add((0, 0, 0, 0), -mu * u_const)

        exps = np.array(list(poly_r.keys()), dtype=int)
        vecs = np.array(list(poly_r.values()), dtype=float)
        ints = self._int_monomial_array(exps[:, None, :] + exps[None, :, :])
        res2 = max(0.0, float(np.sum((vecs @ vecs.T) * ints)))

        uu = float(c_gen @ self.E_raw @ c_gen)
        if u_const is not None:
            uu += self.vol * float(np.dot(u_const, u_const))
        return math.sqrt(res2 / ((mu**2) * uu))

    def eigenmode_pde_residual(self, mode_idx_from_top: int = 1) -> float:
        idx = -mode_idx_from_top
        mu = 1.0 / float(self.gammas[idx])
        if self._om_eig is not None:
            c_eig = np.zeros(self.eff_dim, dtype=float)
            c_eig[idx] = 1.0
            return self._fast_eig_curl_residual(c_eig, mu, u_const=None)
        c_gen = self.W @ self.v_gam[:, idx]
        return self._poly_l2_curl_residual(c_gen, mu, u_const=None)

    def kinetic_tensor_3x3(self, mu: float) -> Tuple[np.ndarray, float]:
        """Exact 3x3 single-cell kinetic stiffness tensor T(mu) and lambda_min(I - mu B)."""
        denom = 1.0 - mu * self.gammas
        lam_min = float(np.min(denom))
        if abs(mu) < 1e-15:
            return np.eye(3, dtype=float), lam_min
        c_eig = (mu / denom)[:, None] * self.F_eig
        T = np.eye(3, dtype=float) + (c_eig.T @ c_eig) / self.vol
        return T, lam_min

    def driven_pde_residual(self, u0_vec: np.ndarray, mu: float) -> float:
        if abs(mu) < 1e-15:
            return 0.0
        u0 = np.asarray(u0_vec, dtype=float)
        denom = 1.0 - mu * self.gammas
        c_eig = (mu / denom) * (self.F_eig @ u0)
        if self._om_eig is not None:
            return self._fast_eig_curl_residual(c_eig, mu, u_const=u0)
        c_gen = self.W @ (self.v_gam @ c_eig)
        return self._poly_l2_curl_residual(c_gen, mu, u_const=u0)

    def moffatt_helicity(self, u0_vec: np.ndarray, mu: float) -> Tuple[float, float, float]:
        """Return (H_poly, H_belt, eta_K) for constant RT_0 drive u0_vec at swirl mu."""
        assert self.g_hel_eig is not None and self.c_hel_eig is not None
        u0 = np.asarray(u0_vec, dtype=float)
        e_pot = 0.5 * self.vol * float(np.dot(u0, u0))
        if abs(mu) < 1e-15:
            return 0.0, 0.0, 1.0
        denom = 1.0 - mu * self.gammas
        c_eig = (mu / denom) * (self.F_eig @ u0)
        e_int = 0.5 * float(np.dot(c_eig, c_eig))
        eta_k = (e_pot + e_int) / e_pot
        h_belt = 2.0 * mu * e_pot * eta_k
        h_poly = float(np.dot(self.g_hel_eig @ u0, c_eig) + c_eig @ (self.c_hel_eig @ c_eig))
        return h_poly, h_belt, eta_k

    def direct_poly_helicity_bruteforce(self, u0_vec: np.ndarray, mu: float) -> float:
        """Independent brute-force polynomial integration of <u0 + u_int, curl u_int>."""
        u0 = np.asarray(u0_vec, dtype=float)
        if abs(mu) < 1e-15:
            return 0.0
        denom = 1.0 - mu * self.gammas
        c_eig = (mu / denom) * (self.F_eig @ u0)
        c_gen = self.W @ (self.v_gam @ c_eig)

        poly_u: Dict[Tuple[int, int, int, int], np.ndarray] = {(0, 0, 0, 0): u0.copy()}
        poly_w: Dict[Tuple[int, int, int, int], np.ndarray] = {}

        def _add(d: Dict[Tuple[int, int, int, int], np.ndarray], e: Tuple[int, int, int, int], v: np.ndarray) -> None:
            if e in d:
                d[e] = d[e] + v
            else:
                d[e] = v.copy()

        for m in range(self.n_gen):
            cm = float(c_gen[m])
            if abs(cm) < 1e-18:
                continue
            for s in range(3):
                v_ms = self.u_vecs[m, s]
                if not np.any(v_ms):
                    continue
                e_ms = self.u_exps[m, s]
                et = (int(e_ms[0]), int(e_ms[1]), int(e_ms[2]), int(e_ms[3]))
                _add(poly_u, et, cm * v_ms)
                for k in range(4):
                    ak = int(e_ms[k])
                    if ak > 0:
                        ek = list(et)
                        ek[k] -= 1
                        _add(poly_w, (ek[0], ek[1], ek[2], ek[3]), cm * ak * np.cross(self.grads[k], v_ms))

        eu = np.array(list(poly_u.keys()), dtype=int)
        vu = np.array(list(poly_u.values()), dtype=float)
        ew = np.array(list(poly_w.keys()), dtype=int)
        vw = np.array(list(poly_w.values()), dtype=float)
        ints = self._int_monomial_array(eu[:, None, :] + ew[None, :, :])
        return float(np.sum((vu @ vw.T) * ints))


def _single_cell_port_gram(pts: np.ndarray, T_world: np.ndarray) -> np.ndarray:
    """Exact 4x4 single-cell RT_0 + interior Beltrami port kinetic Gram matrix M_{ab}^{(cell)}."""
    vol = abs(float(np.linalg.det(pts[1:] - pts[0]))) / 6.0
    c = np.mean(pts, axis=0)
    u_inc = (c[None, :] - pts) / (3.0 * vol)
    m_inc = vol * (u_inc @ T_world @ u_inc.T)
    m_mono = np.full((4, 4), 1.0 / (9.0 * vol), dtype=float)
    return m_inc + m_mono


def _assemble_m24_d2(
    tvor: Dict[str, Any],
    T_ref_pos: np.ndarray,
    T_ref_neg: np.ndarray,
    kv: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble periodic 24x24 port kinetic Gram matrix M_{24}(k; mu) and 12x24 divergence d_2(k)."""
    m24 = np.zeros((24, 24), dtype=complex)
    d2 = np.zeros((12, 24), dtype=complex)
    T_even = 0.5 * (T_ref_pos + T_ref_neg)

    for info in tvor["cell_info"]:
        R: np.ndarray = info["R"]
        det_r: float = info["detR"]
        ch: float = info["chirality"]
        if mode == "bipartite_pos":
            T_loc = T_ref_pos if (det_r * ch) > 0.0 else T_ref_neg
        elif mode == "bipartite_neg":
            T_loc = T_ref_pos if (det_r * (-ch)) > 0.0 else T_ref_neg
        elif mode == "uniform_pos":
            T_loc = T_ref_pos if det_r > 0.0 else T_ref_neg
        elif mode == "even_only":
            T_loc = T_even
        else:
            raise ValueError(f"Unknown mode: {mode}")

        T_w = R @ T_loc @ R.T
        ml = _single_cell_port_gram(info["pts"], T_w)
        f_ids: List[int] = info["f_ids"]
        sgns: List[float] = info["sgns"]
        f_shifts: List[np.ndarray] = info["f_shifts"]
        ci: int = info["idx"]

        ph = [sgns[a] * np.exp(1j * float(np.dot(kv, f_shifts[a]))) for a in range(4)]
        for a in range(4):
            d2[ci, f_ids[a]] += ph[a]
            for b in range(4):
                m24[f_ids[a], f_ids[b]] += np.conj(ph[a]) * ml[a, b] * ph[b]

    return m24, d2


def section2_confined_disphenoid_homogenization_and_helicity_lock() -> Dict[str, Any]:
    """Verify p=6..10 confined disphenoid curl spectrum, single-cell D_{2d} operator_bank
    cross-check, 12-cell bipartite V_+ (+) V_- O_h homogenization, and bijective helicity lock."""
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # 2.1 Full p = 6..10 confined disphenoid H_0(curl) cap P_p^3 convergence
    # -------------------------------------------------------------------------
    vol_expected = 16.0 / 3.0
    r_eq = (3.0 * vol_expected / (4.0 * math.pi)) ** (1.0 / 3.0)
    lam1_sphere_bound = 4.493409457909064 / r_eq

    p_levels = (6, 7, 8, 9, 10)
    solvers: Dict[int, _DisphenoidCurlSpectralSolver] = {}
    p_table: Dict[int, Dict[str, float]] = {}

    for p in p_levels:
        sol = _DisphenoidCurlSpectralSolver(_V_REF_DISP, p, build_helicity_ops=(p in (6, 8, 10)))
        solvers[p] = sol
        res1 = sol.eigenmode_pde_residual(1)
        assert abs(sol.vol - vol_expected) < 1e-14
        assert sol.b_sym_err < 1e-13
        assert sol.pair_sym_err < 1e-11
        p_table[p] = {
            "eff_dim": float(sol.eff_dim),
            "cond_e": sol.cond_e,
            "b_sym_err": sol.b_sym_err,
            "pair_sym_err": sol.pair_sym_err,
            "lam1_curl_dK": float(sol.pos_mus[0]),
            "lam2_curl_dK": float(sol.pos_mus[1]),
            "lam3_curl_dK": float(sol.pos_mus[2]),
            "eigenmode1_pde_res": res1,
        }

    sol10 = solvers[10]
    lam1_p8 = float(solvers[8].pos_mus[0])
    lam1_p9 = float(solvers[9].pos_mus[0])
    lam1_p10 = float(sol10.pos_mus[0])
    lam2_p10 = float(sol10.pos_mus[1])
    lam3_p10 = float(sol10.pos_mus[2])

    d1_89 = abs(lam1_p9 - lam1_p8) / lam1_p9
    d1_910 = abs(lam1_p10 - lam1_p9) / lam1_p10
    d2_910 = abs(lam2_p10 - float(solvers[9].pos_mus[1])) / lam2_p10
    d3_910 = abs(lam3_p10 - float(solvers[9].pos_mus[2])) / lam3_p10

    assert abs(lam1_p10 - 4.542088) < 1e-4
    assert lam1_p10 > lam1_sphere_bound
    assert d1_910 < 0.0015, f"p=9->10 lambda_1 drift {d1_910} >= 0.15%"

    ratios = (0.0, 0.2, 0.4, 0.6, 0.8)
    max_s4_asym = 0.0
    max_eta_drift_910 = 0.0
    max_coercivity_formula_err = 0.0
    stiffness_sweep: Dict[str, Dict[str, float]] = {}

    for r in ratios:
        mu = r * lam1_p10
        T10, lmin10 = sol10.kinetic_tensor_3x3(mu)
        T9, _ = solvers[9].kinetic_tensor_3x3(mu)
        ex10, ey10, ez10 = float(T10[0, 0]), float(T10[1, 1]), float(T10[2, 2])
        gxy10 = float(T10[0, 1])
        eiso10 = (ex10 + ey10 + ez10) / 3.0
        eiso9 = float(np.trace(T9)) / 3.0
        drift_910 = abs(eiso10 - eiso9) / eiso10
        coerc_err = abs(lmin10 - (1.0 - abs(mu) / lam1_p10))
        res_x = sol10.driven_pde_residual(np.array([1.0, 0.0, 0.0]), mu) if r > 0.0 else 0.0

        max_s4_asym = max(max_s4_asym, abs(ex10 - ey10) / ex10)
        max_eta_drift_910 = max(max_eta_drift_910, drift_910)
        max_coercivity_formula_err = max(max_coercivity_formula_err, coerc_err)
        stiffness_sweep[f"r_{r:.1f}"] = {
            "mu_over_lam1": r,
            "mu_dK": mu,
            "lambda_min_coercivity": lmin10,
            "eta_x": ex10,
            "eta_z": ez10,
            "eta_iso": eiso10,
            "gamma_xy": gxy10,
            "drift_9_to_10": drift_910,
            "driven_pde_res_x": res_x,
        }

    # Exact subcritical (0.99) vs supercritical (1.05) Arnold coercivity check
    _, lmin_099 = sol10.kinetic_tensor_3x3(0.99 * lam1_p10)
    _, lmin_105 = sol10.kinetic_tensor_3x3(1.05 * lam1_p10)
    assert lmin_099 > 0.0 and abs(lmin_099 - 0.01) < 1e-12
    assert lmin_105 < 0.0 and abs(lmin_105 - (-0.05)) < 1e-12
    assert max_eta_drift_910 < 0.001, f"max eta_iso p=9->10 drift {max_eta_drift_910} >= 0.1%"
    assert max_coercivity_formula_err < 1e-12

    # Low-mu Taylor coefficients & D_{2d} single-cell tensor symmetry audit
    mu_s = 0.05
    Ts, _ = sol10.kinetic_tensor_3x3(mu_s)
    c2_x = (float(Ts[0, 0]) - 1.0) / (mu_s**2)
    c2_z = (float(Ts[2, 2]) - 1.0) / (mu_s**2)
    c2_iso = (2.0 * c2_x + c2_z) / 3.0
    c3_xy = float(Ts[0, 1]) / (mu_s**3)

    mu_06 = 0.6 * lam1_p10
    Tp10, _ = sol10.kinetic_tensor_3x3(+mu_06)
    Tm10, _ = sol10.kinetic_tensor_3x3(-mu_06)
    diag_even_err = float(np.max(np.abs(np.diag(Tp10) - np.diag(Tm10))))
    xy_odd_err = abs(float(Tp10[0, 1] + Tm10[0, 1]))
    xz_yz_zero_err = max(abs(float(Tp10[0, 2])), abs(float(Tp10[1, 2])))
    assert max_s4_asym < 1e-12
    assert diag_even_err < 1e-13
    assert xy_odd_err < 1e-13
    assert xz_yz_zero_err < 1e-13

    # -------------------------------------------------------------------------
    # 2.2 Single-cell 4x4 D_{2d} B_1-irrep odd chiral shear & operator_bank cross-check
    # -------------------------------------------------------------------------
    tvor = _build_tvor_12cell_24port()
    s24: np.ndarray = tvor["s24"]

    m0_cell = _single_cell_port_gram(_V_REF_DISP, np.eye(3))
    m0_l222 = np.array([[3, -1, 0, 0], [-1, 3, 0, 0], [0, 0, 3, -1], [0, 0, -1, 3]], dtype=float) / 24.0
    m0_l222_err = float(np.max(np.abs(m0_cell - m0_l222)))
    assert m0_l222_err < 1e-15

    # World-frame vs pullback isometry sign check (det R = +1 and det R = -1) using solvers[6]
    sol6 = solvers[6]
    mu_iso_chk = 0.6 * sol6.lambda1_curl
    Tp6, _ = sol6.kinetic_tensor_3x3(+mu_iso_chk)
    Tm6, _ = sol6.kinetic_tensor_3x3(-mu_iso_chk)
    max_world_pullback_err = 0.0
    for ci in (0, 1):
        info = tvor["cell_info"][ci]
        sol6_w = _DisphenoidCurlSpectralSolver(info["pts"], 6)
        Tw_direct, _ = sol6_w.kinetic_tensor_3x3(+mu_iso_chk)
        Tw_pull = info["R"] @ (Tp6 if info["detR"] > 0.0 else Tm6) @ info["R"].T
        max_world_pullback_err = max(max_world_pullback_err, float(np.max(np.abs(Tw_direct - Tw_pull))))
    assert max_world_pullback_err < 1e-13

    M_cell_p = _single_cell_port_gram(_V_REF_DISP, Tp10)
    M_cell_m = _single_cell_port_gram(_V_REF_DISP, Tm10)
    M_cell_odd = 0.5 * (M_cell_p - M_cell_m)

    even_pairs = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (1, 0), (2, 3), (3, 2)]
    cross_signs = {(0, 2): -1.0, (0, 3): +1.0, (1, 2): +1.0, (1, 3): -1.0}
    cell_even_block_err = max(abs(float(M_cell_p[a, b] - M_cell_m[a, b])) for a, b in even_pairs)
    gamma_xy_06 = float(Tp10[0, 1])
    cell_odd_formula_err = max(
        abs(float(M_cell_odd[a, b]) - sgn * (gamma_xy_06 / 12.0))
        for (a, b), sgn in cross_signs.items()
    )
    cell_cross_odd_amp = abs(gamma_xy_06) / 12.0
    assert cell_even_block_err < 1e-14
    assert cell_odd_formula_err < 1e-14

    # Direct cross-check against operator_bank.disphenoid_bipartite_port_4
    eta_x_06 = float(Tp10[0, 0])
    eta_z_06 = float(Tp10[2, 2])
    M_bank_p = np.real(
        operator_bank.disphenoid_bipartite_port_4(
            eta_x=eta_x_06, eta_z=eta_z_06, gamma_xy=gamma_xy_06, sign_mu=+1
        )
    )
    M_bank_m = np.real(
        operator_bank.disphenoid_bipartite_port_4(
            eta_x=eta_x_06, eta_z=eta_z_06, gamma_xy=gamma_xy_06, sign_mu=-1
        )
    )
    op_bank_pos_err = float(np.max(np.abs(M_cell_p - M_bank_p)))
    op_bank_neg_err = float(np.max(np.abs(M_cell_m - M_bank_m)))
    op_bank_max_err = max(op_bank_pos_err, op_bank_neg_err)
    P_mirror = np.array(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=float,
    )
    mirror_conj_err = float(np.max(np.abs(P_mirror @ M_bank_p @ P_mirror - M_bank_m)))
    assert op_bank_max_err < 1e-13, f"operator_bank mismatch: {op_bank_max_err}"
    assert mirror_conj_err < 1e-14, f"Mirror conjugation mismatch: {mirror_conj_err}"

    # -------------------------------------------------------------------------
    # 2.3 12-cell bipartite V_+ (+) V_- cubic O_h macroscopic homogenization
    # -------------------------------------------------------------------------
    _, d2_0 = _assemble_m24_d2(tvor, np.eye(3), np.eye(3), np.zeros(3), "bipartite_pos")
    d2_0 = np.real(d2_0)
    A_flux = np.zeros((3, 24), dtype=float)
    for info in tvor["cell_info"]:
        pts = info["pts"]
        c = info["centroid"]
        u_inc = (c[None, :] - pts) / (3.0 * vol_expected)
        for a in range(4):
            A_flux[:, info["f_ids"][a]] += (vol_expected / 64.0) * info["sgns"][a] * u_inc[a]
    assert np.max(np.abs(A_flux @ s24 - np.eye(3))) < 1e-14
    C_con = np.vstack([d2_0, A_flux])
    _, sv, vh = np.linalg.svd(C_con)
    K_int = vh[np.sum(sv > 1e-10) :].T
    assert K_int.shape == (24, 10)

    max_kmac_err = 0.0
    max_keff_bip_err = 0.0
    max_spec_swap_err = 0.0
    max_kint_bip_err = 0.0
    max_c2_rich_err = 0.0
    max_c2_aniso = 0.0
    uni_soft_06 = 0.0
    uni_soft_08 = 0.0
    kint_uni_06 = 0.0
    homog_sweep: Dict[str, Dict[str, float]] = {}

    dirs = ([1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0])
    eps1, eps2 = 2.0e-3, 1.0e-3

    for r in ratios:
        mu = r * lam1_p10
        Tp, _ = sol10.kinetic_tensor_3x3(+mu)
        Tm, _ = sol10.kinetic_tensor_3x3(-mu)
        eta_iso = (2.0 * float(Tp[0, 0]) + float(Tp[2, 2])) / 3.0

        m_bip_p = np.real(_assemble_m24_d2(tvor, Tp, Tm, np.zeros(3), "bipartite_pos")[0])
        m_bip_n = np.real(_assemble_m24_d2(tvor, Tp, Tm, np.zeros(3), "bipartite_neg")[0])
        m_uni_p = np.real(_assemble_m24_d2(tvor, Tp, Tm, np.zeros(3), "uniform_pos")[0])

        K_mac_p = (s24.T @ m_bip_p @ s24) / 64.0
        K_mac_n = (s24.T @ m_bip_n @ s24) / 64.0
        kmac_err = max(
            float(np.max(np.abs(K_mac_p - eta_iso * np.eye(3)))),
            float(np.max(np.abs(K_mac_n - eta_iso * np.eye(3)))),
        )
        spec_swap_err = float(np.max(np.abs(np.linalg.eigvalsh(m_bip_p) - np.linalg.eigvalsh(m_bip_n))))

        smk_bip = s24.T @ m_bip_p @ K_int
        kint_bip_err = float(np.max(np.abs(smk_bip)))
        K_eff_bip = K_mac_p - (smk_bip @ np.linalg.solve(K_int.T @ m_bip_p @ K_int, smk_bip.T)) / 64.0
        keff_bip_err = float(np.max(np.abs(K_eff_bip - eta_iso * np.eye(3))))

        smk_uni = s24.T @ m_uni_p @ K_int
        K_mac_uni = (s24.T @ m_uni_p @ s24) / 64.0
        K_eff_uni = K_mac_uni - (smk_uni @ np.linalg.solve(K_int.T @ m_uni_p @ K_int, smk_uni.T)) / 64.0
        uni_soft = float(K_eff_uni[0, 0] - eta_iso) / eta_iso
        if abs(r - 0.6) < 1e-9:
            uni_soft_06 = uni_soft
            kint_uni_06 = float(np.max(np.abs(smk_uni)))
        if abs(r - 0.8) < 1e-9:
            uni_soft_08 = uni_soft

        c2_rich_dirs: List[float] = []
        for dvec in dirs:
            kh = np.array(dvec, dtype=float) / np.linalg.norm(dvec)
            c2_vals = []
            for eps in (eps1, eps2):
                mk, d2k = _assemble_m24_d2(tvor, Tp, Tm, eps * kh, "bipartite_pos")
                l_sound = (3.0 / 16.0) * (d2k @ np.linalg.solve(mk, d2k.conj().T))
                l_sound = 0.5 * (l_sound + l_sound.conj().T)
                ev_s = np.sort(np.real(np.linalg.eigvalsh(l_sound)))
                c2_vals.append(float(ev_s[0]) / (eps**2))
            c2_rich_dirs.append((4.0 * c2_vals[1] - c2_vals[0]) / 3.0)

        inv_eta = 1.0 / eta_iso
        c2_err = max(abs(v - inv_eta) for v in c2_rich_dirs)
        c2_aniso = max(c2_rich_dirs) - min(c2_rich_dirs)

        max_kmac_err = max(max_kmac_err, kmac_err)
        max_keff_bip_err = max(max_keff_bip_err, keff_bip_err)
        max_spec_swap_err = max(max_spec_swap_err, spec_swap_err)
        max_kint_bip_err = max(max_kint_bip_err, kint_bip_err)
        max_c2_rich_err = max(max_c2_rich_err, c2_err)
        max_c2_aniso = max(max_c2_aniso, c2_aniso)

        homog_sweep[f"r_{r:.1f}"] = {
            "eta_iso": eta_iso,
            "inv_eta_iso": inv_eta,
            "kmac_err": kmac_err,
            "keff_bip_err": keff_bip_err,
            "spec_swap_err": spec_swap_err,
            "kint_bip_err": kint_bip_err,
            "c2_100": c2_rich_dirs[0],
            "c2_110": c2_rich_dirs[1],
            "c2_111": c2_rich_dirs[2],
            "c2_rich_err": c2_err,
            "c2_aniso": c2_aniso,
            "uniform_softening_rel": uni_soft,
        }

    # Verify uniform single-chirality Bloch c_sound^2 at mu = 0.6 lam1 matches 1 / K_eff_uni
    m_uni06 = np.real(_assemble_m24_d2(tvor, Tp10, Tm10, np.zeros(3), "uniform_pos")[0])
    smk_u06 = s24.T @ m_uni06 @ K_int
    K_eff_u06 = (s24.T @ m_uni06 @ s24) / 64.0 - (
        smk_u06 @ np.linalg.solve(K_int.T @ m_uni06 @ K_int, smk_u06.T)
    ) / 64.0
    mk_u, d2k_u = _assemble_m24_d2(tvor, Tp10, Tm10, eps2 * np.array([1.0, 0.0, 0.0]), "uniform_pos")
    ls_u = (3.0 / 16.0) * (d2k_u @ np.linalg.solve(mk_u, d2k_u.conj().T))
    c2_uni_06 = float(np.sort(np.real(np.linalg.eigvalsh(0.5 * (ls_u + ls_u.conj().T))))[0]) / (eps2**2)
    c2_uni_schur_err = abs(c2_uni_06 - 1.0 / float(K_eff_u06[0, 0]))

    assert max_kmac_err < 1e-13
    assert max_keff_bip_err < 1e-13
    assert max_spec_swap_err < 1e-13
    assert max_kint_bip_err < 1e-13
    assert max_c2_rich_err < 1e-5
    assert max_c2_aniso < 1e-6
    assert uni_soft_06 < -3.0e-3 and uni_soft_08 < -3.0e-2
    assert c2_uni_schur_err < 1e-6

    # -------------------------------------------------------------------------
    # 2.4 Bijective Moffatt Helicity Lock H_cell <-> mu_*
    # -------------------------------------------------------------------------
    ux = np.array([1.0, 0.0, 0.0], dtype=float)
    uy = np.array([0.0, 1.0, 0.0], dtype=float)
    uz = np.array([0.0, 0.0, 1.0], dtype=float)
    e_pot = 0.5 * sol10.vol  # 8/3 for unit |u_0| = 1
    analytic_floor_2epot = 2.0 * e_pot  # exact 16/3

    h_poly_fast, _, _ = sol10.moffatt_helicity(ux, mu_06)
    h_poly_brute = sol10.direct_poly_helicity_bruteforce(ux, mu_06)
    hel_op_err = abs(h_poly_fast - h_poly_brute) / abs(h_poly_brute)
    assert hel_op_err < 1e-13

    h_poly_to_belt_gap: Dict[int, float] = {}
    for p in (6, 8, 10):
        sp_sol = solvers[p]
        mu_p = 0.6 * sp_sol.lambda1_curl
        hpx, hbx, _ = sp_sol.moffatt_helicity(ux, mu_p)
        hpz, hbz, _ = sp_sol.moffatt_helicity(uz, mu_p)
        hp_iso = (2.0 * hpx + hpz) / 3.0
        hb_iso = (2.0 * hbx + hbz) / 3.0
        h_poly_to_belt_gap[p] = (hp_iso - hb_iso) / hb_iso

    r_grid = np.linspace(-0.85, +0.85, 85)
    mu_grid = r_grid * lam1_p10
    h_poly_x = np.zeros_like(mu_grid)
    h_poly_y = np.zeros_like(mu_grid)
    h_poly_z = np.zeros_like(mu_grid)
    h_poly_iso = np.zeros_like(mu_grid)
    h_belt_iso = np.zeros_like(mu_grid)

    for idx, mu in enumerate(mu_grid):
        hpx, hbx, _ = sol10.moffatt_helicity(ux, float(mu))
        hpy, hby, _ = sol10.moffatt_helicity(uy, float(mu))
        hpz, hbz, _ = sol10.moffatt_helicity(uz, float(mu))
        h_poly_x[idx] = hpx
        h_poly_y[idx] = hpy
        h_poly_z[idx] = hpz
        h_poly_iso[idx] = (hpx + hpy + hpz) / 3.0
        h_belt_iso[idx] = (hbx + hby + hbz) / 3.0

    nz = np.abs(r_grid) > 1e-12
    odd_err_x = float(np.max(np.abs(h_poly_x[nz] + h_poly_x[::-1][nz]) / np.abs(h_poly_x[nz])))
    odd_err_y = float(np.max(np.abs(h_poly_y[nz] + h_poly_y[::-1][nz]) / np.abs(h_poly_y[nz])))
    odd_err_z = float(np.max(np.abs(h_poly_z[nz] + h_poly_z[::-1][nz]) / np.abs(h_poly_z[nz])))
    odd_err_iso = float(np.max(np.abs(h_poly_iso[nz] + h_poly_iso[::-1][nz]) / np.abs(h_poly_iso[nz])))
    odd_err_belt = float(np.max(np.abs(h_belt_iso[nz] + h_belt_iso[::-1][nz]) / np.abs(h_belt_iso[nz])))
    odd_err_max = max(odd_err_x, odd_err_y, odd_err_z, odd_err_iso, odd_err_belt)
    s4_hel_err = float(np.max(np.abs(h_poly_x[nz] - h_poly_y[nz]) / np.abs(h_poly_x[nz])))

    h_net_bip_abs_max = float(np.max(np.abs(6.0 * h_poly_iso + 6.0 * h_poly_iso[::-1])))
    h_net_bip_rel_max = float(
        np.max(np.abs(6.0 * h_poly_iso[nz] + 6.0 * h_poly_iso[::-1][nz]) / (12.0 * np.abs(h_poly_iso[nz])))
    )
    h_stag_06 = 12.0 * abs(
        float(sol10.moffatt_helicity(ux, mu_06)[0]) * (2.0 / 3.0)
        + float(sol10.moffatt_helicity(uz, mu_06)[0]) * (1.0 / 3.0)
    )

    dmu = np.diff(mu_grid)
    min_dh_dmu_poly_iso = float(np.min(np.diff(h_poly_iso) / dmu))
    min_dh_dmu_belt = float(np.min(np.diff(h_belt_iso) / dmu))

    assert odd_err_iso < 5e-14 and odd_err_belt < 5e-14 and odd_err_max < 1e-13
    assert s4_hel_err < 1e-12
    assert h_net_bip_rel_max < 5e-14
    assert min_dh_dmu_poly_iso > 5.3
    assert min_dh_dmu_belt >= analytic_floor_2epot - 1e-10

    def _h_cell_iso(mu: float, use_poly: bool = True) -> Tuple[float, float]:
        hpx, hbx, ex = sol10.moffatt_helicity(ux, mu)
        hpz, hbz, ez = sol10.moffatt_helicity(uz, mu)
        h_val = (2.0 * hpx + hpz) / 3.0 if use_poly else (2.0 * hbx + hbz) / 3.0
        eta_iso = (2.0 * ex + ez) / 3.0
        return h_val / e_pot, eta_iso

    def _solve_mu_star(target_h_cell: float, use_poly: bool = True) -> Tuple[float, float]:
        mu_star = float(
            brentq(lambda m: _h_cell_iso(m, use_poly)[0] - target_h_cell, 0.0, 0.98 * lam1_p10, xtol=1e-13, rtol=1e-13)
        )
        h_chk, eta_iso = _h_cell_iso(mu_star, use_poly)
        assert abs(h_chk - target_h_cell) < 1e-11
        return mu_star, eta_iso

    helicity_benchmarks: Dict[str, Dict[str, float]] = {}
    for hc in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0):
        mu_p, eta_p = _solve_mu_star(hc, use_poly=True)
        mu_b, eta_b = _solve_mu_star(hc, use_poly=False)
        helicity_benchmarks[f"h_{hc:.1f}"] = {
            "h_cell": hc,
            "mu_star_poly": mu_p,
            "mu_over_lam1_poly": mu_p / lam1_p10,
            "eta_iso_poly": eta_p,
            "mu_star_belt": mu_b,
            "eta_iso_belt": eta_b,
            "c2_sound": 1.0 / eta_p,
        }

    l223_compensation: Dict[str, Dict[str, float]] = {}
    for label, eta_bern in (("gamma2_gp", 0.9381), ("gamma3_bps", 0.9659)):
        target_eta = 1.0 / eta_bern
        mu_comp = float(brentq(lambda m: _h_cell_iso(m, True)[1] - target_eta, 0.0, 0.9 * lam1_p10, xtol=1e-13))
        hc_comp, _ = _h_cell_iso(mu_comp, True)
        l223_compensation[label] = {
            "eta_bern": eta_bern,
            "target_eta_rot": target_eta,
            "mu_star": mu_comp,
            "mu_over_lam1": mu_comp / lam1_p10,
            "h_cell": hc_comp,
        }

    return {
        "vol_cell": vol_expected,
        "lam1_sphere_bound": lam1_sphere_bound,
        "p_convergence_table": p_table,
        "lam1_p8": lam1_p8,
        "lam1_p9": lam1_p9,
        "lam1_p10": lam1_p10,
        "lam2_p10": lam2_p10,
        "lam3_p10": lam3_p10,
        "d1_8_to_9": d1_89,
        "d1_9_to_10": d1_910,
        "d2_9_to_10": d2_910,
        "d3_9_to_10": d3_910,
        "max_eta_drift_9_to_10": max_eta_drift_910,
        "max_coercivity_formula_err": max_coercivity_formula_err,
        "lambda_min_099": lmin_099,
        "lambda_min_105": lmin_105,
        "stiffness_sweep": stiffness_sweep,
        "low_mu_taylor": {"c2_x": c2_x, "c2_z": c2_z, "c2_iso": c2_iso, "c3_xy": c3_xy},
        "d2d_symmetry": {
            "s4_asym": max_s4_asym,
            "diag_even_err": diag_even_err,
            "xy_odd_err": xy_odd_err,
            "xz_yz_zero_err": xz_yz_zero_err,
            "m0_l222_err": m0_l222_err,
            "world_pullback_err": max_world_pullback_err,
            "cell_even_block_err": cell_even_block_err,
            "cell_cross_odd_amp_06": cell_cross_odd_amp,
            "cell_odd_formula_err": cell_odd_formula_err,
            "operator_bank_pos_err": op_bank_pos_err,
            "operator_bank_neg_err": op_bank_neg_err,
            "operator_bank_max_err": op_bank_max_err,
            "mirror_conj_err": mirror_conj_err,
        },
        "homogenization_12cell": {
            "axis_counts": tvor["axis_counts"],
            "bipartite_axis_counts": tvor["bipartite_axis_counts"],
            "internal_loop_dim": int(K_int.shape[1]),
            "max_kmac_err": max_kmac_err,
            "max_keff_bip_err": max_keff_bip_err,
            "max_spec_swap_err": max_spec_swap_err,
            "max_kint_bip_err": max_kint_bip_err,
            "max_c2_rich_err": max_c2_rich_err,
            "max_c2_aniso": max_c2_aniso,
            "uniform_softening_06": uni_soft_06,
            "uniform_softening_08": uni_soft_08,
            "kint_uni_06": kint_uni_06,
            "c2_uni_06": c2_uni_06,
            "c2_uni_schur_err": c2_uni_schur_err,
            "sweep": homog_sweep,
        },
        "helicity_lock": {
            "hel_op_bruteforce_err": hel_op_err,
            "h_poly_to_belt_rel_gap": h_poly_to_belt_gap,
            "odd_err_iso": odd_err_iso,
            "odd_err_belt": odd_err_belt,
            "odd_err_max": odd_err_max,
            "s4_hel_err": s4_hel_err,
            "h_net_bip_abs_max": h_net_bip_abs_max,
            "h_net_bip_rel_max": h_net_bip_rel_max,
            "h_stag_06": h_stag_06,
            "analytic_floor_2epot": analytic_floor_2epot,
            "min_dh_dmu_belt": min_dh_dmu_belt,
            "min_dh_dmu_poly_iso": min_dh_dmu_poly_iso,
            "benchmarks": helicity_benchmarks,
            "l223_compensation": l223_compensation,
        },
        "elapsed_s": time.perf_counter() - t0,
        "passed_assertions": True,
    }


def run_round19_beltrami_kport_bundle() -> Dict[str, Any]:
    """Run both verified Round 19 Master Key #1 sections and return the combined audit bundle."""
    t0 = time.perf_counter()
    sec1 = section1_unpinned_beltrami_triad_and_bipartite_nogo()
    sec2 = section2_confined_disphenoid_homogenization_and_helicity_lock()
    elapsed_s = time.perf_counter() - t0
    passed_all = bool(sec1["passed_assertions"] and sec2["passed_assertions"])
    assert passed_all
    return {
        "section1": sec1,
        "section2": sec2,
        "elapsed_s": elapsed_s,
        "passed_all_assertions": passed_all,
    }
