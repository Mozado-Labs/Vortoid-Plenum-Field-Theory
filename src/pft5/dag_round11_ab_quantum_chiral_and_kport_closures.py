"""Round 11 DAG-First Lock #1 (Drills A + B): CERTIFIED_BU Quantum Chiral, Lattice 1-Loop QED, & 3D Disphenoid Core/Wake Closures.

Standalone module (not eagerly imported in `pft5/__init__.py`) backing three
`CERTIFIED_BU` DAG nodes promoted from Round 11 + Phase 2 Drills A & B:
  1. `L2.2.3_DISPHENOID_DIRICHLET_THOMSON_BERNOULLI_AND_OSEEN_WAKE`
  2. `L6.1.6_PATI_SALAM_SHAMIR_DW_AND_OVERLAP_GINSPARG_WILSON`
  3. `L6.4.4_NATIVE_TVOR_LATTICE_1LOOP_QED_BETA_AND_SCHWINGER_EH`
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.sparse import bmat, coo_matrix, csc_matrix, diags, eye as speye
from scipy.sparse.linalg import LinearOperator, cg, eigsh, gmres
from scipy.spatial import Voronoi
import sympy as sp

from pft5.spinar_cell import PERIOD, kelvin_center_edges, kelvin_center_vertices
from pft5.tvor_1loop_cps_and_discrete_sakharov import _tvor_dec_bundle


# =============================================================================
# Shared Magnetic Peierls T_Vor Cochain Builder (Symanzik r_1 = 2)
# =============================================================================

def _build_mag_leo_factory():
    verts = kelvin_center_vertices()
    basis = np.asarray(verts, float)
    shifts = [np.asarray((sx, sy, sz), float) * PERIOD for sx, sy, sz in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([basis + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))

    def _canon_sh(pts_t):
        pts_t = tuple(sorted(pts_t))
        p0 = pts_t[0]
        sh = ((p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4)
        return tuple((q[0] - sh[0], q[1] - sh[1], q[2] - sh[2]) for q in pts_t), sh

    def _vid_sh(p):
        sh = ((p[0] // 4) * 4, (p[1] // 4) * 4, (p[2] // 4) * 4)
        pr = (p[0] - sh[0], p[1] - sh[1], p[2] - sh[2])
        return (0 if pr == (0, 0, 0) else 1), sh

    tets1, tris1, segs1, tris_d, segs_d = [], [], [], {}, {}
    for idx in range(orig * 12, (orig + 1) * 12):
        reg = vor.regions[vor.point_region[idx]]
        tc, _ = _canon_sh(tuple(sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg])))
        tets1.append(tc)
        for ki in range(4):
            trc, _ = _canon_sh(tuple(tc[j] for j in range(4) if j != ki))
            if trc not in tris_d:
                tris_d[trc] = len(tris1)
                tris1.append(trc)
            for mi in range(3):
                sgc, _ = _canon_sh(tuple(trc[j] for j in range(3) if j != mi))
                if sgc not in segs_d:
                    segs_d[sgc] = len(segs1)
                    segs1.append(sgc)

    st1_1 = np.array([0.5 if sum((vb[d] - va[d]) ** 2 for d in range(3)) == 16 else 1.0 for va, vb in segs1])
    s0, s2, s3 = 24.0, 3.0 / 16.0, 9.0 / 64.0

    def _peierls_link(pa, pb, qB: float) -> complex:
        return complex(np.exp(1j * qB * 0.5 * (pa[0] + pb[0]) * (pb[1] - pa[1])))

    def _build_mag_leo(Nx: int, n_flux: int, ky: float, kz: float) -> np.ndarray:
        qB = (2.0 * math.pi * n_flux) / (16.0 * Nx)
        d0 = np.zeros((14 * Nx, 2 * Nx), complex)
        d1 = np.zeros((24 * Nx, 14 * Nx), complex)
        d2 = np.zeros((12 * Nx, 24 * Nx), complex)

        def _wrap_x(p):
            ix = p[0] // 4
            return ix % Nx, ix // Nx, p[1] // 4, p[2] // 4

        def _gphase(y_coord: float, w_x: int, wy: int, wz: int) -> complex:
            return complex(np.exp(1j * (ky * (4.0 * wy) + kz * (4.0 * wz) + qB * (4.0 * Nx * w_x) * y_coord)))

        for cell in range(Nx):
            xoff = 4 * cell
            for ei, (va, vb) in enumerate(segs1):
                pa, pb = (va[0] + xoff, va[1], va[2]), (vb[0] + xoff, vb[1], vb[2])
                ia, _ = _vid_sh(pa)
                ib, _ = _vid_sh(pb)
                ca, wxa, wya, wza = _wrap_x(pa)
                cb, wxb, wyb, wzb = _wrap_x(pb)
                u_ab = _peierls_link(pa, pb, qB)
                d0[14 * cell + ei, 2 * cb + ib] += np.conj(u_ab) * _gphase(pb[1] - 4 * wyb, wxb, wyb, wzb)
                d0[14 * cell + ei, 2 * ca + ia] -= _gphase(pa[1] - 4 * wya, wxa, wya, wza)
            for fi, (v0, v1, v2) in enumerate(tris1):
                p0, p1, p2 = (v0[0] + xoff, v0[1], v0[2]), (v1[0] + xoff, v1[1], v1[2]), (v2[0] + xoff, v2[1], v2[2])
                u01 = _peierls_link(p0, p1, qB)
                for (qa, qb), sgn_f, tr_fac in (((p0, p1), 1.0, 1.0), ((p1, p2), 1.0, np.conj(u01)), ((p0, p2), -1.0, 1.0)):
                    sg, sh = _canon_sh((qa, qb))
                    ei = segs_d[sg]
                    c_e, wxe, wye, wze = _wrap_x(sh)
                    sgn_e = 1.0 if qa < qb else -1.0
                    base_e = min(qa, qb)
                    d1[24 * cell + fi, 14 * c_e + ei] += sgn_f * sgn_e * tr_fac * _gphase(base_e[1] - 4 * wye, wxe, wye, wze)
            for ci, (v0, v1, v2, v3) in enumerate(tets1):
                p0, p1, p2, p3 = (v0[0] + xoff, v0[1], v0[2]), (v1[0] + xoff, v1[1], v1[2]), (v2[0] + xoff, v2[1], v2[2]), (v3[0] + xoff, v3[1], v3[2])
                u01 = _peierls_link(p0, p1, qB)
                for tri_pts, sgn_c, tr_fac in (
                    ((p1, p2, p3), 1.0, np.conj(u01)),
                    ((p0, p2, p3), -1.0, 1.0),
                    ((p0, p1, p3), 1.0, 1.0),
                    ((p0, p1, p2), -1.0, 1.0),
                ):
                    tr, sh = _canon_sh(tri_pts)
                    fi = tris_d[tr]
                    c_f, wxf, wyf, wzf = _wrap_x(sh)
                    base_f = min(tri_pts)
                    d2[12 * cell + ci, 24 * c_f + fi] += sgn_c * tr_fac * _gphase(base_f[1] - 4 * wyf, wxf, wyf, wzf)

        s0_v, s1_v, s2_v, s3_v = np.full(2 * Nx, s0), np.tile(st1_1, Nx), np.full(24 * Nx, s2), np.full(12 * Nx, s3)
        b0 = np.diag(np.sqrt(s1_v)) @ d0 @ np.diag(1.0 / np.sqrt(s0_v))
        b1 = np.diag(np.sqrt(s2_v)) @ d1 @ np.diag(1.0 / np.sqrt(s1_v))
        b2 = np.diag(np.sqrt(s3_v)) @ d2 @ np.diag(1.0 / np.sqrt(s2_v))
        return np.block([[b0, b1.conj().T], [np.zeros((12 * Nx, 2 * Nx)), b2]])

    return _build_mag_leo


# =============================================================================
# 1. L6.1.6: Pati-Salam 16-Weyl, 5D Shamir DW, & 4D Neuberger Overlap GW
# =============================================================================

@dataclass(frozen=True)
class PatiSalamShamirOverlapResult:
    sin2_theta_w0_exact: bool
    all_16_anomalies_zero: bool
    shamir_decay_ratio_err: float
    shamir_wall_3layer_frac: float
    shamir_cone_anisotropy: float
    overlap_max_gw_err: float
    overlap_max_chiral_proj_err: float
    overlap_gamma_zero_count: int
    overlap_corner_min_gap: float
    overlap_cone_speed_err: float
    single_wall_chiral_splitting_ratio: float


def verify_pati_salam_shamir_dw_and_overlap_ginsparg_wilson() -> PatiSalamShamirOverlapResult:
    # (1) Full 16-Weyl Pati-Salam generation on (3_GV + 1_TVor) x 2_taste
    B_minus_L = sp.diag(sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 3), -1)
    q_up = [sp.Rational(1, 2) + sp.Rational(1, 2) * B_minus_L[i, i] for i in range(4)]
    q_dn = [-sp.Rational(1, 2) + sp.Rational(1, 2) * B_minus_L[i, i] for i in range(4)]
    gen16_Q = q_up + q_dn + [-q for q in (q_up + q_dn)]
    q_p = 2 * q_up[0] + q_dn[0]
    q_n = q_up[0] + 2 * q_dn[0]
    q_nu, q_e = q_up[3], q_dn[3]
    sin2_tw0 = sp.simplify(sp.Integer(2) / sum(q**2 for q in gen16_Q))
    sin2_ok = bool(sin2_tw0 == sp.Rational(3, 8) and abs(q_p) == abs(q_e) == 1 and q_n == 0 and q_nu == 0)
    anom_ok = bool(sum(gen16_Q) == 0 and sum(q**3 for q in gen16_Q) == 0 and sp.trace(B_minus_L) == 0)

    # (2) 5D Shamir Domain-Wall localization & isotropic cone on T_Vor (Symanzik r_1=2)
    dec, *_ = _tvor_dec_bundle()
    is_sq = np.isclose(dec.star1, 0.5)
    st1_r2 = np.where(is_sq, 0.5, 1.0)
    s0, s2, s3 = 24.0, 3.0 / 16.0, 9.0 / 64.0

    def _build_leo(kv: np.ndarray) -> np.ndarray:
        d0k, d1k, d2k = dec.build_mats(kv)
        b0 = np.diag(np.sqrt(st1_r2)) @ d0k @ np.diag(1.0 / np.sqrt(np.full(2, s0)))
        b1 = np.diag(np.sqrt(np.full(24, s2))) @ d1k @ np.diag(1.0 / np.sqrt(st1_r2))
        b2 = np.diag(np.sqrt(np.full(12, s3))) @ d2k @ np.diag(1.0 / np.sqrt(np.full(24, s2)))
        return np.block([[b0, b1.conj().T], [np.zeros((12, 2)), b2]])

    L5, M0_dw, r_dw = 12, 0.35, 1.2
    leo0 = _build_leo(np.zeros(3))
    de0, do0 = leo0.conj().T @ leo0, leo0 @ leo0.conj().T
    s_up, s_dn, i_l5 = np.eye(L5, k=1), np.eye(L5, k=-1), np.eye(L5)
    ae0 = np.kron(i_l5, (1.0 - M0_dw) * np.eye(26) + r_dw * de0) - np.kron(s_dn, np.eye(26))
    ao0 = np.kron(i_l5, (1.0 - M0_dw) * np.eye(26) + r_dw * do0) - np.kron(s_up, np.eye(26))
    d5_0 = np.block([[ae0, 1j * np.kron(i_l5, leo0.conj().T)], [1j * np.kron(i_l5, leo0), ao0]])
    _, _, vh0 = np.linalg.svd(d5_0, full_matrices=False)
    v8 = vh0[-8:, :].conj()
    w_odd = np.array([np.sum(np.abs(v8[:, 26 * L5 + 26 * s : 26 * L5 + 26 * (s + 1)]) ** 2) for s in range(L5)]) / 4.0
    decay_ratio_err = abs(float(w_odd[1] / w_odd[0]) - (1.0 - M0_dw) ** 2)
    wall_3frac = float(np.sum(w_odd[:3]))

    c_dw = []
    z5_dw = M0_dw * (2.0 - M0_dw)
    for dvec in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
        kv = 0.02 * np.array(dvec, float) / np.linalg.norm(dvec)
        leo = _build_leo(kv)
        de, do = leo.conj().T @ leo, leo @ leo.conj().T
        ae = np.kron(i_l5, (1.0 - M0_dw) * np.eye(26) + r_dw * de) - np.kron(s_dn, np.eye(26))
        ao = np.kron(i_l5, (1.0 - M0_dw) * np.eye(26) + r_dw * do) - np.kron(s_up, np.eye(26))
        d5 = np.block([[ae, 1j * np.kron(i_l5, leo.conj().T)], [1j * np.kron(i_l5, leo), ao]])
        c_dw.append(float(np.linalg.svd(d5, compute_uv=False)[-1]) / (0.02 * z5_dw))
    shamir_aniso = max(c_dw) - min(c_dw)

    # (3) 4D Neuberger Overlap Operator D_ov & Exact Ginsparg-Wilson Identity
    Gamma = np.diag(np.concatenate([np.ones(26), -np.ones(26)])).astype(complex)
    r_ov, M0_ov = 1.0, 0.35
    a_ov = 1.0 / M0_ov

    def _build_ov(kv: np.ndarray):
        leo = _build_leo(kv)
        de, do = leo.conj().T @ leo, leo @ leo.conj().T
        dkd = np.block([[np.zeros((26, 26), complex), 1j * leo.conj().T], [1j * leo, np.zeros((26, 26), complex)]])
        lap = np.block([[de, np.zeros((26, 26), complex)], [np.zeros((26, 26), complex), do]])
        hw = Gamma @ (dkd + r_ov * lap - M0_ov * np.eye(52, dtype=complex))
        evals, evecs = eigh(hw)
        eps_w = (evecs * np.sign(evals)[None, :]) @ evecs.conj().T
        dov = M0_ov * (np.eye(52, dtype=complex) + Gamma @ eps_w)
        gw_e = float(np.max(np.abs(dov @ Gamma + Gamma @ dov - a_ov * (dov @ Gamma @ dov))))
        ghat = Gamma @ (np.eye(52, dtype=complex) - a_ov * dov)
        ch_e = float(np.max(np.abs(Gamma @ dov + dov @ ghat)))
        return dov, gw_e, ch_e

    max_gw, max_ch = 0.0, 0.0
    dov_g, gwg, chg = _build_ov(np.zeros(3))
    max_gw, max_ch = max(max_gw, gwg), max(max_ch, chg)
    n_zero_g = int(np.sum(np.linalg.svd(dov_g, compute_uv=False) < 1e-12))

    _, gwp, chp = _build_ov(np.array([0.21, -0.37, 0.49]))
    max_gw, max_ch = max(max_gw, gwp), max(max_ch, chp)
    corner_gaps = []
    for kv in (
        np.array([math.pi / 4, 0.0, 0.0]),
        np.array([math.pi / 4, math.pi / 4, 0.0]),
        np.array([math.pi / 4, math.pi / 4, math.pi / 4]),
    ):
        dov_c, gwc, chc = _build_ov(kv)
        max_gw, max_ch = max(max_gw, gwc), max(max_ch, chc)
        corner_gaps.append(float(np.linalg.svd(dov_c, compute_uv=False)[-1]))

    cone_errs = []
    for dvec in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
        kv = 0.005 * np.array(dvec, float) / np.linalg.norm(dvec)
        dov_k, *_ = _build_ov(kv)
        cone_errs.append(abs(float(np.linalg.svd(dov_k, compute_uv=False)[-1]) / 0.005 - 1.0))

    # (4) Single-Wall Chiral U(1)_L Magnetic Gauging on 5D Shamir Slab (Nx=4, L5=8, M0=0.45, ky=0.14)
    build_mag = _build_mag_leo_factory()
    Nx_w, L5_w, M0_w, ky_w = 4, 8, 0.45, 0.14
    Nch = 26 * Nx_w
    leo_B = build_mag(Nx_w, 1, ky_w, 0.0)
    leo_0 = build_mag(Nx_w, 0, ky_w, 0.0)
    de_B, do_B = leo_B.conj().T @ leo_B, leo_B @ leo_B.conj().T
    de_0, do_0 = leo_0.conj().T @ leo_0, leo_0 @ leo_0.conj().T
    blocks_ae = [[None for _ in range(L5_w)] for _ in range(L5_w)]
    blocks_ao = [[None for _ in range(L5_w)] for _ in range(L5_w)]
    blocks_eo = [[None for _ in range(L5_w)] for _ in range(L5_w)]
    blocks_oe = [[None for _ in range(L5_w)] for _ in range(L5_w)]
    i_ch = speye(Nch, format="csc", dtype=complex)
    for s in range(L5_w):
        de_s, do_s, leo_s = (de_B, do_B, leo_B) if s >= L5_w // 2 else (de_0, do_0, leo_0)
        blocks_ae[s][s] = csc_matrix((1.0 - M0_w) * np.eye(Nch) + de_s)
        blocks_ao[s][s] = csc_matrix((1.0 - M0_w) * np.eye(Nch) + do_s)
        blocks_eo[s][s] = csc_matrix(1j * leo_s.conj().T)
        blocks_oe[s][s] = csc_matrix(1j * leo_s)
        if s > 0:
            blocks_ae[s][s - 1] = -i_ch
        if s + 1 < L5_w:
            blocks_ao[s][s + 1] = -i_ch
    d5_w = bmat(
        [
            [bmat(blocks_ae, format="csc"), bmat(blocks_eo, format="csc")],
            [bmat(blocks_oe, format="csc"), bmat(blocks_ao, format="csc")],
        ],
        format="csc",
    )
    h_sq = (d5_w.conj().T @ d5_w).tocsc()
    evals_w, evecs_w = eigsh(h_sq, k=10, sigma=-1e-9, which="LM")
    idx_w = np.argsort(np.maximum(np.real(evals_w), 0.0))
    svs_w = np.sqrt(np.maximum(np.real(evals_w[idx_w]), 0.0))
    vecs_w = evecs_w[:, idx_w]
    half, split = Nch * L5_w, Nch * (L5_w // 2)
    l_e = [float(svs_w[j]) for j in range(10) if float(np.sum(np.abs(vecs_w[split:half, j]) ** 2)) > 0.7]
    r_e = [float(svs_w[j]) for j in range(10) if float(np.sum(np.abs(vecs_w[half : half + split, j]) ** 2)) > 0.7]
    chiral_ratio = min(r_e) / min(l_e)

    return PatiSalamShamirOverlapResult(
        sin2_theta_w0_exact=sin2_ok,
        all_16_anomalies_zero=anom_ok,
        shamir_decay_ratio_err=decay_ratio_err,
        shamir_wall_3layer_frac=wall_3frac,
        shamir_cone_anisotropy=shamir_aniso,
        overlap_max_gw_err=max_gw,
        overlap_max_chiral_proj_err=max_ch,
        overlap_gamma_zero_count=n_zero_g,
        overlap_corner_min_gap=min(corner_gaps),
        overlap_cone_speed_err=max(cone_errs),
        single_wall_chiral_splitting_ratio=chiral_ratio,
    )


# =============================================================================
# 2. L6.4.4: Native T_Vor Lattice 1-Loop QED Beta & All-Orders Schwinger EH
# =============================================================================

@dataclass(frozen=True)
class NativeTVorLatticeQEDResult:
    witten_magnetic_bijection_err: float
    schwinger_nf1_ratio: float
    schwinger_nf2_ratio: float
    beta_slope_tot_ratio: float
    beta_slope_ir_ratio: float
    optical_pv_improves_beta: bool
    c4_paramagnetic_negative: bool
    eh_m020_ratio: float


def verify_native_tvor_lattice_1loop_qed_beta_and_schwinger_eh() -> NativeTVorLatticeQEDResult:
    build_mag = _build_mag_leo_factory()
    # Exact Witten 26*Nx <-> 26*Nx magnetic bijection check
    leo_w = build_mag(4, 1, 0.13, 0.27)
    ev_e = np.sort(np.real(np.linalg.eigvalsh(leo_w.conj().T @ leo_w)))
    ev_o = np.sort(np.real(np.linalg.eigvalsh(leo_w @ leo_w.conj().T)))
    witten_err = float(np.max(np.abs(ev_e - ev_o)))

    # Native T_Vor 52-band magnetic Dirac-sea vacuum polarization (Nx=8, 4x4 BZ midpoint)
    Nx = 8
    qB1 = 2.0 * math.pi / (16.0 * Nx)
    m_vals = [0.11, 0.16, 0.22]
    n_k = 4
    k_pts = (np.arange(n_k) + 0.5) / n_k * (math.pi / 4.0)
    e_tot = {nf: np.zeros(len(m_vals)) for nf in (0, 1, 2, 3)}
    e_ir = {nf: np.zeros(len(m_vals)) for nf in (0, 1, 2, 3)}
    for nf in (0, 1, 2, 3):
        for ky in k_pts:
            for kz in k_pts:
                leo = build_mag(Nx, nf, ky, kz)
                ev = np.sort(np.maximum(np.real(np.linalg.eigvalsh(leo.conj().T @ leo)), 0.0))
                ev_low = ev[: 4 * Nx]
                for mi, m0 in enumerate(m_vals):
                    e_tot[nf][mi] += -float(np.sum(np.sqrt(ev + m0**2)))
                    e_ir[nf][mi] += -float(np.sum(np.sqrt(ev_low + m0**2)))
        norm = (n_k * n_k) * 64.0 * Nx
        e_tot[nf] /= norm
        e_ir[nf] /= norm

    def _schwinger_diff(qB: float, m1: float, m2: float) -> float:
        def _ig(s: float) -> float:
            x = qB * s
            fac = (qB**2) / (3.0 * s) - (qB**4) * s / 45.0 if x < 1e-3 else (x / math.tanh(x) - 1.0) / (s**3)
            return (math.exp(-(m1**2) * s) - math.exp(-(m2**2) * s)) * fac

        val, _ = quad(_ig, 0.0, np.inf, epsabs=1e-13, epsrel=1e-11, limit=200)
        return val / (4.0 * math.pi**2)

    lat1 = (e_tot[1][0] - e_tot[0][0]) - (e_tot[1][1] - e_tot[0][1])
    lat2 = (e_tot[2][0] - e_tot[0][0]) - (e_tot[2][1] - e_tot[0][1])
    sch1 = _schwinger_diff(qB1, m_vals[0], m_vals[1])
    sch2 = _schwinger_diff(2.0 * qB1, m_vals[0], m_vals[1])

    xs = np.array([(nf * qB1) ** 2 for nf in (1, 2, 3)], float)
    V_mat = np.column_stack([xs, xs**2, xs**3])
    c2_tot, c4_tot, c2_ir = [], [], []
    for mi in range(len(m_vals)):
        c2, c4, _ = np.linalg.solve(V_mat, [e_tot[nf][mi] - e_tot[0][mi] for nf in (1, 2, 3)])
        c2_i, _, _ = np.linalg.solve(V_mat, [e_ir[nf][mi] - e_ir[0][mi] for nf in (1, 2, 3)])
        c2_tot.append(float(c2))
        c4_tot.append(float(c4))
        c2_ir.append(float(c2_i))

    beta_exact = 1.0 / (6.0 * math.pi**2)
    eh_exact = -1.0 / (180.0 * math.pi**2)
    sl_tot = (c2_tot[0] - c2_tot[1]) / math.log(m_vals[1] / m_vals[0])
    sl_ir = (c2_ir[0] - c2_ir[1]) / math.log(m_vals[1] / m_vals[0])
    r_tot = sl_tot / beta_exact
    r_ir = sl_ir / beta_exact
    eh_r = (c4_tot[2] * (m_vals[2] ** 4)) / eh_exact

    return NativeTVorLatticeQEDResult(
        witten_magnetic_bijection_err=witten_err,
        schwinger_nf1_ratio=lat1 / sch1,
        schwinger_nf2_ratio=lat2 / sch2,
        beta_slope_tot_ratio=r_tot,
        beta_slope_ir_ratio=r_ir,
        optical_pv_improves_beta=bool(abs(r_tot - 1.0) < abs(r_ir - 1.0)),
        c4_paramagnetic_negative=bool(all(c < 0.0 for c in c4_tot)),
        eh_m020_ratio=eh_r,
    )


# =============================================================================
# 3. L2.2.3: 3D Disphenoid Dirichlet-Thomson, Bernoulli Core, & Oseen Wake
# =============================================================================

@dataclass(frozen=True)
class DisphenoidCoreAndOseenWakeResult:
    horn_sandwich: tuple[float, float]
    hill_sandwich: tuple[float, float]
    bernoulli_oh_isotropy_err: float
    bernoulli_gamma2_rich: float
    bernoulli_gamma2_rel_drift: float
    bernoulli_gamma3_rich: float
    bernoulli_gamma3_rel_drift: float
    oseen_skew_err: float
    oseen_even_gamma_err: float
    oseen_z_re1: float
    oseen_z_re5: float
    oseen_z_re10: float
    linear_stretch_re20_z: float


def _bipartite_chiralities() -> list[float]:
    adj: list[list[int]] = [[] for _ in range(12)]
    for e in kelvin_center_edges():
        u, v = int(e[0]), int(e[1])
        adj[u].append(v)
        adj[v].append(u)
    col = [0] * 12
    col[0] = 1
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if col[v] == 0:
                col[v] = -col[u]
                q.append(v)
    return [float(c) for c in col]


def _solve_homog_3d(kap: np.ndarray, direction: int = 0) -> float:
    N = kap.shape[0]
    h = 4.0 / N
    n3 = N**3
    idx = np.arange(n3).reshape(N, N, N)
    rows, cols, vals = [], [], []
    diag = np.zeros((N, N, N), float)
    rhs = np.zeros((N, N, N), float)
    for d_ax in range(3):
        kp = np.roll(kap, -1, axis=d_ax)
        kf = 2.0 * kap * kp / (kap + kp)
        ip = np.roll(idx, -1, axis=d_ax)
        rows.extend([idx.ravel(), ip.ravel()])
        cols.extend([ip.ravel(), idx.ravel()])
        vals.extend([-kf.ravel(), -kf.ravel()])
        diag += kf + np.roll(kf, 1, axis=d_ax)
        if d_ax == direction:
            rhs += (kf - np.roll(kf, 1, axis=d_ax)) * h
    rows.append(idx.ravel())
    cols.append(idx.ravel())
    vals.append(diag.ravel())
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n3, n3)).tocsr()
    A[0, 0] += diag.ravel()[0]
    u_sol, info = cg(A, rhs.ravel(), M=diags(1.0 / A.diagonal()), rtol=1e-9, maxiter=4000)
    assert info == 0
    u3 = u_sol.reshape(N, N, N)
    kp_d = np.roll(kap, -1, axis=direction)
    kf_d = 2.0 * kap * kp_d / (kap + kp_d)
    return float(np.mean(kf_d * (1.0 + (np.roll(u3, -1, axis=direction) - u3) / h)))


def _build_12_vortoid_fields(N: int, chiralities: list[float]):
    verts = kelvin_center_vertices()
    axes = [next(i for i in range(3) if v[i] % 2 == 1) for v in verts]
    R0 = math.sqrt(2.0) - 1.0
    sig = 0.5 * R0
    h = 4.0 / N
    g1 = (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(g1, g1, g1, indexing="ij")
    wx = np.zeros((N, N, N), float)
    wy = np.zeros((N, N, N), float)
    wz = np.zeros((N, N, N), float)
    chi_core = np.zeros((N, N, N), float)
    for v, ax, chi_s in zip(verts, axes, chiralities):
        coords = (((X - v[0] + 2.0) % 4.0) - 2.0, ((Y - v[1] + 2.0) % 4.0) - 2.0, ((Z - v[2] + 2.0) % 4.0) - 2.0)
        z_par = coords[ax]
        p1, p2 = (ax + 1) % 3, (ax + 2) % 3
        c1, c2 = coords[p1], coords[p2]
        rho = np.sqrt(c1**2 + c2**2)
        env = np.exp(-((rho - R0) ** 2 + z_par**2) / (sig**2))
        chi_core += env
        inv_rho = np.where(rho > 1e-12, 1.0 / np.maximum(rho, 1e-12), 0.0)
        wc = [0.0, 0.0, 0.0]
        wc[p1] = -chi_s * env * c2 * inv_rho
        wc[p2] = +chi_s * env * c1 * inv_rho
        if ax != 0:
            wx += wc[0]
        if ax != 1:
            wy += wc[1]
        if ax != 2:
            wz += wc[2]
    chi_core = np.minimum(chi_core, 1.0)
    k1 = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX**2 + KY**2 + KZ**2
    inv_k2 = np.where(K2 > 0.0, 1.0 / np.where(K2 > 0.0, K2, 1.0), 0.0)
    WX, WY, WZ = np.fft.fftn(wx), np.fft.fftn(wy), np.fft.fftn(wz)
    vx = np.real(np.fft.ifftn(1j * (KY * WZ - KZ * WY) * inv_k2))
    vy = np.real(np.fft.ifftn(1j * (KZ * WX - KX * WZ) * inv_k2))
    vz = np.real(np.fft.ifftn(1j * (KX * WY - KY * WX) * inv_k2))
    return vx, vy, vz, chi_core


def verify_disphenoid_dirichlet_thomson_bernoulli_and_oseen_wake() -> DisphenoidCoreAndOseenWakeResult:
    verts = kelvin_center_vertices()
    axes = [next(i for i in range(3) if v[i] % 2 == 1) for v in verts]
    R0, r_in = math.sqrt(2.0) - 1.0, 1.0 / math.sqrt(2.0)

    # (1) N=28 Two-Sided 3D Disphenoid Dirichlet-Thomson Sandwich
    N_dt = 28
    h_dt = 4.0 / N_dt
    g1 = (np.arange(N_dt) + 0.5) * h_dt
    X, Y, Z = np.meshgrid(g1, g1, g1, indexing="ij")
    in_horn = np.zeros((N_dt, N_dt, N_dt), dtype=bool)
    in_hill = np.zeros((N_dt, N_dt, N_dt), dtype=bool)
    for v, ax in zip(verts, axes):
        dx = ((X - v[0] + 2.0) % 4.0) - 2.0
        dy = ((Y - v[1] + 2.0) % 4.0) - 2.0
        dz = ((Z - v[2] + 2.0) % 4.0) - 2.0
        in_hill |= (dx**2 + dy**2 + dz**2) <= r_in**2
        c_ax = (dx, dy, dz)[ax]
        c_p1, c_p2 = [(dx, dy, dz)[j] for j in range(3) if j != ax]
        in_horn |= ((np.sqrt(c_p1**2 + c_p2**2) - R0) ** 2 + c_ax**2) <= R0**2
    horn_sw = (_solve_homog_3d(np.where(in_horn, 1e-4, 1.0)), _solve_homog_3d(np.where(in_horn, 1e4, 1.0)))
    hill_sw = (_solve_homog_3d(np.where(in_hill, 1e-4, 1.0)), _solve_homog_3d(np.where(in_hill, 1e4, 1.0)))

    # (2) Smooth 3D Biot-Savart-Bernoulli Barotropic Homogenization across N in (16, 24, 32)
    bip_chi = _bipartite_chiralities()
    g2_vals, g3_vals = [], []
    oh_iso_err = 0.0
    for N in (16, 24, 32):
        vx, vy, vz, _ = _build_12_vortoid_fields(N, bip_chi)
        v2 = vx**2 + vy**2 + vz**2
        v2_n = v2 / float(np.max(v2))
        kap2 = 1.0 - (1.0 - 1e-3) * v2_n
        kap3 = np.sqrt(kap2)
        g2_vals.append(_solve_homog_3d(kap2, 0))
        k3x = _solve_homog_3d(kap3, 0)
        g3_vals.append(k3x)
        if N == 24:
            k3y, k3z = _solve_homog_3d(kap3, 1), _solve_homog_3d(kap3, 2)
            oh_iso_err = max(abs(k3x - k3y), abs(k3y - k3z), abs(k3x - k3z))

    g2_rich = (32.0**2 * g2_vals[2] - 24.0**2 * g2_vals[1]) / (32.0**2 - 24.0**2)
    g3_rich = (32.0**2 * g3_vals[2] - 24.0**2 * g3_vals[1]) / (32.0**2 - 24.0**2)
    g2_drift = abs(g2_rich - g2_vals[2]) / g2_rich
    g3_drift = abs(g3_rich - g3_vals[2]) / g3_rich

    # (3) 3D FFT-Leray Skew-Symmetric Oseen Coercivity & Linear Stretching Breakdown (N=16)
    N_o = 16
    h_o = 4.0 / N_o
    vx, vy, vz, chi_core = _build_12_vortoid_fields(N_o, bip_chi)
    u_rms = math.sqrt(float(np.mean(vx**2 + vy**2 + vz**2)))
    vx, vy, vz = vx / u_rms, vy / u_rms, vz / u_rms
    alpha_field = 50.0 * chi_core
    alpha_mean = float(np.mean(alpha_field))
    k1 = 2.0 * math.pi * np.fft.fftfreq(N_o, d=h_o)
    k1_d = k1.copy()
    k1_d[N_o // 2] = 0.0
    KX, KY, KZ = np.meshgrid(k1_d, k1_d, k1_d, indexing="ij")
    KXf, KYf, KZf = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KXf**2 + KYf**2 + KZf**2
    K2_d = KX**2 + KY**2 + KZ**2
    inv_k2 = np.where(K2_d > 0.0, 1.0 / np.where(K2_d > 0.0, K2_d, 1.0), 0.0)
    inv_stokes = 1.0 / (alpha_mean + K2)
    n3 = N_o**3

    def _leray(fx_h, fy_h, fz_h):
        kd = KX * fx_h + KY * fy_h + KZ * fz_h
        return fx_h - KX * kd * inv_k2, fy_h - KY * kd * inv_k2, fz_h - KZ * kd * inv_k2

    def _grad(arr):
        ah = np.fft.fftn(arr)
        return tuple(np.real(np.fft.ifftn(1j * K * ah)) for K in (KX, KY, KZ))

    def _div_f(comp):
        return (
            np.real(np.fft.ifftn(1j * KX * np.fft.fftn(vx * comp)))
            + np.real(np.fft.ifftn(1j * KY * np.fft.fftn(vy * comp)))
            + np.real(np.fft.ifftn(1j * KZ * np.fft.fftn(vz * comp)))
        )

    dvx, dvy, dvz = _grad(vx), _grad(vy), _grad(vz)

    def _skew_k(ux, uy, uz, stretch: bool = False):
        dux, duy, duz = _grad(ux), _grad(uy), _grad(uz)
        kx = 0.5 * (vx * dux[0] + vy * dux[1] + vz * dux[2] + _div_f(ux))
        ky = 0.5 * (vx * duy[0] + vy * duy[1] + vz * duy[2] + _div_f(uy))
        kz = 0.5 * (vx * duz[0] + vy * duz[1] + vz * duz[2] + _div_f(uz))
        if stretch:
            kx += ux * dvx[0] + uy * dvx[1] + uz * dvx[2]
            ky += ux * dvy[0] + uy * dvy[1] + uz * dvy[2]
            kz += ux * dvz[0] + uy * dvz[1] + uz * dvz[2]
        return kx, ky, kz

    rng = np.random.default_rng(11)
    def _rand_df():
        a = rng.standard_normal((3, N_o, N_o, N_o))
        return tuple(np.real(np.fft.ifftn(c)) for c in _leray(*(np.fft.fftn(a[i]) for i in range(3))))
    u1, u2 = _rand_df(), _rand_df()
    p1 = tuple(np.real(np.fft.ifftn(c)) for c in _leray(*(np.fft.fftn(x) for x in _skew_k(*u1))))
    p2 = tuple(np.real(np.fft.ifftn(c)) for c in _leray(*(np.fft.fftn(x) for x in _skew_k(*u2))))
    ip1 = sum(float(np.sum(u2[i] * p1[i])) for i in range(3))
    ip2 = sum(float(np.sum(u1[i] * p2[i])) for i in range(3))
    skew_err = abs(ip1 + ip2) / max(abs(ip1), 1.0)

    def _solve_oseen(re_g: float, stretch: bool = False) -> float:
        def _mv(vec):
            ux, uy, uz = vec[:n3].reshape(N_o, N_o, N_o), vec[n3 : 2 * n3].reshape(N_o, N_o, N_o), vec[2 * n3 :].reshape(N_o, N_o, N_o)
            rx = alpha_field * ux + np.real(np.fft.ifftn(K2 * np.fft.fftn(ux)))
            ry = alpha_field * uy + np.real(np.fft.ifftn(K2 * np.fft.fftn(uy)))
            rz = alpha_field * uz + np.real(np.fft.ifftn(K2 * np.fft.fftn(uz)))
            if re_g != 0.0:
                kx, ky, kz = _skew_k(ux, uy, uz, stretch=stretch)
                rx += re_g * kx
                ry += re_g * ky
                rz += re_g * kz
            ph = _leray(np.fft.fftn(rx), np.fft.fftn(ry), np.fft.fftn(rz))
            return np.concatenate([np.real(np.fft.ifftn(c)).ravel() for c in ph])

        def _pc(vec):
            ux, uy, uz = vec[:n3].reshape(N_o, N_o, N_o), vec[n3 : 2 * n3].reshape(N_o, N_o, N_o), vec[2 * n3 :].reshape(N_o, N_o, N_o)
            ph = _leray(np.fft.fftn(ux) * inv_stokes, np.fft.fftn(uy) * inv_stokes, np.fft.fftn(uz) * inv_stokes)
            return np.concatenate([np.real(np.fft.ifftn(c)).ravel() for c in ph])

        rhs = np.zeros(3 * n3, float)
        rhs[:n3] = 1.0
        sol, info = gmres(
            LinearOperator((3 * n3, 3 * n3), matvec=_mv, dtype=float),
            rhs,
            M=LinearOperator((3 * n3, 3 * n3), matvec=_pc, dtype=float),
            rtol=1e-8,
            maxiter=200,
            restart=40,
        )
        assert info == 0
        return float(np.mean(sol[:n3]))

    u0 = _solve_oseen(0.0)
    z1 = u0 / _solve_oseen(1.0)
    z5 = u0 / _solve_oseen(5.0)
    zm5 = u0 / _solve_oseen(-5.0)
    z10 = u0 / _solve_oseen(10.0)
    z20_st = u0 / _solve_oseen(20.0, stretch=True)

    return DisphenoidCoreAndOseenWakeResult(
        horn_sandwich=horn_sw,
        hill_sandwich=hill_sw,
        bernoulli_oh_isotropy_err=oh_iso_err,
        bernoulli_gamma2_rich=g2_rich,
        bernoulli_gamma2_rel_drift=g2_drift,
        bernoulli_gamma3_rich=g3_rich,
        bernoulli_gamma3_rel_drift=g3_drift,
        oseen_skew_err=skew_err,
        oseen_even_gamma_err=abs(z5 - zm5),
        oseen_z_re1=z1,
        oseen_z_re5=z5,
        oseen_z_re10=z10,
        linear_stretch_re20_z=z20_st,
    )
