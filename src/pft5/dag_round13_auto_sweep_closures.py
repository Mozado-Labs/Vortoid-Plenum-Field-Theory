r"""Pillar 105 (Round 13 Autonomous Sweep & Parallel Deep-Drill Closures)
=======================================================================
Provides three cohesive, referee-audited, postulate-free (`CERTIFIED_BU`)
verification engines corresponding 1-to-1 with the three Round 13 DAG nodes
in `proof_graph/levels/03_level4_gravity.yaml` and `04_level5_maxwell.yaml`:

  1. `L5.2.10_SYMANZIK_PHOTON_GLUON_ISOSPECTRALITY`
     Linearized (quadratic g_s -> 0, per-color) dual-Kelvin gluon K_Kel(k) vs.
     primal T_Vor photon Delta_{1,trans}(k) exact 12-band full-BZ isospectrality
     at Symanzik r_1 = 2, unique commutation [K_Kel(2), Delta_2(r_1)] = 0, and
     closed-form [110] birefringence law Delta zeta_4^[110](r_1) = |r_1 - 2|/(3(r_1+1)).

  2. `L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE`
     4D Euclidean prism complex T_Vor x Z_T = (2, 16, 38, 36, 12) (104 = 52+52,
     Betti (1,4,6,4,1)), conforming time-foliated (Eilenberg-Zilber) 48-simplex
     triangulation (uniform V_4 = 4/3 dt, 0 unmatched lateral 3-faces), pointwise
     4D Ray-Singer analytic torsion unity tau_RS^(4) === 1 via Kunneth telescoping,
     anisotropic c_tau != 1 constant-background 1-loop vacuum free-energy supertrace
     & d/d(c_tau) STr_4 === 0, 4D Pauli-Lichnerowicz survival vs. non-static E_x != 0
     Bochner 4D Schwinger-Bochner breaking, separable-prism double O(k^4) no-go
     (NG-IV.29), and 2-grid equal-box (L_t = L_s) 1-loop photon LIV Z_B != Z_E (NG-IV.30).

  3. `L5.3.2_OH_FIBER_WEYL_AUTOMORPHISM_BILINEAR_NOGO_AND_QUARTIC_SMG`
     Exact 48-element O_h decomposition G_V = (A_1g+A_2g+2E_g)_{P_+} + (T_1u+T_2u)_{P_-},
     dim End_{O_h}(P_-^twin) = 2, exact O_h Lie-algebra Weyl automorphism on su(3)_c
     with U_-(i) = -I_6 triviality (NG-IV.31) and 24/48 outer vs 48/48 inner anomaly-free
     (3+3bar) embeddings, 1-line character proof of the 48D O_h x SU(3)_c Dirac-mass
     bilinear taste-splitting no-go (NG-IV.32), and exact single-site (t = 0) Fock-space
     4-fermion SMG proofs (16-state H_4, 256-state Z_4 H_8, U(1)_V-conserving 48-O_h
     H_pair with E_0 = -2 sqrt(3) G & gap (2 sqrt(3)-2) G, and 24-O chiral H_mirror
     paired with 48-O_h parity obstruction NG-IV.33).

Not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import eigh
import sympy as sp

from .operator_bank import (
    _gv_kronecker_bundle,
    _lazy_dec_bundle,
    _tvor_weighted_coboundaries,
    gv_oh_48_perm_matrices,
    gv_su2_bip_generators,
    gv_su3_odd_generators,
    oh_48_r3_matrices,
    tdel_k_dual,
    tkel_m_ym,
    tvor4d_48simplex_subdivision,
    tvor4d_grade_laplacians,
    tvor4d_h_kd_104,
    tvor4d_prism_coboundaries,
    tvor4d_witten_leo_52,
    tvor_grade_laplacians,
    tvor_h_kd_52,
    tvor_single_lightcone_stars,
    tvor_witten_leo,
)


# =============================================================================
# 1. L5.2.10 — SYMANZIK PHOTON-GLUON FULL-BZ ISOSPECTRALITY
# =============================================================================


@dataclass(frozen=True)
class SymanzikPhotonGluonIsospectralityResult:
    sympy_r2_weight_ratio_res: int
    sympy_parametric_ratio_res: int
    max_kkel_minus_delta2_trans_err: float
    max_comm_kkel_delta2_r2_err: float
    max_12band_isospectral_err: float
    comm_kkel2_at_r3_norm: float
    max_birefringence_formula_err: float
    tdel_over_kkel_r2_err: float


def verify_symanzik_photon_gluon_isospectrality() -> SymanzikPhotonGluonIsospectralityResult:
    """Verify linearized dual-Kelvin gluon K_Kel(k) === primal Voronoi Delta_{2,trans}(k) at r_1=2."""
    # Exact SymPy verification
    w_sq_2, w_hex_2, s1k_2 = sp.Rational(16, 11), sp.Rational(8, 11), sp.Rational(128, 33)
    s1_sq_2, s1_hex_2, s2_2 = sp.Rational(1, 2), sp.Rational(1, 1), sp.Rational(3, 16)
    res_r2 = int(
        sp.simplify(w_sq_2 / s1k_2 - sp.Rational(3, 8)) != 0
        or sp.simplify(w_hex_2 / s1k_2 - sp.Rational(3, 16)) != 0
        or sp.simplify(s2_2 / s1_sq_2 - sp.Rational(3, 8)) != 0
        or sp.simplify(s2_2 / s1_hex_2 - sp.Rational(3, 16)) != 0
    )

    r1_s = sp.Symbol("r1", positive=True)
    w_sq_g = 8 * r1_s / (r1_s + 9)
    w_hex_g = 8 / (r1_s + 9)
    s1k_g = 64 * r1_s / ((r1_s + 1) * (r1_s + 9))
    s2_g = (r1_s + 1) / 16
    s1_sq_g, s1_hex_g = sp.Rational(1, 2), r1_s / 2
    res_param = int(
        sp.simplify((w_sq_g / s1k_g) / (s2_g / s1_sq_g) - 1) != 0
        or sp.simplify((w_hex_g / s1k_g) / (s2_g / s1_hex_g) - 1) != 0
    )

    # 24-point full-BZ verification at r_1 = 2
    rng = np.random.default_rng(1301)
    k_pts = [
        np.zeros(3),
        np.array([math.pi / 4.0, 0.0, 0.0]),
        np.array([math.pi / 4.0, math.pi / 4.0, 0.0]),
        np.array([math.pi / 4.0, math.pi / 4.0, math.pi / 4.0]),
    ] + [rng.uniform(-math.pi / 2.0, math.pi / 2.0, size=3) for _ in range(20)]

    max_mat_err = 0.0
    max_comm_err = 0.0
    max_iso_err = 0.0
    tdel_ratio_err = 0.0
    for kv in k_pts:
        k_kel = tkel_m_ym(kv)
        _, b1, _ = _tvor_weighted_coboundaries(kv, r1=2.0, single_lc=True)
        d2_trans = b1 @ b1.conj().T
        _, _, d1_trans, d2_full, _ = tvor_grade_laplacians(kv, r1=2.0, single_lc=True)
        max_mat_err = max(max_mat_err, float(np.linalg.norm(k_kel - d2_trans)))
        max_comm_err = max(max_comm_err, float(np.linalg.norm(k_kel @ d2_full - d2_full @ k_kel)))
        ev_k = np.sort(np.real(np.linalg.eigvalsh(k_kel)))
        ev_p = np.sort(np.real(np.linalg.eigvalsh(d1_trans)))
        ev_k_pos = ev_k[ev_k > 1e-10]
        ev_p_pos = ev_p[ev_p > 1e-10]
        if len(ev_k_pos) > 0:
            max_iso_err = max(max_iso_err, float(np.max(np.abs(ev_k_pos - ev_p_pos))))
            ev_td = np.sort(np.real(np.linalg.eigvalsh(tdel_k_dual(kv, r1=2.0))))
            ev_td_pos = ev_td[ev_td > 1e-10]
            tdel_ratio_err = max(tdel_ratio_err, float(np.max(np.abs(ev_td_pos - (16.0 / 3.0) * ev_k_pos))))

    # Uniqueness check: fixed K_Kel(r_1=2) fails to commute with Delta_2(r_1=3)
    kv_test = np.array([0.37, -0.51, 0.69])
    k_kel_2 = tkel_m_ym(kv_test)
    d2_r3 = tvor_grade_laplacians(kv_test, r1=3.0, single_lc=True)[3]
    comm_r3 = float(np.linalg.norm(k_kel_2 @ d2_r3 - d2_r3 @ k_kel_2))

    # Closed-form [110] birefringence law Delta zeta_4^[110](r_1) = |r_1 - 2| / (3 (r_1 + 1))
    u110 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    eps1, eps2 = 2.0e-2, 1.0e-2
    max_biref_err = 0.0
    for r_val in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        d1t_1 = tvor_grade_laplacians(eps1 * u110, r1=r_val, single_lc=True)[2]
        d1t_2 = tvor_grade_laplacians(eps2 * u110, r1=r_val, single_lc=True)[2]
        e1 = np.sort(np.real(np.linalg.eigvalsh(d1t_1)))[2:4]
        e2 = np.sort(np.real(np.linalg.eigvalsh(d1t_2)))[2:4]
        z4_1 = (1.0 - e1 / eps1**2) / eps1**2
        z4_2 = (1.0 - e2 / eps2**2) / eps2**2
        z4_rich = (4.0 * z4_2 - z4_1) / 3.0
        dz_num = float(abs(z4_rich[1] - z4_rich[0]))
        dz_exact = abs(r_val - 2.0) / (3.0 * (r_val + 1.0))
        max_biref_err = max(max_biref_err, abs(dz_num - dz_exact))

    return SymanzikPhotonGluonIsospectralityResult(
        sympy_r2_weight_ratio_res=res_r2,
        sympy_parametric_ratio_res=res_param,
        max_kkel_minus_delta2_trans_err=max_mat_err,
        max_comm_kkel_delta2_r2_err=max_comm_err,
        max_12band_isospectral_err=max_iso_err,
        comm_kkel2_at_r3_norm=comm_r3,
        max_birefringence_formula_err=max_biref_err,
        tdel_over_kkel_r2_err=tdel_ratio_err,
    )


# =============================================================================
# 2. L4.3.15 — 4D PRISM COMPLEX, 48-SIMPLEX TRIANGULATION, TORSION, & SUPERTRACE
# =============================================================================


@dataclass(frozen=True)
class Tvor4dPrismTorsionSupertraceResult:
    betti_t4: Tuple[int, int, int, int, int]
    max_nilpotency_err: float
    n_simplices: int
    uniform_4vol_err: float
    unmatched_lateral_3faces: int
    cap_3faces_count: int
    max_witten_52_err: float
    max_ray_singer_4d_torsion_err: float
    max_aniso_str_log_err: float
    max_aniso_d_ctau_str_err: float
    ex_flux_pauli_lich_str_err: float
    ex_flux_bochner_sb_defect: float
    ex_flux_bochner_sb_identity_err: float
    prism_zeta4_time: float
    prism_zeta4_space_maxwell: float
    prism_zeta4_1100_maxwell: float
    scalar_vp_zb_minus_ze_16_4: float
    scalar_vp_zb_minus_ze_24_6: float
    kd_vp_zb_minus_ze_12_3_per_flavor: float
    kd_vp_zb_minus_ze_16_4_per_flavor: float


def _scalar_4d_vp_equal_box(ns: int, m2: float = 1.0, r1: float = 2.0) -> float:
    """Ward-exact real-scalar (0.5 * Pi) Z_B - Z_E on equal physical 4-cube L_t = L_s = 4*ns."""
    from itertools import product

    nt = 4 * ns
    s0, s1_sq, s1_hx, _, _ = tvor_single_lightcone_stars(r1)
    edges = []
    for a in (0, 1):
        for ax in (1, 2, 3):
            dx = np.zeros(4)
            dx[ax] = 4.0
            edges.append((a, a, dx, s1_sq / s0))
    for sx, sy, sz in product((-2.0, 2.0), repeat=3):
        edges.append((0, 1, np.array([0.0, sx, sy, sz]), s1_hx / s0))
    for a in (0, 1):
        edges.append((a, a, np.array([1.0, 0.0, 0.0, 0.0]), 1.0))

    def _d0_batch(k_arr: np.ndarray) -> np.ndarray:
        m_mat = np.zeros((k_arr.shape[0], 2, 2), dtype=np.complex128)
        m_mat[:, 0, 0] = m2
        m_mat[:, 1, 1] = m2
        for a, b, dx, w in edges:
            ph = np.exp(-1j * (k_arr @ dx))
            m_mat[:, a, a] += w
            m_mat[:, b, b] += w
            m_mat[:, b, a] -= w * ph
            m_mat[:, a, b] -= w * np.conj(ph)
        return m_mat

    def _v_batch(k_arr: np.ndarray, q4: np.ndarray, mu: int) -> np.ndarray:
        v_mat = np.zeros((k_arr.shape[0], 2, 2), dtype=np.complex128)
        km = k_arr + 0.5 * q4[None, :]
        for a, b, dx, w in edges:
            if dx[mu] == 0.0:
                continue
            u = 0.5 * float(np.dot(q4, dx))
            sinc_u = 1.0 if abs(u) < 1e-12 else math.sin(u) / u
            fac = w * dx[mu] * sinc_u
            ph = np.exp(-1j * (km @ dx))
            v_mat[:, b, a] += (-1j) * fac * ph
            v_mat[:, a, b] += (+1j) * fac * np.conj(ph)
        return v_mat

    def _w_batch(k_arr: np.ndarray, q4: np.ndarray, mu: int) -> np.ndarray:
        w_mat = np.zeros((k_arr.shape[0], 2, 2), dtype=np.complex128)
        for a, b, dx, w in edges:
            if dx[mu] == 0.0:
                continue
            u = 0.5 * float(np.dot(q4, dx))
            sinc_u = 1.0 if abs(u) < 1e-12 else math.sin(u) / u
            fac = w * (dx[mu] ** 2) * (sinc_u**2)
            ph = np.exp(-1j * (k_arr @ dx))
            w_mat[:, b, a] += fac * ph
            w_mat[:, a, b] += fac * np.conj(ph)
        return w_mat

    def _inv2(m_mat: np.ndarray) -> np.ndarray:
        det = m_mat[:, 0, 0] * m_mat[:, 1, 1] - m_mat[:, 0, 1] * m_mat[:, 1, 0]
        inv = np.empty_like(m_mat)
        inv[:, 0, 0] = m_mat[:, 1, 1] / det
        inv[:, 1, 1] = m_mat[:, 0, 0] / det
        inv[:, 0, 1] = -m_mat[:, 0, 1] / det
        inv[:, 1, 0] = -m_mat[:, 1, 0] / det
        return inv

    kt = ((np.arange(nt) + 0.5) / nt - 0.5) * (2.0 * math.pi)
    ks = ((np.arange(ns) + 0.5) / ns - 0.5) * (0.5 * math.pi)
    k0, kx, ky, kz = np.meshgrid(kt, ks, ks, ks, indexing="ij")
    k_arr = np.stack([k0.ravel(), kx.ravel(), ky.ravel(), kz.ravel()], axis=-1)
    g_k = _inv2(_d0_batch(k_arr))

    def _pi(q4: np.ndarray, mu: int) -> float:
        g_kq = _inv2(_d0_batch(k_arr + q4[None, :]))
        w_m = _w_batch(k_arr, q4, mu)
        v1 = _v_batch(k_arr, q4, mu)
        v2 = _v_batch(k_arr + q4[None, :], -q4, mu)
        t1 = np.einsum("nij,nji->", g_k, w_m)
        t2 = np.einsum("nij,njk,nkl,nli->", g_k, v2, g_kq, v1)
        # Real scalar factor 0.5
        return float(0.5 * np.real(t1 - t2) / (64.0 * k_arr.shape[0]))

    e1, e2 = 2.0e-2, 4.0e-2
    pe0 = _pi(np.zeros(4), 0)
    pe1 = _pi(np.array([0.0, e1, 0.0, 0.0]), 0)
    pe2 = _pi(np.array([0.0, e2, 0.0, 0.0]), 0)
    pb0 = _pi(np.zeros(4), 2)
    pb1 = _pi(np.array([0.0, e1, 0.0, 0.0]), 2)
    pb2 = _pi(np.array([0.0, e2, 0.0, 0.0]), 2)
    ze = (4.0 * ((pe1 - pe0) / e1**2) - ((pe2 - pe0) / e2**2)) / 3.0
    zb = (4.0 * ((pb1 - pb0) / e1**2) - ((pb2 - pb0) / e2**2)) / 3.0
    return float(zb - ze)


def _kd_4d_vp_equal_box_per_flavor(ns: int, mass: float = 1.0, r1: float = 2.0) -> float:
    """Ward-exact Peierls 4D Kahler-Dirac fermion (Z_B - Z_E) / 4 (per flavor) on L_t = L_s = 4*ns."""
    from itertools import product
    from scipy.spatial import Voronoi
    from .spinar_cell import PERIOD, kelvin_center_vertices

    nt = 4 * ns
    verts = kelvin_center_vertices()
    basis = np.asarray(verts, dtype=float)
    shifts = [np.asarray((sx, sy, sz), dtype=float) * PERIOD for sx, sy, sz in product((-1, 0, 1), repeat=3)]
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
        pts_s = tuple(sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg]))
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

    v0_coords = [np.array([0.0, 0.0, 0.0]), np.array([2.0, 2.0, 2.0])]
    s0_v, s1_sq, s1_hx, s2_v, s3_v = tvor_single_lightcone_stars(r1)
    s0 = np.full(2, s0_v)
    s1 = np.array([s1_sq if sum((vb[d] - va[d]) ** 2 for d in range(3)) == 16 else s1_hx for va, vb in segs])
    s2 = np.full(24, s2_v)
    s3 = np.full(12, s3_v)

    m_diag = np.concatenate([s0, s1, s0, s2, s1, s3, s2, s3])
    ms = np.sqrt(m_diag)
    mi = 1.0 / ms
    base_s0 = v0_coords
    base_s1 = [np.array(s[0], dtype=float) for s in segs]
    base_s2 = [np.array(t[0], dtype=float) for t in tris]
    base_s3 = [np.array(c[0], dtype=float) for c in tets]

    d0_terms, d1_terms, d2_terms = [], [], []
    for e_i, (va, vb) in enumerate(segs):
        vb_id, va_id = _vid(vb), _vid(va)
        l_sh = np.array(vb, dtype=float) - v0_coords[vb_id]
        dx_ab = np.array(vb, dtype=float) - np.array(va, dtype=float)
        d0_terms.append((e_i, vb_id, +1.0, l_sh, np.array(va, dtype=float), dx_ab))
        d0_terms.append((e_i, va_id, -1.0, np.zeros(3), np.array(va, dtype=float), np.zeros(3)))
    for f_i, (v0, v1, v2) in enumerate(tris):
        c12, sh12 = _canon((v1, v2))
        c02, _ = _canon((v0, v2))
        c01, _ = _canon((v0, v1))
        dx01 = np.array(v1, dtype=float) - np.array(v0, dtype=float)
        d1_terms.append((f_i, segs_d[c12], +1.0, sh12, np.array(v0, dtype=float), dx01))
        d1_terms.append((f_i, segs_d[c02], -1.0, np.zeros(3), np.array(v0, dtype=float), np.zeros(3)))
        d1_terms.append((f_i, segs_d[c01], +1.0, np.zeros(3), np.array(v0, dtype=float), np.zeros(3)))
    for c_i, (v0, v1, v2, v3) in enumerate(tets):
        c123, sh123 = _canon((v1, v2, v3))
        c023, _ = _canon((v0, v2, v3))
        c013, _ = _canon((v0, v1, v3))
        c012, _ = _canon((v0, v1, v2))
        dx01 = np.array(v1, dtype=float) - np.array(v0, dtype=float)
        d2_terms.append((c_i, tris_d[c123], +1.0, sh123, np.array(v0, dtype=float), dx01))
        d2_terms.append((c_i, tris_d[c023], -1.0, np.zeros(3), np.array(v0, dtype=float), np.zeros(3)))
        d2_terms.append((c_i, tris_d[c013], +1.0, np.zeros(3), np.array(v0, dtype=float), np.zeros(3)))
        d2_terms.append((c_i, tris_d[c012], -1.0, np.zeros(3), np.array(v0, dtype=float), np.zeros(3)))

    o0, o1s, o1t, o2s, o2t, o3s, o3t, o4 = 0, 2, 16, 18, 42, 56, 68, 92
    eta_kd = np.diag([1.0] * 2 + [-1.0] * 16 + [1.0] * 38 + [-1.0] * 36 + [1.0] * 12)
    t_raw = np.zeros((104, 104), dtype=np.complex128)
    t_raw[o1t:o2s, o0:o1s] = np.eye(2)
    t_raw[o2t:o3s, o1s:o1t] = -np.eye(14)
    t_raw[o3t:o4, o2s:o2t] = np.eye(24)
    t_raw[o4:104, o3s:o3t] = -np.eye(12)
    T_wt = (ms[:, None] * t_raw) * mi[None, :]

    def _spatial_block(k3: np.ndarray, qx: float, mode: str, order: int) -> np.ndarray:
        df = np.zeros((104, 104), dtype=np.complex128)

        def _s_mat(terms, nrow, ncol):
            m_out = np.zeros((nrow, ncol), dtype=np.complex128)
            for r, c, sgn, lsh, x0, dx in terms:
                if order == 0:
                    m_out[r, c] += sgn * np.exp(1j * float(np.dot(k3, lsh)))
                elif mode == "Bz_qx":
                    if dx[1] == 0.0:
                        continue
                    u = 0.5 * qx * dx[0]
                    sinc_u = 1.0 if abs(u) < 1e-12 else math.sin(u) / u
                    amp = dx[1] * sinc_u
                    if order == 1:
                        ph_q = np.exp(1j * qx * (x0[0] + 0.5 * dx[0]))
                        m_out[r, c] += sgn * (-1j * amp) * ph_q * np.exp(1j * float(np.dot(k3, lsh)))
                    else:
                        m_out[r, c] += sgn * (-amp * amp) * np.exp(1j * float(np.dot(k3, lsh)))
            return m_out

        D0s = _s_mat(d0_terms, 14, 2)
        D1s = _s_mat(d1_terms, 24, 14)
        D2s = _s_mat(d2_terms, 12, 24)
        df[o1s:o1t, o0:o1s] = D0s
        df[o2s:o2t, o1s:o1t] = D1s
        df[o2t:o3s, o1t:o2s] = D0s
        df[o3s:o3t, o2s:o2t] = D2s
        df[o3t:o4, o2t:o3s] = D1s
        df[o4:104, o3t:o4] = D2s
        return (ms[:, None] * df) * mi[None, :]

    def _temporal_ex_qx_block(qx: float, order: int) -> np.ndarray:
        df = np.zeros((104, 104), dtype=np.complex128)
        for sl_r, sl_c, bases, sgn_k in [
            (slice(o1t, o2s), slice(o0, o1s), base_s0, +1.0),
            (slice(o2t, o3s), slice(o1s, o1t), base_s1, -1.0),
            (slice(o3t, o4), slice(o2s, o2t), base_s2, +1.0),
            (slice(o4, 104), slice(o3s, o3t), base_s3, -1.0),
        ]:
            vals = (
                [sgn_k * (-1j) * np.exp(1j * qx * x0[0]) for x0 in bases]
                if order == 1
                else [sgn_k * (-1.0) for _ in bases]
            )
            df[sl_r, sl_c] = np.diag(vals)
        return (ms[:, None] * df) * mi[None, :]

    kt = ((np.arange(nt) + 0.5) / nt - 0.5) * (2.0 * math.pi)
    ks = ((np.arange(ns) + 0.5) / ns - 0.5) * (0.5 * math.pi)
    ep_k0 = np.exp(1j * kt)
    dt_e = ep_k0 - 1.0
    lam_t = 4.0 * (np.sin(0.5 * kt) ** 2)

    def _g_batch(k3: np.ndarray) -> np.ndarray:
        ds = _spatial_block(k3, 0.0, "free", 0)
        b0 = ds[o1s:o1t, o0:o1s]
        b1 = ds[o2s:o2t, o1s:o1t]
        b2 = ds[o3s:o3t, o2s:o2t]
        L3 = (
            b0.conj().T @ b0,
            b0 @ b0.conj().T + b1.conj().T @ b1,
            b1 @ b1.conj().T + b2.conj().T @ b2,
            b2 @ b2.conj().T,
        )
        inv_blocks = []
        for L in L3:
            ev, U = np.linalg.eigh(L)
            denom = 1.0 / (ev[None, :] + lam_t[:, None] + mass * mass)
            inv_blocks.append(np.einsum("ij,tj,kj->tik", U, denom, U.conj()))
        inv_D = np.zeros((nt, 104, 104), dtype=np.complex128)
        for sl, idx3 in [
            (slice(o0, o1s), 0), (slice(o1s, o1t), 1), (slice(o1t, o2s), 0),
            (slice(o2s, o2t), 2), (slice(o2t, o3s), 1), (slice(o3s, o3t), 3),
            (slice(o3t, o4), 2), (slice(o4, 104), 3),
        ]:
            inv_D[:, sl, sl] = inv_blocks[idx3]
        hs = 1j * (ds - ds.conj().T) + mass * eta_kd
        H_k = hs[None, :, :] + 1j * (
            dt_e[:, None, None] * T_wt[None, :, :] - np.conj(dt_e)[:, None, None] * T_wt.conj().T[None, :, :]
        )
        return H_k @ inv_D

    e1, e2 = 1.0e-2, 2.0e-2
    qs = (0.0, e1, e2)
    ex_verts = {}
    for qx in qs:
        t1_f = _temporal_ex_qx_block(qx, 1)
        t1_b = _temporal_ex_qx_block(-qx, 1)
        t2_m = _temporal_ex_qx_block(qx, 2)
        Vp = 1j * (ep_k0[:, None, None] * t1_f[None, :, :] - np.conj(ep_k0)[:, None, None] * t1_b.conj().T[None, :, :])
        Vm = np.conj(np.swapaxes(Vp, -1, -2))
        W2 = 1j * (ep_k0[:, None, None] * t2_m[None, :, :] - np.conj(ep_k0)[:, None, None] * t2_m.conj().T[None, :, :])
        ex_verts[qx] = (Vp, Vm, W2)

    acc_e = [0.0, 0.0, 0.0]
    acc_b = [0.0, 0.0, 0.0]
    for kx in ks:
        for ky in ks:
            for kz in ks:
                k3 = np.array([kx, ky, kz])
                G0 = _g_batch(k3)
                Gqs = [G0, _g_batch(k3 + np.array([e1, 0.0, 0.0])), _g_batch(k3 + np.array([e2, 0.0, 0.0]))]
                for iq, qx in enumerate(qs):
                    Vp_t, Vm_t, W2_t = ex_verts[qx]
                    A_t = G0 @ Vm_t
                    B_t = Gqs[iq] @ Vp_t
                    acc_e[iq] += float(np.real(np.sum(A_t * np.swapaxes(B_t, -1, -2)) - np.sum(G0 * np.swapaxes(W2_t, -1, -2))))

                    d1_bf = _spatial_block(k3, qx, "Bz_qx", 1)
                    d1_bb = _spatial_block(k3 + np.array([qx, 0.0, 0.0]), -qx, "Bz_qx", 1)
                    vp_b = 1j * (d1_bf - d1_bb.conj().T)
                    vm_b = vp_b.conj().T
                    d2_b = _spatial_block(k3, qx, "Bz_qx", 2)
                    w2_b = 1j * (d2_b - d2_b.conj().T)
                    A_b = G0 @ vm_b[None, :, :]
                    B_b = Gqs[iq] @ vp_b[None, :, :]
                    acc_b[iq] += float(np.real(np.sum(A_b * np.swapaxes(B_b, -1, -2)) - np.sum(G0 * w2_b.T[None, :, :])))

    norm = 64.0 * nt * (ns**3)
    pe = [v / norm for v in acc_e]
    pb = [v / norm for v in acc_b]
    ze = (4.0 * ((pe[1] - pe[0]) / e1**2) - ((pe[2] - pe[0]) / e2**2)) / 3.0
    zb = (4.0 * ((pb[1] - pb[0]) / e1**2) - ((pb[2] - pb[0]) / e2**2)) / 3.0
    # 104-mode 4D KD = 4 continuum Dirac flavors; return per-flavor (Z_B - Z_E) / 4
    return float((zb - ze) / 4.0)


def verify_tvor4d_prism_48simplex_torsion_and_aniso_supertrace() -> Tvor4dPrismTorsionSupertraceResult:
    """Verify 4D prism complex (2,16,38,36,12), 48-simplex triangulation, torsion unity, & LIV bounds."""
    # 1. Betti numbers at k4 = 0
    laps0 = tvor4d_grade_laplacians((0.0, 0.0, 0.0, 0.0), r1=2.0, c_tau=1.0)
    betti = tuple(int(np.sum(np.real(np.linalg.eigvalsh(m)) < 1e-10)) for m in laps0)

    # 2. 10-seed nilpotency, 52<->52 Witten isospectrality, & pointwise 4D Ray-Singer torsion unity
    rng = np.random.default_rng(1302)
    max_nil = 0.0
    max_wit = 0.0
    max_rs_tor = 0.0
    for _ in range(10):
        k4 = rng.uniform(-math.pi, math.pi, size=4)
        r1_v = float(rng.uniform(1.2, 4.2))
        ct_v = float(rng.uniform(0.7, 1.5))
        d0, d1, d2, d3 = tvor4d_prism_coboundaries(k4)
        max_nil = max(
            max_nil,
            float(np.max(np.abs(d1 @ d0))),
            float(np.max(np.abs(d2 @ d1))),
            float(np.max(np.abs(d3 @ d2))),
        )
        leo = tvor4d_witten_leo_52(k4, r1=r1_v, c_tau=ct_v)
        ev_e = np.sort(np.real(np.linalg.eigvalsh(leo.conj().T @ leo)))
        ev_o = np.sort(np.real(np.linalg.eigvalsh(leo @ leo.conj().T)))
        max_wit = max(max_wit, float(np.max(np.abs(ev_e - ev_o))))
        laps = tvor4d_grade_laplacians(k4, r1=r1_v, c_tau=ct_v)
        log_tor = 0.0
        for p, mat in enumerate(laps):
            ev = np.real(np.linalg.eigvalsh(0.5 * (mat + mat.conj().T)))
            ev_pos = ev[ev > 1e-10]
            log_tor += ((-1) ** p) * p * float(np.sum(np.log(ev_pos)))
        max_rs_tor = max(max_rs_tor, abs(math.exp(log_tor) - 1.0))

    # 3. 48-simplex conforming time-foliated (Eilenberg-Zilber) triangulation
    sub48 = tvor4d_48simplex_subdivision(1.0)
    u4_err = max(
        float(sub48["volume_err"]),
        abs(float(sub48["min_simplex_4volume"]) - 4.0 / 3.0),
        abs(float(sub48["max_simplex_4volume"]) - 4.0 / 3.0),
    )

    # 4. Full 4D BZ anisotropic c_tau != 1 constant-background vacuum free-energy supertrace
    m2 = 0.25
    ns_bz, nt_bz = 4, 4
    ks_bz = ((np.arange(ns_bz) + 0.5) / ns_bz - 0.5) * (0.5 * math.pi)
    kt_bz = ((np.arange(nt_bz) + 0.5) / nt_bz - 0.5) * (2.0 * math.pi)
    max_str_log = 0.0
    max_d_str = 0.0
    for ct_v in (0.73, 1.0, 1.31):
        lt_v = (ct_v**2) * 4.0 * np.sin(0.5 * kt_bz) ** 2
        dlt_v = 2.0 * ct_v * 4.0 * np.sin(0.5 * kt_bz) ** 2
        str_tot = 0.0
        dstr_tot = 0.0
        for kx in ks_bz:
            for ky in ks_bz:
                for kz in ks_bz:
                    d0, d1, _, d2, d3 = tvor_grade_laplacians((kx, ky, kz), r1=2.0, single_lc=True)
                    ev3 = [np.maximum(np.real(np.linalg.eigvalsh(m)), 0.0) for m in (d0, d1, d2, d3)]
                    for p in range(5):
                        parts = []
                        if p < 4:
                            parts.append(ev3[p][:, None] + lt_v[None, :])
                        if p > 0:
                            parts.append(ev3[p - 1][:, None] + lt_v[None, :])
                        ev4 = np.vstack(parts)
                        str_tot += ((-1) ** p) * float(np.sum(np.log(ev4 + m2)))
                        dstr_tot += ((-1) ** p) * float(np.sum(dlt_v[None, :] / (ev4 + m2)))
        max_str_log = max(max_str_log, abs(str_tot) / (nt_bz * ns_bz**3))
        max_d_str = max(max_d_str, abs(dstr_tot) / (nt_bz * ns_bz**3))

    # 5. Non-static 4D electric flux E_x != 0: 4D Pauli-Lichnerowicz survival vs Bochner SB breaking
    # Build 1 x 1 x 1 x N_t=4 temporal supercell with uniform Landau-gauge E_x: A_x(t) = -E_x * t
    nt_e = 4
    q_ex = math.pi / 8.0  # quantized flux 4 * q_ex * 4 = 2 pi on PERIOD=4
    # Block-diagonal spatial coboundaries at shifted k_x(t) = k_x0 + q_ex * t, coupled by temporal shift S_t
    k3_base = np.array([0.13, -0.29, 0.41])
    s_shift = np.roll(np.eye(nt_e, dtype=complex), -1, axis=1) - np.eye(nt_e, dtype=complex)  # forward t diff
    b0_s_list, b1_s_list, b2_s_list = [], [], []
    for t_idx in range(nt_e):
        b0t, b1t, b2t = _tvor_weighted_coboundaries(k3_base + np.array([q_ex * t_idx, 0.0, 0.0]), r1=2.0, single_lc=True)
        b0_s_list.append(b0t)
        b1_s_list.append(b1t)
        b2_s_list.append(b2t)
    from scipy.linalg import block_diag

    B0s = block_diag(*b0_s_list)
    B1s = block_diag(*b1_s_list)
    B2s = block_diag(*b2_s_list)
    Dt_2 = np.kron(s_shift, np.eye(2, dtype=complex))
    Dt_14 = np.kron(s_shift, np.eye(14, dtype=complex))
    Dt_24 = np.kron(s_shift, np.eye(24, dtype=complex))
    Dt_12 = np.kron(s_shift, np.eye(12, dtype=complex))
    # Weighted 4D coboundaries at c_tau = 1
    B0_4 = np.vstack([B0s, Dt_2])
    B1_4 = np.block([[B1s, np.zeros((24 * nt_e, 2 * nt_e), complex)], [-Dt_14, B0s]])
    B2_4 = np.block([[B2s, np.zeros((12 * nt_e, 14 * nt_e), complex)], [Dt_24, B1s]])
    B3_4 = np.hstack([-Dt_12, B2s])
    L_eo_e = np.block(
        [
            [B0_4, B1_4.conj().T, np.zeros((16 * nt_e, 12 * nt_e), complex)],
            [np.zeros((36 * nt_e, 2 * nt_e), complex), B2_4, B3_4.conj().T],
        ]
    )
    ev_pl_e = np.sort(np.real(np.linalg.eigvalsh(L_eo_e.conj().T @ L_eo_e)))
    ev_pl_o = np.sort(np.real(np.linalg.eigvalsh(L_eo_e @ L_eo_e.conj().T)))
    ex_pl_err = float(np.max(np.abs(ev_pl_e - ev_pl_o)))
    # Grade-diagonal Bochner Laplacians drop off-diagonal curvature blocks B1 B0, B2 B1, B3 B2:
    D_boch = [
        B0_4.conj().T @ B0_4,
        B0_4 @ B0_4.conj().T + B1_4.conj().T @ B1_4,
        B1_4 @ B1_4.conj().T + B2_4.conj().T @ B2_4,
        B2_4 @ B2_4.conj().T + B3_4.conj().T @ B3_4,
        B3_4 @ B3_4.conj().T,
    ]
    str_boch_sq = sum(((-1) ** p) * float(np.real(np.trace(M @ M))) for p, M in enumerate(D_boch))
    sb_rhs = 2.0 * (
        -float(np.linalg.norm(B1_4 @ B0_4) ** 2)
        + float(np.linalg.norm(B2_4 @ B1_4) ** 2)
        - float(np.linalg.norm(B3_4 @ B2_4) ** 2)
    )
    sb_err = abs(str_boch_sq - sb_rhs)

    # 6. Separable-prism O(k^4) double anisotropy (NG-IV.29)
    def _maxwell_4d_z4(direction: Tuple[float, float, float, float], mode_idx: int) -> float:
        u = np.asarray(direction, float)
        u /= np.linalg.norm(u)
        e_a, e_b = 2.0e-2, 1.0e-2
        vals = []
        from .operator_bank import tvor4d_hodge_stars

        st0, st1, st2, _, _ = tvor4d_hodge_stars(r1=2.0, c_tau=1.0, single_lc=True)
        for eps in (e_a, e_b):
            _, d1, _, _ = tvor4d_prism_coboundaries(eps * u)
            b1w = np.diag(np.sqrt(st2)) @ d1 @ np.diag(1.0 / np.sqrt(st1))
            ev = np.sort(np.real(np.linalg.eigvalsh(b1w.conj().T @ b1w)))
            ev_pos = ev[ev > 1e-10]
            vals.append(float(ev_pos[mode_idx]))
        z1 = (1.0 - vals[0] / e_a**2) / e_a**2
        z2 = (1.0 - vals[1] / e_b**2) / e_b**2
        return (4.0 * z2 - z1) / 3.0

    # Along [1,0,0,0], all 3 modes have zeta_4 = 1/12; along [0,1,0,0] and [1,1,0,0],
    # index 0 is the A_0 longitudinal mode (2/3, 3/16) while indices 1,2 are the 2 transverse photon polarizations (2/9, 11/144)
    z4_time = _maxwell_4d_z4((1.0, 0.0, 0.0, 0.0), 0)
    z4_space = _maxwell_4d_z4((0.0, 1.0, 0.0, 0.0), 1)
    z4_1100 = _maxwell_4d_z4((1.0, 1.0, 0.0, 0.0), 1)

    # 7. Two-grid equal-aspect-ratio (L_t = L_s) 1-loop photon LIV (NG-IV.30, [GATE7] compliant)
    sc_16_4 = _scalar_4d_vp_equal_box(ns=4, m2=1.0, r1=2.0)
    sc_24_6 = _scalar_4d_vp_equal_box(ns=6, m2=1.0, r1=2.0)
    kd_12_3 = _kd_4d_vp_equal_box_per_flavor(ns=3, mass=1.0, r1=2.0)
    kd_16_4 = _kd_4d_vp_equal_box_per_flavor(ns=4, mass=1.0, r1=2.0)

    return Tvor4dPrismTorsionSupertraceResult(
        betti_t4=betti,
        max_nilpotency_err=max_nil,
        n_simplices=int(sub48["n_simplices"]),
        uniform_4vol_err=u4_err,
        unmatched_lateral_3faces=int(sub48["unmatched_lateral_3faces"]),
        cap_3faces_count=int(sub48["cap_3faces_count"]),
        max_witten_52_err=max_wit,
        max_ray_singer_4d_torsion_err=max_rs_tor,
        max_aniso_str_log_err=max_str_log,
        max_aniso_d_ctau_str_err=max_d_str,
        ex_flux_pauli_lich_str_err=ex_pl_err,
        ex_flux_bochner_sb_defect=str_boch_sq,
        ex_flux_bochner_sb_identity_err=sb_err,
        prism_zeta4_time=z4_time,
        prism_zeta4_space_maxwell=z4_space,
        prism_zeta4_1100_maxwell=z4_1100,
        scalar_vp_zb_minus_ze_16_4=sc_16_4,
        scalar_vp_zb_minus_ze_24_6=sc_24_6,
        kd_vp_zb_minus_ze_12_3_per_flavor=kd_12_3,
        kd_vp_zb_minus_ze_16_4_per_flavor=kd_16_4,
    )


# =============================================================================
# 3. L5.3.2 — O_h FIBER WEYL AUTOMORPHISM, BILINEAR NO-GO, & SINGLE-SITE SMG
# =============================================================================


@dataclass(frozen=True)
class OhFiberAutomorphismBilinearNogoSmgResult:
    p_minus_oh_commutant_rank: int
    su3_oh_closure_err: float
    inversion_su3_trivial_err: float
    bip_site_su3_cubic_anomaly: float
    bip_site_outer_conj_count: int
    oh_irrep_su3_cubic_anomaly: float
    dirac_mass_48d_rank_raw: int
    dirac_mass_48d_rank_bip_site: int
    dirac_mass_48d_taste_comm_err: float
    smg_h4_gap: float
    smg_h4_oh_ps_err: float
    smg_h4_rdm_err: float
    smg_h8_gap: float
    smg_h8_oh_err: float
    smg_h8_su2_taste_err: float
    smg_hpair_e0: float
    smg_hpair_gap: float
    smg_hpair_u1v_err: float
    smg_hpair_oh_err: float
    smg_hpair_rdm_err: float
    smg_hmirror_24o_err: float
    improper_oh_lr_swap_ll_err: float


def _fock_creation_ops(n_modes: int) -> List[np.ndarray]:
    dim = 1 << n_modes
    ops: List[np.ndarray] = []
    for m in range(n_modes):
        c_dag = np.zeros((dim, dim), dtype=complex)
        bit = 1 << m
        for st in range(dim):
            if not (st & bit):
                # Jordan-Wigner sign from occupied lower bits
                parity = bin(st & (bit - 1)).count("1")
                c_dag[st | bit, st] = -1.0 if (parity % 2) else 1.0
        ops.append(c_dag)
    return ops


def _single_particle_to_fock(u: np.ndarray, c_dags: List[np.ndarray]) -> np.ndarray:
    """Lift an n x n single-particle unitary U to the 2^n-dimensional Fock space."""
    n = u.shape[0]
    dim = 1 << n
    out = np.zeros((dim, dim), dtype=complex)
    vac = np.zeros(dim, dtype=complex)
    vac[0] = 1.0
    # Transformed creation ops: d_j^dag = sum_i U_{ij} c_i^dag
    d_dags = [sum(u[i, j] * c_dags[i] for i in range(n)) for j in range(n)]
    out[:, 0] = vac
    for st in range(1, dim):
        v = vac.copy()
        # Apply in descending bit order to match standard JW state ordering |n_{n-1}...n_0>
        for m in range(n - 1, -1, -1):
            if st & (1 << m):
                v = d_dags[m] @ v
        out[:, st] = v
    return out


def _one_body_rdm(psi: np.ndarray, c_dags: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    n = len(c_dags)
    c_anns = [c.conj().T for c in c_dags]
    rho1 = np.zeros((n, n), dtype=complex)
    kappa = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(n):
            rho1[i, j] = np.vdot(psi, (c_dags[i] @ c_anns[j]) @ psi)
            kappa[i, j] = np.vdot(psi, (c_anns[i] @ c_anns[j]) @ psi)
    return rho1, kappa


def verify_oh_fiber_weyl_automorphism_bilinear_nogo_and_quartic_smg() -> OhFiberAutomorphismBilinearNogoSmgResult:
    """Verify 48-O_h G_V fiber automorphism, 48D Dirac-mass bilinear no-go, & single-site SMG."""
    gv = _gv_kronecker_bundle()
    oh_12 = gv_oh_48_perm_matrices()
    g3_list = oh_48_r3_matrices()

    # Extract exact 6D twin-odd basis Q_- (12x6) in (bip=2) x (axis=3) order
    e_odd = np.array([1.0, -1.0], dtype=float) / math.sqrt(2.0)
    q_minus = np.kron(np.eye(6, dtype=float), e_odd[:, None])  # (12, 6)
    u_minus_list = [q_minus.T @ u @ q_minus for u in oh_12]

    # 1. Exact End_{O_h}(P_-^twin) rank via Reynolds averaging
    rng = np.random.default_rng(1303)
    basis_vecs = []
    for _ in range(12):
        r_mat = rng.normal(size=(6, 6))
        avg = sum(u @ r_mat @ u.T for u in u_minus_list) / 48.0
        basis_vecs.append(avg.ravel())
    sv_comm = np.linalg.svd(np.column_stack(basis_vecs), compute_uv=False)
    comm_rank = int(np.sum(sv_comm > 1e-10))

    # 2. Exact O_h Weyl automorphism on su(3)_c & U_-(i) = -I_6 triviality (NG-IV.31)
    su3_12 = gv_su3_odd_generators()
    su3_6_raw = [q_minus.T @ g @ q_minus for g in su3_12]
    b_su3 = np.column_stack([g.ravel() for g in su3_6_raw])
    q_su3, _ = np.linalg.qr(b_su3)
    closure_err = 0.0
    for u in u_minus_list:
        for g in su3_6_raw:
            ug = (u @ g @ u.T).ravel()
            closure_err = max(closure_err, float(np.linalg.norm(ug - q_su3 @ (q_su3.conj().T @ ug))))

    inv_idx = next(idx for idx, g3 in enumerate(g3_list) if np.allclose(g3, -np.eye(3)))
    u_inv = u_minus_list[inv_idx]
    inv_triv_err = max(float(np.linalg.norm(u_inv @ g @ u_inv.T - g)) for g in su3_6_raw)

    # Anomaly-free (3_+ + 3bar_-) [sigma_z] and (3_{T1u} + 3bar_{T2u}) [sigma_x] embeddings
    lams_3 = [g[:3, :3] for g in su3_6_raw]
    su3_bip_site = [np.block([[ta, np.zeros((3, 3), complex)], [np.zeros((3, 3), complex), -ta.T]]) for ta in lams_3]
    p_t1u = 0.5 * np.kron(np.eye(2) + np.array([[0, 1], [1, 0]]), np.eye(3))
    p_t2u = 0.5 * np.kron(np.eye(2) - np.array([[0, 1], [1, 0]]), np.eye(3))
    su3_oh_irrep = [
        p_t1u @ np.kron(np.eye(2), ta) @ p_t1u + p_t2u @ np.kron(np.eye(2), -ta.T) @ p_t2u
        for ta in lams_3
    ]

    def _max_cubic_anom(gens: List[np.ndarray]) -> float:
        mx = 0.0
        for a in range(8):
            for b in range(a, 8):
                ab = gens[a] @ gens[b] + gens[b] @ gens[a]
                for c in range(b, 8):
                    mx = max(mx, abs(complex(np.trace(ab @ gens[c]))))
        return float(mx)

    anom_bip = _max_cubic_anom(su3_bip_site)
    anom_oh = _max_cubic_anom(su3_oh_irrep)

    # Count outer automorphisms (det R^(8) = -1) in bipartite-site (3_+ + 3bar_-) basis
    b_bs = np.column_stack([g.ravel() for g in su3_bip_site])
    # Orthonormalize with respect to Frobenius inner product: Tr(T_a T_b) = delta_ab (2 * 1/2 = 1)
    outer_cnt = 0
    for u in u_minus_list:
        r8 = np.zeros((8, 8), dtype=float)
        for j, gj in enumerate(su3_bip_site):
            ug = u @ gj @ u.T
            for i, gi in enumerate(su3_bip_site):
                r8[i, j] = float(np.real(np.trace(gi.conj().T @ ug)))
        if float(np.linalg.det(r8)) < 0.0:
            outer_cnt += 1

    # 3. 8D T_Vor Dirac doublet & 48D O_h x SU(3)_c Dirac-mass bilinear no-go (NG-IV.32)
    # Extract exact 8 harmonic zero modes at Gamma of tvor_h_kd_52(0, r1=2)
    h0_52 = tvor_h_kd_52((0.0, 0.0, 0.0), r1=2.0)
    ev52, V52 = eigh(h0_52)
    zero_idx = np.where(np.abs(ev52) < 1e-10)[0]
    P8_raw = V52[:, zero_idx]  # (52, 8)
    gamma52 = np.diag(np.concatenate([np.ones(26), -np.ones(26)])).astype(complex)
    # Diagonalize beta_KD = P8^dag gamma52 P8 into (+I_4, -I_4) even/odd order
    b_raw = P8_raw.conj().T @ gamma52 @ P8_raw
    ev_b, U_b = eigh(0.5 * (b_raw + b_raw.conj().T))
    # Put +1 (even: 0+2 forms) first, -1 (odd: 1+3 forms) second
    perm_b = np.argsort(-ev_b)
    P8 = P8_raw @ U_b[:, perm_b]
    beta_kd = np.diag([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]).astype(complex)

    # Extract alpha_1, alpha_2, alpha_3 via 4th-order Richardson at Gamma
    h_k = 1.0e-3
    alphas = []
    for ax in range(3):
        ea = np.zeros(3)
        ea[ax] = h_k
        d1 = (tvor_h_kd_52(ea, r1=2.0) - tvor_h_kd_52(-ea, r1=2.0)) / (2.0 * h_k)
        d2 = (tvor_h_kd_52(2.0 * ea, r1=2.0) - tvor_h_kd_52(-2.0 * ea, r1=2.0)) / (4.0 * h_k)
        h_d = (4.0 * d1 - d2) / 3.0
        a_m = P8.conj().T @ h_d @ P8
        alphas.append(0.5 * (a_m + a_m.conj().T))
    gamma5_d = -1j * alphas[0] @ alphas[1] @ alphas[2]
    gamma5_d = 0.5 * (gamma5_d + gamma5_d.conj().T)

    # Align even block to A_1g (grade 0, 1 mode) + T_1g (grade 2, 3 modes) and odd to A_1u (grade 3) + T_1u (grade 1)
    # Grade-0 sits in indices [0:2], grade-2 in [2:26], grade-1 in [26:40], grade-3 in [40:52] of H_KD_52!
    proj_g0 = np.zeros((52, 52), complex); proj_g0[:2, :2] = np.eye(2)
    proj_g3 = np.zeros((52, 52), complex); proj_g3[40:52, 40:52] = np.eye(12)
    m_g0 = P8[:, :4].conj().T @ proj_g0 @ P8[:, :4]
    ev_g0, u_g0 = eigh(0.5 * (m_g0 + m_g0.conj().T))
    p_ev = P8[:, :4] @ u_g0[:, np.argsort(-ev_g0)]  # col 0 = A_1g, cols 1..3 = T_1g
    # Map odd modes via alpha_a |A_1g> and gamma5_d |A_1g> so D_odd(g) = det(g) D_even(g) explicitly!
    v_a1g = p_ev[:, 0]
    v_t1u = [P8 @ (alphas[ax] @ (P8.conj().T @ v_a1g)) for ax in range(3)]
    v_a1u = P8 @ (gamma5_d @ (P8.conj().T @ v_a1g))
    # Align T_1g = gamma5_d |T_1u> so exact O_h rep is diag(1, det(g)*g3, det(g), g3)!
    v_t1g = [P8 @ (gamma5_d @ (P8.conj().T @ v_t1u[ax])) for ax in range(3)]
    P8_can = np.column_stack([v_a1g, v_t1g[0], v_t1g[1], v_t1g[2], v_a1u, v_t1u[0], v_t1u[1], v_t1u[2]])
    # Re-express alpha_a, gamma5_d, and explicit 48-element O_h representation D8(g) in canonical basis
    alphas_c = [P8_can.conj().T @ P8 @ a @ P8.conj().T @ P8_can for a in alphas]
    gamma5_c = P8_can.conj().T @ P8 @ gamma5_d @ P8.conj().T @ P8_can
    D8_list = []
    for g3 in g3_list:
        det_g = float(np.linalg.det(g3))
        d_ev = np.zeros((4, 4), dtype=complex)
        d_ev[0, 0] = 1.0
        d_ev[1:, 1:] = det_g * g3  # T_1g
        d_od = det_g * d_ev  # A_1u + T_1u = det(g) * (A_1g + T_1g)
        D8_list.append(np.block([[d_ev, np.zeros((4, 4), complex)], [np.zeros((4, 4), complex), d_od]]))

    # Exact commuting su(2)_taste generators (commuting with alpha_a, beta_kd, gamma5_c):
    # Find 3 traceless Hermitian matrices commuting with alpha_a & beta_kd & gamma5_c via nullspace
    def _find_su2_taste() -> List[np.ndarray]:
        constraints = []
        for op in (*alphas_c, beta_kd, gamma5_c):
            # [X, op] = 0 -> (op^T x I - I x op) vec(X) = 0
            constraints.append(np.kron(op.T, np.eye(8)) - np.kron(np.eye(8), op))
        M_c = np.vstack(constraints)
        _, s, vh = np.linalg.svd(M_c)
        null_vecs = vh[s < 1e-9]
        mats = [v.reshape(8, 8) for v in null_vecs]
        # Keep traceless Hermitian span (dim = 3)
        out_t = []
        for m in mats:
            for cand in (0.5 * (m + m.conj().T), -0.5j * (m - m.conj().T)):
                cand = cand - (np.trace(cand) / 8.0) * np.eye(8)
                if np.linalg.norm(cand) > 1e-8:
                    out_t.append(cand)
        # Orthonormalize to 3 basis matrices
        q_t, _ = np.linalg.qr(np.column_stack([m.ravel() for m in out_t]))
        return [q_t[:, idx].reshape(8, 8) for idx in range(3)]

    su2_taste_ops = _find_su2_taste()

    # Exact 48D O_h x SU(3)_c Dirac-mass bilinear rank ({M, alpha_a x I_6} = 0)
    # Using exact Kronecker factoring: {M_48, alpha_a x I_6} = 0 iff M_48 in (DiracMass_8) x End(C^6)
    # Compute 8D Dirac mass space (dim 16) first
    dm_cons = np.vstack([np.kron(a.T, np.eye(8)) + np.kron(np.eye(8), a) for a in alphas_c])
    _, s_dm, vh_dm = np.linalg.svd(dm_cons)
    dm8_basis = [v.reshape(8, 8) for v in vh_dm[s_dm < 1e-9]]  # 16 matrices

    def _dirac_mass_48_rank_and_taste_err(su3_6_emb: List[np.ndarray]) -> Tuple[int, float]:
        # First find End_{SU(3)_c}(C^6) (dim 4 in raw, dim 2 in bip-site)
        c_su3 = np.vstack([np.kron(g.T, np.eye(6)) - np.kron(np.eye(6), g) for g in su3_6_emb])
        _, s_s, vh_s = np.linalg.svd(c_su3)
        end6 = [v.reshape(6, 6) for v in vh_s[s_s < 1e-9]]
        # Tensor basis (16 * len(end6)) -> Reynolds average under 48-element O_h
        avg_mats = []
        for m8 in dm8_basis:
            for m6 in end6:
                m48_avg = np.zeros((48, 48), dtype=complex)
                for d8, u6 in zip(D8_list, u_minus_list):
                    m48_avg += np.kron(d8 @ m8 @ d8.conj().T, u6 @ m6 @ u6.T)
                m48_avg /= 48.0
                if np.linalg.norm(m48_avg) > 1e-10:
                    avg_mats.append(m48_avg)
        if not avg_mats:
            return 0, 0.0
        sv_48 = np.linalg.svd(np.column_stack([m.ravel() for m in avg_mats]), compute_uv=False)
        rk = int(np.sum(sv_48 > 1e-9))
        # Check [M_48, T_taste x I_6]
        t_err = 0.0
        for m48 in avg_mats:
            for t8 in su2_taste_ops:
                t48 = np.kron(t8, np.eye(6))
                t_err = max(t_err, float(np.max(np.abs(m48 @ t48 - t48 @ m48))))
        return rk, t_err

    rk_raw, t_err_raw = _dirac_mass_48_rank_and_taste_err(su3_6_raw)
    rk_bip, t_err_bip = _dirac_mass_48_rank_and_taste_err(su3_bip_site)
    taste_comm_err = max(t_err_raw, t_err_bip)

    # 4. Exact Single-Site (t = 0) 4-Fermion SMG Diagonalizations (16 & 256 states)
    c4_dags = _fock_creation_ops(4)
    o4_dag = c4_dags[0] @ c4_dags[1] @ c4_dags[2] @ c4_dags[3]
    H_smg_4 = o4_dag + o4_dag.conj().T
    ev4, ec4 = eigh(H_smg_4)
    gs4 = ec4[:, 0]
    rho1_4, kappa_4 = _one_body_rdm(gs4, c4_dags)
    h4_rdm_err = max(
        float(np.max(np.abs(rho1_4 - 0.5 * np.eye(4)))),
        float(np.max(np.abs(kappa_4))),
    )
    h4_oh_ps_err = 0.0
    for g3 in g3_list:
        u_ps = np.zeros((4, 4), dtype=complex)
        u_ps[:3, :3] = g3
        u_ps[3, 3] = float(np.linalg.det(g3))
        uf = _single_particle_to_fock(u_ps, c4_dags)
        h4_oh_ps_err = max(
            h4_oh_ps_err,
            float(np.max(np.abs(uf @ H_smg_4 @ uf.conj().T - H_smg_4))),
            float(np.linalg.norm(uf @ gs4 - gs4)),
        )

    # 8-mode Fock space (256 states)
    c8_dags = _fock_creation_ops(8)
    c8_anns = [c.conj().T for c in c8_dags]
    a_dags, b_dags = c8_dags[:4], c8_dags[4:]
    b_anns = c8_anns[4:]
    u_f8_list = [
        np.kron(
            _single_particle_to_fock(d8[4:, 4:], c4_dags),
            _single_particle_to_fock(d8[:4, :4], c4_dags),
        )
        for d8 in D8_list
    ]

    # (B1) Z_4-chiral Catterall SMG H_8
    oa_d = a_dags[0] @ a_dags[1] @ a_dags[2] @ a_dags[3]
    ob_d = b_dags[0] @ b_dags[1] @ b_dags[2] @ b_dags[3]
    H_smg_8 = (oa_d + oa_d.conj().T) + (ob_d + ob_d.conj().T)
    ev8, ec8 = eigh(H_smg_8)
    gs8 = ec8[:, 0]
    h8_oh_err = max(
        max(float(np.max(np.abs(u @ H_smg_8 @ u.conj().T - H_smg_8))) for u in u_f8_list),
        max(float(np.linalg.norm(u @ gs8 - gs8)) for u in u_f8_list),
    )
    q_taste_8 = [
        sum(t[i, j] * (c8_dags[i] @ c8_anns[j]) for i in range(8) for j in range(8))
        for t in su2_taste_ops
    ]
    h8_su2_err = max(
        max(float(np.max(np.abs(qt @ H_smg_8 - H_smg_8 @ qt))) for qt in q_taste_8),
        max(float(np.linalg.norm(qt @ gs8)) for qt in q_taste_8),
    )

    # (B2) U(1)_V-conserving 48-O_h-invariant quartic Hodge-pair SMG H_pair
    def _eps4(i: int, j: int, k: int, l: int) -> int:
        arr = [i, j, k, l]
        if len(set(arr)) < 4:
            return 0
        return 1 if (sum(1 for p in range(4) for q in range(p + 1, 4) if arr[p] > arr[q]) % 2 == 0) else -1

    H_pair = np.zeros((256, 256), dtype=complex)
    for i, j in combinations(range(4), 2):
        for k, l in combinations(range(4), 2):
            e4 = _eps4(i, j, k, l)
            if e4 != 0:
                term = e4 * (a_dags[i] @ a_dags[j] @ b_anns[k] @ b_anns[l])
                H_pair += term + term.conj().T

    n_tot = sum(c8_dags[m] @ c8_anns[m] for m in range(8))
    hp_u1_err = float(np.max(np.abs(H_pair @ n_tot - n_tot @ H_pair)))
    ev_p, ec_p = eigh(H_pair)
    gs_p = ec_p[:, 0]
    rho1_p, kappa_p = _one_body_rdm(gs_p, c8_dags)
    hp_rdm_err = max(
        float(np.max(np.abs(rho1_p - 0.5 * np.eye(8)))),
        float(np.max(np.abs(kappa_p))),
    )
    hp_oh_err = max(
        max(float(np.max(np.abs(u @ H_pair @ u.conj().T - H_pair))) for u in u_f8_list),
        max(float(np.linalg.norm(u @ gs_p - gs_p)) for u in u_f8_list),
    )

    # (B3) Proper 24-O chiral mirror-gapping H_mirror & improper O_h \ O L<->R swap (NG-IV.33)
    _, u_weyl = eigh(gamma5_c)
    d8_weyl = [u_weyl.conj().T @ d @ u_weyl for d in D8_list]
    imp_ll_err = max(
        float(np.max(np.abs(d8_weyl[i][:4, :4])))
        for i in range(48)
        if float(np.linalg.det(g3_list[i])) < 0.0
    )
    or_dag = c8_dags[0] @ c8_dags[1] @ c8_dags[2] @ c8_dags[3]
    H_mirror = or_dag + or_dag.conj().T
    hm_24o_err = 0.0
    for i in range(48):
        if float(np.linalg.det(g3_list[i])) > 0.0:
            uf = np.kron(
                _single_particle_to_fock(d8_weyl[i][4:, 4:], c4_dags),
                _single_particle_to_fock(d8_weyl[i][:4, :4], c4_dags),
            )
            hm_24o_err = max(hm_24o_err, float(np.max(np.abs(uf @ H_mirror @ uf.conj().T - H_mirror))))

    return OhFiberAutomorphismBilinearNogoSmgResult(
        p_minus_oh_commutant_rank=comm_rank,
        su3_oh_closure_err=closure_err,
        inversion_su3_trivial_err=inv_triv_err,
        bip_site_su3_cubic_anomaly=anom_bip,
        bip_site_outer_conj_count=outer_cnt,
        oh_irrep_su3_cubic_anomaly=anom_oh,
        dirac_mass_48d_rank_raw=rk_raw,
        dirac_mass_48d_rank_bip_site=rk_bip,
        dirac_mass_48d_taste_comm_err=taste_comm_err,
        smg_h4_gap=float(ev4[1] - ev4[0]),
        smg_h4_oh_ps_err=h4_oh_ps_err,
        smg_h4_rdm_err=h4_rdm_err,
        smg_h8_gap=float(ev8[1] - ev8[0]),
        smg_h8_oh_err=h8_oh_err,
        smg_h8_su2_taste_err=h8_su2_err,
        smg_hpair_e0=float(ev_p[0]),
        smg_hpair_gap=float(ev_p[1] - ev_p[0]),
        smg_hpair_u1v_err=hp_u1_err,
        smg_hpair_oh_err=hp_oh_err,
        smg_hpair_rdm_err=hp_rdm_err,
        smg_hmirror_24o_err=hm_24o_err,
        improper_oh_lr_swap_ll_err=imp_ll_err,
    )
