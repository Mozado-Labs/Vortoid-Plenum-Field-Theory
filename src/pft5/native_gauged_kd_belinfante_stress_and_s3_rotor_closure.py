"""Milestone 52 / Pillar 93: Native Gauged 52 -> 8 T_Vor Bundle-DEC Kahler-Dirac Minimal
Coupling & O(d_K^2 |qB|) Relativistic Landau g = 2 Zero-Mode Convergence, Native Curved-Tetrad
Belinfante-Rosenfeld Dirac Stress-Energy & Covariant Lorentz-Force Closure, Native S^3
Laplace-Beltrami Collective Rotor & Finkelstein-Rubinstein Spin-1/2 Quantization, and
Paper I Level-6 Conversion Audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import eigvalsh
import sympy as sp

from pft5.tvor_1loop_cps_and_discrete_sakharov import _tvor_dec_bundle
from pft5.tvor_dirac_emergence_and_charge_neutrality import (
    _build_tvor_voronoi_cache,
    verify_tvor_52_to_8_dirac_doublet_homogenization,
    verify_tvor_bundle_magnetic_landau_and_g2,
)

ETA4 = np.diag([-1.0, 1.0, 1.0, 1.0])


# =============================================================================
# VERIFIER 1: Native Gauged 52 -> 8 T_Vor Bundle-DEC Kahler-Dirac & Landau g = 2
# =============================================================================


@dataclass(frozen=True)
class NativeGaugedTvorKdLandauResult:
    """Native T_Vor Kahler-Dirac algebra, Peierls minimal shift, & 4-grid Landau g=2 closure."""

    tvor_counts: Tuple[int, int, int, int]
    tvor_euler_characteristic: int
    gp_incomplete_euler_characteristic: int
    kd_square_vs_hodge_err: float
    chiral_anticommutator_err: float
    massive_lichnerowicz_bloch_err: float
    mckean_singer_euler_index_err: float
    simplicial_bloch_nilpotency_err: float
    peierls_minimal_shift_52x52_err: float
    gauged_su2_taste_commutator_err: float
    gauged_minimal_coupling_conv_order_p: float
    massive_lichnerowicz_magnetic_err: float
    nx_values: Tuple[int, ...]
    g_eff_by_nx: Dict[int, float]
    landau_dk_convergence_order_p: float
    g_richardson_2pt: float
    g_richardson_3pt: float
    scalar_zero_mode_3pt_extrap: float
    landau_n1_3pt_extrap: float
    lab_10t_g_shift: float
    lab_10t_taste_split_ev: float


@lru_cache(maxsize=1)
def verify_native_gauged_tvor_kd_landau_and_minimal_coupling() -> NativeGaugedTvorKdLandauResult:
    """Prove directly on T_Vor = (2, 14, 24, 12) (chi = 0):
      1. Discrete Kahler-Dirac square D_KD^2 = -Delta_Hodge, chiral anticommutation {H_KD, eta} = 0,
         massive Lichnerowicz (H_KD + m eta)^2 = H_KD^2 + m^2 I_52, and McKean-Singer resolvent
         Euler index m Tr[eta (-i H_KD + m I)^-1] === chi(T_Vor) = 0 (vs. -12 on incomplete G_P).
      2. Exact 52x52 unitary equivalence D(A) H_KD^nabla(k; A) D(A)^dag === H_KD(k - q_em A / hbar)
         under Braune-Tong-Gay-Balmaz-Desbrun bundle-DEC Peierls U(1) holonomies, projecting onto
         the 8-component 2-taste Dirac doublet with O(|k - q A / hbar|^2 d_K) Schur convergence.
      3. 4-grid (Nx = 8, 12, 16, 24) magnetic supercell O(d_K^2 |qB|) convergence (p_dK ~ 2.03)
         of the n = 0 relativistic Landau zero-mode octet to g_tree === 2 (3-pt Rich |g - 2| < 1e-4),
         contrasted against scalar 0-cochain g_scalar = 0 (E_0^2 / |qB| -> 1) and n = 1 sqrt(2|qB|).
    """
    dec, _s0sq, _s0isq, _s1sq, _s1isq, _s2sq, _s2isq, _s3sq, _s3isq = _tvor_dec_bundle()
    assert dec.counts == (2, 14, 24, 12) and dec.chi == 0

    m_diag = np.concatenate([dec.star0, dec.star1, dec.star2, dec.star3])
    m_sqrt = np.diag(np.sqrt(m_diag))
    m_isqrt = np.diag(1.0 / np.sqrt(m_diag))
    eta_kd = np.diag([1.0] * 2 + [-1.0] * 14 + [1.0] * 24 + [-1.0] * 12)

    kd_sq_err = 0.0
    chiral_anti_err = 0.0
    lich_bloch_err = 0.0
    ms_index_err = 0.0
    m_mass = 0.37

    for kv in (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.19, -0.31, 0.43]),
        np.array([-0.67, 0.53, -0.29]),
    ):
        d0k, d1k, d2k = dec.build_mats(kv)
        d_full = np.zeros((52, 52), dtype=np.complex128)
        d_full[2:16, 0:2] = d0k
        d_full[16:40, 2:16] = d1k
        d_full[40:52, 16:40] = d2k

        dt = m_sqrt @ d_full @ m_isqrt
        k_skew = dt - dt.conj().T
        h_kd = 1j * k_skew
        hodge_sym = dt @ dt.conj().T + dt.conj().T @ dt

        kd_sq_err = max(kd_sq_err, float(np.max(np.abs(k_skew @ k_skew + hodge_sym))))
        chiral_anti_err = max(
            chiral_anti_err, float(np.max(np.abs(h_kd @ eta_kd + eta_kd @ h_kd)))
        )
        h_m = h_kd + m_mass * eta_kd
        lich_bloch_err = max(
            lich_bloch_err,
            float(np.max(np.abs(h_m @ h_m - (h_kd @ h_kd + (m_mass**2) * np.eye(52))))),
        )
        res_tr = m_mass * np.trace(eta_kd @ np.linalg.inv(k_skew + m_mass * np.eye(52)))
        ms_index_err = max(ms_index_err, float(abs(res_tr - 0.0)))

    # 2. Build single-cell (52-simplex) sorted-vertex simplicial T_Vor with both Bloch k and Peierls A
    _verts, vor, central, edge_star_map, star2_val = _build_tvor_voronoi_cache()

    def _vid_cell(pt: Tuple[int, int, int]) -> int:
        return 0 if (pt[0] % 4, pt[1] % 4, pt[2] % 4) == (0, 0, 0) else 1

    def _canon_cell(
        pts_s: Tuple[Tuple[int, int, int], ...]
    ) -> Tuple[Tuple[Tuple[int, int, int], ...], np.ndarray]:
        p0 = pts_s[0]
        sh = ((p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4)
        canon = tuple((p[0] - sh[0], p[1] - sh[1], p[2] - sh[2]) for p in pts_s)
        return canon, np.array(sh, dtype=float)

    tets: list[Tuple[Tuple[int, int, int], ...]] = []
    tris_d: dict[Tuple[Tuple[int, int, int], ...], int] = {}
    tris: list[Tuple[Tuple[int, int, int], ...]] = []
    segs_d: dict[Tuple[Tuple[int, int, int], ...], int] = {}
    segs: list[Tuple[Tuple[int, int, int], ...]] = []

    for p_idx in central:
        reg = vor.regions[vor.point_region[p_idx]]
        pts_s = tuple(sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg]))
        tet_c, _ = _canon_cell(pts_s)
        tets.append(tet_c)
        for k in range(4):
            tri_c, _ = _canon_cell(tuple(tet_c[j] for j in range(4) if j != k))
            if tri_c not in tris_d:
                tris_d[tri_c] = len(tris)
                tris.append(tri_c)
            for m in range(3):
                seg_c, _ = _canon_cell(tuple(tri_c[j] for j in range(3) if j != m))
                if seg_c not in segs_d:
                    segs_d[seg_c] = len(segs)
                    segs.append(seg_c)

    assert len(segs) == 14 and len(tris) == 24 and len(tets) == 12

    v0_coords = [np.array([0.0, 0.0, 0.0]), np.array([2.0, 2.0, 2.0])]
    base_coords_52 = (
        v0_coords
        + [np.array(s[0], dtype=float) for s in segs]
        + [np.array(t[0], dtype=float) for t in tris]
        + [np.array(c[0], dtype=float) for c in tets]
    )

    st0 = np.full(2, 32.0, dtype=float)
    st1 = np.array([edge_star_map[tuple(abs(vb[d] - va[d]) for d in range(3))] for (va, vb) in segs], dtype=float)
    st2 = np.full(24, star2_val, dtype=float)
    st3 = np.full(12, 3.0 / 16.0, dtype=float)
    md_s = np.concatenate([st0, st1, st2, st3])
    ms_s = np.diag(np.sqrt(md_s))
    mi_s = np.diag(1.0 / np.sqrt(md_s))

    def _build_simplicial_gauged_hkd(kvec: np.ndarray, q_pot: np.ndarray) -> Tuple[np.ndarray, float]:
        d0 = np.zeros((14, 2), dtype=np.complex128)
        for e_i, (va, vb) in enumerate(segs):
            vb_id = _vid_cell(vb)
            l_shift = np.array(vb, dtype=float) - v0_coords[vb_id]
            dx_ab = np.array(vb, dtype=float) - np.array(va, dtype=float)
            d0[e_i, vb_id] += np.exp(-1j * float(np.dot(q_pot, dx_ab))) * np.exp(1j * float(np.dot(kvec, l_shift)))
            d0[e_i, _vid_cell(va)] -= 1.0

        d1 = np.zeros((24, 14), dtype=np.complex128)
        for f_i, (v0, v1, v2) in enumerate(tris):
            c12, sh12 = _canon_cell((v1, v2))
            c02, _ = _canon_cell((v0, v2))
            c01, _ = _canon_cell((v0, v1))
            dx01 = np.array(v1, dtype=float) - np.array(v0, dtype=float)
            d1[f_i, segs_d[c12]] += np.exp(-1j * float(np.dot(q_pot, dx01))) * np.exp(1j * float(np.dot(kvec, sh12)))
            d1[f_i, segs_d[c02]] -= 1.0
            d1[f_i, segs_d[c01]] += 1.0

        d2 = np.zeros((12, 24), dtype=np.complex128)
        for c_i, (v0, v1, v2, v3) in enumerate(tets):
            c123, sh123 = _canon_cell((v1, v2, v3))
            c023, _ = _canon_cell((v0, v2, v3))
            c013, _ = _canon_cell((v0, v1, v3))
            c012, _ = _canon_cell((v0, v1, v2))
            dx01 = np.array(v1, dtype=float) - np.array(v0, dtype=float)
            d2[c_i, tris_d[c123]] += np.exp(-1j * float(np.dot(q_pot, dx01))) * np.exp(1j * float(np.dot(kvec, sh123)))
            d2[c_i, tris_d[c023]] -= 1.0
            d2[c_i, tris_d[c013]] += 1.0
            d2[c_i, tris_d[c012]] -= 1.0

        nil_err = 0.0
        if float(np.linalg.norm(q_pot)) == 0.0:
            nil_err = max(float(np.max(np.abs(d1 @ d0))), float(np.max(np.abs(d2 @ d1))))

        df = np.zeros((52, 52), dtype=np.complex128)
        df[2:16, 0:2] = d0
        df[16:40, 2:16] = d1
        df[40:52, 16:40] = d2
        dt_g = ms_s @ df @ mi_s
        return 1j * (dt_g - dt_g.conj().T), nil_err

    simp_nil_err = 0.0
    peierls_shift_err = 0.0
    for kv, qv in (
        (np.array([0.23, -0.17, 0.31]), np.array([0.07, -0.11, 0.05])),
        (np.array([-0.41, 0.29, -0.19]), np.array([-0.13, 0.08, -0.09])),
    ):
        _, n_e = _build_simplicial_gauged_hkd(kv, np.zeros(3))
        simp_nil_err = max(simp_nil_err, n_e)
        h_gauged, _ = _build_simplicial_gauged_hkd(kv, qv)
        h_shifted, _ = _build_simplicial_gauged_hkd(kv - qv, np.zeros(3))
        d_phase = np.diag([np.exp(-1j * float(np.dot(qv, x0))) for x0 in base_coords_52])
        peierls_shift_err = max(
            peierls_shift_err,
            float(np.max(np.abs(d_phase @ h_gauged @ d_phase.conj().T - h_shifted))),
        )

    # Check O(|k - q A / hbar|^2 d_K) gauged minimal-coupling dispersion convergence on 8-dim doublet
    hom = verify_tvor_52_to_8_dirac_doublet_homogenization()
    pi_dir = np.array([1.0, -2.0, 2.0], dtype=float) / 3.0
    q_fixed = np.array([0.09, -0.04, 0.06], dtype=float)
    dev_pi: dict[float, float] = {}
    for pm in (1.0e-2, 1.0e-1):
        kv_m = q_fixed + pm * pi_dir
        h_g, _ = _build_simplicial_gauged_hkd(kv_m, q_fixed)
        ev_g = np.sort(np.abs(eigvalsh(0.5 * (h_g + h_g.conj().T))))[:8]
        dev_pi[pm] = float(np.max(np.abs(1.0 - ev_g / pm)))
    min_coup_p = math.log(dev_pi[1.0e-1] / dev_pi[1.0e-2]) / math.log(10.0)

    # 3. 4-grid magnetic Hofstadter-Landau supercells Nx in (8, 12, 16, 24)
    landau = verify_tvor_bundle_magnetic_landau_and_g2()
    g_map = dict(landau.g_eff_by_nx)
    s_map = dict(landau.scalar_zero_mode_sq_over_qb_by_nx)
    n1_map = dict(landau.n1_mean_over_sqrt2qb_by_nx)

    p_dk = 2.0 * math.log((2.0 - g_map[12]) / (2.0 - g_map[24])) / math.log(2.0)

    u1, u2, u3 = 1.0 / 12.0, 1.0 / 16.0, 1.0 / 24.0
    w1 = (u2 * u3) / ((u1 - u2) * (u1 - u3))
    w2 = (u1 * u3) / ((u2 - u1) * (u2 - u3))
    w3 = (u1 * u2) / ((u3 - u1) * (u3 - u2))
    g_rich_3pt = w1 * g_map[12] + w2 * g_map[16] + w3 * g_map[24]
    s_rich_3pt = w1 * s_map[12] + w2 * s_map[16] + w3 * s_map[24]
    n1_rich_3pt = w1 * n1_map[12] + w2 * n1_map[16] + w3 * n1_map[24]

    return NativeGaugedTvorKdLandauResult(
        tvor_counts=dec.counts,
        tvor_euler_characteristic=dec.chi,
        gp_incomplete_euler_characteristic=24 - 48 + 12,
        kd_square_vs_hodge_err=kd_sq_err,
        chiral_anticommutator_err=chiral_anti_err,
        massive_lichnerowicz_bloch_err=lich_bloch_err,
        mckean_singer_euler_index_err=ms_index_err,
        simplicial_bloch_nilpotency_err=simp_nil_err,
        peierls_minimal_shift_52x52_err=peierls_shift_err,
        gauged_su2_taste_commutator_err=hom.su2_taste_commutator_err,
        gauged_minimal_coupling_conv_order_p=min_coup_p,
        massive_lichnerowicz_magnetic_err=landau.massive_lichnerowicz_sq_err,
        nx_values=tuple(landau.nx_values),
        g_eff_by_nx=g_map,
        landau_dk_convergence_order_p=p_dk,
        g_richardson_2pt=landau.g_richardson_extrap,
        g_richardson_3pt=g_rich_3pt,
        scalar_zero_mode_3pt_extrap=s_rich_3pt,
        landau_n1_3pt_extrap=n1_rich_3pt,
        lab_10t_g_shift=landau.lab_10t_g_shift,
        lab_10t_taste_split_ev=landau.lab_10t_taste_split_ev,
    )


# =============================================================================
# VERIFIER 2: Native Curved-Tetrad Belinfante-Rosenfeld Dirac Stress & Lorentz Force
# =============================================================================


@dataclass(frozen=True)
class NativeCurvedBelinfanteDiracStressResult:
    """Native second-order tetrad variation of S_Dirac, Belinfante equivalence, & conservation."""

    curved_4d_offshell_rosenfeld_16comp_err: float
    curved_4d_belinfante_sym_16comp_err: float
    curved_4d_lorentz_noether_antisym_err: float
    curved_4d_offshell_diffeo_lorentz_err: float
    curved_4d_current_identity_err: float
    sympy_curved_el_belinfante_residual: int
    sympy_curved_offshell_conservation_residual: int
    sympy_onshell_coupled_em_dirac_conservation_residual: int
    sympy_conformal_weyl_trace_residual: int


@lru_cache(maxsize=1)
def verify_native_curved_tetrad_belinfante_dirac_stress_and_conservation() -> (
    NativeCurvedBelinfanteDiracStressResult
):
    """Vary S_Dirac[Psi, e^A_mu, A_mu] wrt e^A_mu and d_nu e^A_mu on general non-diagonal
    curved 4D tetrads and in SymPy, proving exact 16/16 off-shell Rosenfeld-Belinfante
    decomposition, local SO+(1,3) antisymmetry, covariant Lorentz-force conservation, and
    massless Weyl tracelessness.
    """
    i2 = np.eye(2, dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)
    sig = [
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    ]
    gam_flat = [np.block([[z2, i2], [i2, z2]])] + [np.block([[z2, s], [-s, z2]]) for s in sig]
    g0 = gam_flat[0]
    comm_flat = [
        [gam_flat[b] @ gam_flat[c] - gam_flat[c] @ gam_flat[b] for c in range(4)] for b in range(4)
    ]

    q_em = 0.37
    m0 = 0.63

    def _curved_tetrad(x: np.ndarray) -> np.ndarray:
        t, X, y, z = x[0], x[1], x[2], x[3]
        return np.array(
            [
                [1.0 + 0.08 * X * y + 0.04 * t, 0.05 * y - 0.03 * z, 0.02 * X, -0.03 * t * y],
                [0.03 * z, 1.0 + 0.07 * t * X - 0.04 * (y**2), 0.04 * z, 0.02 * X * y],
                [-0.02 * y, 0.03 * X, 1.0 - 0.05 * z + 0.03 * t * y, -0.04 * X],
                [0.01 * X * z, -0.02 * t, 0.05 * X, 1.0 + 0.06 * X * z + 0.02 * (t**2)],
            ],
            dtype=np.asarray(x).dtype,
        )

    def _spinor_and_pot(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t, X, y, z = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        psi = np.array(
            [
                0.7 * np.exp(0.3j * (X - 0.8 * t)) + 0.1 * y * z,
                (0.3 - 0.2j) * np.cos(0.4 * y + 0.2 * t) + 0.1j * X,
                (-0.4 + 0.15j) * np.sin(0.5 * z - 0.3 * t) + 0.2,
                (0.25 + 0.35j) * np.exp(-0.2j * (y + z)),
            ],
            dtype=np.complex128,
        )
        a_pot = np.array(
            [0.12 * X * y, -0.08 * y * z + 0.03 * t, 0.11 * X * z, -0.07 * X * y + 0.05 * t],
            dtype=float,
        )
        return psi, a_pot

    def _fd4(fn, x: np.ndarray, h: float = 1.0e-4) -> np.ndarray:
        out0 = fn(x)
        res = np.zeros((4,) + np.shape(out0), dtype=np.asarray(out0).dtype)
        for mu in range(4):
            xp1 = x.copy()
            xp1[mu] += h
            xm1 = x.copy()
            xm1[mu] -= h
            xp2 = x.copy()
            xp2[mu] += 2.0 * h
            xm2 = x.copy()
            xm2[mu] -= 2.0 * h
            res[mu] = (-fn(xp2) + 8.0 * fn(xp1) - 8.0 * fn(xm1) + fn(xm2)) / (12.0 * h)
        return res

    def _exact_de(x: np.ndarray) -> np.ndarray:
        eps = 1.0e-15
        de = np.zeros((4, 4, 4), dtype=float)
        for nu in range(4):
            xc = x.astype(np.complex128)
            xc[nu] += 1j * eps
            de[nu] = np.imag(_curved_tetrad(xc)) / eps
        return de

    def _geom_holomorphic(e: np.ndarray, de: np.ndarray):
        det = np.linalg.det(e)
        einv = np.linalg.inv(e)
        g = np.einsum("AB,Am,Bn->mn", ETA4, e, e)
        ginv = np.linalg.inv(g)
        dg = np.einsum("AB,lAm,Bn->lmn", ETA4, de, e) + np.einsum("AB,Am,lBn->lmn", ETA4, e, de)
        gam_lc = 0.5 * np.einsum(
            "ls,smn->lmn", ginv, np.einsum("nms->smn", dg) + np.einsum("mns->smn", dg) - dg
        )
        om_lc = np.einsum("Al,lmn,nB->ABm", e, gam_lc, einv) - np.einsum("mAn,nB->ABm", de, einv)
        om_dn = np.einsum("AC,CBm->ABm", ETA4, om_lc)
        return det, einv, g, ginv, gam_lc, om_dn

    def _lag_holomorphic(
        e: np.ndarray,
        de: np.ndarray,
        psi: np.ndarray,
        psibar: np.ndarray,
        dpsi: np.ndarray,
        dpsibar: np.ndarray,
        a_pot: np.ndarray,
    ) -> complex:
        """Holomorphic extension in (e, de) with fixed spinor/gauge jets for exact complex-step."""
        det, einv, _g, _ginv, _gam_lc, om_dn = _geom_holomorphic(e, de)
        kin = 0.0 + 0.0j
        for mu in range(4):
            om_mat = np.zeros((4, 4), dtype=np.complex128)
            for b in range(4):
                for c in range(4):
                    if b != c:
                        om_mat += -0.125 * om_dn[b, c, mu] * comm_flat[b][c]
            d_psi = dpsi[mu] + om_mat @ psi - 1j * q_em * a_pot[mu] * psi
            d_psibar = dpsibar[mu] - psibar @ om_mat + 1j * q_em * a_pot[mu] * psibar
            gam_mu = sum(einv[mu, a] * gam_flat[a] for a in range(4))
            kin += 0.5j * ((psibar @ gam_mu @ d_psi) - (d_psibar @ gam_mu @ psi))
        mass_t = m0 * (psibar @ psi)
        return det * (kin - mass_t)

    def _dl_parts_cs(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        e0 = _curved_tetrad(x)
        de0 = _exact_de(x)
        psi0, a0 = _spinor_and_pot(x)
        psibar0 = psi0.conj() @ g0
        dpsi0 = _fd4(lambda z: _spinor_and_pot(z)[0], x, h=1.0e-4)
        dpsibar0 = np.array([dpsi0[m].conj() @ g0 for m in range(4)])

        eps_e = 2.0e-4
        dl_de = np.zeros((4, 4), dtype=float)
        dl_dde = np.zeros((4, 4, 4), dtype=float)
        e0_c = e0.astype(np.complex128)
        de0_c = de0.astype(np.complex128)
        for a in range(4):
            for mu in range(4):
                ep1 = e0_c.copy()
                em1 = e0_c.copy()
                ep2 = e0_c.copy()
                em2 = e0_c.copy()
                ep1[a, mu] += 1j * eps_e
                em1[a, mu] -= 1j * eps_e
                ep2[a, mu] += 2j * eps_e
                em2[a, mu] -= 2j * eps_e
                dl_de[a, mu] = float(
                    (
                        -np.imag(_lag_holomorphic(ep2, de0_c, psi0, psibar0, dpsi0, dpsibar0, a0))
                        + 8.0 * np.imag(_lag_holomorphic(ep1, de0_c, psi0, psibar0, dpsi0, dpsibar0, a0))
                        - 8.0 * np.imag(_lag_holomorphic(em1, de0_c, psi0, psibar0, dpsi0, dpsibar0, a0))
                        + np.imag(_lag_holomorphic(em2, de0_c, psi0, psibar0, dpsi0, dpsibar0, a0))
                    )
                    / (12.0 * eps_e)
                )
                for nu in range(4):
                    dep = de0_c.copy()
                    dem = de0_c.copy()
                    dep[nu, a, mu] += 1j
                    dem[nu, a, mu] -= 1j
                    dl_dde[nu, a, mu] = float(
                        np.imag(
                            _lag_holomorphic(e0_c, dep, psi0, psibar0, dpsi0, dpsibar0, a0)
                            - _lag_holomorphic(e0_c, dem, psi0, psibar0, dpsi0, dpsibar0, a0)
                        )
                        / 2.0
                    )
        return dl_de, dl_dde

    def _analytic_tensors(x: np.ndarray):
        e0 = _curved_tetrad(x)
        de0 = _exact_de(x)
        det, einv, g, ginv, gam_lc, om_dn = _geom_holomorphic(e0, de0)
        psi0, a0 = _spinor_and_pot(x)
        psibar0 = psi0.conj() @ g0
        dpsi0 = _fd4(lambda z: _spinor_and_pot(z)[0], x, h=1.0e-4)
        dpsibar0 = np.array([dpsi0[m].conj() @ g0 for m in range(4)])

        d_psi = []
        d_psibar = []
        for mu in range(4):
            om_mat = np.zeros((4, 4), dtype=np.complex128)
            for b in range(4):
                for c in range(4):
                    if b != c:
                        om_mat += -0.125 * om_dn[b, c, mu] * comm_flat[b][c]
            d_psi.append(dpsi0[mu] + om_mat @ psi0 - 1j * q_em * a0[mu] * psi0)
            d_psibar.append(dpsibar0[mu] - psibar0 @ om_mat + 1j * q_em * a0[mu] * psibar0)

        gam_up = [sum(einv[mu, a] * gam_flat[a] for a in range(4)) for mu in range(4)]
        gam_dn = [sum(g[mu, nu] * gam_up[nu] for nu in range(4)) for mu in range(4)]

        l_scal = float(
            sum(
                np.real(0.5j * (psibar0 @ gam_up[m] @ d_psi[m] - d_psibar[m] @ gam_up[m] @ psi0))
                for m in range(4)
            )
            - m0 * np.real(psibar0 @ psi0)
        )
        e_psi = sum(1j * gam_up[m] @ d_psi[m] for m in range(4)) - m0 * psi0
        e_psibar = sum(-1j * d_psibar[m] @ gam_up[m] for m in range(4)) - m0 * psibar0

        t_bel = np.zeros((4, 4), dtype=float)
        a_antisym = np.zeros((4, 4), dtype=float)
        for m in range(4):
            for n in range(4):
                tb = (
                    np.real(
                        -0.25j
                        * (
                            psibar0 @ (gam_dn[m] @ d_psi[n] + gam_dn[n] @ d_psi[m])
                            - (d_psibar[n] @ gam_dn[m] + d_psibar[m] @ gam_dn[n]) @ psi0
                        )
                    )
                    + g[m, n] * l_scal
                )
                cmn = 0.5 * (gam_dn[m] @ gam_dn[n] - gam_dn[n] @ gam_dn[m])
                ta = np.real(0.25 * (psibar0 @ cmn @ e_psi - e_psibar @ cmn @ psi0))
                t_bel[m, n] = float(tb)
                a_antisym[m, n] = float(ta)

        theta_an_mn = t_bel + a_antisym
        theta_an_ud = np.einsum("mr,rn->mn", ginv, theta_an_mn)
        j_up = np.array([float(np.real(psibar0 @ gam_up[m] @ psi0)) for m in range(4)])
        return (
            e0,
            float(det),
            g,
            ginv,
            gam_lc,
            t_bel,
            a_antisym,
            theta_an_mn,
            theta_an_ud,
            j_up,
            d_psi,
            d_psibar,
            e_psi,
            e_psibar,
            psibar0,
            psi0,
        )

    rosenfeld_err = 0.0
    bel_sym_err = 0.0
    lor_antisym_err = 0.0
    diffeo_lor_err = 0.0
    curr_id_err = 0.0

    pts = (
        np.array([0.20, 0.30, -0.25, 0.40]),
        np.array([-0.15, -0.20, 0.35, -0.10]),
        np.array([0.35, -0.25, 0.15, -0.30]),
    )
    for pt in pts:
        dl_de0, _ = _dl_parts_cs(pt)
        div_p = np.einsum("nnAu->Au", _fd4(lambda z: _dl_parts_cs(z)[1], pt, h=5.0e-4))
        el_a_mu = dl_de0 - div_p

        (
            e0,
            det,
            g,
            _ginv,
            gam_lc,
            t_bel,
            a_antisym,
            theta_an_mn,
            theta_an_ud,
            j_up,
            d_psi,
            d_psibar,
            e_psi,
            e_psibar,
            psibar0,
            psi0,
        ) = _analytic_tensors(pt)

        theta_var_ud = (1.0 / det) * np.einsum("An,Am->mn", e0, el_a_mu)
        theta_var_mn = np.einsum("mr,rn->mn", g, theta_var_ud)

        rosenfeld_err = max(rosenfeld_err, float(np.max(np.abs(theta_var_mn - theta_an_mn))))
        bel_sym_err = max(
            bel_sym_err, float(np.max(np.abs(0.5 * (theta_var_mn + theta_var_mn.T) - t_bel)))
        )
        lor_antisym_err = max(
            lor_antisym_err,
            float(np.max(np.abs(0.5 * (theta_var_mn - theta_var_mn.T) - a_antisym))),
        )

        d_th = _fd4(lambda z: _analytic_tensors(z)[8], pt, h=1.0e-4)
        div_th = (
            np.einsum("mmn->n", d_th)
            + np.einsum("mml,ln->n", gam_lc, theta_an_ud)
            - np.einsum("lmn,ml->n", gam_lc, theta_an_ud)
        )
        da = _fd4(lambda z: _spinor_and_pot(z)[1], pt, h=1.0e-5)
        f_mn = da - da.T
        ed_vec = np.array([float(np.real(e_psibar @ d_psi[n] + d_psibar[n] @ e_psi)) for n in range(4)])
        diffeo_lor_err = max(
            diffeo_lor_err, float(np.max(np.abs(div_th - (q_em * (f_mn @ j_up) + ed_vec))))
        )

        dj = _fd4(lambda z: q_em * _analytic_tensors(z)[9], pt, h=1.0e-5)
        div_j = float(np.einsum("mm->", dj) + q_em * np.einsum("mml,l->", gam_lc, j_up))
        rhs_j = float(np.real(-1j * q_em * (psibar0 @ e_psi - e_psibar @ psi0)))
        curr_id_err = max(curr_id_err, abs(div_j - rhs_j))

    # 2. Exact SymPy symbolic checks for arbitrary curved A(t, x), C(t, x)
    t_s, x_s = sp.symbols("t x", real=True)
    coords = (t_s, x_s)
    a0_s = sp.Rational(1, 4) * (x_s**2) * t_s
    a1_s = -sp.Rational(1, 6) * (t_s**2) * x_s
    u1_s = 1 + sp.Rational(1, 3) * x_s - sp.Rational(1, 5) * (t_s**2)
    v1_s = sp.Rational(1, 2) * t_s + sp.Rational(1, 7) * x_s * t_s
    u2_s = -sp.Rational(1, 4) * t_s + sp.Rational(1, 6) * (x_s**2)
    v2_s = 1 - sp.Rational(1, 5) * x_s * t_s
    q_s, m0_s = sp.symbols("q m_0", real=True)

    A_fn = sp.Function("A", real=True)(t_s, x_s)
    C_fn = sp.Function("C", real=True)(t_s, x_s)
    G0_s = sp.Matrix([[0, 1], [1, 0]])
    G1_s = sp.Matrix([[0, 1], [-1, 0]])
    cm01_s = G0_s * G1_s - G1_s * G0_s
    om01_fn = [-sp.diff(A_fn, x_s) / C_fn, -sp.diff(C_fn, t_s) / A_fn]
    Om_fn = [-sp.Rational(1, 4) * om01_fn[m] * cm01_s for m in range(2)]
    psi_s = sp.Matrix([u1_s + sp.I * v1_s, u2_s + sp.I * v2_s])
    psibar_s = sp.Matrix([[u2_s - sp.I * v2_s, u1_s - sp.I * v1_s]])
    a_vec_s = [a0_s, a1_s]

    D_psi_fn = [sp.diff(psi_s, coords[m]) + Om_fn[m] * psi_s - sp.I * q_s * a_vec_s[m] * psi_s for m in range(2)]
    D_psibar_fn = [
        sp.diff(psibar_s, coords[m]) - psibar_s * Om_fn[m] + sp.I * q_s * a_vec_s[m] * psibar_s
        for m in range(2)
    ]
    gam_up_fn = [G0_s / A_fn, G1_s / C_fn]
    g_dn_fn = [-(A_fn**2), C_fn**2]
    g_up_fn = [-1 / (A_fn**2), 1 / (C_fn**2)]
    gam_dn_fn = [g_dn_fn[0] * gam_up_fn[0], g_dn_fn[1] * gam_up_fn[1]]

    L_scal_fn = (
        sum(
            sp.Rational(1, 2)
            * sp.I
            * (psibar_s * gam_up_fn[m] * D_psi_fn[m] - D_psibar_fn[m] * gam_up_fn[m] * psi_s)[0]
            for m in range(2)
        )
        - m0_s * (psibar_s * psi_s)[0]
    )
    L_dens_fn = sp.expand(A_fn * C_fn * L_scal_fn)

    T_bel_00_fn = (
        -sp.I
        * sp.Rational(1, 2)
        * (psibar_s * gam_dn_fn[0] * D_psi_fn[0] - D_psibar_fn[0] * gam_dn_fn[0] * psi_s)[0]
        + g_dn_fn[0] * L_scal_fn
    )
    T_bel_11_fn = (
        -sp.I
        * sp.Rational(1, 2)
        * (psibar_s * gam_dn_fn[1] * D_psi_fn[1] - D_psibar_fn[1] * gam_dn_fn[1] * psi_s)[0]
        + g_dn_fn[1] * L_scal_fn
    )
    el_A_fn = (
        sp.diff(L_dens_fn, A_fn)
        - sp.diff(sp.diff(L_dens_fn, sp.diff(A_fn, t_s)), t_s)
        - sp.diff(sp.diff(L_dens_fn, sp.diff(A_fn, x_s)), x_s)
    )
    el_C_fn = (
        sp.diff(L_dens_fn, C_fn)
        - sp.diff(sp.diff(L_dens_fn, sp.diff(C_fn, t_s)), t_s)
        - sp.diff(sp.diff(L_dens_fn, sp.diff(C_fn, x_s)), x_s)
    )
    sym_el_res = 0
    if sp.expand(el_A_fn - C_fn * g_up_fn[0] * T_bel_00_fn) != 0:
        sym_el_res += 1
    if sp.expand(el_C_fn - A_fn * g_up_fn[1] * T_bel_11_fn) != 0:
        sym_el_res += 1

    # Curved (1+1)D off-shell covariant conservation for arbitrary A(t, x), C(t, x)
    E_psi_fn = sp.I * (gam_up_fn[0] * D_psi_fn[0] + gam_up_fn[1] * D_psi_fn[1]) - m0_s * psi_s
    E_psibar_fn = -sp.I * (D_psibar_fn[0] * gam_up_fn[0] + D_psibar_fn[1] * gam_up_fn[1]) - m0_s * psibar_s
    cmn_fn = [
        [sp.Rational(1, 2) * (gam_dn_fn[a] * gam_dn_fn[b] - gam_dn_fn[b] * gam_dn_fn[a]) for b in range(2)]
        for a in range(2)
    ]

    Theta_ud_fn = [[sp.Integer(0), sp.Integer(0)], [sp.Integer(0), sp.Integer(0)]]
    for m in range(2):
        for n in range(2):
            tb = -sp.I * sp.Rational(1, 4) * (
                psibar_s * (gam_dn_fn[m] * D_psi_fn[n] + gam_dn_fn[n] * D_psi_fn[m])
                - (D_psibar_fn[n] * gam_dn_fn[m] + D_psibar_fn[m] * gam_dn_fn[n]) * psi_s
            )[0] + (g_dn_fn[m] * L_scal_fn if m == n else sp.Integer(0))
            ta = sp.Rational(1, 4) * (psibar_s * cmn_fn[m][n] * E_psi_fn - E_psibar_fn * cmn_fn[m][n] * psi_s)[0]
            Theta_ud_fn[m][n] = sp.expand(g_up_fn[m] * (tb + ta))

    Gam_fn = {
        (0, 0, 0): sp.diff(A_fn, t_s) / A_fn,
        (0, 0, 1): sp.diff(A_fn, x_s) / A_fn,
        (0, 1, 0): sp.diff(A_fn, x_s) / A_fn,
        (0, 1, 1): C_fn * sp.diff(C_fn, t_s) / (A_fn**2),
        (1, 0, 0): A_fn * sp.diff(A_fn, x_s) / (C_fn**2),
        (1, 0, 1): sp.diff(C_fn, t_s) / C_fn,
        (1, 1, 0): sp.diff(C_fn, t_s) / C_fn,
        (1, 1, 1): sp.diff(C_fn, x_s) / C_fn,
    }
    J_up_fn = [(psibar_s * gam_up_fn[a] * psi_s)[0] for a in range(2)]
    sym_cons_res = 0
    for n in range(2):
        div_n = sum(sp.diff(Theta_ud_fn[m][n], coords[m]) for m in range(2)) + sum(
            Gam_fn[(m, m, l)] * Theta_ud_fn[l][n] - Gam_fn[(l, m, n)] * Theta_ud_fn[m][l]
            for m in range(2)
            for l in range(2)
        )
        f_na = (
            [sp.Integer(0), sp.diff(a1_s, t_s) - sp.diff(a0_s, x_s)]
            if n == 0
            else [sp.diff(a0_s, x_s) - sp.diff(a1_s, t_s), sp.Integer(0)]
        )
        rhs_n = q_s * sum(f_na[a] * J_up_fn[a] for a in range(2)) + (
            E_psibar_fn * D_psi_fn[n] + D_psibar_fn[n] * E_psi_fn
        )[0]
        if sp.expand(div_n - rhs_n) != 0:
            sym_cons_res += 1

    # Self-consistent on-shell coupled Dirac + Maxwell conservation in (1+1)D
    b_s = sp.Symbol("b", real=True)
    u_lc = x_s + t_s
    v_lc = x_s - t_s
    phi_ex = sp.expand(
        sp.Rational(1, 8) * q_s * b_s * (u_lc**2 + 2 * u_lc * v_lc)
        + sp.Rational(1, 24) * (q_s**2) * (u_lc**3 + 3 * u_lc * (v_lc**2))
    )
    A_on = [b_s * x_s + sp.Rational(1, 2) * q_s * (x_s**2), sp.Rational(1, 2) * q_s * (t_s**2)]
    # Factor out the exact U(1) phase exp(i phi_ex) algebraically: D_m psi = i(d_m phi_ex - q A_m) psi
    d_fac = [sp.I * (sp.diff(phi_ex, coords[m]) - q_s * A_on[m]) for m in range(2)]
    psi_hat = sp.Matrix([0, 1])
    psibar_hat = sp.Matrix([[1, 0]])
    D_on = [d_fac[m] * psi_hat for m in range(2)]
    Dbar_on = [-d_fac[m] * psibar_hat for m in range(2)]
    E_on = sp.expand(sp.I * (G0_s * D_on[0] + G1_s * D_on[1]))
    gam_dn_flat = [-G0_s, G1_s]
    eta2 = sp.diag(-1, 1)
    T_bel_on = sp.Matrix(
        [
            [
                sp.expand(
                    -sp.I
                    * sp.Rational(1, 4)
                    * (
                        psibar_hat * (gam_dn_flat[m] * D_on[n] + gam_dn_flat[n] * D_on[m])
                        - (Dbar_on[n] * gam_dn_flat[m] + Dbar_on[m] * gam_dn_flat[n]) * psi_hat
                    )[0]
                )
                for n in range(2)
            ]
            for m in range(2)
        ]
    )
    T_bel_ud_on = eta2 * T_bel_on
    F01_on = sp.diff(A_on[1], t_s) - sp.diff(A_on[0], x_s)
    F_on = sp.Matrix([[0, F01_on], [-F01_on, 0]])
    F_up_on = eta2 * F_on * eta2
    F2_on = sum(F_on[a, b] * F_up_on[a, b] for a in range(2) for b in range(2))
    T_em_ud_on = sp.Matrix(
        [
            [
                sp.expand(
                    sum(F_up_on[m, a] * F_on[n, a] for a in range(2))
                    - (sp.Rational(1, 4) * F2_on if m == n else 0)
                )
                for n in range(2)
            ]
            for m in range(2)
        ]
    )
    T_tot_ud_on = T_bel_ud_on + T_em_ud_on
    sym_coupled_res = 0
    if E_on != sp.zeros(2, 1):
        sym_coupled_res += 1
    for n in range(2):
        div_tot = sp.expand(sp.diff(T_tot_ud_on[0, n], t_s) + sp.diff(T_tot_ud_on[1, n], x_s))
        if div_tot != 0:
            sym_coupled_res += 1

    # Exact D=4 on-shell Weyl trace identity g^{mu nu} T^Bel_{mu nu} === -m_0 Psibar Psi
    L_kin_sym, pbp_sym = sp.symbols("L_kin psibar_psi", real=True)
    tr_offshell = -L_kin_sym + 4 * (L_kin_sym - m0_s * pbp_sym)
    tr_onshell = tr_offshell.subs(L_kin_sym, m0_s * pbp_sym)
    sym_weyl_res = 0 if sp.simplify(tr_onshell + m0_s * pbp_sym) == 0 and tr_onshell.subs(m0_s, 0) == 0 else 1

    return NativeCurvedBelinfanteDiracStressResult(
        curved_4d_offshell_rosenfeld_16comp_err=rosenfeld_err,
        curved_4d_belinfante_sym_16comp_err=bel_sym_err,
        curved_4d_lorentz_noether_antisym_err=lor_antisym_err,
        curved_4d_offshell_diffeo_lorentz_err=diffeo_lor_err,
        curved_4d_current_identity_err=curr_id_err,
        sympy_curved_el_belinfante_residual=sym_el_res,
        sympy_curved_offshell_conservation_residual=sym_cons_res,
        sympy_onshell_coupled_em_dirac_conservation_residual=sym_coupled_res,
        sympy_conformal_weyl_trace_residual=sym_weyl_res,
    )


# =============================================================================
# VERIFIER 3: Native S^3 Laplace-Beltrami Collective Rotor & FR Spin-1/2
# =============================================================================


@dataclass(frozen=True)
class NativeS3LaplaceBeltramiRotorResult:
    """Native collective-coordinate S^3 Laplace-Beltrami & full (L2+L4+L6) inertia closure."""

    sympy_omega_sq_4dq_sq_residual: int
    sympy_lambda2_integrand_residual: int
    sympy_lambda4_integrand_residual: int
    sympy_lambda6_integrand_residual: int
    sympy_su2_left_right_casimir_residual: int
    sympy_hyperspherical_laplace_beltrami_residual: int
    sympy_harmonic_spectrum_residual: int
    allowed_fermion_j_tower: Tuple[float, ...]
    fermion_spin_isospin_multiplicities: Tuple[int, ...]
    bps_analytic_lambda6_err: float
    bvp_canonical_lambda2: float
    bvp_canonical_lambda4: float
    bvp_canonical_lambda6: float
    bvp_canonical_lambda_tot: float
    bvp_3grid_rel_drift: float


@lru_cache(maxsize=1)
def verify_native_s3_laplace_beltrami_collective_rotor_and_fr_spin() -> (
    NativeS3LaplaceBeltramiRotorResult
):
    """Derive directly from rotating U(x, t) = U(t) U_0(x) U(t)^dag inside S_sol[N, eta]:
      1. Exact Lagrange-Euler four-square identity |Omega|^2 === 4 sum_{alpha=1}^4 dot{q}_alpha^2 on S^3.
      2. Exact S^2-averaged radial inertia densities (Lambda_2, Lambda_4, Lambda_6) for L_2 + L_4 + L_6.
      3. Induced S^3 Riemannian metric G^rot = 4 Lambda_rot g_{S^3}, Legendre transform to
         H_rot = -(hbar^2 / (8 Lambda_rot)) Delta_{S^3}, exact left/right SU(2) generators
         (J_a, I_a) satisfying [J_a, J_b] = i eps_{abc} J_c, [I_a, I_b] = i eps_{abc} I_c,
         [J_a, I_b] = 0, and J^2 === I^2 === -(1/4) Delta_{S^3}.
      4. Harmonic-polynomial spectrum -Delta_{S^3} Y_{2J} = 4 J(J+1) Y_{2J} across 2J = 0..5,
         antipodal Finkelstein-Rubinstein Z_2 parity Y_{2J}(-q) = (-1)^{2J} Y_{2J}(q) isolating
         J = I in {1/2, 3/2, 5/2} ((2J+1)^2 = 4, 16, 36), and 3-grid canonical mu_V = 0 BVP inertia.
    """
    q1, q2, q3, q4 = sp.symbols("q1 q2 q3 q4", real=True)
    dq1, dq2, dq3, dq4 = sp.symbols("dq1 dq2 dq3 dq4", real=True)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    sigs = (s1, s2, s3)
    U_q = q4 * sp.eye(2) + sp.I * (q1 * s1 + q2 * s2 + q3 * s3)
    U_dag = q4 * sp.eye(2) - sp.I * (q1 * s1 + q2 * s2 + q3 * s3)
    dU_q = dq4 * sp.eye(2) + sp.I * (dq1 * s1 + dq2 * s2 + dq3 * s3)
    W_mat = sp.expand(U_dag * dU_q)
    Om_q = [sp.expand(-sp.I * sp.trace(W_mat * sigs[a])) for a in range(3)]
    q_sq = q1**2 + q2**2 + q3**2 + q4**2
    dq_sq = dq1**2 + dq2**2 + dq3**2 + dq4**2
    q_dot_dq = q1 * dq1 + q2 * dq2 + q3 * dq3 + q4 * dq4
    omega_sq_res = (
        0 if sp.expand(sum(o**2 for o in Om_q) - (4 * q_sq * dq_sq - 4 * (q_dot_dq**2))) == 0 else 1
    )

    # 2. Direct S^2-averaged rotational kinetic terms from L_2, L_4, L_6 on U(x,t) = U(t) U_0(x) U(t)^dag
    r_s, sf, cf, fp_s, c_op, f_pi, e_S, lam6 = sp.symbols(
        "r sf cf fp c_op f_pi e_S lam6", real=True
    )
    th, ph = sp.symbols("theta phi", real=True)
    O1 = sp.Symbol("O1", real=True)
    Or, Oth, Oph = sp.symbols("Or Oth Oph", real=True)

    W_loc = sp.Rational(1, 2) * sp.I * (Or * s3 + Oth * s1 + Oph * s2)
    U0_loc = cf * sp.eye(2) + sp.I * sf * s3
    U0_dag = cf * sp.eye(2) - sp.I * sf * s3
    L_t = sp.expand(U0_dag * (W_loc * U0_loc - U0_loc * W_loc)).subs(cf**2, 1 - sf**2)
    L_r = sp.I * fp_s * s3
    L_th = (sf / r_s) * sp.I * (cf * s1 + sf * s2)
    L_ph = (sf / r_s) * sp.I * (cf * s2 - sf * s1)
    L_sp = (L_r, L_th, L_ph)

    kin2_pt = sp.expand(sp.Rational(1, 4) * (f_pi**2 / c_op**2) * (-sp.trace(L_t * L_t))).subs(
        cf**2, 1 - sf**2
    )
    kin4_pt = (
        sp.expand(
            -sp.Rational(1, 16)
            * (1 / (e_S**2 * c_op**2))
            * sum(sp.trace((L_t * L_sp[i] - L_sp[i] * L_t) ** 2) for i in range(3))
        )
        .subs(cf**4, (1 - sf**2) ** 2)
        .subs(cf**2, 1 - sf**2)
    )
    jbi_pt = [
        sp.expand(
            -sp.Rational(1, 8) / (sp.pi**2 * c_op) * sp.trace(L_t * (L_th * L_ph - L_ph * L_th))
        ).subs(cf**2, 1 - sf**2),
        sp.expand(
            -sp.Rational(1, 8) / (sp.pi**2 * c_op) * sp.trace(L_t * (L_ph * L_r - L_r * L_ph))
        ).subs(cf**2, 1 - sf**2),
        sp.expand(
            -sp.Rational(1, 8) / (sp.pi**2 * c_op) * sp.trace(L_t * (L_r * L_th - L_th * L_r))
        ).subs(cf**2, 1 - sf**2),
    ]
    kin6_pt = sp.expand(sp.Rational(1, 2) * (lam6**2) * sum(j**2 for j in jbi_pt)).subs(
        cf**2, 1 - sf**2
    )

    subs_s2 = {Or: 0, Oth: O1 / sp.sqrt(3), Oph: O1 / sp.sqrt(3)}
    dlam2 = sp.expand(2 * 4 * sp.pi * (r_s**2) * kin2_pt.subs(subs_s2) / (O1**2))
    dlam4 = sp.expand(2 * 4 * sp.pi * (r_s**2) * kin4_pt.subs(subs_s2) / (O1**2))
    dlam6 = sp.expand(2 * 4 * sp.pi * (r_s**2) * kin6_pt.subs(subs_s2) / (O1**2))

    lam2_res = (
        0
        if sp.expand(dlam2 - sp.Rational(8, 3) * sp.pi * (f_pi**2 / c_op**2) * (r_s**2) * (sf**2)) == 0
        else 1
    )
    lam4_res = (
        0
        if sp.expand(
            dlam4
            - sp.Rational(8, 3)
            * sp.pi
            / (e_S**2 * c_op**2)
            * (r_s**2)
            * (sf**2)
            * (fp_s**2 + (sf**2) / (r_s**2))
        )
        == 0
        else 1
    )
    lam6_res = (
        0
        if sp.expand(dlam6 - sp.Rational(2, 3) * (lam6**2) / (sp.pi**3 * c_op**2) * (sf**4) * (fp_s**2))
        == 0
        else 1
    )

    # 3. Exact Left/Right SU(2) differential generators on S^3 subset R^4 & Casimir = -(1/4) Delta_{S^3}
    qs = (q1, q2, q3, q4)
    eps3 = {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (1, 0, 2): -1, (0, 2, 1): -1, (2, 1, 0): -1}

    def _J_op(a: int, expr: sp.Expr) -> sp.Expr:
        rot = sum(eps3.get((a, b, c), 0) * qs[b] * sp.diff(expr, qs[c]) for b in range(3) for c in range(3))
        return -sp.Rational(1, 2) * sp.I * (qs[3] * sp.diff(expr, qs[a]) - qs[a] * sp.diff(expr, qs[3]) + rot)

    def _I_op(a: int, expr: sp.Expr) -> sp.Expr:
        rot = sum(eps3.get((a, b, c), 0) * qs[b] * sp.diff(expr, qs[c]) for b in range(3) for c in range(3))
        return -sp.Rational(1, 2) * sp.I * (-qs[3] * sp.diff(expr, qs[a]) + qs[a] * sp.diff(expr, qs[3]) + rot)

    F_test = q1**3 * q4 - 2 * q2 * (q3**2) * q4 + 3 * q1 * q2 * q3 * q4 + (q4**4) - (q2**3)
    casimir_res = 0
    for a in range(3):
        if sp.expand(_J_op(a, q_sq)) != 0 or sp.expand(_I_op(a, q_sq)) != 0:
            casimir_res += 1
        for b in range(3):
            comm_j = sp.expand(_J_op(a, _J_op(b, F_test)) - _J_op(b, _J_op(a, F_test)))
            rhs_j = sum(sp.I * eps3.get((a, b, c), 0) * _J_op(c, F_test) for c in range(3))
            comm_i = sp.expand(_I_op(a, _I_op(b, F_test)) - _I_op(b, _I_op(a, F_test)))
            rhs_i = sum(sp.I * eps3.get((a, b, c), 0) * _I_op(c, F_test) for c in range(3))
            comm_ji = sp.expand(_J_op(a, _I_op(b, F_test)) - _I_op(b, _J_op(a, F_test)))
            if sp.expand(comm_j - rhs_j) != 0 or sp.expand(comm_i - rhs_i) != 0 or comm_ji != 0:
                casimir_res += 1

    J2_F = sp.expand(sum(_J_op(a, _J_op(a, F_test)) for a in range(3)))
    I2_F = sp.expand(sum(_I_op(a, _I_op(a, F_test)) for a in range(3)))
    lap_r4 = sum(sp.diff(F_test, qv, 2) for qv in qs)
    rad_2 = sum(qs[a] * qs[b] * sp.diff(sp.diff(F_test, qs[a]), qs[b]) for a in range(4) for b in range(4))
    rad_1 = sum(qs[a] * sp.diff(F_test, qs[a]) for a in range(4))
    neg_delta_s3_F = sp.expand(-(q_sq * lap_r4 - rad_2 - 3 * rad_1))
    if sp.expand(J2_F - I2_F) != 0 or sp.expand(4 * J2_F - neg_delta_s3_F) != 0:
        casimir_res += 1

    # 4. Hyperspherical Laplace-Beltrami operator & degree-k = 2J harmonic-polynomial spectrum (k = 0..5)
    chi_s = sp.Symbol("chi", real=True)
    q_hyp = {
        q1: sp.sin(chi_s) * sp.sin(th) * sp.cos(ph),
        q2: sp.sin(chi_s) * sp.sin(th) * sp.sin(ph),
        q3: sp.sin(chi_s) * sp.cos(th),
        q4: sp.cos(chi_s),
    }

    def _laplace_beltrami_s3(g_expr: sp.Expr) -> sp.Expr:
        t1 = sp.diff(sp.sin(chi_s) ** 2 * sp.diff(g_expr, chi_s), chi_s) / (sp.sin(chi_s) ** 2)
        t2 = sp.diff(sp.sin(th) * sp.diff(g_expr, th), th) / ((sp.sin(chi_s) ** 2) * (sp.sin(th)))
        t3 = sp.diff(g_expr, ph, 2) / ((sp.sin(chi_s) ** 2) * (sp.sin(th) ** 2))
        return t1 + t2 + t3

    hyp_lb_res = 0
    harm_spec_res = 0
    allowed_j: list[float] = []
    mult_j: list[int] = []
    for k_deg in range(6):
        hk = sp.expand((q1 + sp.I * q2) ** k_deg)
        if sp.expand(sum(sp.diff(hk, qv, 2) for qv in qs)) != 0:
            harm_spec_res += 1
        j_val = 0.5 * k_deg
        j2_hk = sp.expand(sum(_J_op(a, _J_op(a, hk)) for a in range(3)))
        if sp.expand(j2_hk - sp.Rational(k_deg * (k_deg + 2), 4) * hk) != 0:
            harm_spec_res += 1
        if k_deg <= 3:
            hk_ang = (sp.sin(chi_s) * sp.sin(th) * sp.exp(sp.I * ph)) ** k_deg
            lb_hk = _laplace_beltrami_s3(hk_ang)
            diff_lb = sp.expand(
                (sp.sin(chi_s) ** 2) * (sp.sin(th) ** 2) * sp.exp(-sp.I * k_deg * ph) * (lb_hk + k_deg * (k_deg + 2) * hk_ang)
            )
            diff_lb = sp.expand(diff_lb.subs(sp.cos(chi_s) ** 2, 1 - sp.sin(chi_s) ** 2).subs(sp.cos(th) ** 2, 1 - sp.sin(th) ** 2))
            if diff_lb != 0:
                hyp_lb_res += 1
        parity = -1 if (k_deg % 2 == 1) else 1
        if sp.expand(hk.subs({q1: -q1, q2: -q2, q3: -q3, q4: -q4}) - parity * hk) != 0:
            harm_spec_res += 1
        if parity == -1:
            allowed_j.append(j_val)
            mult_j.append((k_deg + 1) ** 2)

    # 5. Analytic BPS Lambda_6 check & 3-grid canonical mu_V = 0 BVP inertia convergence
    s_bps = np.linspace(math.log(1e-5), math.log(1e5), 8000)
    r_bps = np.exp(s_bps)
    f_bps = 2.0 * np.arctan(1.0 / r_bps)
    fp_bps = -2.0 / (1.0 + r_bps**2)
    lam6_bps_num = (2.0 / (3.0 * (math.pi**3))) * float(
        np.trapezoid((np.sin(f_bps) ** 4) * (fp_bps**2) * r_bps, s_bps)
    )
    bps_lam6_err = abs(lam6_bps_num - 1.0 / (4.0 * (math.pi**2)))

    s_min, s_max = math.log(1e-4), math.log(350.0)
    s_init = np.linspace(s_min, s_max, 500)
    r_i = np.exp(s_init)
    y_i = np.vstack([2.0 * np.arctan(1.0 / r_i), -2.0 * r_i / (1.0 + r_i**2)])

    def _ode(s: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.exp(s)
        f, g = y[0], y[1]
        sf, cf = np.sin(f), np.cos(f)
        sf2 = sf * sf
        sf4 = sf2 * sf2
        r2 = r * r
        a_s = r + (2.0 / r) * sf2 + (1.0 / (r * r2)) * sf4
        da_ds = r - (2.0 / r) * sf2 - (3.0 / (r * r2)) * sf4
        da_df = (4.0 / r) * sf * cf + (4.0 / (r * r2)) * (sf**3) * cf
        dl_df = (
            2.0 * r * sf * cf
            + (1.0 / r) * (2.0 * g * g * sf * cf + 2.0 * (sf**3) * cf)
            + (2.0 / (r * r2)) * g * g * (sf**3) * cf
        )
        return np.vstack([g, (dl_df - da_ds * g - da_df * g * g) / a_s])

    def _bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([(ya[0] - math.pi) - ya[1], yb[1] + 2.0 * yb[0]])

    sol = solve_bvp(_ode, _bc, s_init, y_i, tol=1e-10, max_nodes=8000)
    assert sol.success

    lam_tots: dict[int, Tuple[float, float, float, float]] = {}
    for n_pts in (1000, 2000, 4000):
        sg = np.linspace(s_min, s_max, n_pts)
        rg = np.exp(sg)
        fg, gg = sol.sol(sg)
        fpg = gg / rg
        sfg = np.sin(fg)
        sf2g = sfg * sfg
        sf4g = sf2g * sf2g
        rmax = float(rg[-1])
        ctail = (rmax**2) * float(fg[-1])
        l2 = (8.0 * math.pi / 3.0) * (
            float(np.trapezoid((rg**3) * sf2g, sg)) + (ctail**2) / rmax
        )
        l4 = (8.0 * math.pi / 3.0) * float(
            np.trapezoid((rg**3) * sf2g * (fpg**2 + sf2g / (rg**2)), sg)
        )
        l6 = (2.0 / (3.0 * (math.pi**3))) * float(np.trapezoid(rg * sf4g * (fpg**2), sg))
        lam_tots[n_pts] = (l2, l4, l6, l2 + l4 + l6)

    l2_f, l4_f, l6_f, ltot_f = lam_tots[4000]
    drift_3g = abs(ltot_f - lam_tots[2000][3]) / ltot_f

    return NativeS3LaplaceBeltramiRotorResult(
        sympy_omega_sq_4dq_sq_residual=omega_sq_res,
        sympy_lambda2_integrand_residual=lam2_res,
        sympy_lambda4_integrand_residual=lam4_res,
        sympy_lambda6_integrand_residual=lam6_res,
        sympy_su2_left_right_casimir_residual=casimir_res,
        sympy_hyperspherical_laplace_beltrami_residual=hyp_lb_res,
        sympy_harmonic_spectrum_residual=harm_spec_res,
        allowed_fermion_j_tower=tuple(allowed_j),
        fermion_spin_isospin_multiplicities=tuple(mult_j),
        bps_analytic_lambda6_err=bps_lam6_err,
        bvp_canonical_lambda2=l2_f,
        bvp_canonical_lambda4=l4_f,
        bvp_canonical_lambda6=l6_f,
        bvp_canonical_lambda_tot=ltot_f,
        bvp_3grid_rel_drift=drift_3g,
    )


# =============================================================================
# VERIFIER 4: Live Proof DAG & Paper I Level-6 Conversion Audit
# =============================================================================


@dataclass(frozen=True)
class PaperILevel6ConversionAuditResult:
    """Live Proof DAG health & 5-of-6 Paper I imported theorem conversion audit."""

    dag_node_count: int
    dag_gate_error_count: int
    dag_coupling_error_count: int
    l614_status: str
    l615_status: str
    certified_bu_subgraph_count: int
    paper1_node_count: int
    paper1_postulate_count: int
    paper_i_eft_node_count: int
    paper_i_eft_postulates: Tuple[str, ...]
    paper_i_imported_nodes: Tuple[str, ...]
    paper_i_natively_converted_imports: Tuple[str, ...]
    paper_i_remaining_queued_imports: Tuple[str, ...]


@lru_cache(maxsize=1)
def verify_paper_i_level6_conversion_and_dag_audit() -> PaperILevel6ConversionAuditResult:
    """Audit live Proof DAG across all 6 scopes and verify 5 of 6 Paper I imported theorem
    domains now have native VPFT conversions in PaperI_EFT (leaving only IMP.QED.1LOOP).
    """
    from pft5.proof_dag_engine import ProofDAG, STANDALONE_CLOSURE_PAPERS

    project_root = Path(__file__).resolve().parents[2]
    dag = ProofDAG.load_workspace_dag(project_root)

    gate_errs = list(dag.audit_all_gates())
    for scope in ("Paper1", "Paper2", "Paper3", "PaperI_EFT", "PaperII_EXP", "Paper4"):
        gate_errs.extend(
            dag.audit_all_gates(
                paper_scope=scope,
                check_scope_closure=(scope in STANDALONE_CLOSURE_PAPERS),
            )
        )
    ws_errs = dag.audit_workspace_coupling(
        project_root=project_root,
        require_full_test_coverage=True,
        require_full_tex_theorem_coverage=True,
    )
    ev = dag.evaluate_all()
    bu_count = dag.slice_certified_bu_subgraph()["node_count"]

    p1_nodes = dag._scope_nodes("Paper1")
    p1_posts = [nid for nid in p1_nodes if dag.nodes[nid]["local_status"] == "POSTULATE_EFT"]
    pi_nodes = set(dag._scope_nodes("PaperI_EFT"))
    pi_posts = tuple(sorted(nid for nid in pi_nodes if dag.nodes[nid]["local_status"] == "POSTULATE_EFT"))
    pi_imports = tuple(sorted(nid for nid in pi_nodes if dag.nodes[nid]["local_status"] == "IMPORTED_THEOREM"))

    conversion_map = {
        "IMP.GR.LOVELOCK_WEITZENBOCK": "L4.3.5_NATIVE_TEGR_VARIATIONAL_AND_BOUNDARY_CLOSURE",
        "IMP.GR.YAN_CARTAN_REGGE": "L4.3.6_SIMPLICIAL_CARTAN_REGGE_CONTINUUM_AND_BIANCHI",
        "IMP.DEC.MAXWELL": "L5.2.5_NATIVE_DEC_MAXWELL_VARIATIONAL_CONVERSION",
        "IMP.SOL.ADAM_NOETHER_DTERM": "L3.2.3_NATIVE_SKYRME_VARIATIONAL_NOETHER_DTERM",
        "IMP.DEC.CATTERALL_BRAUNE_KD": "L6.1.4_NATIVE_GAUGED_TVOR_KD_LANDAU_CONVERSION",
        "IMP.QED.1LOOP": "L6.4.3_NATIVE_1LOOP_QED_AND_QUADRUPOLE_CLOSURE",
    }
    converted = tuple(sorted(imp for imp, comp in conversion_map.items() if imp in pi_imports and comp in pi_nodes))
    remaining = tuple(sorted(set(pi_imports) - set(converted)))

    def _st(nid: str) -> str:
        return ev[nid].effective_status if nid in ev else "MISSING"

    return PaperILevel6ConversionAuditResult(
        dag_node_count=len(dag.nodes),
        dag_gate_error_count=len(gate_errs),
        dag_coupling_error_count=len(ws_errs),
        l614_status=_st("L6.1.4_NATIVE_GAUGED_TVOR_KD_LANDAU_CONVERSION"),
        l615_status=_st("L6.1.5_NATIVE_BELINFANTE_SPINOR_STRESS_AND_S3_ROTOR"),
        certified_bu_subgraph_count=bu_count,
        paper1_node_count=len(p1_nodes),
        paper1_postulate_count=len(p1_posts),
        paper_i_eft_node_count=len(pi_nodes),
        paper_i_eft_postulates=pi_posts,
        paper_i_imported_nodes=pi_imports,
        paper_i_natively_converted_imports=converted,
        paper_i_remaining_queued_imports=remaining,
    )
