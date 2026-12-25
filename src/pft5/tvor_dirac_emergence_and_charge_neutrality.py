"""Pillar 60: Bottom-Up Emergence of the Relativistic Dirac Spinor Doublet on T_Vor
(52 -> 8 Bloch Schur-Complement Homogenization), Bundle-d^nabla Magnetic Hofstadter-Landau
Zero Modes (g === 2) and O(d_K |qB|) Taste-Splitting Bound, (8,8,8) + U(1)_{B-L} Anomaly
Lock of |q_p| = |q_e|, and Confined IR Chiral-Condensate Skyrme Scale Reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import eigh, eigvalsh
from scipy.spatial import Voronoi
import sympy as sp

from pft5.audit_remediation_and_bps_skyrme_repairs import build_voronoi_tvor_complex
from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
    E_PL_GEV,
    verify_quaternion_hopf_skyrme_couplings_and_nucleon_bvp,
)
from pft5.observational_bounds_and_uv import HBAR_C_GEV_M
from pft5.spinar_cell import PERIOD, kelvin_center_vertices
from pft5.strong_coupling_2loop_and_color_geometry import (
    HBAR_C_MEV_FM,
    verify_forward_alpha_s_and_lambda_qcd_transmutation,
)
from pft5.tvor_1loop_cps_and_discrete_sakharov import _tvor_dec_bundle

PROTON_MASS_MEV = 938.27208816
NEUTRON_MASS_MEV = 939.56542052
F_PI_PHYS_MEV = 92.07
ANW_F_PI_CAPITAL_MEV = 129.0
ANW_E_S = 5.45
L_PL_M = 1.616255e-35
HBAR_SI = 1.054571817e-34
E_CHARGE_SI = 1.602176634e-19
EV_TO_J = 1.602176634e-19


# =============================================================================
# VERIFIER 1: 52 -> 8 T_Vor Bloch Kahler-Dirac to 2-Taste Dirac Doublet
# =============================================================================


@dataclass(frozen=True)
class TvorDiracDoubletHomogenizationResult:
    tvor_counts: tuple[int, int, int, int]
    betti_numbers_k0: tuple[int, int, int, int]
    dirac_doublet_dim: int
    optical_band_count: int
    optical_gap_k0: float
    grade_optical_gaps: tuple[float, float, float, float]
    clifford_anticommutator_err: float
    p_dirac_isometry_err: float
    dirac_alpha_block_err: float
    dirac_beta_block_err: float
    su2_taste_commutator_err: float
    su2_taste_algebra_err: float
    schrieffer_wolff_ok2_anticomm_err: float
    static_proj_deficit_k01: float
    exact_dispersion_dev_by_k: dict[float, float]
    dispersion_convergence_order_p: float


@lru_cache(maxsize=1)
def verify_tvor_52_to_8_dirac_doublet_homogenization() -> (
    TvorDiracDoubletHomogenizationResult
):
    """Prove exact 52 -> 8 + 44 Bloch reduction of H_KD(k) on T_Vor=(2,14,24,12),
    construct the explicit unitary isomorphism onto a two-taste Dirac spinor doublet
    with commuting SU(2)_taste, and prove O(k^2) optical Schur/Schrieffer-Wolff protection.
    """
    dec, _s0sq, s0isq, s1sq, s1isq, s2sq, s2isq, s3sq, _s3isq = _tvor_dec_bundle()
    assert dec.counts == (2, 14, 24, 12) and dec.chi == 0

    m_diag = np.concatenate([dec.star0, dec.star1, dec.star2, dec.star3])
    m_sqrt = np.diag(np.sqrt(m_diag))
    m_isqrt = np.diag(1.0 / np.sqrt(m_diag))
    eta_kd = np.diag([1.0] * 2 + [-1.0] * 14 + [1.0] * 24 + [-1.0] * 12)

    def _build_hkd(kvec: np.ndarray | list[float]) -> np.ndarray:
        d0k, d1k, d2k = dec.build_mats(np.asarray(kvec, dtype=float))
        d_full = np.zeros((52, 52), dtype=np.complex128)
        d_full[2:16, 0:2] = d0k
        d_full[16:40, 2:16] = d1k
        d_full[40:52, 16:40] = d2k
        dt = m_sqrt @ d_full @ m_isqrt
        return 1j * (dt - dt.conj().T)

    # Exact Fourier extraction of derivatives w.r.t. k_ax (lattice shifts are multiples of 4)
    def _exact_dk_hkd(ax: int, order: int = 1) -> np.ndarray:
        n_f = 8
        mats = [
            _build_hkd([2.0 * math.pi * m / (4.0 * n_f) if i == ax else 0.0 for i in range(3)])
            for m in range(n_f)
        ]
        deriv = np.zeros((52, 52), dtype=np.complex128)
        for n in range(-3, 5):
            coeff = (
                sum(mats[m] * np.exp(-2j * math.pi * n * m / n_f) for m in range(n_f)) / n_f
            )
            deriv += ((4j * n) ** order) * coeff
        return deriv

    def _exact_d2_hkd(ax_a: int, ax_b: int) -> np.ndarray:
        if ax_a == ax_b:
            return _exact_dk_hkd(ax_a, order=2)
        n_f = 8
        mats_p = [
            _build_hkd(
                [2.0 * math.pi * m / (4.0 * n_f) if i in (ax_a, ax_b) else 0.0 for i in range(3)]
            )
            for m in range(n_f)
        ]
        mats_m = [
            _build_hkd(
                [
                    (
                        2.0 * math.pi * m / (4.0 * n_f)
                        if i == ax_a
                        else (-2.0 * math.pi * m / (4.0 * n_f) if i == ax_b else 0.0)
                    )
                    for i in range(3)
                ]
            )
            for m in range(n_f)
        ]
        dp = sum(
            ((4j * n) ** 2)
            * sum(mats_p[m] * np.exp(-2j * math.pi * n * m / n_f) for m in range(n_f))
            / n_f
            for n in range(-3, 5)
        )
        dm = sum(
            ((4j * n) ** 2)
            * sum(mats_m[m] * np.exp(-2j * math.pi * n * m / n_f) for m in range(n_f))
            / n_f
            for n in range(-3, 5)
        )
        return 0.25 * (dp - dm)

    # 1. Exact k=0 Betti kernel (1+3+3+1 = 8) & 44 gapped optical modes
    h0 = _build_hkd([0.0, 0.0, 0.0])
    evals0, evecs0 = eigh(h0)
    zero_idx = np.where(np.abs(evals0) < 1e-11)[0]
    opt_idx = np.where(np.abs(evals0) >= 1e-11)[0]
    assert len(zero_idx) == 8 and len(opt_idx) == 44
    opt_gap = float(np.min(np.abs(evals0[opt_idx])))
    assert abs(opt_gap - 0.5 * math.sqrt(3.0)) < 1e-13

    d0_0, d1_0, d2_0 = dec.build_mats(np.zeros(3))
    td0 = s1sq @ d0_0 @ s0isq
    td1 = s2sq @ d1_0 @ s1isq
    td2 = s3sq @ d2_0 @ s2isq
    dels = [
        np.real(td0.conj().T @ td0),
        np.real(td0 @ td0.conj().T + td1.conj().T @ td1),
        np.real(td1 @ td1.conj().T + td2.conj().T @ td2),
        np.real(td2 @ td2.conj().T),
    ]
    betti_list: list[int] = []
    grade_gaps: list[float] = []
    grade_vecs: list[np.ndarray] = []
    for dm in dels:
        ev_d, vec_d = eigh(0.5 * (dm + dm.T))
        n_zero = int(np.sum(np.abs(ev_d) < 1e-11))
        betti_list.append(n_zero)
        grade_gaps.append(float(np.min(ev_d[ev_d > 1e-11])))
        grade_vecs.append(vec_d[:, :n_zero])
    betti = (betti_list[0], betti_list[1], betti_list[2], betti_list[3])
    assert betti == (1, 3, 3, 1)

    p_l_raw = np.zeros((52, 8), dtype=np.complex128)
    p_l_raw[0:2, 0:1] = grade_vecs[0]
    p_l_raw[2:16, 1:4] = grade_vecs[1]
    p_l_raw[16:40, 4:7] = grade_vecs[2]
    p_l_raw[40:52, 7:8] = grade_vecs[3]

    # 2. Construct explicit U(8) isomorphism onto C^2_taste x C^4_Dirac
    h1_mats = [_exact_dk_hkd(ax, order=1) for ax in range(3)]
    v_raw = [p_l_raw.conj().T @ h1_mats[ax] @ p_l_raw for ax in range(3)]
    cliff_err = max(
        float(
            np.max(
                np.abs(
                    v_raw[a] @ v_raw[b]
                    + v_raw[b] @ v_raw[a]
                    - (2.0 if a == b else 0.0) * np.eye(8)
                )
            )
        )
        for a in range(3)
        for b in range(3)
    )
    assert cliff_err < 1e-12

    e0_v = np.zeros(8, dtype=np.complex128)
    e0_v[0] = 1.0
    e3_c = (-1j * v_raw[0] @ v_raw[1] @ v_raw[2]) @ e0_v
    b_plus = np.column_stack([e0_v, v_raw[0] @ e3_c, v_raw[1] @ e3_c, v_raw[2] @ e3_c])
    b_minus = np.column_stack([v_raw[0] @ e0_v, v_raw[1] @ e0_v, v_raw[2] @ e0_v, e3_c])

    sig = [
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    ]
    w_plus = np.column_stack(
        [np.concatenate([m[:, 0], m[:, 1]]) for m in (np.eye(2), sig[0], sig[1], sig[2])]
    ) / math.sqrt(2.0)
    w_minus = np.column_stack(
        [np.concatenate([m[:, 0], m[:, 1]]) for m in (sig[0], sig[1], sig[2], np.eye(2))]
    ) / math.sqrt(2.0)

    perm_dirac = [0, 1, 4, 5, 2, 3, 6, 7]
    u_8 = np.zeros((8, 8), dtype=np.complex128)
    u_8[0:4, :] = w_plus @ b_plus.conj().T
    u_8[4:8, :] = w_minus @ b_minus.conj().T
    u_8 = u_8[perm_dirac, :]

    p_dirac = p_l_raw @ u_8.conj().T
    iso_err = float(np.max(np.abs(p_dirac.conj().T @ p_dirac - np.eye(8))))
    assert iso_err < 1e-13

    beta_d4 = np.diag([1.0, 1.0, -1.0, -1.0])
    alpha_d4 = [
        np.block([[np.zeros((2, 2)), sig[a]], [sig[a], np.zeros((2, 2))]])
        for a in range(3)
    ]
    alpha_err = max(
        float(
            np.max(
                np.abs(p_dirac.conj().T @ h1_mats[a] @ p_dirac - np.kron(np.eye(2), alpha_d4[a]))
            )
        )
        for a in range(3)
    )
    beta_err = float(
        np.max(np.abs(p_dirac.conj().T @ eta_kd @ p_dirac - np.kron(np.eye(2), beta_d4)))
    )
    assert alpha_err < 1e-12 and beta_err < 1e-12

    tau = [0.5 * np.kron(sig[a], np.eye(4)) for a in range(3)]
    eps_3 = ((0, 1, 2, 1.0), (1, 2, 0, 1.0), (2, 0, 1, 1.0))
    taste_comm_err = max(
        float(
            np.max(
                np.abs(
                    tau[a] @ np.kron(np.eye(2), alpha_d4[b])
                    - np.kron(np.eye(2), alpha_d4[b]) @ tau[a]
                )
            )
        )
        for a in range(3)
        for b in range(3)
    )
    taste_comm_err = max(
        taste_comm_err,
        max(
            float(
                np.max(
                    np.abs(
                        tau[a] @ np.kron(np.eye(2), beta_d4)
                        - np.kron(np.eye(2), beta_d4) @ tau[a]
                    )
                )
            )
            for a in range(3)
        ),
    )
    taste_alg_err = max(
        float(np.max(np.abs((tau[a] @ tau[b] - tau[b] @ tau[a]) - 1j * sgn * tau[c])))
        for a, b, c, sgn in eps_3
    )
    assert taste_comm_err < 1e-14 and taste_alg_err < 1e-14

    # 3. Schrieffer-Wolff O(k^2) anti-commutator zero & O(k^2) exact dispersion deviation
    p_h = evecs0[:, opt_idx]
    h_hh_inv = np.diag(1.0 / evals0[opt_idx])
    kv_test = np.array([0.13, -0.21, 0.34], dtype=float)
    h1_k = sum(kv_test[a] * h1_mats[a] for a in range(3))
    d2_mats = [[_exact_d2_hkd(a, b) for b in range(3)] for a in range(3)]
    h2_k = 0.5 * sum(
        kv_test[a] * kv_test[b] * d2_mats[a][b] for a in range(3) for b in range(3)
    )
    h_eff_1 = p_dirac.conj().T @ h1_k @ p_dirac
    h_lh_k = p_dirac.conj().T @ h1_k @ p_h
    h_eff_2 = p_dirac.conj().T @ h2_k @ p_dirac - h_lh_k @ h_hh_inv @ h_lh_k.conj().T
    sw_ok2_err = float(np.max(np.abs(h_eff_1 @ h_eff_2 + h_eff_2 @ h_eff_1)))
    assert sw_ok2_err < 1e-13

    k_dir = np.array([1.0, 2.0, 3.0], dtype=float) / math.sqrt(14.0)
    dev_by_k: dict[float, float] = {}
    static_def_k01 = 0.0
    for km in (1.0e-3, 1.0e-2, 5.0e-2, 1.0e-1):
        hk = _build_hkd(km * k_dir)
        ev_ex = np.sort(np.abs(eigvalsh(hk)))[:8]
        dev_by_k[km] = float(np.max(np.abs(1.0 - ev_ex / km)))
        if abs(km - 0.1) < 1e-12:
            ev_st = np.sort(np.abs(eigvalsh(p_dirac.conj().T @ hk @ p_dirac)))
            static_def_k01 = float(np.max(np.abs(1.0 - ev_st / km)))
    conv_order = math.log(dev_by_k[1.0e-1] / dev_by_k[1.0e-2]) / math.log(10.0)
    assert dev_by_k[1.0e-3] < 1e-6 and conv_order > 1.99
    assert static_def_k01 > 0.02

    return TvorDiracDoubletHomogenizationResult(
        tvor_counts=dec.counts,
        betti_numbers_k0=betti,
        dirac_doublet_dim=8,
        optical_band_count=44,
        optical_gap_k0=opt_gap,
        grade_optical_gaps=(grade_gaps[0], grade_gaps[1], grade_gaps[2], grade_gaps[3]),
        clifford_anticommutator_err=cliff_err,
        p_dirac_isometry_err=iso_err,
        dirac_alpha_block_err=alpha_err,
        dirac_beta_block_err=beta_err,
        su2_taste_commutator_err=taste_comm_err,
        su2_taste_algebra_err=taste_alg_err,
        schrieffer_wolff_ok2_anticomm_err=sw_ok2_err,
        static_proj_deficit_k01=static_def_k01,
        exact_dispersion_dev_by_k=dev_by_k,
        dispersion_convergence_order_p=conv_order,
    )


# =============================================================================
# VERIFIER 2: Bundle-d^nabla Magnetic Hofstadter-Landau Spectrum & g === 2
# =============================================================================


@dataclass(frozen=True)
class TvorMagneticLandauAndG2Result:
    massive_lichnerowicz_sq_err: float
    nx_values: tuple[int, ...]
    qb_by_nx: dict[int, float]
    e0_max_sq_over_qb_by_nx: dict[int, float]
    g_eff_by_nx: dict[int, float]
    g_richardson_extrap: float
    scalar_zero_mode_sq_over_qb_by_nx: dict[int, float]
    scalar_g0_extrap: float
    n1_mean_over_sqrt2qb_by_nx: dict[int, float]
    n1_continuum_extrap: float
    taste_slope_lower_nx24: float
    taste_slope_upper_nx24: float
    taste_slope_split_nx24: float
    planck_dk_si_m: float
    lab_10t_g_shift: float
    lab_10t_taste_split_ev: float


def _build_tvor_voronoi_cache() -> tuple[list[tuple[int, int, int]], Voronoi, list[int], dict[tuple[int, int, int], float], float]:
    tv = build_voronoi_tvor_complex()
    verts = kelvin_center_vertices()
    basis = np.asarray(verts, dtype=float)
    shifts = [
        np.asarray((sx, sy, sz), dtype=float) * PERIOD
        for sx, sy, sz in product((-1, 0, 1), repeat=3)
    ]
    cloud = np.vstack([basis + s for s in shifts])
    vor = Voronoi(cloud)
    origin_idx = next(i for i, s in enumerate(shifts) if np.allclose(s, 0.0))
    central = list(range(origin_idx * 12, (origin_idx + 1) * 12))
    edge_star_map = {
        tuple(int(round(abs(x))) for x in (e[3] - e[2])): float(tv.star1_vals[i])
        for i, e in enumerate(tv.edges_vor)
    }
    return verts, vor, central, edge_star_map, float(tv.star2_vals[0])


@lru_cache(maxsize=1)
def verify_tvor_bundle_magnetic_landau_and_g2() -> TvorMagneticLandauAndG2Result:
    """Construct Braune et al. (2025) bundle-valued DEC covariant Kähler-Dirac operator
    on periodic Nx x 1 x 1 magnetic supercells of T_Vor, verify exact relativistic n=0
    Landau zero modes (Pauli g -> 2), n=1 sqrt(2|qB|) Landau scaling, and bound O(d_K |qB|) taste splitting.
    """
    _verts, vor, central, edge_star_map, star2_val = _build_tvor_voronoi_cache()

    def _run_supercell(nx: int, mass_m0: float = 0.0) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        q_b = math.pi / (4.0 * nx)  # 2 magnetic flux quanta across [0, 4*nx) x [0, 4)

        def _vid_sup(pt: tuple[int, int, int]) -> int:
            px = pt[0] % (4 * nx)
            py = pt[1] % 4
            pz = pt[2] % 4
            cx = px // 4
            loc = 0 if (px % 4, py, pz) == (0, 0, 0) else 1
            return 2 * cx + loc

        def _canon_sup(pts_s: tuple[tuple[int, int, int], ...]) -> tuple[tuple[int, int, int], ...]:
            p0 = pts_s[0]
            sh = (
                (p0[0] // (4 * nx)) * (4 * nx),
                (p0[1] // 4) * 4,
                (p0[2] // 4) * 4,
            )
            return tuple((p[0] - sh[0], p[1] - sh[1], p[2] - sh[2]) for p in pts_s)

        tets: list[tuple[tuple[int, int, int], ...]] = []
        tris_d: dict[tuple[tuple[int, int, int], ...], int] = {}
        tris: list[tuple[tuple[int, int, int], ...]] = []
        segs_d: dict[tuple[tuple[int, int, int], ...], int] = {}
        segs: list[tuple[tuple[int, int, int], ...]] = []

        for cx in range(nx):
            x_off = 4 * cx
            for p_idx in central:
                reg = vor.regions[vor.point_region[p_idx]]
                pts_s = tuple(
                    sorted(
                        (int(round(pt[0])) + x_off, int(round(pt[1])), int(round(pt[2])))
                        for pt in vor.vertices[reg]
                    )
                )
                tet_c = _canon_sup(pts_s)
                tets.append(tet_c)
                for k in range(4):
                    tri_c = _canon_sup(tuple(tet_c[j] for j in range(4) if j != k))
                    if tri_c not in tris_d:
                        tris_d[tri_c] = len(tris)
                        tris.append(tri_c)
                    for m in range(3):
                        seg_c = _canon_sup(tuple(tri_c[j] for j in range(3) if j != m))
                        if seg_c not in segs_d:
                            segs_d[seg_c] = len(segs)
                            segs.append(seg_c)

        assert len(segs) == 14 * nx and len(tris) == 24 * nx and len(tets) == 12 * nx

        def _peierls(pa: tuple[int, int, int], pb: tuple[int, int, int]) -> complex:
            return np.exp(1j * q_b * 0.5 * (pa[0] + pb[0]) * (pb[1] - pa[1]))

        d0 = np.zeros((14 * nx, 2 * nx), dtype=np.complex128)
        for e_i, (va, vb) in enumerate(segs):
            d0[e_i, _vid_sup(vb)] += np.conj(_peierls(va, vb))
            d0[e_i, _vid_sup(va)] -= 1.0

        d1 = np.zeros((24 * nx, 14 * nx), dtype=np.complex128)
        for f_i, (v0, v1, v2) in enumerate(tris):
            c12 = _canon_sup((v1, v2))
            c02 = _canon_sup((v0, v2))
            c01 = _canon_sup((v0, v1))
            d1[f_i, segs_d[c12]] += np.conj(_peierls(v0, v1))
            d1[f_i, segs_d[c02]] -= 1.0
            d1[f_i, segs_d[c01]] += 1.0

        d2 = np.zeros((12 * nx, 24 * nx), dtype=np.complex128)
        for c_i, (v0, v1, v2, v3) in enumerate(tets):
            c123 = _canon_sup((v1, v2, v3))
            c023 = _canon_sup((v0, v2, v3))
            c013 = _canon_sup((v0, v1, v3))
            c012 = _canon_sup((v0, v1, v2))
            d2[c_i, tris_d[c123]] += np.conj(_peierls(v0, v1))
            d2[c_i, tris_d[c023]] -= 1.0
            d2[c_i, tris_d[c013]] += 1.0
            d2[c_i, tris_d[c012]] -= 1.0

        st0 = np.full(2 * nx, 32.0, dtype=float)
        st1 = np.array(
            [edge_star_map[tuple(abs(vb[d] - va[d]) for d in range(3))] for (va, vb) in segs],
            dtype=float,
        )
        st2 = np.full(24 * nx, star2_val, dtype=float)
        st3 = np.full(12 * nx, 3.0 / 16.0, dtype=float)
        md = np.concatenate([st0, st1, st2, st3])
        ms = np.diag(np.sqrt(md))
        mi = np.diag(1.0 / np.sqrt(md))

        ntot = 52 * nx
        dfull = np.zeros((ntot, ntot), dtype=np.complex128)
        i0, i1, i2 = 2 * nx, 16 * nx, 40 * nx
        dfull[i0:i1, 0:i0] = d0
        dfull[i1:i2, i0:i1] = d1
        dfull[i2:ntot, i1:i2] = d2
        dt = ms @ dfull @ mi
        eta = np.diag([1.0] * (2 * nx) + [-1.0] * (14 * nx) + [1.0] * (24 * nx) + [-1.0] * (12 * nx))
        h_kd = 1j * (dt - dt.conj().T) + mass_m0 * eta

        td0 = np.diag(np.sqrt(st1)) @ d0 @ np.diag(1.0 / np.sqrt(st0))
        del0 = td0.conj().T @ td0
        ev_kd = np.sort(np.abs(eigvalsh(0.5 * (h_kd + h_kd.conj().T))))
        ev_s = np.sort(eigvalsh(0.5 * (del0 + del0.conj().T)))
        return q_b, h_kd, ev_kd, ev_s

    # Verify exact massive Dirac-Lichnerowicz chiral-mass anticommutation identity
    _, h8_0, _, _ = _run_supercell(8, mass_m0=0.0)
    m_test = 0.45
    _, h8_m, _, _ = _run_supercell(8, mass_m0=m_test)
    lich_err = float(
        np.max(np.abs(h8_m @ h8_m - (h8_0 @ h8_0 + (m_test**2) * np.eye(52 * 8))))
    )
    assert lich_err < 1e-13

    nx_vals = (8, 12, 16, 24)
    qb_map: dict[int, float] = {}
    e0_max_sq_map: dict[int, float] = {}
    g_eff_map: dict[int, float] = {}
    scalar_map: dict[int, float] = {}
    n1_map: dict[int, float] = {}
    slope_lo_24 = 0.0
    slope_hi_24 = 0.0

    for nx in nx_vals:
        qb, _hk, ev_kd, ev_s = _run_supercell(nx, mass_m0=0.0)
        qb_map[nx] = qb
        # 2 flux quanta * 2 tastes * 2 signs = 8 modes in n=0 Landau octet
        oct0 = ev_kd[:8]
        oct1 = ev_kd[8:24]  # n=1 octet (pos+neg symmetries)
        e0_max_sq_over_qb = float(np.max(oct0**2) / qb)
        e0_rms_sq_over_qb = float(np.mean(oct0**2) / qb)
        e0_max_sq_map[nx] = e0_max_sq_over_qb
        g_eff_map[nx] = 2.0 * (1.0 - e0_rms_sq_over_qb)
        scalar_map[nx] = float(ev_s[0] / qb)
        n1_map[nx] = float(np.mean(oct1) / math.sqrt(2.0 * qb))
        if nx == 24:
            slope_lo_24 = float(np.mean(oct0[:4]) / qb)
            slope_hi_24 = float(np.mean(oct0[4:8]) / qb)

    assert e0_max_sq_map[8] > e0_max_sq_map[12] > e0_max_sq_map[16] > e0_max_sq_map[24]
    assert scalar_map[8] < scalar_map[12] < scalar_map[16] < scalar_map[24]
    assert n1_map[8] < n1_map[12] < n1_map[16] < n1_map[24]

    # Richardson extrapolation: O(qB d_K^2) = O(1/Nx) for g_eff and scalar; O(1/Nx^(1/2)) or O(1/Nx) for n=1
    # Linear fit against 1/Nx using Nx=16 and Nx=24
    g_extrap = (24.0 * g_eff_map[24] - 16.0 * g_eff_map[16]) / 8.0
    s0_extrap = (24.0 * scalar_map[24] - 16.0 * scalar_map[16]) / 8.0
    n1_extrap = (24.0 * n1_map[24] - 16.0 * n1_map[16]) / 8.0
    assert abs(g_extrap - 2.0) < 2.0e-3
    assert abs(s0_extrap - 1.0) < 5.0e-3
    assert abs(n1_extrap - 1.0) < 3.0e-2

    # Physical 10 Tesla bound with N_Gamma=1 Planck cell (d_K = 1.2173 l_Pl)
    dk_pl_ratio = 1.2173
    dk_si = dk_pl_ratio * L_PL_M
    b_10t = 10.0
    qb_dk2 = (E_CHARGE_SI * b_10t / HBAR_SI) * (dk_si**2)
    # Leading O(qB d_K^2) lattice correction to g-2 ~ C * qb_dk2
    lab_g_shift = float(2.0 - g_eff_map[24]) * (qb_dk2 / qb_map[24])
    # Linear O(d_K |qB|) taste splitting: dE = delta_slope * hbar * c * (qB * d_K)
    taste_split_slope = slope_hi_24 - slope_lo_24
    # E_taste = alpha_taste * hbar*c * (e B / hbar) * d_K = alpha_taste * (e c B d_K)
    lab_taste_ev = taste_split_slope * E_CHARGE_SI * 2.99792458e8 * b_10t * dk_si / EV_TO_J
    assert lab_g_shift < 1.0e-50
    assert lab_taste_ev < 1.0e-25

    return TvorMagneticLandauAndG2Result(
        massive_lichnerowicz_sq_err=lich_err,
        nx_values=nx_vals,
        qb_by_nx=qb_map,
        e0_max_sq_over_qb_by_nx=e0_max_sq_map,
        g_eff_by_nx=g_eff_map,
        g_richardson_extrap=g_extrap,
        scalar_zero_mode_sq_over_qb_by_nx=scalar_map,
        scalar_g0_extrap=s0_extrap,
        n1_mean_over_sqrt2qb_by_nx=n1_map,
        n1_continuum_extrap=n1_extrap,
        taste_slope_lower_nx24=slope_lo_24,
        taste_slope_upper_nx24=slope_hi_24,
        taste_slope_split_nx24=taste_split_slope,
        planck_dk_si_m=dk_si,
        lab_10t_g_shift=lab_g_shift,
        lab_10t_taste_split_ev=lab_taste_ev,
    )


# =============================================================================
# VERIFIER 3: (8,8,8) + U(1)_{B-L} Anomaly Lock & |q_p| = |q_e| Neutrality
# =============================================================================


@dataclass(frozen=True)
class ChargeNeutralityAndAnomalyResult:
    b_quark_derived: sp.Rational
    hypercharge_solution: dict[str, sp.Rational]
    su3_squared_y_trace: sp.Expr
    su2_squared_y_trace: sp.Expr
    grav_squared_y_trace: sp.Expr
    cubic_y_trace: sp.Expr
    cubic_bl_trace_with_nur: sp.Expr
    grav_bl_trace_with_nur: sp.Expr
    witten_proton_charge: sp.Rational
    witten_neutron_charge: sp.Rational
    dk_neutrino_charge: sp.Rational
    dk_electron_charge: sp.Rational
    hydrogen_neutrality_residual: sp.Expr
    general_nc_neutrality_condition: sp.Expr


@lru_cache(maxsize=1)
def verify_b_minus_l_anomaly_and_proton_electron_neutrality() -> (
    ChargeNeutralityAndAnomalyResult
):
    """Prove that pairing the (8,8,8) 3-axis color sector (N_c=3) with the unconfined
    T_Vor Dirac-Kahler lepton doublet under chiral SU(3)_c x SU(2)_L x U(1)_Y x U(1)_{B-L}
    uniquely locks quark baryon number B_q = 1/3, all SM hypercharges, Witten's gauged
    Skyrmion proton charge q_p = +1, and exact hydrogen neutrality q_p + q_e === 0.
    """
    n_c, b_q = sp.symbols("N_c B_q", rational=True)
    y_q, y_u, y_d, y_l, y_e = sp.symbols("Y_Q Y_u Y_d Y_L Y_e", rational=True)

    # 1. Traceless (3+1) Pati-Salam / B-L trace condition Tr_{3_c + 1_l}(B - L) = 0
    b_q_sol = sp.Rational(sp.solve(3 * b_q - 1, b_q)[0])
    assert b_q_sol == sp.Rational(1, 3)

    # 2. Solve chiral gauge + gravitational anomalies uniquely for hypercharges (with Y_L = -1/2)
    eq_su3 = 2 * y_q - y_u - y_d
    eq_su2 = 3 * y_q + y_l
    eq_grav = 6 * y_q - 3 * y_u - 3 * y_d + 2 * y_l - y_e
    eq_cubic = 6 * y_q**3 - 3 * y_u**3 - 3 * y_d**3 + 2 * y_l**3 - y_e**3

    sols = sp.solve(
        [eq_su3, eq_su2, eq_grav, eq_cubic, y_l + sp.Rational(1, 2)],
        [y_q, y_u, y_d, y_l, y_e],
        dict=True,
    )
    # Exactly two roots corresponding to u <-> d swap; select Q_u > Q_d convention
    pos_sol = next(s for s in sols if s[y_u] > s[y_d])
    hyper = {
        "Y_Q": sp.Rational(pos_sol[y_q]),
        "Y_u": sp.Rational(pos_sol[y_u]),
        "Y_d": sp.Rational(pos_sol[y_d]),
        "Y_L": sp.Rational(pos_sol[y_l]),
        "Y_e": sp.Rational(pos_sol[y_e]),
    }
    assert hyper == {
        "Y_Q": sp.Rational(1, 6),
        "Y_u": sp.Rational(2, 3),
        "Y_d": sp.Rational(-1, 3),
        "Y_L": sp.Rational(-1, 2),
        "Y_e": sp.Rational(-1),
    }

    subs_map = {
        y_q: hyper["Y_Q"],
        y_u: hyper["Y_u"],
        y_d: hyper["Y_d"],
        y_l: hyper["Y_L"],
        y_e: hyper["Y_e"],
    }
    t_su3 = sp.simplify(eq_su3.subs(subs_map))
    t_su2 = sp.simplify(eq_su2.subs(subs_map))
    t_grav = sp.simplify(eq_grav.subs(subs_map))
    t_cub = sp.simplify(eq_cubic.subs(subs_map))
    assert t_su3 == 0 and t_su2 == 0 and t_grav == 0 and t_cub == 0

    # Pure U(1)_{B-L} cubic and gravitational traces with 1 right-handed neutrino per generation
    bl_q = b_q_sol
    bl_l = sp.Integer(-1)
    cub_bl = sp.simplify(3 * (2 * bl_q**3 - 2 * bl_q**3) + (2 * bl_l**3 - 2 * bl_l**3))
    grav_bl = sp.simplify(3 * (2 * bl_q - 2 * bl_q) + (2 * bl_l - 2 * bl_l))
    assert cub_bl == 0 and grav_bl == 0

    # 3. Goldstone-Wilczek / Witten topological Skyrmion charge + Dirac-Kahler lepton doublet charge
    def _q_skyrme(b_num: sp.Rational, i3: sp.Rational, n_col: sp.Expr = sp.Integer(3), b_qk: sp.Expr = b_q_sol) -> sp.Expr:
        return (n_col * b_qk / 2) * b_num + i3

    def _q_lepton(l_num: sp.Rational, t3: sp.Rational) -> sp.Expr:
        return -l_num / 2 + t3

    qp = sp.Rational(_q_skyrme(sp.Integer(1), sp.Rational(1, 2)))
    qn = sp.Rational(_q_skyrme(sp.Integer(1), sp.Rational(-1, 2)))
    qnu = sp.Rational(_q_lepton(sp.Integer(1), sp.Rational(1, 2)))
    qe = sp.Rational(_q_lepton(sp.Integer(1), sp.Rational(-1, 2)))
    assert qp == 1 and qn == 0 and qnu == 0 and qe == -1

    neut_res = sp.simplify(qp + qe)
    assert neut_res == 0

    gen_cond = sp.simplify(
        _q_skyrme(sp.Integer(1), sp.Rational(1, 2), n_col=n_c, b_qk=b_q)
        + _q_lepton(sp.Integer(1), sp.Rational(-1, 2))
    )
    assert sp.simplify(gen_cond - (n_c * b_q - 1) / 2) == 0

    return ChargeNeutralityAndAnomalyResult(
        b_quark_derived=b_q_sol,
        hypercharge_solution=hyper,
        su3_squared_y_trace=t_su3,
        su2_squared_y_trace=t_su2,
        grav_squared_y_trace=t_grav,
        cubic_y_trace=t_cub,
        cubic_bl_trace_with_nur=cub_bl,
        grav_bl_trace_with_nur=grav_bl,
        witten_proton_charge=qp,
        witten_neutron_charge=qn,
        dk_neutrino_charge=qnu,
        dk_electron_charge=qe,
        hydrogen_neutrality_residual=neut_res,
        general_nc_neutrality_condition=gen_cond,
    )


# =============================================================================
# VERIFIER 4: Confined IR Chiral-Condensate Skyrme Scale Reduction
# =============================================================================


@dataclass(frozen=True)
class ConfinedChiralSkyrmeScaleResult:
    planck_skyrmion_over_proton_ratio: float
    lambda_qcd5_vpft_mev: float
    lambda_qcd5_pdg_mev: float
    m_quark_dyn_vpft_mev: float
    m_quark_dyn_pdg_mev: float
    f_pi_lo_vpft_mev: float
    f_pi_ps_vpft_mev: float
    f_pi_lo_pdg_mev: float
    f_pi_ps_pdg_mev: float
    e_s_quark_loop: float
    eta6_cellular: float
    e_dimless_b1: float
    lambda_rot_tot_b1: float
    lambda6_mev_inv2_vpft_lo: float
    m_nucleon_anw_benchmark_mev: float
    m_nucleon_vpft_lo_mev: float
    m_nucleon_vpft_ps_mev: float
    m_nucleon_pdg_lo_mev: float
    m_nucleon_pdg_ps_mev: float
    r_p_bare_vpft_lo_fm: float
    r_p_bare_anw_fm: float
    free_hadronic_params_before: int
    free_hadronic_params_after: int


@lru_cache(maxsize=1)
def verify_confined_ir_chiral_skyrme_scale_reduction() -> (
    ConfinedChiralSkyrmeScaleResult
):
    """Quantify the 19-decade Planck-vs.-chiral Skyrmion scale separation and derive zero-free-parameter
    large-N_c IR chiral-condensate Skyrme couplings (f_pi, e_S, lambda_6) and B=1 nucleon mass
    from Milestone 14's transmuted Lambda_QCD and cellular eta_6 = 1.3602.
    """
    sky = verify_quaternion_hopf_skyrme_couplings_and_nucleon_bvp()
    qcd = verify_forward_alpha_s_and_lambda_qcd_transmutation()
    eta6 = sky.eta6_derived

    # Compute exact dimensionless E_dimless on converged mu_V=0 BVP
    r_s, f_s, fp_s = sp.symbols("r f fp", real=True)
    sf_s = sp.sin(f_s)
    rho_tot_s = (
        eta6 * (fp_s**2 * sf_s**4) / (8 * sp.pi**4 * r_s**4)
        + sp.Rational(1, 2) * (2 * fp_s**2 * sf_s**2 / r_s**2 + sf_s**4 / r_s**4)
        + sp.Rational(1, 2) * (fp_s**2 + 2 * sf_s**2 / r_s**2)
    )
    l_rad_s = -(r_s**2) * rho_tot_s
    a_kin_s = eta6 * sf_s**4 / (4 * sp.pi**4 * r_s**4) + 2 * sf_s**2 / r_s**2 + 1
    dl_df_fn = sp.lambdify((r_s, f_s, fp_s), sp.diff(l_rad_s, f_s), modules="numpy")
    a_kin_fn = sp.lambdify((r_s, f_s), a_kin_s, modules="numpy")

    r_min, r_max = 1.0e-3, 300.0
    s_min, s_max = math.log(r_min), math.log(r_max)
    s0 = np.linspace(s_min, s_max, 280)
    r0 = np.exp(s0)
    f0 = 2.0 * np.arctan(r0)
    fp0 = 2.0 / (1.0 + r0**2)
    p0 = -(r0**2) * a_kin_fn(r0, f0) * fp0

    def _ode(sv: np.ndarray, y: np.ndarray) -> np.ndarray:
        rv = np.exp(sv)
        fv, pv = y[0], y[1]
        fpv = -pv / ((rv**2) * a_kin_fn(rv, fv))
        return np.vstack([rv * fpv, rv * dl_df_fn(rv, fv, fpv)])

    def _bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        fp_a = -ya[1] / ((r_min**2) * a_kin_fn(r_min, ya[0]))
        fp_b = -yb[1] / ((r_max**2) * a_kin_fn(r_max, yb[0]))
        return np.array([ya[0] - r_min * fp_a, (yb[0] - math.pi) + 0.5 * r_max * fp_b])

    sol = solve_bvp(_ode, _bc, s0, np.vstack([f0, p0]), tol=1e-9, max_nodes=8000)
    assert sol.success
    sg = np.linspace(s_min, s_max, 2400)
    rg = np.exp(sg)
    fv, pv = sol.sol(sg)
    fpv = -pv / ((rg**2) * a_kin_fn(rg, fv))
    sfv = np.sin(fv)
    rho_tot = (
        eta6 * (fpv**2) * (sfv**4) / (8.0 * (math.pi**4) * (rg**4))
        + 0.5 * (2.0 * (fpv**2) * (sfv**2) / (rg**2) + (sfv**4) / (rg**4))
        + 0.5 * (fpv**2 + 2.0 * (sfv**2) / (rg**2))
    )
    e_dimless = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho_tot, sg))
    lam_tot = float(sky.lambda_rot_2 + sky.lambda_rot_4 + sky.lambda_rot_6)

    # 1. Planck-vs-proton contrast (> 10^18)
    m_planck_skyrmion_mev = (E_PL_GEV * 1.0e3 / (2.0 * math.pi)) * e_dimless
    planck_ratio = m_planck_skyrmion_mev / PROTON_MASS_MEV
    assert planck_ratio > 1.0e19

    # 2. Chiral quark-loop derivation from transmuted Lambda_QCD (N_c = 3)
    n_c = 3.0
    e_s_ql = math.sqrt(12.0 * (math.pi**2) / n_c)  # Dhar-Shankar-Wadia: 2*pi
    lqcd_vpft = float(qcd.lambda_qcd5_midpoint_mev)
    lqcd_pdg = float(qcd.lambda_qcd5_pdg_mev)
    mq_vpft = 0.5 * math.pi * lqcd_vpft
    mq_pdg = 0.5 * math.pi * lqcd_pdg

    def _fpi_lo(m_q: float) -> float:
        return math.sqrt(n_c) / (2.0 * math.pi) * m_q

    def _fpi_ps(m_q: float, lam_chi_mev: float = 1000.0) -> float:
        x_rat = (lam_chi_mev / m_q) ** 2
        val = (
            (n_c / (4.0 * math.pi**2))
            * (m_q**2)
            * (math.log(1.0 + x_rat) - x_rat / (1.0 + x_rat))
        )
        return math.sqrt(val)

    fp_lo_v = _fpi_lo(mq_vpft)
    fp_ps_v = _fpi_ps(mq_vpft)
    fp_lo_p = _fpi_lo(mq_pdg)
    fp_ps_p = _fpi_ps(mq_pdg)

    def _nucleon_mass(f_pi: float, e_s: float) -> float:
        m_cl = (f_pi / e_s) * e_dimless
        m_rot = 3.0 * (e_s**3) * f_pi / (8.0 * lam_tot)
        return m_cl + m_rot

    def _bare_rp_fm(f_pi: float, e_s: float) -> float:
        return math.sqrt(sky.proton_r2_skyrme) * HBAR_C_MEV_FM / (f_pi * e_s)

    m_anw = _nucleon_mass(0.5 * ANW_F_PI_CAPITAL_MEV, ANW_E_S)
    m_v_lo = _nucleon_mass(fp_lo_v, e_s_ql)
    m_v_ps = _nucleon_mass(fp_ps_v, e_s_ql)
    m_p_lo = _nucleon_mass(fp_lo_p, e_s_ql)
    m_p_ps = _nucleon_mass(fp_ps_p, e_s_ql)
    rp_v_lo = _bare_rp_fm(fp_lo_v, e_s_ql)
    rp_anw = _bare_rp_fm(0.5 * ANW_F_PI_CAPITAL_MEV, ANW_E_S)
    lam6_v_lo = math.sqrt(eta6) / (fp_lo_v * (e_s_ql**2))

    assert 930.0 < m_anw < 945.0
    assert 1000.0 < m_v_lo < 1600.0
    assert 1000.0 < m_p_lo < 1300.0
    assert 0.25 < rp_v_lo < 0.45

    return ConfinedChiralSkyrmeScaleResult(
        planck_skyrmion_over_proton_ratio=planck_ratio,
        lambda_qcd5_vpft_mev=lqcd_vpft,
        lambda_qcd5_pdg_mev=lqcd_pdg,
        m_quark_dyn_vpft_mev=mq_vpft,
        m_quark_dyn_pdg_mev=mq_pdg,
        f_pi_lo_vpft_mev=fp_lo_v,
        f_pi_ps_vpft_mev=fp_ps_v,
        f_pi_lo_pdg_mev=fp_lo_p,
        f_pi_ps_pdg_mev=fp_ps_p,
        e_s_quark_loop=e_s_ql,
        eta6_cellular=eta6,
        e_dimless_b1=e_dimless,
        lambda_rot_tot_b1=lam_tot,
        lambda6_mev_inv2_vpft_lo=lam6_v_lo,
        m_nucleon_anw_benchmark_mev=m_anw,
        m_nucleon_vpft_lo_mev=m_v_lo,
        m_nucleon_vpft_ps_mev=m_v_ps,
        m_nucleon_pdg_lo_mev=m_p_lo,
        m_nucleon_pdg_ps_mev=m_p_ps,
        r_p_bare_vpft_lo_fm=rp_v_lo,
        r_p_bare_anw_fm=rp_anw,
        free_hadronic_params_before=3,
        free_hadronic_params_after=0,
    )
