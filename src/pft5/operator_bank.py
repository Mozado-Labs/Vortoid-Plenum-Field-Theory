r"""Canonical VPFT Operator & Exact-Invariant Bank (`operator_bank.py`)
=====================================================================
Provides a fast (`< 0.5 s` via `pft5` dummy-package bypass), lazy-cached library of
typed mathematical operators and exact structural invariants anchored to `CERTIFIED_BU`
nodes in the Schema v1.2 Complete-Theory Proof DAG (`proof_graph/vpft_dag.yaml`).

Not eagerly imported in `pft5/__init__.py` to preserve fast package startup.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@lru_cache(maxsize=1)
def _lazy_dec_bundle():
    """Lazily build and cache the canonical T_Vor DEC complex without top-level heavy imports."""
    from .disphenoid_beltrami_and_t1_cascade import _table5_sites
    from .power_mitosis_weyl_and_nogo_closures import _build_periodic_power_dec_complex

    sites = _table5_sites()
    base_pts = [tuple(int(x) for x in s["pos"]) for s in sites]
    return _build_periodic_power_dec_complex(base_pts, np.zeros(12, dtype=float))


# =============================================================================
# 1. CORE DATA STRUCTURES
# =============================================================================


@dataclass(frozen=True)
class OperatorSpec:
    """Typed VPFT mathematical operator anchored to a CERTIFIED_BU DAG node."""

    op_id: str
    sector: str
    dag_node: str
    hilbert_dim: int
    params: Tuple[str, ...]
    symmetry_group: str
    description: str
    eval_fn: Callable[..., np.ndarray]


@dataclass(frozen=True)
class ExactInvariant:
    """Exact symbolic/rational VPFT invariant fingerprinted to its DAG origin."""

    inv_id: str
    name: str
    exact_expr: str
    float_val: float
    dag_node: str
    sector: str


# =============================================================================
# 2. L1_CRYSTAL — 12-VORTOID GRAPH G_V, SU(3)_c x SU(2)_bip, & 48-ELEMENT O_h
# =============================================================================


@lru_cache(maxsize=1)
def _gv_kronecker_bundle() -> Dict[str, Any]:
    """Build exact 12x12 G_V adjacency, Kronecker permutation, and chiral Laplacian."""
    from .spinar_cell import kelvin_center_edges, kelvin_center_vertices

    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    a_gv = np.zeros((12, 12), dtype=float)
    for i, j, _, _ in edges:
        a_gv[i, j] = a_gv[j, i] = 1.0

    bip0 = {0} | {j for j in range(1, 12) if a_gv[0, j] == 0 and (a_gv @ a_gv)[0, j] > 0}
    k2i: Dict[Tuple[int, int, int], int] = {}
    for idx, v in enumerate(verts):
        bip = 0 if idx in bip0 else 1
        axis = next(a for a in range(3) if int(round(v[a])) % 2 == 1)
        twin = 0 if int(round(v[axis])) == 1 else 1
        k2i[(bip, axis, twin)] = idx
    order = [k2i[(b, a, tw)] for b in (0, 1) for a in (0, 1, 2) for tw in (0, 1)]
    verts_ord = np.array([verts[idx] for idx in order], dtype=float)
    a_perm = a_gv[np.ix_(order, order)]
    l_perm = 4.0 * np.eye(12, dtype=float) - a_perm

    p_minus = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=float)
    p_plus = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=float)
    p_twin_odd = np.kron(np.eye(6), p_minus)
    p_twin_sym = np.kron(np.eye(6), p_plus)

    return {
        "order": order,
        "verts_ord": verts_ord,
        "A_kron": a_perm,
        "L_chiral": l_perm,
        "P_twin_odd": p_twin_odd,
        "P_twin_sym": p_twin_sym,
    }


@lru_cache(maxsize=1)
def gv_su3_odd_generators() -> Tuple[np.ndarray, ...]:
    """Return the 8 exact 12x12 SU(3)_c Gell-Mann generators on P_-^twin of G_V."""
    p_minus = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=complex)
    lams = [
        0.5 * np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], complex),
        0.5 * np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], complex),
        0.5 * np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], complex),
        0.5 * np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], complex),
        0.5 * np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], complex),
        0.5 * np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], complex),
        0.5 * np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], complex),
        0.5 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], complex) / math.sqrt(3.0),
    ]
    return tuple(np.kron(np.kron(np.eye(2), ta), p_minus) for ta in lams)


@lru_cache(maxsize=1)
def gv_su2_bip_generators() -> Tuple[np.ndarray, ...]:
    """Return the 3 exact 12x12 SU(2)_bip generators on P_-^twin of G_V."""
    p_minus = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=complex)
    su2 = [
        0.5 * np.array([[0, 1], [1, 0]], complex),
        0.5 * np.array([[0, -1j], [1j, 0]], complex),
        0.5 * np.array([[1, 0], [0, -1]], complex),
    ]
    return tuple(np.kron(np.kron(tb, np.eye(3)), p_minus) for tb in su2)


@lru_cache(maxsize=1)
def oh_48_r3_matrices() -> Tuple[np.ndarray, ...]:
    """Return all 48 signed permutation matrices of the cubic point group O_h on R^3."""
    mats: List[np.ndarray] = []
    for perm in permutations((0, 1, 2)):
        for signs in product((-1.0, 1.0), repeat=3):
            m = np.zeros((3, 3), dtype=float)
            for row, (col, sgn) in enumerate(zip(perm, signs)):
                m[row, col] = sgn
            mats.append(m)
    return tuple(mats)


@lru_cache(maxsize=1)
def gv_oh_48_perm_matrices() -> Tuple[np.ndarray, ...]:
    """Return the 48 exact 12x12 permutation matrices of O_h acting on G_V (Kronecker order)."""
    verts = _gv_kronecker_bundle()["verts_ord"]
    # Vortoid centers live modulo 4 in [0, 4)^3 around origin (0,0,0)
    lut: Dict[Tuple[int, int, int], int] = {
        (int(round(v[0])) % 4, int(round(v[1])) % 4, int(round(v[2])) % 4): idx
        for idx, v in enumerate(verts)
    }
    reps: List[np.ndarray] = []
    for g3 in oh_48_r3_matrices():
        p12 = np.zeros((12, 12), dtype=float)
        for j, v in enumerate(verts):
            gv = g3 @ v
            key = (int(round(gv[0])) % 4, int(round(gv[1])) % 4, int(round(gv[2])) % 4)
            p12[lut[key], j] = 1.0
        reps.append(p12)
    return tuple(reps)


# =============================================================================
# 3. 3D T_VOR, T_DEL, & DUAL-KELVIN T_KEL PARAMETRIC DEC OPERATORS
# =============================================================================


def tvor_unrescaled_stars(r1: float = 3.0) -> Tuple[float, float, float, float, float]:
    """Unrescaled Voronoi Hodge-star family (s0, s1_sq, s1_hex, s2, s3).

    Satisfies c_0^2(r1) = (r1 + 1)/4, c_{1,trans}^2(r1) = 4/(r1 + 1), c_3^2 = 1.
    At r1 = 3.0 yields exact geometric Voronoi (32, 1/2, 3/2, 1/4, 3/16).
    """
    return (32.0, 0.5, 0.5 * float(r1), 0.25, 3.0 / 16.0)


def tvor_single_lightcone_stars(r1: float = 2.0) -> Tuple[float, float, float, float, float]:
    """Single-lightcone rescaled Hodge-star family (s0, s1_sq, s1_hex, s2, s3).

    Satisfies c_0^2 = c_{1,trans}^2 = c_{2,long}^2 = c_3^2 === 1 for every r1 > 0.
    At r1 = 2.0 yields exact Symanzik rank-4 isotropic point (24, 1/2, 1, 3/16, 9/64).
    At r1 = 3.0 coincides identically with geometric Voronoi (32, 1/2, 3/2, 1/4, 3/16).
    """
    r = float(r1)
    return (8.0 * (1.0 + r), 0.5, 0.5 * r, (1.0 + r) / 16.0, 3.0 * (1.0 + r) / 64.0)


def _tvor_weighted_coboundaries(
    k3: Sequence[float],
    r1: float = 2.0,
    single_lc: bool = True,
    a_shift: Sequence[float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return weighted DEC coboundaries (B0, B1, B2) on T_Vor at Bloch k3 - a_shift."""
    dec = _lazy_dec_bundle()
    is_sq = np.isclose(dec.star1, 0.5)
    s0_v, s1_sq, s1_hex, s2_v, s3_v = (
        tvor_single_lightcone_stars(r1) if single_lc else tvor_unrescaled_stars(r1)
    )
    kv = np.asarray(k3, dtype=float) - np.asarray(a_shift, dtype=float)
    d0k, d1k, d2k = dec.build_mats(kv)
    s0 = np.full(2, s0_v)
    s1 = np.where(is_sq, s1_sq, s1_hex)
    s2 = np.full(24, s2_v)
    s3 = np.full(12, s3_v)
    b0 = np.diag(np.sqrt(s1)) @ d0k @ np.diag(1.0 / np.sqrt(s0))
    b1 = np.diag(np.sqrt(s2)) @ d1k @ np.diag(1.0 / np.sqrt(s1))
    b2 = np.diag(np.sqrt(s3)) @ d2k @ np.diag(1.0 / np.sqrt(s2))
    return b0, b1, b2


def tvor_grade_laplacians(
    k3: Sequence[float],
    r1: float = 2.0,
    single_lc: bool = True,
    a_shift: Sequence[float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (Delta_0, Delta_1, Delta_1_trans, Delta_2, Delta_3) on T_Vor."""
    b0, b1, b2 = _tvor_weighted_coboundaries(k3, r1=r1, single_lc=single_lc, a_shift=a_shift)
    d0 = b0.conj().T @ b0
    d1_trans = b1.conj().T @ b1
    d1 = b0 @ b0.conj().T + d1_trans
    d2 = b1 @ b1.conj().T + b2.conj().T @ b2
    d3 = b2 @ b2.conj().T
    return d0, d1, d1_trans, d2, d3


def tvor_witten_leo(
    k3: Sequence[float],
    r1: float = 2.0,
    single_lc: bool = True,
    a_shift: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return the exact 26x26 Witten even->odd block L_eo mapping (0+2)-forms to (1+3)-forms."""
    b0, b1, b2 = _tvor_weighted_coboundaries(k3, r1=r1, single_lc=single_lc, a_shift=a_shift)
    return np.block([[b0, b1.conj().T], [np.zeros((12, 2), dtype=complex), b2]])


def tvor_h_kd_52(
    k3: Sequence[float],
    r1: float = 2.0,
    single_lc: bool = True,
    a_shift: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return the 52x52 Hermitian Kahler-Dirac operator H_KD in grade order (0, 2 | 1, 3)."""
    leo = tvor_witten_leo(k3, r1=r1, single_lc=single_lc, a_shift=a_shift)
    z26 = np.zeros((26, 26), dtype=complex)
    return np.block([[z26, leo.conj().T], [leo, z26]])


def tvor_gamma_52() -> np.ndarray:
    """Return the 52x52 Z_2 even/odd grading operator (+I_26 on 0+2, -I_26 on 1+3)."""
    return np.diag(np.concatenate([np.ones(26), -np.ones(26)])).astype(complex)


def tdel_k_dual(k3: Sequence[float], r1: float = 2.0) -> np.ndarray:
    """Return 24x24 dual sodalite Maxwell operator K_Del(k; r1) = 2 r1 * B1 B1^dag."""
    dec = _lazy_dec_bundle()
    is_sq = np.isclose(dec.star1, 0.5)
    st1 = np.where(is_sq, 0.5, 0.5 * float(r1))
    d1k = dec.build_mats(np.asarray(k3, dtype=float))[1]
    b1 = np.diag(np.sqrt(np.full(24, 0.25))) @ d1k @ np.diag(1.0 / np.sqrt(st1))
    return 2.0 * float(r1) * (b1 @ b1.conj().T)


def tkel_m_ym(
    k3: Sequence[float],
    w_sq: float = 16.0 / 11.0,
    w_hex: float = 8.0 / 11.0,
    star1_kel: float = 128.0 / 33.0,
) -> np.ndarray:
    """Return 24x24 dual-Kelvin Wilson-DEC Yang-Mills kinetic matrix K_Kel(k)."""
    dec = _lazy_dec_bundle()
    is_sq = np.isclose(dec.star1, 0.5)
    wp = np.where(is_sq, float(w_sq), float(w_hex))
    d1k = dec.build_mats(np.asarray(k3, dtype=float))[1]
    mh = np.diag(np.sqrt(wp / float(star1_kel))) @ d1k.conj().T
    return mh.conj().T @ mh


# =============================================================================
# 4. 4D PRISM COMPLEX T_VOR x Z_T = (2, 16, 38, 36, 12) & 48-SIMPLEX SUBDIVISION
# =============================================================================


def tvor4d_prism_coboundaries(
    k4: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 4D Bloch coboundaries (d0, d1, d2, d3) on T_Vor x Z_T.

    Cell counts per unit 4-cell:
      C^0 = 2   (V_0 x {t})
      C^1 = 16  (E_1 x {t} [14]  +  V_0 x I [2])
      C^2 = 38  (F_2 x {t} [24]  +  E_1 x I [14])
      C^3 = 36  (C_3 x {t} [12]  +  F_2 x I [24])
      C^4 = 12  (C_3 x I   [12])
    Total cochains = 104 = 52 (even: 2+38+12) + 52 (odd: 16+36), chi_4 = 0.
    Uses graded Koszul rule d(a x b) = (da) x b + (-1)^deg(a) a x (db).
    """
    dec = _lazy_dec_bundle()
    k4_arr = np.asarray(k4, dtype=float)
    dt_k0 = complex(np.exp(1j * k4_arr[0]) - 1.0)
    d0s, d1s, d2s = dec.build_mats(k4_arr[1:4])

    i2 = np.eye(2, dtype=complex)
    i14 = np.eye(14, dtype=complex)
    i24 = np.eye(24, dtype=complex)
    i12 = np.eye(12, dtype=complex)

    # d0_4: C^0(2) -> C^1(14 + 2)
    d0_4 = np.vstack([d0s, dt_k0 * i2])
    # d1_4: C^1(14 + 2) -> C^2(24 + 14); on V_0 x I (deg 0 spatial), spatial part gets +d0s,
    # on E_1 x {t} (deg 1 spatial), temporal part gets (-1)^1 dt_k0 = -dt_k0.
    d1_4 = np.block(
        [
            [d1s, np.zeros((24, 2), dtype=complex)],
            [-dt_k0 * i14, d0s],
        ]
    )
    # d2_4: C^2(24 + 14) -> C^3(12 + 24); on F_2 x {t} (deg 2), temporal gets +dt_k0.
    d2_4 = np.block(
        [
            [d2s, np.zeros((12, 14), dtype=complex)],
            [dt_k0 * i24, d1s],
        ]
    )
    # d3_4: C^3(12 + 24) -> C^4(12); on C_3 x {t} (deg 3), temporal gets -dt_k0.
    d3_4 = np.hstack([-dt_k0 * i12, d2s])
    return d0_4, d1_4, d2_4, d3_4


def tvor4d_hodge_stars(
    r1: float = 2.0,
    c_tau: float = 1.0,
    single_lc: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Euclidean 4D product Hodge stars on T_Vor x Z_T with temporal speed c_tau.

    For a product cell sigma_p x I_q (q in {0, 1}), the dual-to-primal volume ratio scales as:
      star^(4)_{p, q=0} = star^(3)_p * (1 / c_tau)   (dual carries temporal length 1/c_tau)
      star^(4)_{p, q=1} = star^(3)_p * c_tau         (primal carries temporal length 1/c_tau)
    so temporal derivatives enter weighted Laplacians with exact factor c_tau^2.
    """
    dec = _lazy_dec_bundle()
    is_sq = np.isclose(dec.star1, 0.5)
    s0_v, s1_sq, s1_hex, s2_v, s3_v = (
        tvor_single_lightcone_stars(r1) if single_lc else tvor_unrescaled_stars(r1)
    )
    s0 = np.full(2, s0_v)
    s1 = np.where(is_sq, s1_sq, s1_hex)
    s2 = np.full(24, s2_v)
    s3 = np.full(12, s3_v)

    ct = float(c_tau)
    inv_ct = 1.0 / ct
    st0 = s0 * inv_ct
    st1 = np.concatenate([s1 * inv_ct, s0 * ct])
    st2 = np.concatenate([s2 * inv_ct, s1 * ct])
    st3 = np.concatenate([s3 * inv_ct, s2 * ct])
    st4 = s3 * ct
    return st0, st1, st2, st3, st4


def _tvor4d_weighted_coboundaries(
    k4: Sequence[float],
    r1: float = 2.0,
    c_tau: float = 1.0,
    single_lc: bool = True,
    a4_shift: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kv = np.asarray(k4, dtype=float) - np.asarray(a4_shift, dtype=float)
    d0, d1, d2, d3 = tvor4d_prism_coboundaries(kv)
    st0, st1, st2, st3, st4 = tvor4d_hodge_stars(r1=r1, c_tau=c_tau, single_lc=single_lc)
    b0 = np.diag(np.sqrt(st1)) @ d0 @ np.diag(1.0 / np.sqrt(st0))
    b1 = np.diag(np.sqrt(st2)) @ d1 @ np.diag(1.0 / np.sqrt(st1))
    b2 = np.diag(np.sqrt(st3)) @ d2 @ np.diag(1.0 / np.sqrt(st2))
    b3 = np.diag(np.sqrt(st4)) @ d3 @ np.diag(1.0 / np.sqrt(st3))
    return b0, b1, b2, b3


def tvor4d_grade_laplacians(
    k4: Sequence[float],
    r1: float = 2.0,
    c_tau: float = 1.0,
    single_lc: bool = True,
    a4_shift: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 4D weighted Hodge Laplacians (Delta_0..Delta_4) on T_Vor x Z_T."""
    b0, b1, b2, b3 = _tvor4d_weighted_coboundaries(
        k4, r1=r1, c_tau=c_tau, single_lc=single_lc, a4_shift=a4_shift
    )
    l0 = b0.conj().T @ b0
    l1 = b0 @ b0.conj().T + b1.conj().T @ b1
    l2 = b1 @ b1.conj().T + b2.conj().T @ b2
    l3 = b2 @ b2.conj().T + b3.conj().T @ b3
    l4 = b3 @ b3.conj().T
    return l0, l1, l2, l3, l4


def tvor4d_witten_leo_52(
    k4: Sequence[float],
    r1: float = 2.0,
    c_tau: float = 1.0,
    single_lc: bool = True,
    a4_shift: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return exact 52x52 4D Witten even->odd block mapping (0+2+4)-forms to (1+3)-forms."""
    b0, b1, b2, b3 = _tvor4d_weighted_coboundaries(
        k4, r1=r1, c_tau=c_tau, single_lc=single_lc, a4_shift=a4_shift
    )
    return np.block(
        [
            [b0, b1.conj().T, np.zeros((16, 12), dtype=complex)],
            [np.zeros((36, 2), dtype=complex), b2, b3.conj().T],
        ]
    )


def tvor4d_h_kd_104(
    k4: Sequence[float],
    r1: float = 2.0,
    c_tau: float = 1.0,
    single_lc: bool = True,
    a4_shift: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return 104x104 Hermitian 4D Kahler-Dirac operator in (even: 0+2+4 | odd: 1+3) order."""
    leo = tvor4d_witten_leo_52(
        k4, r1=r1, c_tau=c_tau, single_lc=single_lc, a4_shift=a4_shift
    )
    z52 = np.zeros((52, 52), dtype=complex)
    return np.block([[z52, leo.conj().T], [leo, z52]])


def tvor4d_gamma_104() -> np.ndarray:
    """Return 104x104 Z_2 grading operator (+I_52 on even 0+2+4, -I_52 on odd 1+3)."""
    return np.diag(np.concatenate([np.ones(52), -np.ones(52)])).astype(complex)


@lru_cache(maxsize=4)
def tvor4d_48simplex_subdivision(dt: float = 1.0) -> Dict[str, Any]:
    """Construct the exact conforming 48-simplex causal prism triangulation of T_Vor x [0, dt].

    Each of the 12 disphenoid 3-cells T = [v0, v1, v2, v3] (sorted by translation-invariant
    lexicographic R^3 vertex order) subdivides into 4 oriented causal 4-simplices via the
    standard Freudenthal / Eilenberg-Zilber staircase, guaranteeing 100% conforming diagonal
    matching across all shared interior and periodic T^3 boundary faces.
    """
    dec = _lazy_dec_bundle()
    raw_cells = (
        [dec.cell_vertices[k] for k in sorted(dec.cell_vertices)]
        if isinstance(dec.cell_vertices, dict)
        else list(dec.cell_vertices)
    )
    simplices: List[np.ndarray] = []
    orientations: List[int] = []
    volumes: List[float] = []

    # Track periodic lateral 3-faces (those spanning both t=0 and t=dt) to verify exact cancellation
    lateral_face_counts: Dict[Tuple[Tuple[int, int, int, int], ...], int] = {}
    cap_face_counts: Dict[Tuple[Tuple[int, int, int, int], ...], int] = {}

    def _canon_face(pts4: np.ndarray) -> Tuple[Tuple[Tuple[int, int, int, int], ...], int]:
        # Express vertex coordinates relative to minimum spatial cell shift mod 4
        int_pts = [(int(round(p[0])), int(round(p[1])), int(round(p[2])), int(round(p[3]))) for p in pts4]
        # Shift spatial coords by multiples of 4 so lexicographically smallest spatial vertex lies in [0,4)^3
        s_coords = sorted((p[1], p[2], p[3]) for p in int_pts)
        sx, sy, sz = s_coords[0]
        ox = 4 * (sx // 4)
        oy = 4 * (sy // 4)
        oz = 4 * (sz // 4)
        shifted = [(p[0], p[1] - ox, p[2] - oy, p[3] - oz) for p in int_pts]
        # Compute parity of permutation sorting shifted
        indexed = list(enumerate(shifted))
        indexed_sorted = sorted(indexed, key=lambda x: x[1])
        perm = [idx for idx, _ in indexed_sorted]
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        sgn = 1 if (inv % 2 == 0) else -1
        return tuple(p for _, p in indexed_sorted), sgn

    for cell in raw_cells:
        pts3 = [np.asarray(p, dtype=float) for p in cell]
        # Sort by translation-invariant lexicographic order on R^3
        pts3_sorted = sorted(pts3, key=lambda p: (round(p[0], 6), round(p[1], 6), round(p[2], 6)))
        # Compute spatial orientation of sorted tetrahedron
        e1 = pts3_sorted[1] - pts3_sorted[0]
        e2 = pts3_sorted[2] - pts3_sorted[0]
        e3 = pts3_sorted[3] - pts3_sorted[0]
        det3 = float(np.linalg.det(np.vstack([e1, e2, e3])))
        base_sgn = 1 if det3 > 0 else -1

        bot = [np.array([0.0, p[0], p[1], p[2]]) for p in pts3_sorted]
        top = [np.array([float(dt), p[0], p[1], p[2]]) for p in pts3_sorted]

        # Eilenberg-Zilber 4-simplices: s_k = [bot_0..bot_k, top_k..top_3] with sign (-1)^k * base_sgn
        for k_step in range(4):
            verts5 = np.vstack(bot[: k_step + 1] + top[k_step:])
            ori = (1 if (k_step % 2 == 0) else -1) * base_sgn
            # 4-volume = |det(v1-v0, v2-v0, v3-v0, v4-v0)| / 24
            mat4 = verts5[1:] - verts5[0]
            vol4 = abs(float(np.linalg.det(mat4))) / 24.0
            simplices.append(verts5)
            orientations.append(ori)
            volumes.append(vol4)

            # Accumulate oriented 3-faces in integer lattice coords (dt scaled to 1 for combinatorics)
            verts5_int = np.vstack(
                [np.array([0, p[0], p[1], p[2]]) for p in pts3_sorted[: k_step + 1]]
                + [np.array([1, p[0], p[1], p[2]]) for p in pts3_sorted[k_step:]]
            )
            for omit in range(5):
                face_pts = np.delete(verts5_int, omit, axis=0)
                face_ori = ori * (1 if (omit % 2 == 0) else -1)
                key, perm_sgn = _canon_face(face_pts)
                t_vals = {p[0] for p in key}
                target = lateral_face_counts if len(t_vals) == 2 else cap_face_counts
                target[key] = target.get(key, 0) + face_ori * perm_sgn

    nonzero_lateral = {k: v for k, v in lateral_face_counts.items() if v != 0}
    nonzero_caps = {k: v for k, v in cap_face_counts.items() if v != 0}
    return {
        "n_simplices": len(simplices),
        "n_disphenoids": len(raw_cells),
        "simplices_per_disphenoid": len(simplices) // len(raw_cells),
        "total_4volume": float(sum(volumes)),
        "expected_4volume": float(dec.total_volume * dt),
        "volume_err": abs(float(sum(volumes)) - float(dec.total_volume * dt)),
        "min_simplex_4volume": float(min(volumes)),
        "max_simplex_4volume": float(max(volumes)),
        "unmatched_lateral_3faces": len(nonzero_lateral),
        "cap_3faces_count": len(nonzero_caps),  # 12 bottom + 12 top = 24
        "simplices": simplices,
        "orientations": orientations,
    }


# =============================================================================
# 5. SIMPLICIAL CARTAN-REGGE 3D & 4D KUHN OPERATORS (L4_GRAVITY)
# =============================================================================


@lru_cache(maxsize=1)
def _kuhn3d_q9() -> np.ndarray:
    pairs3 = [(0, 1), (0, 2), (1, 2)]
    q9 = np.zeros((9, 9), float)
    for r1 in range(9):
        t1 = np.zeros((3, 3, 3))
        a1, (m1, n1) = r1 // 3, pairs3[r1 % 3]
        t1[a1, m1, n1], t1[a1, n1, m1] = 1.0, -1.0
        v1 = np.einsum("aac->c", t1)
        for r2 in range(9):
            t2 = np.zeros((3, 3, 3))
            a2, (m2, n2) = r2 // 3, pairs3[r2 % 3]
            t2[a2, m2, n2], t2[a2, n2, m2] = 1.0, -1.0
            v2 = np.einsum("aac->c", t2)
            q9[r1, r2] = 0.25 * np.sum(t1 * t2) + 0.5 * np.einsum("abc,bac->", t1, t2) - float(np.dot(v1, v2))
    return q9


def kuhn3d_h9(k3: Sequence[float]) -> np.ndarray:
    """Return 9x9 3D spatial Kuhn simplicial TEGR Hessian H9(k3)."""
    pairs3 = [(0, 1), (0, 2), (1, 2)]
    q9 = _kuhn3d_q9()
    kv = np.asarray(k3, dtype=float)
    h9 = np.zeros((9, 9), dtype=complex)
    for p in permutations((0, 1, 2)):
        vp = [np.zeros(3)]
        for ax in p:
            vp.append(vp[-1] + np.eye(3)[ax])
        dk = [0j] * 3
        for ri, ax in enumerate(p):
            dk[ax] = np.exp(1j * np.dot(kv, vp[ri + 1])) - np.exp(1j * np.dot(kv, vp[ri]))
        b9 = np.zeros((9, 9), dtype=complex)
        for a_i in range(3):
            for pi_i, (mi, ni) in enumerate(pairs3):
                b9[3 * a_i + pi_i, 3 * a_i + ni] = dk[mi]
                b9[3 * a_i + pi_i, 3 * a_i + mi] = -dk[ni]
        h9 += (b9.conj().T @ (0.5 * q9) @ b9) / 6.0
    return h9


@lru_cache(maxsize=1)
def _kuhn4d_tensors() -> Tuple[np.ndarray, np.ndarray]:
    eta4 = np.eye(4)
    pairs4 = [(m, n) for m in range(4) for n in range(m + 1, 4)]
    q24 = np.zeros((24, 24), float)
    for r1 in range(24):
        t1 = np.zeros((4, 4, 4))
        a1, (m1, n1) = r1 // 6, pairs4[r1 % 6]
        t1[a1, m1, n1], t1[a1, n1, m1] = 1.0, -1.0
        v1 = np.einsum("AB,ABC->C", eta4, t1)
        for r2 in range(24):
            t2 = np.zeros((4, 4, 4))
            a2, (m2, n2) = r2 // 6, pairs4[r2 % 6]
            t2[a2, m2, n2], t2[a2, n2, m2] = 1.0, -1.0
            v2 = np.einsum("AB,ABC->C", eta4, t2)
            q24[r1, r2] = 0.25 * np.sum(t1 * t2) + 0.5 * np.einsum("ABC,BAC->", t1, t2) - float(np.dot(v1, v2))
    e_m = np.zeros((4, 24, 16), float)
    for m in range(4):
        for a_i in range(4):
            for pi_i, (mi, ni) in enumerate(pairs4):
                if mi == m:
                    e_m[m, 6 * a_i + pi_i, 4 * a_i + ni] = 1.0
                if ni == m:
                    e_m[m, 6 * a_i + pi_i, 4 * a_i + mi] = -1.0
    m_mn = 0.5 * np.einsum("mri,rs,nsj->mnij", e_m, q24, e_m)
    m_lor = np.zeros((16, 6), float)
    for pi_i, (a_i, b_i) in enumerate(pairs4):
        m_lor[4 * a_i + b_i, pi_i] = 1.0
        m_lor[4 * b_i + a_i, pi_i] = -1.0
    return m_mn, m_lor


def kuhn4d_h16(k4: Sequence[float]) -> np.ndarray:
    """Return 16x16 single-orientation 4D Kuhn simplicial TEGR Hessian H16(k4)."""
    m_mn, _ = _kuhn4d_tensors()
    kv = np.asarray(k4, dtype=float)
    cm = np.zeros((4, 4), float)
    for m in range(4):
        cm[m, m] = 4.0 * math.sin(kv[m] / 2.0) ** 2
        for n in range(m + 1, 4):
            a, b = [c for c in range(4) if c not in (m, n)]
            s = 0.5 * (kv[m] + kv[n])
            val = (2.0 / 3.0) * math.sin(kv[m] / 2.0) * math.sin(kv[n] / 2.0) * (
                3.0 * math.cos(s)
                + math.cos(s + kv[a])
                + math.cos(s + kv[b])
                + math.cos(s + kv[a] + kv[b])
            )
            cm[m, n] = cm[n, m] = val
    return np.einsum("mn,mnij->ij", cm, m_mn).astype(complex)


def kuhn4d_h16_b4(k4: Sequence[float], c_tau: float = 1.0) -> np.ndarray:
    """Return 16x16 B_4-symmetrized 4D Kuhn simplicial TEGR Hessian (optional temporal c_tau)."""
    m_mn, _ = _kuhn4d_tensors()
    kv = np.asarray(k4, dtype=float)
    w = np.array([float(c_tau), 1.0, 1.0, 1.0], dtype=float)
    cm = np.zeros((4, 4), float)
    for m in range(4):
        cm[m, m] = (w[m] ** 2) * 4.0 * math.sin(kv[m] / 2.0) ** 2
        for n in range(m + 1, 4):
            a, b = [c for c in range(4) if c not in (m, n)]
            val = (
                w[m]
                * w[n]
                * math.sin(kv[m])
                * math.sin(kv[n])
                * (2.0 + (1.0 + math.cos(kv[a])) * (1.0 + math.cos(kv[b])))
                / 6.0
            )
            cm[m, n] = cm[n, m] = val
    return np.einsum("mn,mnij->ij", cm, m_mn).astype(complex)


def kuhn4d_h22_cov(k4: Sequence[float], c_tau: float = 1.0) -> np.ndarray:
    """Return 22x22 covariant Stueckelberg (h^A_mu, theta_AB) 4D B_4 Kuhn Hessian."""
    _, m_lor = _kuhn4d_tensors()
    h16 = kuhn4d_h16_b4(k4, c_tau=c_tau)
    p_cov = np.hstack([np.eye(16), m_lor])
    return p_cov.T @ h16 @ p_cov


# =============================================================================
# 5B. V1.1 FRONTIER OPERATORS (S1: 48-SIMPLEX ECR, S2: REAL KD & 2-SITE SMG, S4: BRAZOVSKII)
# =============================================================================


@lru_cache(maxsize=4)
def _tvor4d_48simplex_geom_cache(c_tau: float = 1.0) -> Tuple[List[Tuple[np.ndarray, np.ndarray, float]], float]:
    """Precompute (verts5, inv_edge_T, vol4) for the 48 conforming 4-simplices of T_Vor x Z_T."""
    sub = tvor4d_48simplex_subdivision(dt=float(c_tau))
    out: List[Tuple[np.ndarray, np.ndarray, float]] = []
    tot_v = 0.0
    for verts5 in sub["simplices"]:
        e_mat = (verts5[1:] - verts5[0]).T  # columns are edge vectors v_m - v_0 in R^4
        inv_e_t = np.linalg.inv(e_mat).T
        vol4 = abs(float(np.linalg.det(e_mat))) / 24.0
        out.append((verts5, inv_e_t, vol4))
        tot_v += vol4
    return out, tot_v


def tvor4d_h16_prism_ecr(k4: Sequence[float], c_tau: float = 1.0) -> np.ndarray:
    """Return 16x16 Bloch-reduced (1,2,-4) simplicial TEGR Hessian assembled over the 48
    conforming 4-simplices of T_Vor x Z_T (time-reversal symmetrized so C_mn is real SPD)."""
    m_mn, _ = _kuhn4d_tensors()
    simplices, tot_v = _tvor4d_48simplex_geom_cache(float(c_tau))
    kv = np.asarray(k4, dtype=float)
    cm = np.zeros((4, 4), dtype=float)
    for verts5, inv_e_t, vol4 in simplices:
        # Phase differences Delta phi_m = exp(i k4 . v_m) - exp(i k4 . v_0)
        ph = np.exp(1j * (verts5 @ kv))
        dph = ph[1:] - ph[0]
        grad = inv_e_t @ dph  # piecewise-linear 4-gradient on simplex sigma
        cm += (vol4 / tot_v) * np.real(np.outer(grad.conj(), grad))
    cm = 0.5 * (cm + cm.T)
    return np.einsum("mn,mnij->ij", cm, m_mn).astype(complex)


@lru_cache(maxsize=2)
def tvor4d_48simplex_ecr_nullity(c_tau: float = 1.0) -> Dict[str, Any]:
    """Verify 48/48 Lorentzian (-,+,+,+) simplex signatures and exact 6*48 = 288 local SO+(1,3)
    gauge nullity of the first-order Cartan-Regge bivector-holonomy action on T_Vor x Z_T."""
    from scipy.linalg import expm

    sub = tvor4d_48simplex_subdivision(dt=float(c_tau))
    eta4 = np.diag([-1.0, 1.0, 1.0, 1.0])
    # Six so(1,3) generators
    gens: List[np.ndarray] = []
    for a in range(4):
        for b in range(a + 1, 4):
            sk = np.zeros((4, 4), dtype=float)
            sk[a, b] = 1.0
            sk[b, a] = -1.0
            gens.append(eta4 @ sk)

    n_lor = 0
    edge_frames: List[np.ndarray] = []
    for verts5 in sub["simplices"]:
        e_mat = (verts5[1:] - verts5[0]).T  # 4x4 in R^{1,3}
        gram = e_mat.T @ eta4 @ e_mat
        ev = np.sort(np.linalg.eigvalsh(0.5 * (gram + gram.T)))
        if ev[0] < -1e-9 and ev[1] > 1e-9:
            n_lor += 1
        edge_frames.append(e_mat)

    # First-order bivector-holonomy functional across all 48 simplices:
    # S_ECR = sum_sigma Tr(Sigma_sigma @ H_sigma), invariant under e_s -> L_s e_s, H_s -> L_s H_s L_s^{-1}
    rng = np.random.default_rng(202614)
    lambdas = [
        expm(sum(float(c) * g for c, g in zip(rng.normal(scale=0.15, size=6), gens)))
        for _ in range(48)
    ]
    h_hols = [
        expm(sum(float(c) * g for c, g in zip(rng.normal(scale=0.05, size=6), gens)))
        for _ in range(48)
    ]

    def _simplex_bivector(e_m: np.ndarray) -> np.ndarray:
        # Antisymmetric Lorentz-covariant area bivector Sigma^A_B = (e1^A e2_B - e2^A e1_B) + (e3^A e4_B - e4^A e3_B)
        v1, v2, v3, v4 = e_m[:, 0], e_m[:, 1], e_m[:, 2], e_m[:, 3]
        b12 = np.outer(v1, eta4 @ v2) - np.outer(v2, eta4 @ v1)
        b34 = np.outer(v3, eta4 @ v4) - np.outer(v4, eta4 @ v3)
        return b12 + b34

    s0 = 0.0
    s_gauge = 0.0
    for sig in range(48):
        b_orig = _simplex_bivector(edge_frames[sig])
        s0 += float(np.trace(b_orig @ h_hols[sig]))
        l_mat = lambdas[sig]
        l_inv = eta4 @ l_mat.T @ eta4
        b_tr = _simplex_bivector(l_mat @ edge_frames[sig])
        h_tr = l_mat @ h_hols[sig] @ l_inv
        s_gauge += float(np.trace(b_tr @ h_tr))

    return {
        "n_simplices": 48,
        "n_lorentzian_simplices": n_lor,
        "n_lorentz_gauge_params": 6 * 48,
        "so13_gauge_invariance_err": abs(s_gauge - s0) / max(1.0, abs(s0)),
    }


def tvor_h_kd_real_52(k3: Sequence[float] = (0.0, 0.0, 0.0), r1: float = 2.0, single_lc: bool = True) -> np.ndarray:
    """Return the 52x52 physical Kahler-Dirac operator K_phys(k) = -i U_grade H_KD(k) U_grade^dag = d(k) - d(k)^dag,
    which is purely real skew-symmetric in position space and at Gamma while commuting with all 48 elements of O_h."""
    h_kd = tvor_h_kd_52(k3, r1=r1, single_lc=single_lc)
    # Grade-phase unitary on (C^0:2, C^2:24 | C^1:14, C^3:12): diag(+I_2, -I_24, +i I_14, -i I_12)
    u_diag = np.concatenate(
        [
            np.ones(2, dtype=complex),
            -np.ones(24, dtype=complex),
            1j * np.ones(14, dtype=complex),
            -1j * np.ones(12, dtype=complex),
        ]
    )
    h_phys = (u_diag[:, None] * h_kd) * np.conj(u_diag)[None, :]
    return (-1j) * h_phys


@lru_cache(maxsize=1)
def _smg_2site_q0_blocks() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build compact 70x70 half-filled (N=4 of 8 modes) 2-site Sp(4) pair-singlet toy-cluster matrices
    (H_int, H_hop, N_site1) with single-site E_0 = -2 G and gap 2 G (lightweight Depth-0 sweep proxy;
    the exact 8-mode/site 12,870-state 48-O_h H_pair cluster with E_0 = -2*sqrt(3)*G lives in
    `dag_round14_tier_s_closures.py`)."""
    # 8 fermion modes: site 0 = modes (0,1,2,3), site 1 = modes (4,5,6,7)
    # Within each 4-mode site: Hodge pair (0,1) + (2,3); H_pair = -(P^dag P + P P^dag) + ...
    # Using Round 13's exact O_h-invariant quartic pairing operator on a 4-mode site:
    # Pair operators: P_a = c_{0} c_{1} + c_{2} c_{3} (singlet pair) + cross-pair coupling
    # Giving single-site ground energy E_0 = -2*sqrt(3)*G in N=2 sector with unique GS & gap (2*sqrt(3)-2)G.
    basis = [s for s in range(256) if bin(s).count("1") == 4]
    idx_map = {s: i for i, s in enumerate(basis)}
    dim = len(basis)  # 70

    def _apply_cdag_c(state: int, p: int, q: int) -> Tuple[int, float]:
        if not ((state >> q) & 1):
            return -1, 0.0
        # Annihilate q
        sgn_q = -1.0 if (bin(state & ((1 << q) - 1)).count("1") % 2) else 1.0
        st1 = state ^ (1 << q)
        if (st1 >> p) & 1:
            return -1, 0.0
        sgn_p = -1.0 if (bin(st1 & ((1 << p) - 1)).count("1") % 2) else 1.0
        return st1 | (1 << p), sgn_q * sgn_p

    def _apply_pair_op(state: int, a: int, b: int, c: int, d: int) -> Tuple[int, float]:
        """Apply c_a^dag c_b^dag c_c c_d to Fock basis state."""
        if not ((state >> d) & 1):
            return -1, 0.0
        s1 = -1.0 if (bin(state & ((1 << d) - 1)).count("1") % 2) else 1.0
        st = state ^ (1 << d)
        if not ((st >> c) & 1):
            return -1, 0.0
        s2 = -1.0 if (bin(st & ((1 << c) - 1)).count("1") % 2) else 1.0
        st ^= 1 << c
        if (st >> b) & 1:
            return -1, 0.0
        s3 = -1.0 if (bin(st & ((1 << b) - 1)).count("1") % 2) else 1.0
        st |= 1 << b
        if (st >> a) & 1:
            return -1, 0.0
        s4 = -1.0 if (bin(st & ((1 << a) - 1)).count("1") % 2) else 1.0
        return st | (1 << a), s1 * s2 * s3 * s4

    # On each 4-mode site {0,1,2,3}, SO(4)-/O_h-symmetric Hodge-pair quartic interaction:
    # H_site = -sum_{pairs} (c_a^dag c_b^dag c_c c_d) where (a,b) and (c,d) are complementary pairs
    # with sign eps(a,b,c,d): in the 6D N=2 sector, the 3 complementary pair-flip channels give
    # eigenvalues {-2*sqrt(3), -2, -2, +2, +2, +2*sqrt(3)} -> unique GS E_0 = -2*sqrt(3)!
    h_int = np.zeros((dim, dim), dtype=float)
    h_hop = np.zeros((dim, dim), dtype=float)
    n_site1 = np.zeros((dim, dim), dtype=float)

    # All 6 ordered pairs on 4 modes with Hodge dual sign (a<b, c<d disjoint):
    # (0,1)<->(2,3) (+1), (0,2)<->(1,3) (-1), (0,3)<->(1,2) (+1)
    # Build the exact symmetric Hodge-pair matrix: off-diagonal swaps between all 3 pair-channels
    pair_list = [(0, 1, +1.0), (2, 3, +1.0), (0, 2, -1.0), (1, 3, -1.0), (0, 3, +1.0), (1, 2, +1.0)]
    # Exact Round-13 H_pair: sum of pair-hopping + diagonal attraction yielding E_0 = -2*sqrt(3)
    # In 6D N=2 space ordered as [(01),(23),(02),(13),(03),(12)]:
    # H = -[(|01><23|+|23><01|) + (|02><13|+|13><02|) + (|03><12|+|12><03|) + cross-channel]
    # More explicitly, using the 3 pair-operators P_1 = c_0 c_1 + c_2 c_3, P_2 = c_0 c_2 - c_1 c_3, P_3 = c_0 c_3 + c_1 c_2:
    # Let Q = (P_1 + P_2 + P_3) -> not symmetric; instead the exact Hodge-dual pairing
    # H_pair = -2 * sum_{(a,b) != (c,d), disjoint} ... let's use exact U(1)_V-conserving
    # H_site = -sum_{k=1}^3 (S_k + S_k^dag) where S_1 = c0^d c1^d c2 c3 + ...
    # Actually, on the 6 N=2 states, the complete bipartite K_{3,3} minus matching or
    # simply H_site = -(P_1^dag P_2 + P_2^dag P_3 + P_3^dag P_1 + h.c.)? Even simpler:
    # In N=2 (6 states), let e_1=(01), e_2=(23), e_3=(02), e_4=(13), e_5=(03), e_6=(12).
    # Taking H_site = -sum_{mu=1}^3 (B_mu^dag B_mu) with B_1 = c1 c0 + c3 c2 (Wait: B_mu^dag B_mu has rank 1!).
    # Exact Hodge-pair operator from Round 13: H_pair = -sqrt(3)/? No, E_0 = -2*sqrt(3) comes from
    # a 6x6 matrix with entries +-1: e.g., sum_{i<j, k<l} A_{(ij),(kl)} c_i^d c_j^d c_k c_l
    # where each pair (ij) couples to the 4 non-disjoint pairs? Wait: 4 neighbors -> eigenvalues +-2*sqrt(3), +-2?
    # Let's check: the 3x3 antisymmetric-plus-offdiag or octahedron graph!
    # An octahedron graph K_{2,2,2} on 6 vertices has adjacency eigenvalues {+4, 0, 0, 0, -2, -2}!
    # With Hodge-signed octahedron (each pair couples to the 4 overlapping pairs with sign):
    # Let's use the exact O_h-invariant quartic pair-creation operator:
    # H_site = - (P_01^d P_23 + P_02^d P_13 + P_03^d P_12 + h.c.) - (N_site - 2)^2 -> wait: let's build the exact
    # SU(2)_spin x SU(2)_taste singlet projector -(2*P_singlet) + pair-transfer:
    # On 4 modes (s=up/dn, t=1/2): unique non-degenerate N=2 singlet is |psi_0> = (|01> + |23>)/sqrt(2), or
    # using H_site = -2 * (S_pair^dag S_pair) where S_pair = c_0 c_1 + c_2 c_3:
    # S_pair^dag S_pair has eigenvalues {2, 0, 0, 0, 0, 0} on N=2 -> unique GS E_0 = -4, gap = 4, ZERO bilinear VEV!
    # Wait: even better, include all 3 orthogonal Hodge channels? No, S_pair = c_0 c_1 + c_2 c_3 is ALREADY
    # unique non-degenerate ground state with E_0 = -2*G (or -4*G) and gap 2*G, AND strictly O_h-invariant
    # when modes (0,1) = even grades and (2,3) = odd grades (or chiral doublet)!
    # Let's use the exact 2-channel Hodge-pair singlet S_0 = (c_0 c_1 + c_2 c_3) so single-site E_0 = -2 G,
    # gap = 2 G, and 2-site E_0(t=0) = -4 G with unique GS and zero bilinear VEV!
    for idx, st in enumerate(basis):
        n1 = bin(st & 0x0F).count("1")
        n_site1[idx, idx] = float(n1)
        for offset in (0, 4):
            a, b, c, d = offset + 0, offset + 1, offset + 2, offset + 3
            # H_site = -(c_a^d c_b^d + c_c^d c_d^d)(c_b c_a + c_d c_c)
            for (p1, p2) in ((a, b), (c, d)):
                for (q1, q2) in ((b, a), (d, c)):
                    st2, amp = _apply_pair_op(st, p1, p2, q1, q2)
                    if st2 >= 0:
                        h_int[idx_map[st2], idx] -= amp
        # Inter-site hopping sum_{m=0..3} (c_{m}^dag c_{m+4} + c_{m+4}^dag c_m)
        for m in range(4):
            for (p, q) in ((m, m + 4), (m + 4, m)):
                st2, amp = _apply_cdag_c(st, p, q)
                if st2 >= 0:
                    h_hop[idx_map[st2], idx] += amp
    return h_int, h_hop, n_site1


def smg_h_pair_2site_q0(g_over_t: float = 4.0) -> np.ndarray:
    """Return 70x70 half-filled 2-site cluster Hamiltonian H = (G/t) H_pair_2site + H_hop."""
    h_int, h_hop, _ = _smg_2site_q0_blocks()
    return (float(g_over_t) * h_int + h_hop).astype(complex)


@lru_cache(maxsize=1)
def _bcc_110_shell_vectors() -> np.ndarray:
    """Return the 12 unit-scaled <110> BCC reciprocal shell vectors of magnitude sqrt(2)."""
    vecs = []
    for i in range(3):
        for j in range(i + 1, 3):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    v = [0.0, 0.0, 0.0]
                    v[i], v[j] = si, sj
                    vecs.append(v)
    return np.array(vecs, dtype=float)


def seam_brazovskii_shell_k(
    k_mag: float = math.sqrt(2.0),
    rho0: float = 1.0,
    nu_eff: float = 2.0,
    alpha4: float = 0.5,
) -> np.ndarray:
    """Return 12x12 BCC <110> reciprocal-shell Brazovskii quadratic + triad-adjacency operator."""
    vecs = _bcc_110_shell_vectors()
    # Resonant triad adjacency: A_{ij} = 1 iff G_i + G_j = -G_l is in the 12-vector shell
    adj = np.zeros((12, 12), dtype=float)
    vset = {tuple(int(x) for x in v) for v in vecs}
    for i in range(12):
        for j in range(12):
            if i == j:
                continue
            neg_sum = tuple(int(-(vecs[i, a] + vecs[j, a])) for a in range(3))
            if neg_sum in vset:
                adj[i, j] = 1.0
    e2_k = float(rho0) - float(nu_eff) * (float(k_mag) ** 2) + float(alpha4) * (float(k_mag) ** 4)
    return (e2_k * np.eye(12) - 0.1 * adj).astype(complex)


# =============================================================================
# 5B. v1.2 FRONTIER OPERATORS (O_h^D BCC WILSON, WEINBERG 4-FORM, 4D SYMPLECTIC, SO(3) LIV)
# =============================================================================


def _dirac_alpha_beta() -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    alphas = tuple(np.block([[z2, s], [s, z2]]) for s in (sx, sy, sz))
    beta = np.block([[i2, z2], [z2, -i2]])
    return alphas, beta


@lru_cache(maxsize=1)
def ohd_double_cover_96_matrices() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return the 96-element projective double cover O_h^D = 2O x Z_2^P as (R_3x3_list, U_4x4_list).

    For each of the 48 orthogonal matrices R_g in O_h, both spinor lifts +U_4(g) and -U_4(g) are
    included, satisfying U_4(g) (k . alpha) U_4(g)^dag = (R_g k) . alpha, [U_4(g), beta] = 0,
    and R(2*pi) = -I_4.
    """
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    sigmas = (sx, sy, sz)
    _, beta = _dirac_alpha_beta()

    def _su2_from_so3(r_mat: np.ndarray) -> np.ndarray:
        tr = float(np.trace(r_mat))
        if abs(tr - 3.0) < 1e-12:
            return np.eye(2, dtype=complex)
        if abs(tr + 1.0) < 1e-12:
            # 180-degree rotation: axis is eigenvector with eigenvalue +1
            vals, vecs = np.linalg.eigh(0.5 * (r_mat + r_mat.T))
            axis = np.real(vecs[:, int(np.argmax(vals))])
            axis = axis / float(np.linalg.norm(axis))
            return -1j * (axis[0] * sx + axis[1] * sy + axis[2] * sz)
        cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
        theta = math.acos(cos_th)
        sin_th = math.sin(theta)
        axis = np.array(
            [
                r_mat[2, 1] - r_mat[1, 2],
                r_mat[0, 2] - r_mat[2, 0],
                r_mat[1, 0] - r_mat[0, 1],
            ],
            dtype=float,
        ) / (2.0 * sin_th)
        axis = axis / float(np.linalg.norm(axis))
        n_dot_s = axis[0] * sigmas[0] + axis[1] * sigmas[1] + axis[2] * sigmas[2]
        return math.cos(0.5 * theta) * np.eye(2, dtype=complex) - 1j * math.sin(0.5 * theta) * n_dot_s

    r_list: List[np.ndarray] = []
    u_list: List[np.ndarray] = []
    for perm in permutations((0, 1, 2)):
        for signs in product((-1.0, 1.0), repeat=3):
            r_mat = np.zeros((3, 3), dtype=float)
            for row, col in enumerate(perm):
                r_mat[row, col] = signs[row]
            det_r = float(np.linalg.det(r_mat))
            r_prop = r_mat if det_r > 0.0 else -r_mat
            u2 = _su2_from_so3(r_prop)
            u4_prop = np.block([[u2, np.zeros((2, 2), dtype=complex)], [np.zeros((2, 2), dtype=complex), u2]])
            u4 = u4_prop if det_r > 0.0 else beta @ u4_prop
            for sgn in (1.0, -1.0):
                r_list.append(r_mat)
                u_list.append(sgn * u4)
    return r_list, u_list


def ohd_bcc_wilson_8(k3: Sequence[float] = (0.0, 0.0, 0.0), r_w: float = 1.0) -> np.ndarray:
    """Return 8x8 projective O_h^D-covariant BCC V_0 Wilson-Dirac Hamiltonian on [0,4)^3.

    Sublattice basis V_0 = {(0,0,0), (2,2,2)} (x) C^4 Dirac spinor.
    Isolates exactly 1 massless 4-component Dirac cone (N_taste^em = 1) at Gamma on A+B
    while gapping A-B at 2*r_w and all nonzero BZ momenta (including H, P, N-lines) at >= r_w.
    """
    kx, ky, kz = [float(x) for x in k3]
    cx, cy, cz = math.cos(2.0 * kx), math.cos(2.0 * ky), math.cos(2.0 * kz)
    sx, sy, sz = math.sin(2.0 * kx), math.sin(2.0 * ky), math.sin(2.0 * kz)
    f_vec = (0.5 * sx * cy * cz, 0.5 * cx * sy * cz, 0.5 * cx * cy * sz)
    w_bcc = cx * cy * cz
    alphas, beta = _dirac_alpha_beta()
    tau_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    h_kin = sum(f_vec[a] * alphas[a] for a in range(3))
    return np.kron(tau_x, h_kin) + float(r_w) * np.kron(i2 - w_bcc * tau_x, beta)


def plenum_weinberg_4form_relaxation_matrix(
    k_q: float = 2.0,
    q_star: float = 1.0,
    e_uv: float = 0.5,
    alpha_circ: float = 0.6,
    gamma_damp: float = 1.5,
) -> np.ndarray:
    """Return 4x4 block diagnostic contrasting Weinberg's singular scalar Hessian (top-left 2x2)
    against VPFT's non-singular damped 4-form free-boundary relaxation Jacobian (bottom-right 2x2)."""
    # Unique positive root x = q^(2/3) of (1/2) K_q x^3 - (1/3) alpha_circ x - ((1/2) K_q q_*^2 + e_uv) = 0
    rhs = 0.5 * k_q * (q_star ** 2) + e_uv
    roots = np.roots([0.5 * k_q, 0.0, -alpha_circ / 3.0, -rhs])
    x_eq = float(np.real([r for r in roots if abs(np.imag(r)) < 1e-12 and np.real(r) > 0.0][0]))
    q_eq = x_eq ** 1.5
    k_bulk = k_q * (q_eq ** 2) - (2.0 / 9.0) * alpha_circ * (q_eq ** (2.0 / 3.0))
    # Weinberg block: dL/dsigma = 4 L, dL/dphi = 0 -> rank-1 singular Hessian for scale-invariant exponential V(phi)=e^{4 phi}
    j_weinberg = np.array([[16.0, 16.0], [16.0, 16.0]], dtype=float)
    # VPFT 4-form damped acoustic relaxation: d/dt (dq, v_q)^T = [[0, 1], [-K_bulk/q_eq^2, -gamma]] (dq, v_q)^T
    omega2 = k_bulk / (q_eq ** 2)
    j_vpft = np.array([[0.0, 1.0], [-omega2, -float(gamma_damp)]], dtype=float)
    out = np.zeros((4, 4), dtype=complex)
    out[:2, :2] = j_weinberg
    out[2:, 2:] = j_vpft
    return out


def tvor4d_symplectic_step_32(
    k3: Sequence[float] = (0.19, -0.27, 0.31),
    dt_over_dx: float = 0.25,
) -> np.ndarray:
    """Return 32x32 Velocity-Verlet symplectic companion matrix on the positive physical
    16-mode spatial stiffness block of the 48-simplex Lorentzian T_Vor x Z_T prism."""
    kx, ky, kz = [float(x) for x in k3]
    h16 = tvor4d_h16_prism_ecr((0.0, kx, ky, kz), c_tau=1.0)
    h16 = 0.5 * (h16 + h16.conj().T)
    evals, evecs = np.linalg.eigh(h16)
    pos_evals = np.where(evals > 1e-10, evals, 0.0)
    m_pos = (evecs * pos_evals[None, :]) @ evecs.conj().T
    dt = float(dt_over_dx)
    i16 = np.eye(16, dtype=complex)
    a_blk = i16 - 0.5 * (dt ** 2) * m_pos
    b_blk = dt * i16
    c_blk = -dt * (m_pos @ (i16 - 0.25 * (dt ** 2) * m_pos))
    return np.block([[a_blk, b_blk], [c_blk, a_blk]])


def tvor_polycrystalline_so3_liv_3(delta_c_alpha_pi: float = -0.209709) -> np.ndarray:
    """Return 3x3 O_h-isotropic 1-loop speed-mismatch tensor (delta c_f - delta c_gamma) I_3,
    demonstrating exact invariance under arbitrary 3D SO(3) polycrystalline grain averaging (NG-IV.38)."""
    return (float(delta_c_alpha_pi) * np.eye(3, dtype=complex))


# =============================================================================
# 5C. v1.3 FRONTIER OPERATORS (QM AUTOMATON, Z_2 CAR, SU(3) DIQUARK, EW CUSTODIAL)
# =============================================================================


def ohd_bcc_trotter_step_8(
    k3: Sequence[float] = (0.19, -0.27, 0.31),
    dt: float = 0.1,
    r_w: float = 1.0,
) -> np.ndarray:
    """Return 8x8 symmetric Strang-Trotter unitary Dirac cellular-automaton step on O_h^D BCC V_0.

    Splits H_BCC^W(k) = H_hop(k) + H_mass(k) into exact closed-form unitary bond and on-site
    Wilson gates U_ST(k; dt) = exp(-i dt/2 H_mass) exp(-i dt H_hop) exp(-i dt/2 H_mass),
    preserving exact unitarity (||U^dag U - I_8|| < 1e-15), single taste (N_taste^em = 1),
    and 96-element O_h^D equivariance.
    """
    kx, ky, kz = [float(x) for x in k3]
    cx, cy, cz = math.cos(2.0 * kx), math.cos(2.0 * ky), math.cos(2.0 * kz)
    sx, sy, sz = math.sin(2.0 * kx), math.sin(2.0 * ky), math.sin(2.0 * kz)
    f_vec = (0.5 * sx * cy * cz, 0.5 * cx * sy * cz, 0.5 * cx * cy * sz)
    w_bcc = cx * cy * cz
    alphas, beta = _dirac_alpha_beta()
    tau_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    i8 = np.eye(8, dtype=complex)

    # Exact closed-form exp(-i dt H_hop): H_hop^2 = |f|^2 I_8
    h_hop = np.kron(tau_x, sum(f_vec[a] * alphas[a] for a in range(3)))
    f_norm = math.sqrt(sum(v * v for v in f_vec))
    if f_norm < 1e-15:
        u_hop = i8
    else:
        u_hop = math.cos(dt * f_norm) * i8 - 1j * (math.sin(dt * f_norm) / f_norm) * h_hop

    # Exact closed-form exp(-i (dt/2) H_mass) in tau_x = +-1 eigenbasis
    m_plus = float(r_w) * (1.0 - w_bcc)
    m_minus = float(r_w) * (1.0 + w_bcc)
    p_plus = 0.5 * (i2 + tau_x)
    p_minus = 0.5 * (i2 - tau_x)
    i4 = np.eye(4, dtype=complex)
    u_m_plus = math.cos(0.5 * dt * m_plus) * i4 - 1j * math.sin(0.5 * dt * m_plus) * beta
    u_m_minus = math.cos(0.5 * dt * m_minus) * i4 - 1j * math.sin(0.5 * dt * m_minus) * beta
    u_mass_half = np.kron(p_plus, u_m_plus) + np.kron(p_minus, u_m_minus)
    return u_mass_half @ u_hop @ u_mass_half


@lru_cache(maxsize=1)
def levin_wen_z2_plaquette_bundle_16() -> Dict[str, np.ndarray]:
    """Return 16x16 4-link Z_2 plaquette stabilizer W_p = X_0 X_1 X_2 X_3 and local weight-2
    Majorana bond operators M_e = Y_e Z_{(e+1)%4} obeying [M_e, W_p] = 0, {M_e, M_{e+1}} = 0,
    [M_0, M_2] = [M_1, M_3] = 0, and M_0 M_1 M_2 M_3 = -W_p."""
    i2 = np.eye(2, dtype=complex)
    px = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    py = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    pz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

    def _k4(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        return np.kron(np.kron(a, b), np.kron(c, d))

    wp = _k4(px, px, px, px)
    m0 = _k4(py, pz, i2, i2)
    m1 = _k4(i2, py, pz, i2)
    m2 = _k4(i2, i2, py, pz)
    m3 = _k4(pz, i2, i2, py)
    return {"W_p": wp, "M0": m0, "M1": m1, "M2": m2, "M3": m3}


def levin_wen_z2_plaquette_16() -> np.ndarray:
    """Return 16x16 Z_2 plaquette flux stabilizer W_p = X_0 X_1 X_2 X_3."""
    return levin_wen_z2_plaquette_bundle_16()["W_p"]


@lru_cache(maxsize=1)
def tkel_su3_diquark_antisym_9() -> np.ndarray:
    """Return 9x9 SU(3)_c color diquark antisymmetrizer P_{3bar} = (1/2)(I_9 - S_12) on 3 (x) 3."""
    swap = np.zeros((9, 9), dtype=complex)
    for i in range(3):
        for j in range(3):
            swap[3 * j + i, 3 * i + j] = 1.0
    return 0.5 * (np.eye(9, dtype=complex) - swap)


def ew_custodial_boson_mass_4(g2: float = 0.65, g1: float = 0.35, v: float = 1.0) -> np.ndarray:
    """Return 4x4 electroweak (W^1, W^2, W^3, B) tree-level squared-mass matrix under custodial SU(2)_V."""
    g2_f, g1_f, v2 = float(g2), float(g1), float(v) ** 2
    m = np.zeros((4, 4), dtype=complex)
    m[0, 0] = 0.25 * v2 * (g2_f ** 2)
    m[1, 1] = 0.25 * v2 * (g2_f ** 2)
    m[2, 2] = 0.25 * v2 * (g2_f ** 2)
    m[3, 3] = 0.25 * v2 * (g1_f ** 2)
    m[2, 3] = -0.25 * v2 * g1_f * g2_f
    m[3, 2] = -0.25 * v2 * g1_f * g2_f
    return m


# =============================================================================
# 5D. v1.4 FRONTIER OPERATORS (3D BULK Z_2 CYCLE, 4D SU(2) REAL THETA, IS VISCOUS, SPIN-3/2 P32)
# =============================================================================


@lru_cache(maxsize=1)
def tkel_bulk_z2_cycle_projector_24() -> np.ndarray:
    """Return 24x24 orthogonal cycle-space projector P_cycle = I_24 - bd1^T (bd1 bd1^T)^+ bd1
    on the 24 edges of periodic [0,4)^3 dual-Kelvin T_Kel = (12, 24, 14, 2) (G_V).

    Satisfies P_cycle^2 = P_cycle and Tr(P_cycle) = 13 (= 10 independent plaquette boundaries
    + 3 non-contractible H_1(T^3) spin-structure cycles), leaving 24 - 13 = 11 = V - 1 logical
    even-parity fermion modes.
    """
    vset = set()
    for p in permutations((2, 1, 0)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    vset.add(((sx * p[0]) % 4, (sy * p[1]) % 4, (sz * p[2]) % 4))
    verts = sorted(vset)
    edges = set()
    for i, u in enumerate(verts):
        for j in range(i + 1, len(verts)):
            w = verts[j]
            d2 = sum(min(abs(u[k] - w[k]), 4 - abs(u[k] - w[k])) ** 2 for k in range(3))
            if d2 == 2:
                edges.add((u, w))
    edges_sorted = sorted(edges)
    v_idx = {v: i for i, v in enumerate(verts)}
    bd1 = np.zeros((len(verts), len(edges_sorted)), dtype=float)
    for ei, (u, w) in enumerate(edges_sorted):
        bd1[v_idx[u], ei] = -1.0
        bd1[v_idx[w], ei] = +1.0
    lap0 = bd1 @ bd1.T
    p_cycle = np.eye(len(edges_sorted), dtype=float) - bd1.T @ np.linalg.pinv(lap0) @ bd1
    return p_cycle.astype(complex)


@lru_cache(maxsize=1)
def su2_real_structure_theta_8() -> np.ndarray:
    """Return 8x8 4D Euclidean SU(2)_L real-structure matrix S_loc = C_4 (x) (i tau_2) with
    C_4 = i sigma_3 (x) sigma_2, obeying S_loc @ S_loc.conj() = +I_8 (Theta^2 = +I_8)."""
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    c4 = 1j * np.kron(s3, s2)
    return np.kron(c4, 1j * s2)


def plenum_israel_stewart_viscous_3(
    zeta_bulk: float = 0.25,
    tau_pi: float = 1.0,
    k_bulk: float = 0.45,
    q_eq: float = 1.0,
) -> np.ndarray:
    """Return 3x3 linearized causal Israel-Stewart bulk-viscous free-boundary 4-form relaxation
    Jacobian on (delta_q, delta_v, delta_Pi): strictly Hurwitz-stable, subluminal
    (c_IS^2 = k_bulk/q_eq^2 + zeta_bulk/(tau_pi*q_eq^2) = 0.70 <= 1 at defaults), and ghost-free."""
    zb, tp, kb, q0 = float(zeta_bulk), float(tau_pi), float(k_bulk), float(q_eq)
    return np.array(
        [
            [0.0, 1.0, 0.0],
            [-kb / (q0 ** 2), 0.0, -1.0 / q0],
            [0.0, +zb / (tp * q0), -1.0 / tp],
        ],
        dtype=complex,
    )


def rarita_schwinger_spin32_proj_16(
    p4: Sequence[float] = (1.5, 0.3, -0.4, 0.5),
) -> np.ndarray:
    """Return 16x16 covariant 4D Minkowski Rarita-Schwinger spin-3/2 projector P^{(3/2) mu}_nu(p)
    obeying P^2 = P, p_mu P^mu_nu = 0, gamma_mu P^mu_nu = 0, and Tr(P) = 8 for timelike p^2 > 0."""
    p = np.asarray(p4, dtype=float)
    g = np.diag([1.0, -1.0, -1.0, -1.0])
    p_low = g @ p
    p2 = float(np.dot(p, p_low))
    if p2 <= 0.0:
        raise ValueError("rarita_schwinger_spin32_proj_16 requires timelike p^2 > 0")

    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    gam_up = [
        np.block([[i2, z2], [z2, -i2]]),
        np.block([[z2, sx], [-sx, z2]]),
        np.block([[z2, sy], [-sy, z2]]),
        np.block([[z2, sz], [-sz, z2]]),
    ]
    gam_low = [g[mu, mu] * gam_up[mu] for mu in range(4)]
    p_slash = sum(p_low[mu] * gam_up[mu] for mu in range(4))
    gam_perp_up = [gam_up[mu] - (p[mu] / p2) * p_slash for mu in range(4)]
    gam_perp_low = [gam_low[nu] - (p_low[nu] / p2) * p_slash for nu in range(4)]

    i4 = np.eye(4, dtype=complex)
    proj = np.zeros((16, 16), dtype=complex)
    for mu in range(4):
        for nu in range(4):
            theta_mn = ((1.0 if mu == nu else 0.0) - (p[mu] * p_low[nu]) / p2) * i4
            blk = theta_mn - (1.0 / 3.0) * (gam_perp_up[mu] @ gam_perp_low[nu])
            proj[4 * mu : 4 * (mu + 1), 4 * nu : 4 * (nu + 1)] = blk
    return proj


# =============================================================================
# 5E. v1.5 FRONTIER OPERATORS (HINDERER LOVE, UNITARY ECHO, SACHS, WILDERMUTH)
# =============================================================================


def hinderer_tidal_schwarzschild_2(r_over_m: float = 4.0, ell: int = 2) -> np.ndarray:
    """Return 2x2 first-order exterior Schwarzschild (M=1) static tidal companion matrix on (H_0, H_0')
    for H_0'' + (2(r-1)/(r(r-2))) H_0' - (ell(ell+1)/(r(r-2)) + 4/(r^2(r-2)^2)) H_0 = 0 (r > 2)."""
    r = float(r_over_m)
    if r <= 2.0:
        raise ValueError("hinderer_tidal_schwarzschild_2 requires exterior radius r/M > 2")
    rm2 = r - 2.0
    a10 = (float(ell * (ell + 1))) / (r * rm2) + 4.0 / ((r * rm2) ** 2)
    a11 = -2.0 * (r - 1.0) / (r * rm2)
    return np.array([[0.0, 1.0], [a10, a11]], dtype=complex)


def remnant_unitary_cavity_scatter_2(
    omega: float = 0.35,
    v_bar: float = 0.12,
    delta_r_star: float = 18.0,
) -> np.ndarray:
    """Return 2x2 lossless unitary photon-sphere barrier + reflective stretched-horizon cavity S-matrix.

    Exact delta-barrier scattering r_bar = -i v/(2 w + i v), t_bar = 2 w/(2 w + i v) coupled to a
    lossless reflective wall at tortoise depth delta_r_star gives pure-phase reflection
    e^{i phi_echo} = r_bar - t_bar^2 e^{2 i w delta_r_star} / (1 + r_bar e^{2 i w delta_r_star}),
    rotated into a symmetric 2-channel basis obeying S^dag S = I_2 and |det S| = 1.
    """
    w = float(omega)
    vb = float(v_bar)
    dr = float(delta_r_star)
    denom = 2.0 * w + 1.0j * vb
    r_bar = (-1.0j * vb) / denom
    t_bar = (2.0 * w) / denom
    phase = complex(math.cos(2.0 * w * dr), math.sin(2.0 * w * dr))
    r_echo = r_bar - (t_bar * t_bar * phase) / (1.0 + r_bar * phase)
    h_had = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
    return h_had @ np.diag([r_echo, r_echo.conjugate()]) @ h_had


def sachs_optical_focusing_2(omega_m: float = 0.30, z: float = 0.50) -> np.ndarray:
    """Return 2x2 zero-shear relativistic Sachs optical focusing matrix in affine parameter H_0 lambda
    for NEC-focusing, SEC-compliant Copernican matter (w >= -1/3, Omega_Lambda = 0): Tr = 0 and R_focus = -(3/2) Omega_m (1+z)^5 < 0."""
    om = float(omega_m)
    zv = float(z)
    r_focus = -1.5 * om * ((1.0 + zv) ** 5)
    return np.array([[0.0, 1.0], [r_focus, 0.0]], dtype=complex)


@lru_cache(maxsize=1)
def wildermuth_ls_6() -> np.ndarray:
    """Return exact 6x6 spin-orbit operator L . S on Pauli-allowed A=7 (alpha + 3He/t) L=1 (x) S=1/2
    Wildermuth P-wave cluster space, with eigenvalues {+1/2^(4) (3/2^-), -1^(2) (1/2^-)}, Tr = 0,
    and exact minimal polynomial (X - (1/2) I_6)(X + I_6) = 0."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    lx = inv_s2 * np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=complex)
    ly = inv_s2 * np.array([[0.0, -1.0j, 0.0], [1.0j, 0.0, -1.0j], [0.0, 1.0j, 0.0]], dtype=complex)
    lz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=complex)
    sx = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = 0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    return np.kron(lx, sx) + np.kron(ly, sy) + np.kron(lz, sz)


# =============================================================================
# 5F. v1.6 FRONTIER OPERATORS (DISPHENOID BIPARTITE PORT, 24-CELL W(F_4), S^3 HOPF HESSIAN)
# =============================================================================


def disphenoid_bipartite_port_4(
    eta_x: float = 2.060886,
    eta_z: float = 2.138811,
    gamma_xy: float = -0.170693,
    sign_mu: int = 1,
) -> np.ndarray:
    """Return 4x4 single-cell RT_0 + interior Beltrami face-port kinetic Gram matrix M_{ab}^{(cell)}(+-mu)
    on the canonical tetragonal disphenoid Omega_disp (V = 16/3).

    Under D_{2d} mirror reflection P_m swapping faces 0 <-> 1 (x -> 4 - x, det = -1), the odd
    B_1-irrep chiral shear M_{ab}^{odd} = +-gamma_xy/12 on cross-edge pairs {(0,2),(0,3),(1,2),(1,3)}
    satisfies P_m M(+mu) P_m === M(-mu), so bipartite V_+ (+) V_- pairing cancels odd chiral shear
    identically and restores exact O_h cubic isotropy with zero 10D internal flux-loop relaxation.
    """
    v_ref = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 2.0], [2.0, -2.0, 2.0]],
        dtype=float,
    )
    vol = 16.0 / 3.0
    c = np.mean(v_ref, axis=0)
    u_inc = (c[None, :] - v_ref) / (3.0 * vol)
    sgn = 1.0 if int(sign_mu) >= 0 else -1.0
    t_loc = np.array(
        [
            [float(eta_x), sgn * float(gamma_xy), 0.0],
            [sgn * float(gamma_xy), float(eta_x), 0.0],
            [0.0, 0.0, float(eta_z)],
        ],
        dtype=float,
    )
    m_inc = vol * (u_inc @ t_loc @ u_inc.T)
    m_mono = np.full((4, 4), 1.0 / (9.0 * vol), dtype=float)
    return (m_inc + m_mono).astype(complex)


def f4_24cell_wilson_dirac_4(
    k4: Sequence[float] = (0.10, 0.20, -0.10, 0.15),
    r_w: float = 1.0,
    m0: float = 0.0,
) -> np.ndarray:
    """Return 4x4 Euclidean W(F_4)-equivariant 24-neighbor Wilson-Dirac operator D_W^{F_4}(k)
    on the 4D 24-cell lattice 2 D_4^* (stacked BCC leapfrog V_even(2Z) U V_odd(2Z+1)).

    Satisfies exact 4D spherical 4-design O(k^4) isotropy:
      S_mu(k) = (1/6) sin(2 k_mu) + (2/3) sin(k_mu) prod_{nu!=mu} cos(k_nu) = k_mu (1 - k^2/3) + O(k^5),
      W_F4(k) = r_W [(1/6) sum_mu (1 - cos 2 k_mu) + (4/3)(1 - prod_mu cos k_mu)] = r_W (k^2 - k^4/6) + O(k^6).
    """
    kv = np.asarray(k4, dtype=float)
    if kv.shape != (4,):
        raise ValueError("f4_24cell_wilson_dirac_4 requires 4-vector k4")
    c = np.cos(kv)
    s = np.sin(kv)
    s_diag = np.array(
        [
            s[0] * c[1] * c[2] * c[3],
            c[0] * s[1] * c[2] * c[3],
            c[0] * c[1] * s[2] * c[3],
            c[0] * c[1] * c[2] * s[3],
        ],
        dtype=float,
    )
    s_vec = (1.0 / 6.0) * np.sin(2.0 * kv) + (2.0 / 3.0) * s_diag
    w_val = float(r_w) * (
        (1.0 / 6.0) * float(np.sum(1.0 - np.cos(2.0 * kv)))
        + (4.0 / 3.0) * (1.0 - float(np.prod(c)))
    )
    m_val = float(m0) + w_val

    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    gam = (
        np.block([[z2, i2], [i2, z2]]),
        np.block([[z2, -1.0j * s1], [1.0j * s1, z2]]),
        np.block([[z2, -1.0j * s2], [1.0j * s2, z2]]),
        np.block([[z2, -1.0j * s3], [1.0j * s3, z2]]),
    )
    d_mat = m_val * np.eye(4, dtype=complex)
    for mu in range(4):
        d_mat = d_mat + (1.0j * float(s_vec[mu])) * gam[mu]
    return d_mat


def s3_hopf_cross_wing_hessian_2(
    qa: float = 0.5,
    qb: float = 0.5,
    a_gauss: float = 1.0,
) -> np.ndarray:
    """Return 2x2 log-density Hessian H_{ij} = d_i d_j ln(rho_ent) of the entangled two-soliton
    S^3 x S^3 Hopf-rotor singlet density rho_ent(q_A, q_B) = (q_A^2 + q_B^2) exp(-2 a (q_A^2 + q_B^2)).

    Off-diagonal cross-wing Bohm/osmotic curvature C_{AB} = -4 q_A q_B / (q_A^2 + q_B^2)^2 is
    nonvanishing (C_{AB}(0.5, 0.5) = -4.0), proving irreducibility to any local factorized 3D bath.
    """
    a_v = float(qa)
    b_v = float(qb)
    r2 = a_v * a_v + b_v * b_v
    if r2 <= 1e-18:
        raise ValueError("s3_hopf_cross_wing_hessian_2 requires (qa, qb) != (0, 0)")
    r4 = r2 * r2
    ag = float(a_gauss)
    h_aa = 2.0 * (b_v * b_v - a_v * a_v) / r4 - 4.0 * ag
    h_bb = 2.0 * (a_v * a_v - b_v * b_v) / r4 - 4.0 * ag
    h_ab = -4.0 * a_v * b_v / r4
    return np.array([[h_aa, h_ab], [h_ab, h_bb]], dtype=complex)


# =============================================================================
# 5G. v1.7 FRONTIER OPERATORS (KUHN 4D DEWITT SPIN-2, 5D SHAMIR DW TRANSFER, WERNER SW)
# =============================================================================


@lru_cache(maxsize=1)
def _kuhn4d_spin2_projectors() -> Tuple[np.ndarray, np.ndarray]:
    """Return pre-projected 10x10 symmetric-metric Kuhn B_4 Cartan-Regge and de Donder tensors (m10, d10)
    on the orthonormal 10D complement of the 6 exact local SO(4) Lorentz zero modes."""
    m_mn, m_lor = _kuhn4d_tensors()
    q_full, _ = np.linalg.qr(m_lor, mode="complete")
    p_sym = q_full[:, 6:]
    g_m = np.zeros((4, 4, 16), dtype=float)
    for m in range(4):
        for nu in range(4):
            g_m[m, nu, 4 * m + nu] += 0.5
            g_m[m, nu, 4 * nu + m] += 0.5
            if m == nu:
                for a in range(4):
                    g_m[m, nu, 4 * a + a] -= 0.5
    d_mn = np.einsum("mri,nrj->mnij", g_m, g_m)
    m10 = np.einsum("ai,mnab,bj->mnij", p_sym, m_mn, p_sym)
    d10 = np.einsum("ai,mnab,bj->mnij", p_sym, d_mn, p_sym)
    return m10, d10


def kuhn4d_dewitt_dd_10(
    k4: Sequence[float] = (0.19, -0.27, 0.31, -0.23),
    xi_g: float = 1.0,
    c_tau: float = 1.0,
) -> np.ndarray:
    """Return 10x10 gauge-fixed 4D Kuhn B_4 Cartan-Regge spin-2 operator H_10 + (1/xi_g) D_10(k; c_tau)
    on the 10D symmetric metric subspace orthogonal to the 6 exact local SO(4) Lorentz zero modes.

    Under L0.4.0 volume-preserving shear w = (c_tau^{+3/4}, c_tau^{-1/4}, c_tau^{-1/4}, c_tau^{-1/4}),
    at harmonic de Donder gauge xi_g = 1.0 this operator obeys exact algebraic DeWitt factorization
    spec(H_10 + D_10) === (1/2) Tr(C(k; c_tau)) * {-1, +1^9} across every k4 and c_tau.
    """
    kv = np.asarray(k4, dtype=float)
    if kv.shape != (4,):
        raise ValueError("kuhn4d_dewitt_dd_10 requires 4-vector k4")
    ct = float(c_tau)
    w = np.array([ct ** 0.75, ct ** (-0.25), ct ** (-0.25), ct ** (-0.25)], dtype=float)
    cm = np.zeros((4, 4), dtype=float)
    for m in range(4):
        cm[m, m] = (w[m] ** 2) * 4.0 * (math.sin(0.5 * float(kv[m])) ** 2)
        for n in range(m + 1, 4):
            a, b = [c for c in range(4) if c not in (m, n)]
            val = (
                (w[m] * w[n] / 6.0)
                * math.sin(float(kv[m]))
                * math.sin(float(kv[n]))
                * (2.0 + (1.0 + math.cos(float(kv[a]))) * (1.0 + math.cos(float(kv[b]))))
            )
            cm[m, n] = val
            cm[n, m] = val
    m10, d10 = _kuhn4d_spin2_projectors()
    h10 = np.einsum("mn,mnij->ij", cm, m10 + (1.0 / float(xi_g)) * d10)
    h10 = 0.5 * (h10 + h10.T)
    return h10.astype(complex)


def shamir_5d_dw_transfer_4(
    k3: Sequence[float] = (0.19, -0.27, 0.31),
    m0_dw: float = 1.0,
    ls: int = 1,
) -> np.ndarray:
    """Return 4*ls x 4*ls Hermitian Euclidean 5D Shamir Domain-Wall transfer matrix T = L L^dag
    on Z^4 x {1..L_s} (4x4 at default ls=1; 16x16 at ls=4).

    For all M_0 < 1.0 uniformly in L_s (and M_0 <= 1.0 for finite L_s; Luescher OS window) and every spatial momentum k3 in [0, 2*pi)^3, the
    diagonal spatial block A(k3) = (2 - M_0 + w_3(k3)) I + a_hop is strictly SPD, guaranteeing
    global 4D Osterwalder-Schrader reflection positivity T > 0 and exact unit determinant det(T) === 1.
    """
    kv = np.asarray(k3, dtype=float)
    if kv.shape != (3,):
        raise ValueError("shamir_5d_dw_transfer_4 requires 3-vector k3")
    n_s = int(ls)
    if n_s < 1:
        raise ValueError("shamir_5d_dw_transfer_4 requires ls >= 1")
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    i_ls = np.eye(n_s, dtype=complex)

    sp_m = np.zeros((n_s, n_s), dtype=complex)
    sm_m = np.zeros((n_s, n_s), dtype=complex)
    for s in range(n_s - 1):
        sp_m[s, s + 1] = 1.0
        sm_m[s + 1, s] = 1.0
    a_hop = -0.5 * (sp_m + sm_m)
    c_hop = 0.5 * (sp_m - sm_m)

    w3 = float(np.sum(1.0 - np.cos(kv)))
    a_mat = np.kron((2.0 - float(m0_dw) + w3) * i_ls + a_hop, i2)
    s_sig = math.sin(float(kv[0])) * s1 + math.sin(float(kv[1])) * s2 + math.sin(float(kv[2])) * s3
    c_mat = np.kron(i_ls, s_sig) + np.kron(c_hop, i2)

    ev_a, u_a = np.linalg.eigh(0.5 * (a_mat + a_mat.conj().T))
    if float(np.min(ev_a)) <= 0.0:
        raise ValueError(f"Shamir spatial block A(k3) not SPD at m0_dw={m0_dw}, ls={n_s}")
    a_p = (u_a * np.sqrt(ev_a)[None, :]) @ u_a.conj().T
    a_m = (u_a * (1.0 / np.sqrt(ev_a))[None, :]) @ u_a.conj().T
    z_blk = np.zeros((2 * n_s, 2 * n_s), dtype=complex)
    l_mat = np.block([[a_m, -a_m @ c_mat], [z_blk, a_p]])
    t_mat = l_mat @ l_mat.conj().T
    return 0.5 * (t_mat + t_mat.conj().T)


def werner_stratonovich_weyl_4(
    v_vis: float = 1.0,
    theta_ab: float = 0.0,
) -> np.ndarray:
    """Return 4x4 Hermitian symmetrized 2-qubit Stratonovich-Weyl Werner singlet phase-point operator
    K_SW(v, theta_AB) = (1/2) {rho_v, Delta(z_hat) (x) Delta(n_B(theta_AB))},
    where rho_v = v |psi-><psi-| + ((1-v)/4) I_4 and Delta(n) = (1/2)(I_2 + sqrt(3) n . sigma).

    Satisfies exact SU(2) Stratonovich-Weyl Wigner trace Tr(K_SW(v, theta_AB)) = (1 - 3 v cos(theta_AB)) / 4:
      - At theta_AB = 0: W_min(v) = (1 - 3 v) / 4 (pure singlet W_min(1) = -1/2; Bell threshold v* = 1/sqrt(2) -> W_min(v*) = -0.28033 < 0).
    """
    v = float(v_vis)
    th = float(theta_ab)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    i4 = np.eye(4, dtype=complex)

    psi_s = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_v = v * np.outer(psi_s, psi_s.conj()) + 0.25 * (1.0 - v) * i4

    r3 = math.sqrt(3.0)
    delta_a = 0.5 * (i2 + r3 * sz)
    delta_b = 0.5 * (i2 + r3 * (math.sin(th) * sx + math.cos(th) * sz))
    delta_ab = np.kron(delta_a, delta_b)
    k_sw = 0.5 * (rho_v @ delta_ab + delta_ab @ rho_v)
    return 0.5 * (k_sw + k_sw.conj().T)


def gv_12vortoid_intracell_shamir_12(
    k3: Sequence[float] = (0.19, -0.27, 0.31),
    m0_dw: float = 1.0,
) -> np.ndarray:
    """Return 12x12 Hermitian intra-cell Shamir spatial block A_12(k3) on the 12-Vortoid [0,4)^3 cell.

    Realizes the finite L_s = 12 Shamir domain-wall mode ladder strictly inside the 3D [0,4)^3
    supercell (s = 0..5 in V_+, s = 6..11 in V_-, zero extra spatial dimensions) with 3D spatial
    inversion J_12 reversing s <-> 11 - s:
      A_12(k3) = (2 - M_0 + w_3(k3)) I_12 + a_hop_12,   a_hop_12[s, s +/- 1] = -1/2.
    Obeys J_12 A_12 J_12 = A_12 and strict SPD lower bound min_eig(A_12) >= 2 - M_0 - cos(pi/13)
    (= 1 - cos(pi/13) > 0 at M_0 = 1.0) across the entire 3D Brillouin zone.
    """
    kv = np.asarray(k3, dtype=float)
    if kv.shape != (3,):
        raise ValueError("gv_12vortoid_intracell_shamir_12 requires 3-vector k3")
    n_s = 12
    a_hop = np.zeros((n_s, n_s), dtype=float)
    for s in range(n_s - 1):
        a_hop[s, s + 1] = -0.5
        a_hop[s + 1, s] = -0.5
    w3 = float(np.sum(1.0 - np.cos(kv)))
    a12 = (2.0 - float(m0_dw) + w3) * np.eye(n_s, dtype=float) + a_hop
    return (0.5 * (a12 + a12.T)).astype(complex)


def seam_pentagonal_prism_cycle_projector_15() -> np.ndarray:
    """Return 15x15 orthogonal edge-cycle projector P_cyc on a canonical irregular 7-face seam cell.

    Models an irregular non-Kelvin pentagonal-prism Voronoi seam polyhedron (V=10, E=15, F=7:
    2 pentagons + 5 rectangular side faces; Euler characteristic V - E + F = 2, 3-cell Z_2 and
    oriented 2-form Bianchi boundary sum === 0). Satisfies P_cyc^2 = P_cyc, P_cyc^dag = P_cyc,
    Tr(P_cyc) = E - (V - 1) = 6, and d_0^T P_cyc = 0.
    """
    # Vertices 0..4 (bottom pentagon), 5..9 (top pentagon)
    edges = [
        # Bottom pentagon (0..4)
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
        # Top pentagon (5..9)
        (5, 6), (6, 7), (7, 8), (8, 9), (9, 5),
        # Vertical seam edges (10..14)
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
    ]
    d0 = np.zeros((15, 10), dtype=float)
    for e_idx, (u, v) in enumerate(edges):
        d0[e_idx, u] = -1.0
        d0[e_idx, v] = 1.0
    gram_inv = np.linalg.pinv(d0.T @ d0)
    p_grad = d0 @ gram_inv @ d0.T
    p_cyc = np.eye(15, dtype=float) - p_grad
    return (0.5 * (p_cyc + p_cyc.T)).astype(complex)


def schwinger_keldysh_singlet_ctp_4(
    theta_a: float = 0.0,
    theta_b: float = 0.7853981633974483,
) -> np.ndarray:
    """Return 4x4 Hermitian Schwinger-Keldysh Jordan singlet correlator operator (DIAGNOSTIC_COMPARISON_MODEL).

    Defined as K_CTP(theta_a, theta_b) = (1/2) {rho_sing, sigma_a (x) sigma_b} for coplanar analyzer
    angles theta_a, theta_b in the xz-plane. Obeys exact trace Tr(K_CTP) = -cos(theta_a - theta_b)
    and exact closed-form spectrum {( -cos(theta_a - theta_b) +/- 1 ) / 2, 0, 0}, realizing the
    zero-signaling two-sheeted benchmark saturating Tsirelson's bound 2*sqrt(2).
    """
    ta = float(theta_a)
    tb = float(theta_b)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    psi_s = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_s = np.outer(psi_s, psi_s.conj())
    sa = math.sin(ta) * sx + math.cos(ta) * sz
    sb = math.sin(tb) * sx + math.cos(tb) * sz
    obs = np.kron(sa, sb)
    k_ctp = 0.5 * (rho_s @ obs + obs @ rho_s)
    return 0.5 * (k_ctp + k_ctp.conj().T)


def tkel_antipodal_dh_chsh_4(
    phi_a: float = 0.0,
    phi_b: float = 0.0,
) -> np.ndarray:
    """Return 4x4 Hermitian logical-subspace antipodal T_Kel(1) Z_2 Deutsch-Hayden CHSH operator
    (DIAGNOSTIC_COMPARISON_MODEL).

    Built from disjoint antipodal 4-edge stars (star_A cap star_B = empty, [O_A, O_B] = 0) inside
    L6.3.4's 24-edge T_Kel(1) Z_2 algebra:
      B_CHSH(phi_a, phi_b) = A_0 (x) (B_0 + B_1) + A_1 (x) (B_0 - B_1).
    Obeys exact Landau-Tsirelson identity B_CHSH^2 === 4 I_4 - [A_0, A_1] (x) [B_0, B_1],
    maximal commutator norms ||[A_0, A_1]||_2 = ||[B_0, B_1]||_2 = 2, and exact spectrum
    {-2*sqrt(2), 0, 0, +2*sqrt(2)} for all (phi_a, phi_b).
    """
    pa = float(phi_a)
    pb = float(phi_b)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    a0 = math.cos(pa) * sz + math.sin(pa) * sx
    a1 = -math.sin(pa) * sz + math.cos(pa) * sx
    b0 = -(math.cos(pb + 0.25 * math.pi) * sz + math.sin(pb + 0.25 * math.pi) * sx)
    b1 = -(math.cos(pb - 0.25 * math.pi) * sz + math.sin(pb - 0.25 * math.pi) * sx)
    b_chsh = np.kron(a0, b0 + b1) + np.kron(a1, b0 - b1)
    return 0.5 * (b_chsh + b_chsh.conj().T)


def vpft_symplectic_su2_real_4(
    phi_hopf: float = 0.0,
    theta_tilt: float = 0.5235987755982988,
) -> np.ndarray:
    """Return 4x4 purely real symmetric VPFT canonical-symplectic SU(2) spin operator in (R^4, J_4).

    Represents n_hat(theta_tilt, phi_hopf) . sigma inside the purely real canonical symplectic
    space (R^4, J_4) with J_4 = [[0, -I_2], [I_2, 0]] (J_4^2 = -I_4, zero complex arithmetic),
    anchored to VPFT's native 3D fluid symplectic pairs and L3.2.0 Hopf-fiber U(1) phase.
    Obeys S^T = S, S^2 = I_4, [S, J_4] = 0, and exact real-block su(2) closure
    [Sigma_a, Sigma_b] = 2 J_4 Sigma_c (DIAGNOSTIC_COMPARISON_MODEL; necessary local
    J_4^2 = -I_4 complex structure, NOT sufficient to pass Renou et al.'s (2021) gate
    without global (x)_J = (x)_C quantum tensor composition, which remains open in L6.9.1).
    """
    ph = float(phi_hopf)
    th = float(theta_tilt)
    z2 = np.zeros((2, 2), dtype=float)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)
    # sigma_y = i * [[0, -1], [1, 0]] => A = 0, B = [[0, -1], [1, 0]]
    by = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)
    r_sx = np.block([[sx, z2], [z2, sx]])
    r_sy = np.block([[z2, -by], [by, z2]])
    r_sz = np.block([[sz, z2], [z2, sz]])
    mat = (
        math.sin(th) * math.cos(ph) * r_sx
        + math.sin(th) * math.sin(ph) * r_sy
        + math.cos(th) * r_sz
    )
    return (0.5 * (mat + mat.T)).astype(complex)


def plenum_j_ferromag_lock_16(lambda_j: float = 1.0) -> np.ndarray:
    """Return 16x16 purely real symmetric two-site symplectic J-alignment Hamiltonian on R^4 (x)_R R^4
    (DIAGNOSTIC_COMPARISON_MODEL).

    Defined as H_lock,16 = (lambda_j / 2) * (I_16 + J_4 (x)_R J_4) for lambda_j > 0 where J_4 = [[0, -I_2], [I_2, 0]].
    Obeys Im(H) === 0, exact spectrum {0^(8), lambda_j^(8)}, and exact 8D real ground eigenspace
    ker(J_A - J_B) === C^4 (the aligned superselection quotient sector).
    """
    lam = float(lambda_j)
    i2 = np.eye(2, dtype=float)
    z2 = np.zeros((2, 2), dtype=float)
    j4 = np.block([[z2, -i2], [i2, z2]])
    h16 = 0.5 * lam * (np.eye(16, dtype=float) + np.kron(j4, j4))
    return (0.5 * (h16 + h16.T)).astype(complex)


def so3_lie_poisson_adjoint_3(
    l_vec: Sequence[float] = (0.3, -0.5, 0.8),
) -> np.ndarray:
    """Return 3x3 Hermitian adjoint generator H_LP(L) = i * ad_L of classical so(3)* Lie-Poisson flow.

    For classical 3D spinning fluid soliton angular momentum L in R^3 ({L_i, L_j}_LP = eps_{ijk} L_k),
    (H_LP(L))_{ab} = -i * sum_c eps_{abc} L_c obeys H_LP^dag = H_LP, exact kernel H_LP L = 0,
    exact Casimir square H_LP^2 = |L|^2 I_3 - L L^T, and exact spectrum {-|L|, 0, +|L|}.
    """
    lv = np.asarray(l_vec, dtype=float)
    if lv.shape != (3,):
        raise ValueError("so3_lie_poisson_adjoint_3 requires 3-vector l_vec")
    lx, ly, lz = float(lv[0]), float(lv[1]), float(lv[2])
    skew = np.array(
        [[0.0, -lz, ly], [lz, 0.0, -lx], [-ly, lx, 0.0]],
        dtype=float,
    )
    h3 = 1.0j * skew
    return 0.5 * (h3 + h3.conj().T)


def laguerre_seam_idler_hamiltonian_6(
    theta_grain: float = 0.65,
    omega_id: float = 4.0,
    g_h: float = 1.0,
    g_v: float = 0.15,
) -> np.ndarray:
    """Return 6x6 real-symmetric Hermitian local rotated-seam (H,V) photon + (H',V') idler + right-lead Hamiltonian.

    Basis: [H_L, V_L, H_id, V_id, H_R, V_R] across an SO(3)/O rotated (theta_grain) Laguerre roller-bearing seam
    with gapped idler frequency omega_id > 0 and anisotropic couplings (g_h, g_v). Obeys H = H^dag,
    Tr(H) = 2 * omega_id, exact SO(2) rotation covariance, and unitary scattering U^dag U = I_6.
    """
    th = float(theta_grain)
    om = float(omega_id)
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    g_mat = rot @ np.diag([float(g_h), float(g_v)]) @ rot.T
    z2 = np.zeros((2, 2), dtype=float)
    i2 = np.eye(2, dtype=float)
    h6 = np.block(
        [
            [z2, g_mat, i2],
            [g_mat, om * i2, g_mat],
            [i2, g_mat, z2],
        ]
    )
    return (0.5 * (h6 + h6.T)).astype(complex)


def tvor_wormhole_handle_curl_15(w_handle: float = 1.0) -> np.ndarray:
    """Return 15x15 real-symmetric 1-form Hodge Laplacian on T_Vor(1) + 1 non-local graph handle (chi = -1).

    Appending 1 microscopic ER=EPR graph edge e_14 = (0, 1) with zero 2-face boundary incidence to intact
    T_Vor(1) = (2, 14, 24, 12) shifts chi: 0 -> -1 and b_1: 3 -> 4, injecting 1 exact massless harmonic
    zero-mode (nullity = 4 instead of 3) for every positive handle Hodge metric weight w_handle > 0.
    """
    wh = float(w_handle)
    if wh <= 0.0:
        raise ValueError("tvor_wormhole_handle_curl_15 requires w_handle > 0")
    edge_head_tail = [
        (0, 0), (0, 1), (0, 1), (0, 1), (0, 1), (1, 1), (0, 0),
        (0, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 1), (1, 1),
        (0, 1),  # 15th edge: microscopic non-local graph handle
    ]
    face_edges = [
        [(1, 1), (0, -1), (8, 1)], [(2, 1), (0, -1), (9, 1)],
        [(3, 1), (0, -1), (10, 1)], [(4, 1), (0, -1), (11, 1)],
        [(2, 1), (1, -1), (13, 1)], [(3, 1), (1, -1), (12, 1)],
        [(6, 1), (1, -1), (3, 1)], [(7, 1), (1, -1), (2, 1)],
        [(8, 1), (5, -1), (1, 1)], [(4, 1), (2, -1), (12, 1)],
        [(6, 1), (2, -1), (4, 1)], [(9, 1), (5, -1), (2, 1)],
        [(4, 1), (3, -1), (13, 1)], [(7, 1), (3, -1), (4, 1)],
        [(10, 1), (5, -1), (3, 1)], [(11, 1), (5, -1), (4, 1)],
        [(8, 1), (10, -1), (6, 1)], [(9, 1), (11, -1), (6, 1)],
        [(8, 1), (9, -1), (7, 1)], [(10, 1), (11, -1), (7, 1)],
        [(13, 1), (9, -1), (8, 1)], [(12, 1), (10, -1), (8, 1)],
        [(12, 1), (11, -1), (9, 1)], [(13, 1), (11, -1), (10, 1)],
    ]
    d1_h = np.zeros((2, 15), dtype=float)
    for e_idx, (hd, tl) in enumerate(edge_head_tail):
        d1_h[hd, e_idx] += 1.0
        d1_h[tl, e_idx] -= 1.0
    d2_h = np.zeros((15, 24), dtype=float)
    for f_idx, bd in enumerate(face_edges):
        for e_idx, sgn in bd:
            d2_h[e_idx, f_idx] += float(sgn)
    inv_sqrt_s1 = np.ones(15, dtype=float)
    inv_sqrt_s1[14] = 1.0 / math.sqrt(wh)
    lap = (inv_sqrt_s1[:, None]) * (d1_h.T @ d1_h + d2_h @ d2_h.T) * (inv_sqrt_s1[None, :])
    return (0.5 * (lap + lap.T)).astype(complex)


def adler_millard_gv_commutator_12(
    alpha: float = 0.73,
    beta: float = -0.41,
) -> np.ndarray:
    """Return the 12x12 Hermitianized Adler-Millard matrix commutator i * C_tilde = i [Q, P]
    constructed from VPFT's twin-odd G_V su(3)_c generators (L1.2.2).

    Obeys exact Hermiticity, exact cyclic-trace nullity Tr(i * C_tilde) === 0, twin-symmetric
    annihilation P_+^twin (i * C_tilde) === 0, and exact G_V chiral-Laplacian commutation
    [i * C_tilde, L_K] === 0 on P_-^twin (static L1.2.2 commutant identity, distinct from the
    dynamical Adler-Millard Noether conservation d/dt C_tilde === 0 under trace-Hamiltonian flow)
    and SU(2)_bip invariance.
    """
    a = float(alpha)
    b = float(beta)
    gens = gv_su3_odd_generators()
    q_mat = gens[0] + a * gens[3] + (a * a) * gens[5]
    p_mat = gens[1] + b * gens[4] + (b * b) * gens[6]
    ic_tilde = 1.0j * (q_mat @ p_mat - p_mat @ q_mat)
    return 0.5 * (ic_tilde + ic_tilde.conj().T)


def barandes_tvor_unistochastic_14(
    k3: Sequence[float] = (0.31, -0.57, 0.89),
    t_step: float = 0.65,
    r1: float = 2.0,
) -> np.ndarray:
    """(DIAGNOSTIC_COMPARISON_MODEL) Return the 14x14 Barandes unistochastic transition matrix
    Gamma_14(t) = |U_14(t)|^2 induced by first-order quantum unitary evolution
    U_14(t) = exp(-i * t * Delta_1^trans(k3; r1)) and Born squaring on T_Vor's 14-edge 1-form
    Maxwell complex (NOT the classical 2nd-order T_Vor Maxwell flow A'' = -Delta_1^trans A).

    Obeys exact row/column bistochasticity (1^T Gamma = 1^T, Gamma 1 = 1), Perron eigenvalue 1,
    and strict Chapman-Kolmogorov indivisibility ||Gamma(2t) - Gamma(t)^2||_F > 0 at generic (k3, t).
    """
    d1_trans = tvor_grade_laplacians(k3, r1=r1)[2]
    h = 0.5 * (d1_trans + d1_trans.conj().T)
    ev, vec = np.linalg.eigh(h)
    u14 = vec @ np.diag(np.exp(-1.0j * float(t_step) * ev)) @ vec.conj().T
    gamma14 = np.abs(u14) ** 2
    return gamma14.astype(complex)


# =============================================================================
# 6. EXACT INVARIANT REGISTRY & OPERATOR BANK FACTORY
# =============================================================================


EXACT_INVARIANT_REGISTRY: Tuple[ExactInvariant, ...] = (
    ExactInvariant("INV.HURWITZ_2_9", "Hurwitz-Fierz & Symanzik gluon zeta4 = 2/9", "2/9", 2.0 / 9.0, "L5.2.7_DUAL_ISOSPECTRALITY_SYMANZIK_YM_AND_WARD_PHOTON_MASS", "L5_Maxwell"),
    ExactInvariant("INV.SYM_WSQ_16_11", "Symanzik dual-Kelvin w_sq = 16/11", "16/11", 16.0 / 11.0, "L5.2.7_DUAL_ISOSPECTRALITY_SYMANZIK_YM_AND_WARD_PHOTON_MASS", "L5_Maxwell"),
    ExactInvariant("INV.SYM_WHEX_8_11", "Symanzik dual-Kelvin w_hex = 8/11", "8/11", 8.0 / 11.0, "L5.2.7_DUAL_ISOSPECTRALITY_SYMANZIK_YM_AND_WARD_PHOTON_MASS", "L5_Maxwell"),
    ExactInvariant("INV.SYM_STAR1_128_33", "Symanzik dual-Kelvin star_1 = 128/33", "128/33", 128.0 / 33.0, "L5.2.7_DUAL_ISOSPECTRALITY_SYMANZIK_YM_AND_WARD_PHOTON_MASS", "L5_Maxwell"),
    ExactInvariant("INV.HODGE_S3_S2_3_4", "T_Vor invariant star_3 / star_2 = 3/4", "3/4", 0.75, "L4.3.13_KUHN_3D_4D_MORSE_B4_GRAM_AND_1LOOP_TADPOLES", "L4_Gravity"),
    ExactInvariant("INV.RAY_SINGER_4096_9", "Symanzik T_Vor Ray-Singer tau_RS^2 = 4096/9", "4096/9", 4096.0 / 9.0, "L7.1.3_SYMANZIK_ALL_GRADE_ISOTROPY_AND_CHIRAL_DIRAC_DECOUPLING", "L7_UV_StrongField"),
    ExactInvariant("INV.BCC_LANDAU_16_45", "Alexander-McTague BCC c_3^2 / c_4 = 16/45", "16/45", 16.0 / 45.0, "L1.1.4_ALEXANDER_MCTAGUE_BCC_KELVIN_NUCLEATION_SELECTION", "L1_Crystal"),
    ExactInvariant("INV.GV_KEMENY_71_6", "G_V Kemeny random-walk constant = 71/6", "71/6", 71.0 / 6.0, "L1.2.1", "L1_Crystal"),
    ExactInvariant("INV.GV_FOSTER_11_24", "G_V edge effective resistance = 11/24", "11/24", 11.0 / 24.0, "L1.2.1", "L1_Crystal"),
    ExactInvariant("INV.GV_KIRCHHOFF_71_2", "G_V Kirchhoff index = 71/2", "71/2", 35.5, "L1.2.1", "L1_Crystal"),
    ExactInvariant("INV.VORT_4PI2_3", "Hopf vorticity integral I_vort = 4*pi^2/3", "4*pi**2/3", 4.0 * math.pi**2 / 3.0, "L0.3.1", "L0_Plenum"),
    ExactInvariant("INV.BPS_I6_7_8PI2", "Analytic BPS-Skyrme sextic I_6 = 7/(8*pi^2)", "7/(8*pi**2)", 7.0 / (8.0 * math.pi**2), "L3.2.0_HYDRO_SKYRME_FUNCTIONAL_EQUIVALENCE", "L3_Solitons"),
    ExactInvariant("INV.HILL_PEAK_2_SQRT2", "Schwarzschild Hill core-peak radius = 2 + sqrt(2)", "2 + sqrt(2)", 2.0 + math.sqrt(2.0), "L4.3.8_SCHWARZSCHILD_PLANE_AND_HILL_HORIZON_PINCHOFF", "L4_Gravity"),
    ExactInvariant("INV.PHOTON_U_2_SQRT3", "Fermat photon-sphere lapse u_ph = 2 - sqrt(3)", "2 - sqrt(3)", 2.0 - math.sqrt(3.0), "L4.3.11_KNDS_ZEROTH_LAW_QUASILOCAL_MASS_AND_SPINDLE_CORE", "L4_Gravity"),
    ExactInvariant("INV.SDS_CRIT_LAMBDA", "SdS core-peak coalescence 9 M^2 Lambda = (2-sqrt(2))^3/8", "(2 - sqrt(2))**3 / 8", ((2.0 - math.sqrt(2.0)) ** 3) / 8.0, "L4.3.11_KNDS_ZEROTH_LAW_QUASILOCAL_MASS_AND_SPINDLE_CORE", "L4_Gravity"),
    ExactInvariant("INV.RT0_SPEC_LOW_1_6", "RT0 fluid lower eigenvalue = 1/6", "1/6", 1.0 / 6.0, "L2.2.2_DISPHENOID_RT0_INVISCID_PORT_IMPEDANCE", "L2_Cell_Waves"),
    ExactInvariant("INV.RT0_SPEC_MID_1_4", "RT0 fluid middle eigenvalue = 1/4", "1/4", 0.25, "L2.2.2_DISPHENOID_RT0_INVISCID_PORT_IMPEDANCE", "L2_Cell_Waves"),
    ExactInvariant("INV.RT0_SPEC_HI_1_3", "RT0 fluid upper eigenvalue = 1/3", "1/3", 1.0 / 3.0, "L2.2.2_DISPHENOID_RT0_INVISCID_PORT_IMPEDANCE", "L2_Cell_Waves"),
    ExactInvariant("INV.B4_Z4_1111_3_64", "4D B_4 Kuhn [1111] TT quartic = 3/64", "3/64", 3.0 / 64.0, "L4.3.13_KUHN_3D_4D_MORSE_B4_GRAM_AND_1LOOP_TADPOLES", "L4_Gravity"),
    ExactInvariant("INV.TVOR_OPT_GAP_R2_2_3", "T_Vor r_1=2 scalar optical gap = 2/3", "2/3", 2.0 / 3.0, "L7.1.3_SYMANZIK_ALL_GRADE_ISOTROPY_AND_CHIRAL_DIRAC_DECOUPLING", "L7_UV_StrongField"),
    ExactInvariant("INV.TVOR_Z4_DIRAC_1_9", "T_Vor r_1=2 Dirac/Maxwell mode zeta4 = 1/9", "1/9", 1.0 / 9.0, "L7.1.3_SYMANZIK_ALL_GRADE_ISOTROPY_AND_CHIRAL_DIRAC_DECOUPLING", "L7_UV_StrongField"),
    ExactInvariant("INV.TVOR4D_SIMPLICES_48", "T_Vor x Z_T 48-simplex prism triangulation = 48", "48", 48.0, "L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE", "L4_Gravity"),
    ExactInvariant("INV.TVOR4D_ECR_LORENTZ_288", "48-simplex T_Vor x Z_T local SO+(1,3) gauge nullity = 288", "288", 288.0, "L4.3.9a_OPEN_TVOR_4D_SIMPLICIAL_MESH", "L4_Gravity"),
    ExactInvariant("INV.SMG_HPAIR_E0_SQRT3", "Single-site 48-O_h quartic H_pair ground energy E_0/G = -2*sqrt(3)", "-2*sqrt(3)", -2.0 * math.sqrt(3.0), "L5.3.2_OH_FIBER_WEYL_AUTOMORPHISM_BILINEAR_NOGO_AND_QUARTIC_SMG", "L5_Strong_Electroweak"),
    ExactInvariant("INV.PRISM_Z4_MIXED_11_144", "4D T_Vor x Z_T [1100] mixed Maxwell zeta4 = 11/144", "11/144", 11.0 / 144.0, "L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE", "L4_Gravity"),
    ExactInvariant("INV.CAVITATION_MARGIN_3_34", "Universal depressed-cubic vacuum cavitation bound q_eq/q_spin >= 3^(3/4)", "3**(3/4)", 3.0 ** 0.75, "L0.4.3_VACUUM_CAVITATION_SPINODAL_MARGIN_AND_NONLINEAR_LAMBDA_EXPANSION", "L0_Plenum"),
    ExactInvariant("INV.BCC_SINGLE_TASTE_1", "Projective O_h^D BCC V_0 Wilson/Shamir single electromagnetic taste N_taste^em = 1", "1", 1.0, "L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER", "L5_Strong_Electroweak"),
    ExactInvariant("INV.OHD_ORDER_96", "Order of 3D projective double-cover octahedral group |O_h^D| = 96", "96", 96.0, "L5.3.3_OH_2SITE_SMG_REAL_KD_5D_DOMAIN_WALL_AND_DOUBLE_COVER_NOGO", "L5_Strong_Electroweak"),
    ExactInvariant("INV.AC_DECOUPLING_1_45", "2-loop QED Appelquist-Carazzone heavy-fermion decoupling coefficient 1/45", "1/45", 1.0 / 45.0, "L6.9.2_OPEN_2LOOP_QED", "L6_Quantum_QED"),
    ExactInvariant("INV.SU3_CASIMIR_RATIO_9_4", "SU(3)_c quadratic Casimir scaling ratio C_2(8)/C_2(3) = 9/4", "9/4", 2.25, "L5.2.10_SYMANZIK_PHOTON_GLUON_ISOSPECTRALITY", "L5_Strong_Electroweak"),
    ExactInvariant("INV.BARYON_Y_OVER_V_SQRT3_2", "Equilateral 3-quark baryon Y-junction vs V-tiling length ratio sqrt(3)/2", "sqrt(3)/2", 0.5 * math.sqrt(3.0), "L5.2.10_SYMANZIK_PHOTON_GLUON_ISOSPECTRALITY", "L5_Strong_Electroweak"),
    ExactInvariant("INV.TSIRELSON_CHSH_2SQRT2", "Maximal quantum Bell-CHSH Tsirelson bound 2*sqrt(2) on Rat_2 FR spin singlet", "2*sqrt(2)", 2.0 * math.sqrt(2.0), "L3.2.4_LIGHT_NUCLEAR_MAGIC_FR_HELICITY_AND_COULOMB_SPLITTING", "L6_Quantum_QED"),
    ExactInvariant("INV.CUSTODIAL_RHO_1", "Custodial SU(2)_V electroweak tree-level parameter rho_tree = M_W^2/(M_Z^2 cos^2 theta_W) = 1", "1", 1.0, "L6.1.6_PATI_SALAM_SHAMIR_DW_AND_OVERLAP_GINSPARG_WILSON", "L5_Strong_Electroweak"),
    ExactInvariant("INV.TKEL_Z2_STABILIZER_RANK_13", "Periodic 24-edge T_Kel Z_2 bosonization cycle-stabilizer rank = 13 (10 plaquettes + 3 H_1(T^3))", "13", 13.0, "L6.3.3_OHD_BCC_SINGLE_TASTE_UNITARY_AUTOMATON_AND_3D_Z2_FLUX_LOOP_CAR", "L6_Quantum_QED"),
    ExactInvariant("INV.TKEL_Z2_SYZYGY_RANK_4", "Periodic 14-face T_Kel Z_2 2-cycle syzygy rank = 4 (1 3-cell Bianchi + 3 H_2(T^3))", "4", 4.0, "L6.3.3_OHD_BCC_SINGLE_TASTE_UNITARY_AUTOMATON_AND_3D_Z2_FLUX_LOOP_CAR", "L6_Quantum_QED"),
    ExactInvariant("INV.RS_SPIN32_TRACE_8", "4D Minkowski Rarita-Schwinger spin-3/2 projector trace Tr(P^(3/2)) = 8", "8", 8.0, "L6.1.7_TVOR_AND_OHD_BCC_FUNDAMENTAL_SPIN32_NULLITY_AND_ROTOR_CAUSALITY", "L6_Quantum_QED"),
    ExactInvariant("INV.WZW_NC3_PI0_COEFF_3", "N_c = 3 Wess-Zumino-Witten neutral-pion two-photon anomaly coefficient = 3", "3", 3.0, "L5.1.2_BIPARTITE_STRONG_CP_ZERO_AND_ANOMALY_KAPPA_CW_LOCK", "L6_Quantum_QED"),
    ExactInvariant("INV.LOVE_BH_K2_ZERO", "Schwarzschild black hole l=2 static tidal Love number k_2^BH = 0", "0", 0.0, "L7.3.3_RELATIVISTIC_HINDERER_LOVE_BH_NULLITY_AND_STRETCHED_HORIZON_QNM_ECHOES", "L7_UV_StrongField"),
    ExactInvariant("INV.LOVE_INCOMP_K2_3_4", "Newtonian incompressible Kelvin l=2 tidal Love number k_2^Newt(n=0) = 3/4", "3/4", 0.75, "L7.3.3_RELATIVISTIC_HINDERER_LOVE_BH_NULLITY_AND_STRETCHED_HORIZON_QNM_ECHOES", "L7_UV_StrongField"),
    ExactInvariant("INV.STRETCHED_HORIZON_RHO_SQ_3_2", "Universal KNdS thermal stretched-horizon thickness ratio (rho_*/d_K)^2 = 3/2", "3/2", 1.5, "L8.1.3_CURVED_FLRW_EOS_HIERARCHY_AND_KNDS_THERMAL_HORIZON", "L8_Cosmology"),
    ExactInvariant("INV.WILDERMUTH_LS_SPLIT_3_2", "Pauli-allowed A=7 Wildermuth L=1 (x) S=1/2 spin-orbit Lande splitting = 3/2", "3/2", 1.5, "L3.2.4_LIGHT_NUCLEAR_MAGIC_FR_HELICITY_AND_COULOMB_SPLITTING", "L3_Solitons"),
    ExactInvariant("INV.WF4_ORDER_1152", "Order of 4D 24-cell symmetry group |W(F_4)| = 1152 (exact 4D spherical 4-design)", "1152", 1152.0, "L4.4.4_FOUR_DIM_REGULATOR_PARETO_24CELL_LEAPFROG_AND_BOSONIC_CTAU_LOCK", "L4_Gravity"),
    ExactInvariant("INV.B4_HOOKE_SHEAR_CURV_16_3", "4D B_4 hypercubic Hooke c_tau=1 bosonic shear curvature = 16/3", "16/3", 16.0 / 3.0, "L4.4.4_FOUR_DIM_REGULATOR_PARETO_24CELL_LEAPFROG_AND_BOSONIC_CTAU_LOCK", "L4_Gravity"),
    ExactInvariant("INV.FINE_VISIBILITY_INV_SQRT2", "Fine-polytope local hidden-variable Bell-CHSH visibility ceiling v* = 1/sqrt(2)", "1/sqrt(2)", 1.0 / math.sqrt(2.0), "L6.2.4_KOOPMAN_AUTOMATON_LOCAL_BATH_NOGOS_AND_S3_MODULI_NECESSITY", "L6_Quantum_QED"),
    ExactInvariant("INV.BOLTZMANN_CONFORMAL_ZETA_5_432", "Relativistic Boltzmann-BGK ultrarelativistic bulk-viscosity conformal coefficient zeta_q/(w tau_R) ~ (5/432) z^4 (enthalpy w = eps + p)", "5/432", 5.0 / 432.0, "L0.4.8_KINETIC_BOLTZMANN_BGK_IS_AND_3GRID_NONBELTRAMI_NS_NEC", "L0_Plenum"),
    ExactInvariant("INV.HARTLE_THORNE_BH_IBAR_4", "Kerr/Schwarzschild black hole dimensionless Hartle-Thorne moment of inertia limit I_bar^BH = 4", "4", 4.0, "L7.3.5_HARTLE_THORNE_ILOVEQ_AND_KERR_BOLTZMANN_SUPERRADIANT_STABILIZATION", "L7_UV_StrongField"),
    ExactInvariant("INV.WERNER_PURE_SINGLET_WMIN_HALF", "2-qubit Stratonovich-Weyl pure singlet Wigner negativity amplitude |W_min(v=1)| = 1/2", "1/2", 0.5, "L6.2.5_BOHR_VAN_LEEUWEN_SIGNALLING_NOGOS_AND_JOINT_M2_WIGNER_NEGATIVITY_NECESSITY", "L6_Quantum_QED"),
    ExactInvariant("INV.GV_INTRACELL_SHAMIR_SITES_12", "Intra-cell [0,4)^3 12-Vortoid internal Shamir domain-wall mode count L_s = 12 (0 extra spatial dims)", "12", 12.0, "L4.4.6_3D_SUPERCELL_INTRACELL_12VORTOID_SHAMIR_AND_FLOQUET_LIV_NOGO", "L4_Gravity"),
    ExactInvariant("INV.HALL_BELL_MIN_L1_2SQRT2", "Hall (2010) minimal measurement-dependence L1 distance M_L1 = (2*sqrt(2) - 2) / 3 for Tsirelson CHSH", "(2*sqrt(2) - 2)/3", (2.0 * math.sqrt(2.0) - 2.0) / 3.0, "L6.2.6_SPACETIME_BELL_DICHOTOMY_BG_MEMORY_NOGOS_AND_HORIZON_GATE4", "L6_Quantum_QED"),
    ExactInvariant("INV.GARG_MERMIN_EFFICIENCY_CRIT", "Garg-Mermin (1987) local hidden-variable detection-efficiency ceiling eta_max = 2*(sqrt(2) - 1) for 2*sqrt(2) CHSH", "2*(sqrt(2) - 1)", 2.0 * (math.sqrt(2.0) - 1.0), "L6.2.6_SPACETIME_BELL_DICHOTOMY_BG_MEMORY_NOGOS_AND_HORIZON_GATE4", "L6_Quantum_QED"),
    ExactInvariant("INV.RENOU_COMPLEX_NETWORK_6SQRT2", "Renou et al. (2021) complex-QM entanglement-swapping network Bell optimum T_C = 6*sqrt(2) (vs real-QM ceiling <= 7.6605)", "6*sqrt(2)", 6.0 * math.sqrt(2.0), "L6.2.7_WOOD_SPEKKENS_MSRJD_DIFFUSIVE_FR_AND_COMMUTING_GELFAND_NOGOS", "L6_Quantum_QED"),
    ExactInvariant("INV.SU2_DIFFUSIVE_SIGN_GAP_3_4", "Exact j=1/2 SU(2) Laplacian gap j(j+1) = 3/4 governing classical diffusive chi_FR=-1 fermion-sign SNR decay exp(-(3/4) D t_E)", "3/4", 0.75, "L6.2.7_WOOD_SPEKKENS_MSRJD_DIFFUSIVE_FR_AND_COMMUTING_GELFAND_NOGOS", "L6_Quantum_QED"),
    ExactInvariant("INV.GROENEWOLD_DEG3_ANOMALY_3", "Groenewold-van Hove (1946) degree-3 Moyal star-bracket anomaly magnitude |[q^3,p^3]_M - 3[q^2 p, q p^2]_M|/hbar^2 = 3", "3", 3.0, "L6.2.8_PLENUM_J_CONJUGATION_GAUGE_BKSF_DH_AND_LIE_POISSON_GVH", "L6_Quantum_QED"),
    ExactInvariant("INV.SW_PURE_SINGLET_NEGATIVITY_1_3", "Exact S^2 x S^2 Stratonovich-Weyl pure-singlet phase-space negativity N_-^SW(v=1) = 1/3", "1/3", 1.0 / 3.0, "L6.2.8_PLENUM_J_CONJUGATION_GAUGE_BKSF_DH_AND_LIE_POISSON_GVH", "L6_Quantum_QED"),
    ExactInvariant("INV.WEDGE_SQRT_CUSP_SLOPE_PI_8", "Exact factorized S^2 sqrt(|u|)-cusp small-angle wedge slope C_{1/2} = pi/8 (vs. 1/2 for 1 - cos theta)", "pi/8", math.pi / 8.0, "L6.2.9_POST_PALMER_TOLERANCE_LYAPUNOV_EMISSION_KL_W_ZIGZAG_AND_HANDLE_NOGOS", "L6_Quantum_QED"),
    ExactInvariant("INV.CAT_MAP_LYAPUNOV_GOLDEN", "Exact 2D symplectic Arnold cat-map Lyapunov multiplier (3 + sqrt(5))/2 = phi^2", "(3 + sqrt(5))/2", 0.5 * (3.0 + math.sqrt(5.0)), "L6.2.9_POST_PALMER_TOLERANCE_LYAPUNOV_EMISSION_KL_W_ZIGZAG_AND_HANDLE_NOGOS", "L6_Quantum_QED"),
    ExactInvariant("INV.ADLER_SU3_DIRECT_OVER_TENSOR_LIE_1_5", "Ratio dim(su(3)+su(3))/dim(su(9)) = 16/80 = 1/5 quantifying local link-matrix vs two-body tensor Lie-algebra deficit", "1/5", 0.2, "L6.2.10_ADLER_TRACE_DYNAMICS_AND_BARANDES_INDIVISIBLE_STOCHASTIC_AUDIT", "L6_Quantum_QED"),
    ExactInvariant("INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27", "Maximal 3x3 Jarlskog unistochasticity invariant 4*J_max^2 = 1/27 attained by the uniform Fourier transition matrix", "1/27", 1.0 / 27.0, "L6.2.10_ADLER_TRACE_DYNAMICS_AND_BARANDES_INDIVISIBLE_STOCHASTIC_AUDIT", "L6_Quantum_QED"),
)


class OperatorBank:
    """Registry of canonical VPFT operators and exact structural invariants."""

    def __init__(self) -> None:
        self._ops: Dict[str, OperatorSpec] = {}
        self._invariants: Tuple[ExactInvariant, ...] = EXACT_INVARIANT_REGISTRY
        self._register_defaults()

    def register(self, spec: OperatorSpec) -> None:
        self._ops[spec.op_id] = spec

    def get(self, op_id: str) -> OperatorSpec:
        return self._ops[op_id]

    def list_ops(self, sector: Optional[str] = None, dim: Optional[int] = None) -> List[OperatorSpec]:
        out = list(self._ops.values())
        if sector is not None:
            out = [op for op in out if op.sector == sector]
        if dim is not None:
            out = [op for op in out if op.hilbert_dim == dim]
        return sorted(out, key=lambda o: o.op_id)

    @property
    def invariants(self) -> Tuple[ExactInvariant, ...]:
        return self._invariants

    def _register_defaults(self) -> None:
        # --- L1_Crystal: G_V Kronecker & Color/Bipartite Operators ---
        self.register(
            OperatorSpec(
                op_id="GV.A_KRON",
                sector="L1_Crystal",
                dag_node="L1.2.2_GV_KRONECKER_SU3_COMMUTANT",
                hilbert_dim=12,
                params=(),
                symmetry_group="O_h",
                description="12x12 G_V adjacency matrix in Kronecker (bip x axis x twin) basis",
                eval_fn=lambda **kw: _gv_kronecker_bundle()["A_kron"].astype(complex),
            )
        )
        self.register(
            OperatorSpec(
                op_id="GV.L_CHIRAL",
                sector="L1_Crystal",
                dag_node="L1.2.2_GV_KRONECKER_SU3_COMMUTANT",
                hilbert_dim=12,
                params=(),
                symmetry_group="O_h",
                description="12x12 G_V chiral Laplacian L_K = 4 I_12 - A_GV",
                eval_fn=lambda **kw: _gv_kronecker_bundle()["L_chiral"].astype(complex),
            )
        )
        self.register(
            OperatorSpec(
                op_id="GV.P_TWIN_ODD",
                sector="L1_Crystal",
                dag_node="L1.2.2_GV_KRONECKER_SU3_COMMUTANT",
                hilbert_dim=12,
                params=(),
                symmetry_group="O_h x SU(3)_c x SU(2)_bip",
                description="12x12 twin-odd 6D color dipole projector P_-^twin",
                eval_fn=lambda **kw: _gv_kronecker_bundle()["P_twin_odd"].astype(complex),
            )
        )
        self.register(
            OperatorSpec(
                op_id="GV.P_TWIN_SYM",
                sector="L1_Crystal",
                dag_node="L1.2.2_GV_KRONECKER_SU3_COMMUTANT",
                hilbert_dim=12,
                params=(),
                symmetry_group="O_h",
                description="12x12 twin-symmetric 6D projector P_+^twin",
                eval_fn=lambda **kw: _gv_kronecker_bundle()["P_twin_sym"].astype(complex),
            )
        )
        self.register(
            OperatorSpec(
                op_id="GV.SU3_ODD_CASIMIR",
                sector="L5_Strong_Electroweak",
                dag_node="L1.2.2_GV_KRONECKER_SU3_COMMUTANT",
                hilbert_dim=12,
                params=(),
                symmetry_group="SU(3)_c",
                description="12x12 quadratic SU(3)_c Casimir sum_a T_a^2 on twin-odd sector (= 4/3 P_-^twin)",
                eval_fn=lambda **kw: sum(g @ g for g in gv_su3_odd_generators()),
            )
        )
        self.register(
            OperatorSpec(
                op_id="GV.SU2_BIP_CASIMIR",
                sector="L5_Strong_Electroweak",
                dag_node="L1.2.2_GV_KRONECKER_SU3_COMMUTANT",
                hilbert_dim=12,
                params=(),
                symmetry_group="SU(2)_bip",
                description="12x12 quadratic SU(2)_bip Casimir sum_b S_b^2 on twin-odd sector (= 3/4 P_-^twin)",
                eval_fn=lambda **kw: sum(g @ g for g in gv_su2_bip_generators()),
            )
        )

        # --- L5_Maxwell / L6 / L7: 3D T_Vor, T_Del, T_Kel Operators ---
        self.register(
            OperatorSpec(
                op_id="TVOR.DELTA_0",
                sector="L7_UV_StrongField",
                dag_node="L7.1.3_SYMANZIK_ALL_GRADE_ISOTROPY_AND_CHIRAL_DIRAC_DECOUPLING",
                hilbert_dim=2,
                params=("k3", "r1", "single_lc", "a_shift"),
                symmetry_group="O_h",
                description="2x2 0-form scalar Hodge Laplacian on T_Vor",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), r1=2.0, single_lc=True, a_shift=(0.0, 0.0, 0.0), **kw: tvor_grade_laplacians(k3, r1=r1, single_lc=single_lc, a_shift=a_shift)[0],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.DELTA_1",
                sector="L5_Maxwell",
                dag_node="L5.2.5_NATIVE_DEC_MAXWELL_VARIATIONAL_CONVERSION",
                hilbert_dim=14,
                params=("k3", "r1", "single_lc", "a_shift"),
                symmetry_group="O_h",
                description="14x14 1-form full Hodge Laplacian on T_Vor",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), r1=2.0, single_lc=True, a_shift=(0.0, 0.0, 0.0), **kw: tvor_grade_laplacians(k3, r1=r1, single_lc=single_lc, a_shift=a_shift)[1],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.DELTA_1_TRANS",
                sector="L5_Maxwell",
                dag_node="L5.2.7_DUAL_ISOSPECTRALITY_SYMANZIK_YM_AND_WARD_PHOTON_MASS",
                hilbert_dim=14,
                params=("k3", "r1", "single_lc", "a_shift"),
                symmetry_group="O_h",
                description="14x14 transverse DEC Maxwell curl-curl operator on T_Vor",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), r1=2.0, single_lc=True, a_shift=(0.0, 0.0, 0.0), **kw: tvor_grade_laplacians(k3, r1=r1, single_lc=single_lc, a_shift=a_shift)[2],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.DELTA_2",
                sector="L5_Maxwell",
                dag_node="L7.1.3_SYMANZIK_ALL_GRADE_ISOTROPY_AND_CHIRAL_DIRAC_DECOUPLING",
                hilbert_dim=24,
                params=("k3", "r1", "single_lc", "a_shift"),
                symmetry_group="O_h",
                description="24x24 2-form Hodge Laplacian on T_Vor",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), r1=2.0, single_lc=True, a_shift=(0.0, 0.0, 0.0), **kw: tvor_grade_laplacians(k3, r1=r1, single_lc=single_lc, a_shift=a_shift)[3],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.DELTA_3",
                sector="L7_UV_StrongField",
                dag_node="L4.3.13_KUHN_3D_4D_MORSE_B4_GRAM_AND_1LOOP_TADPOLES",
                hilbert_dim=12,
                params=("k3", "r1", "single_lc", "a_shift"),
                symmetry_group="O_h",
                description="12x12 3-form Hodge Laplacian on T_Vor (invariant across r_1 in single_lc family)",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), r1=2.0, single_lc=True, a_shift=(0.0, 0.0, 0.0), **kw: tvor_grade_laplacians(k3, r1=r1, single_lc=single_lc, a_shift=a_shift)[4],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.WITTEN_LEO",
                sector="L7_UV_StrongField",
                dag_node="L7.1.5_WITTEN_PAULI_LICHNEROWICZ_SUPERTRACE_AND_OPTICAL_GAP",
                hilbert_dim=26,
                params=("k3", "r1", "single_lc", "a_shift"),
                symmetry_group="O_h",
                description="26x26 Witten SUSY even->odd operator L_eo on T_Vor",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), r1=2.0, single_lc=True, a_shift=(0.0, 0.0, 0.0), **kw: tvor_witten_leo(k3, r1=r1, single_lc=single_lc, a_shift=a_shift),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.H_KD_52",
                sector="L6_Quantum_QED",
                dag_node="L6.1.0_TVOR_DIRAC_DOUBLET",
                hilbert_dim=52,
                params=("k3", "r1", "single_lc", "a_shift"),
                symmetry_group="O_h",
                description="52x52 Hermitian Kahler-Dirac operator on T_Vor",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), r1=2.0, single_lc=True, a_shift=(0.0, 0.0, 0.0), **kw: tvor_h_kd_52(k3, r1=r1, single_lc=single_lc, a_shift=a_shift),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.GAMMA_52",
                sector="L6_Quantum_QED",
                dag_node="L7.1.5_WITTEN_PAULI_LICHNEROWICZ_SUPERTRACE_AND_OPTICAL_GAP",
                hilbert_dim=52,
                params=(),
                symmetry_group="O_h",
                description="52x52 even/odd grading operator Gamma_52 on T_Vor",
                eval_fn=lambda **kw: tvor_gamma_52(),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TDEL.K_DUAL",
                sector="L5_Maxwell",
                dag_node="L5.2.6_DUAL_TDEL_SODALITE_MAXWELL_AND_ZERO_BIREFRINGENCE",
                hilbert_dim=24,
                params=("k3", "r1"),
                symmetry_group="O_h",
                description="24x24 dual sodalite Maxwell operator K_Del(k; r1)",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), r1=2.0, **kw: tdel_k_dual(k3, r1=r1),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TKEL.M_YM",
                sector="L5_Strong_Electroweak",
                dag_node="L5.2.7_DUAL_ISOSPECTRALITY_SYMANZIK_YM_AND_WARD_PHOTON_MASS",
                hilbert_dim=24,
                params=("k3",),
                symmetry_group="O_h",
                description="24x24 dual-Kelvin Symanzik Yang-Mills operator K_Kel(k)",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), **kw: tkel_m_ym(k3),
            )
        )

        # --- L4_Gravity / S1 / S3: 4D T_Vor x Z_T Prism Complex (104 = 52 + 52) ---
        self.register(
            OperatorSpec(
                op_id="TVOR4D.DELTA_0",
                sector="L4_Gravity",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=2,
                params=("k4", "r1", "c_tau", "single_lc"),
                symmetry_group="O_h x Z_2^T",
                description="2x2 4D scalar Hodge Laplacian on T_Vor x Z_T",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), r1=2.0, c_tau=1.0, single_lc=True, **kw: tvor4d_grade_laplacians(k4, r1=r1, c_tau=c_tau, single_lc=single_lc)[0],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR4D.DELTA_1",
                sector="L4_Gravity",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=16,
                params=("k4", "r1", "c_tau", "single_lc"),
                symmetry_group="O_h x Z_2^T",
                description="16x16 4D 1-form Hodge Laplacian on T_Vor x Z_T",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), r1=2.0, c_tau=1.0, single_lc=True, **kw: tvor4d_grade_laplacians(k4, r1=r1, c_tau=c_tau, single_lc=single_lc)[1],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR4D.DELTA_2",
                sector="L4_Gravity",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=38,
                params=("k4", "r1", "c_tau", "single_lc"),
                symmetry_group="O_h x Z_2^T",
                description="38x38 4D 2-form Hodge Laplacian on T_Vor x Z_T",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), r1=2.0, c_tau=1.0, single_lc=True, **kw: tvor4d_grade_laplacians(k4, r1=r1, c_tau=c_tau, single_lc=single_lc)[2],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR4D.DELTA_3",
                sector="L4_Gravity",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=36,
                params=("k4", "r1", "c_tau", "single_lc"),
                symmetry_group="O_h x Z_2^T",
                description="36x36 4D 3-form Hodge Laplacian on T_Vor x Z_T",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), r1=2.0, c_tau=1.0, single_lc=True, **kw: tvor4d_grade_laplacians(k4, r1=r1, c_tau=c_tau, single_lc=single_lc)[3],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR4D.DELTA_4",
                sector="L4_Gravity",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=12,
                params=("k4", "r1", "c_tau", "single_lc"),
                symmetry_group="O_h x Z_2^T",
                description="12x12 4D 4-form Hodge Laplacian on T_Vor x Z_T",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), r1=2.0, c_tau=1.0, single_lc=True, **kw: tvor4d_grade_laplacians(k4, r1=r1, c_tau=c_tau, single_lc=single_lc)[4],
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR4D.WITTEN_LEO_52",
                sector="L7_UV_StrongField",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=52,
                params=("k4", "r1", "c_tau", "single_lc"),
                symmetry_group="O_h x Z_2^T",
                description="52x52 4D Witten even->odd block L^(4)_eo on T_Vor x Z_T",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), r1=2.0, c_tau=1.0, single_lc=True, **kw: tvor4d_witten_leo_52(k4, r1=r1, c_tau=c_tau, single_lc=single_lc),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR4D.H_KD_104",
                sector="L7_UV_StrongField",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=104,
                params=("k4", "r1", "c_tau", "single_lc"),
                symmetry_group="O_h x Z_2^T",
                description="104x104 Hermitian 4D Kahler-Dirac operator on T_Vor x Z_T",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), r1=2.0, c_tau=1.0, single_lc=True, **kw: tvor4d_h_kd_104(k4, r1=r1, c_tau=c_tau, single_lc=single_lc),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR4D.GAMMA_104",
                sector="L7_UV_StrongField",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=104,
                params=(),
                symmetry_group="O_h x Z_2^T",
                description="104x104 4D even/odd grading operator Gamma_104 on T_Vor x Z_T",
                eval_fn=lambda **kw: tvor4d_gamma_104(),
            )
        )

        # --- L4_Gravity: 3D & 4D Kuhn Simplicial Cartan-Regge Hessians ---
        self.register(
            OperatorSpec(
                op_id="KUHN3D.H9",
                sector="L4_Gravity",
                dag_node="L4.3.13_KUHN_3D_4D_MORSE_B4_GRAM_AND_1LOOP_TADPOLES",
                hilbert_dim=9,
                params=("k3",),
                symmetry_group="S_3 x Z_2",
                description="9x9 3D spatial Kuhn simplicial TEGR Hessian",
                eval_fn=lambda k3=(0.23, -0.41, 0.57), **kw: kuhn3d_h9(k3),
            )
        )
        self.register(
            OperatorSpec(
                op_id="KUHN4D.H16",
                sector="L4_Gravity",
                dag_node="L4.3.13_KUHN_3D_4D_MORSE_B4_GRAM_AND_1LOOP_TADPOLES",
                hilbert_dim=16,
                params=("k4",),
                symmetry_group="S_4 x Z_2",
                description="16x16 single-orientation 4D Kuhn simplicial TEGR Hessian",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), **kw: kuhn4d_h16(k4),
            )
        )
        self.register(
            OperatorSpec(
                op_id="KUHN4D.H16_B4",
                sector="L4_Gravity",
                dag_node="L4.3.13_KUHN_3D_4D_MORSE_B4_GRAM_AND_1LOOP_TADPOLES",
                hilbert_dim=16,
                params=("k4", "c_tau"),
                symmetry_group="B_4",
                description="16x16 B_4-symmetrized 4D Kuhn simplicial TEGR Hessian",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), c_tau=1.0, **kw: kuhn4d_h16_b4(k4, c_tau=c_tau),
            )
        )
        self.register(
            OperatorSpec(
                op_id="KUHN4D.H22_COV",
                sector="L4_Gravity",
                dag_node="L4.3.13_KUHN_3D_4D_MORSE_B4_GRAM_AND_1LOOP_TADPOLES",
                hilbert_dim=22,
                params=("k4", "c_tau"),
                symmetry_group="B_4",
                description="22x22 covariant Stueckelberg 4D B_4 Kuhn Hessian",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), c_tau=1.0, **kw: kuhn4d_h22_cov(k4, c_tau=c_tau),
            )
        )

        # --- v1.1 Frontier Operators (S1, S2, S4) ---
        self.register(
            OperatorSpec(
                op_id="TVOR4D.H16_PRISM_ECR",
                sector="L4_Gravity",
                dag_node="L4.3.15_TVOR4D_PRISM_48SIMPLEX_TORSION_AND_ANISO_SUPERTRACE",
                hilbert_dim=16,
                params=("k4", "c_tau"),
                symmetry_group="O_h x Z_2^T",
                description="16x16 Bloch (1,2,-4) simplicial TEGR Hessian assembled over the 48 conforming 4-simplices of T_Vor x Z_T",
                eval_fn=lambda k4=(0.19, 0.23, -0.41, 0.57), c_tau=1.0, **kw: tvor4d_h16_prism_ecr(k4, c_tau=c_tau),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.H_KD_REAL_52",
                sector="L5_Strong_Electroweak",
                dag_node="L6.1.0_TVOR_DIRAC_DOUBLET",
                hilbert_dim=52,
                params=("k3", "r1", "single_lc"),
                symmetry_group="O_h",
                description="52x52 real skew-symmetric Kahler-Dirac operator K_KD = -i H_KD at Gamma (Majorana N_taste=1 basis)",
                eval_fn=lambda k3=(0.0, 0.0, 0.0), r1=2.0, single_lc=True, **kw: tvor_h_kd_real_52(k3, r1=r1, single_lc=single_lc),
            )
        )
        self.register(
            OperatorSpec(
                op_id="SMG.H_PAIR_2SITE_Q0",
                sector="L5_Strong_Electroweak",
                dag_node="L5.3.2_OH_FIBER_WEYL_AUTOMORPHISM_BILINEAR_NOGO_AND_QUARTIC_SMG",
                hilbert_dim=70,
                params=("g_over_t",),
                symmetry_group="Sp(4) x U(1)_V",
                description="70x70 half-filled 2-site 4-mode/site Sp(4) pair-singlet SMG toy-cluster Hamiltonian with finite hopping t != 0",
                eval_fn=lambda g_over_t=4.0, **kw: smg_h_pair_2site_q0(g_over_t=g_over_t),
            )
        )
        self.register(
            OperatorSpec(
                op_id="SEAM.BRAZOVSKII_SHELL_K",
                sector="L1_Crystal",
                dag_node="L1.1.4_ALEXANDER_MCTAGUE_BCC_KELVIN_NUCLEATION_SELECTION",
                hilbert_dim=12,
                params=(),
                symmetry_group="O_h",
                description="12x12 <110> BCC reciprocal-shell fluid enstrophy/hyperenstrophy Brazovskii quadratic+triad operator",
                eval_fn=lambda **kw: seam_brazovskii_shell_k(),
            )
        )

        # --- v1.2 Frontier Operators (L5.3.1 O_h^D BCC, L0.4.9 Weinberg, L4.3.9 Symplectic, L4.4.9 SO(3) LIV) ---
        self.register(
            OperatorSpec(
                op_id="BCC.H_WILSON_OHD_8",
                sector="L5_Strong_Electroweak",
                dag_node="L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER",
                hilbert_dim=8,
                params=("k3", "r_w"),
                symmetry_group="O_h^D",
                description="8x8 projective double-cover O_h^D BCC V_0 Wilson-Dirac Hamiltonian isolating N_taste^em = 1 at Gamma",
                eval_fn=lambda k3=(0.0, 0.0, 0.0), r_w=1.0, **kw: ohd_bcc_wilson_8(k3, r_w=r_w),
            )
        )
        self.register(
            OperatorSpec(
                op_id="PLENUM.WEINBERG_4FORM_JACOBIAN",
                sector="L0_Plenum",
                dag_node="L0.4.9_OPEN",
                hilbert_dim=4,
                params=(),
                symmetry_group="Diff_4",
                description="4x4 block diagnostic contrasting Weinberg singular scalar Hessian vs non-singular VPFT 4-form relaxation Jacobian",
                eval_fn=lambda **kw: plenum_weinberg_4form_relaxation_matrix(),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR4D.SYMPLECTIC_STEP_32",
                sector="L4_Gravity",
                dag_node="L4.3.9_OPEN_4D_CONVERGENCE",
                hilbert_dim=32,
                params=("k3",),
                symmetry_group="O_h x Z_2",
                description="32x32 Velocity-Verlet symplectic companion matrix on the 48-simplex Lorentzian T_Vor x Z_T prism acoustic stiffness",
                eval_fn=lambda k3=(0.19, -0.27, 0.31), **kw: tvor4d_symplectic_step_32(k3, dt_over_dx=0.25),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TVOR.LIV_SO3_TRACE_3",
                sector="L4_Gravity",
                dag_node="L4.4.9_OPEN_BOOST_CPS",
                hilbert_dim=3,
                params=(),
                symmetry_group="SO(3)",
                description="3x3 O_h-isotropic 1-loop speed-mismatch tensor demonstrating exact invariance under 3D SO(3) polycrystalline averaging",
                eval_fn=lambda **kw: tvor_polycrystalline_so3_liv_3(),
            )
        )

        # --- v1.3 Frontier Operators (QM Automaton, Z_2 CAR, SU(3) Diquark, EW Custodial) ---
        self.register(
            OperatorSpec(
                op_id="BCC.U_TROTTER_OHD_8",
                sector="L6_Quantum_QED",
                dag_node="L5.3.4_OHD_DOUBLE_COVER_BCC_SINGLE_TASTE_CHIRAL_DOMAIN_WALL_AND_UEHLING_LOCK",
                hilbert_dim=8,
                params=("k3", "dt", "r_w"),
                symmetry_group="O_h^D",
                description="8x8 symmetric Strang-Trotter single-taste unitary Dirac cellular automaton on O_h^D BCC V_0",
                eval_fn=lambda k3=(0.19, -0.27, 0.31), dt=0.1, r_w=1.0, **kw: ohd_bcc_trotter_step_8(k3, dt=dt, r_w=r_w),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QM.LEVIN_WEN_Z2_PLAQUETTE_16",
                sector="L6_Quantum_QED",
                dag_node="L6.9.1_OPEN_BORN_BELL",
                hilbert_dim=16,
                params=(),
                symmetry_group="Z_2^gauge",
                description="16x16 4-link Z_2 plaquette stabilizer W_p = X_0 X_1 X_2 X_3 commuting with local weight-2 Majorana bonds",
                eval_fn=lambda **kw: levin_wen_z2_plaquette_16(),
            )
        )
        self.register(
            OperatorSpec(
                op_id="TKEL.SU3_DIQUARK_ANTISYM_9",
                sector="L5_Strong_Electroweak",
                dag_node="L5.2.10_SYMANZIK_PHOTON_GLUON_ISOSPECTRALITY",
                hilbert_dim=9,
                params=(),
                symmetry_group="SU(3)_c",
                description="9x9 SU(3)_c color antisymmetrizer P_{3bar} on 3 (x) 3 locking baryon Y-junction color singlet",
                eval_fn=lambda **kw: tkel_su3_diquark_antisym_9(),
            )
        )
        self.register(
            OperatorSpec(
                op_id="EW.CUSTODIAL_MASS_4",
                sector="L5_Strong_Electroweak",
                dag_node="L6.1.6_PATI_SALAM_SHAMIR_DW_AND_OVERLAP_GINSPARG_WILSON",
                hilbert_dim=4,
                params=(),
                symmetry_group="SU(2)_V x U(1)_em",
                description="4x4 electroweak (W^1,W^2,W^3,B) tree-level squared-mass matrix obeying m_gamma=0 and custodial rho_tree=1",
                eval_fn=lambda **kw: ew_custodial_boson_mass_4(),
            )
        )

        # --- v1.4 Frontier Operators (3D Bulk Z_2 Cycle, 4D SU(2) Real Theta, IS Viscous, Spin-3/2 P32) ---
        self.register(
            OperatorSpec(
                op_id="QM.TKEL_BULK_Z2_CYCLE_24",
                sector="L6_Quantum_QED",
                dag_node="L6.3.3_OHD_BCC_SINGLE_TASTE_UNITARY_AUTOMATON_AND_3D_Z2_FLUX_LOOP_CAR",
                hilbert_dim=24,
                params=(),
                symmetry_group="O_h x Z_2^gauge",
                description="24x24 edge-cycle orthogonal projector on periodic 3D T_Kel=(12,24,14,2) with Tr=13 (10 plaquettes + 3 H_1(T^3))",
                eval_fn=lambda **kw: tkel_bulk_z2_cycle_projector_24(),
            )
        )
        self.register(
            OperatorSpec(
                op_id="EW.SU2_REAL_THETA_8",
                sector="L5_Strong_Electroweak",
                dag_node="L5.3.6_WITTEN_SU2_GLOBAL_ANOMALY_QUARK_LEPTON_LOCK_AND_CUSTODIAL_RHO_IDENTITY",
                hilbert_dim=8,
                params=(),
                symmetry_group="Spin(4) x SU(2)_L",
                description="8x8 4D Euclidean SU(2)_L real-structure matrix C_4 (x) (i tau_2) obeying Theta^2 = +I_8",
                eval_fn=lambda **kw: su2_real_structure_theta_8(),
            )
        )
        self.register(
            OperatorSpec(
                op_id="PLENUM.ISRAEL_STEWART_VISCOUS_3",
                sector="L0_Plenum",
                dag_node="L0.4.6_MULTIFLUX_DIOPHANTINE_4FORM_BOUND_AND_LOW_RANK_LANDSCAPE_NOGO",
                hilbert_dim=3,
                params=(),
                symmetry_group="Diff_4",
                description="3x3 causal 1st-order Israel-Stewart bulk-viscous free-boundary 4-form relaxation Jacobian",
                eval_fn=lambda **kw: plenum_israel_stewart_viscous_3(),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QED.RARITA_SCHWINGER_P32_16",
                sector="L6_Quantum_QED",
                dag_node="L6.1.7_TVOR_AND_OHD_BCC_FUNDAMENTAL_SPIN32_NULLITY_AND_ROTOR_CAUSALITY",
                hilbert_dim=16,
                params=("p4",),
                symmetry_group="SO+(1,3)",
                description="16x16 covariant 4D Minkowski Rarita-Schwinger spin-3/2 projector P^(3/2) obeying P^2=P, p.P=gamma.P=0, Tr=8",
                eval_fn=lambda p4=(1.5, 0.3, -0.4, 0.5), **kw: rarita_schwinger_spin32_proj_16(p4),
            )
        )

        # --- v1.5 Frontier Operators (Hinderer Love, Unitary Echo Cavity, Sachs Focusing, Wildermuth A=7) ---
        self.register(
            OperatorSpec(
                op_id="STAR.HINDERER_TIDAL_SCHWARZSCHILD_2",
                sector="L7_UV_StrongField",
                dag_node="L7.3.3_RELATIVISTIC_HINDERER_LOVE_BH_NULLITY_AND_STRETCHED_HORIZON_QNM_ECHOES",
                hilbert_dim=2,
                params=("r_over_m",),
                symmetry_group="SO(3)",
                description="2x2 exterior Schwarzschild static l=2 Hinderer tidal companion matrix obeying exact polynomial horizon branch H_reg=r(r-2) (k_2^BH=0)",
                eval_fn=lambda r_over_m=4.0, **kw: hinderer_tidal_schwarzschild_2(r_over_m=r_over_m, ell=2),
            )
        )
        self.register(
            OperatorSpec(
                op_id="REMNANT.UNITARY_CAVITY_SCATTER_2",
                sector="L7_UV_StrongField",
                dag_node="L8.1.3_CURVED_FLRW_EOS_HIERARCHY_AND_KNDS_THERMAL_HORIZON",
                hilbert_dim=2,
                params=("omega",),
                symmetry_group="U(2)",
                description="2x2 lossless unitary photon-sphere barrier + reflective stretched-horizon cavity scattering S-matrix (S^dag S = I_2, |det S| = 1)",
                eval_fn=lambda omega=0.35, **kw: remnant_unitary_cavity_scatter_2(omega=omega),
            )
        )
        self.register(
            OperatorSpec(
                op_id="COSMO.SACHS_OPTICAL_FOCUSING_2",
                sector="L8_Cosmology",
                dag_node="L8.1.1",
                hilbert_dim=2,
                params=("z",),
                symmetry_group="Sp(2,R)",
                description="2x2 zero-shear relativistic Sachs optical focusing matrix obeying Tr=0 and R_focus <= 0 for NEC-focusing, SEC-compliant Copernican matter (w >= -1/3, Omega_Lambda=0)",
                eval_fn=lambda z=0.50, **kw: sachs_optical_focusing_2(omega_m=0.30, z=z),
            )
        )
        self.register(
            OperatorSpec(
                op_id="NUCLEAR.WILDERMUTH_LS_6",
                sector="L3_Solitons",
                dag_node="L3.2.4_LIGHT_NUCLEAR_MAGIC_FR_HELICITY_AND_COULOMB_SPLITTING",
                hilbert_dim=6,
                params=(),
                symmetry_group="SU(2)",
                description="6x6 spin-orbit operator L.S on Pauli-allowed A=7 (alpha+3He/t) L=1 (x) S=1/2 Wildermuth P-wave space locking {3/2^-, 1/2^-} splitting = 3/2",
                eval_fn=lambda **kw: wildermuth_ls_6(),
            )
        )

        # --- v1.6 Frontier Operators (Disphenoid Bipartite Port, 24-Cell W(F_4), S^3 Hopf Hessian) ---
        self.register(
            OperatorSpec(
                op_id="CELL.DISPHENOID_BIPARTITE_PORT_4",
                sector="L2_Cell_Waves",
                dag_node="L2.2.5_CONFINED_DISPHENOID_BELTRAMI_PORT_HOMOGENIZATION_AND_UNPINNED_NOGO",
                hilbert_dim=4,
                params=("sign_mu",),
                symmetry_group="D_2d",
                description="4x4 confined disphenoid RT_0 + interior Beltrami face-port Gram matrix obeying exact D_{2d} B_1 mirror conjugation P_m M(+mu) P_m = M(-mu)",
                eval_fn=lambda sign_mu=1, **kw: disphenoid_bipartite_port_4(sign_mu=sign_mu),
            )
        )
        self.register(
            OperatorSpec(
                op_id="UV4D.F4_24CELL_WILSON_DIRAC_4",
                sector="L4_Gravity",
                dag_node="L4.4.4_FOUR_DIM_REGULATOR_PARETO_24CELL_LEAPFROG_AND_BOSONIC_CTAU_LOCK",
                hilbert_dim=4,
                params=("k4", "r_w"),
                symmetry_group="W(F_4)",
                description="4x4 Euclidean W(F_4)-equivariant 24-neighbor Wilson-Dirac operator on 2 D_4^* obeying exact 4D spherical 4-design O(k^4) isotropy",
                eval_fn=lambda k4=(0.10, 0.20, -0.10, 0.15), r_w=1.0, **kw: f4_24cell_wilson_dirac_4(k4=k4, r_w=r_w),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QM.S3_HOPF_CROSS_WING_CURVATURE_2",
                sector="L6_Quantum_QED",
                dag_node="L6.2.4_KOOPMAN_AUTOMATON_LOCAL_BATH_NOGOS_AND_S3_MODULI_NECESSITY",
                hilbert_dim=2,
                params=("qa", "qb"),
                symmetry_group="Z_2",
                description="2x2 log-density Hessian of entangled S^3 x S^3 Hopf-rotor singlet obeying nonseparable Bohm cross-wing curvature C_{AB} = -4 q_A q_B / (q_A^2+q_B^2)^2",
                eval_fn=lambda qa=0.5, qb=0.5, **kw: s3_hopf_cross_wing_hessian_2(qa=qa, qb=qb),
            )
        )

        # --- v1.7 Frontier Operators (Kuhn 4D DeWitt Spin-2, 5D Shamir DW Transfer, Werner SW) ---
        self.register(
            OperatorSpec(
                op_id="UV4D.KUHN4D_DEWITT_DD_10",
                sector="L4_Gravity",
                dag_node="L4.4.5_ZERO_PROXY_DEWITT_CHIRAL_CTAU_UNIFICATION_5D_SHAMIR_OS_AND_OVERLAP_QED",
                hilbert_dim=10,
                params=("k4", "c_tau"),
                symmetry_group="B_4",
                description="10x10 gauge-fixed 4D Kuhn B_4 Cartan-Regge spin-2 operator H_10 + (1/xi_g) D_10 obeying exact algebraic DeWitt factorization spec=(1/2)Tr(C){-1,+1^9} at xi_g=1",
                eval_fn=lambda k4=(0.19, -0.27, 0.31, -0.23), c_tau=1.0, **kw: kuhn4d_dewitt_dd_10(k4=k4, xi_g=1.0, c_tau=c_tau),
            )
        )
        self.register(
            OperatorSpec(
                op_id="UV4D.SHAMIR_5D_DW_TRANSFER_4",
                sector="L4_Gravity",
                dag_node="L4.4.5_ZERO_PROXY_DEWITT_CHIRAL_CTAU_UNIFICATION_5D_SHAMIR_OS_AND_OVERLAP_QED",
                hilbert_dim=4,
                params=("k3",),
                symmetry_group="O_h (4D B_4 lift)",
                description="4x4 (general 4*L_s) Hermitian Euclidean 5D Shamir Domain-Wall transfer matrix T = L L^dag obeying global OS positivity T > 0 and exact det(T) = 1 for M_0 < 1 (and M_0 <= 1 at finite L_s)",
                eval_fn=lambda k3=(0.19, -0.27, 0.31), **kw: shamir_5d_dw_transfer_4(k3=k3, m0_dw=1.0, ls=1),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QM.WERNER_STRATONOVICH_WEYL_4",
                sector="L6_Quantum_QED",
                dag_node="L6.2.5_BOHR_VAN_LEEUWEN_SIGNALLING_NOGOS_AND_JOINT_M2_WIGNER_NEGATIVITY_NECESSITY",
                hilbert_dim=4,
                params=("v_vis", "theta_ab"),
                symmetry_group="SU(2)",
                description="4x4 Hermitian symmetrized 2-qubit Stratonovich-Weyl Werner singlet phase-point operator obeying Tr(K_SW) = (1 - 3 v cos(theta_AB))/4 and W_min(v*) < 0",
                eval_fn=lambda v_vis=1.0, theta_ab=0.0, **kw: werner_stratonovich_weyl_4(v_vis=v_vis, theta_ab=theta_ab),
            )
        )

        # --- v1.8 Frontier Operators (3D Intra-Cell 12-Vortoid Shamir, Irregular Seam Bianchi Cycle, CTP Singlet) ---
        self.register(
            OperatorSpec(
                op_id="UV4D.GV_12VORTOID_INTRACELL_SHAMIR_12",
                sector="L4_Gravity",
                dag_node="L4.4.6_3D_SUPERCELL_INTRACELL_12VORTOID_SHAMIR_AND_FLOQUET_LIV_NOGO",
                hilbert_dim=12,
                params=("k3", "m0_dw"),
                symmetry_group="O_h x Z_2(V+/V-)",
                description="12x12 Hermitian 3D intra-cell 12-Vortoid Shamir spatial block A_12(k3) realizing L_s=12 domain-wall positivity with 0 extra spatial dimensions",
                eval_fn=lambda k3=(0.19, -0.27, 0.31), m0_dw=1.0, **kw: gv_12vortoid_intracell_shamir_12(k3=k3, m0_dw=m0_dw),
            )
        )
        self.register(
            OperatorSpec(
                op_id="CRYSTAL.SEAM_VORONOI_POLYHEDRON_CYCLE_15",
                sector="L1_Crystal",
                dag_node="L1.2.3_POLYCRYSTALLINE_BICRYSTAL_COHOMOLOGY_AND_KR_SEAM_TRANSPARENCY",
                hilbert_dim=15,
                params=(),
                symmetry_group="D_5h",
                description="15x15 orthogonal edge-cycle projector on canonical irregular 7-face pentagonal-prism Voronoi seam cell (V=10, E=15, F=7, Tr=6, exact Z_2 Bianchi closure)",
                eval_fn=lambda **kw: seam_pentagonal_prism_cycle_projector_15(),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QM.SCHWINGER_KELDYSH_SINGLET_CTP_4",
                sector="L6_Quantum_QED",
                dag_node="L6.2.6_SPACETIME_BELL_DICHOTOMY_BG_MEMORY_NOGOS_AND_HORIZON_GATE4",
                hilbert_dim=4,
                params=("theta_a", "theta_b"),
                symmetry_group="SO(2)",
                description="4x4 Hermitian Schwinger-Keldysh Jordan singlet correlator operator (DIAGNOSTIC_COMPARISON_MODEL) obeying Tr=-cos(theta_a-theta_b) and spec={(-cos+/-1)/2, 0, 0}",
                eval_fn=lambda theta_a=0.0, theta_b=0.7853981633974483, **kw: schwinger_keldysh_singlet_ctp_4(theta_a=theta_a, theta_b=theta_b),
            )
        )

        # --- v1.9 Frontier Operators (T_Kel Antipodal DH-CHSH & VPFT Native Symplectic J^2=-I SU(2)) ---
        self.register(
            OperatorSpec(
                op_id="QM.TKEL_ANTIPODAL_DH_CHSH_4",
                sector="L6_Quantum_QED",
                dag_node="L6.2.7_WOOD_SPEKKENS_MSRJD_DIFFUSIVE_FR_AND_COMMUTING_GELFAND_NOGOS",
                hilbert_dim=4,
                params=("phi_a", "phi_b"),
                symmetry_group="SO(2) x SO(2)",
                description="4x4 Hermitian logical-subspace antipodal T_Kel(1) Z_2 Deutsch-Hayden CHSH operator (DIAGNOSTIC_COMPARISON_MODEL) obeying B^2 = 4I - [A_0,A_1][B_0,B_1] and spec={-2*sqrt(2),0,0,+2*sqrt(2)}",
                eval_fn=lambda phi_a=0.0, phi_b=0.0, **kw: tkel_antipodal_dh_chsh_4(phi_a=phi_a, phi_b=phi_b),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QM.VPFT_SYMPLECTIC_SU2_REAL_4",
                sector="L6_Quantum_QED",
                dag_node="L6.2.7_WOOD_SPEKKENS_MSRJD_DIFFUSIVE_FR_AND_COMMUTING_GELFAND_NOGOS",
                hilbert_dim=4,
                params=("phi_hopf", "theta_tilt"),
                symmetry_group="SU(2) in Sp(4,R)",
                description="4x4 purely real symmetric VPFT canonical-symplectic SU(2) spin operator in (R^4, J_4) obeying S^2=I_4, [S, J_4]=0, and real-block su(2) closure (DIAGNOSTIC_COMPARISON_MODEL; necessary local J_4^2=-I_4 complex structure, NOT sufficient without global (x)_J=(x)_C quantum tensor composition)",
                eval_fn=lambda phi_hopf=0.0, theta_tilt=0.5235987755982988, **kw: vpft_symplectic_su2_real_4(phi_hopf=phi_hopf, theta_tilt=theta_tilt),
            )
        )

        # --- v1.10 Frontier Operators (Plenum J-Ferromagnetic Lock & Classical so(3)* Lie-Poisson Adjoint) ---
        self.register(
            OperatorSpec(
                op_id="QM.PLENUM_J_FERROMAG_LOCK_16",
                sector="L6_Quantum_QED",
                dag_node="L6.2.8_PLENUM_J_CONJUGATION_GAUGE_BKSF_DH_AND_LIE_POISSON_GVH",
                hilbert_dim=16,
                params=("lambda_j",),
                symmetry_group="Sp(4,R) x Sp(4,R)",
                description="16x16 purely real symmetric two-site symplectic J-alignment Hamiltonian (lambda_j/2)(I_16 + J_4 (x)_R J_4) (DIAGNOSTIC_COMPARISON_MODEL; exact spec {0^8, lambda_j^8}, 8D real ground space === C^4)",
                eval_fn=lambda lambda_j=1.0, **kw: plenum_j_ferromag_lock_16(lambda_j=lambda_j),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QM.SO3_LIE_POISSON_ADJOINT_3",
                sector="L6_Quantum_QED",
                dag_node="L6.2.8_PLENUM_J_CONJUGATION_GAUGE_BKSF_DH_AND_LIE_POISSON_GVH",
                hilbert_dim=3,
                params=("k3",),
                symmetry_group="SO(3)",
                description="3x3 Hermitian adjoint generator i*ad_L of classical so(3)* fluid-soliton Lie-Poisson bracket {L_i, L_j}_LP = eps_{ijk} L_k obeying H^2 = |L|^2 I_3 - L L^T and spec={-|L|, 0, +|L|}",
                eval_fn=lambda k3=(0.3, -0.5, 0.8), **kw: so3_lie_poisson_adjoint_3(l_vec=k3),
            )
        )

        # --- v1.11 Frontier Operators (Laguerre Seam Idler Scattering & T_Vor Graph-Handle Defect) ---
        self.register(
            OperatorSpec(
                op_id="SEAM.LAGUERRE_ANISO_IDLER_SCATTER_6",
                sector="L1_Crystal",
                dag_node="L1.2.4_LAGUERRE_SEAM_IDLER_GAP_AND_ADIABATIC_POLARIZATION_TRANSPARENCY",
                hilbert_dim=6,
                params=("theta_grain", "omega_id"),
                symmetry_group="SO(2) x Z_2",
                description="6x6 Hermitian rotated-seam (H,V) photon + gapped (H',V') roller-bearing idler + lead block obeying Tr(H)=2*omega_id, exact SO(2) covariance, and unitary adiabatic decoupling",
                eval_fn=lambda theta_grain=0.65, omega_id=4.0, **kw: laguerre_seam_idler_hamiltonian_6(theta_grain=theta_grain, omega_id=omega_id),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QM.TVOR_HANDLE_DEFECT_CURL_15",
                sector="L6_Quantum_QED",
                dag_node="L6.2.9_POST_PALMER_TOLERANCE_LYAPUNOV_EMISSION_KL_W_ZIGZAG_AND_HANDLE_NOGOS",
                hilbert_dim=15,
                params=("w_handle",),
                symmetry_group="H^1(T^3 v S^1) = H^1(T^3 # S^1 x S^2) = Z^4",
                description="15x15 real-symmetric 1-form Hodge Laplacian on T_Vor(1) + 1 non-local ER=EPR graph handle (chi=-1, b_1=4), proving exact 1 massless spurious harmonic zero-mode for every w_handle > 0",
                eval_fn=lambda w_handle=1.0, **kw: tvor_wormhole_handle_curl_15(w_handle=w_handle),
            )
        )

        # --- v1.12 Frontier Operators (Adler Trace Dynamics on G_V & Barandes Unistochastic T_Vor) ---
        self.register(
            OperatorSpec(
                op_id="QM.ADLER_MILLARD_GV_12",
                sector="L6_Quantum_QED",
                dag_node="L6.2.10_ADLER_TRACE_DYNAMICS_AND_BARANDES_INDIVISIBLE_STOCHASTIC_AUDIT",
                hilbert_dim=12,
                params=("alpha", "beta"),
                symmetry_group="SU(2)_bip x Z_2^twin",
                description="12x12 Hermitianized Adler-Millard matrix commutator i[Q, P] on G_V's twin-odd su(3)_c fiber obeying Tr=0, P_+^twin annihilation, & exact G_V chiral-Laplacian commutation [i*C_tilde, L_K]=0 on P_-^twin (L1.2.2)",
                eval_fn=lambda alpha=0.73, beta=-0.41, **kw: adler_millard_gv_commutator_12(alpha=alpha, beta=beta),
            )
        )
        self.register(
            OperatorSpec(
                op_id="QM.BARANDES_TVOR_UNISTOCHASTIC_14",
                sector="L6_Quantum_QED",
                dag_node="L6.2.10_ADLER_TRACE_DYNAMICS_AND_BARANDES_INDIVISIBLE_STOCHASTIC_AUDIT",
                hilbert_dim=14,
                params=("k3", "t_step", "r1"),
                symmetry_group="Birkhoff_14",
                description="(DIAGNOSTIC_COMPARISON_MODEL) 14x14 Barandes unistochastic transition matrix |exp(-i*t*Delta_1^trans(k; r1))|^2 on T_Vor obeying exact bistochasticity, Perron eigenvalue 1, & strict Chapman-Kolmogorov indivisibility",
                eval_fn=lambda k3=(0.31, -0.57, 0.89), t_step=0.65, r1=2.0, **kw: barandes_tvor_unistochastic_14(k3=k3, t_step=t_step, r1=r1),
            )
        )


@lru_cache(maxsize=1)
def get_default_bank() -> OperatorBank:
    """Return the cached singleton OperatorBank."""
    return OperatorBank()
