"""Pillar 96 (Milestone 55): Poincare-Dual Sodalite T_Del Maxwell (Harmonic Schur Speed Law
& r_J = 2 Zero-Birefringence Point), T_Vor Crystallographic Grade-Parity / Per-Cell Euler /
Particle-Hole Bare-Mass Protection, Exact 12-Vortoid Sodalite Circulation-Ice Horizon
Entanglement (W_12 = 546), and Non-Typical UV Unification Strategy Guardrails.

Preserves VPFT's core ontology without any foundational pivot:
1. Paper I (CERTIFIED_BU):
   - Poincare duality T_Del = T_Vor^* = (12, 24, 14, 2) (chi = 0), sodalite blow-up
     A_bi(G_V) === (J_3 - I_3) (x) J_2, circulation-enforced Gauss law (m_gamma === 0),
     exact harmonic Schur speed c_EM^2(r_J) = 8 r_J / (r_J + 1), and exact universal
     quartic photon dispersion
       zeta_4^Del(k_hat, eps; r_J) = (r_J^2 - r_J + 4) / (3 (r_J + 1)^2)
                                     + (2 (r_J - 2) / (3 (r_J + 1))) sum_a k_a^2 eps_a^2
     proving r_J = 3 minimizes [100] dispersion (5/24) and matches zeta_4^Vor while r_J = 2
     uniquely cancels all O(k^4 d_K^2) anisotropy and dimension-6 monocrystal birefringence
     identically (zeta_4 === 2/9, Delta zeta_4 === 0).
   - Crystallographic 26 (+) 26 grade-parity block factorization of H_KD(k), simplex-sharing
     multiplicities (m_c, m_f, m_e400, m_e222, m_v) = (1, 2, 4, 6, 24) giving per-disphenoid
     even-odd equipartition w_even = w_odd = 13/6 and local Euler neutrality chi_loc(c) === 0,
     unitary particle-hole bare-mass protection P_ph M_KD P_ph^-1 = -M_KD, and exact
     inter-simplex Fock exchange identity.
2. Paper II (Exploratory / UV Guardrails):
   - Exact 2-in/2-out sodalite circulation-ice degeneracy W_12 = sum Tr(T_k^6) = 546,
     exact 8-bond [100] RK entanglement spectrum (70 strings, {1:2, 4:36, 9:16, 16:16},
     S_EE(8) = 5.853803 bits), monocrystal vs SO(3) polycrystalline horizon bond density,
     and parameter-free dual (s_T, s_P) Planck calibration d_K / l_Pl = 1.0372 -> 1.1916.
   - Pre-metric 4D Plebanski bivector / Kalb-Ramond identity, entropic Fisher 1/8 variation,
     and two explicit algebraic UV guardrails (bare-hopping link-phase Proca mass obstruction
     and single-dimensionless-coupling q^(4/3) scaling degeneracy).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
import math
from typing import Dict, Tuple

import numpy as np
import sympy as sp

from pft5.spinar_cell import kelvin_center_edges, kelvin_center_vertices
from pft5.tvor_1loop_cps_and_discrete_sakharov import _tvor_dec_bundle


# =============================================================================
# Frozen Result Dataclasses
# =============================================================================


@dataclass(frozen=True)
class DualTdelSodaliteMaxwellResult:
    tvor_counts: Tuple[int, int, int, int]
    tdel_counts: Tuple[int, int, int, int]
    tdel_chi: int
    sodalite_blowup_exact: bool
    num_bevel_edges: int
    laplacian_spectrum_err: float
    star1_del_unique: Tuple[float, ...]
    star2_del_unique: Tuple[float, ...]
    hodge_ratio_sq_over_hex: float
    sq_area_tensor_err: float
    hex_area_tensor_err: float
    dual_nilpotency_d1d0_err: float
    dual_nilpotency_d2d1_err: float
    generic_k_ranks: Tuple[int, int, int]
    gauss_zero_modes: int
    photon_modes: int
    optical_modes: int
    sympy_f_iso_r3_deriv_residual: sp.Expr
    sympy_f_iso_r3_second_deriv: sp.Rational
    sympy_r3_voronoi_match_residuals: Tuple[sp.Expr, sp.Expr]
    sympy_r2_zero_birefringence_residual: sp.Expr
    sympy_r2_isotropic_zeta4: sp.Rational
    max_c2_harmonic_law_err: float
    max_c2_isotropy_spread: float
    max_zeta4_universal_law_err: float
    r2_max_birefringence: float
    r2_max_diff_from_two_ninths: float
    r3_birefringence_110: float


@dataclass(frozen=True)
class TvorCrystallographyAndPHResult:
    even_dim: int
    odd_dim: int
    block_factorization_err: float
    even_laplacian_diag_err: float
    odd_laplacian_diag_err: float
    k0_real_skew_err: float
    c_sea_nk6: float
    c_sea_nk8: float
    c_sea_grid_drift: float
    simplex_multiplicities: Tuple[int, int, int, int, int]
    w_tot_cell: sp.Rational
    w_even_cell: sp.Rational
    w_odd_cell: sp.Rational
    chi_loc_cell: sp.Rational
    partition_of_unity_err: float
    ph_unitarity_err: float
    ph_hkd_invariance_err: float
    ph_dn_flip_err: float
    ph_dn_sq_invariance_err: float
    ph_mass_flip_err: float
    fock_exchange_identity_err: float


@dataclass(frozen=True)
class SodaliteIceHorizonCalibrationResult:
    transfer_matrix_sector_counts: Tuple[int, int, int, int, int]
    w12_sympy_transfer: int
    w12_exhaustive_enum: int
    t2_eigenvalue_residuals: Tuple[sp.Expr, ...]
    bulk_bits_per_cell: float
    bulk_bits_per_vortoid: float
    pauling_lower_bound: float
    cut_edge_count: int
    distinct_boundary_strings: int
    schmidt_weight_distribution: Dict[int, int]
    s_ee_8_bits_exact_formula: float
    s_ee_8_bits_numeric: float
    s_ee_8_formula_err: float
    s_ee_single_channel_bits: float
    s_ee_dual_tp_bits: float
    s_ee_dual_tp_kB: float
    gauss_penalty_per_bond_bits: float
    s_ee_dual_tp_asymp_bits: float
    s_ee_dual_tp_asymp_kB: float
    rho_bond_100: float
    rho_bond_111: float
    rho_bond_110: float
    rho_bond_so3_sympy_residual: sp.Expr
    rho_bond_so3: float
    dk_over_lpl_so3_finite: float
    dk_over_lpl_so3_asymp: float
    dk_over_lpl_100_finite: float
    dk_over_lpl_100_asymp: float
    dk_over_lpl_raw_facet_finite: float
    dk_over_lpl_raw_facet_asymp: float


@dataclass(frozen=True)
class UVStrategiesAndGuardrailsResult:
    sympy_plebanski_det_e_residual: sp.Expr
    grade2_bivector_dim: int
    grade2_kr_2form_dim: int
    sympy_fisher_bohm_1over8_residual: sp.Expr
    sympy_bare_hopping_proca_curvature: sp.Expr
    proca_curvature_positive_at_unit: float
    proca_curvature_vanishes_at_t0_zero: sp.Expr
    sympy_single_coupling_pvac_degeneracy_residual: sp.Expr


# =============================================================================
# Helpers
# =============================================================================


def _ordered_chiral_vortoid_vertices() -> Tuple[list[Tuple[int, int, int]], list[Tuple[int, int, int]]]:
    """Return Paper I's 12 Vortoid centers partitioned into V_+ = A_+ U B_+ U C_+ and V_- = A_- U B_- U C_-."""
    v_plus = [
        (0, 1, 2), (0, 3, 2),
        (1, 2, 0), (3, 2, 0),
        (2, 0, 1), (2, 0, 3),
    ]
    v_minus = [
        (2, 1, 0), (2, 3, 0),
        (1, 0, 2), (3, 0, 2),
        (0, 2, 1), (0, 2, 3),
    ]
    base_set = {tuple(int(c) for c in v) for v in kelvin_center_vertices()}
    assert set(v_plus) | set(v_minus) == base_set
    assert len(set(v_plus) & set(v_minus)) == 0
    return v_plus, v_minus


def _min_image_disp_mod4(u: Tuple[int, int, int], w: Tuple[int, int, int]) -> Tuple[int, int, int]:
    d = []
    for a, b in zip(u, w):
        x = (b - a) % 4
        if x > 2:
            x -= 4
        d.append(int(x))
    return (d[0], d[1], d[2])


def _extract_lifted_disphenoid_simplices(cell_vertices: Dict[int, np.ndarray]):
    """Extract canonical modulo-4 simplices across all 12 disphenoids from dec.cell_vertices."""
    v_counts: Counter[Tuple[int, int, int]] = Counter()
    e400_counts: Counter[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = Counter()
    e222_counts: Counter[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = Counter()
    f_counts: Counter[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]] = Counter()
    per_cell_simplices: list[list[Tuple[str, object]]] = []

    for cid in sorted(cell_vertices.keys()):
        pts = [tuple(int(round(float(x))) for x in p) for p in cell_vertices[cid]]
        assert len(pts) == 4
        c_list: list[Tuple[str, object]] = [("C", cid)]
        for p in pts:
            v_key = tuple(c % 4 for c in p)
            v_counts[v_key] += 1
            c_list.append(("V", v_key))
        n400 = 0
        n222 = 0
        for p1, p2 in combinations(pts, 2):
            a, b = sorted((p1, p2))
            shift = tuple((a[k] // 4) * 4 for k in range(3))
            canon_e = (
                tuple(a[k] - shift[k] for k in range(3)),
                tuple(b[k] - shift[k] for k in range(3)),
            )
            d2 = sum((b[k] - a[k]) ** 2 for k in range(3))
            if d2 == 16:
                e400_counts[canon_e] += 1
                c_list.append(("E400", canon_e))
                n400 += 1
            elif d2 == 12:
                e222_counts[canon_e] += 1
                c_list.append(("E222", canon_e))
                n222 += 1
            else:
                raise AssertionError(f"Unexpected disphenoid edge squared length {d2}")
        assert (n400, n222) == (2, 4)
        for tri in combinations(pts, 3):
            st = sorted(tri)
            shift = tuple((st[0][k] // 4) * 4 for k in range(3))
            canon_f = tuple(tuple(p[k] - shift[k] for k in range(3)) for p in st)
            f_counts[canon_f] += 1
            c_list.append(("F", canon_f))
        per_cell_simplices.append(c_list)

    return v_counts, e400_counts, e222_counts, f_counts, per_cell_simplices


def _transverse_k2_eps2_eigenvalues(u_hat: np.ndarray) -> Tuple[float, float]:
    """Return the two sorted eigenvalues of sum_a u_a^2 eps_a^2 over transverse eps perp u_hat."""
    u = np.asarray(u_hat, dtype=float)
    u = u / np.linalg.norm(u)
    # Build orthonormal basis (e1, e2) spanning u^perp
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    B = np.column_stack([e1, e2])  # 3 x 2
    M = B.T @ np.diag(u ** 2) @ B
    evs = np.sort(np.real(np.linalg.eigvalsh(M)))
    return (float(evs[0]), float(evs[1]))


# =============================================================================
# VERIFIER 1: Dual T_Del = (12, 24, 14, 2) Maxwell, Harmonic Speed, & r_J = 2
# =============================================================================


@lru_cache(maxsize=1)
def verify_dual_tdel_sodalite_maxwell_and_zero_birefringence() -> DualTdelSodaliteMaxwellResult:
    """Prove exact Poincare duality T_Del = T_Vor^* = (12, 24, 14, 2), sodalite blow-up
    A_bi = (J_3 - I_3) (x) J_2, circulation-enforced m_gamma === 0, harmonic Schur speed
    c_EM^2(r_J) = 8 r_J / (r_J + 1), and universal quartic photon dispersion zeta_4^Del(r_J)
    yielding r_J = 3 Voronoi Hodge match and r_J = 2 exact zero-birefringence (zeta_4 === 2/9).
    """
    v_plus, v_minus = _ordered_chiral_vortoid_vertices()
    a_bi = np.zeros((6, 6), dtype=int)
    num_edges = 0
    for i, u in enumerate(v_plus):
        for j, w in enumerate(v_minus):
            du = _min_image_disp_mod4(u, w)
            if sum(c * c for c in du) == 2:
                a_bi[i, j] = 1
                num_edges += 1
    expected_bi = np.kron(np.ones((3, 3), dtype=int) - np.eye(3, dtype=int), np.ones((2, 2), dtype=int))
    blowup_ok = bool(np.array_equal(a_bi, expected_bi))
    assert blowup_ok and num_edges == 24

    # Full 12x12 adjacency & Laplacian spectrum check against Paper I Eq. (3.3)
    adj12 = np.zeros((12, 12), dtype=float)
    adj12[:6, 6:] = a_bi
    adj12[6:, :6] = a_bi.T
    lap_eigs = np.sort(np.linalg.eigvalsh(4.0 * np.eye(12) - adj12))
    expected_lap = np.array([0.0, 2.0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 6.0, 6.0, 8.0])
    lap_err = float(np.max(np.abs(lap_eigs - expected_lap)))

    # Poincare dual T_Del = T_Vor^* = (12, 24, 14, 2)
    dec, *_ = _tvor_dec_bundle()
    assert dec.counts == (2, 14, 24, 12) and dec.chi == 0
    tdel_counts = (dec.counts[3], dec.counts[2], dec.counts[1], dec.counts[0])
    tdel_chi = tdel_counts[0] - tdel_counts[1] + tdel_counts[2] - tdel_counts[3]
    assert tdel_counts == (12, 24, 14, 2) and tdel_chi == 0

    star1_del = 1.0 / dec.star2
    star2_del = 1.0 / dec.star1
    s1_del_uniq = tuple(float(x) for x in np.unique(np.round(star1_del, 12)))
    s2_del_uniq = tuple(float(x) for x in np.unique(np.round(star2_del, 12)))
    assert len(s1_del_uniq) == 1 and abs(s1_del_uniq[0] - 4.0) < 1e-12
    assert len(s2_del_uniq) == 2
    hodge_ratio = float(np.max(star2_del) / np.min(star2_del))
    assert abs(hodge_ratio - 3.0) < 1e-12

    # Plaquette area tensors for the 6 squares (A_sq = 2 d_K^2) and 8 hexagons (A_hex = 3*sqrt(3) d_K^2)
    _, e400_counts, e222_counts, _, _ = _extract_lifted_disphenoid_simplices(dec.cell_vertices)
    assert len(e400_counts) == 6 and len(e222_counts) == 8
    t_sq = np.zeros((3, 3), dtype=float)
    for a_pt, b_pt in e400_counts.keys():
        ev = np.array(b_pt, dtype=float) - np.array(a_pt, dtype=float)
        n_hat = ev / np.linalg.norm(ev)
        s_vec = 2.0 * n_hat  # A_sq = star1_vor * L = 0.5 * 4 = 2
        t_sq += np.outer(s_vec, s_vec)
    t_hex = np.zeros((3, 3), dtype=float)
    for a_pt, b_pt in e222_counts.keys():
        ev = np.array(b_pt, dtype=float) - np.array(a_pt, dtype=float)
        n_hat = ev / np.linalg.norm(ev)
        s_vec = (3.0 * math.sqrt(3.0)) * n_hat  # A_hex = star1_vor * L = 1.5 * 2*sqrt(3) = 3*sqrt(3)
        t_hex += np.outer(s_vec, s_vec)
    sq_err = float(np.max(np.abs(t_sq - 8.0 * np.eye(3))))
    hex_err = float(np.max(np.abs(t_hex - 72.0 * np.eye(3))))

    # Dual coboundary nilpotency and ranks at generic k != 0
    k_gen = np.array([0.17, -0.23, 0.31], dtype=float)
    d0v, d1v, d2v = dec.build_mats(k_gen)
    d0_del = d2v.conj().T   # 24 x 12
    d1_del = d1v.conj().T   # 14 x 24
    d2_del = d0v.conj().T   #  2 x 14
    nil_d1d0 = float(np.max(np.abs(d1_del @ d0_del)))
    nil_d2d1 = float(np.max(np.abs(d2_del @ d1_del)))
    ranks = (
        int(np.linalg.matrix_rank(d0_del)),
        int(np.linalg.matrix_rank(d1_del)),
        int(np.linalg.matrix_rank(d2_del)),
    )
    assert ranks == (12, 12, 2)

    # Check mode split at small k on K_del(k) = d1_del^H W d1_del = d1_vor W d1_vor^H
    is_sq = np.isclose(dec.star1, 0.5)
    assert int(np.sum(is_sq)) == 6 and int(np.sum(~is_sq)) == 8
    _, d1_small, _ = dec.build_mats(np.array([0.02, 0.0, 0.0]))
    evs_small = np.sort(np.real(np.linalg.eigvalsh(d1_small @ np.diag(np.where(is_sq, 3.0, 1.0)) @ d1_small.conj().T)))
    gauss_modes = int(np.sum(evs_small < 1e-12))
    photon_modes = int(np.sum((evs_small >= 1e-12) & (evs_small < 0.1)))
    optical_modes = int(np.sum(evs_small >= 0.1))
    assert (gauss_modes, photon_modes, optical_modes) == (12, 2, 10)

    # Symbolic proofs of universal r_J harmonic speed & quartic dispersion laws
    r = sp.Symbol("r", positive=True)
    f_iso = (r**2 - r + 4) / (3 * (r + 1) ** 2)
    g_aniso = 2 * (r - 2) / (3 * (r + 1))
    df_r3 = sp.simplify(sp.diff(f_iso, r).subs(r, 3))
    d2f_r3 = sp.Rational(sp.simplify(sp.diff(f_iso, r, 2).subs(r, 3)))
    r3_match = (
        sp.simplify(f_iso.subs(r, 3) - sp.Rational(5, 24)),
        sp.simplify(g_aniso.subs(r, 3) - sp.Rational(1, 6)),
    )
    r2_zero_biref = sp.simplify(g_aniso.subs(r, 2))
    r2_iso_z4 = sp.Rational(sp.simplify(f_iso.subs(r, 2)))
    assert df_r3 == 0 and d2f_r3 == sp.Rational(1, 64)
    assert r3_match == (0, 0) and r2_zero_biref == 0 and r2_iso_z4 == sp.Rational(2, 9)

    # Numerical Richardson verification across 8 values of r_J and 4 propagation directions
    r_grid = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
    dir_map = {
        "[100]": np.array([1.0, 0.0, 0.0]),
        "[110]": np.array([1.0, 1.0, 0.0]),
        "[111]": np.array([1.0, 1.0, 1.0]),
        "[123]": np.array([1.0, 2.0, 3.0]),
    }
    max_c2_err = 0.0
    max_iso_spread = 0.0
    max_z4_err = 0.0
    r2_max_biref = 0.0
    r2_max_diff = 0.0
    r3_biref_110 = 0.0

    for r_val in r_grid:
        w_plaq = np.where(is_sq, r_val, 1.0)
        c2_exact = 8.0 * r_val / (r_val + 1.0)
        f_num = (r_val**2 - r_val + 4.0) / (3.0 * (r_val + 1.0) ** 2)
        g_num = 2.0 * (r_val - 2.0) / (3.0 * (r_val + 1.0))

        c2_samples = []
        for dname, vec in dir_map.items():
            u = vec / np.linalg.norm(vec)
            k1, k2 = 0.008, 0.016
            _, d1_1, _ = dec.build_mats(k1 * u)
            _, d1_2, _ = dec.build_mats(k2 * u)
            raw1 = np.sort(np.real(np.linalg.eigvalsh(d1_1 @ np.diag(w_plaq) @ d1_1.conj().T)))[12:14] / (k1**2)
            raw2 = np.sort(np.real(np.linalg.eigvalsh(d1_2 @ np.diag(w_plaq) @ d1_2.conj().T)))[12:14] / (k2**2)
            c2_rich = (4.0 * raw1 - raw2) / 3.0
            c2_samples.extend([float(c2_rich[0]), float(c2_rich[1])])
            max_c2_err = max(max_c2_err, float(np.max(np.abs(c2_rich - c2_exact))))

            # Quartic dispersion normalized by exact harmonic c2_exact
            za = (1.0 - raw1 / c2_exact) / (k1**2)
            zb = (1.0 - raw2 / c2_exact) / (k2**2)
            z_num = np.sort((4.0 * za - zb) / 3.0)

            s_eigs = _transverse_k2_eps2_eigenvalues(u)
            z_pred = np.sort(np.array([f_num + g_num * s_eigs[0], f_num + g_num * s_eigs[1]]))
            max_z4_err = max(max_z4_err, float(np.max(np.abs(z_num - z_pred))))

            if abs(r_val - 2.0) < 1e-12:
                r2_max_biref = max(r2_max_biref, float(abs(z_num[1] - z_num[0])))
                r2_max_diff = max(r2_max_diff, float(np.max(np.abs(z_num - 2.0 / 9.0))))
            if abs(r_val - 3.0) < 1e-12 and dname == "[110]":
                r3_biref_110 = float(abs(z_num[1] - z_num[0]))

        spread = (max(c2_samples) - min(c2_samples)) / c2_exact
        max_iso_spread = max(max_iso_spread, spread)

    return DualTdelSodaliteMaxwellResult(
        tvor_counts=dec.counts,
        tdel_counts=tdel_counts,
        tdel_chi=tdel_chi,
        sodalite_blowup_exact=blowup_ok,
        num_bevel_edges=num_edges,
        laplacian_spectrum_err=lap_err,
        star1_del_unique=s1_del_uniq,
        star2_del_unique=s2_del_uniq,
        hodge_ratio_sq_over_hex=hodge_ratio,
        sq_area_tensor_err=sq_err,
        hex_area_tensor_err=hex_err,
        dual_nilpotency_d1d0_err=nil_d1d0,
        dual_nilpotency_d2d1_err=nil_d2d1,
        generic_k_ranks=ranks,
        gauss_zero_modes=gauss_modes,
        photon_modes=photon_modes,
        optical_modes=optical_modes,
        sympy_f_iso_r3_deriv_residual=df_r3,
        sympy_f_iso_r3_second_deriv=d2f_r3,
        sympy_r3_voronoi_match_residuals=r3_match,
        sympy_r2_zero_birefringence_residual=r2_zero_biref,
        sympy_r2_isotropic_zeta4=r2_iso_z4,
        max_c2_harmonic_law_err=max_c2_err,
        max_c2_isotropy_spread=max_iso_spread,
        max_zeta4_universal_law_err=max_z4_err,
        r2_max_birefringence=r2_max_biref,
        r2_max_diff_from_two_ninths=r2_max_diff,
        r3_birefringence_110=r3_biref_110,
    )


# =============================================================================
# VERIFIER 2: T_Vor 26 (+) 26 Grade Parity, Local chi_loc === 0, & P_ph Lock
# =============================================================================


@lru_cache(maxsize=1)
def verify_tvor_grade_parity_local_euler_and_ph_protection() -> TvorCrystallographyAndPHResult:
    """Verify exact 26 (+) 26 grade-parity block factorization of H_KD(k), per-cell
    simplex-sharing multiplicities (1,2,4,6,24) and local Euler neutrality chi_loc(c) === 0,
    and exact unitary particle-hole bare-mass protection P_ph plus inter-simplex Fock exchange.
    """
    dec, *_ = _tvor_dec_bundle()
    m_diag = np.concatenate([dec.star0, dec.star1, dec.star2, dec.star3])
    m_sqrt = np.diag(np.sqrt(m_diag))
    m_isqrt = np.diag(1.0 / np.sqrt(m_diag))

    even_idx = list(range(0, 2)) + list(range(16, 40))   # C^0 (+) C^2 = 2 + 24 = 26
    odd_idx = list(range(2, 16)) + list(range(40, 52))   # C^1 (+) C^3 = 14 + 12 = 26
    perm = even_idx + odd_idx

    def _build_blocks(kvec: np.ndarray):
        d0k, d1k, d2k = dec.build_mats(kvec)
        d_full = np.zeros((52, 52), dtype=np.complex128)
        d_full[2:16, 0:2] = d0k
        d_full[16:40, 2:16] = d1k
        d_full[40:52, 16:40] = d2k
        dt = m_sqrt @ d_full @ m_isqrt
        k_kd = dt - dt.conj().T
        h_kd = 1j * k_kd

        dt0 = np.diag(np.sqrt(dec.star1)) @ d0k @ np.diag(1.0 / np.sqrt(dec.star0))
        dt1 = np.diag(np.sqrt(dec.star2)) @ d1k @ np.diag(1.0 / np.sqrt(dec.star1))
        dt2 = np.diag(np.sqrt(dec.star3)) @ d2k @ np.diag(1.0 / np.sqrt(dec.star2))
        b_mat = np.zeros((26, 26), dtype=np.complex128)
        b_mat[0:14, 0:2] = dt0
        b_mat[0:14, 2:26] = -dt1.conj().T
        b_mat[14:26, 2:26] = dt2
        return k_kd, h_kd, b_mat, dt0, dt1, dt2

    k_gen = np.array([0.17, -0.23, 0.31], dtype=float)
    _, h_kd, b_mat, dt0, dt1, dt2 = _build_blocks(k_gen)
    h_perm = h_kd[np.ix_(perm, perm)]
    h_expected = np.zeros((52, 52), dtype=np.complex128)
    h_expected[0:26, 26:52] = -1j * b_mat.conj().T
    h_expected[26:52, 0:26] = 1j * b_mat
    block_err = float(np.max(np.abs(h_perm - h_expected)))

    del0 = dt0.conj().T @ dt0
    del1 = dt0 @ dt0.conj().T + dt1.conj().T @ dt1
    del2 = dt1 @ dt1.conj().T + dt2.conj().T @ dt2
    del3 = dt2 @ dt2.conj().T
    even_diag = np.zeros((26, 26), dtype=np.complex128)
    even_diag[0:2, 0:2] = del0
    even_diag[2:26, 2:26] = del2
    odd_diag = np.zeros((26, 26), dtype=np.complex128)
    odd_diag[0:14, 0:14] = del1
    odd_diag[14:26, 14:26] = del3
    even_err = float(np.max(np.abs(b_mat.conj().T @ b_mat - even_diag)))
    odd_err = float(np.max(np.abs(b_mat @ b_mat.conj().T - odd_diag)))

    k0_op, _, _, _, _, _ = _build_blocks(np.zeros(3))
    k0_real_skew_err = float(
        max(np.max(np.abs(np.imag(k0_op))), np.max(np.abs(k0_op + k0_op.T)))
    )

    # Converged Brillouin-zone spectral constant C_sea per disphenoid cell
    def _eval_c_sea(n_k: int) -> float:
        pts = ((np.arange(n_k) + 0.5) / n_k - 0.5) * (math.pi / 2.0)
        tot = 0.0
        for kx in pts:
            for ky in pts:
                for kz in pts:
                    _, _, bm, _, _, _ = _build_blocks(np.array([kx, ky, kz], dtype=float))
                    tot += float(np.sum(np.linalg.svd(bm, compute_uv=False)))
        return (tot / (n_k**3)) / 12.0

    c_sea_6 = _eval_c_sea(6)
    c_sea_8 = _eval_c_sea(8)
    c_sea_drift = abs(c_sea_8 - c_sea_6)

    # Lemma 2: Exact simplex-sharing multiplicities & per-cell Euler neutrality
    v_counts, e400_counts, e222_counts, f_counts, per_cell_simplices = _extract_lifted_disphenoid_simplices(
        dec.cell_vertices
    )
    assert set(v_counts.values()) == {24} and len(v_counts) == 2
    assert set(e400_counts.values()) == {4} and len(e400_counts) == 6
    assert set(e222_counts.values()) == {6} and len(e222_counts) == 8
    assert set(f_counts.values()) == {2} and len(f_counts) == 24
    mults = (1, 2, 4, 6, 24)
    w_tot = sp.Rational(1, 1) + sp.Rational(4, 2) + sp.Rational(2, 4) + sp.Rational(4, 6) + sp.Rational(4, 24)
    w_even = sp.Rational(4, 24) + sp.Rational(4, 2)
    w_odd = sp.Rational(2, 4) + sp.Rational(4, 6) + sp.Rational(1, 1)
    chi_loc = w_even - w_odd
    assert w_tot == sp.Rational(13, 3) and w_even == sp.Rational(13, 6) and w_odd == sp.Rational(13, 6) and chi_loc == 0

    # Partition of unity across all 52 distinct simplices on deterministic test vector
    rng = np.random.default_rng(2026)
    simplex_keys = (
        [("V", k) for k in sorted(v_counts)]
        + [("E400", k) for k in sorted(e400_counts)]
        + [("E222", k) for k in sorted(e222_counts)]
        + [("F", k) for k in sorted(f_counts)]
        + [("C", cid) for cid in sorted(dec.cell_vertices)]
    )
    assert len(simplex_keys) == 52
    f_map = {sk: float(rng.standard_normal()) for sk in simplex_keys}
    mult_by_kind = {"C": 1.0, "F": 2.0, "E400": 4.0, "E222": 6.0, "V": 24.0}
    lhs = sum(f_map[sk] / mult_by_kind[sk[0]] for c_list in per_cell_simplices for sk in c_list)
    rhs = sum(f_map.values())
    pou_err = abs(lhs - rhs)

    # Exact 2^4 = 16-dim Jordan-Wigner Fock verification of P_ph bare-mass protection & Fock exchange
    n_modes = 4
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    sp_minus = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)

    def _kron_list(mats: list[np.ndarray]) -> np.ndarray:
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    chi_ops = []
    for a in range(n_modes):
        factors = [Z2 if j < a else (sp_minus if j == a else I2) for j in range(n_modes)]
        chi_ops.append(_kron_list(factors))
    chi_dags = [op.conj().T for op in chi_ops]
    n_ops = [chi_dags[a] @ chi_ops[a] for a in range(n_modes)]

    # Unitary charge-conjugation P_ph mapping chi_a <-> chi_a^dagger with +1 sign for all a
    p_ph = _kron_list([X2 if a % 2 == 0 else Y2 for a in range(n_modes)])
    ph_unitarity_err = float(np.max(np.abs(p_ph @ p_ph.conj().T - np.eye(16))))

    # Real skew-symmetric bipartite K connecting even (0,2) <-> odd (1,3)
    k_real = np.array(
        [
            [0.0, 0.7, 0.0, -1.1],
            [-0.7, 0.0, 0.9, 0.0],
            [0.0, -0.9, 0.0, 0.5],
            [1.1, 0.0, -0.5, 0.0],
        ],
        dtype=float,
    )
    h_kd_fock = np.zeros((16, 16), dtype=np.complex128)
    for a in range(n_modes):
        for b in range(n_modes):
            if k_real[a, b] != 0.0:
                h_kd_fock += 1j * k_real[a, b] * (chi_dags[a] @ chi_ops[b])

    weights = [1.0 / 24.0, 1.0 / 4.0, 1.0 / 2.0, 1.0]
    eta_signs = [+1.0, -1.0, +1.0, -1.0]
    dn_op = sum(weights[a] * (n_ops[a] - 0.5 * np.eye(16)) for a in range(n_modes))
    m_kd_op = sum(eta_signs[a] * (n_ops[a] - 0.5 * np.eye(16)) for a in range(n_modes))

    ph_hkd_err = float(np.max(np.abs(p_ph @ h_kd_fock @ p_ph.conj().T - h_kd_fock)))
    ph_dn_err = float(np.max(np.abs(p_ph @ dn_op @ p_ph.conj().T + dn_op)))
    ph_dn2_err = float(np.max(np.abs(p_ph @ (dn_op @ dn_op) @ p_ph.conj().T - (dn_op @ dn_op))))
    ph_mass_err = float(np.max(np.abs(p_ph @ m_kd_op @ p_ph.conj().T + m_kd_op)))

    # Exact inter-simplex Fock exchange identity across all distinct pairs (a < b)
    fock_err = 0.0
    for a, b in combinations(range(n_modes), 2):
        lhs_f = n_ops[a] @ n_ops[b]
        ex1 = (chi_dags[a] @ chi_ops[b]) @ (chi_dags[b] @ chi_ops[a])
        ex2 = (chi_dags[b] @ chi_ops[a]) @ (chi_dags[a] @ chi_ops[b])
        rhs_f = 0.5 * (n_ops[a] + n_ops[b]) - 0.5 * (ex1 + ex2)
        fock_err = max(fock_err, float(np.max(np.abs(lhs_f - rhs_f))))

    return TvorCrystallographyAndPHResult(
        even_dim=len(even_idx),
        odd_dim=len(odd_idx),
        block_factorization_err=block_err,
        even_laplacian_diag_err=even_err,
        odd_laplacian_diag_err=odd_err,
        k0_real_skew_err=k0_real_skew_err,
        c_sea_nk6=c_sea_6,
        c_sea_nk8=c_sea_8,
        c_sea_grid_drift=c_sea_drift,
        simplex_multiplicities=mults,
        w_tot_cell=w_tot,
        w_even_cell=w_even,
        w_odd_cell=w_odd,
        chi_loc_cell=chi_loc,
        partition_of_unity_err=pou_err,
        ph_unitarity_err=ph_unitarity_err,
        ph_hkd_invariance_err=ph_hkd_err,
        ph_dn_flip_err=ph_dn_err,
        ph_dn_sq_invariance_err=ph_dn2_err,
        ph_mass_flip_err=ph_mass_err,
        fock_exchange_identity_err=fock_err,
    )


# =============================================================================
# VERIFIER 3: Sodalite Circulation-Ice Enumeration (W_12 = 546) & Horizon Match
# =============================================================================


@lru_cache(maxsize=1)
def verify_sodalite_vortex_ice_enumeration_and_horizon_calibration() -> (
    SodaliteIceHorizonCalibrationResult
):
    """Prove exact 2-in/2-out ice degeneracy W_12 = 546 on G_V via both SymPy transfer
    matrices and exhaustive 24-edge enumeration, compute exact 8-bond [100] RK entanglement
    spectrum (5.853803 bits), and calibrate d_K / l_Pl on SO(3) polycrystalline horizons.
    """
    # 1. SymPy transfer-matrix proof: W_12 = sum_{k=0}^4 Tr(T_k^6) = 1 + 64 + 416 + 64 + 1 = 546
    T0 = sp.Matrix([[1]])
    T1 = sp.Matrix([[1, 1], [1, 1]])
    T2 = sp.Matrix([[2, 1, 1], [1, 0, 0], [1, 0, 0]])
    T3 = T1
    T4 = T0
    sectors = tuple(int((Tk**6).trace()) for Tk in (T0, T1, T2, T3, T4))
    w12_sym = int(sum(sectors))
    assert sectors == (1, 64, 416, 64, 1) and w12_sym == 546

    lam = sp.Symbol("lam")
    char_t2 = sp.factor(T2.charpoly(lam).as_expr())
    t2_res = tuple(
        sp.simplify(char_t2.subs(lam, ev))
        for ev in (sp.Integer(0), 1 + sp.sqrt(3), 1 - sp.sqrt(3))
    )
    assert all(r == 0 for r in t2_res)

    # 2. Exhaustive 24-edge enumeration on G_V
    v_plus, v_minus = _ordered_chiral_vortoid_vertices()
    verts = v_plus + v_minus
    a_bi = np.zeros((6, 6), dtype=int)
    edges = []
    for i, u in enumerate(v_plus):
        for j, w in enumerate(v_minus):
            du = _min_image_disp_mod4(u, w)
            if sum(c * c for c in du) == 2:
                a_bi[i, j] = 1
                edges.append((i, j, du))
    assert len(edges) == 24

    row_choices = []
    for i in range(6):
        cols = [j for j in range(6) if a_bi[i, j] == 1]
        opts = []
        for c2 in combinations(cols, 2):
            row = [0] * 6
            row[c2[0]] = 1
            row[c2[1]] = 1
            opts.append(row)
        row_choices.append(opts)

    valid_states = []
    for r0 in row_choices[0]:
        for r1 in row_choices[1]:
            for r2 in row_choices[2]:
                if any(r0[j] + r1[j] + r2[j] > 2 for j in range(6)):
                    continue
                for r3 in row_choices[3]:
                    if any(r0[j] + r1[j] + r2[j] + r3[j] > 2 for j in range(6)):
                        continue
                    for r4 in row_choices[4]:
                        rem = [2 - (r0[j] + r1[j] + r2[j] + r3[j] + r4[j]) for j in range(6)]
                        if rem in row_choices[5]:
                            valid_states.append((r0, r1, r2, r3, r4, rem))

    w12_enum = len(valid_states)
    assert w12_enum == 546

    # 3. Exact 8-bond [100] planar horizon cut: Region A (x in {0, 1}) vs Region B (x in {2, 3})
    region_a = {idx for idx, v in enumerate(verts) if v[0] in (0, 1)}
    assert len(region_a) == 6
    cut_edges = [(i, j) for (i, j, _) in edges if (i in region_a) != ((6 + j) in region_a)]
    assert len(cut_edges) == 8

    b_counts: Counter[Tuple[int, ...]] = Counter()
    for state in valid_states:
        b_counts[tuple(state[i][j] for (i, j) in cut_edges)] += 1

    weight_dist = dict(sorted(Counter(b_counts.values()).items()))
    assert len(b_counts) == 70 and weight_dist == {1: 2, 4: 36, 9: 16, 16: 16}

    probs = np.array(list(b_counts.values()), dtype=float) / float(w12_enum)
    s_ee_num = float(-np.sum(probs * np.log2(probs)))
    s_ee_exact = math.log2(546.0) - (288.0 + 144.0 * math.log2(9.0) + 1024.0) / 546.0
    s_ee_err = abs(s_ee_num - s_ee_exact)

    ln2 = math.log(2.0)
    s_1_bits = s_ee_exact / 8.0
    s_tp_bits = 2.0 * s_1_bits
    s_tp_kb = s_tp_bits * ln2
    gauss_pen = math.log2(256.0 / 70.0) / 8.0
    s_tp_asymp_bits = 2.0 * (s_1_bits + gauss_pen)
    s_tp_asymp_kb = s_tp_asymp_bits * ln2

    # 4. Monocrystal vs SO(3) polycrystalline Cauchy-Crofton bond density & horizon calibration
    def _rho_dir(vec: Tuple[float, float, float]) -> float:
        n_hat = np.asarray(vec, dtype=float)
        n_hat /= np.linalg.norm(n_hat)
        return float(sum(abs(float(np.dot(du, n_hat))) for (_, _, du) in edges) / 64.0)

    rho_100 = _rho_dir((1.0, 0.0, 0.0))
    rho_111 = _rho_dir((1.0, 1.0, 1.0))
    rho_110 = _rho_dir((1.0, 1.0, 0.0))
    assert abs(rho_100 - 0.25) < 1e-14
    assert abs(rho_111 - math.sqrt(3.0) / 8.0) < 1e-14
    assert abs(rho_110 - 3.0 * math.sqrt(2.0) / 16.0) < 1e-14

    # Exact SymPy SO(3) isotropic average: <|v . n|>_{S^2} = (1/2) |v|
    dK = sp.Symbol("dK", positive=True)
    rho_so3_sym = (24 * sp.Rational(1, 2) * sp.sqrt(2) * dK) / (64 * dK**3)
    rho_so3_res = sp.simplify(rho_so3_sym - 3 * sp.sqrt(2) / (16 * dK**2))
    assert rho_so3_res == 0
    rho_so3 = 3.0 * math.sqrt(2.0) / 16.0

    # Bekenstein-Hawking matching: (A_bond / (4 l_Pl^2)) = s_EE / k_B  =>  d_K / l_Pl = sqrt(4 * (s_EE/k_B) / a_coeff)
    # where A_bond = a_coeff * d_K^2 => 4 / a_coeff = 4 * rho_bond_coeff
    dk_so3_fin = math.sqrt(4.0 * rho_so3 * s_tp_kb)
    dk_so3_asymp = math.sqrt(4.0 * rho_so3 * s_tp_asymp_kb)
    dk_100_fin = math.sqrt(4.0 * rho_100 * s_tp_kb)
    dk_100_asymp = math.sqrt(4.0 * rho_100 * s_tp_asymp_kb)
    dk_raw_fin = math.sqrt((4.0 / (4.0 * math.sqrt(2.0))) * s_tp_kb)
    dk_raw_asymp = math.sqrt((4.0 / (4.0 * math.sqrt(2.0))) * s_tp_asymp_kb)

    return SodaliteIceHorizonCalibrationResult(
        transfer_matrix_sector_counts=sectors,
        w12_sympy_transfer=w12_sym,
        w12_exhaustive_enum=w12_enum,
        t2_eigenvalue_residuals=t2_res,
        bulk_bits_per_cell=math.log2(546.0),
        bulk_bits_per_vortoid=math.log2(546.0) / 12.0,
        pauling_lower_bound=1.5**12,
        cut_edge_count=len(cut_edges),
        distinct_boundary_strings=len(b_counts),
        schmidt_weight_distribution=weight_dist,
        s_ee_8_bits_exact_formula=s_ee_exact,
        s_ee_8_bits_numeric=s_ee_num,
        s_ee_8_formula_err=s_ee_err,
        s_ee_single_channel_bits=s_1_bits,
        s_ee_dual_tp_bits=s_tp_bits,
        s_ee_dual_tp_kB=s_tp_kb,
        gauss_penalty_per_bond_bits=gauss_pen,
        s_ee_dual_tp_asymp_bits=s_tp_asymp_bits,
        s_ee_dual_tp_asymp_kB=s_tp_asymp_kb,
        rho_bond_100=rho_100,
        rho_bond_111=rho_111,
        rho_bond_110=rho_110,
        rho_bond_so3_sympy_residual=rho_so3_res,
        rho_bond_so3=rho_so3,
        dk_over_lpl_so3_finite=dk_so3_fin,
        dk_over_lpl_so3_asymp=dk_so3_asymp,
        dk_over_lpl_100_finite=dk_100_fin,
        dk_over_lpl_100_asymp=dk_100_asymp,
        dk_over_lpl_raw_facet_finite=dk_raw_fin,
        dk_over_lpl_raw_facet_asymp=dk_raw_asymp,
    )


# =============================================================================
# VERIFIER 4: Pre-Metric 4D Plebanski, Fisher 1/8, & Two UV No-Go Guardrails
# =============================================================================


@lru_cache(maxsize=1)
def verify_uv_unification_strategies_and_nogo_guardrails() -> UVStrategiesAndGuardrailsResult:
    """Prove pre-metric 4D Plebanski bivector volume identity, entropic Fisher 1/8 Bohm
    variation, and the two explicit algebraic UV guardrails (bare-hopping Proca photon mass
    and single-dimensionless-coupling q^(4/3) scaling degeneracy).
    """
    # 1. Strategy B: Pre-metric 4D Plebanski simplicity bivector Sigma^{AB} = e^A ^ e^B
    a0, a1, a2, a3, s01, s12, s23, s30 = sp.symbols("a0 a1 a2 a3 s01 s12 s23 s30", real=True)
    E = sp.Matrix(
        [
            [a0, s01, 0, 0],
            [0, a1, s12, 0],
            [0, 0, a2, s23],
            [s30, 0, 0, a3],
        ]
    )

    def _levi_civita_4(p: Tuple[int, int, int, int]) -> int:
        inv = 0
        for i in range(4):
            for j in range(i + 1, 4):
                if p[i] > p[j]:
                    inv += 1
        return -1 if (inv % 2) else 1

    perms4 = [(p, _levi_civita_4(p)) for p in permutations(range(4))]
    # Compute (1/96) eps_{ABCD} eps^{mu nu rho sig} Sigma^{AB}_{mu nu} Sigma^{CD}_{rho sig}
    # using ordered pairs (A,B), (C,D) directly via 24*24 permutations (each Sigma_{mu nu} = e^A_mu e^B_nu - e^A_nu e^B_mu)
    # Note: Sigma^{AB}_{mu nu} = 2 e^A_{[mu} e^B_{nu]}, so contracting with eps_{ABCD} eps^{mu nu rho sig} yields 4 * 24 * det(E)^2?
    # Wait: E^A_mu E^B_nu E^C_rho E^D_sig eps_{ABCD} eps^{mu nu rho sig} = 24 * det(E) (single det(E), linear in each row!).
    # Wait: Sigma^{AB}_{mu nu} is quadratic in E, so Sigma*Sigma is quartic in E => proportional to det(E)!
    # Let's compute explicitly!
    total = sp.Integer(0)
    for (A, B, C, D), s_int in perms4:
        for (mu, nu, rho, sig), s_sp in perms4:
            sig1 = E[A, mu] * E[B, nu] - E[A, nu] * E[B, mu]
            sig2 = E[C, rho] * E[D, sig] - E[C, sig] * E[D, rho]
            if sig1 != 0 and sig2 != 0:
                total += (s_int * s_sp) * sig1 * sig2
    pleb_res = sp.simplify(total / 96 - E.det())
    assert pleb_res == 0

    # 2. Strategy C: Entropic Fisher 1/8 information variation -> exact Bohm quantum potential
    x = sp.Symbol("x", real=True)
    hbar, m0 = sp.symbols("hbar m0", positive=True)
    rho = sp.Function("rho")(x)
    L_fisher = (hbar**2 / (8 * m0)) * (sp.diff(rho, x) ** 2) / rho
    el_fisher = sp.diff(L_fisher, rho) - sp.diff(sp.diff(L_fisher, sp.diff(rho, x)), x)
    q_bohm = -(hbar**2 / (2 * m0)) * sp.diff(sp.sqrt(rho), x, 2) / sp.sqrt(rho)
    fisher_res = sp.simplify(el_fisher - q_bohm)
    assert fisher_res == 0

    # 3. Guardrail No-Go 1: Bare-hopping link-phase Proca photon mass curvature
    t0, phi_abs = sp.symbols("t0 phi_abs", positive=True)
    A_var = sp.Symbol("A_var", real=True)
    E0_link = -sp.sqrt(t0**2 + phi_abs**2 + 2 * t0 * phi_abs * sp.cos(A_var))
    proca_curv = sp.simplify(
        sp.diff(E0_link, A_var, 2).subs(A_var, 0).replace(
            lambda e: e.is_Pow and e.exp == sp.Rational(-1, 2),
            lambda e: sp.factor(e.base) ** e.exp,
        )
    )
    assert sp.simplify(proca_curv - t0 * phi_abs / (t0 + phi_abs)) == 0
    proca_at_1 = float(proca_curv.subs({t0: 1, phi_abs: 1}))
    proca_at_t0_zero = sp.simplify(proca_curv.subs(t0, 0))
    assert proca_at_1 == 0.5 and proca_at_t0_zero == 0

    # 4. Guardrail No-Go 2: Single-dimensionless-coupling q^(4/3) scaling degeneracy
    q, c_star, c_sea, c_fluc, lam0 = sp.symbols("q c_star c_sea c_fluc lam0", positive=True)
    dK_of_q = (sp.Rational(3, 16) / q) ** sp.Rational(1, 3)
    eps_sea = -q * c_sea * hbar * c_star / dK_of_q
    g0_fixed_lam = lam0 * hbar * c_star / dK_of_q
    eps_int = q * sp.Rational(1, 2) * g0_fixed_lam * c_fluc
    eps_tot = eps_sea + eps_int
    p_vac = sp.simplify(q * sp.diff(eps_tot, q) - eps_tot)
    pvac_degen_res = sp.simplify(p_vac - sp.Rational(1, 3) * eps_tot)
    assert pvac_degen_res == 0

    return UVStrategiesAndGuardrailsResult(
        sympy_plebanski_det_e_residual=pleb_res,
        grade2_bivector_dim=6,
        grade2_kr_2form_dim=6,
        sympy_fisher_bohm_1over8_residual=fisher_res,
        sympy_bare_hopping_proca_curvature=proca_curv,
        proca_curvature_positive_at_unit=proca_at_1,
        proca_curvature_vanishes_at_t0_zero=proca_at_t0_zero,
        sympy_single_coupling_pvac_degeneracy_residual=pvac_degen_res,
    )


__all__ = [
    "DualTdelSodaliteMaxwellResult",
    "TvorCrystallographyAndPHResult",
    "SodaliteIceHorizonCalibrationResult",
    "UVStrategiesAndGuardrailsResult",
    "verify_dual_tdel_sodalite_maxwell_and_zero_birefringence",
    "verify_tvor_grade_parity_local_euler_and_ph_protection",
    "verify_sodalite_vortex_ice_enumeration_and_horizon_calibration",
    "verify_uv_unification_strategies_and_nogo_guardrails",
]
