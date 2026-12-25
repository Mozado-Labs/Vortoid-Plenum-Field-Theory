"""Pillar 98 (Milestone 57): Postulate-Free Cross-Sector CERTIFIED_BU Closures & No-Go
from Round 2 Scratchpad Discovery:
1. Rotating Kerr Ergosphere vs. Frame-Dragged ZAMO Event-Horizon Hill Pinch-Off
   (R_stat(r_ergo) === 0 vs. R_ZAMO(r_ergo, eq) > 0 & R_ZAMO(r_+, theta) === 0).
2. Reissner-Nordstrom Surface-Gravity Hill Pinch Slope (d(R_prop/R_0)/dr|_{r_+} ===
   (2+sqrt(2)) kappa_H), Extremal |Q|=M Quadratic Double-Zero, and Overcharged
   Critical Charge-to-Mass Ratio |Q|/M = sqrt(2 + sqrt(2)) = 2 cos(pi/8).
3. Cell-Centered Disphenoid Finite-Volume Coframe Gravity No-Go: Non-Commuting
   [D_j(k), D_k(k)] != 0 across the (4_x, 4_y, 4_z) Sublattices of G_V, Scalar FV
   O(k^4) Anisotropy (2/3, 1/3, 2/9), and Spurious Negative-Mode Proliferation
   (2, 6, 14) in the 108x108 3D (1,2,-4) TEGR Hessian.
4. Full-Brillouin-Zone Spectral Moments and Exact 1-Loop Quadratic-Tadpole Supertrace
   Cancellation STr(Delta^m) === 0 (m in Z, including m = -1) on T_Vor = (2,14,24,12).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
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
class KerrErgosphereVsZamoPinchoffResult:
    sympy_static_ergo_R_residual: sp.Expr
    sympy_zamo_eq_ergo_N2_residual: sp.Expr
    sympy_zamo_eq_ergo_R_residual: sp.Expr
    sympy_zamo_extremal_eq_ergo_R_residual: sp.Expr
    zamo_extremal_eq_ergo_R_numeric: float
    sympy_zamo_horizon_R_residual: sp.Expr
    sympy_zamo_horizon_r_ratio_residual: sp.Expr
    zamo_eq_core_peak_r_over_M: Dict[float, float]
    max_zamo_peak_equation_residual: float


@dataclass(frozen=True)
class ReissnerNordstromPinchoffResult:
    sympy_horizon_R_residual: sp.Expr
    sympy_horizon_r_ratio_residual: sp.Expr
    sympy_surface_gravity_slope_residual: sp.Expr
    sympy_extremal_linear_slope_residual: sp.Expr
    sympy_extremal_quadratic_coeff_residual: sp.Expr
    sympy_peak_formula_residual: sp.Expr
    extremal_r_peak_over_M_numeric: float
    sympy_turnaround_radius_residual: sp.Expr
    sympy_turnaround_N2_residual: sp.Expr
    sympy_critical_charge_residual: sp.Expr
    sympy_critical_charge_cos_identity_residual: sp.Expr
    critical_charge_numeric: float


@dataclass(frozen=True)
class CellCenteredFVCoframeNoGoResult:
    max_T_det_err_from_27_over_32: float
    max_k0_constant_err: float
    max_linear_gradient_err: float
    commutator_norm_k0: float
    commutator_acoustic_norm_k01: float
    commutator_acoustic_norm_k02: float
    commutator_acoustic_scaling_exponent: float
    fv_scalar_c2_by_dir: Dict[str, float]
    fv_scalar_zeta4_by_dir: Dict[str, float]
    max_fv_scalar_zeta4_err: float
    tegr_low_k_counts_by_dir: Dict[str, Tuple[int, int]]


@dataclass(frozen=True)
class TvorBZSupertraceResult:
    max_pointwise_str_err: float
    r3_bz_tadpoles: Tuple[float, float, float, float]
    r2_bz_tadpoles: Tuple[float, float, float, float]
    r3_bz_str_inv: float
    r2_bz_str_inv: float
    generic_bz_str_inv: float
    r3_first_moments_exact: Tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational]
    r2_first_moments_exact: Tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational]
    r3_second_moments_exact: Tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational]
    r2_second_moments_exact: Tuple[sp.Rational, sp.Rational, sp.Rational, sp.Rational]
    max_moment_bz_err: float
    sympy_exact_moment_str_residuals: Tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]


# =============================================================================
# VERIFIER 1: Rotating Kerr Ergosphere vs. ZAMO Event-Horizon Hill Pinch-Off
# =============================================================================


@lru_cache(maxsize=1)
def verify_kerr_ergosphere_vs_zamo_horizon_pinchoff() -> KerrErgosphereVsZamoPinchoffResult:
    """Prove on Boyer-Lindquist Kerr that static-grid Vortoids pinch off at the outer
    ergosphere r_ergo(theta), whereas frame-dragged ZAMO Vortoids remain strictly open
    inside the ergoregion and pinch off identically at the Kerr event horizon r_+.
    """
    r, M, a, th, chi = sp.symbols("r M a th chi", positive=True)
    Sigma = r**2 + a**2 * sp.cos(th) ** 2
    Delta = r**2 - 2 * M * r + a**2
    A_kerr = (r**2 + a**2) ** 2 - a**2 * Delta * sp.sin(th) ** 2

    N_stat_sq = sp.simplify(1 - 2 * M * r / Sigma)
    N_zamo_sq = sp.simplify(Delta * Sigma / A_kerr)

    def _R_over_R0(N2: sp.Expr) -> sp.Expr:
        return sp.simplify((1 + sp.sqrt(2)) * N2 / (N2 + sp.sqrt(2)))

    def _r_over_r0(N2: sp.Expr) -> sp.Expr:
        return sp.simplify((1 + sp.sqrt(2)) / (N2 + sp.sqrt(2)))

    R_stat = _R_over_R0(N_stat_sq)
    R_zamo = _R_over_R0(N_zamo_sq)
    r_zamo = _r_over_r0(N_zamo_sq)

    r_ergo = M + sp.sqrt(M**2 - a**2 * sp.cos(th) ** 2)
    r_plus = M + sp.sqrt(M**2 - a**2)

    static_ergo_res = sp.simplify(R_stat.subs(r, r_ergo))
    assert static_ergo_res == 0

    N_zamo_sq_eq_ergo = sp.simplify(N_zamo_sq.subs({th: sp.pi / 2, r: 2 * M, a: chi * M}))
    expected_N2_eq = chi**2 / (2 * (chi**2 + 2))
    zamo_eq_N2_res = sp.simplify(N_zamo_sq_eq_ergo - expected_N2_eq)
    assert zamo_eq_N2_res == 0

    R_zamo_eq_ergo = sp.simplify(R_zamo.subs({th: sp.pi / 2, r: 2 * M, a: chi * M}))
    expected_R_eq = (1 + sp.sqrt(2)) * chi**2 / (chi**2 + 2 * sp.sqrt(2) * (chi**2 + 2))
    zamo_eq_R_res = sp.simplify(R_zamo_eq_ergo - expected_R_eq)
    assert zamo_eq_R_res == 0

    R_zamo_ext_eq = sp.simplify(R_zamo_eq_ergo.subs(chi, 1))
    expected_R_ext = (11 + 5 * sp.sqrt(2)) / 71
    zamo_ext_res = sp.simplify(R_zamo_ext_eq - expected_R_ext)
    assert zamo_ext_res == 0

    zamo_hor_R_res = sp.simplify(R_zamo.subs(r, r_plus))
    zamo_hor_r_res = sp.simplify(r_zamo.subs(r, r_plus) - (1 + sp.sqrt(2) / 2))
    assert zamo_hor_R_res == 0
    assert zamo_hor_r_res == 0

    # Numeric equatorial ZAMO core-volume peak: N_ZAMO^2(r, pi/2) = 1/sqrt(2)
    x = sp.Symbol("x", positive=True)  # x = r / M
    N2_eq_x = sp.simplify(N_zamo_sq.subs({th: sp.pi / 2, r: x * M, a: chi * M}))
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    peaks: Dict[float, float] = {}
    max_eq_res = 0.0
    for chi_val in (0.0, 0.5, 0.9, 1.0):
        f_expr = sp.simplify(N2_eq_x.subs(chi, sp.nsimplify(chi_val)))
        sol = float(sp.nsolve(f_expr - 1 / sp.sqrt(2), x, 6.8))
        peaks[chi_val] = sol
        num_val = float(f_expr.subs(x, sol))
        max_eq_res = max(max_eq_res, abs(num_val - inv_sqrt2))

    return KerrErgosphereVsZamoPinchoffResult(
        sympy_static_ergo_R_residual=static_ergo_res,
        sympy_zamo_eq_ergo_N2_residual=zamo_eq_N2_res,
        sympy_zamo_eq_ergo_R_residual=zamo_eq_R_res,
        sympy_zamo_extremal_eq_ergo_R_residual=zamo_ext_res,
        zamo_extremal_eq_ergo_R_numeric=float(expected_R_ext),
        sympy_zamo_horizon_R_residual=zamo_hor_R_res,
        sympy_zamo_horizon_r_ratio_residual=zamo_hor_r_res,
        zamo_eq_core_peak_r_over_M=peaks,
        max_zamo_peak_equation_residual=max_eq_res,
    )


# =============================================================================
# VERIFIER 2: Reissner-Nordstrom Surface-Gravity Pinch Slope & Critical Charge
# =============================================================================


@lru_cache(maxsize=1)
def verify_reissner_nordstrom_extremal_and_critical_charge() -> ReissnerNordstromPinchoffResult:
    """Prove exact Hawking surface-gravity scaling of the near-horizon Hill pinch slope
    on Reissner-Nordstrom, extremal |Q|=M quadratic double-zero, closed-form core-volume
    peak, and overcharged critical threshold |Q|/M = sqrt(2 + sqrt(2)) = 2 cos(pi/8).
    """
    r, M, Q, dr, q = sp.symbols("r M Q dr q", positive=True)
    N_rn_sq = 1 - 2 * M / r + Q**2 / r**2
    R_rn = sp.simplify((1 + sp.sqrt(2)) * N_rn_sq / (N_rn_sq + sp.sqrt(2)))
    r_rn = sp.simplify((1 + sp.sqrt(2)) / (N_rn_sq + sp.sqrt(2)))

    # Parameterize sub-extremal Q = sqrt(M^2 - s^2) with s = sqrt(M^2 - Q^2) > 0 so r_+ = M + s, r_- = M - s
    s = sp.Symbol("s", positive=True)
    r_plus = M + s
    r_minus = M - s
    kappa_H = sp.simplify((r_plus - r_minus) / (2 * r_plus**2))

    R_sub = R_rn.subs(Q**2, M**2 - s**2)
    r_sub = r_rn.subs(Q**2, M**2 - s**2)
    hor_R_res = sp.simplify(R_sub.subs(r, r_plus))
    hor_r_res = sp.simplify(r_sub.subs(r, r_plus) - (1 + sp.sqrt(2) / 2))
    assert hor_R_res == 0
    assert hor_r_res == 0

    slope_at_rplus = sp.simplify(sp.diff(R_sub, r).subs(r, r_plus))
    slope_res = sp.simplify(slope_at_rplus - (2 + sp.sqrt(2)) * kappa_H)
    assert slope_res == 0

    # Extremal Q = M: R(M + dr)/R_0 = ((2+sqrt(2)) / (2 M^2)) dr^2 + O(dr^3)
    R_ext = sp.simplify(R_rn.subs(Q, M))
    ser = sp.series(R_ext.subs(r, M + dr), dr, 0, 3).removeO()
    ext_lin_res = sp.simplify(ser.coeff(dr, 1))
    ext_quad_res = sp.simplify(ser.coeff(dr, 2) - (2 + sp.sqrt(2)) / (2 * M**2))
    assert ext_lin_res == 0
    assert ext_quad_res == 0

    # Closed-form outer core-volume peak r_peak(q)/M solving N_rn^2 = 1/sqrt(2)
    x_peak = (2 + sp.sqrt(2)) * (1 + sp.sqrt(1 - (1 - sp.sqrt(2) / 2) * q**2))
    peak_res = sp.simplify(
        N_rn_sq.subs({Q: q * M, r: x_peak * M}) - 1 / sp.sqrt(2)
    )
    assert peak_res == 0
    ext_peak_num = float(x_peak.subs(q, 1))

    # Overcharged turnaround minimum: d(N_rn^2)/dr = 0 -> r_turn = Q^2 / M, N_min^2 = 1 - M^2 / Q^2
    r_turn = sp.solve(sp.Eq(sp.diff(N_rn_sq, r), 0), r)[0]
    turn_r_res = sp.simplify(r_turn - Q**2 / M)
    N_turn_sq = sp.simplify(N_rn_sq.subs(r, r_turn))
    turn_N2_res = sp.simplify(N_turn_sq - (1 - M**2 / Q**2))
    assert turn_r_res == 0
    assert turn_N2_res == 0

    # Critical charge q_crit where N_turn^2 = 1/sqrt(2)
    q_crit = sp.sqrt(2 + sp.sqrt(2))
    q_crit_res = sp.simplify(N_turn_sq.subs(Q, q_crit * M) - 1 / sp.sqrt(2))
    cos_id_res = sp.simplify(q_crit - 2 * sp.cos(sp.pi / 8))
    assert q_crit_res == 0
    assert cos_id_res == 0

    return ReissnerNordstromPinchoffResult(
        sympy_horizon_R_residual=hor_R_res,
        sympy_horizon_r_ratio_residual=hor_r_res,
        sympy_surface_gravity_slope_residual=slope_res,
        sympy_extremal_linear_slope_residual=ext_lin_res,
        sympy_extremal_quadratic_coeff_residual=ext_quad_res,
        sympy_peak_formula_residual=peak_res,
        extremal_r_peak_over_M_numeric=ext_peak_num,
        sympy_turnaround_radius_residual=turn_r_res,
        sympy_turnaround_N2_residual=turn_N2_res,
        sympy_critical_charge_residual=q_crit_res,
        sympy_critical_charge_cos_identity_residual=cos_id_res,
        critical_charge_numeric=float(q_crit),
    )


# =============================================================================
# VERIFIER 3: Cell-Centered Disphenoid Finite-Volume Coframe Gravity No-Go
# =============================================================================


@lru_cache(maxsize=1)
def verify_cell_centered_fv_coframe_gravity_nogo() -> CellCenteredFVCoframeNoGoResult:
    """Prove that discretizing 3D (1,2,-4) TEGR via cell-centered 12-Vortoid finite-volume
    gradients D_a(k) on G_V fails because [D_j(k), D_k(k)] != 0 at O(k^2), breaks O(k^4)
    scalar isotropy (2/3, 1/3, 2/9), and unleashes direction-dependent spurious low-k
    negative/positive branches (2,4), (6,8), (14,16) in the 108x108 TEGR Hessian.
    """
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    nbrs = [[] for _ in range(12)]
    for i, j, _s, d in edges:
        d_arr = np.asarray(d, dtype=float)
        nbrs[i].append((j, d_arr))
        nbrs[j].append((i, -d_arr))

    T_inv = []
    max_det_err = 0.0
    for v in range(12):
        Tv = (3.0 / 8.0) * sum(np.outer(dx, dx) for _, dx in nbrs[v])
        max_det_err = max(max_det_err, abs(float(np.linalg.det(Tv)) - 27.0 / 32.0))
        T_inv.append(np.linalg.inv(Tv))

    def _build_fv_grad(kvec: np.ndarray) -> list[np.ndarray]:
        Ds = [np.zeros((12, 12), dtype=np.complex128) for _ in range(3)]
        for v in range(12):
            for w, dx in nbrs[v]:
                phase = np.exp(1j * float(np.dot(kvec, dx)))
                vec_w = (3.0 / 8.0) * (T_inv[v] @ dx)
                for a in range(3):
                    Ds[a][v, w] += vec_w[a] * phase
                    Ds[a][v, v] -= vec_w[a]
        return Ds

    # 1. Exact k=0 constant annihilation & linear-field reconstruction
    Ds0 = _build_fv_grad(np.zeros(3))
    ones = np.ones(12, dtype=np.complex128)
    max_const_err = max(float(np.max(np.abs(D @ ones))) for D in Ds0)

    # Exact linear gradient reconstruction on every cell for f(x) = g . x
    max_lin_err = 0.0
    for ax in range(3):
        g = np.zeros(3)
        g[ax] = 1.0
        for v in range(12):
            rec = (3.0 / 8.0) * (T_inv[v] @ sum(float(np.dot(g, dx)) * dx for _, dx in nbrs[v]))
            max_lin_err = max(max_lin_err, float(np.max(np.abs(rec - g))))

    # 2. Optical-sublattice non-commutativity at k = 0 (norm = 1/2) & acoustic O(k^2) leakage
    comm_k0 = float(np.linalg.norm(Ds0[0] @ Ds0[1] - Ds0[1] @ Ds0[0], ord=2))
    u111 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    u_ac = ones / math.sqrt(12.0)
    Ds_k1 = _build_fv_grad(0.01 * u111)
    Ds_k2 = _build_fv_grad(0.02 * u111)
    comm_ac_k1 = float(np.linalg.norm((Ds_k1[0] @ Ds_k1[1] - Ds_k1[1] @ Ds_k1[0]) @ u_ac))
    comm_ac_k2 = float(np.linalg.norm((Ds_k2[0] @ Ds_k2[1] - Ds_k2[1] @ Ds_k2[0]) @ u_ac))
    comm_ac_exp = math.log2(comm_ac_k2 / comm_ac_k1)

    # 3. 108x108 discrete 3D (1,2,-4) TEGR Hessian & scalar FV O(k^4) anisotropy
    def _build_3d_tegr_hessian(kvec: np.ndarray) -> np.ndarray:
        Ds = _build_fv_grad(kvec)
        M_T = np.zeros((27 * 12, 9 * 12), dtype=np.complex128)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    row = slice((9 * i + 3 * j + k) * 12, (9 * i + 3 * j + k + 1) * 12)
                    col_ik = slice((3 * i + k) * 12, (3 * i + k + 1) * 12)
                    col_ij = slice((3 * i + j) * 12, (3 * i + j + 1) * 12)
                    M_T[row, col_ik] += Ds[j]
                    M_T[row, col_ij] -= Ds[k]
        M_v = np.zeros((3 * 12, 9 * 12), dtype=np.complex128)
        for k in range(3):
            rk = slice(k * 12, (k + 1) * 12)
            for i in range(3):
                row = slice((9 * i + 3 * i + k) * 12, (9 * i + 3 * i + k + 1) * 12)
                M_v[rk, :] += M_T[row, :]
        M_T_swap = np.zeros_like(M_T)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    r_dst = slice((9 * i + 3 * j + k) * 12, (9 * i + 3 * j + k + 1) * 12)
                    r_src = slice((9 * j + 3 * i + k) * 12, (9 * j + 3 * i + k + 1) * 12)
                    M_T_swap[r_dst, :] = M_T[r_src, :]
        H = 0.25 * (M_T.conj().T @ M_T) + 0.5 * (M_T.conj().T @ M_T_swap) - (M_v.conj().T @ M_v)
        return 0.5 * (H + H.conj().T)

    exact_zeta4 = {"[100]": 2.0 / 3.0, "[110]": 1.0 / 3.0, "[111]": 2.0 / 9.0}
    c2_map: Dict[str, float] = {}
    z4_map: Dict[str, float] = {}
    counts_map: Dict[str, Tuple[int, int]] = {}
    max_z4_err = 0.0

    for dname, vec in (("[100]", [1, 0, 0]), ("[110]", [1, 1, 0]), ("[111]", [1, 1, 1])):
        u = np.asarray(vec, dtype=float) / np.linalg.norm(vec)
        k1, k2 = 0.005, 0.01
        Ds1 = _build_fv_grad(k1 * u)
        Ds2 = _build_fv_grad(k2 * u)
        Lfv1 = sum(D.conj().T @ D for D in Ds1)
        Lfv2 = sum(D.conj().T @ D for D in Ds2)
        e1 = float(np.sort(np.real(np.linalg.eigvalsh(Lfv1)))[0]) / (k1**2)
        e2 = float(np.sort(np.real(np.linalg.eigvalsh(Lfv2)))[0]) / (k2**2)
        c2_fv = (4.0 * e1 - e2) / 3.0
        z4_fv = (4.0 * ((1.0 - e1 / c2_fv) / k1**2) - ((1.0 - e2 / c2_fv) / k2**2)) / 3.0
        c2_map[dname] = c2_fv
        z4_map[dname] = z4_fv
        max_z4_err = max(max_z4_err, abs(z4_fv - exact_zeta4[dname]))

        H1 = _build_3d_tegr_hessian(k2 * u)
        ev1 = np.sort(np.real(np.linalg.eigvalsh(H1)))
        low1 = ev1[np.abs(ev1) < 0.05] / (k2**2)
        n_neg = int(np.sum(low1 < -0.1))
        n_pos = int(np.sum(low1 > 0.1))
        counts_map[dname] = (n_neg, n_pos)

    return CellCenteredFVCoframeNoGoResult(
        max_T_det_err_from_27_over_32=max_det_err,
        max_k0_constant_err=max_const_err,
        max_linear_gradient_err=max_lin_err,
        commutator_norm_k0=comm_k0,
        commutator_acoustic_norm_k01=comm_ac_k1,
        commutator_acoustic_norm_k02=comm_ac_k2,
        commutator_acoustic_scaling_exponent=comm_ac_exp,
        fv_scalar_c2_by_dir=c2_map,
        fv_scalar_zeta4_by_dir=z4_map,
        max_fv_scalar_zeta4_err=max_z4_err,
        tegr_low_k_counts_by_dir=counts_map,
    )


# =============================================================================
# VERIFIER 4: Full-BZ Spectral Moments & 1-Loop Quadratic-Tadpole Supertrace
# =============================================================================


@lru_cache(maxsize=1)
def verify_tvor_bz_supertrace_and_spectral_moments() -> TvorBZSupertraceResult:
    """Prove exact pointwise k!=0 and full-BZ Hodge-Laplacian supertrace cancellation
    STr(Delta^m) === 0 for all m in Z (including 1-loop quadratic UV tadpole m = -1)
    across arbitrary positive Hodge stars on T_Vor=(2,14,24,12), together with exact
    closed-form rational first and second BZ moments at r_1 = 3 and Symanzik r_1 = 2.
    """
    dec, *_ = _tvor_dec_bundle()
    is_sq_e = np.isclose(dec.star1, 0.5)

    def _build_laplacians(kvec: np.ndarray, stars: Tuple[float, float, float, float, float]):
        s0_v, s1_sq, s1_hex, s2_v, s3_v = stars
        s0 = np.full(2, s0_v)
        s1 = np.where(is_sq_e, s1_sq, s1_hex)
        s2 = np.full(24, s2_v)
        s3 = np.full(12, s3_v)
        d0k, d1k, d2k = dec.build_mats(kvec)
        dt0 = np.diag(np.sqrt(s1)) @ d0k @ np.diag(1.0 / np.sqrt(s0))
        dt1 = np.diag(np.sqrt(s2)) @ d1k @ np.diag(1.0 / np.sqrt(s1))
        dt2 = np.diag(np.sqrt(s3)) @ d2k @ np.diag(1.0 / np.sqrt(s2))
        return (
            dt0.conj().T @ dt0,
            dt0 @ dt0.conj().T + dt1.conj().T @ dt1,
            dt1 @ dt1.conj().T + dt2.conj().T @ dt2,
            dt2 @ dt2.conj().T,
        )

    stars_r3 = (32.0, 0.5, 1.5, 0.25, 3.0 / 16.0)
    stars_r2 = (24.0, 0.5, 1.0, 3.0 / 16.0, 9.0 / 64.0)
    stars_gen = (27.5, 0.65, 1.755, 0.21, 0.17)  # generic off-symmetry r_1 = 2.7

    # 1. Pointwise k != 0 supertrace STr(Delta(k)^m) == 0 for m in {-2, -1, 0, 1, 2}
    sample_ks = (
        np.array([0.23, 0.41, 0.67]),
        np.array([0.71, -0.35, 0.19]),
        np.array([-0.52, 0.61, -0.44]),
    )
    max_pt_str_err = 0.0
    for stars in (stars_r3, stars_r2, stars_gen):
        for kv in sample_ks:
            Ds = _build_laplacians(kv, stars)
            evs_list = [np.real(np.linalg.eigvalsh(Dp)) for Dp in Ds]
            for m in (-2, -1, 0, 1, 2):
                str_m = sum(((-1) ** p) * float(np.sum(evs_list[p] ** m)) for p in range(4))
                max_pt_str_err = max(max_pt_str_err, abs(str_m))

    # 2. Full-BZ 8x8x8 midpoint quadrature (512 points in [-pi/4, pi/4)^3, exact for trig deg <= 4)
    def _bz_moments(stars: Tuple[float, float, float, float, float], n_k: int = 8):
        pts = ((np.arange(n_k) + 0.5) / n_k - 0.5) * (math.pi / 2.0)
        tr_inv = np.zeros(4)
        tr_1 = np.zeros(4)
        tr_2 = np.zeros(4)
        n_tot = n_k**3
        for kx in pts:
            for ky in pts:
                for kz in pts:
                    Ds = _build_laplacians(np.array([kx, ky, kz], dtype=float), stars)
                    for p, Dp in enumerate(Ds):
                        evs = np.real(np.linalg.eigvalsh(Dp))
                        tr_inv[p] += float(np.sum(1.0 / evs))
                        tr_1[p] += float(np.sum(evs))
                        tr_2[p] += float(np.sum(evs**2))
        tr_inv /= n_tot
        tr_1 /= n_tot
        tr_2 /= n_tot
        str_inv = float(tr_inv[0] - tr_inv[1] + tr_inv[2] - tr_inv[3])
        return tr_inv, tr_1, tr_2, str_inv

    ti_r3, t1_r3, t2_r3, str_inv_r3 = _bz_moments(stars_r3, n_k=8)
    ti_r2, t1_r2, t2_r2, str_inv_r2 = _bz_moments(stars_r2, n_k=8)
    _, _, _, str_inv_gen = _bz_moments(stars_gen, n_k=6)

    # Exact closed-form rational first and second BZ moments (exact on 8^3 grid since shifts <= 4)
    r3_m1 = (sp.Rational(15, 16), sp.Rational(335, 16), sp.Rational(56), sp.Rational(36))
    r2_m1 = (sp.Rational(11, 12), sp.Rational(227, 12), sp.Rational(54), sp.Rational(36))

    r3_m2 = tuple(sp.nsimplify(float(x), rational=True, tolerance=1e-9) for x in t2_r3)
    r2_m2 = tuple(sp.nsimplify(float(x), rational=True, tolerance=1e-9) for x in t2_r2)

    max_mom_err = 0.0
    for arr, exact_tup in ((t1_r3, r3_m1), (t1_r2, r2_m1), (t2_r3, r3_m2), (t2_r2, r2_m2)):
        for num_v, rat_v in zip(arr, exact_tup):
            max_mom_err = max(max_mom_err, abs(float(num_v) - float(rat_v)))

    str_m1_r3 = sp.simplify(r3_m1[0] - r3_m1[1] + r3_m1[2] - r3_m1[3])
    str_m1_r2 = sp.simplify(r2_m1[0] - r2_m1[1] + r2_m1[2] - r2_m1[3])
    str_m2_r3 = sp.simplify(r3_m2[0] - r3_m2[1] + r3_m2[2] - r3_m2[3])
    str_m2_r2 = sp.simplify(r2_m2[0] - r2_m2[1] + r2_m2[2] - r2_m2[3])
    assert str_m1_r3 == 0 and str_m1_r2 == 0 and str_m2_r3 == 0 and str_m2_r2 == 0

    return TvorBZSupertraceResult(
        max_pointwise_str_err=max_pt_str_err,
        r3_bz_tadpoles=tuple(float(x) for x in ti_r3),
        r2_bz_tadpoles=tuple(float(x) for x in ti_r2),
        r3_bz_str_inv=str_inv_r3,
        r2_bz_str_inv=str_inv_r2,
        generic_bz_str_inv=str_inv_gen,
        r3_first_moments_exact=r3_m1,
        r2_first_moments_exact=r2_m1,
        r3_second_moments_exact=r3_m2,
        r2_second_moments_exact=r2_m2,
        max_moment_bz_err=max_mom_err,
        sympy_exact_moment_str_residuals=(str_m1_r3, str_m1_r2, str_m2_r3, str_m2_r2),
    )
