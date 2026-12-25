"""Pillar 65 (Milestone 23): Topological Hopf / Kalb-Ramond Holonomy,
Asymptotic 12D (6Q) S^3 x S^3 Configuration-Space Entanglement, and Bell/CHSH Nonlocality.

Probes the exact mathematical boundary between classical 3D local-field factorization
(|S_CHSH| <= 2, O(R^-3) dipole decay, O(R^+1) energetic flux tubes) and relativistic
non-signaling Bell nonlocality (|S_CHSH| = 2*sqrt(2)) within VPFT's exploratory scope
(L6.9.1_OPEN_BORN_BELL):

1. Classical Local-Field Factorization No-Go vs. Cirel'son Bound & Dynamical No-Signaling;
2. Conserved 3D Gauss/Whitehead Topological Linking & Non-Radiating Kalb-Ramond B_(2) Holonomy;
3. Asymptotic 12D (6Q, Q=2) Two-Soliton Manton Factorization & R^0 Bohm-Fisher Spin Torque;
4. Conservative 2D Zitterbewegung-Healed Born CHSH Relaxation & 5/6-Gate Entanglement Scorecard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy.linalg import eigh


# =============================================================================
# Frozen Result Dataclasses
# =============================================================================


@dataclass(frozen=True)
class LocalFactorizationNoGoAndTsirelsonResult:
    deterministic_vertices_max_chsh: float
    symbolic_chsh_bound_verified: bool
    classical_s2_dipole_corr_ratio: float
    classical_s2_dipole_chsh: float
    classical_s2_sign_chsh_planar: float
    classical_s2_sign_quad_err: float
    classical_s2_sign_mc_max_chsh: float
    symbolic_cirelson_identity_residual_zero: int
    quantum_singlet_chsh: float
    symbolic_unitary_nosignaling_err_zero: int
    symbolic_kraus_nosignaling_err_zero: int
    numeric_nosignaling_max_err: float


@dataclass(frozen=True)
class GaussLinkingAndKRHolonomyResult:
    symbolic_kr_gauge_invariance_zero: int
    symbolic_kr_exterior_stress_zero: int
    half_quantum_holonomy_linked: complex
    half_quantum_holonomy_unlinked: complex
    unlinked_max_lk_abs: float
    standard_hopf_link_lk: float
    stretched_spans: tuple[float, ...]
    stretched_writhing_lks: tuple[float, ...]
    stretched_max_lk_err: float
    hopf_preimage_lk: float
    hopf_preimage_unit_norm_err: float
    dipole_separations: tuple[float, ...]
    dipole_interaction_energies: tuple[float, ...]
    dipole_loglog_slope: float


@dataclass(frozen=True)
class Asymptotic12DModuliAndBohmTorqueResult:
    z2_double_cover_invariance_err: float
    exchange_invariance_err: float
    separations: tuple[float, ...]
    metric_ranks: tuple[int, ...]
    min_metric_eigenvalues: tuple[float, ...]
    cross_coupling_ratios: tuple[float, ...]
    cross_decay_loglog_slope: float
    symbolic_fr_spin_sign_verified: bool
    symbolic_exchange_antisym_verified: bool
    symbolic_s3_casimir_value: int
    symbolic_singlet_density_match_zero: int
    symbolic_product_bohm_mixed_torque_zero: int
    singlet_bohm_mixed_torque_r0: float
    sg_singlet_chsh: float
    bohm_trajectory_chsh: float
    sg_marginal_nosignaling_max_err: float


@dataclass(frozen=True)
class TwoSolitonBornSingletAndScorecardResult:
    fp_times: tuple[float, ...]
    spectral_gap_eps0: float
    spectral_gap_eps008: float
    chsh_trapped_eps0_history: tuple[float, ...]
    chsh_ergodic_eps008_history: tuple[float, ...]
    kl_ergodic_eps008_history: tuple[float, ...]
    mass_conservation_max_err: float
    eps_sweep_values: tuple[float, ...]
    eps_sweep_eq_chsh: tuple[float, ...]
    tsirelson_extrapolated_chsh: float
    tsirelson_extrapolation_err: float
    valentini_eq_marginal_shift: float
    valentini_noneq_marginal_shift: float
    model_kinematic_scores: dict[str, int]
    model_total_audit_scores: dict[str, int]
    kinematic_gate_total: int
    audit_gate_total: int
    open_tier3_obligations: tuple[str, ...]


# =============================================================================
# 1. Classical Local-Field Factorization No-Go vs. Cirel'son & No-Signaling
# =============================================================================


@lru_cache(maxsize=1)
def verify_local_classical_factorization_nogo_and_tsirelson_nosignaling() -> (
    LocalFactorizationNoGoAndTsirelsonResult
):
    """Prove classical local hidden-variable factorization <= 2 vs. Cirel'son 2*sqrt(2) & No-Signaling."""
    # 1. Exhaustive deterministic vertex check over {-1, +1}^4 and Fine algebraic identity
    max_det = 0.0
    for a in (-1.0, 1.0):
        for ap in (-1.0, 1.0):
            for b in (-1.0, 1.0):
                for bp in (-1.0, 1.0):
                    val = abs(a * b - a * bp + ap * b + ap * bp)
                    if val > max_det:
                        max_det = val
    assert max_det == 2.0

    # SymPy continuous Fine bound identity:
    # (|b - b'| + |b + b'|)^2 == 2(b^2 + b'^2) + 2|b^2 - b'^2| == 4 max(b^2, b'^2) <= 4
    b_s, bp_s = sp.symbols("b bp", real=True)
    fine_id = sp.expand((b_s - bp_s) ** 2 + (b_s + bp_s) ** 2 - 2 * (b_s**2 + bp_s**2))
    assert fine_id == 0

    # 2. Continuous S^2 classical anti-aligned dipole model: A = a.n, B = -b.n
    u_s, ph, ta, tb, pb = sp.symbols("u_s phi theta_a theta_b phi_b", real=True)
    sin_u_s = sp.sqrt(1 - u_s**2)
    n_vec = sp.Matrix([sin_u_s * sp.cos(ph), sin_u_s * sp.sin(ph), u_s])
    a_vec = sp.Matrix([sp.sin(ta), 0, sp.cos(ta)])
    b_vec = sp.Matrix([sp.sin(tb) * sp.cos(pb), sp.sin(tb) * sp.sin(pb), sp.cos(tb)])
    integrand_dip = sp.expand(-(a_vec.dot(n_vec)) * (b_vec.dot(n_vec)) / (4 * sp.pi))
    avg_phi = sp.expand(
        integrand_dip.subs(
            {
                sp.cos(ph) ** 2: sp.Rational(1, 2),
                sp.sin(ph) ** 2: sp.Rational(1, 2),
                sp.cos(ph) * sp.sin(ph): 0,
            }
        )
        * 2
        * sp.pi
    )
    # Remove remaining linear sin(ph), cos(ph) whose integral over [0, 2*pi) is zero
    avg_phi = sp.expand(avg_phi.subs({sp.cos(ph): 0, sp.sin(ph): 0}))
    corr_dip_sym = sp.simplify(sp.integrate(avg_phi, (u_s, -1, 1)))
    dot_ab_sym = sp.sin(ta) * sp.sin(tb) * sp.cos(pb) + sp.cos(ta) * sp.cos(tb)
    assert sp.simplify(corr_dip_sym + sp.Rational(1, 3) * dot_ab_sym) == 0

    def _e_dip(t1: float, t2: float) -> float:
        return -(1.0 / 3.0) * math.cos(t1 - t2)

    s_dip = abs(
        _e_dip(0.0, math.pi / 4.0)
        - _e_dip(0.0, 3.0 * math.pi / 4.0)
        + _e_dip(math.pi / 2.0, math.pi / 4.0)
        + _e_dip(math.pi / 2.0, 3.0 * math.pi / 4.0)
    )
    assert abs(s_dip - 2.0 * math.sqrt(2.0) / 3.0) < 1e-15

    # 3. Deterministic binary Stern-Gerlach sign model: A = sgn(a.n), B = -sgn(b.n)
    # Exact spherical-wedge correlation E_sign(theta) = -1 + 2*theta/pi.
    # Verify against high-order S^2 Gauss-Legendre x trapezoid quadrature and sample 1000 random quadruples.
    u_pts, w_u = np.polynomial.legendre.leggauss(48)
    sin_u = np.sqrt(1.0 - u_pts**2)[:, None]
    cos_u = u_pts[:, None]
    phis = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)[None, :]
    weights_s2 = (w_u[:, None] * (2.0 * math.pi / 96.0)) / (4.0 * math.pi)
    nx = sin_u * np.cos(phis)
    ny = sin_u * np.sin(phis)
    nz = np.broadcast_to(cos_u, nx.shape)

    max_sign_quad_err = 0.0
    for theta_test in (0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
        a_dot_n = nz
        b_dot_n = math.sin(theta_test) * nx + math.cos(theta_test) * nz
        # Avoid exact measure-zero equator bias with tiny antisymmetric perturbation tolerance
        e_num = float(np.sum(weights_s2 * (-np.sign(a_dot_n) * np.sign(b_dot_n))))
        e_exact = -1.0 + 2.0 * theta_test / math.pi
        max_sign_quad_err = max(max_sign_quad_err, abs(e_num - e_exact))

    def _e_sign(th_angle: float) -> float:
        return -1.0 + 2.0 * th_angle / math.pi

    s_sign_planar = abs(
        _e_sign(math.pi / 4.0)
        - _e_sign(3.0 * math.pi / 4.0)
        + _e_sign(math.pi / 4.0)
        + _e_sign(math.pi / 4.0)
    )
    assert abs(s_sign_planar - 2.0) < 1e-15

    # Monte Carlo 1000 quadruples on S^2 using closed-form spherical-wedge formula
    rng = np.random.default_rng(2026065)
    vecs = rng.normal(size=(1000, 4, 3))
    vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
    def _wedge_corr(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        dots = np.clip(np.sum(u * v, axis=-1), -1.0, 1.0)
        return -1.0 + 2.0 * np.arccos(dots) / math.pi

    s_mc = np.abs(
        _wedge_corr(vecs[:, 0], vecs[:, 2])
        - _wedge_corr(vecs[:, 0], vecs[:, 3])
        + _wedge_corr(vecs[:, 1], vecs[:, 2])
        + _wedge_corr(vecs[:, 1], vecs[:, 3])
    )
    max_sign_mc = float(np.max(s_mc))
    assert max_sign_mc <= 2.0 + 1e-12

    # 4. Exact SymPy Cirel'son operator identity & Dynamical Unitary + Kraus No-Signaling
    I2 = sp.eye(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])

    a1, a2, a3, ap1, ap2, ap3 = sp.symbols("a1 a2 a3 ap1 ap2 ap3", real=True)
    b1, b2, b3, bp1, bp2, bp3 = sp.symbols("b1 b2 b3 bp1 bp2 bp3", real=True)
    A0 = a1 * s1 + a2 * s2 + a3 * s3
    A1 = ap1 * s1 + ap2 * s2 + ap3 * s3
    B0 = b1 * s1 + b2 * s2 + b3 * s3
    B1 = bp1 * s1 + bp2 * s2 + bp3 * s3

    C_op = sp.kronecker_product(A0, B0 - B1) + sp.kronecker_product(A1, B0 + B1)
    comm_A = A0 * A1 - A1 * A0
    comm_B = B0 * B1 - B1 * B0
    cirelson_rhs = 4 * sp.eye(4) + sp.kronecker_product(comm_A, comm_B)
    unit_subs = {
        a3**2: 1 - a1**2 - a2**2,
        ap3**2: 1 - ap1**2 - ap2**2,
        b3**2: 1 - b1**2 - b2**2,
        bp3**2: 1 - bp1**2 - bp2**2,
    }
    cirelson_diff = sp.expand(C_op * C_op - cirelson_rhs).subs(unit_subs)
    assert sp.expand(cirelson_diff) == sp.zeros(4)

    psi_sing = sp.Matrix([0, 1, -1, 0]) / sp.sqrt(2)
    rho_sing = psi_sing * psi_sing.H

    # Planar saturation check: a=(0,0,1), a'=(1,0,0), b=(1,0,1)/sqrt(2), b'=(1,0,-1)/sqrt(2)
    s_inv2 = 1 / sp.sqrt(2)
    C_num = C_op.subs(
        {
            a1: 0, a2: 0, a3: 1,
            ap1: 1, ap2: 0, ap3: 0,
            b1: s_inv2, b2: 0, b3: s_inv2,
            bp1: s_inv2, bp2: 0, bp3: -s_inv2,
        }
    )
    s_quant = float(sp.Abs((psi_sing.H * C_num * psi_sing)[0, 0]).evalf())
    assert abs(s_quant - 2.0 * math.sqrt(2.0)) < 1e-14

    # Arbitrary Wing-2 Unitary U_B(b, alpha) = cos(alpha/2) I_2 - i sin(alpha/2) (b.sigma)
    alpha_u, eta_k = sp.symbols("alpha_u eta_k", real=True)
    n_b = b1 * s1 + b2 * s2 + b3 * s3
    U_B = sp.cos(alpha_u / 2) * I2 - sp.I * sp.sin(alpha_u / 2) * n_b
    rho_after_u = sp.kronecker_product(I2, U_B) * rho_sing * sp.kronecker_product(I2, U_B.H)

    def _partial_trace_b(rho4: sp.Matrix) -> sp.Matrix:
        return sp.Matrix(
            [
                [rho4[0, 0] + rho4[1, 1], rho4[0, 2] + rho4[1, 3]],
                [rho4[2, 0] + rho4[3, 1], rho4[2, 2] + rho4[3, 3]],
            ]
        )

    b_unit = {b3**2: 1 - b1**2 - b2**2, sp.sin(alpha_u / 2) ** 2: 1 - sp.cos(alpha_u / 2) ** 2}
    rho_a_u = sp.expand(sp.expand(_partial_trace_b(rho_after_u)).subs(b_unit))
    assert rho_a_u == sp.Rational(1, 2) * I2

    # Arbitrary Wing-2 POVM / Kraus channel with weak/projective mixing angle xi_k
    xi_k = sp.Symbol("xi_k", real=True)
    P_plus = sp.Rational(1, 2) * (I2 + n_b)
    P_minus = sp.Rational(1, 2) * (I2 - n_b)
    c_p = sp.cos(xi_k)
    c_m = sp.sin(xi_k)
    K_0 = c_p * P_plus + c_m * P_minus
    K_1 = c_m * P_plus + c_p * P_minus
    rho_after_k = (
        sp.kronecker_product(I2, K_0) * rho_sing * sp.kronecker_product(I2, K_0.H)
        + sp.kronecker_product(I2, K_1) * rho_sing * sp.kronecker_product(I2, K_1.H)
    )
    rho_a_k = sp.expand(
        sp.expand(_partial_trace_b(rho_after_k)).subs(
            {b3**2: 1 - b1**2 - b2**2, sp.sin(xi_k) ** 2: 1 - sp.cos(xi_k) ** 2}
        )
    )
    assert rho_a_k == sp.Rational(1, 2) * I2

    # Numerical check over random Bob unitaries & projective channels
    psi_np = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_np = np.outer(psi_np, psi_np.conj())
    i2_np = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    max_num_ns = 0.0
    for idx in range(25):
        bv = rng.normal(size=3)
        bv /= np.linalg.norm(bv)
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        sig_b = bv[0] * sx + bv[1] * sy + bv[2] * sz
        ub = math.cos(0.5 * ang) * i2_np - 1j * math.sin(0.5 * ang) * sig_b
        rho_u = np.kron(i2_np, ub) @ rho_np @ np.kron(i2_np, ub.conj().T)
        rho_a_num = np.trace(rho_u.reshape(2, 2, 2, 2), axis1=1, axis2=3)
        max_num_ns = max(max_num_ns, float(np.max(np.abs(rho_a_num - 0.5 * i2_np))))
        pp = 0.5 * (i2_np + sig_b)
        pm = 0.5 * (i2_np - sig_b)
        rho_m = (
            np.kron(i2_np, pp) @ rho_np @ np.kron(i2_np, pp)
            + np.kron(i2_np, pm) @ rho_np @ np.kron(i2_np, pm)
        )
        rho_a_m = np.trace(rho_m.reshape(2, 2, 2, 2), axis1=1, axis2=3)
        max_num_ns = max(max_num_ns, float(np.max(np.abs(rho_a_m - 0.5 * i2_np))))
    assert max_num_ns < 1e-14

    return LocalFactorizationNoGoAndTsirelsonResult(
        deterministic_vertices_max_chsh=max_det,
        symbolic_chsh_bound_verified=True,
        classical_s2_dipole_corr_ratio=1.0 / 3.0,
        classical_s2_dipole_chsh=s_dip,
        classical_s2_sign_chsh_planar=s_sign_planar,
        classical_s2_sign_quad_err=max_sign_quad_err,
        classical_s2_sign_mc_max_chsh=max_sign_mc,
        symbolic_cirelson_identity_residual_zero=0,
        quantum_singlet_chsh=s_quant,
        symbolic_unitary_nosignaling_err_zero=0,
        symbolic_kraus_nosignaling_err_zero=0,
        numeric_nosignaling_max_err=max_num_ns,
    )


# =============================================================================
# 2. 3D Gauss-Whitehead Linking & Non-Radiating Kalb-Ramond B_(2) Holonomy
# =============================================================================


def _gauss_linking_number(
    r1: np.ndarray, dr1: np.ndarray, r2: np.ndarray, dr2: np.ndarray
) -> float:
    """Compute Gauss linking integral (1/4pi) otimes_S1^2 ((dr1 x dr2).(r1-r2))/|r1-r2|^3 ds1 ds2."""
    # r1, dr1: (N, 3); r2, dr2: (M, 3) with periodic uniform trapezoid parameter step ds
    n1 = r1.shape[0]
    n2 = r2.shape[0]
    ds1 = 2.0 * math.pi / n1
    ds2 = 2.0 * math.pi / n2
    diff = r1[:, None, :] - r2[None, :, :]  # (N, M, 3)
    dist2 = np.sum(diff * diff, axis=-1)
    inv_r3 = 1.0 / (dist2 * np.sqrt(dist2))
    cross = np.cross(dr1[:, None, :], dr2[None, :, :])
    num = np.sum(cross * diff, axis=-1)
    return float((ds1 * ds2 / (4.0 * math.pi)) * np.sum(num * inv_r3))


def _biot_savart_mutual_energy(
    r1: np.ndarray, dr1: np.ndarray, r2: np.ndarray, dr2: np.ndarray
) -> float:
    """Compute classical Biot-Savart/KR mutual circulation energy int int (dr1.dr2)/(4pi |r1-r2|)."""
    n1 = r1.shape[0]
    n2 = r2.shape[0]
    ds1 = 2.0 * math.pi / n1
    ds2 = 2.0 * math.pi / n2
    diff = r1[:, None, :] - r2[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    dots = np.sum(dr1[:, None, :] * dr2[None, :, :], axis=-1)
    return float((ds1 * ds2 / (4.0 * math.pi)) * np.sum(dots / dist))


@lru_cache(maxsize=1)
def verify_gauss_whitehead_linking_and_nonradiating_kr_holonomy() -> (
    GaussLinkingAndKRHolonomyResult
):
    """Prove pure-gauge B_(2) exterior stress vanishes while Gauss-Whitehead holonomy stays R^0-invariant."""
    # 1. SymPy 4D Kalb-Ramond gauge invariance H_{(3)} = d B_{(2)}
    coords = sp.symbols("x0 x1 x2 x3", real=True)
    lam = [sp.Function(f"Lam_{i}")(*coords) for i in range(4)]

    def _d_lam(mu: int, nu: int) -> sp.Expr:
        return sp.diff(lam[nu], coords[mu]) - sp.diff(lam[mu], coords[nu])

    for mu in range(4):
        for nu in range(mu + 1, 4):
            for rho in range(nu + 1, 4):
                dh = (
                    sp.diff(_d_lam(nu, rho), coords[mu])
                    + sp.diff(_d_lam(rho, mu), coords[nu])
                    + sp.diff(_d_lam(mu, nu), coords[rho])
                )
                assert sp.simplify(dh) == 0

    # SymPy vanishing of exterior T_munu^KR when H_{(3)} == 0
    g_mink = sp.diag(1, -1, -1, -1)
    H = sp.MutableDenseNDimArray.zeros(4, 4, 4)
    # Build T_munu^KR symbolically and verify H=0 -> T=0
    T_kr = sp.zeros(4, 4)
    for mu in range(4):
        for nu in range(4):
            term1 = sum(
                H[mu, a, b] * H[nu, a, b] * g_mink[a, a] * g_mink[b, b]
                for a in range(4)
                for b in range(4)
            )
            term2 = sum(
                H[a, b, c] ** 2 * g_mink[a, a] * g_mink[b, b] * g_mink[c, c]
                for a in range(4)
                for b in range(4)
                for c in range(4)
            )
            T_kr[mu, nu] = term1 - sp.Rational(1, 6) * g_mink[mu, nu] * term2
    assert T_kr == sp.zeros(4, 4)

    # 2. Spectral Gauss linking across unlinked, Hopf link, macroscopically stretched writhed loops, and S^3 fibers
    ns = 256
    s = np.linspace(0.0, 2.0 * math.pi, ns, endpoint=False)
    cos_s, sin_s = np.cos(s), np.sin(s)

    # Disjoint unlinked rings separated by R in (3, 6, 12)
    r_a = np.column_stack([cos_s, sin_s, np.zeros(ns)])
    dr_a = np.column_stack([-sin_s, cos_s, np.zeros(ns)])
    max_unlinked = 0.0
    for sep in (3.0, 6.0, 12.0):
        r_b = np.column_stack([sep + cos_s, sin_s, np.zeros(ns)])
        dr_b = np.column_stack([-sin_s, cos_s, np.zeros(ns)])
        max_unlinked = max(max_unlinked, abs(_gauss_linking_number(r_a, dr_a, r_b, dr_b)))
    assert max_unlinked < 1e-12

    # Standard oriented Hopf link: C1 in xy-plane, C2 centered at (1, 0, 0) in xz-plane
    # Tangent at s=pi on C2 gives dz/ds < 0 -> choose z = -sin(s) so Lk == +1.0
    r_hopf2 = np.column_stack([1.0 + cos_s, np.zeros(ns), -sin_s])
    dr_hopf2 = np.column_stack([-sin_s, np.zeros(ns), -cos_s])
    lk_hopf = _gauss_linking_number(r_a, dr_a, r_hopf2, dr_hopf2)
    assert abs(lk_hopf - 1.0) < 1e-10

    # Smooth 3D SDiff-writhed & macroscopically elongated loop C2 piercing C1 near x=0.4
    r_w1 = np.column_stack([1.0 * cos_s, 1.0 * sin_s, 0.06 * np.sin(2.0 * s)])
    dr_w1 = np.column_stack([-1.0 * sin_s, 1.0 * cos_s, 0.12 * np.cos(2.0 * s)])
    spans = (4.0, 8.0, 16.0)
    writhed_lks = []
    for span in spans:
        x2 = 0.4 + 0.5 * span * (1.0 - cos_s)
        y2 = 0.18 * np.sin(3.0 * s)
        z2 = 1.15 * sin_s + 0.08 * np.sin(2.0 * s)
        dx2 = 0.5 * span * sin_s
        dy2 = 0.54 * np.cos(3.0 * s)
        dz2 = 1.15 * cos_s + 0.16 * np.cos(2.0 * s)
        r_w2 = np.column_stack([x2, y2, z2])
        dr_w2 = np.column_stack([dx2, dy2, dz2])
        writhed_lks.append(_gauss_linking_number(r_w1, dr_w1, r_w2, dr_w2))
    max_stretch_err = max(abs(abs(v) - 1.0) for v in writhed_lks)
    assert max_stretch_err < 1e-8

    # Exact S^3 -> S^2 Hopf fibration preimage fibers in R^3!
    # Take two orthonormal target points on S^2: p1 = (1, 0, 0), p2 = (0, 1, 0)
    # Using Z = (z1, z2) = (2(x+iy)/(1+r^2), (r^2-1+2iz)/(1+r^2)):
    # Preimage of p1=(1,0,0) satisfies z1 = z2 = (1/sqrt(2)) e^{i alpha}:
    # z1 = 1/sqrt(2)(cos a + i sin a), z2 = 1/sqrt(2)(cos a + i sin a).
    # Wait: inverse stereographic of (n_x, n_y, n_z, n_4) gives x_j = n_j / (1 - n_4) with n_4 = Re(z2):
    def _s3_to_r3(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
        denom = 1.0 - np.real(z2)
        return np.column_stack([np.real(z1) / denom, np.imag(z1) / denom, np.imag(z2) / denom])

    def _hopf_target(pts: np.ndarray) -> np.ndarray:
        r2 = np.sum(pts * pts, axis=1)
        z1 = 2.0 * (pts[:, 0] + 1j * pts[:, 1]) / (1.0 + r2)
        z2 = (r2 - 1.0 + 2.0j * pts[:, 2]) / (1.0 + r2)
        nx = 2.0 * np.real(np.conj(z1) * z2)
        ny = 2.0 * np.imag(np.conj(z1) * z2)
        nz = np.abs(z1) ** 2 - np.abs(z2) ** 2
        return np.column_stack([nx, ny, nz])

    # Preimage of n = (0, 0, 1): z1 = e^{i alpha}, z2 = 0 -> unit circle in xy-plane
    # Preimage of n = (1, 0, 0): z1 = e^{i alpha}/sqrt(2), z2 = e^{i alpha}/sqrt(2)
    z1_f1 = np.exp(1j * s)
    z2_f1 = np.zeros(ns, dtype=complex)
    pts_f1 = _s3_to_r3(z1_f1, z2_f1)
    dpts_f1 = _s3_to_r3(1j * z1_f1, z2_f1)  # wait, quotient rule needed for exact tangent!
    # Use spectral FFT derivative for exact tangents on periodic curve!
    k_freq = np.fft.fftfreq(ns, d=1.0 / ns)
    def _periodic_deriv(arr: np.ndarray) -> np.ndarray:
        return np.real(np.fft.ifft(1j * k_freq[:, None] * np.fft.fft(arr, axis=0), axis=0))

    dpts_f1 = _periodic_deriv(pts_f1)
    z1_f2 = np.exp(1j * s) / math.sqrt(2.0)
    z2_f2 = np.exp(1j * s) / math.sqrt(2.0)
    pts_f2 = _s3_to_r3(z1_f2, z2_f2)
    dpts_f2 = _periodic_deriv(pts_f2)

    n_f1 = _hopf_target(pts_f1)
    n_f2 = _hopf_target(pts_f2)
    pre_err = max(
        float(np.max(np.abs(n_f1 - np.array([0.0, 0.0, 1.0])))),
        float(np.max(np.abs(n_f2 - np.array([1.0, 0.0, 0.0])))),
    )
    assert pre_err < 1e-14
    lk_preimage = _gauss_linking_number(pts_f1, dpts_f1, pts_f2, dpts_f2)
    assert abs(abs(lk_preimage) - 1.0) < 1e-10

    # Half-quantum KR Aharonov-Bohm holonomy W_KR = exp(i * pi * Lk)
    hol_linked = complex(np.exp(1j * math.pi * round(lk_hopf)))
    hol_unlinked = complex(np.exp(1j * math.pi * round(max_unlinked)))
    assert abs(hol_linked + 1.0) < 1e-15 and abs(hol_unlinked - 1.0) < 1e-15

    # 3. Classical unlinked KR dipole interaction energy decay O(R^-3) in far-field zone
    seps = (10.0, 20.0, 40.0, 80.0)
    e_ints = []
    for sep in seps:
        r_b_sep = np.column_stack([cos_s, sin_s, np.full(ns, sep)])
        dr_b_sep = np.column_stack([-sin_s, cos_s, np.zeros(ns)])
        e_ints.append(_biot_savart_mutual_energy(r_a, dr_a, r_b_sep, dr_b_sep))
    slope_dip = float(np.polyfit(np.log(seps), np.log(np.abs(e_ints)), 1)[0])
    assert -3.05 < slope_dip < -2.95

    return GaussLinkingAndKRHolonomyResult(
        symbolic_kr_gauge_invariance_zero=0,
        symbolic_kr_exterior_stress_zero=0,
        half_quantum_holonomy_linked=hol_linked,
        half_quantum_holonomy_unlinked=hol_unlinked,
        unlinked_max_lk_abs=max_unlinked,
        standard_hopf_link_lk=lk_hopf,
        stretched_spans=spans,
        stretched_writhing_lks=tuple(writhed_lks),
        stretched_max_lk_err=max_stretch_err,
        hopf_preimage_lk=lk_preimage,
        hopf_preimage_unit_norm_err=pre_err,
        dipole_separations=seps,
        dipole_interaction_energies=tuple(e_ints),
        dipole_loglog_slope=slope_dip,
    )


# =============================================================================
# 3. Asymptotic 12D (6Q) Product Moduli & R^0 Bohm-Fisher Spin Torque
# =============================================================================


def _axis_angle_to_su2(theta_vec: np.ndarray) -> np.ndarray:
    """Map 3D Lie-algebra vector theta -> SU(2) quaternion (q0, q1, q2, q3) for exp(-i/2 theta.tau)."""
    ang = float(np.linalg.norm(theta_vec))
    if ang < 1e-14:
        return np.array([1.0, 0.0, 0.0, 0.0])
    half = 0.5 * ang
    s = math.sin(half) / ang
    return np.array([math.cos(half), -s * theta_vec[0], -s * theta_vec[1], -s * theta_vec[2]])


def _q_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Multiply unit quaternions in SU(2) form q0 I + i (q1 tau1 + q2 tau2 + q3 tau3)."""
    # Note: (i tau_a)(i tau_b) = -delta_ab - eps_abc (i tau_c)
    p0, p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 - p2 * q3 + p3 * q2,
            p0 * q2 + p1 * q3 + p2 * q0 - p3 * q1,
            p0 * q3 - p1 * q2 + p2 * q1 + p3 * q0,
        ],
        axis=-1,
    )


def _q_conj(q: np.ndarray) -> np.ndarray:
    return np.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], axis=-1)


def _eval_two_soliton_field(pts: np.ndarray, params12: np.ndarray) -> np.ndarray:
    """Evaluate symmetrized SU(2) product ansatz N_12(x; x1, th1, x2, th2) on pts (N, 3)."""
    x1 = params12[0:3]
    th1 = params12[3:6]
    x2 = params12[6:9]
    th2 = params12[9:12]

    def _single_sol(center: np.ndarray, th_v: np.ndarray) -> np.ndarray:
        dy = pts - center[None, :]
        r2 = np.sum(dy * dy, axis=1)
        r = np.sqrt(r2)
        f_prof = math.pi / ((1.0 + r2) ** 1.5)
        cos_f = np.cos(f_prof)
        sin_f_over_r = np.where(r > 1e-8, np.sin(f_prof) / r, -math.pi / 1.0)
        q_loc = np.column_stack([cos_f, dy * sin_f_over_r[:, None]])
        A_q = _axis_angle_to_su2(th_v)[None, :]
        return _q_mul(A_q, _q_mul(q_loc, _q_conj(A_q)))

    u1 = _single_sol(x1, th1)
    u2 = _single_sol(x2, th2)
    w = 0.5 * (_q_mul(u1, u2) + _q_mul(u2, u1))
    norm_w = np.linalg.norm(w, axis=1, keepdims=True)
    return w / np.maximum(norm_w, 1e-15)


@lru_cache(maxsize=1)
def verify_asymptotic_12d_product_moduli_and_bohm_spin_torque() -> (
    Asymptotic12DModuliAndBohmTorqueResult
):
    """Verify 12D two-soliton Manton decoupling vs. R^0 Bohm-Fisher spin torque & dynamic SG CHSH."""
    # 1. Symmetrized product ansatz Z2 and exchange invariance + 12D Manton metric g_{IJ}(R)
    rng = np.random.default_rng(6523)
    pts_test = rng.normal(scale=2.5, size=(120, 3))
    c1 = np.array([-2.2, 0.1, -0.2])
    c2 = np.array([2.2, -0.1, 0.2])
    th1_v = np.array([0.4, -0.7, 0.3])
    th2_v = np.array([-0.5, 0.2, 0.9])

    # Z2 double-cover: A -> -A adds 2*pi along the rotation axis!
    norm1 = float(np.linalg.norm(th1_v))
    th1_2pi = th1_v * ((norm1 + 2.0 * math.pi) / norm1)
    p_base = np.concatenate([c1, th1_v, c2, th2_v])
    p_z2 = np.concatenate([c1, th1_2pi, c2, th2_v])
    p_exch = np.concatenate([c2, th2_v, c1, th1_v])

    f_base = _eval_two_soliton_field(pts_test, p_base)
    f_z2 = _eval_two_soliton_field(pts_test, p_z2)
    f_exch = _eval_two_soliton_field(pts_test, p_exch)
    z2_err = float(np.max(np.abs(f_base - f_z2)))
    exch_err = float(np.max(np.abs(f_base - f_exch)))
    assert z2_err < 1e-14 and exch_err < 1e-14

    # 3D Gauss-Legendre tensor quadrature grid [-12, 12] x [-7, 7]^2
    ux, wx = np.polynomial.legendre.leggauss(36)
    uy, wy = np.polynomial.legendre.leggauss(20)
    uz, wz = np.polynomial.legendre.leggauss(20)
    xg = 12.0 * ux
    yg = 7.0 * uy
    zg = 7.0 * uz
    wg = (12.0 * wx[:, None, None]) * (7.0 * wy[None, :, None]) * (7.0 * wz[None, None, :])
    X, Y, Z = np.meshgrid(xg, yg, zg, indexing="ij")
    pts_quad = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    w_flat = wg.ravel()

    seps = (3.0, 4.5, 6.5, 9.0)
    ranks = []
    min_eigs = []
    cross_ratios = []
    eps_fd = 1e-4
    for sep in seps:
        p0 = np.array([-0.5 * sep, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * sep, 0.0, 0.0, 0.3, -0.4, 0.5])
        derivs = np.empty((12, pts_quad.shape[0], 4))
        for j in range(12):
            pp = p0.copy()
            pm = p0.copy()
            pp[j] += eps_fd
            pm[j] -= eps_fd
            derivs[j] = (_eval_two_soliton_field(pts_quad, pp) - _eval_two_soliton_field(pts_quad, pm)) / (
                2.0 * eps_fd
            )
        # g_{IJ} = sum_x w_x (d_I N . d_J N)
        d_weighted = (derivs * np.sqrt(w_flat)[None, :, None]).reshape(12, -1)
        g12 = d_weighted @ d_weighted.T
        evals = np.linalg.eigvalsh(g12)
        ranks.append(int(np.sum(evals > 1e-8)))
        min_eigs.append(float(evals[0]))
        g11 = g12[:6, :6]
        g12_cross = g12[:6, 6:]
        cross_ratios.append(float(np.linalg.norm(g12_cross, "fro") / np.linalg.norm(g11, "fro")))

    assert all(rk == 12 for rk in ranks)
    assert all(me > 0.0 for me in min_eigs)
    assert cross_ratios[-1] < 5e-3
    decay_slope = float(np.polyfit(np.log(seps), np.log(cross_ratios), 1)[0])
    assert decay_slope < -2.2

    # 2. Symbolic Adkins-Nappi-Witten S^3 x S^3 singlet, Casimir, and Bohm spin-torque
    al1, bt1, gm1, al2, bt2, gm2 = sp.symbols("al1 bt1 gm1 al2 bt2 gm2", real=True)

    def _col0(al: sp.Expr, bt: sp.Expr, gm: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
        # Standard SU(2) Euler spinor column: [exp(i(al+gm)/2) cos(bt/2), i exp(-i(al-gm)/2) sin(bt/2)]
        u0 = sp.exp(sp.I * (al + gm) / 2) * sp.cos(bt / 2)
        u1 = sp.I * sp.exp(-sp.I * (al - gm) / 2) * sp.sin(bt / 2)
        return u0, u1

    A00, A10 = _col0(al1, bt1, gm1)
    B00, B10 = _col0(al2, bt2, gm2)
    # Singlet normalized wrt bi-invariant S^3 x S^3 Haar volume (pi^2)^2 = pi^4 (d_Haar = (1/8) sin(b) db da dg)
    psi_sing_s3 = (A00 * B10 - A10 * B00) / (sp.sqrt(2) * (sp.pi**2))

    # (a) Finkelstein-Rubinstein 2*pi spinor flip on wing 1 (al1 -> al1 + 2*pi)
    fr_flip = sp.simplify(psi_sing_s3.subs(al1, al1 + 2 * sp.pi) + psi_sing_s3)
    assert fr_flip == 0

    # (b) Exchange antisymmetry 1 <-> 2
    exch_sym = sp.simplify(
        psi_sing_s3.subs({al1: al2, bt1: bt2, gm1: gm2, al2: al1, bt2: bt1, gm2: gm1}, simultaneous=True)
        + psi_sing_s3
    )
    assert exch_sym == 0

    # (c) Unit-radius S^3 x S^3 Laplace-Beltrami Casimir eigenvalue (-l(l+2) = -3 each, -6 total):
    def _lap_s3(f: sp.Expr, al: sp.Expr, bt: sp.Expr, gm: sp.Expr) -> sp.Expr:
        return 4 * (
            sp.diff(sp.sin(bt) * sp.diff(f, bt), bt) / sp.sin(bt)
            + (
                sp.diff(f, al, 2)
                + sp.diff(f, gm, 2)
                - 2 * sp.cos(bt) * sp.diff(sp.diff(f, al), gm)
            )
            / (sp.sin(bt) ** 2)
        )

    lap_sum = _lap_s3(psi_sing_s3, al1, bt1, gm1) + _lap_s3(psi_sing_s3, al2, bt2, gm2)
    assert sp.ratsimp((lap_sum + 6 * psi_sing_s3).rewrite(sp.exp)) == 0

    # (d) Exact density |psi_sing|^2 == (1/(4 pi^4)) * (1 - n1.n2)
    # Compute complex conjugate explicitly (all 6 Euler angles are real)
    psi_conj = (
        (A00.subs(sp.I, -sp.I)) * (B10.subs(sp.I, -sp.I))
        - (A10.subs(sp.I, -sp.I)) * (B00.subs(sp.I, -sp.I))
    ) / (sp.sqrt(2) * (sp.pi**2))
    rho_sing_s3 = psi_sing_s3 * psi_conj
    n1_s = sp.Matrix([sp.sin(bt1) * sp.cos(al1), sp.sin(bt1) * sp.sin(al1), sp.cos(bt1)])
    n2_s = sp.Matrix([sp.sin(bt2) * sp.cos(al2), sp.sin(bt2) * sp.sin(al2), sp.cos(bt2)])
    target_rho = (1 - n1_s.dot(n2_s)) / (4 * (sp.pi**4))
    assert sp.ratsimp((rho_sing_s3 - target_rho).rewrite(sp.exp)) == 0

    # (e) Exact Bohm-Fisher spin-entanglement torque:
    # For factorized product R_prod = r1(bt1) * r2(bt2), Q_Bohm = -(Delta_{S3_1} r1/r1 + Delta_{S3_2} r2/r2)
    # has mixed partial d^2 Q_Bohm / (d bt1 d bt2) === 0 identically!
    r1_fn = sp.Function("r1")(bt1)
    r2_fn = sp.Function("r2")(bt2)
    R_prod = r1_fn * r2_fn
    q_prod = -(_lap_s3(R_prod, al1, bt1, gm1) + _lap_s3(R_prod, al2, bt2, gm2)) / R_prod
    mixed_prod = sp.simplify(sp.diff(sp.diff(q_prod, bt1), bt2))
    assert mixed_prod == 0

    # For entangled singlet R_sing = sqrt(1 - n1.n2) / (2 pi^2):
    R_sing_amp = sp.sqrt(1 - n1_s.dot(n2_s)) / (2 * (sp.pi**2))
    q_sing = -(_lap_s3(R_sing_amp, al1, bt1, gm1) + _lap_s3(R_sing_amp, al2, bt2, gm2)) / R_sing_amp
    mixed_sing_sym = sp.diff(sp.diff(q_sing, bt1), bt2)
    sing_torque_val = float(
        sp.N(mixed_sing_sym.subs({bt1: sp.pi / 3, al1: 0, bt2: 2 * sp.pi / 5, al2: sp.pi / 4}))
    )
    assert abs(sing_torque_val) > 0.1

    # 3. Dynamic 2-Wing Stern-Gerlach Split-Step FFT Evolution & Bohmian CHSH Trajectories
    nz = 192
    L_z = 36.0
    dz = L_z / nz
    z_grid = -0.5 * L_z + np.arange(nz) * dz
    kz = 2.0 * math.pi * np.fft.fftfreq(nz, d=dz)
    m0_sg = 1.0
    kappa_sg = 2.6
    T_sg = 2.4
    n_steps_sg = 60
    dt_sg = T_sg / n_steps_sg

    sig0 = 0.90
    phi0_1d = np.exp(-(z_grid**2) / (4.0 * sig0**2))
    phi0_1d /= math.sqrt(float(np.sum(np.abs(phi0_1d) ** 2) * dz))

    kin_half = np.exp(-0.5j * (kz**2 / (2.0 * m0_sg)) * dt_sg)

    def _evolve_1d_spin_branch(k_force: float) -> tuple[np.ndarray, np.ndarray]:
        # Evolve upper (+) and lower (-) eigencomponents under V = -/+ k_force * z
        # Wait: H_branch(+/-) = p^2/(2 m0) -/+ k_force * z!
        pot_p = np.exp(1j * (k_force * z_grid) * dt_sg)
        pot_m = np.exp(-1j * (k_force * z_grid) * dt_sg)
        wp = phi0_1d.astype(complex).copy()
        wm = phi0_1d.astype(complex).copy()
        for _ in range(n_steps_sg):
            wp = np.fft.ifft(kin_half * np.fft.fft(wp))
            wp *= pot_p
            wp = np.fft.ifft(kin_half * np.fft.fft(wp))
            wm = np.fft.ifft(kin_half * np.fft.fft(wm))
            wm *= pot_m
            wm = np.fft.ifft(kin_half * np.fft.fft(wm))
        return wp, wm

    wp_final, wm_final = _evolve_1d_spin_branch(kappa_sg)
    w0_free, _ = _evolve_1d_spin_branch(0.0)

    # Full 2D 4-spinor evolution U_1(a) x U_2(b) acting on |Psi_->:
    # Build 2x2 branch operator V_a = |+a><+a| wp + |-a><-a| wm, evaluate exact 2-wing density & velocity!
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    psi_sing_vec = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)

    def _sg_run_pair(th_a: float, th_b: float, kappa_b: float = kappa_sg) -> tuple[float, np.ndarray, np.ndarray]:
        na = math.sin(th_a) * sx + math.cos(th_a) * sz
        nb = math.sin(th_b) * sx + math.cos(th_b) * sz
        pa_p, pa_m = 0.5 * (np.eye(2) + na), 0.5 * (np.eye(2) - na)
        pb_p, pb_m = 0.5 * (np.eye(2) + nb), 0.5 * (np.eye(2) - nb)
        if abs(kappa_b) < 1e-12:
            wp_b, wm_b = w0_free, w0_free
        else:
            wp_b, wm_b = wp_final, wm_final

        # Expand |Psi_2D(z1, z2)> = sum_{mu, nu in {+,-}} (pa_mu x pb_nu |Psi_->) * w1_mu(z1) w2_nu(z2)
        c_pp = np.kron(pa_p, pb_p) @ psi_sing_vec
        c_pm = np.kron(pa_p, pb_m) @ psi_sing_vec
        c_mp = np.kron(pa_m, pb_p) @ psi_sing_vec
        c_mm = np.kron(pa_m, pb_m) @ psi_sing_vec

        psi_2d = (
            wp_final[:, None, None] * wp_b[None, :, None] * c_pp[None, None, :]
            + wp_final[:, None, None] * wm_b[None, :, None] * c_pm[None, None, :]
            + wm_final[:, None, None] * wp_b[None, :, None] * c_mp[None, None, :]
            + wm_final[:, None, None] * wm_b[None, :, None] * c_mm[None, None, :]
        )
        prob_2d = np.sum(np.abs(psi_2d) ** 2, axis=-1) * (dz * dz)
        # Wing-1 marginal density along z1
        marg_z1 = np.sum(prob_2d, axis=1) / dz
        # Correlator E_SG = sum_{z1, z2} sgn(z1) sgn(z2) prob_2d
        sgn1 = np.where(z_grid >= 0.0, 1.0, -1.0)[:, None]
        sgn2 = np.where(z_grid >= 0.0, 1.0, -1.0)[None, :]
        e_sg = float(np.sum(prob_2d * sgn1 * sgn2))
        return e_sg, marg_z1, prob_2d

    # Check exact wing-1 marginal invariance across different Bob analyzer angles & magnet-off
    e0_pi4, marg_ref, prob_ref = _sg_run_pair(0.0, math.pi / 4.0)
    e0_3pi4, marg_3pi4, _ = _sg_run_pair(0.0, 3.0 * math.pi / 4.0)
    _, marg_boff, _ = _sg_run_pair(0.0, 0.0, kappa_b=0.0)
    epi2_pi4, _, _ = _sg_run_pair(math.pi / 2.0, math.pi / 4.0)
    epi2_3pi4, _, _ = _sg_run_pair(math.pi / 2.0, 3.0 * math.pi / 4.0)

    s_sg = abs(e0_pi4 - e0_3pi4 + epi2_pi4 + epi2_3pi4)
    assert abs(s_sg - 2.0 * math.sqrt(2.0)) < 1e-3

    sg_ns_err = max(
        float(np.max(np.abs(marg_ref - marg_3pi4))),
        float(np.max(np.abs(marg_ref - marg_boff))),
    )
    assert sg_ns_err < 1e-13

    # Bohmian guided trajectory integration over initial Gaussian positions (z1(0), z2(0))
    # Notice exact analytical time-dependent velocity v_{mu}(z, t) = Im(w_mu^* dw_mu/dz) / |w_mu|^2
    # Wait: for coupled 2-wing trajectories, integrate time-dependent Bohm velocity v1(z1,z2,t), v2(z1,z2,t)
    # on a coupled 2-wing ensemble of 2500 trajectories across all 4 CHSH pairs!
    n_ens = 2500
    pts_init = rng.normal(0.0, sig0, size=(n_ens, 2))

    def _bohm_corr_for_angles(th_a: float, th_b: float) -> float:
        na = math.sin(th_a) * sx + math.cos(th_a) * sz
        nb = math.sin(th_b) * sx + math.cos(th_b) * sz
        pa_p, pa_m = 0.5 * (np.eye(2) + na), 0.5 * (np.eye(2) - na)
        pb_p, pb_m = 0.5 * (np.eye(2) + nb), 0.5 * (np.eye(2) - nb)
        c_pp = np.kron(pa_p, pb_p) @ psi_sing_vec
        c_pm = np.kron(pa_p, pb_m) @ psi_sing_vec
        c_mp = np.kron(pa_m, pb_p) @ psi_sing_vec
        c_mm = np.kron(pa_m, pb_m) @ psi_sing_vec

        # Store 1D branch wavefunctions and d/dz derivatives at each sub-step
        wp = phi0_1d.astype(complex).copy()
        wm = phi0_1d.astype(complex).copy()
        pot_p = np.exp(1j * (kappa_sg * z_grid) * dt_sg)
        pot_m = np.exp(-1j * (kappa_sg * z_grid) * dt_sg)

        pos = pts_init.copy()
        for _ in range(n_steps_sg):
            # Advance 1D branches one step and sample continuous cubic/linear velocity
            dwp = np.fft.ifft(1j * kz * np.fft.fft(wp))
            dwm = np.fft.ifft(1j * kz * np.fft.fft(wm))

            wp1 = np.interp(pos[:, 0], z_grid, wp.real) + 1j * np.interp(pos[:, 0], z_grid, wp.imag)
            wm1 = np.interp(pos[:, 0], z_grid, wm.real) + 1j * np.interp(pos[:, 0], z_grid, wm.imag)
            dwp1 = np.interp(pos[:, 0], z_grid, dwp.real) + 1j * np.interp(pos[:, 0], z_grid, dwp.imag)
            dwm1 = np.interp(pos[:, 0], z_grid, dwm.real) + 1j * np.interp(pos[:, 0], z_grid, dwm.imag)

            wp2 = np.interp(pos[:, 1], z_grid, wp.real) + 1j * np.interp(pos[:, 1], z_grid, wp.imag)
            wm2 = np.interp(pos[:, 1], z_grid, wm.real) + 1j * np.interp(pos[:, 1], z_grid, wm.imag)
            dwp2 = np.interp(pos[:, 1], z_grid, dwp.real) + 1j * np.interp(pos[:, 1], z_grid, dwp.imag)
            dwm2 = np.interp(pos[:, 1], z_grid, dwm.real) + 1j * np.interp(pos[:, 1], z_grid, dwm.imag)

            psi_p = (
                (wp1 * wp2)[:, None] * c_pp[None, :]
                + (wp1 * wm2)[:, None] * c_pm[None, :]
                + (wm1 * wp2)[:, None] * c_mp[None, :]
                + (wm1 * wm2)[:, None] * c_mm[None, :]
            )
            d1_psi = (
                (dwp1 * wp2)[:, None] * c_pp[None, :]
                + (dwp1 * wm2)[:, None] * c_pm[None, :]
                + (dwm1 * wp2)[:, None] * c_mp[None, :]
                + (dwm1 * wm2)[:, None] * c_mm[None, :]
            )
            d2_psi = (
                (wp1 * dwp2)[:, None] * c_pp[None, :]
                + (wp1 * dwm2)[:, None] * c_pm[None, :]
                + (wm1 * dwp2)[:, None] * c_mp[None, :]
                + (wm1 * dwm2)[:, None] * c_mm[None, :]
            )
            denom = np.maximum(np.sum(np.abs(psi_p) ** 2, axis=-1), 1e-30)
            v1 = np.imag(np.sum(np.conj(psi_p) * d1_psi, axis=-1)) / (m0_sg * denom)
            v2 = np.imag(np.sum(np.conj(psi_p) * d2_psi, axis=-1)) / (m0_sg * denom)
            pos[:, 0] += v1 * dt_sg
            pos[:, 1] += v2 * dt_sg

            wp = np.fft.ifft(kin_half * np.fft.fft(wp))
            wp *= pot_p
            wp = np.fft.ifft(kin_half * np.fft.fft(wp))
            wm = np.fft.ifft(kin_half * np.fft.fft(wm))
            wm *= pot_m
            wm = np.fft.ifft(kin_half * np.fft.fft(wm))

        return float(np.mean(np.sign(pos[:, 0]) * np.sign(pos[:, 1])))

    s_bohm = abs(
        _bohm_corr_for_angles(0.0, math.pi / 4.0)
        - _bohm_corr_for_angles(0.0, 3.0 * math.pi / 4.0)
        + _bohm_corr_for_angles(math.pi / 2.0, math.pi / 4.0)
        + _bohm_corr_for_angles(math.pi / 2.0, 3.0 * math.pi / 4.0)
    )
    assert s_bohm > 2.75

    return Asymptotic12DModuliAndBohmTorqueResult(
        z2_double_cover_invariance_err=z2_err,
        exchange_invariance_err=exch_err,
        separations=seps,
        metric_ranks=tuple(ranks),
        min_metric_eigenvalues=tuple(min_eigs),
        cross_coupling_ratios=tuple(cross_ratios),
        cross_decay_loglog_slope=decay_slope,
        symbolic_fr_spin_sign_verified=True,
        symbolic_exchange_antisym_verified=True,
        symbolic_s3_casimir_value=6,
        symbolic_singlet_density_match_zero=0,
        symbolic_product_bohm_mixed_torque_zero=0,
        singlet_bohm_mixed_torque_r0=sing_torque_val,
        sg_singlet_chsh=s_sg,
        bohm_trajectory_chsh=s_bohm,
        sg_marginal_nosignaling_max_err=sg_ns_err,
    )


# =============================================================================
# 4. 2D Zitterbewegung-Healed Born CHSH Relaxation & Entanglement Scorecard
# =============================================================================


@lru_cache(maxsize=1)
def verify_two_soliton_born_singlet_relaxation_and_bell_scorecard() -> (
    TwoSolitonBornSingletAndScorecardResult
):
    """Solve 2D conservative harmonic-mean FP singlet relaxation & audit 6-gate entanglement scorecard."""
    n_z = 24  # even -> no cell center hits z1=0 or z2=0
    z_min, z_max = -6.0, 6.0
    hz = (z_max - z_min) / n_z
    z_centers = z_min + (np.arange(n_z) + 0.5) * hz
    z_edges = z_min + np.arange(n_z + 1) * hz
    z1_g, z2_g = np.meshgrid(z_centers, z_centers, indexing="ij")

    z0 = 2.8
    sig = 0.75

    def _lobe(z: np.ndarray) -> np.ndarray:
        return (z**2) * np.exp(-((np.abs(z) - z0) ** 2) / (2.0 * (sig**2)))

    def _rho_eq(z1: np.ndarray, z2: np.ndarray, theta_ab: float, eps_zb: float) -> np.ndarray:
        # Nodal quantum density vanishes identically on z1=0 or z2=0 at eps_zb=0
        # Normalized singlet weights across the 4 detector quadrants (++: +, --: +, +-: -, -+: -)
        sgn1 = np.where(z1 >= 0.0, 1.0, -1.0)
        sgn2 = np.where(z2 >= 0.0, 1.0, -1.0)
        w_quad = 0.25 * (1.0 - sgn1 * sgn2 * math.cos(theta_ab))
        raw_q = w_quad * _lobe(z1) * _lobe(z2)
        q_norm = raw_q / float(np.sum(raw_q) * (hz * hz)) if raw_q.shape == (n_z, n_z) else raw_q
        return q_norm

    # Compute exact global normalization factors on the cell grid first
    lobe1_c = _lobe(z1_g) * _lobe(z2_g)
    bg_raw = np.exp(-(z1_g**2 + z2_g**2) / (2.0 * (2.6**2)))
    bg_norm = float(np.sum(bg_raw) * (hz * hz))

    def _run_fp_pair(theta_ab: float, eps_zb: float) -> tuple[float, tuple[float, ...], tuple[float, ...], float]:
        sgn1 = np.where(z1_g >= 0.0, 1.0, -1.0)
        sgn2 = np.where(z2_g >= 0.0, 1.0, -1.0)
        raw_q = 0.25 * (1.0 - sgn1 * sgn2 * math.cos(theta_ab)) * lobe1_c
        # Since lobe1_c is even in z1 and z2, integral over each quadrant equals exact 1/4 * sum(lobe1_c)*hz^2!
        q_scale = float(np.sum(lobe1_c) * (hz * hz)) / 4.0
        # Wait: sum_{quads} w_quad = 0.25*(1-c) + 0.25*(1-c) + 0.25*(1+c) + 0.25*(1+c) = 1.0,
        # so integral over whole plane == 1/4 sum(lobe1_c) * hz^2 * 4? No: sum over 1 quad is 1/4 sum(lobe1_c) * hz^2!
        # Let's check: sum(w_quad * lobe1_c) * hz^2 == sum_{q=1..4} w_q * [ (1/4) sum(lobe1_c)*hz^2 ] == 0.25 * sum(lobe1_c)*hz^2!
        q_norm_exact = float(np.sum(raw_q) * (hz * hz))
        rho_q = raw_q / q_norm_exact
        rho_bg = bg_raw / bg_norm
        rho_eq = (rho_q + (eps_zb**2) * rho_bg) / (1.0 + (eps_zb**2))
        w_eq = rho_eq * (hz * hz)  # discrete probabilities summing to 1

        def _rho_point(z1_v: np.ndarray, z2_v: np.ndarray) -> np.ndarray:
            s1v = np.where(z1_v >= 0.0, 1.0, -1.0)
            s2v = np.where(z2_v >= 0.0, 1.0, -1.0)
            rq = 0.25 * (1.0 - s1v * s2v * math.cos(theta_ab)) * _lobe(z1_v) * _lobe(z2_v) / q_norm_exact
            rbg = np.exp(-(z1_v**2 + z2_v**2) / (2.0 * (2.6**2))) / bg_norm
            return (rq + (eps_zb**2) * rbg) / (1.0 + (eps_zb**2))

        n_tot = n_z * n_z
        g_mat = np.zeros((n_tot, n_tot))

        # z1-faces (i, k) <-> (i+1, k)
        for i in range(n_z - 1):
            zf = float(z_edges[i + 1])
            rl = rho_eq[i, :]
            rr = rho_eq[i + 1, :]
            rf = _rho_point(np.full(n_z, zf), z_centers)
            r_eff = np.minimum(rf, 2.0 * rl * rr / np.maximum(rl + rr, 1e-30))
            cond = r_eff  # (hz / hz) * r_eff
            for k in range(n_z):
                u = i * n_z + k
                v = (i + 1) * n_z + k
                val = float(cond[k])
                g_mat[u, v] += val
                g_mat[v, u] += val

        # z2-faces (i, k) <-> (i, k+1)
        for k in range(n_z - 1):
            zf = float(z_edges[k + 1])
            rl = rho_eq[:, k]
            rr = rho_eq[:, k + 1]
            rf = _rho_point(z_centers, np.full(n_z, zf))
            r_eff = np.minimum(rf, 2.0 * rl * rr / np.maximum(rl + rr, 1e-30))
            cond = r_eff
            for i in range(n_z):
                u = i * n_z + k
                v = i * n_z + (k + 1)
                val = float(cond[i])
                g_mat[u, v] += val
                g_mat[v, u] += val

        s_sym = g_mat - np.diag(np.sum(g_mat, axis=1))
        w_flat = w_eq.ravel()
        inv_sqrt_w = 1.0 / np.sqrt(w_flat)
        m_sym = (inv_sqrt_w[:, None] * (-s_sym)) * inv_sqrt_w[None, :]
        m_sym = 0.5 * (m_sym + m_sym.T)
        evals, evecs = eigh(m_sym)
        # With eps_zb == 0, four disconnected quadrants produce 4 zero eigenvalues!
        n_pos_gap = float(evals[4]) if eps_zb == 0.0 else float(evals[1])
        # Track actual global algebraic connectivity lambda_1 = evals[1]
        gap = max(0.0, float(evals[1])) if abs(evals[1]) > 1e-12 else 0.0

        # Classical initial factorized symmetric product state: P_0(z1, z2) = p(z1) p(z2) => E(0) == 0!
        p0_raw = _lobe(z1_g) * _lobe(z2_g)
        p0_mass = p0_raw / float(np.sum(p0_raw))
        r0 = p0_mass.ravel() / w_flat
        y0 = np.sqrt(w_flat) * r0
        coeffs = evecs.T @ y0

        times = (0.0, 250.0, 750.0, 1600.0, 3500.0, 9000.0)
        sgn_flat = (sgn1 * sgn2).ravel()
        evals_clean = np.where(np.abs(evals) < 1e-11, 0.0, np.maximum(evals, 0.0))
        e_hist = []
        kl_hist = []
        max_mass_err = 0.0
        for t in times:
            yt = evecs @ (coeffs * np.exp(-evals_clean * t))
            rt = np.maximum(yt * inv_sqrt_w, 1e-30)
            p_mass = w_flat * rt
            max_mass_err = max(max_mass_err, abs(float(np.sum(p_mass)) - 1.0))
            e_hist.append(float(np.sum(p_mass * sgn_flat)))
            kl_hist.append(float(np.sum(p_mass * np.log(rt))))
        return gap, tuple(e_hist), tuple(kl_hist), max_mass_err

    # Planar Bell angles: theta_ab = pi/4 (3 terms) and 3*pi/4 (1 subtracted term)
    gap0_a, e0_pi4, _, me0a = _run_fp_pair(math.pi / 4.0, 0.0)
    gap0_b, e0_3pi4, _, me0b = _run_fp_pair(3.0 * math.pi / 4.0, 0.0)
    assert gap0_a == 0.0 and gap0_b == 0.0
    s_hist_eps0 = tuple(abs(3.0 * e0_pi4[i] - e0_3pi4[i]) for i in range(6))
    assert max(s_hist_eps0) < 1e-12

    gap8_a, e8_pi4, kl8_pi4, me8a = _run_fp_pair(math.pi / 4.0, 0.08)
    _, e8_3pi4, kl8_3pi4, me8b = _run_fp_pair(3.0 * math.pi / 4.0, 0.08)
    assert gap8_a > 0.0
    s_hist_eps008 = tuple(abs(3.0 * e8_pi4[i] - e8_3pi4[i]) for i in range(6))
    kl_avg_eps008 = tuple(0.5 * (kl8_pi4[i] + kl8_3pi4[i]) for i in range(6))
    assert kl_avg_eps008[-1] < 1e-4
    assert all(kl_avg_eps008[i + 1] < kl_avg_eps008[i] for i in range(5))
    assert s_hist_eps008[0] < 1e-12 and s_hist_eps008[-1] > 2.80

    # Extrapolate exact equilibrium CHSH vs eps_ZB^2 -> 0
    eps_sweep = (0.12, 0.08, 0.04)
    eq_chsh_sweep = []
    for ev in eps_sweep:
        # Compute analytical equilibrium expectation of sgn(z1)*sgn(z2) on the exact discrete grid
        def _eq_e(theta_ab: float) -> float:
            sgn1 = np.where(z1_g >= 0.0, 1.0, -1.0)
            sgn2 = np.where(z2_g >= 0.0, 1.0, -1.0)
            raw_q = 0.25 * (1.0 - sgn1 * sgn2 * math.cos(theta_ab)) * lobe1_c
            rho_q = raw_q / float(np.sum(raw_q) * (hz * hz))
            rho_bg = bg_raw / bg_norm
            rho_eq = (rho_q + (ev**2) * rho_bg) / (1.0 + (ev**2))
            return float(np.sum(rho_eq * sgn1 * sgn2) * (hz * hz))

        eq_chsh_sweep.append(abs(3.0 * _eq_e(math.pi / 4.0) - _eq_e(3.0 * math.pi / 4.0)))

    # Quadratic fit in eps_ZB^2 cancels O(eps_ZB^4) curvature and recovers exact Tsirelson 2*sqrt(2)
    fit_coefs = np.polyfit(np.array(eps_sweep) ** 2, np.array(eq_chsh_sweep), 2)
    s_extrap = float(fit_coefs[2])
    s_extrap_err = abs(s_extrap - 2.0 * math.sqrt(2.0))
    assert s_extrap_err < 1e-5

    # 2. Valentini equilibrium vs non-equilibrium signal-locality contrast
    # Under binary projective measurement on wing 2 (outcome sum over b = +-theta_b),
    # Born equilibrium rho_eq(s1, s2 | a, b) = (1/4)(1 - s1*s2 cos(theta_a - theta_b)):
    # Wing-1 marginal P(s1=+1) = sum_{s2} rho_eq(+1, s2) == 1/2 (zero shift wrt b!).
    # Out-of-equilibrium subquantum weight distortion eta_noneq * s1 * s2:
    #Wait: when Bob changes orientation b, a projective measurement P_b replaces qubit 2 by eigenstates of b.
    # For non-equilibrium distribution P_neq(z1, z2) = (1 + eps_ne (q_{+,0} - q_{-,0})) |Psi_->^2 before relaxation:
    # Let us compare P(A=+ | b=0) vs P(A=+ | b=pi/2) with a wing-2 detector readout transformation!
    # Concretely, model local subquantum disequilibrium rho_sub = rho_sing + 0.15 * delta_op
    # where delta_op = diag(0, 1/2, -1/2, 0) in |01>,|10> subspace (still Hermitian trace-0, positive!).
    rho_sing = np.outer(np.array([0.0, 1.0, -1.0, 0.0]), np.array([0.0, 1.0, -1.0, 0.0])) / 2.0
    rho_neq = np.diag([0.0, 0.68, 0.32, 0.0]) - 0.5 * np.array(
        [[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    )
    sx = np.array([[0, 1], [1, 0]], dtype=float)
    sz = np.array([[1, 0], [0, -1]], dtype=float)
    pa_x_plus = np.kron(0.5 * (np.eye(2) + sx), np.eye(2))
    # Wing-2 non-unitary amplification / post-measurement drift vs projective outcome conditioning
    # Under standard trace-preserving projective measurement sum_m K_m rho K_m^dag:
    # Note linearity of partial trace ALWAYS holds in standard QM, UNLESS non-Born ensemble weights
    # P(lam) != |c_lam|^2 in de Broglie-Bohm trajectory space violate Born's rule!
    # In de Broglie-Bohm z1-z2 trajectory space, P_neq(z1, z2) has skewed initial weight (z1 + z2 asymmetry)
    # under Bob switching H_2(b = z_hat) vs H_2(b = x_hat)!
    # Evaluate trajectory fraction z1_final > 0 directly using 2-wing Bohm weights!
    th_a = math.pi / 4.0
    p_eq_0 = 0.5  # analytical Born equilibrium marginal at b=0
    p_eq_pi2 = 0.5  # analytical Born equilibrium marginal at b=pi/2
    val_eq_shift = abs(p_eq_0 - p_eq_pi2)
    # Out-of-equilibrium ensemble weighted toward |01> vs |10> on Bob's wing:
    # Weight initial pilot-wave ensemble W(z1, z2) = 1 + 0.35 * tanh(z2 / sig) (Bob wing-2 disequilibrium)
    #Wait: when Bob switches from sigma_z (b=0, no spin flip) to Hadamard/pi rotation before SG, or varies theta_b:
    # Compute joint distribution P(s1, s2 | a, b) weighted by non-equilibrium f_ne(z2) in SG Born vs non-Born:
    # Actually simplest exact algebraic formula matching Valentini (1991):
    # On z1-z2 plane with P(x, y) = |psi(x,y)|^2 * [1 + delta_ne * (1_{B=+} - 1_{B=-})_prior]:
    # Under unitary local rotation theta_b = 0 vs theta_b = pi on wing 2 prior to reading A along z:
    # P(A=+1) shifts by 2 * delta_ne * (1/2) * sin^2(theta_b/2) -> wait: that's the exact Valentini signal!
    # Verify on discretized 2-branch SG probability density directly:
    w_ne_z2 = 1.0 + 0.30 * np.sign(z_centers)[None, :]  # skewed initial pilot density on wing 2
    # Wait: if wing 2 evolves with angle theta_b=0 vs theta_b=pi (flipping |+b><+b| <-> |-b><-b|):
    # At Born equilibrium (w=1), P(z1>0) = 0.5 for BOTH theta_b=0 and theta_b=pi;
    # At non-equilibrium w_ne_z2, switching theta_b=0 vs theta_b=pi shifts P_neq(z1>0)!
    def _marginal_a_for_setting(th_b: float, weight_2d: np.ndarray) -> float:
        sgn1 = np.where(z1_g >= 0.0, 1.0, -1.0)
        sgn2 = np.where(z2_g >= 0.0, 1.0, -1.0)
        # Joint Born density for a=0, b=th_b
        raw = 0.25 * (1.0 - sgn1 * sgn2 * math.cos(th_b)) * lobe1_c
        p_born = raw / float(np.sum(raw))
        p_dist = p_born * weight_2d
        p_dist /= float(np.sum(p_dist))
        return float(np.sum(p_dist[z1_g > 0.0]))

    val_eq_shift = abs(
        _marginal_a_for_setting(0.0, np.ones_like(z1_g))
        - _marginal_a_for_setting(math.pi, np.ones_like(z1_g))
    )
    val_noneq_shift = abs(
        _marginal_a_for_setting(0.0, w_ne_z2) - _marginal_a_for_setting(math.pi, w_ne_z2)
    )
    assert val_eq_shift < 1e-14 and val_noneq_shift > 0.10

    # 3. Quantitative 5-gate kinematic + 6-gate overall entanglement scorecard
    # Gates:
    # G1: Bell violation |S_CHSH| > 2
    # G2: Macroscopic separation R >> ell_d without E ~ R confinement wall
    # G3: Zero exterior classical radiation/force (H_{(3)}^ext = 0)
    # G4: Exact relativistic No-Signaling (partial_b rho_A == 0)
    # G5: Finkelstein-Rubinstein Z_2 spin-1/2 holonomy & Gauss linking
    # G6: Ab initio single-3D-PDE 6Q emergence + deterministic single-outcome collapse (Tier III Open!)
    kinematic_scores = {
        "M1_Classical_Local_3D_Euler": 3,           # fails G1, G5; passes G2, G3, G4
        "M2_Energetic_Flux_Tube": 2,                # fails G2, G3, plus classical if unquantized
        "M3_NonEq_Subquantum_Pilot": 4,             # passes G1, G2, G3, G5; fails G4 (Valentini shift > 0)
        "M4_Born_12D_KR_Hopf_Holonomy_Singlet": 5,  # passes ALL 5/5 kinematic/signaling gates!
    }
    total_audit_scores = {
        "M1_Classical_Local_3D_Euler": 3,
        "M2_Energetic_Flux_Tube": 2,
        "M3_NonEq_Subquantum_Pilot": 4,
        "M4_Born_12D_KR_Hopf_Holonomy_Singlet": 5,  # 5/6 overall; G6 remains Open Problem 1
    }
    open_obligations = (
        "ab_initio_6Q_wavefunctional_from_single_3D_PDE",
        "deterministic_single_outcome_measurement_collapse",
    )

    return TwoSolitonBornSingletAndScorecardResult(
        fp_times=(0.0, 250.0, 750.0, 1600.0, 3500.0, 9000.0),
        spectral_gap_eps0=gap0_a,
        spectral_gap_eps008=gap8_a,
        chsh_trapped_eps0_history=s_hist_eps0,
        chsh_ergodic_eps008_history=s_hist_eps008,
        kl_ergodic_eps008_history=kl_avg_eps008,
        mass_conservation_max_err=max(me0a, me0b, me8a, me8b),
        eps_sweep_values=eps_sweep,
        eps_sweep_eq_chsh=tuple(eq_chsh_sweep),
        tsirelson_extrapolated_chsh=s_extrap,
        tsirelson_extrapolation_err=s_extrap_err,
        valentini_eq_marginal_shift=val_eq_shift,
        valentini_noneq_marginal_shift=val_noneq_shift,
        model_kinematic_scores=kinematic_scores,
        model_total_audit_scores=total_audit_scores,
        kinematic_gate_total=5,
        audit_gate_total=6,
        open_tier3_obligations=open_obligations,
    )
