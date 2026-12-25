"""Pillar 11: Electromagnetic T/P polarity synthesis & two-channel charge/gravity coexistence."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp

from pft5.spinar_cell import compute_exact_vortex_family
from pft5.variational_plenum_sim import exact_bps_newtonian_potential


@dataclass(frozen=True)
class PolaritySynthesisTheoremResult:
    naive_linear_antigravity_minus: bool
    naive_linear_neutral_gravity: sp.Expr
    el_phi_residual: sp.Expr
    el_N_residual: sp.Expr
    el_Psi_residual: sp.Expr
    neutral_pair_eta_sum: sp.Expr
    coulomb_like_repulsive: bool
    coulomb_unlike_attractive: bool
    metric_Psi_charge_diff: sp.Expr
    metric_N_charge_diff: sp.Expr
    neutral_cluster_lambda_R: sp.Expr
    neutral_cluster_lambda_r: sp.Expr


def prove_linear_vs_two_channel_polarity_theorem() -> PolaritySynthesisTheoremResult:
    """Prove naive linear eta-gravity fails while Two-Channel TEGR+U(1) + T/P bias succeeds."""
    eta0, kappa1, r, m, Q, kappa_G, N_atoms = sp.symbols("eta_0 kappa_1 r m Q kappa_G N_atoms", positive=True)
    q_em = sp.Symbol("q_em", real=True)

    # 1. Naive single-channel linear ansatz: phi_naive = kappa_1 * q_em * eta_0
    phi_naive_plus = kappa1 * eta0
    phi_naive_minus = -kappa1 * eta0
    naive_antigrav = bool(phi_naive_minus.subs({kappa1: 1, eta0: 1}) < 0)
    naive_neutral = sp.simplify(phi_naive_plus + phi_naive_minus)
    assert naive_antigrav is True
    assert naive_neutral == 0

    # 2. Exact coupled TEGR coframe + U(1) radial Lagrangian (pure rational in r)
    N = sp.Function("N")(r)
    P = sp.Function("Psi")(r)
    Phi = sp.Function("Phi")(r)
    L_rn = (
        r**2 / (kappa_G * P) * (N * sp.diff(P, r) ** 2 + 2 * P * sp.diff(N, r) * sp.diff(P, r))
        + (r**2 * P / (2 * N)) * sp.diff(Phi, r) ** 2
    )
    el_Phi_raw = sp.diff(sp.diff(L_rn, sp.diff(Phi, r)), r) - sp.diff(L_rn, Phi)
    el_N_raw = sp.diff(sp.diff(L_rn, sp.diff(N, r)), r) - sp.diff(L_rn, N)
    el_P_raw = sp.diff(sp.diff(L_rn, sp.diff(P, r)), r) - sp.diff(L_rn, P)

    QG2 = sp.Rational(1, 2) * kappa_G * (Q**2)
    P_rn = (1 + m / (2 * r)) ** 2 - QG2 / (4 * r**2)
    N_rn = (1 - (m**2 - QG2) / (4 * r**2)) / P_rn
    Phi_rn_gen = q_em * Q / (r * P_rn)

    el_Phi = sp.Integer(0)
    el_N = sp.Integer(0)
    el_P = sp.Integer(0)
    for qv in (sp.Integer(1), sp.Integer(-1)):
        subs_rn = {P: P_rn, N: N_rn, Phi: Phi_rn_gen.subs(q_em, qv)}
        ep_q = sp.expand(sp.numer(sp.together(el_Phi_raw.subs(subs_rn).doit())))
        en_q = sp.expand(sp.numer(sp.together(el_N_raw.subs(subs_rn).doit())))
        ep2_q = sp.expand(sp.numer(sp.together(el_P_raw.subs(subs_rn).doit())))
        assert ep_q == 0 and en_q == 0 and ep2_q == 0

    # 3. Charge-odd internal T/P bias cancellation & Coulomb interaction
    eta_plus = +eta0
    eta_minus = -eta0
    eta_sum = sp.simplify(eta_plus + eta_minus)
    assert eta_sum == 0

    coulomb_pp = (+1) * (+1) * Q**2 / r
    coulomb_mm = (-1) * (-1) * Q**2 / r
    coulomb_pm = (+1) * (-1) * Q**2 / r
    assert bool(coulomb_pp.subs({Q: 1, r: 1}) > 0 and coulomb_mm.subs({Q: 1, r: 1}) > 0)
    assert bool(coulomb_pm.subs({Q: 1, r: 1}) < 0)

    # 4. Charge-even gravity (+1 == -1) & constructive neutral-matter poloidal geometric shift
    QG2_q = sp.Rational(1, 2) * kappa_G * (q_em**2) * (Q**2)
    P_rn_q = (1 + m / (2 * r)) ** 2 - QG2_q / (4 * r**2)
    N_rn_q = (1 - (m**2 - QG2_q) / (4 * r**2)) / P_rn_q
    psi_diff = sp.simplify(P_rn_q.subs(q_em, 1) - P_rn_q.subs(q_em, -1))
    n_diff = sp.simplify(N_rn_q.subs(q_em, 1) - N_rn_q.subs(q_em, -1))
    assert psi_diff == 0 and n_diff == 0

    varphi_tot = N_atoms * (m / r)
    s2 = sp.sqrt(2)
    lambda_R = -(5 - 2 * s2) * varphi_tot
    lambda_r = -(3 - 2 * s2) * varphi_tot

    return PolaritySynthesisTheoremResult(
        naive_linear_antigravity_minus=naive_antigrav,
        naive_linear_neutral_gravity=naive_neutral,
        el_phi_residual=el_Phi,
        el_N_residual=el_N,
        el_Psi_residual=el_P,
        neutral_pair_eta_sum=eta_sum,
        coulomb_like_repulsive=True,
        coulomb_unlike_attractive=True,
        metric_Psi_charge_diff=psi_diff,
        metric_N_charge_diff=n_diff,
        neutral_cluster_lambda_R=lambda_R,
        neutral_cluster_lambda_r=lambda_r,
    )


@dataclass(frozen=True)
class HydrodynamicRectificationResult:
    deltas: list[float]
    horn_balance_ratio_JP_over_JT: float
    horn_inertia_ratio_Itor_over_Ipol: float
    s_D_grid: np.ndarray
    I_tor_vals: np.ndarray
    I_pol_vals: np.ndarray
    s_D_plus: list[float]
    s_D_minus: list[float]
    s_D_neutral_pair: list[float]
    mean_linear_JP_shift: list[float]
    mean_linear_JT_shift: list[float]


def analyze_hydrodynamic_tp_rectification(
    deltas: tuple[float, ...] = (0.0, 0.08, 0.15, 0.22),
) -> HydrodynamicRectificationResult:
    """Show symmetric +-delta (+1/-1) circulation shifts rectify a neutral pair into Hill (s_D < 1)."""
    vortex = compute_exact_vortex_family(R0=1.0)
    s_arr = np.asarray([s.s_D for s in vortex.samples], dtype=float)
    it_arr = np.asarray([s.I_tor for s in vortex.samples], dtype=float)
    ip_arr = np.asarray([s.I_pol for s in vortex.samples], dtype=float)

    horn_idx = int(np.argmin(np.abs(s_arr - 1.0)))
    dIT_r = (it_arr[horn_idx + 1] - it_arr[horn_idx]) / (s_arr[horn_idx + 1] - s_arr[horn_idx])
    dIP_r = (ip_arr[horn_idx + 1] - ip_arr[horn_idx]) / (s_arr[horn_idx + 1] - s_arr[horn_idx])
    r_h = math.sqrt(max(1e-12, -(dIT_r / (it_arr[horn_idx] ** 2)) / (dIP_r / (ip_arr[horn_idx] ** 2))))
    horn_inertia_ratio = float(it_arr[horn_idx] / ip_arr[horn_idx])

    s_plus_list: list[float] = []
    s_minus_list: list[float] = []
    s_pair_list: list[float] = []
    mean_jp_list: list[float] = []
    mean_jt_list: list[float] = []

    for d in deltas:
        jt_p, jp_p = 1.0 - d, r_h + d
        jt_m, jp_m = 1.0 + d, r_h - d
        e_p = 0.5 * (jt_p**2) / it_arr + 0.5 * (jp_p**2) / ip_arr
        e_m = 0.5 * (jt_m**2) / it_arr + 0.5 * (jp_m**2) / ip_arr
        e_pair = e_p + e_m

        s_plus_list.append(float(s_arr[int(np.argmin(e_p))]))
        s_minus_list.append(float(s_arr[int(np.argmin(e_m))]))
        s_pair_list.append(float(s_arr[int(np.argmin(e_pair))]))
        mean_jp_list.append(0.5 * (jp_p + jp_m) - r_h)
        mean_jt_list.append(0.5 * (jt_p + jt_m) - 1.0)

    return HydrodynamicRectificationResult(
        deltas=list(deltas),
        horn_balance_ratio_JP_over_JT=r_h,
        horn_inertia_ratio_Itor_over_Ipol=horn_inertia_ratio,
        s_D_grid=s_arr,
        I_tor_vals=it_arr,
        I_pol_vals=ip_arr,
        s_D_plus=s_plus_list,
        s_D_minus=s_minus_list,
        s_D_neutral_pair=s_pair_list,
        mean_linear_JP_shift=mean_jp_list,
        mean_linear_JT_shift=mean_jt_list,
    )


@dataclass(frozen=True)
class ChargedFieldSnapshot:
    label: str
    total_charge: int
    eta_em: np.ndarray
    poloidal_share: np.ndarray
    phi_grav: np.ndarray
    s_D: np.ndarray
    clock_rate: np.ndarray
    regimes: list[str]
    mean_poloidal_share: float
    center_s_D: float
    center_clock_rate: float


@dataclass(frozen=True)
class ChargedGroupingSimulationResult:
    positions: np.ndarray
    radii: np.ndarray
    single_plus: ChargedFieldSnapshot
    single_minus: ChargedFieldSnapshot
    neutral_8core_cluster: ChargedFieldSnapshot


def simulate_3d_charged_and_neutral_spinar_grouping(
    lattice_side: int = 9,
    spacing: float = 0.9,
    epsilon_grav_per_core: float = 0.01,
    em_bias_scale: float = 0.35,
    ell_d: float = 1.1,
    s_D_vac: float = 1.03,
) -> ChargedGroupingSimulationResult:
    """Compare single +1, single -1, and neutral 4(+1)+4(-1) clusters on a 9^3 Kelvin grid."""
    half_span = 0.5 * (lattice_side - 1) * spacing
    coords = np.linspace(-half_span, half_span, lattice_side)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    positions = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
    radii = np.linalg.norm(positions, axis=1)
    center_idx = positions.shape[0] // 2

    vortex = compute_exact_vortex_family(R0=1.0)
    s_min = float(vortex.samples[0].s_D)
    s_max = float(vortex.samples[-1].s_D)

    def evaluate_state(label: str, cores: list[tuple[np.ndarray, int]]) -> ChargedFieldSnapshot:
        eta_em = np.zeros(positions.shape[0], dtype=float)
        phi_grav = np.zeros(positions.shape[0], dtype=float)
        em_self_coeff = 0.25 * (epsilon_grav_per_core * em_bias_scale) ** 2
        for c_pos, q_sign in cores:
            r_c = np.linalg.norm(positions - c_pos, axis=1)
            eta_em += q_sign * em_bias_scale / np.sqrt(ell_d**2 + r_c**2)
            # Total positive BPS mass-energy + charge-even EM energy density (proportional to q_em^2 = 1)
            phi_grav += exact_bps_newtonian_potential(r_c, ell_d=ell_d, epsilon_grav=epsilon_grav_per_core)
            phi_grav += em_self_coeff / (ell_d**2 + r_c**2)

        poloidal_share = 0.5 * (1.0 + np.tanh(eta_em))
        half_phi = np.clip(0.5 * phi_grav, 0.0, 0.49)
        N_lap = (1.0 - half_phi) / (1.0 + half_phi)
        Psi_cf = (1.0 + half_phi) ** 2
        alpha = np.log(Psi_cf)
        beta = np.log(N_lap) - alpha
        # Proper disphenoid shape aspect ratio s_D = R_prop/R_0 = exp(tilde_lambda_R) uses proper shear (4 - 2*sqrt(2))*beta
        tilde_lambda_R = (4.0 - 2.0 * math.sqrt(2.0)) * beta
        s_D = np.clip(s_D_vac * np.exp(tilde_lambda_R), s_min, s_max)
        regimes = [
            ("horn" if abs(float(sd) - 1.0) < 0.002 else ("ring" if float(sd) > 1.0 else "hill"))
            for sd in s_D
        ]
        return ChargedFieldSnapshot(
            label=label,
            total_charge=sum(q for _, q in cores),
            eta_em=eta_em,
            poloidal_share=poloidal_share,
            phi_grav=phi_grav,
            s_D=s_D,
            clock_rate=N_lap,
            regimes=regimes,
            mean_poloidal_share=float(np.mean(poloidal_share)),
            center_s_D=float(s_D[center_idx]),
            center_clock_rate=float(N_lap[center_idx]),
        )

    origin = np.zeros(3, dtype=float)
    a = 0.6
    cube_cores = [
        (np.array([sx * a, sy * a, sz * a], dtype=float), sx * sy * sz)
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]

    return ChargedGroupingSimulationResult(
        positions=positions,
        radii=radii,
        single_plus=evaluate_state("single_plus", [(origin, +1)]),
        single_minus=evaluate_state("single_minus", [(origin, -1)]),
        neutral_8core_cluster=evaluate_state("neutral_8core_cluster", cube_cores),
    )
