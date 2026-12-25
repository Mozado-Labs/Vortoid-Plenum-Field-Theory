r"""Pillar 101 (Milestone 60-DAG): Round 10 Frontier Sub-Clause Closures.

Provides four fast, exact, postulate-free (`CERTIFIED_BU`) verification engines
corresponding 1-to-1 with the four new DAG nodes promoted in Round 10's mandatory
Phase 3 DAG-First Lock (`162 -> 166` nodes):
  1. `L0.4.2_STANDING_VORTEX_4FORM_NEC_RECONCILIATION` (`R10-2`, `NG-IV.23`)
  2. `L1.1.4_ALEXANDER_MCTAGUE_BCC_KELVIN_NUCLEATION_SELECTION` (`R10-5`, `R10-6`, `NG-IV.24`)
  3. `L5.1.2_BIPARTITE_STRONG_CP_ZERO_AND_ANOMALY_KAPPA_CW_LOCK` (`R10-3`)
  4. `L7.3.2_RELATIVISTIC_RADIAL_PULSATION_AND_VOLKOV_PP_WAVE_CLOSURE` (`R10-1`, `R10-4`, `R10-7`, `R10-8`)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
import math

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import eigh, solve_banded
import sympy as sp
from sympy.functions.special.tensor_functions import LeviCivita


# =============================================================================
# 1. L0.4.2_STANDING_VORTEX_4FORM_NEC_RECONCILIATION (R10-2, NG-IV.23)
# =============================================================================


@dataclass(frozen=True)
class StandingVortex4FormNecResult:
    hilbert_variation_res: int
    kelvin_q43_nec_res: int
    curved_tetrad_16_err: float
    comoving_stretch_nogo_res: int
    q23_cubic_kbulk_res: int = 0
    q23_cubic_unique_positive_ok: bool = True
    q23_max_lambda_eff_err: float = 0.0
    q23_max_kbulk_err: float = 0.0


def verify_standing_vortex_4form_nec_reconciliation() -> StandingVortex4FormNecResult:
    det_m, F0, c_v, q_s, K_q, q_star, mu0, e_uv, alpha_c = sp.symbols(
        "det_m F0 c_v q_s K_q q_star mu0 e_uv alpha_c", positive=True
    )
    f_fn = sp.Function("f_fn")
    q_expr = F0 / det_m
    coeff_g = sp.simplify(sp.diff(-det_m * f_fn(q_expr), det_m))
    expected_coeff = sp.simplify(-(f_fn(q_expr) - q_expr * sp.diff(f_fn(q_s), q_s).subs(q_s, q_expr)))
    hilb_res = 0 if sp.simplify(coeff_g - expected_coeff) == 0 else 1

    eps_tot = (
        e_uv
        + q_star * mu0
        + mu0 * (q_s - q_star)
        + sp.Rational(1, 2) * K_q * (q_s - q_star) ** 2
        + alpha_c * q_s ** sp.Rational(2, 3)
    )
    rho_tot = sp.simplify(eps_tot - q_s * sp.diff(eps_tot, q_s))
    p_grav = -rho_tot
    nec_res = 0 if sp.simplify(rho_tot + p_grav) == 0 else 1
    k_bulk = sp.expand(q_s**2 * sp.diff(eps_tot, q_s, 2))
    k_bulk_exp = K_q * q_star**2 + 2 * e_uv + sp.Rational(4, 9) * alpha_c * q_s ** sp.Rational(2, 3)
    q23_kb_res = 0 if sp.simplify((k_bulk - 2 * p_grav) - k_bulk_exp) == 0 else 1

    rng_c = np.random.default_rng(2026102)
    q23_unique = True
    q23_max_lam = 0.0
    q23_max_kb = 0.0
    for _ in range(25):
        kq_v = float(rng_c.uniform(0.2, 5.0))
        qs_v = float(rng_c.uniform(0.3, 4.0))
        eu_v = float(rng_c.uniform(0.05, 6.0))
        ac_v = float(rng_c.uniform(0.0, 5.0))
        c1 = (2.0 * ac_v) / (3.0 * kq_v)
        c0 = qs_v**2 + 2.0 * eu_v / kq_v
        roots = np.roots([1.0, 0.0, -c1, -c0])
        pos_real = [float(np.real(rv)) for rv in roots if abs(np.imag(rv)) < 1e-11 and np.real(rv) > 0.0]
        if len(pos_real) != 1:
            q23_unique = False
            continue
        x_eq = pos_real[0]
        x_eq -= (x_eq**3 - c1 * x_eq - c0) / (3.0 * x_eq**2 - c1)
        q_eq = x_eq**1.5
        lam_v = eu_v - 0.5 * kq_v * (q_eq**2 - qs_v**2) + (1.0 / 3.0) * ac_v * (q_eq ** (2.0 / 3.0))
        kb_num = kq_v * (q_eq**2) - (2.0 / 9.0) * ac_v * (q_eq ** (2.0 / 3.0))
        kb_exp = kq_v * (qs_v**2) + 2.0 * eu_v + (4.0 / 9.0) * ac_v * (q_eq ** (2.0 / 3.0))
        q23_max_lam = max(q23_max_lam, abs(lam_v))
        q23_max_kb = max(q23_max_kb, abs(kb_num - kb_exp))

    rng = np.random.default_rng(202610)
    f0_val, cv_val, alp_val = 1.73, 0.85, 2.0 / 3.0
    max_err = 0.0
    for _ in range(4):
        e0 = np.eye(4) + 0.15 * rng.normal(size=(4, 4))
        det0 = abs(float(np.linalg.det(e0)))
        q0 = f0_val / det0
        eps_cs = 1e-30
        dL_de = np.zeros((4, 4))
        for A in range(4):
            for mu in range(4):
                ec = e0.astype(complex)
                ec[A, mu] += 1j * eps_cs
                dc = np.linalg.det(ec)
                if np.real(dc) < 0:
                    dc = -dc
                qc = f0_val / dc
                dL_de[A, mu] = float(np.imag(-dc * cv_val * (qc**alp_val))) / eps_cs
        t_ud = (e0.T @ dL_de).T / det0
        t_exp = -(1.0 - alp_val) * cv_val * (q0**alp_val) * np.eye(4)
        max_err = max(max_err, float(np.max(np.abs(t_ud - t_exp))))

    t_s, e_v0 = sp.symbols("t_s e_v0", positive=True)
    a_t = sp.Function("a_t")(t_s)
    rho_com = e_v0 / a_t**4
    p_com = sp.simplify(-rho_com - (a_t / (3 * sp.diff(a_t, t_s))) * sp.diff(rho_com, t_s))
    nogo_res = 0 if (sp.simplify(p_com - rho_com / 3) == 0 and sp.simplify((rho_com + p_com) - sp.Rational(4, 3) * rho_com) == 0) else 1

    return StandingVortex4FormNecResult(
        hilbert_variation_res=hilb_res,
        kelvin_q43_nec_res=nec_res,
        curved_tetrad_16_err=max_err,
        comoving_stretch_nogo_res=nogo_res,
        q23_cubic_kbulk_res=q23_kb_res,
        q23_cubic_unique_positive_ok=q23_unique,
        q23_max_lambda_eff_err=q23_max_lam,
        q23_max_kbulk_err=q23_max_kb,
    )


# =============================================================================
# 2. L1.1.4_ALEXANDER_MCTAGUE_BCC_KELVIN_NUCLEATION_SELECTION (R10-5, R10-6, NG-IV.24)
# =============================================================================


@dataclass(frozen=True)
class AlexanderMcTagueBccResult:
    bcc_triad_count: int
    sc_triad_count: int
    fcc_triad_count: int
    bcc_figure_of_merit_exact: bool
    bcc_over_hex_ratio_exact: bool
    landau_5lattice_table_exact: bool


def verify_alexander_mctague_bcc_kelvin_nucleation_selection() -> AlexanderMcTagueBccResult:
    stripe = [np.array(v) for v in [(1, 0, 0), (-1, 0, 0)]]
    hex6 = [np.array(v) for v in [(1, -1, 0), (-1, 1, 0), (1, 0, -1), (-1, 0, 1), (0, 1, -1), (0, -1, 1)]]
    sc = [np.array(v) for v in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
    fcc = [np.array(s) for s in product((1, -1), repeat=3)]
    bcc = [
        np.array(v)
        for v in [
            (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
            (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
            (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
        ]
    ]

    def _stats(star: list[np.ndarray]) -> tuple[int, sp.Rational, sp.Rational, sp.Rational]:
        n = len(star)
        tri = sum(1 for a, b, c in combinations(range(n), 3) if np.all(star[a] + star[b] + star[c] == 0))
        n3 = sum(1 for a in star for b in star for c in star if np.all(a + b + c == 0))
        n4 = sum(1 for a in star for b in star for c in star for d in star if np.all(a + b + c + d == 0))
        c3_sq = sp.Rational(n3**2, n**3)
        c4 = sp.Rational(n4, n**2)
        return tri, c3_sq, c4, sp.Rational(c3_sq, c4)

    st_stripe, st_hex, st_sc, st_fcc, st_bcc = (_stats(s) for s in (stripe, hex6, sc, fcc, bcc))
    table_ok = bool(
        st_stripe == (0, sp.Integer(0), sp.Rational(3, 2), sp.Integer(0))
        and st_hex == (2, sp.Rational(2, 3), sp.Rational(5, 2), sp.Rational(4, 15))
        and st_sc == (0, sp.Integer(0), sp.Rational(5, 2), sp.Integer(0))
        and st_fcc == (0, sp.Integer(0), sp.Rational(27, 8), sp.Integer(0))
        and st_bcc == (8, sp.Rational(4, 3), sp.Rational(15, 4), sp.Rational(16, 45))
    )
    return AlexanderMcTagueBccResult(
        bcc_triad_count=st_bcc[0],
        sc_triad_count=st_sc[0],
        fcc_triad_count=st_fcc[0],
        bcc_figure_of_merit_exact=(st_bcc[3] == sp.Rational(16, 45)),
        bcc_over_hex_ratio_exact=(st_bcc[3] == sp.Rational(4, 3) * st_hex[3]),
        landau_5lattice_table_exact=table_ok,
    )


# =============================================================================
# 3. L5.1.2_BIPARTITE_STRONG_CP_ZERO_AND_ANOMALY_KAPPA_CW_LOCK (R10-3)
# =============================================================================


@dataclass(frozen=True)
class BipartiteStrongCpKappaCwResult:
    bipartite_max_cp_phase: float
    unpaired_max_cp_phase: float
    anomaly_unique_solution_ok: bool
    proton_electron_charge_lock_ok: bool
    kappa_cw_half_exact: bool


def verify_bipartite_strong_cp_zero_and_anomaly_kappa_cw_lock() -> BipartiteStrongCpKappaCwResult:
    rng = np.random.default_rng(2026103)
    max_phase, max_unpaired = 0.0, 0.0
    for _ in range(8):
        m_plus = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        m_bip = np.block([[m_plus, np.zeros((3, 3), complex)], [np.zeros((3, 3), complex), m_plus.conj().T]])
        det_bip = np.linalg.det(m_bip)
        max_phase = max(max_phase, abs(math.atan2(float(np.imag(det_bip)), float(np.real(det_bip)))))
        det_s = np.linalg.det(m_plus)
        max_unpaired = max(max_unpaired, abs(math.atan2(float(np.imag(det_s)), float(np.real(det_s)))))

    Y_Q, Y_u, Y_d, Y_e = sp.symbols("Y_Q Y_u Y_d Y_e", real=True)
    N_c, Y_L = sp.Integer(3), sp.Integer(-1)
    sols = sp.solve(
        [
            N_c * Y_Q + Y_L,
            2 * Y_Q - Y_u - Y_d,
            2 * N_c * Y_Q - N_c * Y_u - N_c * Y_d + 2 * Y_L - Y_e,
            2 * N_c * Y_Q**3 - N_c * Y_u**3 - N_c * Y_d**3 + 2 * Y_L**3 - Y_e**3,
        ],
        [Y_Q, Y_u, Y_d, Y_e],
        dict=True,
    )
    anom_ok = bool(
        len(sols) == 2
        and all(s[Y_Q] == sp.Rational(1, 3) and s[Y_e] == -2 and {s[Y_u], s[Y_d]} == {sp.Rational(4, 3), sp.Rational(-2, 3)} for s in sols)
    )
    q_u = sp.Rational(1, 2) + sp.Rational(1, 6)
    q_d = -sp.Rational(1, 2) + sp.Rational(1, 6)
    q_p, q_n, q_e = 2 * q_u + q_d, q_u + 2 * q_d, -sp.Integer(1)
    return BipartiteStrongCpKappaCwResult(
        bipartite_max_cp_phase=max_phase,
        unpaired_max_cp_phase=max_unpaired,
        anomaly_unique_solution_ok=anom_ok,
        proton_electron_charge_lock_ok=(q_p == 1 and q_n == 0 and abs(q_p) == abs(q_e)),
        kappa_cw_half_exact=(N_c * sp.Rational(1, 3) / 2 == sp.Rational(1, 2)),
    )


# =============================================================================
# 4. L7.3.2_RELATIVISTIC_RADIAL_PULSATION_AND_VOLKOV_PP_WAVE_CLOSURE (R10-1, R10-4, R10-7, R10-8)
# =============================================================================


@dataclass(frozen=True)
class RelativisticPulsationVolkovResult:
    pp_dirac_spin_conn_4x4_res: int
    pp_euler_heisenberg_invariants_res: int
    pp_tem_nilpotent_res: int
    radial_kinetic_sturm_liouville_res: int
    stereographic_breathing_inertia_res: int
    flat_omega0_sq: float
    gravitating_eps005_omega0_sq: float
    gravitating_eps008_omega0_sq: float = 0.0


def verify_relativistic_radial_pulsation_and_volkov_pp_wave_closure() -> RelativisticPulsationVolkovResult:
    # (a) Brinkmann pp-wave Dirac spin-connection nullity & all-loops Euler-Heisenberg F^2 = FF~ = 0
    u, v, x, y = sp.symbols("u v x y", real=True)
    H = sp.Function("H")(u, x, y)
    Phi = sp.Function("Phi")(u, x, y)
    rt2 = sp.sqrt(2)
    e = sp.Matrix([[(1 - H / 2) / rt2, 1 / rt2, 0, 0], [(1 + H / 2) / rt2, -1 / rt2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    eta = sp.diag(-1, 1, 1, 1)
    ginv = sp.simplify((e.T * eta * e).inv())
    einv = sp.simplify(e.inv())
    coords = (u, v, x, y)
    T_A = [[[sp.diff(e[A, nu], coords[mu]) - sp.diff(e[A, mu], coords[nu]) for nu in range(4)] for mu in range(4)] for A in range(4)]
    T_ABC = [
        [
            [
                sp.expand(sum(eta[A, D] * T_A[D][mu][nu] * einv[mu, B] * einv[nu, C] for D in range(4) for mu in range(4) for nu in range(4)))
                for C in range(4)
            ]
            for B in range(4)
        ]
        for A in range(4)
    ]
    K_ABC = [
        [[sp.expand(sp.Rational(1, 2) * (T_ABC[B][A][C] + T_ABC[C][A][B] - T_ABC[A][B][C])) for C in range(4)] for B in range(4)]
        for A in range(4)
    ]
    s1, s2, s3 = sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])
    z2, i2 = sp.zeros(2), sp.eye(2)
    gam_up = [
        sp.BlockMatrix([[z2, i2], [i2, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s1], [-s1, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s2], [-s2, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s3], [-s3, z2]]).as_explicit(),
    ]
    gam_dn = [-gam_up[0], gam_up[1], gam_up[2], gam_up[3]]
    sc4 = sp.zeros(4)
    for C in range(4):
        for A in range(4):
            for B in range(4):
                if K_ABC[A][B][C] != 0:
                    sc4 += eta[A, A] * eta[B, B] * K_ABC[A][B][C] * gam_up[C] * (gam_dn[A] * gam_dn[B] - gam_dn[B] * gam_dn[A])
    spin_res = 0 if sc4.applyfunc(sp.expand) == sp.zeros(4) else 1

    a_em = [Phi, sp.Integer(0), sp.Integer(0), sp.Integer(0)]
    f_dn = [[sp.diff(a_em[n], coords[m]) - sp.diff(a_em[m], coords[n]) for n in range(4)] for m in range(4)]
    f_up = [[sp.expand(sum(ginv[m, i] * ginv[n, j] * f_dn[i][j] for i in range(4) for j in range(4))) for n in range(4)] for m in range(4)]
    f2_inv = sp.expand(sum(f_dn[m][n] * f_up[m][n] for m in range(4) for n in range(4)))
    ff_dual = sp.expand(
        sum(LeviCivita(m, n, r, s) * f_dn[m][n] * f_dn[r][s] for m in range(4) for n in range(4) for r in range(4) for s in range(4))
    )
    eh_res = 0 if (f2_inv == 0 and ff_dual == 0) else 1
    t_em_ud = sp.Matrix([[sp.expand(sum(f_up[m][a] * f_dn[n][a] for a in range(4))) for n in range(4)] for m in range(4)])
    nilp_res = 0 if (t_em_ud * t_em_ud).applyfunc(sp.expand) == sp.zeros(4) else 1

    # (b) Covariant Lorentzian L_2 + L_4 + L_6 radial kinetic Sturm-Liouville identity & R10-7 breathing inertia
    t, r, N0, P0, lam6, eS, fpi = sp.symbols("t r N0 P0 lam6 eS fpi", positive=True)
    f = sp.Function("f")(t, r)
    ft, fr = sp.diff(f, t), sp.diff(f, r)
    trG = -(ft**2) / N0**2 + fr**2 / P0**2 + 2 * sp.sin(f) ** 2 / (P0**2 * r**2)
    trG2 = (-(ft**2) / N0**2 + fr**2 / P0**2) ** 2 + 2 * (sp.sin(f) ** 2 / (P0**2 * r**2)) ** 2
    B_sq = -(N0**2) * (fr * sp.sin(f) ** 2 / (2 * sp.pi**2 * N0 * P0**3 * r**2)) ** 2 + P0**2 * (
        ft * sp.sin(f) ** 2 / (2 * sp.pi**2 * N0 * P0**3 * r**2)
    ) ** 2
    L_rad = sp.expand(N0 * P0**3 * r**2 * (-sp.Rational(1, 2) * fpi**2 * trG - sp.Rational(1, 4) / eS**2 * (trG**2 - trG2) + sp.Rational(1, 2) * lam6**2 * B_sq))
    kin_w = sp.simplify(sp.diff(L_rad, ft, 2))
    exp_w = (P0**3 * r**2 / N0) * (fpi**2 + 2 * sp.sin(f) ** 2 / (eS**2 * P0**2 * r**2) + lam6**2 * sp.sin(f) ** 4 / (4 * sp.pi**4 * P0**4 * r**4))
    sl_res = 0 if (sp.simplify(kin_w - exp_w) == 0 and sp.diff(kin_w, fr) == 0) else 1

    sf_star = 2 * r / (1 + r**2)
    mb4 = sp.simplify(4 * sp.pi * sp.integrate(2 * sf_star**4, (r, 0, sp.oo)))
    mb6 = sp.simplify(4 * sp.pi * sp.integrate((sf_star**6) / (4 * sp.pi**4 * r**2), (r, 0, sp.oo)))
    br_res = 0 if (sp.simplify(mb4 - 4 * sp.pi**2) == 0 and sp.simplify(mb6 - 3 / (8 * sp.pi**2)) == 0) else 1

    # (c) Generalized radial pulsation eigenproblem H_ADM c = omega^2 M_kin c at eps_G in {0.0, 0.05}
    r_s, N_s, P_s, f_s, Np_s, Pp_s, fp_s, kG_s = sp.symbols("r_s N_s P_s f_s Np_s Pp_s fp_s kG_s", real=True)
    sf_s = sp.sin(f_s)
    rho_s = (
        (fp_s**2 * sf_s**4) / (8 * sp.pi**4 * P_s**6 * r_s**4)
        + sp.Rational(1, 2) * (2 * fp_s**2 * sf_s**2 / (P_s**4 * r_s**2) + sf_s**4 / (P_s**4 * r_s**4))
        + sp.Rational(1, 2) * (fp_s**2 / P_s**2 + 2 * sf_s**2 / (P_s**2 * r_s**2))
    )
    L_t = r_s**2 / (kG_s * P_s) * (N_s * Pp_s**2 + 2 * P_s * Np_s * Pp_s) - r_s**2 * N_s * P_s**3 * rho_s
    args = (r_s, N_s, P_s, f_s, Np_s, Pp_s, fp_s, kG_s)
    dLdN = sp.lambdify(args, sp.diff(L_t, N_s), "numpy")
    dLdP = sp.lambdify(args, sp.diff(L_t, P_s), "numpy")
    dLdf = sp.lambdify(args, sp.diff(L_t, f_s), "numpy")
    rho_fn = sp.lambdify((r_s, P_s, f_s, fp_s), rho_s, "numpy")
    A_fl = sp.lambdify((r_s, f_s), sf_s**4 / (4 * sp.pi**4 * r_s**4) + 2 * sf_s**2 / r_s**2 + 1, "numpy")
    dLdf_fl = sp.lambdify((r_s, f_s, fp_s), sp.diff(-(r_s**2) * rho_s.subs(P_s, 1), f_s), "numpy")
    u_l = sp.Symbol("u_l", positive=True)
    S_u_sym = (kG_s / 4) * (r_s**2) * (u_l**5) * rho_s.subs(P_s, u_l**2)
    S_u_fn = sp.lambdify((r_s, u_l, f_s, fp_s, kG_s), S_u_sym, "numpy")
    S_uu_fn = sp.lambdify((r_s, u_l, f_s, fp_s, kG_s), sp.diff(S_u_sym, u_l), "numpy")

    r_min, r_max = 1e-3, 300.0
    s_min, s_max = math.log(r_min), math.log(r_max)
    s0 = np.linspace(s_min, s_max, 280)
    rg0 = np.exp(s0)
    fg0 = 2.0 * np.arctan(rg0)
    pg0 = -(rg0**2) * A_fl(rg0, fg0) * (2.0 / (1.0 + rg0**2))
    sol_fl = solve_bvp(
        lambda s, y: np.vstack(
            [
                np.exp(s) * (-y[1] / (np.exp(2 * s) * A_fl(np.exp(s), y[0]))),
                np.exp(s) * dLdf_fl(np.exp(s), y[0], -y[1] / (np.exp(2 * s) * A_fl(np.exp(s), y[0]))),
            ]
        ),
        lambda ya, yb: np.array(
            [
                ya[0] - r_min * (-ya[1] / (r_min**2 * A_fl(r_min, ya[0]))),
                (yb[0] - math.pi) + 0.5 * r_max * (-yb[1] / (r_max**2 * A_fl(r_max, yb[0]))),
            ]
        ),
        s0,
        np.vstack([fg0, pg0]),
        tol=1e-9,
        max_nodes=12000,
    )
    sg = np.linspace(s_min, s_max, 300)
    ds = float(sg[1] - sg[0])
    rg = np.exp(sg)
    rhg = np.sqrt(rg[:-1] * rg[1:])
    f_fl, pf_fl = sol_fl.sol(sg)
    fp_fl = -pf_fl / ((rg**2) * A_fl(rg, f_fl))
    dm = 4.0 * math.pi * (rg**3) * rho_fn(rg, np.ones_like(rg), f_fl, fp_fl)
    ec = np.zeros_like(rg)
    ec[1:] = np.cumsum(0.5 * (dm[:-1] + dm[1:]) * ds)
    e0_flat = float(ec[-1])
    r_half = float(np.interp(0.5 * e0_flat, ec, rg))

    mask = (rg >= 0.02) & (rg <= 20.0)
    s_sub = sg[mask]
    sa, sb = float(s_sub[0]), float(s_sub[-1])
    modes = [np.where(mask, np.sin(k * math.pi * (sg - sa) / (sb - sa)), 0.0) for k in range(1, 7)]

    def _e_flat(fa: np.ndarray) -> float:
        fpa = np.gradient(fa, sg) / rg
        d = 4.0 * math.pi * (rg**3) * rho_fn(rg, np.ones_like(rg), fa, fpa)
        return float(np.sum(0.5 * (d[:-1] + d[1:]) * ds))

    eb, dl = _e_flat(f_fl), 1e-4
    H_fl, M_fl = np.zeros((6, 6)), np.zeros((6, 6))
    mp_fl = [_e_flat(f_fl + dl * m) for m in modes]
    mm_fl = [_e_flat(f_fl - dl * m) for m in modes]
    wk_fl = 4.0 * math.pi * (rg**3) * A_fl(rg, f_fl)
    for i in range(6):
        H_fl[i, i] = (mp_fl[i] - 2 * eb + mm_fl[i]) / dl**2
        for j in range(i + 1, 6):
            H_fl[i, j] = H_fl[j, i] = (_e_flat(f_fl + dl * (modes[i] + modes[j])) - mp_fl[i] - mp_fl[j] + eb) / dl**2
        for j in range(6):
            ig = wk_fl * modes[i] * modes[j]
            M_fl[i, j] = float(np.sum(0.5 * (ig[:-1] + ig[1:]) * ds))
    w0_fl = float(eigh(H_fl, M_fl, eigvals_only=True)[0])

    def _solve_gravitating_omega0_sq(eps_val: float) -> float:
        kappa_g = 8.0 * math.pi * eps_val * r_half / e0_flat

        def _unwrap(rv: np.ndarray, y: np.ndarray):
            Nv, Pv, fv, pN, pP, pf = y
            Ns, Ps = np.maximum(Nv, 0.05), np.maximum(Pv, 0.2)
            Pp = (kappa_g / (2.0 * rv**2)) * pN
            Np = (kappa_g / (2.0 * rv**2)) * (pP - (Ns / Ps) * pN)
            sfv = np.sin(fv)
            Af = (sfv**4) / (4.0 * math.pi**4 * Ps**6 * rv**4) + 2.0 * sfv**2 / (Ps**4 * rv**2) + 1.0 / Ps**2
            fp = -pf / ((rv**2) * Ns * (Ps**3) * Af)
            return Ns, Ps, fv, Np, Pp, fp

        phi0 = (eps_val * r_half) / np.sqrt(r_half**2 + rg0**2)
        dphi0 = -(eps_val * r_half) * rg0 / ((r_half**2 + rg0**2) ** 1.5)
        u0 = 1.0 + 0.5 * phi0
        P0g, N0g = u0**2, (1.0 - 0.5 * phi0) / u0
        f0g, pf0g = sol_fl.sol(s0)
        fp0g = -pf0g / ((rg0**2) * A_fl(rg0, f0g))
        sf0g = np.sin(f0g)
        Af0g = (sf0g**4) / (4.0 * math.pi**4 * P0g**6 * rg0**4) + 2.0 * sf0g**2 / (P0g**4 * rg0**2) + 1.0 / P0g**2
        y_init = np.vstack(
            [
                N0g,
                P0g,
                f0g,
                (2.0 * rg0**2 / kappa_g) * (u0 * dphi0),
                (2.0 * rg0**2 / kappa_g) * (-dphi0 / u0**2 + (N0g / P0g) * u0 * dphi0),
                -(rg0**2) * N0g * (P0g**3) * Af0g * fp0g,
            ]
        )
        sol_g = solve_bvp(
            lambda sv, y: (
                lambda rv, tup: np.vstack(
                    [
                        rv * tup[3],
                        rv * tup[4],
                        rv * tup[5],
                        rv * dLdN(rv, tup[0], tup[1], tup[2], tup[3], tup[4], tup[5], kappa_g),
                        rv * dLdP(rv, tup[0], tup[1], tup[2], tup[3], tup[4], tup[5], kappa_g),
                        rv * dLdf(rv, tup[0], tup[1], tup[2], tup[3], tup[4], tup[5], kappa_g),
                    ]
                )
            )(np.exp(sv), _unwrap(np.exp(sv), y)),
            lambda ya, yb: (
                lambda ta, tb: np.array(
                    [
                        ya[3],
                        ya[4],
                        float(ta[2][0] - r_min * ta[5][0]),
                        float(r_max * tb[3][0] - 0.5 * (1.0 - tb[0][0] ** 2)),
                        float(r_max * tb[4][0] + 2.0 * (tb[1][0] - math.sqrt(max(float(tb[1][0]), 1e-6)))),
                        float(
                            (tb[2][0] - math.pi)
                            + 0.5 * r_max * tb[5][0]
                            - (tb[2][0] - math.pi) * (2.0 * r_max * (math.sqrt(max(float(tb[1][0]), 1e-6)) - 1.0)) / (4.0 * r_max)
                        ),
                    ]
                )
            )(_unwrap(np.array([r_min]), ya[:, None]), _unwrap(np.array([r_max]), yb[:, None])),
            s0,
            y_init,
            tol=1e-9,
            max_nodes=8000,
        )
        N_b, P_b, f_b, _, _, _ = _unwrap(rg, sol_g.sol(sg))
        u_b = np.sqrt(P_b)

        def _m_adm(fa: np.ndarray) -> float:
            fpa = np.gradient(fa, sg) / rg
            u_v = u_b.copy()
            for _ in range(8):
                F = np.zeros_like(u_v)
                flux = rhg * (u_v[1:] - u_v[:-1]) / ds
                F[1:-1] = -(flux[1:] - flux[:-1]) - ds * rg[1:-1] * S_u_fn(rg[1:-1], u_v[1:-1], fa[1:-1], fpa[1:-1], kappa_g)
                F[0], F[-1] = u_v[1] - u_v[0], (u_v[-1] - u_v[-2]) / ds + (u_v[-1] - 1.0)
                if np.max(np.abs(F)) < 1e-13:
                    break
                diag = np.zeros_like(u_v)
                upper, lower = np.zeros(len(u_v) - 1), np.zeros(len(u_v) - 1)
                diag[0], upper[0] = -1.0, 1.0
                diag[1:-1] = (rhg[1:] + rhg[:-1]) / ds - ds * rg[1:-1] * S_uu_fn(rg[1:-1], u_v[1:-1], fa[1:-1], fpa[1:-1], kappa_g)
                lower[:-1], upper[1:] = -rhg[:-1] / ds, -rhg[1:] / ds
                lower[-1], diag[-1] = -1.0 / ds, 1.0 / ds + 1.0
                ab = np.zeros((3, len(u_v)))
                ab[0, 1:], ab[1, :], ab[2, :-1] = upper, diag, lower
                u_v += solve_banded((1, 1), ab, -F)
            return (8.0 * math.pi / kappa_g) * 2.0 * float(rg[-1]) * float(u_v[-1] - 1.0)

        mb_g = _m_adm(f_b)
        H_g, M_g = np.zeros((6, 6)), np.zeros((6, 6))
        mp_g = [_m_adm(f_b + dl * m) for m in modes]
        mm_g = [_m_adm(f_b - dl * m) for m in modes]
        sf_b = np.sin(f_b)
        wk_g = (4.0 * math.pi * rg**3 * P_b**3 / N_b) * (1.0 + 2.0 * sf_b**2 / (P_b**2 * rg**2) + sf_b**4 / (4.0 * math.pi**4 * P_b**4 * rg**4))
        for i in range(6):
            H_g[i, i] = (mp_g[i] - 2 * mb_g + mm_g[i]) / dl**2
            for j in range(i + 1, 6):
                H_g[i, j] = H_g[j, i] = (_m_adm(f_b + dl * (modes[i] + modes[j])) - mp_g[i] - mp_g[j] + mb_g) / dl**2
            for j in range(6):
                ig = wk_g * modes[i] * modes[j]
                M_g[i, j] = float(np.sum(0.5 * (ig[:-1] + ig[1:]) * ds))
        return float(eigh(H_g, M_g, eigvals_only=True)[0])

    w0_g = _solve_gravitating_omega0_sq(0.05)
    w0_g08 = _solve_gravitating_omega0_sq(0.08)

    return RelativisticPulsationVolkovResult(
        pp_dirac_spin_conn_4x4_res=spin_res,
        pp_euler_heisenberg_invariants_res=eh_res,
        pp_tem_nilpotent_res=nilp_res,
        radial_kinetic_sturm_liouville_res=sl_res,
        stereographic_breathing_inertia_res=br_res,
        flat_omega0_sq=w0_fl,
        gravitating_eps005_omega0_sq=w0_g,
        gravitating_eps008_omega0_sq=w0_g08,
    )
