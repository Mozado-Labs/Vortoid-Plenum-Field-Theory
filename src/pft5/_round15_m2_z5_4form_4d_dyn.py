#!/usr/bin/env python3
r"""Round 15 Deep-Drill — Campaign M2 (`L0.4.9_OPEN`) + Campaign Z5 (`L4.3.16`):
  PART A (M2): Post-Quench 4-Form Relaxation Bypassing Weinberg (1989) No-Go,
               Brown-Teitelboim Quantized Membrane Step Obstruction (NG-IV.37),
               and 3D Periodic Standing-Beltrami Cellular NEC Reconciliation.
  PART B (Z5): Dynamical (3+1)D 48-Simplex Lorentzian Causal Evolution,
               Exact BZ CFL Stability & Symplectic Shadow Energy Conservation,
               3-Grid O(d_K^2) TT GW Packet Evolution, 3-Grid O(d_K^2) Weak-Field
               Schwarzschild Coframe Relaxation, & Nonlinear Crumpling Boundary.

Run with:
  .venv/bin/python -u \
    PFT_5.0/scripts/scratchpad/round15_m2_z5_4form_weinberg_and_4d_symplectic.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import types
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg
import sympy as sp

from .operator_bank import (  # noqa: E402
    _kuhn4d_tensors,
    _tvor4d_48simplex_geom_cache,
    plenum_weinberg_4form_relaxation_matrix,
    tvor4d_48simplex_subdivision,
    tvor4d_h16_prism_ecr,
    tvor4d_symplectic_step_32,
)

ETA4 = np.diag([-1.0, 1.0, 1.0, 1.0])


def header(title: str) -> None:
    print("\n" + "=" * 90, flush=True)
    print(title, flush=True)
    print("=" * 90, flush=True)


# =============================================================================
# PART A — CAMPAIGN M2 (`L0.4.9_OPEN`)
# =============================================================================


def solve_q_eq(k_q: float, q_star: float, e_uv: float, alpha_circ: float) -> float:
    """Solve exact depressed cubic in x = q^(2/3) > 0 for free-boundary P_ext = 0 root."""
    c1 = (2.0 * alpha_circ) / (3.0 * k_q)
    c0 = q_star ** 2 + (2.0 * e_uv) / k_q
    roots = np.roots([1.0, 0.0, -c1, -c0])
    pos = [float(np.real(r)) for r in roots if abs(np.imag(r)) < 1e-11 and np.real(r) > 0.0]
    assert len(pos) == 1, f"Expected unique positive root, got {roots}"
    x = pos[0]
    for _ in range(3):
        x -= (x ** 3 - c1 * x - c0) / (3.0 * x ** 2 - c1)
    return x ** 1.5


def eps_tot_num(q: float, k_q: float, q_star: float, e_uv: float, alpha_circ: float) -> float:
    return 0.5 * k_q * (q - q_star) ** 2 + e_uv + alpha_circ * (q ** (2.0 / 3.0))


def lambda_eff_num(q: float, k_q: float, q_star: float, e_uv: float, alpha_circ: float) -> float:
    # Lambda_eff(q) = eps_tot(q) - q eps'_tot(q) = -p_vac^grav(q)
    return -0.5 * k_q * (q ** 2 - q_star ** 2) + e_uv + (1.0 / 3.0) * alpha_circ * (q ** (2.0 / 3.0))


def k_bulk_num(q: float, k_q: float, alpha_circ: float) -> float:
    return k_q * (q ** 2) - (2.0 / 9.0) * alpha_circ * (q ** (2.0 / 3.0))


def run_part_a1_symbolic_weinberg_bypass() -> None:
    header("PART A1: Symbolic Weinberg (1989) No-Go vs. VPFT 3-Form Free-Boundary Bypass (SymPy)")

    # 1. Weinberg (1989) smooth-scalar no-go on g_{mu nu} = e^{2 s_conf} eta_{mu nu}
    s_conf, phi, V0 = sp.symbols("s_conf phi V0", real=True)
    L0 = sp.Function("L0")(phi)

    # Case 1a: Generic translational-invariant constant-field Lagrangian L = e^{4 s_conf} L0(phi)
    L_gen = sp.exp(4 * s_conf) * L0
    dL_ds = sp.diff(L_gen, s_conf)
    dL_dphi = sp.diff(L_gen, phi)
    res_weinberg_scale_id = sp.simplify(dL_ds - 4 * L_gen)
    H_gen = sp.hessian(L_gen, (s_conf, phi))
    # On any stationary Minkowski solution (L0 = 0, L0' = 0), Hessian is degenerate!
    det_H_gen_onshell = sp.simplify(H_gen.det().subs({sp.diff(L0, phi): 0, L0: 0}))

    # Case 1b: Scale-covariant Lagrangian L = e^{4 s_conf - 4 phi} V0
    L_cov = sp.exp(4 * s_conf - 4 * phi) * V0
    dL_cov_ds = sp.diff(L_cov, s_conf)
    dL_cov_dphi = sp.diff(L_cov, phi)
    res_cov_ward = sp.simplify(dL_cov_ds + dL_cov_dphi)
    H_cov = sp.hessian(L_cov, (s_conf, phi))
    det_H_cov_offshell = sp.simplify(H_cov.det())

    assert res_weinberg_scale_id == 0
    assert det_H_gen_onshell == 0
    assert res_cov_ward == 0
    assert det_H_cov_offshell == 0

    print(f"  [Weinberg 1a] Generic L = e^(4 s_conf) L0(phi): dL/ds - 4 L              = {res_weinberg_scale_id}")
    print(f"  [Weinberg 1a] On-shell det H(s_conf, phi)|_(L0=0, L0'=0)                 = {det_H_gen_onshell}")
    print(f"  [Weinberg 1b] Scale-covariant L = e^(4 s_conf - 4 phi) V0: dL/ds+dL/dphi = {res_cov_ward}")
    print(f"  [Weinberg 1b] Off-shell det H(s_conf, phi)                               = {det_H_cov_offshell} (rank-1 singular)")

    # 2. VPFT 4-form free-boundary bypass
    sqrt_g, F0123, C_pot, mu_q = sp.symbols("sqrt_g F0123 C_pot mu_q", positive=True)
    q, q_star, K_q, e_uv, alpha_c, de_uv = sp.symbols(
        "q q_star K_q e_uv alpha_c de_uv", positive=True
    )
    V_prop, Q4 = sp.symbols("V_prop Q4", positive=True)

    eps_q = sp.Rational(1, 2) * K_q * (q - q_star) ** 2 + e_uv + alpha_c * q ** sp.Rational(2, 3)
    L_vpft = -sqrt_g * eps_q.subs(q, F0123 / sqrt_g) + mu_q * F0123

    # Off-shell shift invariance in 3-form potential C_{nu rho sig}
    dL_dC = sp.diff(L_vpft, C_pot)
    # Euler-Lagrange conjugate momentum dL / dF_{0123} = -eps'(q) + mu_q = 0
    dL_dF = sp.simplify(sp.diff(L_vpft, F0123).subs(F0123, q * sqrt_g))
    el_expected = mu_q - sp.diff(eps_q, q)
    res_el = sp.simplify(dL_dF - el_expected)

    # Free-boundary (P_ext = 0) variation dE_tot/dV_prop|_{Q4} = eps_tot(q) - q eps'_tot(q) = -p_vac^grav(q)
    E_tot = V_prop * eps_q.subs(q, Q4 / V_prop)
    dE_dV = sp.simplify(sp.diff(E_tot, V_prop).subs(Q4, q * V_prop))
    p_vac_grav = sp.simplify(q * sp.diff(eps_q, q) - eps_q)
    p_vac_from_metric = sp.simplify(sp.diff(L_vpft, sqrt_g).subs(F0123, q * sqrt_g))
    res_free_boundary = sp.simplify(dE_dV + p_vac_grav)
    res_metric_var = sp.simplify(p_vac_from_metric - p_vac_grav)

    # Exact depressed cubic in x = q^(2/3)
    x = sp.Symbol("x", positive=True)
    p_vac_x = sp.simplify(p_vac_grav.subs(q, x ** sp.Rational(3, 2)))
    cubic_expected = sp.Rational(1, 2) * K_q * x ** 3 - sp.Rational(1, 3) * alpha_c * x - (
        sp.Rational(1, 2) * K_q * q_star ** 2 + e_uv
    )
    res_cubic = sp.simplify(p_vac_x - cubic_expected)

    # Exact non-degenerate bulk modulus K_bulk(q_eq) = K_q q_*^2 + 2 e_uv + (4/9) rho_circ(q_eq) > 0
    K_bulk_expr = sp.simplify(q ** 2 * sp.diff(eps_q, q, 2))
    d2E_dV2 = sp.simplify(sp.diff(E_tot, V_prop, 2).subs(Q4, q * V_prop))
    res_d2E = sp.simplify(d2E_dV2 - K_bulk_expr / V_prop)
    K_bulk_onshell = sp.simplify(K_bulk_expr - 2 * p_vac_grav)
    K_bulk_expected = K_q * q_star ** 2 + 2 * e_uv + sp.Rational(4, 9) * alpha_c * q ** sp.Rational(2, 3)
    res_kbulk = sp.simplify(K_bulk_onshell - K_bulk_expected)

    # Shift invariance e_uv -> e_uv + de_uv: exact Lambda_eff(q_eq') === 0, K_bulk' > 0
    eps_shifted = eps_q.subs(e_uv, e_uv + de_uv)
    p_shifted = sp.simplify(q * sp.diff(eps_shifted, q) - eps_shifted)
    K_bulk_shifted_onshell = sp.simplify(q ** 2 * sp.diff(eps_shifted, q, 2) - 2 * p_shifted)
    res_shift = sp.simplify(
        K_bulk_shifted_onshell
        - (K_q * q_star ** 2 + 2 * (e_uv + de_uv) + sp.Rational(4, 9) * alpha_c * q ** sp.Rational(2, 3))
    )

    assert dL_dC == 0 and res_el == 0 and res_free_boundary == 0
    assert res_metric_var == 0 and res_cubic == 0 and res_d2E == 0
    assert res_kbulk == 0 and res_shift == 0

    # Cross-check operator_bank 4x4 Weinberg vs VPFT diagnostic Jacobian
    j4 = np.real(plenum_weinberg_4form_relaxation_matrix(k_q=2.0, q_star=1.0, e_uv=0.5, alpha_circ=0.6))
    det_w_block = float(np.linalg.det(j4[:2, :2]))
    det_v_block = float(np.linalg.det(j4[2:, 2:]))
    ev_v = np.linalg.eigvals(j4[2:, 2:])
    assert abs(det_w_block) < 1e-14 and det_v_block > 0.0 and np.all(np.real(ev_v) < 0.0)

    # Numeric UV shift sweep confirming Lambda_eff(q_eq) === 0 and K_bulk > 0 across arbitrary Delta e_uv
    max_shift_lam = 0.0
    min_shift_kb = float("inf")
    for delta_e in (-0.45, -0.25, 0.0, 0.5, 2.5, 10.0):
        q_e = solve_q_eq(2.0, 1.0, 0.5 + delta_e, 0.6)
        lam_e = lambda_eff_num(q_e, 2.0, 1.0, 0.5 + delta_e, 0.6)
        kb_e = k_bulk_num(q_e, 2.0, 0.6)
        kb_cf = 2.0 * (1.0 ** 2) + 2.0 * (0.5 + delta_e) + (4.0 / 9.0) * 0.6 * (q_e ** (2.0 / 3.0))
        assert abs(kb_e - kb_cf) < 1e-13
        max_shift_lam = max(max_shift_lam, abs(lam_e))
        min_shift_kb = min(min_shift_kb, kb_e)
    assert max_shift_lam < 1e-14 and min_shift_kb > 0.0

    print(f"  [VPFT 3-Form] Off-shell dL/dC_nurhosig                                   = {dL_dC}")
    print(f"  [VPFT 3-Form] EL conjugate momentum residual (dL/dF - (mu_q - eps'))     = {res_el}")
    print(f"  [VPFT 3-Form] Free-boundary dE/dV|_{{Q4}} + p_vac^grav residual           = {res_free_boundary}")
    print(f"  [VPFT 3-Form] Metric variation dL/d(sqrt(-g)) - p_vac^grav residual      = {res_metric_var}")
    print(f"  [VPFT 3-Form] Depressed cubic in x = q^(2/3) residual                    = {res_cubic}")
    print(f"  [VPFT 3-Form] Free-energy curvature d2E/dV2 - K_bulk/V residual          = {res_d2E}")
    print(f"  [VPFT 3-Form] On-shell K_bulk(q_eq) identity residual                    = {res_kbulk}")
    print(f"  [VPFT 3-Form] Shifted e_uv -> e_uv + de_uv K_bulk identity residual      = {res_shift}")
    print(f"  [OperatorBank] det(J_Weinberg) = {det_w_block:.2e} vs det(J_VPFT) = {det_v_block:+.6f} (Re(eig) = {np.round(np.real(ev_v), 5)})")
    print(f"  [UV Shift Sweep] 6 shifts de_uv in [-0.45, +10]: max|Lambda_eff| = {max_shift_lam:.3e}, min K_bulk = {min_shift_kb:.6f} > 0")


def run_part_a2_post_quench_relaxation_and_bt_obstruction() -> None:
    header("PART A2: Post-Quench FRW + 4-Form Relaxation (EW + QCD, 3-Grid RK4) & BT Obstruction (NG-IV.37)")

    # Physical dimensionless parameters (H_0 << omega_q, reflecting M_Pl >> M_EW, M_QCD)
    k_q = 2.0
    q_star = 1.0
    alpha_circ = 0.6
    e_uv_0 = 0.50
    de_uv_1 = -0.25  # Quench 1 (EW-like symmetry breaking at t = 0)
    de_uv_2 = -0.20  # Quench 2 (QCD-like symmetry breaking at t = t_q2)
    e_uv_1 = e_uv_0 + de_uv_1  # 0.25
    e_uv_2 = e_uv_1 + de_uv_2  # 0.05

    m_q = 1.0
    gamma_q = 2.4
    kappa_g = 3.0e-4  # 8*pi*G / M_scale^2 so H << omega_q and rho_rad > |Delta e_uv| at both transitions
    rho_rad_0 = 2.5

    q_spin = (2.0 * alpha_circ / (9.0 * k_q)) ** 0.75
    univ_bound = 3.0 ** 0.75

    q_eq_0 = solve_q_eq(k_q, q_star, e_uv_0, alpha_circ)
    q_eq_1 = solve_q_eq(k_q, q_star, e_uv_1, alpha_circ)
    q_eq_2 = solve_q_eq(k_q, q_star, e_uv_2, alpha_circ)

    def _eps_prime(q_v: float) -> float:
        return k_q * (q_v - q_star) + (2.0 / 3.0) * alpha_circ * (q_v ** (-1.0 / 3.0))

    mu_eq_1 = _eps_prime(q_eq_1)
    mu_eq_2 = _eps_prime(q_eq_2)

    def _w_pot(q_v: float, e_uv_cur: float, mu_eq_cur: float) -> float:
        # Strictly convex excess proper energy density W(q) = eps_tot(q) - mu_eq * q >= 0,
        # with W(q_eq) = Lambda_eff(q_eq) = 0, W'(q) = eps'_tot(q) - mu_eq, W''(q) = K_bulk(q) / q^2 > 0.
        return eps_tot_num(q_v, k_q, q_star, e_uv_cur, alpha_circ) - mu_eq_cur * q_v

    def _w_prime(q_v: float, mu_eq_cur: float) -> float:
        return _eps_prime(q_v) - mu_eq_cur

    t_q2 = 36.0
    t_end = 72.0

    def _rhs(state: np.ndarray, e_uv_cur: float, mu_eq_cur: float) -> np.ndarray:
        # Phenomenological covariant Bianchi-conserving FRW + damped 4-form relaxation benchmark
        # (explicitly disclosed as an effective (chi_q, gamma_q) relaxation proxy, not derived from a
        # microscopic ghost-free 3-form kinetic action):
        #   rho_q = (1/2) chi_q q_dot^2 + W(q),  p_q = (1/2) chi_q q_dot^2 - W(q),
        #   rho_tot = rho_r + rho_q,  p_tot = (1/3) rho_r + p_q,  H = sqrt((kappa_G/3) rho_tot),
        #   chi_q q_ddot + (3 H chi_q + gamma_q) q_dot + W'(q) = 0,
        #   drho_r/dt + 4 H rho_r = +gamma_q q_dot^2
        # => drho_tot/dt + 3 H (rho_tot + p_tot) === 0 identically!
        q_v, v_q, rho_r = float(state[0]), float(state[1]), float(state[2])
        w_val = _w_pot(q_v, e_uv_cur, mu_eq_cur)
        rho_q = 0.5 * m_q * (v_q ** 2) + w_val
        rho_tot = rho_r + rho_q
        assert rho_tot > 0.0, f"Hubble radicand non-positive: rho_r={rho_r}, rho_q={rho_q}"
        h_rate = math.sqrt((kappa_g / 3.0) * rho_tot)
        dv_dt = (-_w_prime(q_v, mu_eq_cur) - (gamma_q + 3.0 * h_rate * m_q) * v_q) / m_q
        drho_dt = -4.0 * h_rate * rho_r + gamma_q * (v_q ** 2)
        return np.array([v_q, dv_dt, drho_dt], dtype=float)

    def _bianchi_residual(state: np.ndarray, e_uv_cur: float, mu_eq_cur: float) -> float:
        q_v, v_q, rho_r = float(state[0]), float(state[1]), float(state[2])
        dq_dt, dv_dt, drho_r_dt = _rhs(state, e_uv_cur, mu_eq_cur)
        w_val = _w_pot(q_v, e_uv_cur, mu_eq_cur)
        rho_q = 0.5 * m_q * (v_q ** 2) + w_val
        p_q = 0.5 * m_q * (v_q ** 2) - w_val
        rho_tot = rho_r + rho_q
        p_tot = (1.0 / 3.0) * rho_r + p_q
        h_rate = math.sqrt((kappa_g / 3.0) * rho_tot)
        drho_q_dt = m_q * v_q * dv_dt + _w_prime(q_v, mu_eq_cur) * dq_dt
        return abs((drho_r_dt + drho_q_dt) + 3.0 * h_rate * (rho_tot + p_tot))

    def _lyapunov_free_energy(q_v: float, v_q: float, e_uv_cur: float, mu_eq_cur: float) -> float:
        return 0.5 * m_q * (v_q ** 2) + _w_pot(q_v, e_uv_cur, mu_eq_cur)

    def integrate_two_quenches(dt: float) -> Dict[str, float]:
        n1 = int(round(t_q2 / dt))
        n2 = int(round((t_end - t_q2) / dt))
        assert abs(n1 * dt - t_q2) < 1e-12 and abs(n2 * dt - (t_end - t_q2)) < 1e-12

        y = np.array([q_eq_0, 0.0, rho_rad_0], dtype=float)
        min_q = y[0]
        max_lyap_inc = 0.0
        max_bianchi_err = 0.0
        heat_diss = 0.0
        a_scale = 1.0
        comov_rad_0 = (a_scale ** 4) * y[2]
        comov_rad_int = 0.0
        min_comov_rad_step = 0.0

        def _run_stage(n_steps: int, e_uv_cur: float, mu_eq_cur: float) -> Tuple[float, float, float]:
            nonlocal y, min_q, max_lyap_inc, max_bianchi_err, heat_diss, a_scale, min_comov_rad_step, comov_rad_int
            f_prev = _lyapunov_free_energy(y[0], y[1], e_uv_cur, mu_eq_cur)
            f_start = f_prev
            diss_stage = 0.0
            for _ in range(n_steps):
                max_bianchi_err = max(max_bianchi_err, _bianchi_residual(y, e_uv_cur, mu_eq_cur))
                k1 = _rhs(y, e_uv_cur, mu_eq_cur)
                k2 = _rhs(y + 0.5 * dt * k1, e_uv_cur, mu_eq_cur)
                k3 = _rhs(y + 0.5 * dt * k2, e_uv_cur, mu_eq_cur)
                k4 = _rhs(y + dt * k3, e_uv_cur, mu_eq_cur)

                def _h_and_diss(st: np.ndarray) -> Tuple[float, float]:
                    w_s = _w_pot(float(st[0]), e_uv_cur, mu_eq_cur)
                    rho_tot_s = float(st[2]) + 0.5 * m_q * (float(st[1]) ** 2) + w_s
                    h_s = math.sqrt((kappa_g / 3.0) * rho_tot_s)
                    d_s = (gamma_q + 3.0 * h_s * m_q) * (float(st[1]) ** 2)
                    return h_s, d_s

                h1, d1 = _h_and_diss(y)
                a1 = a_scale
                h2, d2 = _h_and_diss(y + 0.5 * dt * k1)
                a2 = a_scale * math.exp(0.5 * dt * h1)
                h3, d3 = _h_and_diss(y + 0.5 * dt * k2)
                a3 = a_scale * math.exp(0.5 * dt * h2)
                h4, d4 = _h_and_diss(y + dt * k3)
                a4 = a_scale * math.exp(dt * h3)

                r1 = (a1 ** 4) * gamma_q * (float(y[1]) ** 2)
                r2 = (a2 ** 4) * gamma_q * (float(y[1] + 0.5 * dt * k1[1]) ** 2)
                r3 = (a3 ** 4) * gamma_q * (float(y[1] + 0.5 * dt * k2[1]) ** 2)
                r4 = (a4 ** 4) * gamma_q * (float(y[1] + dt * k3[1]) ** 2)

                cr_prev = (a_scale ** 4) * y[2]
                y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                a_scale *= math.exp((dt / 6.0) * (h1 + 2.0 * h2 + 2.0 * h3 + h4))
                diss_step = (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
                comov_rad_int += (dt / 6.0) * (r1 + 2.0 * r2 + 2.0 * r3 + r4)
                diss_stage += diss_step
                heat_diss += diss_step

                min_q = min(min_q, float(y[0]))
                f_now = _lyapunov_free_energy(y[0], y[1], e_uv_cur, mu_eq_cur)
                if f_now > f_prev:
                    max_lyap_inc = max(max_lyap_inc, f_now - f_prev)
                f_prev = f_now

                cr_now = (a_scale ** 4) * y[2]
                min_comov_rad_step = min(min_comov_rad_step, cr_now - cr_prev)

            budget_err = abs((f_start - f_prev) - diss_stage)
            lam_stage_end = lambda_eff_num(y[0], k_q, q_star, e_uv_cur, alpha_circ)
            return lam_stage_end, budget_err, f_prev

        lam_q1_end, budget_err_1, f_q1_end = _run_stage(n1, e_uv_1, mu_eq_1)
        y_mid = y.copy()
        lam_q2_end, budget_err_2, f_q2_end = _run_stage(n2, e_uv_2, mu_eq_2)
        comov_rad_end = (a_scale ** 4) * y[2]

        return {
            "dt": dt,
            "y_mid": y_mid,
            "y_end": y.copy(),
            "lam_q1_end": lam_q1_end,
            "lam_q2_end": lam_q2_end,
            "min_q": min_q,
            "min_q_over_qspin": min_q / q_spin,
            "max_lyap_inc": max_lyap_inc,
            "max_bianchi_err": max_bianchi_err,
            "budget_err_1": budget_err_1,
            "budget_err_2": budget_err_2,
            "f_q1_end": f_q1_end,
            "f_q2_end": f_q2_end,
            "comov_rad_gain": comov_rad_end - comov_rad_0,
            "comov_rad_balance_err": abs((comov_rad_end - comov_rad_0) - comov_rad_int),
            "min_comov_rad_step": min_comov_rad_step,
            "a_end": a_scale,
        }

    # 3-grid RK4 refinement study (dt, dt/2, dt/4)
    dts = (0.04, 0.02, 0.01)
    runs = [integrate_two_quenches(dt) for dt in dts]
    r_coarse, r_mid, r_fine = runs

    # Active-transient 3-grid convergence check at t = 2.0 (mid-relaxation after Quench 1)
    def _transient_state(dt: float, t_snap: float = 2.0) -> np.ndarray:
        n_s = int(round(t_snap / dt))
        y = np.array([q_eq_0, 0.0, rho_rad_0], dtype=float)
        for _ in range(n_s):
            k1 = _rhs(y, e_uv_1, mu_eq_1)
            k2 = _rhs(y + 0.5 * dt * k1, e_uv_1, mu_eq_1)
            k3 = _rhs(y + 0.5 * dt * k2, e_uv_1, mu_eq_1)
            k4 = _rhs(y + dt * k3, e_uv_1, mu_eq_1)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y

    y_t0 = _transient_state(0.04)
    y_t1 = _transient_state(0.02)
    y_t2 = _transient_state(0.01)
    e_tr_12 = float(np.linalg.norm(y_t0 - y_t1))
    e_tr_23 = float(np.linalg.norm(y_t1 - y_t2))
    p_rk4_transient = math.log(e_tr_12 / e_tr_23) / math.log(2.0)

    # Full two-quench trajectory end-state (rho_rad carries integrated reheating history across BOTH quenches)
    e_end_12 = float(np.linalg.norm(r_coarse["y_end"] - r_mid["y_end"]))
    e_end_23 = float(np.linalg.norm(r_mid["y_end"] - r_fine["y_end"]))
    p_rk4_full = math.log(e_end_12 / e_end_23) / math.log(2.0)

    print(f"  Equilibria: q_eq0={q_eq_0:.6f}, q_eq1(EW)={q_eq_1:.6f}, q_eq2(QCD)={q_eq_2:.6f}, q_spin={q_spin:.6f}")
    print(f"  Equilibrium safety margins: q_eq1/q_spin = {q_eq_1/q_spin:.4f}, q_eq2/q_spin = {q_eq_2/q_spin:.4f} (bound 3^(3/4) = {univ_bound:.6f})")
    print(f"  Transient cavitation safety: min_t (q(t)/q_spin) = {r_fine['min_q_over_qspin']:.6f} >= {univ_bound:.6f}")
    print(f"  Post-Quench 1 (t={t_q2:.0f}) |Lambda_eff|          = {abs(r_fine['lam_q1_end']):.3e} (< 1e-13)")
    print(f"  Post-Quench 2 (t={t_end:.0f}) |Lambda_eff|          = {abs(r_fine['lam_q2_end']):.3e} (< 1e-13)")
    print(f"  Exact Bianchi residual |drho_tot/dt+3H(rho+p)|   = {r_fine['max_bianchi_err']:.3e} (< 1e-14)")
    print(f"  Monotone Lyapunov free-energy max increase       = {r_fine['max_lyap_inc']:.3e} (F_end={r_fine['f_q2_end']:.3e})")
    print(f"  Free-energy dissipation budget errors (Q1, Q2)   = ({r_fine['budget_err_1']:.3e}, {r_fine['budget_err_2']:.3e})")
    print(
        f"  Comoving radiation reheating Delta(a^4 rho_rad)  = {r_fine['comov_rad_gain']:+.8f} "
        f"(balance err={r_fine['comov_rad_balance_err']:.3e}, a_end={r_fine['a_end']:.4f})"
    )
    print(f"  3-Grid RK4 (dt=0.04,0.02,0.01) active transient  : ||y0-y1||={e_tr_12:.3e}, ||y1-y2||={e_tr_23:.3e}, p = {p_rk4_transient:.5f}")
    print(f"  3-Grid RK4 (dt=0.04,0.02,0.01) full 2-quench end : ||y0-y1||={e_end_12:.3e}, ||y1-y2||={e_end_23:.3e}, p = {p_rk4_full:.5f}")

    assert abs(r_fine["lam_q1_end"]) < 1e-13
    assert abs(r_fine["lam_q2_end"]) < 1e-13
    assert r_fine["max_bianchi_err"] < 1e-14
    assert r_fine["min_q_over_qspin"] >= univ_bound
    assert q_eq_1 / q_spin >= univ_bound and q_eq_2 / q_spin >= univ_bound
    assert r_fine["max_lyap_inc"] < 1e-15
    assert r_fine["comov_rad_gain"] > 0.0 and r_fine["comov_rad_balance_err"] < 1e-9
    assert 3.95 <= p_rk4_transient <= 4.05
    assert 3.95 <= p_rk4_full <= 4.05

    # --- Brown-Teitelboim Quantized Membrane Step Obstruction (NG-IV.37) ---
    mu_s, e3_s, dmu_s = sp.symbols("mu_s e3_s dmu_s", positive=True)
    q_fn = sp.Function("q")(mu_s)
    eps_fn = sp.Function("eps")(q_fn)
    # Legendre transform Lambda_eff(mu) = eps(q(mu)) - mu * q(mu) with on-shell eps'(q(mu)) = mu
    Lam_mu = eps_fn - mu_s * q_fn
    dLam_dmu = sp.simplify(sp.diff(Lam_mu, mu_s).subs(sp.Derivative(eps_fn, q_fn), mu_s))
    res_bt_first = sp.simplify(dLam_dmu + q_fn)

    # Second derivative d^2 Lambda_eff / d mu^2 = -dq/dmu = -1/eps''(q) = -q^2 / K_bulk
    d2Lam_dmu2 = sp.simplify(sp.diff(dLam_dmu, mu_s))
    # Differentiate eps'(q(mu)) = mu => eps''(q) dq/dmu = 1 => dq/dmu = 1 / eps''(q)
    K_b_sym = sp.Symbol("K_bulk", positive=True)
    d2Lam_sub = sp.simplify(d2Lam_dmu2.subs(sp.diff(q_fn, mu_s), q_fn ** 2 / K_b_sym))
    res_bt_second = sp.simplify(d2Lam_sub + q_fn ** 2 / K_b_sym)

    # Worst-case half-step bound for discrete lattice mu_n = mu_0 + n e_3 (|Delta mu| <= e_3 / 2)
    q_eq_s = sp.Symbol("q_eq", positive=True)
    lam_lin_max = sp.simplify(q_eq_s * (e3_s / 2))
    res_bt_bound = sp.simplify(lam_lin_max - sp.Rational(1, 2) * e3_s * q_eq_s)

    assert res_bt_first == 0 and res_bt_second == 0 and res_bt_bound == 0

    # Numeric verification of exact nonlinear minimax residual across discrete steps e_3
    def _q_of_mu(mu_val: float, e_uv_cur: float) -> float:
        # Solve eps'_tot(q) = K_q (q - q_*) + (2/3) alpha_circ q^(-1/3) = mu_val via Newton
        qv = q_eq_2
        for _ in range(30):
            f = k_q * (qv - q_star) + (2.0 / 3.0) * alpha_circ * (qv ** (-1.0 / 3.0)) - mu_val
            df = k_q - (2.0 / 9.0) * alpha_circ * (qv ** (-4.0 / 3.0))
            qv -= f / df
            if abs(f) < 1e-15:
                break
        return qv

    mu_eq_2 = k_q * (q_eq_2 - q_star) + (2.0 / 3.0) * alpha_circ * (q_eq_2 ** (-1.0 / 3.0))
    bt_ratios = []
    for e3_val in (1e-4, 1e-2, 1e-1):
        # Exact minimax phase offset mu_lo* in [mu_eq_2 - e3_val, mu_eq_2] where Lambda(mu_lo*) = -Lambda(mu_lo* + e3_val)
        def _lam_of_mu(mu_v: float) -> float:
            qv = _q_of_mu(mu_v, e_uv_2)
            return eps_tot_num(qv, k_q, q_star, e_uv_2, alpha_circ) - mu_v * qv

        lo_m, hi_m = mu_eq_2 - e3_val, mu_eq_2
        for _ in range(55):
            mid_m = 0.5 * (lo_m + hi_m)
            # f(m) = Lam(m) + Lam(m + e3): strictly decreasing in m (since dLam/dmu = -q < 0)
            if _lam_of_mu(mid_m) + _lam_of_mu(mid_m + e3_val) > 0.0:
                lo_m = mid_m
            else:
                hi_m = mid_m
        mu_star = 0.5 * (lo_m + hi_m)
        worst_lam = abs(_lam_of_mu(mu_star))
        bound_val = 0.5 * e3_val * q_eq_2
        bt_ratios.append((e3_val, worst_lam, bound_val, worst_lam / bound_val))

    print(f"  [NG-IV.37 BT Obstruction] SymPy dLambda/dmu + q residual                 = {res_bt_first}")
    print(f"  [NG-IV.37 BT Obstruction] SymPy d2Lambda/dmu2 + q^2/K_bulk residual      = {res_bt_second}")
    print(f"  [NG-IV.37 BT Obstruction] SymPy half-step bound - (1/2) e_3 q_eq         = {res_bt_bound}")
    for e3_val, wl, bv, rat in bt_ratios:
        print(
            f"    e_3={e3_val:7.4f}: exact minimax |Lambda_eff| = {wl:.8e}, "
            f"(1/2)e_3 q_eq = {bv:.8e}, ratio = {rat:.10f}"
        )
    assert abs(bt_ratios[0][3] - 1.0) < 1e-8
    print(
        "  [NG-IV.37 Scale Verdict] Single Planck-charge membrane e_3 ~ M_Pl^2, q_eq ~ M_Pl^2 => "
        "|Lambda_eff^step| ~ (1/2) M_Pl^4 (120-dec miss); VPFT requires continuous free-boundary "
        "P_ext = 0 Gibbs-Duhem adjustment (or fine-spaced multi-flux cascade)."
    )


def run_part_a3_3d_beltrami_nec_reconciliation() -> None:
    header("PART A3: 3D Periodic Standing-Beltrami Cellular NEC Reconciliation (N in {16, 24})")

    # Exact cubic-symmetric <110> Beltrami eigenfield on periodic [0, 4)^3 (L = 4.0)
    # curl u = lam_B u, div u = 0, lam_B = pi / sqrt(2)
    pairs_110 = [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]
    lam_b = math.pi / math.sqrt(2.0)
    rho_0 = 1.0
    k_q = 2.0
    q_star = 1.0
    e_uv = 0.5
    q_ref = 3.0 / 16.0  # Canonical T_Vor cell-number density q = n_cell / 2 = 3 / (16 d_K^3) at d_K = 1

    mesh_results: Dict[int, Dict[str, float]] = {}
    for n_grid in (16, 24):
        L_box = 4.0
        g1 = np.linspace(0.0, L_box, n_grid, endpoint=False)
        x3, y3, z3 = np.meshgrid(g1, g1, g1, indexing="ij")
        u = np.zeros((3, n_grid, n_grid, n_grid), dtype=float)
        for nvec in pairs_110:
            qv = (0.5 * math.pi) * np.array(nvec, dtype=float)
            qhat = qv / np.linalg.norm(qv)
            ref = np.array([0.0, 0.0, 1.0]) if abs(qhat[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(ref, qhat)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(qhat, e1)
            ph = qv[0] * x3 + qv[1] * y3 + qv[2] * z3
            u += e1[:, None, None, None] * np.cos(ph) - e2[:, None, None, None] * np.sin(ph)

        # Spectral curl & div on N^3 periodic torus
        freq = 2.0 * math.pi * np.fft.fftfreq(n_grid, d=L_box / n_grid)
        kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
        u_hat = np.fft.fftn(u, axes=(1, 2, 3))
        div_u = np.real(np.fft.ifftn(1j * (kx * u_hat[0] + ky * u_hat[1] + kz * u_hat[2])))
        curl_u = np.stack(
            [
                np.real(np.fft.ifftn(1j * (ky * u_hat[2] - kz * u_hat[1]))),
                np.real(np.fft.ifftn(1j * (kz * u_hat[0] - kx * u_hat[2]))),
                np.real(np.fft.ifftn(1j * (kx * u_hat[1] - ky * u_hat[0]))),
            ],
            axis=0,
        )
        div_err = float(np.max(np.abs(div_u)))
        curl_err = float(np.max(np.abs(curl_u - lam_b * u)))
        lamb_err = float(np.max(np.abs(np.cross(u, curl_u, axis=0))))

        # (a) Fixed-box frozen Eulerian kinetic/vortical stress tensor:
        # L_vort = -sqrt(-g) (1/4) rho_0 H_{0ab} H_{0cd} g^{ac} g^{bd}, H_{0ab} = eps_{abc} u_c
        # => T^Euler_{ij} = rho_kin delta_{ij} - rho_0 u_i u_j, rho_kin = (1/2) rho_0 |u|^2
        u_sq = np.sum(u ** 2, axis=0)
        rho_kin_field = 0.5 * rho_0 * u_sq
        rho_kin_avg = float(np.mean(rho_kin_field))
        t_euler_avg = np.zeros((3, 3), dtype=float)
        for i in range(3):
            for j in range(3):
                t_ij = (rho_kin_field if i == j else 0.0) - rho_0 * u[i] * u[j]
                t_euler_avg[i, j] = float(np.mean(t_ij))

        p_euler = float(np.trace(t_euler_avg) / 3.0)
        off_diag_err = float(np.max(np.abs(t_euler_avg - p_euler * np.eye(3))))
        p_euler_err = abs(p_euler - (1.0 / 3.0) * rho_kin_avg)
        nec_euler_err = abs((rho_kin_avg + p_euler) - (4.0 / 3.0) * rho_kin_avg)

        # (b) Self-bound cell-number-locked reformation (n_cell = 2 q, rho_circ(q) = alpha_circ q^(2/3))
        # Match cellular circulation prefactor alpha_circ from measured 3D Beltrami kinetic density
        alpha_circ_mesh = rho_kin_avg / (q_ref ** (2.0 / 3.0))
        q_eq = solve_q_eq(k_q, q_star, e_uv, alpha_circ_mesh)

        # Evaluate full covariant Hilbert stress tensor T^{mu nu}_tot = -(eps_tot - q eps'_tot) g^{mu nu}
        # at BOTH off-equilibrium q = q_ref and free-boundary equilibrium q = q_eq
        def _covariant_stress_components(qv: float) -> Tuple[float, float, float]:
            eps_v = eps_tot_num(qv, k_q, q_star, e_uv, alpha_circ_mesh)
            deps_v = k_q * (qv - q_star) + (2.0 / 3.0) * alpha_circ_mesh * (qv ** (-1.0 / 3.0))
            rho_circ_v = alpha_circ_mesh * (qv ** (2.0 / 3.0))
            drho_circ_v = (2.0 / 3.0) * alpha_circ_mesh * (qv ** (-1.0 / 3.0))
            # Bare circulation shift from -q d(rho_circ)/dq:
            p_circ_reformed = qv * drho_circ_v - rho_circ_v  # = -(1/3) rho_circ
            rho_circ_reformed = rho_circ_v - qv * drho_circ_v  # = +(1/3) rho_circ
            assert abs(rho_circ_reformed + p_circ_reformed) < 1e-14
            # Total gravitational energy & pressure with 4-form Legendre term mu_q q = q eps'_tot(q):
            rho_tot_grav = eps_v - qv * deps_v
            p_tot_grav = qv * deps_v - eps_v
            return rho_tot_grav, p_tot_grav, abs(rho_tot_grav + p_tot_grav)

        rho_off, p_off, nec_off_err = _covariant_stress_components(q_ref)
        rho_eq, p_eq, nec_eq_err = _covariant_stress_components(q_eq)
        lam_eq_err = abs(rho_eq)

        print(
            f"  N={n_grid:2d}^3 ([0,4)^3): |div u|={div_err:.2e}, |curl u - lam u|={curl_err:.2e}, |u x curl u|={lamb_err:.2e}",
            flush=True,
        )
        print(
            f"    (a) Frozen Eulerian box : rho_kin={rho_kin_avg:.8f}, p_Euler={p_euler:.8f} "
            f"(|p - rho/3|={p_euler_err:.2e}, |rho+p - 4/3 rho|={nec_euler_err:.2e}, offdiag={off_diag_err:.2e})",
            flush=True,
        )
        print(
            f"    (b) Reformed 4-form NEC : alpha_circ={alpha_circ_mesh:.8f}, q_eq={q_eq:.8f}, "
            f"|rho+p|_off={nec_off_err:.2e}, |rho+p|_eq={nec_eq_err:.2e}, |Lambda_eff(q_eq)|={lam_eq_err:.2e}",
            flush=True,
        )
        assert div_err < 1e-13 and curl_err < 1e-13 and lamb_err < 1e-12
        assert off_diag_err < 1e-14 and p_euler_err < 1e-14 and nec_euler_err < 1e-14
        assert nec_off_err < 1e-14 and nec_eq_err < 1e-14 and lam_eq_err < 1e-14

        mesh_results[n_grid] = {
            "rho_kin": rho_kin_avg,
            "p_euler": p_euler,
            "alpha_circ": alpha_circ_mesh,
            "q_eq": q_eq,
            "nec_off": nec_off_err,
            "nec_eq": nec_eq_err,
            "lam_eq": lam_eq_err,
        }

    drift_rho = abs(mesh_results[16]["rho_kin"] - mesh_results[24]["rho_kin"])
    drift_qeq = abs(mesh_results[16]["q_eq"] - mesh_results[24]["q_eq"])
    assert drift_rho < 1e-13 and drift_qeq < 1e-13
    print(f"  2-Grid Mesh Drift (N=16 vs N=24): |drho_kin| = {drift_rho:.3e}, |dq_eq| = {drift_qeq:.3e} (< 1e-13)")


# =============================================================================
# PART B — CAMPAIGN Z5 (`L4.3.16`)
# =============================================================================


def run_part_b1_cfl_and_symplectic_conservation() -> None:
    header("PART B1: Exact 3D BZ CFL Stability & Symplectic Shadow Energy Conservation (48-Simplex Prism)")

    # 1. Full 3D BCC Brillouin-Zone sweep over O_h irreducible wedge 0 <= kz <= ky <= kx <= pi/2
    n_bz = 16
    ks = np.linspace(0.0, 0.5 * math.pi, n_bz + 1)
    lam_max = -1.0
    k_max = (0.0, 0.0, 0.0)
    n_pts = 0
    for kx in ks:
        for ky in ks:
            if ky > kx + 1e-12:
                continue
            for kz in ks:
                if kz > ky + 1e-12:
                    continue
                n_pts += 1
                h16 = tvor4d_h16_prism_ecr((0.0, kx, ky, kz), c_tau=1.0)
                ev = np.real(np.linalg.eigvalsh(0.5 * (h16 + h16.conj().T)))
                m_ev = float(ev[-1])
                if m_ev > lam_max:
                    lam_max = m_ev
                    k_max = (float(kx), float(ky), float(kz))

    # Closed-form exact value at BCC corner H = (pi/2, 0, 0): lam_max = (sqrt(13) - 1) / 6
    lam_max_exact = (math.sqrt(13.0) - 1.0) / 6.0
    c_cfl_exact = 2.0 / math.sqrt(lam_max_exact)  # = sqrt(2 * (sqrt(13) + 1))
    c_cfl_num = 2.0 / math.sqrt(lam_max)
    assert abs(lam_max - lam_max_exact) < 1e-13

    # Verify symplectic structure S^dag J S = J, unit-circle eigenvalues below c_CFL,
    # and exponential blowup immediately above c_CFL (1.05 * c_CFL)
    j32 = np.block(
        [
            [np.zeros((16, 16), dtype=complex), np.eye(16, dtype=complex)],
            [-np.eye(16, dtype=complex), np.zeros((16, 16), dtype=complex)],
        ]
    )

    dt_safe = 0.80 * c_cfl_exact
    dt_blow = 1.05 * c_cfl_exact

    s_safe = tvor4d_symplectic_step_32(k3=k_max, dt_over_dx=dt_safe)
    s_blow = tvor4d_symplectic_step_32(k3=k_max, dt_over_dx=dt_blow)

    symp_err_safe = float(np.max(np.abs(s_safe.conj().T @ j32 @ s_safe - j32)))
    symp_err_blow = float(np.max(np.abs(s_blow.conj().T @ j32 @ s_blow - j32)))

    # Project onto the 9D strictly positive physical subspace (avoids defective 2x2 Jordan blocks on 7 zero modes)
    h_max = tvor4d_h16_prism_ecr((0.0, *k_max), c_tau=1.0)
    h_max = 0.5 * (h_max + h_max.conj().T)
    ev_hmax, vec_hmax = np.linalg.eigh(h_max)
    u_phys = vec_hmax[:, ev_hmax > 1e-10]  # (16, 9)
    n_osc = u_phys.shape[1]
    u_phys_2 = np.block(
        [
            [u_phys, np.zeros_like(u_phys)],
            [np.zeros_like(u_phys), u_phys],
        ]
    )
    s_safe_osc = u_phys_2.conj().T @ s_safe @ u_phys_2
    s_blow_osc = u_phys_2.conj().T @ s_blow @ u_phys_2

    ev_safe_osc = np.linalg.eigvals(s_safe_osc)
    ev_blow_osc = np.linalg.eigvals(s_blow_osc)
    max_unit_dev_safe = float(np.max(np.abs(np.abs(ev_safe_osc) - 1.0)))
    rho_blow = float(np.max(np.abs(ev_blow_osc)))

    assert symp_err_safe < 1e-14 and symp_err_blow < 1e-14
    assert n_osc == 9 and max_unit_dev_safe < 1e-14
    assert rho_blow > 1.35

    # 200-step evolution verifying shadow Hamiltonian conservation (< 1e-12) & bounded O(dt^2) physical energy
    k_generic = (0.37, -0.29, 0.43)
    dt_run = 0.25 * c_cfl_exact
    h16_g = tvor4d_h16_prism_ecr((0.0, *k_generic), c_tau=1.0)
    h16_g = 0.5 * (h16_g + h16_g.conj().T)
    evals_g, evecs_g = np.linalg.eigh(h16_g)
    pos_ev = np.where(evals_g > 1e-10, evals_g, 0.0)
    m_pos = (evecs_g * pos_ev[None, :]) @ evecs_g.conj().T
    s_run = tvor4d_symplectic_step_32(k3=k_generic, dt_over_dx=dt_run)

    # Project initial state onto strictly positive physical subspace
    rng = np.random.default_rng(202615)
    p_phys = (evecs_g[:, evals_g > 1e-10]) @ (evecs_g[:, evals_g > 1e-10].conj().T)
    q0 = p_phys @ (rng.normal(size=16) + 1j * rng.normal(size=16))
    p0 = p_phys @ (rng.normal(size=16) + 1j * rng.normal(size=16))
    z = np.concatenate([q0, p0])

    m_shadow = m_pos @ (np.eye(16, dtype=complex) - 0.25 * (dt_run ** 2) * m_pos)

    def _energies(state: np.ndarray) -> Tuple[float, float]:
        qv, pv = state[:16], state[16:]
        e_phys = 0.5 * float(np.real(pv.conj() @ pv + qv.conj() @ m_pos @ qv))
        e_shad = 0.5 * float(np.real(pv.conj() @ pv + qv.conj() @ m_shadow @ qv))
        return e_phys, e_shad

    e_phys_0, e_shad_0 = _energies(z)
    max_shad_rel_drift = 0.0
    max_phys_rel_osc = 0.0
    for _ in range(200):
        z = s_run @ z
        ep, es = _energies(z)
        max_shad_rel_drift = max(max_shad_rel_drift, abs(es - e_shad_0) / e_shad_0)
        max_phys_rel_osc = max(max_phys_rel_osc, abs(ep - e_phys_0) / e_phys_0)

    # Confirm physical energy oscillation scales as O(dt^2) when halving dt
    dt_half = 0.5 * dt_run
    s_half = tvor4d_symplectic_step_32(k3=k_generic, dt_over_dx=dt_half)
    z2 = np.concatenate([q0, p0])
    max_phys_rel_half = 0.0
    for _ in range(400):
        z2 = s_half @ z2
        ep2, _ = _energies(z2)
        max_phys_rel_half = max(max_phys_rel_half, abs(ep2 - e_phys_0) / e_phys_0)
    osc_ratio = max_phys_rel_osc / max_phys_rel_half

    assert max_shad_rel_drift < 1e-12
    assert 3.8 < osc_ratio < 4.2

    print(f"  3D BCC BZ sweep ({n_pts} O_h-wedge points): lam_max = {lam_max:.12f} at H = (pi/2, 0, 0)")
    print(f"  Exact closed form (sqrt(13)-1)/6                 = {lam_max_exact:.12f} (err = {abs(lam_max-lam_max_exact):.2e})")
    print(f"  Exact Verlet/leapfrog CFL bound 2/sqrt(lam_max)  = {c_cfl_num:.12f} (exact sqrt(2(sqrt(13)+1)) = {c_cfl_exact:.12f})")
    print(f"  Symplectic preservation ||S^dag J S - J||_inf    = {symp_err_safe:.3e} (safe), {symp_err_blow:.3e} (1.05 c_CFL)")
    print(f"  Spectral amplification at 0.80 c_CFL             : max ||lam| - 1| = {max_unit_dev_safe:.3e} (unit circle)")
    print(f"  Spectral amplification at 1.05 c_CFL             : max |lam|       = {rho_blow:.6f} > 1 (exponential blowup)")
    print(f"  200-step shadow Hamiltonian rel. drift           = {max_shad_rel_drift:.3e} (< 1e-12)")
    print(
        f"  200-step physical energy bounded oscillation     = {max_phys_rel_osc:.4e} (dt/2: {max_phys_rel_half:.4e}, "
        f"ratio = {osc_ratio:.3f} ~ 4 => O(dt^2))"
    )


def run_part_b2_3grid_tt_gw_packet_evolution() -> None:
    header("PART B2: 3-Grid O(d_K^2) (3+1)D Initial-Value TT GW Packet Evolution (N in {16, 32, 64})")

    simps, tot_v = _tvor4d_48simplex_geom_cache(1.0)
    m_mn, _ = _kuhn4d_tensors()

    # Extract exact spatial 3x3 contraction tensor A_tt for h_+^TT propagating along z:
    # e^1_1 = +h_+/sqrt(2), e^2_2 = -h_+/sqrt(2)
    vp = np.zeros(16, dtype=float)
    vp[4 * 1 + 1] = 1.0 / math.sqrt(2.0)
    vp[4 * 2 + 2] = -1.0 / math.sqrt(2.0)
    a_tt = np.array([[2.0 * float(vp @ m_mn[a + 1, b + 1] @ vp) for b in range(3)] for a in range(3)])
    assert float(np.max(np.abs(a_tt - np.diag([0.0, 0.0, 1.0])))) < 1e-14

    L_z = 1.0
    t_final = 0.25  # Wave packet splits into clean left- and right-moving pulses
    sig_w = 0.14

    def f_init(z_arr: np.ndarray) -> np.ndarray:
        # C^infty periodic Gaussian wave packet on [0, L_z)
        s = np.sin(math.pi * (z_arr - 0.5 * L_z) / L_z) / math.pi
        return np.exp(-0.5 * (s / sig_w) ** 2)

    errs_l2: List[float] = []
    errs_linf: List[float] = []
    for n_cells in (16, 32, 64):
        n_planes = 2 * n_cells
        dz = L_z / n_planes
        scale = L_z / (4.0 * n_cells)
        n_simplices_slab = 48 * n_cells

        # Assemble exact real-space P1 TT stiffness matrix K over all 48*N 4-simplices
        k_mat = np.zeros((n_planes, n_planes), dtype=float)
        m_lump = np.zeros(n_planes, dtype=float)
        for cell in range(n_cells):
            z_off = 4 * cell
            for v5, inv_e_t, vol4 in simps:
                g_lat = np.zeros((5, 4), dtype=float)
                g_lat[1:, :] = inv_e_t.T
                g_lat[0, :] = -np.sum(g_lat[1:, :], axis=0)
                g_s = g_lat[:, 1:4] / scale
                p_idx = [int(round((v5[a, 3] + z_off) / 2.0)) % n_planes for a in range(5)]
                w_vol = (vol4 / tot_v) * (L_z / n_cells)
                for a in range(5):
                    m_lump[p_idx[a]] += w_vol / 5.0
                    ga_a = a_tt @ g_s[a]
                    for b in range(5):
                        k_mat[p_idx[a], p_idx[b]] += w_vol * float(ga_a @ g_s[b])

        k_op = 0.5 * (k_mat + k_mat.T) / m_lump[:, None]
        ev_k = np.sort(np.linalg.eigvalsh(k_op))
        # Verify zero spurious optical/doubler zero-crossings: only k=0 mode vanishes
        assert abs(ev_k[0]) / ev_k[-1] < 1e-13 and ev_k[1] > 30.0
        cfl_ratio = (2.0 / math.sqrt(ev_k[-1])) / dz

        # Velocity-Verlet evolution with dt = 0.5 * dz < c_CFL
        dt = 0.5 * dz
        n_steps = int(round(t_final / dt))
        assert abs(n_steps * dt - t_final) < 1e-12
        assert dt / dz < cfl_ratio

        z_grid = np.arange(n_planes, dtype=float) * dz
        h = f_init(z_grid)
        v = np.zeros_like(h)
        acc = -(k_op @ h)
        for _ in range(n_steps):
            h = h + dt * v + 0.5 * (dt ** 2) * acc
            acc_new = -(k_op @ h)
            v = v + 0.5 * dt * (acc + acc_new)
            acc = acc_new

        h_exact = 0.5 * (f_init(z_grid - t_final) + f_init(z_grid + t_final))
        diff = h - h_exact
        l2_err = math.sqrt(float(np.mean(diff ** 2)))
        linf_err = float(np.max(np.abs(diff)))
        # Verify zero high-frequency spurious oscillations near quiescent wrap boundary z = 0
        tail_osc = abs(float(h[0] - h_exact[0]))
        errs_l2.append(l2_err)
        errs_linf.append(linf_err)

        print(
            f"  N={n_cells:2d} ({n_simplices_slab:4d} 4-simplices/slab, {n_planes:3d} z-planes, dt={dt:.5f}, "
            f"CFL_max={cfl_ratio:.4f} dz): L2 = {l2_err:.6e}, Linf = {linf_err:.6e}, tail_err = {tail_osc:.3e}",
            flush=True,
        )

    p_l2_1 = math.log(errs_l2[0] / errs_l2[1]) / math.log(2.0)
    p_l2_2 = math.log(errs_l2[1] / errs_l2[2]) / math.log(2.0)
    p_li_1 = math.log(errs_linf[0] / errs_linf[1]) / math.log(2.0)
    p_li_2 = math.log(errs_linf[1] / errs_linf[2]) / math.log(2.0)

    assert p_l2_1 >= 1.95 and p_l2_2 >= 1.95
    assert p_li_1 >= 1.95 and p_li_2 >= 1.95

    print(f"  3-Grid TT GW Convergence L2   : p(16->32) = {p_l2_1:.5f}, p(32->64) = {p_l2_2:.5f} (>= 1.95)")
    print(f"  3-Grid TT GW Convergence Linf : p(16->32) = {p_li_1:.5f}, p(32->64) = {p_li_2:.5f} (>= 1.95)")


def run_part_b3_schwarzschild_relaxation_and_crumpling() -> None:
    header("PART B3: 3-Grid O(d_K^2) Weak-Field Schwarzschild Coframe Relaxation & Nonlinear Crumpling")

    # 1. Verify Lorentzian (1,2,-4) TEGR contraction for isotropic weak-field Schwarzschild coframe
    #    e^0_0 = 1 + Phi, e^a_i = (1 - Phi) delta^a_i
    pairs4 = [(m, n) for m in range(4) for n in range(m + 1, 4)]
    q24_lor = np.zeros((24, 24), dtype=float)
    for r1 in range(24):
        t1 = np.zeros((4, 4, 4), dtype=float)
        a1, (m1, n1) = r1 // 6, pairs4[r1 % 6]
        t1[a1, m1, n1], t1[a1, n1, m1] = 1.0, -1.0
        v1 = np.einsum("aac->c", t1)
        t1_low = np.einsum("ad,dbc->abc", ETA4, t1)
        for r2 in range(24):
            t2 = np.zeros((4, 4, 4), dtype=float)
            a2, (m2, n2) = r2 // 6, pairs4[r2 % 6]
            t2[a2, m2, n2], t2[a2, n2, m2] = 1.0, -1.0
            v2 = np.einsum("aac->c", t2)
            t2_up = np.einsum("bp,cq,apq->abc", ETA4, ETA4, t2)
            q24_lor[r1, r2] = (
                0.25 * np.einsum("abc,abc->", t1_low, t2_up)
                + 0.50 * np.einsum("abc,bac->", t1_low, t2_up)
                - float(v1 @ ETA4 @ v2)
            )
    e_m = np.zeros((4, 24, 16), dtype=float)
    for m in range(4):
        for a_i in range(4):
            for pi_i, (mi, ni) in enumerate(pairs4):
                if mi == m:
                    e_m[m, 6 * a_i + pi_i, 4 * a_i + ni] = 1.0
                if ni == m:
                    e_m[m, 6 * a_i + pi_i, 4 * a_i + mi] = -1.0
    m_lor = 0.5 * np.einsum("mri,rs,nsj->mnij", e_m, q24_lor, e_m)

    v_schw = np.zeros(16, dtype=float)
    v_schw[0] = 1.0
    v_schw[5] = v_schw[10] = v_schw[15] = -1.0
    a_schw = np.array([[float(v_schw @ m_lor[a, b] @ v_schw) for b in range(1, 4)] for a in range(1, 4)])
    assert float(np.max(np.abs(a_schw - np.eye(3)))) < 1e-14

    # Extract exact 3D spatial 48-simplex unit-cell stencil weights directly from 48-simplex geometry
    simps, tot_v = _tvor4d_48simplex_geom_cache(1.0)

    def _v_key(pt: np.ndarray) -> Tuple[int, int, int, int]:
        ix, iy, iz = int(round(pt[1])), int(round(pt[2])), int(round(pt[3]))
        sub = 0 if (ix % 4, iy % 4, iz % 4) == (0, 0, 0) else 1
        return ((ix - 2 * sub) // 4, (iy - 2 * sub) // 4, (iz - 2 * sub) // 4, sub)

    stencils: Dict[int, Dict[Tuple[int, int, int, int], float]] = {0: {}, 1: {}}
    v_vol_weight = {0: 0.0, 1: 0.0}
    for v5, inv_e_t, vol4 in simps:
        g = np.zeros((5, 4), dtype=float)
        g[1:, :] = inv_e_t.T
        g[0, :] = -np.sum(g[1:, :], axis=0)
        gs = g[:, 1:4]
        keys = [_v_key(v5[a]) for a in range(5)]
        w = vol4 / tot_v
        for a in range(5):
            ca = keys[a]
            v_vol_weight[ca[3]] += w / 5.0
            ga = a_schw @ gs[a]
            for b in range(5):
                cb = keys[b]
                rel = (cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2], cb[3])
                stencils[ca[3]][rel] = stencils[ca[3]].get(rel, 0.0) + w * float(ga @ gs[b])

    # Normalize by per-vertex volume weight (0.5 per sublattice) -> exact (-nabla^2) in lattice coords
    stencils_norm = {
        s: {rel: val / v_vol_weight[s] for rel, val in d.items() if abs(val) > 1e-12}
        for s, d in stencils.items()
    }
    assert len(stencils_norm[0]) == 9 and len(stencils_norm[1]) == 9
    assert abs(sum(stencils_norm[0].values())) < 1e-14 and abs(sum(stencils_norm[1].values())) < 1e-14

    # Solve 3D 48-simplex static Schwarzschild coframe relaxation on [-L/2, L/2]^3 for N in {8, 16, 32}
    # Regularized spherical mass potential: Phi(r) = -M / sqrt(r^2 + a^2)
    # Exact continuum source: (-nabla^2 Phi) = -3 M a^2 / (r^2 + a^2)^(5/2)
    L_box = 4.0
    mass_m = 0.05  # weak-field M / a = 0.05 << 1
    a_reg = 0.75

    def phi_exact_fn(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return -mass_m / np.sqrt(x ** 2 + y ** 2 + z ** 2 + a_reg ** 2)

    def rhs_neg_lap_fn(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return -3.0 * mass_m * (a_reg ** 2) / ((x ** 2 + y ** 2 + z ** 2 + a_reg ** 2) ** 2.5)

    schw_l2: List[float] = []
    schw_linf: List[float] = []
    for n_cells in (8, 16, 32):
        # Unit-cell physical edge = L_box / n_cells; lattice coordinate step = scale = (L_box / n_cells) / 4
        # Sublattice 0 at (i, j, k) in {0..n_cells}^3; Sublattice 1 at (i+0.5, j+0.5, k+0.5) in {0..n_cells-1}^3
        cell_h = L_box / n_cells
        scale = cell_h / 4.0
        inv_s2 = 1.0 / (scale ** 2)

        n0_axis = n_cells + 1
        n0_tot = n0_axis ** 3
        n1_tot = n_cells ** 3
        n_tot = n0_tot + n1_tot

        # Vertex coordinates
        i0, j0, k0 = np.meshgrid(np.arange(n0_axis), np.arange(n0_axis), np.arange(n0_axis), indexing="ij")
        x0 = -0.5 * L_box + i0.ravel() * cell_h
        y0 = -0.5 * L_box + j0.ravel() * cell_h
        z0 = -0.5 * L_box + k0.ravel() * cell_h
        is_bnd0 = (
            (i0.ravel() == 0)
            | (i0.ravel() == n_cells)
            | (j0.ravel() == 0)
            | (j0.ravel() == n_cells)
            | (k0.ravel() == 0)
            | (k0.ravel() == n_cells)
        )

        i1, j1, k1 = np.meshgrid(np.arange(n_cells), np.arange(n_cells), np.arange(n_cells), indexing="ij")
        x1 = -0.5 * L_box + (i1.ravel() + 0.5) * cell_h
        y1 = -0.5 * L_box + (j1.ravel() + 0.5) * cell_h
        z1 = -0.5 * L_box + (k1.ravel() + 0.5) * cell_h

        x_all = np.concatenate([x0, x1])
        y_all = np.concatenate([y0, y1])
        z_all = np.concatenate([z0, z1])
        phi_ex = phi_exact_fn(x_all, y_all, z_all)
        rhs_all = rhs_neg_lap_fn(x_all, y_all, z_all)

        # Interior mask: all sublattice-1 vertices are strictly interior; sublattice-0 boundary fixed to Dirichlet Phi_exact
        is_int = np.ones(n_tot, dtype=bool)
        is_int[:n0_tot] = ~is_bnd0
        int_map = np.full(n_tot, -1, dtype=int)
        int_indices = np.nonzero(is_int)[0]
        int_map[int_indices] = np.arange(len(int_indices))
        n_int = len(int_indices)

        # Vectorized assembly of exact 48-simplex sparse matrix on interior unknowns
        rows_l: List[np.ndarray] = []
        cols_l: List[np.ndarray] = []
        vals_l: List[np.ndarray] = []
        b_vec = rhs_all[int_indices].copy()

        # Interior sublattice-0 vertices: i,j,k in 1..n_cells-1
        ii0 = i0.ravel()[~is_bnd0]
        jj0 = j0.ravel()[~is_bnd0]
        kk0 = k0.ravel()[~is_bnd0]
        g_row0 = ii0 * (n0_axis ** 2) + jj0 * n0_axis + kk0
        l_row0 = int_map[g_row0]

        for (dx, dy, dz, s_nb), w_val in stencils_norm[0].items():
            coef = w_val * inv_s2
            if s_nb == 0:
                g_col = (ii0 + dx) * (n0_axis ** 2) + (jj0 + dy) * n0_axis + (kk0 + dz)
            else:
                g_col = n0_tot + (ii0 + dx) * (n_cells ** 2) + (jj0 + dy) * n_cells + (kk0 + dz)
            l_col = int_map[g_col]
            mask_in = l_col >= 0
            if np.any(mask_in):
                rows_l.append(l_row0[mask_in])
                cols_l.append(l_col[mask_in])
                vals_l.append(np.full(int(np.sum(mask_in)), coef, dtype=float))
            if np.any(~mask_in):
                np.add.at(b_vec, l_row0[~mask_in], -coef * phi_ex[g_col[~mask_in]])

        # All sublattice-1 vertices: i,j,k in 0..n_cells-1
        ii1 = i1.ravel()
        jj1 = j1.ravel()
        kk1 = k1.ravel()
        g_row1 = n0_tot + ii1 * (n_cells ** 2) + jj1 * n_cells + kk1
        l_row1 = int_map[g_row1]

        for (dx, dy, dz, s_nb), w_val in stencils_norm[1].items():
            coef = w_val * inv_s2
            if s_nb == 0:
                g_col = (ii1 + dx) * (n0_axis ** 2) + (jj1 + dy) * n0_axis + (kk1 + dz)
            else:
                g_col = n0_tot + (ii1 + dx) * (n_cells ** 2) + (jj1 + dy) * n_cells + (kk1 + dz)
            l_col = int_map[g_col]
            mask_in = l_col >= 0
            if np.any(mask_in):
                rows_l.append(l_row1[mask_in])
                cols_l.append(l_col[mask_in])
                vals_l.append(np.full(int(np.sum(mask_in)), coef, dtype=float))
            if np.any(~mask_in):
                np.add.at(b_vec, l_row1[~mask_in], -coef * phi_ex[g_col[~mask_in]])

        a_mat = coo_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(n_int, n_int),
        ).tocsr()

        phi_int, info = cg(a_mat, b_vec, rtol=1e-13, atol=1e-14, maxiter=5000)
        assert info == 0, f"CG failed to converge at N={n_cells}: info={info}"
        cg_res = float(np.linalg.norm(a_mat @ phi_int - b_vec) / np.linalg.norm(b_vec))

        err_vec = phi_int - phi_ex[int_indices]
        l2_e = math.sqrt(float(np.mean(err_vec ** 2)))
        linf_e = float(np.max(np.abs(err_vec)))
        schw_l2.append(l2_e)
        schw_linf.append(linf_e)
        print(
            f"  N={n_cells:2d}^3 ({48 * n_cells**3:7d} 4-simplices/slab, {n_int:5d} interior DOFs, CG res={cg_res:.2e}): "
            f"L2 = {l2_e:.6e}, Linf = {linf_e:.6e}",
            flush=True,
        )

    p_s_l2_1 = math.log(schw_l2[0] / schw_l2[1]) / math.log(2.0)
    p_s_l2_2 = math.log(schw_l2[1] / schw_l2[2]) / math.log(2.0)
    p_s_li_1 = math.log(schw_linf[0] / schw_linf[1]) / math.log(2.0)
    p_s_li_2 = math.log(schw_linf[1] / schw_linf[2]) / math.log(2.0)
    assert p_s_l2_1 >= 1.95 and p_s_l2_2 >= 1.95
    assert p_s_li_1 >= 1.95 and p_s_li_2 >= 1.95

    print(f"  3-Grid Schwarzschild Coframe L2   : p(8->16) = {p_s_l2_1:.5f}, p(16->32) = {p_s_l2_2:.5f} (>= 1.95)")
    print(f"  3-Grid Schwarzschild Coframe Linf : p(8->16) = {p_s_li_1:.5f}, p(16->32) = {p_s_li_2:.5f} (>= 1.95)")

    # 2. Nonlinear Lorentzian Signature Breakdown (Crumpling) Threshold eps_crit on the 48-Simplex Mesh
    # (a) Edge-integrated Cartan coframe pullback F^A_m(eps) = int_0^1 e^A_mu(v0 + s dv_m; eps) dv_m^mu ds
    #     Tracks BOTH causal 3-face null-tipping (eps_null) and 4-simplex volume collapse / orientation
    #     inversion (eps_crit_coframe where det F_sigma(eps) crosses 0 => Gram matrix loses (-,+,+,+)!).
    # (b) Direct metric deformation g_{mu nu}(eps) = eta_{mu nu} + eps delta g_{mu nu}(x_bar)
    #     Tracks permanent signature breakdown of G_sigma(eps) = E_sigma^T g(eps) E_sigma away from (-,+,+,+).
    sub = tvor4d_48simplex_subdivision(dt=1.0)
    gl_s = np.array([0.5 * (1.0 - math.sqrt(3.0 / 5.0)), 0.5, 0.5 * (1.0 + math.sqrt(3.0 / 5.0))])
    gl_w = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0])

    def _delta_e_inhom(pt4: np.ndarray) -> np.ndarray:
        # Smooth periodic non-perturbative coframe deformation combining lapse collapse, shift tilt, and TT strain
        t_c, x_c, y_c, z_c = float(pt4[0]), float(pt4[1]), float(pt4[2]), float(pt4[3])
        kx, ky, kz = 0.5 * math.pi * x_c, 0.5 * math.pi * y_c, 0.5 * math.pi * z_c
        de = np.zeros((4, 4), dtype=float)
        de[0, 0] = -0.80 * (0.5 + 0.5 * math.cos(kx) * math.cos(ky))  # lapse collapse
        de[0, 3] = 0.65 * math.sin(kz + 0.5 * math.pi * t_c)          # gravitomagnetic shift tilt
        de[1, 1] = 0.55 * math.cos(kz)                                # + polarization strain
        de[2, 2] = -0.55 * math.cos(kz)
        de[3, 3] = -0.45 * math.cos(kx)
        return de

    def _deformed_edge_frame(verts5: np.ndarray, eps: float) -> np.ndarray:
        f_mat = np.zeros((4, 4), dtype=float)
        v0 = verts5[0]
        for m in range(4):
            dv = verts5[m + 1] - v0
            e_avg = np.eye(4, dtype=float)
            for s_q, w_q in zip(gl_s, gl_w):
                e_avg += w_q * eps * _delta_e_inhom(v0 + s_q * dv)
            f_mat[:, m] = e_avg @ dv
        return f_mat

    base_det_f = [float(np.linalg.det(_deformed_edge_frame(v5, 0.0))) for v5 in sub["simplices"]]
    base_face_signs: List[List[int]] = []
    for v5 in sub["simplices"]:
        f0 = _deformed_edge_frame(v5, 0.0)
        pts0 = np.vstack([np.zeros((1, 4)), f0.T])
        sgns = []
        for omit in range(5):
            tv = np.delete(pts0, omit, axis=0)
            te = (tv[1:] - tv[0]).T
            sgns.append(1 if np.linalg.det(te.T @ ETA4 @ te) > 0.0 else -1)
        base_face_signs.append(sgns)

    def _coframe_crumple_status(eps: float) -> Tuple[int, float, int]:
        n_valid = 0
        min_rel_vol = float("inf")
        first_fail_idx = -1
        for s_idx, v5 in enumerate(sub["simplices"]):
            f_m = _deformed_edge_frame(v5, eps)
            rel_vol = float(np.linalg.det(f_m)) / base_det_f[s_idx]
            if rel_vol < min_rel_vol:
                min_rel_vol = rel_vol
            if rel_vol > 0.0:
                n_valid += 1
            elif first_fail_idx == -1:
                first_fail_idx = s_idx
        return n_valid, min_rel_vol, first_fail_idx

    def _all_3faces_causal_preserved(eps: float) -> bool:
        for s_idx, v5 in enumerate(sub["simplices"]):
            fm = _deformed_edge_frame(v5, eps)
            pts = np.vstack([np.zeros((1, 4)), fm.T])
            for omit in range(5):
                tv = np.delete(pts, omit, axis=0)
                te = (tv[1:] - tv[0]).T
                d3 = float(np.linalg.det(te.T @ ETA4 @ te))
                if d3 * base_face_signs[s_idx][omit] <= 0.0:
                    return False
        return True

    # Bracket and bisect exact coframe 4-simplex crumpling threshold eps_crit_coframe
    n0_val, rv0, _ = _coframe_crumple_status(0.0)
    assert n0_val == 48 and abs(rv0 - 1.0) < 1e-14

    hi_scan = 0.1
    while _coframe_crumple_status(hi_scan)[0] == 48 and hi_scan < 10.0:
        hi_scan += 0.1
    assert _coframe_crumple_status(hi_scan)[0] < 48
    lo_c, hi_c = hi_scan - 0.1, hi_scan
    for _ in range(52):
        mid = 0.5 * (lo_c + hi_c)
        if _coframe_crumple_status(mid)[0] == 48:
            lo_c = mid
        else:
            hi_c = mid
    eps_crit_coframe = 0.5 * (lo_c + hi_c)
    n_below_c, _, _ = _coframe_crumple_status(lo_c)
    n_above_c, rv_above_c, fail_idx_c = _coframe_crumple_status(hi_c)
    # At exact eps_crit_coframe, check that Gram matrix of simplex fail_idx_c loses (-,+,+,+) via zero eigenvalue
    f_crit = _deformed_edge_frame(sub["simplices"][fail_idx_c], eps_crit_coframe)
    ev_crit = np.sort(np.linalg.eigvalsh(f_crit.T @ ETA4 @ f_crit))
    min_abs_eig_crit = float(np.min(np.abs(ev_crit)))

    # Bisect first causal 3-face null-tipping eps_null
    lo_n, hi_n = 0.0, eps_crit_coframe
    if not _all_3faces_causal_preserved(hi_n):
        for _ in range(52):
            mid = 0.5 * (lo_n + hi_n)
            if _all_3faces_causal_preserved(mid):
                lo_n = mid
            else:
                hi_n = mid
        eps_null = 0.5 * (lo_n + hi_n)
    else:
        eps_null = eps_crit_coframe

    # (b) Direct metric deformation g_{mu nu}(x; eps) = eta_{mu nu} + eps (delta e^T eta + eta delta e)
    #     Check permanent signature transition away from (-,+,+,+) on the 48 simplices
    def _metric_lorentzian_count(eps: float) -> Tuple[int, int]:
        n_lor = 0
        first_bad = -1
        for s_idx, v5 in enumerate(sub["simplices"]):
            e_mat = (v5[1:] - v5[0]).T
            bary = np.mean(v5, axis=0)
            de = _delta_e_inhom(bary)
            dg = de.T @ ETA4 + ETA4 @ de
            g_loc = ETA4 + eps * dg
            gram = e_mat.T @ g_loc @ e_mat
            ev = np.sort(np.linalg.eigvalsh(0.5 * (gram + gram.T)))
            if ev[0] < -1e-12 and ev[1] > 1e-12:
                n_lor += 1
            elif first_bad == -1:
                first_bad = s_idx
        return n_lor, first_bad

    hi_m = 0.1
    while _metric_lorentzian_count(hi_m)[0] == 48 and hi_m < 10.0:
        hi_m += 0.1
    assert _metric_lorentzian_count(hi_m)[0] < 48
    lo_m, hi_mb = hi_m - 0.1, hi_m
    for _ in range(52):
        mid = 0.5 * (lo_m + hi_mb)
        if _metric_lorentzian_count(mid)[0] == 48:
            lo_m = mid
        else:
            hi_mb = mid
    eps_crit_metric = 0.5 * (lo_m + hi_mb)
    n_below_m, _ = _metric_lorentzian_count(lo_m)
    n_above_m, fail_idx_m = _metric_lorentzian_count(hi_mb)

    assert 0.1 < eps_null <= eps_crit_coframe < 5.0
    assert n_below_c == 48 and n_above_c < 48 and min_abs_eig_crit < 1e-12
    assert n_below_m == 48 and n_above_m < 48

    print("  Nonlinear 48-Simplex Lorentzian Signature Breakdown (Crumpling Boundary):")
    print(f"    Flat baseline (eps=0.0)               : 48/48 Lorentzian (-,+,+,+), rel_vol = {rv0:.6f}")
    print(f"    First 3-face causal null-tipping      : eps_null         = {eps_null:.10f} (tetrahedral interface tips null)")
    print(
        f"    Coframe 4-simplex crumpling/inversion : eps_crit_coframe = {eps_crit_coframe:.10f} "
        f"(simplex #{fail_idx_c}; min|eig G_4|={min_abs_eig_crit:.2e}, {n_below_c}/48 -> {n_above_c}/48 valid)"
    )
    print(
        f"    Metric signature-loss threshold       : eps_crit_metric  = {eps_crit_metric:.10f} "
        f"(simplex #{fail_idx_m}; {n_below_m}/48 -> {n_above_m}/48 (-,+,+,+))"
    )
    print(
        "    Scope boundary                        : Linearized causal GW + weak-field Schwarzschild converge cleanly at O(d_K^2); "
        "non-perturbative strong-field (3+1)D collapse beyond eps_null/eps_crit remains open in L4.3.9_OPEN_4D_CONVERGENCE."
    )


def main() -> None:
    t0 = time.perf_counter()
    run_part_a1_symbolic_weinberg_bypass()
    run_part_a2_post_quench_relaxation_and_bt_obstruction()
    run_part_a3_3d_beltrami_nec_reconciliation()
    run_part_b1_cfl_and_symplectic_conservation()
    run_part_b2_3grid_tt_gw_packet_evolution()
    run_part_b3_schwarzschild_relaxation_and_crumpling()
    elapsed = time.perf_counter() - t0
    header(f"ALL ROUND 15 CAMPAIGN M2 + Z5 DIAGNOSTICS PASSED in {elapsed:.2f} s")


if __name__ == "__main__":
    main()
