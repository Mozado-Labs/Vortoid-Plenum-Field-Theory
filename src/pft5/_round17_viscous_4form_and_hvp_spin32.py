r"""Round 17 Track 17C Deep-Drill:
  - Section 1 (`L0.4.7` CERTIFIED_BU + `NG-IV.44`): Higher-Derivative 3-Form Ostrogradsky
    Ghost No-Go, Ghost-Free Causal 1st-Order Israel-Stewart Bulk-Viscous Relaxation
    (3-grid RK4 FRW+q+Pi two-quench), & 3-Grid 3D Periodic [0,4)^3 Viscous Navier-Stokes
    <110> Beltrami Spin-Down + NEC Reconciliation (narrowing `L0.4.9_OPEN`).
  - Section 2 (`L6.1.8` CERTIFIED_BU + `NG-IV.45`): Exact 16x16 4D Minkowski Rarita-Schwinger
    Spin-Projector Completeness, Naive Contact Coupling Pathology (`NG-IV.45`), Consistent
    Doubly Transverse Pascalutsa-Tjon Spin-3/2 Coupling, & Heavy-Resonance Appelquist-Carazzone
    Polarizability Decoupling Bounds (`M_Delta = 1232 MeV`).
  - Section 3 (`L6.4.7` CONDITIONAL_EFT, INHERITED_CONSEQUENCE): 2-Grid (96 -> 144) Dispersive
    HVP `a_mu^{HVP,LO}` (cross-checked on exact leptonic `R_{e+e-}` against `L6.4.6` `C_2^VP`
    to < 1e-10), Exact SymPy `N_c = 3` WZW `pi^0 -> gamma* gamma*` Anomaly, & 2-Grid (32^2 -> 48^2)
    Positive Knecht-Nyffeler (2002) VMD Pion-Pole HLbL Integral.

Standalone scratchpad verification script using the fast `pft5` dummy-package bypass.
Imports ONLY stdlib, numpy, scipy, sympy, and `pft5.operator_bank` (ZERO exploratory imports).
"""

from __future__ import annotations

from itertools import permutations
import math
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
import sympy as sp

from .operator_bank import (
    plenum_israel_stewart_viscous_3,
    rarita_schwinger_spin32_proj_16,
)


# =============================================================================
# IMPORT HYGIENE AUDIT
# =============================================================================

def verify_zero_exploratory_imports() -> List[str]:
    """Assert that zero exploratory modules (and no heavy pft5 submodules beyond operator_bank)
    were loaded into sys.modules."""
    loaded_pft5 = sorted(
        name for name in sys.modules
        if name == "pft5" or name.startswith("pft5.")
    )
    forbidden = [
        name for name in loaded_pft5
        if name not in ("pft5", "pft5.operator_bank")
    ]
    assert not forbidden, f"Unexpected pft5 submodules loaded: {forbidden}"
    exploratory = [name for name in sys.modules if "exploratory" in name.lower()]
    assert not exploratory, f"Exploratory modules loaded: {exploratory}"
    return loaded_pft5


# =============================================================================
# SECTION 1: L0.4.7 (CERTIFIED_BU) + NG-IV.44
#   1.1 Symbolic Proof of NG-IV.44 (4D Higher-Derivative 3-Form Relaxation Dichotomy)
#   1.2 Strictly Subluminal (c_IS^2 <= 1) Self-Consistent 1st-Order Israel-Stewart
#       Bulk-Viscous Relaxation (3-Grid RK4 FRW + q + Pi_q + Radiation Reheating)
#   1.3 3-Grid 3D Periodic [0,4)^3 Viscous NS <110> Beltrami Spin-Down & NEC Reconciliation
# =============================================================================

def section1_ostrogradsky_nogo_and_israel_stewart_viscous_nec() -> Dict[str, object]:
    print("=" * 84)
    print("SECTION 1: L0.4.7 (CERTIFIED_BU) + NG-IV.44 — 4D HIGHER-DERIVATIVE 3-FORM")
    print("           RELAXATION DICHOTOMY, SUBLUMINAL ISRAEL-STEWART ODE, & BELTRAMI NEC")
    print("=" * 84)

    # -------------------------------------------------------------------------
    # 1.1 Symbolic Proof of NG-IV.44 (4D Higher-Derivative 3-Form Relaxation Dichotomy)
    # -------------------------------------------------------------------------
    t = sp.Symbol("t", real=True)
    alpha_hd = sp.Symbol("alpha_HD", positive=True)
    de_uv = sp.Symbol("Delta_e_uv", real=True)
    mu_q = sp.Symbol("mu_q", real=True)
    V0 = sp.Function("V0")(t)
    eps_tot = sp.Function("eps_tot")
    U_break = sp.Function("U_break")

    V0_1 = sp.diff(V0, t)
    V0_2 = sp.diff(V0, t, 2)
    V0_3 = sp.diff(V0, t, 3)

    # --- Branch (A): Exact 3-form gauge invariance preserved (dL/dV0 == 0, C -> C + dOmega_2) ---
    # L_HD[V0] = (alpha_HD/2) (V0'')^2 - eps_tot(V0')  (q = V0')
    # Lagrange-multiplier dualization: L_dual[q, V0, mu] = (alpha_HD/2) q'^2 - eps_tot(q) - mu*(q - V0')
    q_f = sp.Function("q")(t)
    mu_f = sp.Function("mu")(t)
    L_dual = sp.Rational(1, 2) * alpha_hd * sp.diff(q_f, t) ** 2 - eps_tot(q_f) - mu_f * (q_f - V0_1)
    el_V0_dual = sp.simplify(sp.diff(L_dual, V0) - sp.diff(sp.diff(L_dual, V0_1), t))
    el_mu_dual = sp.simplify(sp.diff(L_dual, mu_f))
    el_q_dual = sp.simplify(sp.diff(L_dual, q_f) - sp.diff(sp.diff(L_dual, sp.diff(q_f, t)), t))
    # Varying V0 enforces d(mu)/dt === 0 => mu(t) === mu_q = const!
    res_branchA_mu_frozen = sp.simplify(el_V0_dual + sp.diff(mu_f, t))
    assert res_branchA_mu_frozen == 0
    assert sp.simplify(el_mu_dual + (q_f - V0_1)) == 0
    # At frozen mu(t) = mu_q, reduced scalar action L_red = (alpha_HD/2) q'^2 - (eps_tot(q) - mu_q*q)
    # has strictly positive kinetic term (alpha_HD > 0 => ghost-free!) and Hamiltonian:
    #   E_red(q, qdot; mu_q) = (alpha_HD/2) qdot^2 + eps_tot(q) - mu_q*q.
    # HOWEVER, because mu_q is strictly frozen (dot(mu_q) === 0), under any UV vacuum shift
    # eps_tot(q) -> eps_tot(q) + Delta_e_uv, the static equilibrium eq eps_tot'(q_eq) = mu_q is
    # completely independent of Delta_e_uv (d/d(Delta_e_uv) [eps_tot'(q) - mu_q] === 0),
    # so the static gravitating vacuum energy Lambda_eff^static = eps_tot(q) + Delta_e_uv - mu_q*q
    # shifts by 100% of Delta_e_uv with ZERO dynamical relaxation!
    q_s = sp.Symbol("q_s", positive=True)
    eps_shifted = eps_tot(q_s) + de_uv
    static_eq_shifted = sp.diff(eps_shifted, q_s) - mu_q
    static_eq_unshifted = sp.diff(eps_tot(q_s), q_s) - mu_q
    res_branchA_qeq_blind = sp.simplify(static_eq_shifted - static_eq_unshifted)
    assert res_branchA_qeq_blind == 0
    lam_static_init = eps_tot(q_s) - mu_q * q_s
    lam_static_shift = eps_shifted - mu_q * q_s
    res_branchA_no_relax = sp.simplify((lam_static_shift - lam_static_init) - de_uv)
    assert res_branchA_no_relax == 0

    # --- Branch (B): 3-form shift/gauge invariance broken (dL/dV0 = -U_break'(V0) != 0) ---
    # L_broken = (alpha_HD/2) (V0'')^2 - eps_tot(V0') - U_break(V0)
    L_broken = sp.Rational(1, 2) * alpha_hd * V0_2 ** 2 - eps_tot(V0_1) - U_break(V0)
    dL_dV0 = sp.diff(L_broken, V0)
    dL_dV0_1 = sp.diff(L_broken, V0_1)
    dL_dV0_2 = sp.diff(L_broken, V0_2)

    EL_4th = sp.simplify(dL_dV0 - sp.diff(dL_dV0_1, t) + sp.diff(dL_dV0_2, t, 2))
    EL_expected = sp.simplify(
        sp.diff(alpha_hd * V0_3 + sp.diff(eps_tot(V0_1), V0_1), t) - sp.diff(U_break(V0), V0)
    )
    res_el_4th = sp.simplify(EL_4th - EL_expected)
    assert res_el_4th == 0, f"4th-order EL residual nonzero: {res_el_4th}"

    # Exact Ostrogradsky canonical transformation:
    # Q_1 = V0, Q_2 = V0', P_1 = dL/d(V0') - d/dt(dL/d(V0'')), P_2 = dL/d(V0'')
    Q1, Q2, P1, P2 = sp.symbols("Q_1 Q_2 P_1 P_2", real=True)
    P1_expr = sp.simplify(dL_dV0_1 - sp.diff(dL_dV0_2, t))
    P2_expr = sp.simplify(dL_dV0_2)
    V0_2_sol = sp.solve(sp.Eq(P2, P2_expr), V0_2)[0]
    assert sp.simplify(V0_2_sol - P2 / alpha_hd) == 0

    L_sub = L_broken.subs({V0_2: V0_2_sol, V0_1: Q2, V0: Q1})
    H_Ost = sp.simplify(P1 * Q2 + P2 * V0_2_sol - L_sub)
    H_Ost_expected = P1 * Q2 + P2 ** 2 / (2 * alpha_hd) + eps_tot(Q2) + U_break(Q1)
    res_H_ost = sp.simplify(H_Ost - H_Ost_expected)
    assert res_H_ost == 0, f"H_Ost residual nonzero: {res_H_ost}"

    # Live P_1 evolution when U_break'(Q_1) != 0: P_1' = -dH_Ost/dQ_1 = -U_break'(Q_1) != 0!
    P1_dot = sp.simplify(-sp.diff(H_Ost, Q1))
    res_p1_dot = sp.simplify(P1_dot + sp.diff(U_break(Q1), Q1))
    assert res_p1_dot == 0
    # Strict linearity in live P_1 => H_Ost unbounded above and below!
    dH_dP1 = sp.diff(H_Ost, P1)
    d2H_dP1_2 = sp.diff(H_Ost, P1, 2)
    assert sp.simplify(dH_dP1 - Q2) == 0
    assert d2H_dP1_2 == 0

    # Equivalent 2-field Stueckelberg kinetic matrix on live (phi, psi):
    # L_2f(phi, psi) = -phi' psi' - (c2/2) phi'^2 - psi^2/(2 alpha_HD) - U_break(phi)
    c2 = sp.Symbol("c_2", real=True)
    K_aux = sp.Matrix([[-c2, -1], [-1, 0]])
    det_K_aux = sp.simplify(K_aux.det())
    eigs_K_aux = list(K_aux.eigenvals().keys())
    eig_prod = sp.simplify(eigs_K_aux[0] * eigs_K_aux[1])
    assert det_K_aux == -1 and eig_prod == -1
    K_aux_opp = sp.Matrix([[-c2, 1], [1, 0]])
    assert sp.simplify(K_aux_opp.det()) == -1

    # Linearized Pais-Uhlenbeck propagator on alpha_HD*w^4 - c2*w^2 + m_C^2 = alpha_HD*(w^2 - wp2)*(w^2 - wm2):
    # Opposite-sign residues Res(wp2) + Res(wm2) === 0 (negative-norm Ostrogradsky ghost pole!)
    w2_s, wp2_s, wm2_s = sp.symbols("omega2 omega_p2 omega_m2", positive=True)
    prop_pu = 1 / (alpha_hd * (w2_s - wp2_s) * (w2_s - wm2_s))
    res_p = sp.simplify(sp.limit((w2_s - wp2_s) * prop_pu, w2_s, wp2_s))
    res_m = sp.simplify(sp.limit((w2_s - wm2_s) * prop_pu, w2_s, wm2_s))
    res_pu_opp_sign = sp.simplify(res_p + res_m)
    assert res_pu_opp_sign == 0

    print("[1.1 NG-IV.44 4D Higher-Derivative 3-Form Relaxation Dichotomy]")
    print(f"  Branch (A) gauge-invariant (dL/dC=0): dot(mu_q)=0 (res={res_branchA_mu_frozen}),")
    print(f"    ghost-free scalar at frozen mu_q, BUT q_eq blind to Delta_e_uv (res={res_branchA_qeq_blind})")
    print(f"    & Delta(Lambda_eff^static) === +Delta_e_uv (res={res_branchA_no_relax}, ZERO relaxation!)")
    print(f"  Branch (B) broken shift (U_break'!=0): 4th-order EL res={res_el_4th}, H_Ost res={res_H_ost},")
    print(f"    live P_1' = {P1_dot}, dH/dP_1 = {dH_dP1}, d^2H/dP_1^2 = {d2H_dP1_2} (unbounded linear ghost)")
    print(f"    2-field Stueckelberg det(K_aux) = {det_K_aux} < 0 (inertia (1,1)); PU Res(+)+Res(-) = {res_pu_opp_sign}")

    # -------------------------------------------------------------------------
    # 1.2 Strictly Subluminal & Self-Consistent 1st-Order Israel-Stewart Relaxation
    # -------------------------------------------------------------------------
    zeta_s, tau_s, k_s, q0_s = sp.symbols("zeta_bulk tau_Pi K_bulk q_eq", positive=True)
    J_sym = sp.Matrix([
        [0, 1, 0],
        [-k_s / q0_s ** 2, 0, -1 / q0_s],
        [0, zeta_s / (tau_s * q0_s), -1 / tau_s],
    ])
    lam_s = sp.Symbol("lam")
    char_poly = sp.Poly(sp.expand((lam_s * sp.eye(3) - J_sym).det()), lam_s)
    a1, a2, a3 = [sp.simplify(c) for c in char_poly.all_coeffs()[1:]]
    tr_J = sp.simplify(J_sym.trace())
    rh_margin = sp.simplify(a1 * a2 - a3)
    c_is_q_sym = k_s / q0_s ** 2 + zeta_s / (tau_s * q0_s ** 2)
    res_tr = sp.simplify(tr_J + 1 / tau_s)
    res_a2 = sp.simplify(a2 - c_is_q_sym)
    res_rh = sp.simplify(rh_margin - zeta_s / (tau_s ** 2 * q0_s ** 2))
    assert res_tr == 0 and res_a2 == 0 and res_rh == 0

    # Cross-check against subluminal defaults of operator_bank.plenum_israel_stewart_viscous_3()
    J_bank = plenum_israel_stewart_viscous_3(zeta_bulk=0.25, tau_pi=1.0, k_bulk=0.45, q_eq=1.0)
    J_eval = np.array(
        J_sym.subs({zeta_s: 0.25, tau_s: 1.0, k_s: 0.45, q0_s: 1.0}).tolist(), dtype=complex
    )
    bank_err = float(np.max(np.abs(J_bank - J_eval)))
    eigs_bank = np.linalg.eigvals(J_bank)
    max_re_eig = float(np.max(np.real(eigs_bank)))
    tr_bank = float(np.real(np.trace(J_bank)))
    c_is_bank_sq = 0.45 / (1.0 ** 2) + 0.25 / (1.0 * 1.0 ** 2)
    assert bank_err < 1e-15
    assert max_re_eig < 0.0
    assert abs(tr_bank - (-1.0)) < 1e-15
    assert abs(c_is_bank_sq - 0.70) < 1e-15 and c_is_bank_sq <= 1.0

    # Symbolic covariant 1st-order Israel-Stewart acoustic dispersion & causality bound:
    H_s, T_s, cs2_s, w_s, kv_s = sp.symbols("H T c_s2 w_enthalpy k", positive=True)
    Pi_s, dPi_s = sp.symbols("Pi dPi", real=True)
    om_s = sp.Symbol("omega")
    dPi_IS = sp.solve(sp.Eq(tau_s * dPi_s + Pi_s, -3 * zeta_s * H_s), dPi_s)[0]
    ent_prod = sp.simplify(-(Pi_s / T_s) * (3 * H_s + (tau_s / zeta_s) * dPi_IS))
    res_ent = sp.simplify(ent_prod - Pi_s ** 2 / (zeta_s * T_s))
    assert res_ent == 0

    M_disp = sp.Matrix([
        [-sp.I * om_s, sp.I * kv_s * w_s, 0],
        [sp.I * kv_s * cs2_s, -sp.I * om_s * w_s, sp.I * kv_s],
        [0, sp.I * kv_s * zeta_s, 1 - sp.I * om_s * tau_s],
    ])
    disp_det = sp.simplify(M_disp.det() / (sp.I * w_s * tau_s))
    c_IS_sq = cs2_s + zeta_s / (tau_s * w_s)
    disp_expected = om_s * (om_s ** 2 - c_IS_sq * kv_s ** 2) + (sp.I / tau_s) * (om_s ** 2 - cs2_s * kv_s ** 2)
    res_disp = sp.simplify(disp_det - disp_expected)
    assert res_disp == 0
    tau_min = zeta_s / ((1 - cs2_s) * w_s)
    res_causal_bound = sp.simplify((1 - c_IS_sq).subs(tau_s, tau_min))
    assert res_causal_bound == 0

    # Exact SymPy verification of the self-consistent coupled Lyapunov + FRW Bianchi + NEC + 2nd-law ODE:
    #   W_pot'(q) = -Lambda_eff(q)/q
    #   rho_relax = (1/2) v^2 + W_pot(q) + (tau_q / (2 zeta_q)) Pi_q^2 >= 0
    #   p_relax   = (1/2) v^2 - W_pot(q) - (tau_q / (2 zeta_q)) Pi_q^2  => rho_relax + p_relax === v^2 >= 0 (NEC!)
    #   rho_tot   = rho_relax + rho_r,   p_tot = p_relax + (1/3) rho_r
    #   dq/dt     = v,  dv/dt = (Lambda_eff - Pi_q)/q - 3 H v,  dPi_q/dt = (zeta_q*(v/q) - Pi_q)/tau_q
    #   drho_r/dt = -4 H rho_r + Pi_q^2 / zeta_q  (exact positive viscous heat transfer!)
    #   s_r       = (4/3) rho_r^(3/4),  T_r = rho_r^(1/4) => ds_r/dt + 3 H s_r === Pi_q^2 / (zeta_q T_r) >= 0!
    Kq_s, qs_s, ac_s, euv_s = sp.symbols("K_q q_star alpha_circ e_uv", positive=True)
    v_s, Pq_s, rhor_s = sp.symbols("v Pi_q rho_r", positive=True)
    lam_sym = -sp.Rational(1, 2) * Kq_s * (q_s ** 2 - qs_s ** 2) + euv_s + sp.Rational(1, 3) * ac_s * q_s ** sp.Rational(2, 3)
    W_antideriv = (
        sp.Rational(1, 4) * Kq_s * q_s ** 2
        - (sp.Rational(1, 2) * Kq_s * qs_s ** 2 + euv_s) * sp.log(q_s)
        - sp.Rational(1, 2) * ac_s * q_s ** sp.Rational(2, 3)
    )
    res_W_grad = sp.simplify(sp.diff(W_antideriv, q_s) + lam_sym / q_s)
    assert res_W_grad == 0
    dq_sym = v_s
    dv_sym = (lam_sym - Pq_s) / q_s - 3 * H_s * v_s
    dPq_sym = (zeta_s * (v_s / q_s) - Pq_s) / tau_s
    drhor_sym = -4 * H_s * rhor_s + Pq_s ** 2 / zeta_s
    drho_relax_sym = sp.simplify(v_s * dv_sym + sp.diff(W_antideriv, q_s) * dq_sym + (tau_s / zeta_s) * Pq_s * dPq_sym)
    res_lyapunov = sp.simplify(drho_relax_sym - (-3 * H_s * v_s ** 2 - Pq_s ** 2 / zeta_s))
    assert res_lyapunov == 0
    # Bianchi: drho_tot/dt + 3 H (rho_tot + p_tot) === 0
    # Note rho_tot + p_tot = v^2 + (4/3) rho_r
    res_bianchi_sym = sp.simplify((drho_relax_sym + drhor_sym) + 3 * H_s * (v_s ** 2 + sp.Rational(4, 3) * rhor_s))
    assert res_bianchi_sym == 0
    # Exact comoving 2nd law on s_r = (4/3) rho_r^(3/4), T_r = rho_r^(1/4):
    s_r_sym = sp.Rational(4, 3) * rhor_s ** sp.Rational(3, 4)
    T_r_sym = rhor_s ** sp.Rational(1, 4)
    div_s_r = sp.simplify(sp.diff(s_r_sym, rhor_s) * drhor_sym + 3 * H_s * s_r_sym)
    res_2nd_law_sym = sp.simplify(div_s_r - Pq_s ** 2 / (zeta_s * T_r_sym))
    assert res_2nd_law_sym == 0

    # 3-Grid (dt in {0.05, 0.025, 0.0125}) RK4 Subluminal Self-Consistent Two-Quench Benchmark
    K_q = 0.35
    q_star = 1.0
    alpha_circ = 0.05
    zeta_q = 0.72
    tau_q = 1.50
    kappa_G = 0.02
    q_spin = (2.0 * alpha_circ / (9.0 * K_q)) ** 0.75
    cav_bound = 3.0 ** 0.75

    def lambda_eff(q: float, e_uv: float) -> float:
        return -0.5 * K_q * (q * q - q_star * q_star) + e_uv + (alpha_circ / 3.0) * (q ** (2.0 / 3.0))

    def k_bulk(q: float) -> float:
        return K_q * q * q - (2.0 / 9.0) * alpha_circ * (q ** (2.0 / 3.0))

    def solve_q_eq(e_uv: float) -> float:
        x = max(0.8, (q_star ** 2 + 2.0 * e_uv / K_q) ** (1.0 / 3.0))
        c0 = 0.5 * K_q * q_star * q_star + e_uv
        for _ in range(40):
            fx = 0.5 * K_q * x ** 3 - (alpha_circ / 3.0) * x - c0
            dfx = 1.5 * K_q * x ** 2 - (alpha_circ / 3.0)
            x -= fx / dfx
        q_eq = x ** 1.5
        assert abs(lambda_eff(q_eq, e_uv)) < 1e-14
        return q_eq

    def w_pot(q: float, e_uv: float, q_eq: float) -> float:
        """Cancellation-free positive-definite potential W_pot(q; e_uv) >= 0 with dW/dq = -Lambda_eff/q."""
        c0 = 0.5 * K_q * q_star * q_star + e_uv
        dq = q - q_eq
        # Exact identity: (q^(2/3) - q_eq^(2/3)) = (q^2 - q_eq^2) / (q^(4/3) + q^(2/3) q_eq^(2/3) + q_eq^(4/3))
        q23 = q ** (2.0 / 3.0)
        qe23 = q_eq ** (2.0 / 3.0)
        dq23 = (dq * (q + q_eq)) / (q23 * q23 + q23 * qe23 + qe23 * qe23)
        val = 0.25 * K_q * dq * (q + q_eq) - c0 * math.log1p(dq / q_eq) - 0.5 * alpha_circ * dq23
        return val if val > 0.0 else 0.0

    q_eq_0 = solve_q_eq(0.0)
    q_eq_1 = solve_q_eq(0.08)
    q_eq_2 = solve_q_eq(0.18)
    assert q_eq_0 / q_spin >= cav_bound

    def frw_is_rhs(y: np.ndarray, e_uv: float, q_eq: float) -> Tuple[np.ndarray, float, float, float]:
        q, v, Pi_q, rho_r, _s_ent = y
        lam = lambda_eff(q, e_uv)
        kb = k_bulk(q)
        W = w_pot(q, e_uv, q_eq)
        rho_relax = 0.5 * v * v + W + 0.5 * (tau_q / zeta_q) * Pi_q * Pi_q
        p_relax = 0.5 * v * v - W - 0.5 * (tau_q / zeta_q) * Pi_q * Pi_q
        rho_tot = rho_relax + rho_r
        p_tot = p_relax + rho_r / 3.0
        assert rho_tot > 0.0 and rho_r > 0.0
        H = math.sqrt(kappa_G * rho_tot / 3.0)

        dq = v
        dv = (lam - Pi_q) / q - 3.0 * H * v
        dPi_q = (zeta_q * (v / q) - Pi_q) / tau_q
        drho_r = -4.0 * H * rho_r + (Pi_q * Pi_q) / zeta_q
        T_r = rho_r ** 0.25
        dS = (Pi_q * Pi_q) / (zeta_q * T_r)

        # Exact covariant Bianchi check (without clipping)
        drho_relax = v * dv - (lam / q) * dq + (tau_q / zeta_q) * Pi_q * dPi_q
        bianchi_res = abs((drho_relax + drho_r) + 3.0 * H * (rho_tot + p_tot))

        # Strict subluminal characteristic speeds at EVERY substage:
        c_s_q_sq = kb / (q * q)
        c_is_q_sq = c_s_q_sq + zeta_q / (tau_q * q * q)
        assert 0.0 < c_s_q_sq < c_is_q_sq <= 1.0, (
            f"Superluminal or unstable characteristic speed: c_s^2={c_s_q_sq}, c_IS^2={c_is_q_sq}"
        )
        return np.array([dq, dv, dPi_q, drho_r, dS], dtype=float), bianchi_res, c_is_q_sq, rho_relax + p_relax

    def integrate_two_quench_rk4(dt: float) -> Dict[str, object]:
        # Piecewise-constant segments aligned on exact multiples of coarsest dt = 0.05:
        # [0, 3.0] e_uv=0.0; [3.0, 143.0] e_uv=0.08; [143.0, 403.0] e_uv=0.18
        # Across each impulsive quench t_q, (q, v, Pi_q, rho_r, S) stay C^0 continuous while
        # the quench injects Delta W_pot > 0 that dissipates conservatively/viscously to 0.
        segments = [(3.0, 0.0, q_eq_0), (140.0, 0.08, q_eq_1), (260.0, 0.18, q_eq_2)]
        y = np.array([q_eq_0, 0.0, 0.0, 1.5, 0.0], dtype=float)
        max_bianchi = 0.0
        max_c_is_q_sq = 0.0
        min_nec_relax = float("inf")
        min_q = float(y[0])
        min_rho_r = float(y[3])
        snapshots: Dict[str, np.ndarray] = {}
        t_cur = 0.0
        for seg_idx, (dur, e_uv, q_eq) in enumerate(segments):
            n_steps = int(round(dur / dt))
            assert abs(n_steps * dt - dur) < 1e-12
            for _ in range(n_steps):
                k1, b1, c1, n1 = frw_is_rhs(y, e_uv, q_eq)
                k2, b2, c2, n2 = frw_is_rhs(y + 0.5 * dt * k1, e_uv, q_eq)
                k3, b3, c3, n3 = frw_is_rhs(y + 0.5 * dt * k2, e_uv, q_eq)
                k4, b4, c4, n4 = frw_is_rhs(y + dt * k3, e_uv, q_eq)
                y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                t_cur += dt
                max_bianchi = max(max_bianchi, b1, b2, b3, b4)
                max_c_is_q_sq = max(max_c_is_q_sq, c1, c2, c3, c4)
                min_nec_relax = min(min_nec_relax, n1, n2, n3, n4)
                min_q = min(min_q, float(y[0]))
                min_rho_r = min(min_rho_r, float(y[3]))
                if seg_idx == 1 and abs(t_cur - 10.0) < 0.5 * dt:
                    snapshots["t_transient"] = y.copy()
            snapshots[f"seg{seg_idx}_end"] = y.copy()
        return {
            "y_final": y,
            "snapshots": snapshots,
            "max_bianchi": max_bianchi,
            "max_c_is_q_sq": max_c_is_q_sq,
            "min_nec_relax": min_nec_relax,
            "min_q": min_q,
            "min_rho_r": min_rho_r,
            "lam_q1_end": lambda_eff(float(snapshots["seg1_end"][0]), 0.08),
            "Pi_q1_end": float(snapshots["seg1_end"][2]),
            "lam_final": lambda_eff(float(y[0]), 0.18),
            "Pi_final": float(y[2]),
            "S_ent_final": float(y[4]),
        }

    rk_05 = integrate_two_quench_rk4(0.05)
    rk_025 = integrate_two_quench_rk4(0.025)
    rk_0125 = integrate_two_quench_rk4(0.0125)

    err_tr_12 = float(np.linalg.norm(rk_05["snapshots"]["t_transient"] - rk_025["snapshots"]["t_transient"]))
    err_tr_23 = float(np.linalg.norm(rk_025["snapshots"]["t_transient"] - rk_0125["snapshots"]["t_transient"]))
    p_rk4_tr = math.log2(err_tr_12 / err_tr_23)

    err_fin_12 = float(np.linalg.norm(rk_05["y_final"] - rk_025["y_final"]))
    err_fin_23 = float(np.linalg.norm(rk_025["y_final"] - rk_0125["y_final"]))
    p_rk4_fin = math.log2(err_fin_12 / err_fin_23)

    min_q_ratio = rk_0125["min_q"] / q_spin
    assert 3.95 <= p_rk4_tr <= 4.05, f"RK4 transient order out of bounds: {p_rk4_tr}"
    assert 3.95 <= p_rk4_fin <= 4.05, f"RK4 final order out of bounds: {p_rk4_fin}"
    assert rk_0125["max_bianchi"] < 1e-14
    assert rk_0125["max_c_is_q_sq"] <= 1.0
    assert rk_0125["min_nec_relax"] >= 0.0
    assert min_q_ratio >= cav_bound
    assert rk_0125["S_ent_final"] > 0.0
    assert abs(rk_0125["lam_final"]) < 1e-12, f"Late-time |Lambda_eff|={abs(rk_0125['lam_final'])}"
    assert abs(rk_0125["Pi_final"]) < 1e-12, f"Late-time |Pi_q|={abs(rk_0125['Pi_final'])}"

    print("\n[1.2 Strictly Subluminal Self-Consistent Israel-Stewart Relaxation (3-Grid RK4)]")
    print(f"  operator_bank match err             : {bank_err:.3e}  (Tr={tr_bank:.4f}, c_IS^2={c_is_bank_sq:.2f}<=1, max Re eig={max_re_eig:.4f})")
    print(f"  SymPy Routh-Hurwitz / a2 / Lyap / B : rh={rh_margin}, res=(0,0,0,0), 2nd-law res={res_2nd_law_sym}")
    print(f"  SymPy causal c_IS^2                 : {c_IS_sq}  (disp res={res_disp}, bound res={res_causal_bound})")
    print(f"  3-grid RK4 order (dt=.05/.025/.0125): p_tr = {p_rk4_tr:.4f},  p_end = {p_rk4_fin:.4f}")
    print(f"  Max subluminal c_IS,q^2 (all steps) : {rk_0125['max_c_is_q_sq']:.6f} <= 1.0  (c_s,r^2 = 1/3 < 1)")
    print(f"  Max exact Bianchi residual          : {rk_0125['max_bianchi']:.3e} (< 1e-14), min NEC_relax = {rk_0125['min_nec_relax']:.3e} >= 0")
    print(f"  Cavitation safety min(q/q_spin)     : {min_q_ratio:.6f} >= 3^(3/4) = {cav_bound:.6f}")
    print(f"  Cumulative radiation entropy Int dS : {rk_0125['S_ent_final']:.6f} > 0  (min rho_r={rk_0125['min_rho_r']:.6f})")
    print(f"  Late-time |Lambda_eff|, |Pi_q|      : {abs(rk_0125['lam_final']):.3e}, {abs(rk_0125['Pi_final']):.3e} (< 1e-12)")
    print("  Scope disclosure: (zeta_q, tau_q) are hydrodynamic constitutive parameters;")
    print("  ab initio derivation from unpinned 3D cellular vortex turbulence remains in L0.4.9_OPEN / L2.2.9_OPEN_KPORT.")

    # -------------------------------------------------------------------------
    # 1.3 3-Grid 3D Periodic [0,4)^3 Viscous NS <110> Beltrami Spin-Down & NEC
    # -------------------------------------------------------------------------
    L_box = 4.0
    k_B_sq = (math.pi ** 2) / 2.0  # |k_110|^2 = (pi/2)^2 * (1^2 + 1^2 + 0^2) = pi^2/2
    k_B = math.sqrt(k_B_sq)
    nu_visc = 0.025
    T_ns = 0.4

    def build_beltrami_110(N: int) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        x = np.linspace(0.0, L_box, N, endpoint=False)
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        # 3-mode cubic <110> Beltrami eigenflow with curl(u) = +k_B u, div(u) = 0, |k|^2 = pi^2/2:
        k_unit = math.pi / 2.0
        inv_s2 = 1.0 / math.sqrt(2.0)
        U0 = 0.25
        ph1 = k_unit * (X + Y)
        ph2 = k_unit * (Y + Z)
        ph3 = k_unit * (X + Z)
        ux = U0 * (-inv_s2 * np.cos(ph1) - np.sin(ph2) + inv_s2 * np.cos(ph3))
        uy = U0 * (inv_s2 * np.cos(ph1) - inv_s2 * np.cos(ph2) - np.sin(ph3))
        uz = U0 * (-np.sin(ph1) + inv_s2 * np.cos(ph2) - inv_s2 * np.cos(ph3))
        u = np.stack([ux, uy, uz], axis=0)

        freq = np.fft.fftfreq(N, d=L_box / N) * (2.0 * math.pi)
        KX, KY, KZ = np.meshgrid(freq, freq, freq, indexing="ij")
        n_int = np.fft.fftfreq(N, d=1.0 / N)
        NX, NY, NZ = np.meshgrid(n_int, n_int, n_int, indexing="ij")
        dealias = (np.abs(NX) < N / 3.0) & (np.abs(NY) < N / 3.0) & (np.abs(NZ) < N / 3.0)
        return u, (KX, KY, KZ), dealias

    def run_viscous_ns_beltrami(N: int, dt_ns: float) -> Dict[str, float]:
        u0, (KX, KY, KZ), dealias = build_beltrami_110(N)
        K2 = KX**2 + KY**2 + KZ**2
        K2_safe = np.where(K2 > 0.0, K2, 1.0)
        u_hat = np.fft.fftn(u0, axes=(1, 2, 3))
        n_tot = float(N ** 3)
        inv_n_tot_sq = 1.0 / (n_tot * n_tot)

        def curl_hat(uh: np.ndarray) -> np.ndarray:
            return np.stack([
                1j * (KY * uh[2] - KZ * uh[1]),
                1j * (KZ * uh[0] - KX * uh[2]),
                1j * (KX * uh[1] - KY * uh[0]),
            ], axis=0)

        def leray_proj(fh: np.ndarray) -> np.ndarray:
            k_dot_f = KX * fh[0] + KY * fh[1] + KZ * fh[2]
            coeff = np.where(K2 > 0.0, k_dot_f / K2_safe, 0.0)
            out = np.stack([fh[0] - KX * coeff, fh[1] - KY * coeff, fh[2] - KZ * coeff], axis=0)
            out[:, 0, 0, 0] = 0.0
            return out

        def ns_rhs(uh: np.ndarray) -> Tuple[np.ndarray, float, float]:
            wh = curl_hat(uh)
            u_r = np.fft.ifftn(uh, axes=(1, 2, 3)).real
            w_r = np.fft.ifftn(wh, axes=(1, 2, 3)).real
            # Lamb vector u x omega
            lamb = np.stack([
                u_r[1] * w_r[2] - u_r[2] * w_r[1],
                u_r[2] * w_r[0] - u_r[0] * w_r[2],
                u_r[0] * w_r[1] - u_r[1] * w_r[0],
            ], axis=0)
            lamb_hat = np.fft.fftn(lamb, axes=(1, 2, 3)) * dealias
            lamb_proj = leray_proj(lamb_hat)
            # Parseval L2/RMS norm of P_perp(u x omega) (avoids redundant ifftn)
            lamb_proj_rms = math.sqrt(float(np.sum(np.abs(lamb_proj) ** 2)) * inv_n_tot_sq)
            rhs_u = lamb_proj - nu_visc * K2 * uh
            # Viscous dissipation Phi_visc = nu < |omega|^2 > == 2 nu < S_ij S_ij >
            phi_enstrophy = float(nu_visc * np.sum(np.abs(wh) ** 2) * inv_n_tot_sq)
            return rhs_u, phi_enstrophy, lamb_proj_rms

        # Verify exact Beltrami eigenfunction, div=0, and 2*nu*<S^2> == nu*<|omega|^2> at t=0
        wh0 = curl_hat(u_hat)
        w0 = np.fft.ifftn(wh0, axes=(1, 2, 3)).real
        beltrami_err = float(np.max(np.abs(w0 - k_B * u0)))
        div_err = float(np.max(np.abs(np.fft.ifftn(1j * (KX * u_hat[0] + KY * u_hat[1] + KZ * u_hat[2])).real)))
        K_vec = [KX, KY, KZ]
        S2_mean = 0.0
        for i in range(3):
            for j in range(3):
                s_ij_hat = 0.5 * 1j * (K_vec[i] * u_hat[j] + K_vec[j] * u_hat[i])
                S2_mean += float(np.sum(np.abs(s_ij_hat) ** 2) * inv_n_tot_sq)
        phi_strain_0 = 2.0 * nu_visc * S2_mean
        phi_ens_0 = float(nu_visc * np.mean(np.sum(w0**2, axis=0)))
        strain_ens_err = abs(phi_strain_0 - phi_ens_0)

        E0 = float(0.5 * np.mean(np.sum(u0**2, axis=0)))
        rho_th = 0.0
        max_lamb_proj = 0.0
        max_e_cons_err = 0.0
        min_nec_pos = float("inf")

        n_steps = int(round(T_ns / dt_ns))
        assert abs(n_steps * dt_ns - T_ns) < 1e-12
        for _ in range(n_steps):
            k1_u, k1_th, lp1 = ns_rhs(u_hat)
            u_pred = u_hat + dt_ns * k1_u
            k2_u, k2_th, lp2 = ns_rhs(u_pred)
            u_hat = u_hat + 0.5 * dt_ns * (k1_u + k2_u)
            rho_th = rho_th + 0.5 * dt_ns * (k1_th + k2_th)
            max_lamb_proj = max(max_lamb_proj, lp1, lp2)
            rho_vort = float(0.5 * np.sum(np.abs(u_hat) ** 2) * inv_n_tot_sq)
            max_e_cons_err = max(max_e_cons_err, abs((rho_vort + rho_th) - E0))
            # NEC: (rho_vort + p_vort) + (rho_th + p_th) = 0 + (4/3) rho_th
            nec = (rho_vort - rho_vort) + (rho_th + rho_th / 3.0)
            min_nec_pos = min(min_nec_pos, nec)

        E_exact = E0 * math.exp(-2.0 * nu_visc * k_B_sq * T_ns)
        E_fin = float(0.5 * np.sum(np.abs(u_hat) ** 2) * inv_n_tot_sq)
        return {
            "N": N,
            "dt": dt_ns,
            "E0": E0,
            "E_fin": E_fin,
            "E_exact": E_exact,
            "E_err": abs(E_fin - E_exact),
            "rho_th_fin": rho_th,
            "max_e_cons_err": max_e_cons_err,
            "max_lamb_proj": max_lamb_proj,
            "beltrami_err": beltrami_err,
            "div_err": div_err,
            "strain_ens_err": strain_ens_err,
            "nec_fin": (4.0 / 3.0) * rho_th,
            "min_nec_pos": min_nec_pos,
        }

    # 3 spatial grids N in {12, 16, 24} at dt=0.004 + 3-timestep RK2 convergence on N=16
    ns_grids = {N: run_viscous_ns_beltrami(N, 0.004) for N in (12, 16, 24)}
    ns_dt_016 = run_viscous_ns_beltrami(16, 0.016)
    ns_dt_008 = run_viscous_ns_beltrami(16, 0.008)
    ns_dt_004 = ns_grids[16]
    p_rk2_ns_1 = math.log2(ns_dt_016["E_err"] / ns_dt_008["E_err"])
    p_rk2_ns_2 = math.log2(ns_dt_008["E_err"] / ns_dt_004["E_err"])

    for N, d in ns_grids.items():
        assert d["beltrami_err"] < 1e-14
        assert d["div_err"] < 1e-14
        assert d["strain_ens_err"] < 1e-14
        assert d["max_lamb_proj"] < 1e-15, f"N={N}: Lamb proj={d['max_lamb_proj']}"
        assert d["max_e_cons_err"] < 1e-12, f"N={N}: energy cons err={d['max_e_cons_err']}"
        assert d["min_nec_pos"] > 0.0
    assert 1.98 <= p_rk2_ns_1 <= 2.02
    assert 1.98 <= p_rk2_ns_2 <= 2.02
    spatial_drift_12_24 = abs(ns_grids[12]["E_fin"] - ns_grids[24]["E_fin"])
    assert spatial_drift_12_24 < 1e-14

    print("\n[1.3 3-Grid 3D Periodic [0,4)^3 Viscous NS <110> Beltrami Spin-Down & NEC]")
    print("  N   | max|P_perp(u x w)| | |E_kin - E_ex| | max|E_tot - E0| | NEC (4/3 rho_th)")
    print("  ----+--------------------+----------------+-----------------+-----------------")
    for N in (12, 16, 24):
        d = ns_grids[N]
        print(
            f"  {N:2d}^3| {d['max_lamb_proj']:18.3e} | {d['E_err']:14.3e} |"
            f" {d['max_e_cons_err']:15.3e} | {d['nec_fin']:15.6e}"
        )
    print(f"  RK2 timestep order (dt=0.016->0.008->0.004): p1 = {p_rk2_ns_1:.4f}, p2 = {p_rk2_ns_2:.4f}")
    print(f"  2*nu*<S^2> == nu*<|omega|^2> err (N=24)    : {ns_grids[24]['strain_ens_err']:.3e}")
    print(f"  Spatial spectral drift 12^3 <-> 24^3       : {spatial_drift_12_24:.3e}")
    print("  Scope disclosure: <110> Beltrami has u x omega === 0 (single-eigenmode viscous decay,")
    print("  spectrally exact across N=12,16,24) matched to L0.4.2 cell-reformation p_vort = -rho_vort;")
    print("  non-Beltrami (u x omega != 0) turbulent collar-drive DNS remains open in L0.4.9_OPEN.")

    return {
        "bank_err": bank_err,
        "c_is_bank_sq": c_is_bank_sq,
        "max_re_eig_bank": max_re_eig,
        "p_rk4_tr": p_rk4_tr,
        "p_rk4_fin": p_rk4_fin,
        "max_bianchi": rk_0125["max_bianchi"],
        "max_c_is_q_sq": rk_0125["max_c_is_q_sq"],
        "min_nec_relax": rk_0125["min_nec_relax"],
        "min_q_ratio": min_q_ratio,
        "lam_final": rk_0125["lam_final"],
        "Pi_final": rk_0125["Pi_final"],
        "S_ent_final": rk_0125["S_ent_final"],
        "p_rk2_ns": p_rk2_ns_2,
        "ns_max_e_cons_err": max(d["max_e_cons_err"] for d in ns_grids.values()),
        "ns_max_lamb_proj": max(d["max_lamb_proj"] for d in ns_grids.values()),
        "ns_spatial_drift_12_24": spatial_drift_12_24,
        "ns_strain_ens_err_24": ns_grids[24]["strain_ens_err"],
    }


# =============================================================================
# SECTION 2: L6.1.8 (CERTIFIED_BU) + NG-IV.45
#   2.1 Exact 16x16 4D Minkowski Rarita-Schwinger Spin-Projector Completeness & NG-IV.45
#   2.2 Pascalutsa-Tjon Consistent Doubly Transverse Spin-3/2 Coupling & Polarizability Decoupling
# =============================================================================

def _dirac_gamma_minkowski() -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    g_metric = np.diag([1.0, -1.0, -1.0, -1.0])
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
    gam_lo = [g_metric[mu, mu] * gam_up[mu] for mu in range(4)]
    gam5 = 1j * (gam_up[0] @ gam_up[1] @ gam_up[2] @ gam_up[3])
    return gam_up, gam_lo, gam5, g_metric


def _levi_civita_4d() -> np.ndarray:
    eps = np.zeros((4, 4, 4, 4), dtype=float)
    for perm in permutations(range(4)):
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        eps[perm] = 1.0 if inv % 2 == 0 else -1.0
    return eps


def build_rs_projectors_16(p4: np.ndarray) -> Dict[str, np.ndarray]:
    """Build exact 16x16 covariant 4D Minkowski Rarita-Schwinger spin projectors
    (P^{(3/2)}, P^{(1/2)}_{11}, P^{(1/2)}_{22}, P^{(1/2)}_{12}, P^{(1/2)}_{21})
    in mixed-index representation A^mu_nu on C^4_Lor (x) C^4_Dirac."""
    gam_up, gam_lo, _, g = _dirac_gamma_minkowski()
    p = np.asarray(p4, dtype=float)
    p_lo = g @ p
    p2 = float(np.dot(p, p_lo))
    assert p2 > 0.0, "Requires timelike p^2 > 0"
    p_slash = sum(p_lo[mu] * gam_up[mu] for mu in range(4))
    gam_perp_up = [gam_up[mu] - (p[mu] / p2) * p_slash for mu in range(4)]
    gam_perp_lo = [gam_lo[nu] - (p_lo[nu] / p2) * p_slash for nu in range(4)]

    i4 = np.eye(4, dtype=complex)
    P32 = np.zeros((16, 16), dtype=complex)
    P11 = np.zeros((16, 16), dtype=complex)
    P22 = np.zeros((16, 16), dtype=complex)
    P12 = np.zeros((16, 16), dtype=complex)
    P21 = np.zeros((16, 16), dtype=complex)

    inv_s3_p2 = 1.0 / (math.sqrt(3.0) * p2)
    for mu in range(4):
        for nu in range(4):
            sl_m = slice(4 * mu, 4 * (mu + 1))
            sl_n = slice(4 * nu, 4 * (nu + 1))
            om_mn = (p[mu] * p_lo[nu]) / p2
            th_mn = (1.0 if mu == nu else 0.0) - om_mn
            b11 = (1.0 / 3.0) * (gam_perp_up[mu] @ gam_perp_lo[nu])
            P32[sl_m, sl_n] = th_mn * i4 - b11
            P11[sl_m, sl_n] = b11
            P22[sl_m, sl_n] = om_mn * i4
            P12[sl_m, sl_n] = inv_s3_p2 * (gam_perp_up[mu] @ p_slash) * p_lo[nu]
            P21[sl_m, sl_n] = inv_s3_p2 * p[mu] * (p_slash @ gam_perp_lo[nu])
    return {"P32": P32, "P11": P11, "P22": P22, "P12": P12, "P21": P21}


def section2_rarita_schwinger_decoupling_and_nogo() -> Dict[str, object]:
    print("\n" + "=" * 84)
    print("SECTION 2: L6.1.8 (CERTIFIED_BU) + NG-IV.45 — 16x16 RARITA-SCHWINGER")
    print("           PROJECTORS, PASCALUTSA-TJON COUPLING, & DELTA(1232) DECOUPLING")
    print("=" * 84)

    # -------------------------------------------------------------------------
    # 2.1 Symbolic 16x16 Projector Completeness, RS Propagator & Double Transversality
    # -------------------------------------------------------------------------
    E_s, pz_s, M_s = sp.symbols("E p_z M", positive=True)
    p2_s = E_s**2 - pz_s**2
    g_s = sp.diag(1, -1, -1, -1)
    p_up_s = [E_s, sp.Integer(0), sp.Integer(0), pz_s]
    p_lo_s = [g_s[i, i] * p_up_s[i] for i in range(4)]

    # Symbolic Dirac gamma matrices
    I2s = sp.eye(2)
    Z2s = sp.zeros(2, 2)
    sxs = sp.Matrix([[0, 1], [1, 0]])
    sys_ = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    szs = sp.Matrix([[1, 0], [0, -1]])
    gup_s = [
        sp.BlockMatrix([[I2s, Z2s], [Z2s, -I2s]]).as_explicit(),
        sp.BlockMatrix([[Z2s, sxs], [-sxs, Z2s]]).as_explicit(),
        sp.BlockMatrix([[Z2s, sys_], [-sys_, Z2s]]).as_explicit(),
        sp.BlockMatrix([[Z2s, szs], [-szs, Z2s]]).as_explicit(),
    ]
    glo_s = [g_s[mu, mu] * gup_s[mu] for mu in range(4)]
    g5_s = sp.I * gup_s[0] * gup_s[1] * gup_s[2] * gup_s[3]
    psl_s = sum((p_lo_s[mu] * gup_s[mu] for mu in range(4)), sp.zeros(4, 4))
    gp_up_s = [gup_s[mu] - (p_up_s[mu] / p2_s) * psl_s for mu in range(4)]
    gp_lo_s = [glo_s[nu] - (p_lo_s[nu] / p2_s) * psl_s for nu in range(4)]

    def _blk16(fn) -> sp.Matrix:
        rows = []
        for mu in range(4):
            rows.append([fn(mu, nu) for nu in range(4)])
        return sp.BlockMatrix(rows).as_explicit()

    I4s = sp.eye(4)
    # Build denominator-cleared polynomial matrices (3*p2_s * P_i) for instant (< 0.2s) exact SymPy checks:
    gp_up_poly = [p2_s * gup_s[mu] - p_up_s[mu] * psl_s for mu in range(4)]
    gp_lo_poly = [p2_s * glo_s[nu] - p_lo_s[nu] * psl_s for nu in range(4)]

    # 3*p2_s * P11 = (1/p2_s) * gp_up_poly * gp_lo_poly -> keep 3*p2_s^2 * P_i pure polynomials!
    P11_p = _blk16(lambda mu, nu: gp_up_poly[mu] * gp_lo_poly[nu])          # = 3 * p2^2 * P11
    P22_p = _blk16(lambda mu, nu: 3 * p2_s * p_up_s[mu] * p_lo_s[nu] * I4s) # = 3 * p2^2 * P22
    P32_p = 3 * p2_s**2 * sp.eye(16) - P11_p - P22_p                        # = 3 * p2^2 * P32
    Q12_p = _blk16(lambda mu, nu: gp_up_poly[mu] * psl_s * p_lo_s[nu])      # = 3 * p2^2 * (P12 / sqrt(3))
    Q21_p = _blk16(lambda mu, nu: p_up_s[mu] * psl_s * gp_lo_poly[nu])      # = 3 * p2^2 * (P21 / sqrt(3))

    # Exact symbolic completeness, orthogonality, & traces (0 SymPy res, pure polynomial):
    comp_res = (P32_p + P11_p + P22_p - 3 * p2_s**2 * sp.eye(16)).applyfunc(sp.expand)
    assert comp_res == sp.zeros(16, 16)
    tr_32_s = sp.cancel(sp.expand(P32_p.trace()) / (3 * p2_s**2))
    tr_11_s = sp.cancel(sp.expand(P11_p.trace()) / (3 * p2_s**2))
    tr_22_s = sp.cancel(sp.expand(P22_p.trace()) / (3 * p2_s**2))
    assert tr_32_s == 8 and tr_11_s == 4 and tr_22_s == 4

    # Exact symbolic RS free kinetic operator D^mu_nu(p) and denominator-cleared propagator S_RS^mu_nu(p):
    # D^mu_nu(p) = (p_slash - M) delta^mu_nu - (gamma^mu p_nu + p^mu gamma_nu) + gamma^mu (p_slash + M) gamma_nu
    D_rs_s = _blk16(
        lambda mu, nu: (psl_s - M_s * I4s) * (1 if mu == nu else 0)
        - (gup_s[mu] * p_lo_s[nu] + p_up_s[mu] * glo_s[nu])
        + gup_s[mu] * (psl_s + M_s * I4s) * glo_s[nu]
    )
    psl_block = _blk16(lambda mu, nu: psl_s if mu == nu else sp.zeros(4, 4))
    M_block = M_s * sp.eye(16)
    # Exact RS propagator (ZERO P11 term!!):
    #   S_RS = ((psl + M)/(p^2 - M^2)) P32 - (2/(3 M^2)) (psl + M) P22 + (1/(sqrt(3) M)) (P12 + P21)
    # Multiply through by common polynomial denominator denom = 3 * M^2 * p2^2 * (p2 - M^2):
    denom_rs = 3 * M_s**2 * p2_s**2 * (p2_s - M_s**2)
    S_rs_poly = (
        M_s**2 * (psl_block + M_block) * P32_p
        - sp.Rational(2, 3) * (p2_s - M_s**2) * (psl_block + M_block) * P22_p
        + M_s * (p2_s - M_s**2) * (Q12_p + Q21_p)
    )
    rs_inv_res = (D_rs_s * S_rs_poly - denom_rs * sp.eye(16)).applyfunc(sp.expand)
    assert rs_inv_res == sp.zeros(16, 16), "RS propagator identity D_rs * S_rs = I_16 failed"

    # Symbolic Pascalutsa-Tjon double transversality on arbitrary symbolic 4-vectors (p_D, q):
    pD_s = sp.symbols("pD0:4", real=True)
    q_s = sp.symbols("q0:4", real=True)
    eps4 = _levi_civita_4d()
    # M^PT_{mu nu}(pD, q) = eps_{mu nu alpha beta} pD^alpha q^beta * gamma_5
    M_PT_sym = [[sp.Integer(0) for _ in range(4)] for _ in range(4)]
    for mu in range(4):
        for nu in range(4):
            val = sp.Integer(0)
            for a in range(4):
                for b in range(4):
                    if eps4[mu, nu, a, b] != 0.0:
                        val += int(eps4[mu, nu, a, b]) * pD_s[a] * q_s[b]
            M_PT_sym[mu][nu] = sp.expand(val)
    # Check pD^mu M^PT_{mu nu} === 0 and q^nu M^PT_{mu nu} === 0 identically!
    for nu in range(4):
        assert sp.simplify(sum(pD_s[mu] * M_PT_sym[mu][nu] for mu in range(4))) == 0
    for mu in range(4):
        assert sp.simplify(sum(q_s[nu] * M_PT_sym[mu][nu] for nu in range(4))) == 0

    # -------------------------------------------------------------------------
    # Numerical 10-Sample Timelike Verification (< 1e-14) + NG-IV.45 + Pascalutsa-Tjon
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(170618)
    gam_up, gam_lo, gam5, g_metric = _dirac_gamma_minkowski()
    I16 = np.eye(16, dtype=complex)
    Gamma_naive_16 = np.kron(np.eye(4, dtype=complex), gam5)  # g^mu_nu * gamma_5

    max_bank_err = 0.0
    max_comp_err = 0.0
    max_orth_err = 0.0
    max_idem_err = 0.0
    max_tr_err = 0.0
    max_p_constr_err = 0.0
    max_g_constr_err = 0.0
    min_naive_p_norm = float("inf")
    min_naive_p12_norm = float("inf")
    max_pt_em_ward = 0.0
    max_pt_rs_ward = 0.0
    max_pt_p22_err = 0.0
    max_pt_p12_err = 0.0
    max_pt_prop_spin12_leak = 0.0

    for _ in range(10):
        # Random timelike 4-momentum p_Delta (on-shell or off-shell p^2 > 0) and arbitrary q
        mass = rng.uniform(0.8, 2.0)
        p_vec = rng.uniform(-1.2, 1.2, size=3)
        p4 = np.array([math.sqrt(mass**2 + float(np.dot(p_vec, p_vec))), p_vec[0], p_vec[1], p_vec[2]])
        q4 = rng.uniform(-1.5, 1.5, size=4)

        projs = build_rs_projectors_16(p4)
        P32, P11, P22, P12, P21 = projs["P32"], projs["P11"], projs["P22"], projs["P12"], projs["P21"]

        # Cross-check against operator_bank.rarita_schwinger_spin32_proj_16(p4)
        P32_bank = rarita_schwinger_spin32_proj_16(p4)
        max_bank_err = max(max_bank_err, float(np.max(np.abs(P32 - P32_bank))))

        # Completeness, idempotency, orthogonality, intertwiner algebra
        max_comp_err = max(max_comp_err, float(np.max(np.abs(P32 + P11 + P22 - I16))))
        for P in (P32, P11, P22):
            max_idem_err = max(max_idem_err, float(np.max(np.abs(P @ P - P))))
        for A, B in ((P32, P11), (P32, P22), (P11, P22), (P32, P12), (P21, P32), (P12, P12), (P21, P21)):
            max_orth_err = max(max_orth_err, float(np.max(np.abs(A @ B))))
        max_orth_err = max(max_orth_err, float(np.max(np.abs(P12 @ P21 - P11))))
        max_orth_err = max(max_orth_err, float(np.max(np.abs(P21 @ P12 - P22))))

        # Exact traces (8, 4, 4)
        max_tr_err = max(
            max_tr_err,
            abs(np.trace(P32) - 8.0),
            abs(np.trace(P11) - 4.0),
            abs(np.trace(P22) - 4.0),
        )

        # Exact constraints: p_mu P^{(3/2) mu}_nu = 0 and gamma_mu P^{(3/2) mu}_nu = 0
        p_lo = g_metric @ p4
        for nu in range(4):
            p_cont = sum(p_lo[mu] * P32[4 * mu : 4 * (mu + 1), 4 * nu : 4 * (nu + 1)] for mu in range(4))
            g_cont = sum(gam_lo[mu] @ P32[4 * mu : 4 * (mu + 1), 4 * nu : 4 * (nu + 1)] for mu in range(4))
            max_p_constr_err = max(max_p_constr_err, float(np.max(np.abs(p_cont))))
            max_g_constr_err = max(max_g_constr_err, float(np.max(np.abs(g_cont))))

        # NG-IV.45: Naive contact vertex Gamma^naive_{mu nu} = g_{mu nu} gamma_5
        p_naive_blocks = [p_lo[nu] * gam5 for nu in range(4)]
        naive_p_norm = float(math.sqrt(sum(float(np.linalg.norm(b, "fro") ** 2) for b in p_naive_blocks)))
        naive_p12_norm = float(np.linalg.norm((P11 + P22) @ Gamma_naive_16, "fro"))
        min_naive_p_norm = min(min_naive_p_norm, naive_p_norm)
        min_naive_p12_norm = min(min_naive_p12_norm, naive_p12_norm)

        # Pascalutsa-Tjon doubly transverse vertex M^PT_{mu nu} = eps_{mu nu a b} p^a q^b gamma_5
        M_pt_lo = np.einsum("mnab,a,b->mn", eps4, p4, q4)
        # Mixed index (M^PT)^mu_nu = g^{mu rho} M^PT_{rho nu} * gamma_5 (16x16 matrix)
        M_pt_mix_4 = g_metric @ M_pt_lo
        M_pt_16 = np.kron(M_pt_mix_4.astype(complex), gam5)

        # EM Ward: q^nu M^PT_{mu nu} === 0; RS Ward: p^mu M^PT_{mu nu} === 0
        em_ward = np.einsum("n,mn->m", q4, M_pt_lo)
        rs_ward = np.einsum("m,mn->n", p4, M_pt_lo)
        max_pt_em_ward = max(max_pt_em_ward, float(np.max(np.abs(em_ward))))
        max_pt_rs_ward = max(max_pt_rs_ward, float(np.max(np.abs(rs_ward))))
        max_pt_p22_err = max(max_pt_p22_err, float(np.max(np.abs(P22 @ M_pt_16))))
        max_pt_p12_err = max(max_pt_p12_err, float(np.max(np.abs(P12 @ M_pt_16))))

        # Verify full RS propagator spin-1/2 decoupling: M_left @ S_RS^{spin-1/2}(p) @ M^PT(p, q) === 0!
        M_res = 1.232
        p_slash = sum(p_lo[mu] * gam_up[mu] for mu in range(4))
        psl_16 = np.kron(np.eye(4, dtype=complex), p_slash)
        S_rs_spin12 = (
            -(2.0 / (3.0 * M_res**2)) * (psl_16 + M_res * I16) @ P22
            + (1.0 / (math.sqrt(3.0) * M_res)) * (P12 + P21)
        )
        # Left vertex (M_pt_p)_{alpha mu} contracts with upper index mu of S_RS^mu_nu; obeys (M_left @ p4) === 0!
        q4_p = rng.uniform(-1.5, 1.5, size=4)
        M_pt_p_lo = np.einsum("mnab,a,b->mn", eps4, p4, q4_p)
        M_pt_left_16 = np.kron(M_pt_p_lo.T.astype(complex), gam5)
        spin12_sand = M_pt_left_16 @ S_rs_spin12 @ M_pt_16
        max_pt_prop_spin12_leak = max(max_pt_prop_spin12_leak, float(np.max(np.abs(spin12_sand))))

    assert max_bank_err < 1e-14
    assert max_comp_err < 1e-14
    assert max_orth_err < 1e-14
    assert max_idem_err < 1e-14
    assert max_tr_err < 1e-14
    assert max_p_constr_err < 1e-14
    assert max_g_constr_err < 1e-14
    assert min_naive_p_norm > 1.0
    assert min_naive_p12_norm > 1.0
    assert max_pt_em_ward < 1e-14
    assert max_pt_rs_ward < 1e-14
    assert max_pt_p22_err < 1e-14
    assert max_pt_p12_err < 1e-14
    assert max_pt_prop_spin12_leak < 1e-14

    # -------------------------------------------------------------------------
    # 2.2 Heavy-Resonance Appelquist-Carazzone Polarizability Decoupling (M_Delta = 1232 MeV)
    # -------------------------------------------------------------------------
    alpha = 1.0 / 137.035999084
    m_e = 0.51099895000     # MeV
    m_mu = 105.6583755      # MeV
    M_N = 938.27208816      # MeV
    M_Delta = 1232.0        # MeV
    hbar_c = 197.3269804    # MeV * fm
    MeV_to_Hz = 2.417989242e20

    r_e2 = (m_e / M_Delta) ** 2
    r_e4 = (m_e / M_Delta) ** 4
    r_mu2 = (m_mu / M_Delta) ** 2
    r_mu4 = (m_mu / M_Delta) ** 4

    # (a) 2-loop baryon-pair HVP with dipole form-factor suppression F_D(4 M_Delta^2)^2, Lambda_D^2 = 0.71 GeV^2:
    #     Appelquist-Carazzone exact heavy-mass limit: C_2^VP(m_l / M_Delta) = (1/45) (m_l / M_Delta)^2
    Lambda_D_MeV = math.sqrt(0.71) * 1000.0
    F_dipole_sq_thr = (1.0 + 4.0 * M_Delta**2 / Lambda_D_MeV**2) ** (-4)
    da_e_vp_bare_ac = ((alpha / math.pi) ** 2) * (1.0 / 45.0) * r_e2
    da_e_vp_dipole = da_e_vp_bare_ac * F_dipole_sq_thr
    da_mu_vp_dipole = ((alpha / math.pi) ** 2) * (1.0 / 45.0) * r_mu2 * F_dipole_sq_thr

    # (b) 3-loop N-Delta magnetic-dipole polarizability HLbL / Euler-Heisenberg decoupling:
    #     Dim-8 (F^4 / M_Delta^4) induced polarizability: O((alpha/pi)^3 * (1/45) * (m_l/M_Delta)^2) & (m_l/M_Delta)^4
    da_e_hlbl_pol_sq = ((alpha / math.pi) ** 3) * (1.0 / 45.0) * r_e2 * math.log(M_Delta / m_e)
    da_mu_hlbl_pol_sq = ((alpha / math.pi) ** 3) * (1.0 / 45.0) * r_mu2 * math.log(M_Delta / m_mu)
    da_e_dim8_pol = ((alpha / math.pi) ** 3) * r_e4
    da_mu_dim8_pol = ((alpha / math.pi) ** 3) * r_mu4

    # (c) Hydrogen 2S Lamb shift from Delta(1232) magnetic polarizability beta_M^(Delta) = 7e-4 fm^3
    #     (Khriplovich-Sen'kov 1998 / Pachucki 1999 leading-log two-photon exchange formula):
    #     Delta E_pol(2S, Delta) = +alpha * m_e * beta_M^(Delta) * |psi_2S(0)|^2 * ln((M_Delta - M_N)/m_e)
    beta_M_Delta_fm3 = 7.0e-4
    beta_M_Delta_MeV = beta_M_Delta_fm3 / (hbar_c ** 3)
    psi_2S_sq = ((alpha * m_e) ** 3) / (8.0 * math.pi)
    dE_Lamb_2S_Delta_MeV = alpha * m_e * beta_M_Delta_MeV * psi_2S_sq * math.log((M_Delta - M_N) / m_e)
    dnu_Lamb_2S_Delta_Hz = dE_Lamb_2S_Delta_MeV * MeV_to_Hz
    dnu_Lamb_2S_Delta_kHz = dnu_Lamb_2S_Delta_Hz * 1e-3

    assert da_e_vp_dipole < 1e-14
    assert da_e_hlbl_pol_sq < 1e-14
    assert da_e_dim8_pol < 1e-14
    assert abs(dnu_Lamb_2S_Delta_kHz) < 0.01  # << 1 kHz!

    print("[2.1 16x16 Rarita-Schwinger Spin-Projector Completeness & NG-IV.45]")
    print(f"  SymPy completeness / traces         : P32+P11+P22=I_16 (0 res), Tr=({tr_32_s},{tr_11_s},{tr_22_s})")
    print(f"  SymPy exact RS inverse D_rs*S_rs=I  : PASS (0 res, ZERO P11 term in S_rs)")
    print(f"  10-sample operator_bank P32 err     : {max_bank_err:.3e} (< 1e-14)")
    print(f"  10-sample comp/orth/idem/tr max err : {max(max_comp_err, max_orth_err, max_idem_err, max_tr_err):.3e}")
    print(f"  10-sample p_mu P32, gam_mu P32 err  : {max_p_constr_err:.3e}, {max_g_constr_err:.3e}")
    print(f"  NG-IV.45 naive min ||p.G||_F        : {min_naive_p_norm:.4f} > 1.0  (FAILS RS gauge inv)")
    print(f"  NG-IV.45 naive min ||P^(1/2).G||_F  : {min_naive_p12_norm:.4f} > 1.0  (excites spin-1/2 ghosts)")

    print("\n[2.2 Pascalutsa-Tjon Consistent Spin-3/2 Coupling & Delta(1232) Decoupling]")
    print(f"  SymPy double transversality         : q^nu M^PT=0 & p_D^mu M^PT=0 (0 res)")
    print(f"  10-sample EM / RS Ward err          : {max_pt_em_ward:.3e}, {max_pt_rs_ward:.3e} (< 1e-14)")
    print(f"  10-sample P^(1/2)_22.M^PT / P12.M^PT: {max_pt_p22_err:.3e}, {max_pt_p12_err:.3e} (note P^(1/2)_11.M^PT != 0, absent from S_RS)")
    print(f"  10-sample M^PT.S_RS^(1/2).M^PT leak : {max_pt_prop_spin12_leak:.3e} (full off-shell spin-1/2 sandwich vanishes!)")
    print(f"  (m_e/M_Delta)^2, (m_e/M_Delta)^4    : {r_e2:.4e}, {r_e4:.4e}")
    print(f"  |Delta a_e^(VP, dipole Delta)|      : {da_e_vp_dipole:.3e}  (mu: {da_mu_vp_dipole:.3e}) << 1e-14")
    print(f"  |Delta a_e^(3L pol, Delta)|         : {da_e_hlbl_pol_sq:.3e}  (mu: {da_mu_hlbl_pol_sq:.3e}) << 1e-14")
    print(f"  |Delta a_e^(dim-8 F^4/M_D^4)|       : {da_e_dim8_pol:.3e}  (mu: {da_mu_dim8_pol:.3e}) << 1e-14")
    print(f"  |Delta nu_Lamb^(2S, e, Delta)|      : {dnu_Lamb_2S_Delta_Hz:.4f} Hz = {dnu_Lamb_2S_Delta_kHz:.6f} kHz << 1 kHz")

    return {
        "max_bank_err": max_bank_err,
        "max_proj_alg_err": max(max_comp_err, max_orth_err, max_idem_err, max_tr_err),
        "max_p_constr_err": max_p_constr_err,
        "max_g_constr_err": max_g_constr_err,
        "min_naive_p_norm": min_naive_p_norm,
        "min_naive_p12_norm": min_naive_p12_norm,
        "max_pt_em_ward": max_pt_em_ward,
        "max_pt_rs_ward": max_pt_rs_ward,
        "max_pt_p22_err": max_pt_p22_err,
        "max_pt_p12_err": max_pt_p12_err,
        "max_pt_prop_spin12_leak": max_pt_prop_spin12_leak,
        "da_e_vp_dipole": da_e_vp_dipole,
        "da_e_hlbl_pol_sq": da_e_hlbl_pol_sq,
        "da_e_dim8_pol": da_e_dim8_pol,
        "dnu_Lamb_2S_Delta_Hz": dnu_Lamb_2S_Delta_Hz,
        "dnu_Lamb_2S_Delta_kHz": dnu_Lamb_2S_Delta_kHz,
    }


# =============================================================================
# SECTION 3: L6.4.7 (CONDITIONAL_EFT, INHERITED_CONSEQUENCE)
#   3.1 2-Grid (96 -> 144) Dispersive HVP a_mu^{HVP,LO} + Exact Leptonic e+e- Cross-Check
#   3.2 Exact SymPy N_c = 3 WZW pi^0 -> gamma* gamma* Anomaly & 2-Grid Positive Pion-Pole HLbL
# =============================================================================

def bdr_kernel_k2(r: np.ndarray) -> np.ndarray:
    """Exact cancellation-free Brodsky-de Rafael / Bouchiat-Michel 1-loop dispersion kernel:
      K^{(2)}(r) = int_0^1 dx x^2 (1 - x) / (x^2 + (1 - x) r),   r = s / m_l^2 > 0.
    Uses exact closed form for r < 4, exact cancellation-free 2-panel Gauss-Legendre on
    y = 1 - x for 4 <= r < 200, and exact 9-term large-r asymptotic expansion in u = 1/r
    for r >= 200 (relative accuracy < 1e-15).
    """
    r_arr = np.asarray(r, dtype=float)
    out = np.empty_like(r_arr)

    # Branch 1: 0 < r < 4 - 1e-7
    m_lo = r_arr < (4.0 - 1e-7)
    if np.any(m_lo):
        rl = r_arr[m_lo]
        sq = np.sqrt(rl * (4.0 - rl))
        a = 0.5 * sq
        ang = np.arctan((1.0 - 0.5 * rl) / a) + np.arctan((0.5 * rl) / a)
        out[m_lo] = (
            0.5 - rl
            + 0.5 * rl * (rl - 2.0) * np.log(rl)
            - (rl * (rl * rl - 4.0 * rl + 2.0) / sq) * ang
        )

    # Branch 2: |r - 4| <= 1e-7 or 4 <= r < 200 -> exact cancellation-free 2-panel GL on y = 1 - x:
    #   Panel A: y in [0, 1/r],  Panel B: ln(y) in [ln(1/r), 0]
    #   Zero subtraction cancellation and < 1e-15 relative accuracy across [4, 200].
    m_mid = (r_arr >= (4.0 - 1e-7)) & (r_arr < 200.0)
    if np.any(m_mid):
        rm = r_arr[m_mid][:, None]
        u24, w24 = leggauss(24)
        s01 = 0.5 * (u24 + 1.0)
        ws01 = 0.5 * w24
        # Panel A: y = s01 / r, dy = ws01 / r
        yA = s01 / rm
        intA = np.sum((ws01 / rm) * ((1.0 - yA) ** 2 * yA) / ((1.0 - yA) ** 2 + rm * yA), axis=1)
        # Panel B: ln(y) = (1 - s01) * ln(1/r) = -(1 - s01) * ln(r), dy = y * ln(r) * ws01
        ln_r = np.log(rm)
        yB = np.exp(-(1.0 - s01) * ln_r)
        intB = np.sum((ws01 * ln_r * yB) * ((1.0 - yB) ** 2 * yB) / ((1.0 - yB) ** 2 + rm * yB), axis=1)
        out[m_mid] = intA + intB

    # Branch 3: r >= 200 -> exact cancellation-free 9-term asymptotic expansion in u = 1/r (<= 0.005):
    # (4*u)^9 <= 5e-16 -> full IEEE-754 double precision (< 1e-15 relative error).
    m_hi = r_arr >= 200.0
    if np.any(m_hi):
        rh = r_arr[m_hi]
        u = 1.0 / rh
        L = np.log(rh)
        out[m_hi] = (
            u * (1.0 / 3.0)
            + (u**2) * (25.0 / 12.0 - L)
            + (u**3) * (97.0 / 10.0 - 6.0 * L)
            + (u**4) * (208.0 / 5.0 - 28.0 * L)
            + (u**5) * (3608.0 / 21.0 - 120.0 * L)
            + (u**6) * (38953.0 / 56.0 - 495.0 * L)
            + (u**7) * (501197.0 / 180.0 - 2002.0 * L)
            + (u**8) * (498194.0 / 45.0 - 8008.0 * L)
            + (u**9) * (16877236.0 / 385.0 - 31824.0 * L)
        )
    return out


def _composite_gl(a: float, b: float, n_nodes: int) -> Tuple[np.ndarray, np.ndarray]:
    u, w = leggauss(n_nodes)
    x = 0.5 * (b - a) * u + 0.5 * (a + b)
    wx = 0.5 * (b - a) * w
    return x, wx


def section3_dispersive_hvp_and_wzw_pion_hlbl() -> Dict[str, object]:
    print("\n" + "=" * 84)
    print("SECTION 3: L6.4.7 (CONDITIONAL_EFT, INHERITED_CONSEQUENCE) — 2-GRID")
    print("           DISPERSIVE HVP & N_c=3 WZW PION-POLE HLbL BENCHMARK")
    print("=" * 84)

    # -------------------------------------------------------------------------
    # 3.1 Verify BDR Kernel K^{(2)}(r) Asymptotics & Exact Leptonic C_2^VP Cross-Check
    # -------------------------------------------------------------------------
    # Verify exact large-r series of K^{(2)}(r) symbolically in SymPy (0 res)
    u_s = sp.Symbol("u", positive=True)
    L_s = sp.Symbol("L", real=True)  # L = ln(r) = -ln(u)
    # Using z = (1 - sqrt(1 - 4u)) / (1 + sqrt(1 - 4u)), exact K^{(2)}(1/u):
    beta_s = sp.sqrt(1 - 4 * u_s)
    # ln((1+beta)/(1-beta)) = ln((1+beta)^2 / (4u)) = L + 2 ln((1+beta)/2)
    r_s = 1 / u_s
    K_sym_hi = (
        sp.Rational(1, 2) - r_s
        + sp.Rational(1, 2) * r_s * (r_s - 2) * L_s
        - sp.Rational(1, 2) * ((r_s**2 - 4 * r_s + 2) / beta_s) * (L_s + 2 * sp.log((1 + beta_s) / 2))
    )
    K_series = sp.series(K_sym_hi, u_s, 0, 10).removeO()
    K_hardcoded = (
        sp.Rational(1, 3) * u_s
        + (sp.Rational(25, 12) - L_s) * u_s**2
        + (sp.Rational(97, 10) - 6 * L_s) * u_s**3
        + (sp.Rational(208, 5) - 28 * L_s) * u_s**4
        + (sp.Rational(3608, 21) - 120 * L_s) * u_s**5
        + (sp.Rational(38953, 56) - 495 * L_s) * u_s**6
        + (sp.Rational(501197, 180) - 2002 * L_s) * u_s**7
        + (sp.Rational(498194, 45) - 8008 * L_s) * u_s**8
        + (sp.Rational(16877236, 385) - 31824 * L_s) * u_s**9
    )
    res_k_series = sp.simplify(sp.expand(K_series - K_hardcoded))
    assert res_k_series == 0, f"BDR K^(2) large-r series mismatch: {res_k_series}"

    # Verify branch continuity & accuracy at r = 200 (and r = 199.999999) against 40-digit SymPy exact K^(2)
    r200 = sp.Float(200, 40)
    b200 = sp.sqrt(1 - 4 / r200)
    k_200_exact = float(
        (
            sp.Rational(1, 2) - r200
            + sp.Rational(1, 2) * r200 * (r200 - 2) * sp.log(r200)
            - sp.Rational(1, 2) * ((r200**2 - 4 * r200 + 2) / b200) * sp.log((1 + b200) / (1 - b200))
        ).evalf(30)
    )
    k_200_asym = float(bdr_kernel_k2(np.array([200.0]))[0])
    k_200_quad = float(bdr_kernel_k2(np.array([199.9999999999]))[0])
    k_200_rel_err = max(
        abs(k_200_asym - k_200_exact) / abs(k_200_exact),
        abs(k_200_quad - k_200_exact) / abs(k_200_exact),
    )
    assert k_200_rel_err < 1e-12, f"K^(2)(200) rel err={k_200_rel_err}"

    # Exact physical constants (PDG / CODATA 2018, GeV units)
    alpha = 1.0 / 137.035999084
    m_e = 0.00051099895000
    m_mu = 0.1056583755
    x_ratio = m_mu / m_e  # 206.7682830

    # Exact reference C_2^VP(x = m_mu / m_e) via Passera (2004) / Elend (1966) high-precision
    # SymPy/mpmath exact evaluation of the 1D x-y integral? Even faster: exact closed-form Elend
    # formula in terms of polylog Li_2!
    # Elend (1966) / Passera (2004, J. Phys. G 31, R75 Eq. (5)) for x = m_mu / m_e > 1 (y = 1/x < 1):
    # Wait: let's evaluate C_2^VP(x) directly in 50-digit mpmath on the smooth u-integral AND cross-check
    # with L6.4.6's 1.09425831... value!
    def c2_vp_leptonic_gl(n_total: int) -> float:
        # Integrate C_2^VP = (1/3) int_{4 m_e^2}^inf (ds/s) K^{(2)}(s/m_mu^2) sqrt(1 - 4m_e^2/s)(1 + 2m_e^2/s)
        # Split into 6 smooth panels (n_total // 6 nodes each: 96 -> 6x16, 144 -> 6x24):
        #   Panel 1: u = sqrt(1 - 4 m_e^2 / s) in [0, 1/sqrt(2)]  (s in [4 m_e^2, 8 m_e^2])
        #   Panels 2..5: y = ln(s) across [8 m_e^2, 400 m_e^2, 0.25 m_mu^2, 4 m_mu^2, 200 m_mu^2]
        #   Panel 6: inv_s = v^3 / (200 m_mu^2) for v in [0, 1] (removes inv_s*ln(inv_s) endpoint singularity)
        np6 = n_total // 6
        assert 6 * np6 == n_total
        s_thr = 4.0 * m_e * m_e
        s1 = 8.0 * m_e * m_e
        s_top = 200.0 * m_mu * m_mu

        # Panel 1: u = sqrt(1 - s_thr / s) -> (ds/s)*R = u^2*(3 - u^2)/(1 - u^2) du
        u, wu = _composite_gl(0.0, math.sqrt(1.0 - s_thr / s1), np6)
        s_p1 = s_thr / (1.0 - u * u)
        tot = float(np.sum(wu * (u * u * (3.0 - u * u) / (1.0 - u * u)) * bdr_kernel_k2(s_p1 / (m_mu * m_mu))))

        # Panels 2..5: smooth log-s intervals
        bounds = (s1, 400.0 * m_e * m_e, 0.25 * m_mu * m_mu, 4.0 * m_mu * m_mu, s_top)
        for sa, sb in zip(bounds[:-1], bounds[1:]):
            yv, wyv = _composite_gl(math.log(sa), math.log(sb), np6)
            sv = np.exp(yv)
            Rv = np.sqrt(1.0 - s_thr / sv) * (1.0 + 0.5 * s_thr / sv)
            tot += float(np.sum(wyv * Rv * bdr_kernel_k2(sv / (m_mu * m_mu))))

        # Panel 6: UV tail with v^3 substitution
        v6, wv6 = _composite_gl(0.0, 1.0, np6)
        inv_s = (v6 ** 3) / s_top
        s_p6 = 1.0 / inv_s
        R_p6 = np.sqrt(1.0 - s_thr * inv_s) * (1.0 + 0.5 * s_thr * inv_s)
        tot += float(np.sum((3.0 * wv6 / v6) * R_p6 * bdr_kernel_k2(s_p6 / (m_mu * m_mu))))

        return tot / 3.0

    c2_vp_96 = c2_vp_leptonic_gl(96)
    c2_vp_144 = c2_vp_leptonic_gl(144)
    c2_vp_240 = c2_vp_leptonic_gl(240)
    # Cross-check against exact Elend (1966) / Passera (2004) closed-form dilogarithm formula
    # (and L6.4.6's 1.09425831... at m_mu / m_e = 206.7682830):
    ys = sp.Float(m_e / m_mu, 35)
    ly = sp.log(ys)
    c2_vp_elend_exact = float(
        (
            -sp.Rational(25, 36) - ly / 3
            + ys**2 * (4 + 3 * ly)
            + ys**4 * (sp.pi**2 / 3 - 2 * ly * sp.log(1 / ys - ys) - sp.polylog(2, ys**2))
            + (ys / 2) * (1 - 5 * ys**2)
            * (sp.pi**2 / 2 - ly * sp.log((1 - ys) / (1 + ys)) - sp.polylog(2, ys) + sp.polylog(2, -ys))
        ).evalf(30)
    )
    c2_vp_drift_96_144 = abs(c2_vp_144 - c2_vp_96) / abs(c2_vp_144)
    c2_vp_err_vs_240 = abs(c2_vp_144 - c2_vp_240) / abs(c2_vp_240)
    c2_vp_err_vs_elend = abs(c2_vp_144 - c2_vp_elend_exact) / abs(c2_vp_elend_exact)
    a_mu_vp_e = c2_vp_144 * ((alpha / math.pi) ** 2)

    assert c2_vp_drift_96_144 < 1e-11, f"Leptonic 96->144 drift={c2_vp_drift_96_144}"
    assert c2_vp_err_vs_240 < 1e-12
    assert c2_vp_err_vs_elend < 1e-10, f"Elend exact rel err={c2_vp_err_vs_elend}"
    assert abs(c2_vp_144 - 1.09425831) < 1e-8

    # -------------------------------------------------------------------------
    # Hadronic HVP EFT Benchmark:
    #   (1) Analytic Unitary Gounaris-Sakurai rho(770) (I=1 pi+ pi- channel)
    #   (2) Narrow Breit-Wigner omega(782) & phi(1020)
    #   (3) N_c = 3 perturbative QCD continuum R_pQCD = N_c sum Q_q^2 (1 + alpha_s/pi)
    # -------------------------------------------------------------------------
    m_pi_ch = 0.13957039
    M_rho = 0.77526
    G_rho = 0.1474  # PDG neutral rho(770) width
    M_om = 0.78266
    G_om = 0.00868
    Gee_om = 0.60e-6
    M_phi = 1.019461
    G_phi = 0.004249
    Gee_phi = 1.27e-6

    def _k_pi(s: np.ndarray) -> np.ndarray:
        return 0.5 * np.sqrt(np.maximum(s - 4.0 * m_pi_ch**2, 0.0))

    def _h_gs(s: np.ndarray) -> np.ndarray:
        sq = np.sqrt(s)
        k = _k_pi(s)
        return (2.0 / math.pi) * (k / sq) * np.log((sq + 2.0 * k) / (2.0 * m_pi_ch))

    k_M = float(_k_pi(np.array([M_rho**2]))[0])
    h_M = float(_h_gs(np.array([M_rho**2]))[0])
    hp_M = h_M * (1.0 / (8.0 * k_M**2) - 1.0 / (2.0 * M_rho**2)) + 1.0 / (2.0 * math.pi * M_rho**2)
    d_gs = (
        (3.0 / math.pi) * (m_pi_ch**2 / k_M**2) * math.log((M_rho + 2.0 * k_M) / (2.0 * m_pi_ch))
        + M_rho / (2.0 * math.pi * k_M)
        - (m_pi_ch**2 * M_rho) / (math.pi * k_M**3)
    )

    # Exact Gounaris-Sakurai (1968) normalization F_pi^GS(0) === 1: f(0) === d_gs * M_rho * G_rho
    f_0_true = (G_rho * M_rho**2 / k_M**3) * (
        m_pi_ch**2 * (h_M - 1.0 / math.pi) + M_rho**2 * k_M**2 * hp_M
    )
    gs_zero_norm_err = abs(f_0_true - d_gs * M_rho * G_rho) / (d_gs * M_rho * G_rho)
    assert gs_zero_norm_err < 1e-14, f"GS F_pi(0)=1 identity err: {gs_zero_norm_err}"

    def R_pipi_gs(s: np.ndarray) -> np.ndarray:
        k = _k_pi(s)
        beta_pi = 2.0 * k / np.sqrt(s)
        h_s = _h_gs(s)
        f_s = (G_rho * M_rho**2 / k_M**3) * (
            k**2 * (h_s - h_M) + (M_rho**2 - s) * (k_M**2) * hp_M
        )
        gam_s = G_rho * (M_rho / np.sqrt(s)) * ((k / k_M) ** 3)
        num = M_rho**2 + d_gs * M_rho * G_rho
        den_sq = (M_rho**2 - s + f_s) ** 2 + (M_rho * gam_s) ** 2
        return 0.25 * (beta_pi**3) * (num * num) / den_sq

    def eval_hvp_eft_gl(n_total: int) -> Dict[str, float]:
        # Every channel uses n_total GL nodes (split cleanly across smooth panels) for exact 96 -> 144 check!
        pref = ((alpha / math.pi) ** 2) / 3.0
        s_pi_thr = 4.0 * m_pi_ch**2
        s_cont = 1.00**2   # 1.00 GeV SVZ quark-hadron duality onset to N_c=3 pQCD continuum
        s_c_thr = 3.10**2  # charm continuum threshold
        s_b_thr = 9.50**2  # bottom continuum threshold

        # Channel 1: Gounaris-Sakurai rho(770) pi+pi- on [4 m_pi^2, 3.0^2] (4 smooth panels of n_total//4)
        np4 = n_total // 4
        # Panel 1a: u = sqrt(1 - 4 m_pi^2 / s) on [4 m_pi^2, 0.48^2] removes threshold beta^3 sqrt singularity
        s_a = 0.48**2
        u_a, wu_a = _composite_gl(0.0, math.sqrt(1.0 - s_pi_thr / s_a), np4)
        s_1a = s_pi_thr / (1.0 - u_a**2)
        jac_1a = (2.0 * u_a) / (1.0 - u_a**2)  # ds/s = 2 u du / (1 - u^2)
        I_rho_1a = float(np.sum(wu_a * jac_1a * bdr_kernel_k2(s_1a / m_mu**2) * R_pipi_gs(s_1a)))
        # Panels 1b, 1c, 1d split directly at the rho(770) peak M_rho^2 for rapid spectral convergence:
        I_rho_rest = 0.0
        for sa, sb in ((0.48**2, M_rho**2), (M_rho**2, 1.15**2), (1.15**2, 3.00**2)):
            sv, wv = _composite_gl(sa, sb, np4)
            I_rho_rest += float(np.sum(wv * (bdr_kernel_k2(sv / m_mu**2) * R_pipi_gs(sv) / sv)))
        a_rho = pref * (I_rho_1a + I_rho_rest)

        # Channel 2 & 3: Narrow Breit-Wigner omega(782) & phi(1020) via exact Cauchy tangent substitution
        #   s = M_V^2 + M_V * G_V * tan(theta), split into 4 panels isolating steep wings near +-pi/2
        def eval_narrow_bw(M_V: float, G_V: float, G_ee: float, s_min: float, s_max: float) -> float:
            th_min = math.atan((s_min - M_V**2) / (M_V * G_V))
            th_max = math.atan((s_max - M_V**2) / (M_V * G_V))
            th_lo = max(th_min + 0.01, -1.45)
            th_hi = min(th_max - 0.01, 1.45)
            np4_bw = n_total // 4
            tot_bw = 0.0
            for ta, tb in ((th_min, th_lo), (th_lo, 0.0), (0.0, th_hi), (th_hi, th_max)):
                th, wth = _composite_gl(ta, tb, np4_bw)
                sv = M_V**2 + M_V * G_V * np.tan(th)
                tot_bw += float(np.sum(wth * bdr_kernel_k2(sv / m_mu**2)))
            return float((3.0 / (math.pi**2)) * (G_ee / M_V) * tot_bw)

        a_omega = eval_narrow_bw(M_om, G_om, Gee_om, (3.0 * m_pi_ch) ** 2, 2.5**2)
        a_phi = eval_narrow_bw(M_phi, G_phi, Gee_phi, (2.0 * 0.493677) ** 2, 3.0**2)

        # Channel 4: N_c = 3 perturbative QCD continuum (R_pQCD = N_c * sum Q_q^2 * (1 + alpha_s/pi))
        # Split cleanly into 3 exact intervals using t = 1/s (n_total // 3 nodes each: 96->32, 144->48):
        N_c = 3.0
        np3 = n_total // 3
        assert 3 * np3 == n_total
        R_uds = N_c * (4.0 / 9.0 + 1.0 / 9.0 + 1.0 / 9.0) * (1.0 + 0.105)
        R_udsc = N_c * (2.0 / 3.0 + 4.0 / 9.0) * (1.0 + 0.080)
        R_udscb = N_c * (2.0 / 3.0 + 4.0 / 9.0 + 1.0 / 9.0) * (1.0 + 0.060)

        def eval_pqcd_band(R_const: float, inv_s_lo: float, inv_s_hi: float) -> float:
            if inv_s_lo == 0.0:
                vp, wvp = _composite_gl(0.0, 1.0, np3)
                inv_s = inv_s_hi * (vp ** 3)
                sv = 1.0 / inv_s
                return float(pref * R_const * np.sum((3.0 * wvp / vp) * bdr_kernel_k2(sv / m_mu**2)))
            inv_s, winv = _composite_gl(inv_s_lo, inv_s_hi, np3)
            sv = 1.0 / inv_s
            return float(pref * R_const * np.sum(winv * bdr_kernel_k2(sv / m_mu**2) / inv_s))

        a_pqcd = (
            eval_pqcd_band(R_uds, 1.0 / s_c_thr, 1.0 / s_cont)
            + eval_pqcd_band(R_udsc, 1.0 / s_b_thr, 1.0 / s_c_thr)
            + eval_pqcd_band(R_udscb, 0.0, 1.0 / s_b_thr)
        )

        a_tot = a_rho + a_omega + a_phi + a_pqcd
        return {
            "a_rho": a_rho,
            "a_omega": a_omega,
            "a_phi": a_phi,
            "a_pqcd": a_pqcd,
            "a_tot": a_tot,
        }

    hvp_96 = eval_hvp_eft_gl(96)
    hvp_144 = eval_hvp_eft_gl(144)
    hvp_drift = abs(hvp_144["a_tot"] - hvp_96["a_tot"]) / abs(hvp_144["a_tot"])
    assert hvp_drift < 1e-10, f"HVP 96->144 drift={hvp_drift}"
    assert 6.4e-8 <= hvp_144["a_tot"] <= 7.4e-8, f"HVP out of physical benchmark range: {hvp_144['a_tot']}"

    print("[3.1 2-Grid (96 -> 144) Dispersive HVP & Exact Leptonic C_2^VP Cross-Check]")
    print(f"  SymPy BDR K^(2)(r) large-r series   : PASS (res={res_k_series}, r=200 match={k_200_rel_err:.3e})")
    print(f"  Leptonic C_2^VP(m_mu/m_e) [96->144] : {c2_vp_96:.12f} -> {c2_vp_144:.12f}")
    print(f"    grid drift (96->144)              : {c2_vp_drift_96_144:.3e} (< 1e-11)")
    print(f"    rel err vs Elend/L6.4.6           : {c2_vp_err_vs_elend:.3e} (< 1e-10), a_mu^(VP,e)={a_mu_vp_e:.8e}")
    print(f"  Gounaris-Sakurai F_pi(0)=1 err      : {gs_zero_norm_err:.3e}")
    print("  Hadronic HVP EFT Benchmark Channels (10^-10 units):")
    print(f"    rho(770) GS pi+pi-                : {hvp_144['a_rho']*1e10:8.4f} x 10^-10")
    print(f"    omega(782) narrow BW              : {hvp_144['a_omega']*1e10:8.4f} x 10^-10")
    print(f"    phi(1020) narrow BW               : {hvp_144['a_phi']*1e10:8.4f} x 10^-10")
    print(f"    N_c=3 pQCD continuum              : {hvp_144['a_pqcd']*1e10:8.4f} x 10^-10")
    print(f"    TOTAL a_mu^(HVP,LO) [96 -> 144]   : {hvp_96['a_tot']*1e10:.6f} -> {hvp_144['a_tot']*1e10:.6f} x 10^-10")
    print(f"    grid drift (96->144)              : {hvp_drift:.3e} (< 1e-10)")
    print("  Scope disclosure: inherited phenomenological EFT dispersion benchmark (m_pi, m_rho, f_pi open in L3.2.9_OPEN_NS_SKYRME).")

    # -------------------------------------------------------------------------
    # 3.2 Exact SymPy N_c = 3 WZW pi^0 -> gamma* gamma* Anomaly & 2-Grid Positive Pion-Pole HLbL
    # -------------------------------------------------------------------------
    Nc_s, alpha_s, mpi_s, Fpi_s = sp.symbols("N_c alpha m_pi0 F_pi", positive=True)
    Qu, Qd = sp.Rational(2, 3), -sp.Rational(1, 3)
    # Anomaly factor from Tr(tau_3 Q^2) = Q_u^2 - Q_d^2 = 1/3:
    F_pi_gg_sym = sp.simplify(Nc_s * (Qu**2 - Qd**2) / (4 * sp.pi**2 * Fpi_s))
    res_F_wzw = sp.simplify(F_pi_gg_sym - Nc_s / (12 * sp.pi**2 * Fpi_s))
    assert res_F_wzw == 0

    # Two-photon width Gamma(pi^0 -> gamma gamma) = (pi alpha^2 m_pi^3 / 4) * F(0,0)^2:
    # Derive |M|^2 spin sum = 2 * (q1.q2)^2 = m_pi^4 / 2, phase space 1/(16 pi m_pi), identical 1/2!
    e2_s = 4 * sp.pi * alpha_s
    Gamma_sym = sp.simplify(
        sp.Rational(1, 2) * (1 / (16 * sp.pi * mpi_s)) * (e2_s**2 * F_pi_gg_sym**2 * mpi_s**4 / 2)
    )
    Gamma_expected = alpha_s**2 * Nc_s**2 * mpi_s**3 / (576 * sp.pi**3 * Fpi_s**2)
    res_Gamma_wzw = sp.simplify(Gamma_sym - Gamma_expected)
    assert res_Gamma_wzw == 0

    m_pi0_MeV = 134.9768
    F_pi_MeV = 92.28
    gamma_by_Nc = {}
    for nc_val in (1, 2, 3, 4):
        g_MeV = float(
            Gamma_expected.subs({Nc_s: nc_val, alpha_s: alpha, mpi_s: m_pi0_MeV, Fpi_s: F_pi_MeV}).evalf()
        )
        gamma_by_Nc[nc_val] = g_MeV * 1e6  # eV
    gamma_pdg = 7.80  # +- 0.12 eV
    gamma_rel_err_nc3 = abs(gamma_by_Nc[3] - gamma_pdg) / gamma_pdg
    assert gamma_rel_err_nc3 < 0.02  # within ~1% chiral-limit agreement with PDG 7.80 +- 0.12 eV

    # 2-Grid (32^2 -> 48^2) 2D Euclidean Knecht-Nyffeler (2002) VMD Pion-Pole HLbL Integral
    # Exact Gegenbauer angular reduction over t = cos(theta) in [-1, 1] with weight sqrt(1 - t^2)
    m_pi0 = m_pi0_MeV * 1e-3  # GeV
    F_pi = F_pi_MeV * 1e-3    # GeV
    M_V = 0.77526             # GeV
    F00 = 3.0 / (12.0 * math.pi**2 * F_pi)

    def _r_M(Q1: np.ndarray, Q2: np.ndarray, M2: float) -> np.ndarray:
        A = Q1**2 + Q2**2 + M2
        D = np.sqrt(np.maximum((Q1 - Q2) ** 2 + M2, 0.0) * ((Q1 + Q2) ** 2 + M2))
        return (2.0 * Q1 * Q2) / (A + D)

    def _ang_I(Q1: np.ndarray, Q2: np.ndarray, M2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = _r_M(Q1, Q2, M2)
        c = (0.5 * math.pi) * r / (Q1 * Q2)
        return c, c * (-0.5 * r), c * 0.25 * (1.0 + r * r)

    def _ang_J(
        Q1: np.ndarray, Q2: np.ndarray, M2: float, z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = _r_M(Q1, Q2, M2)
        zr = z * r
        S0 = np.where(zr > 1e-5, np.log1p(zr) / zr, 1.0 - zr / 2.0 + zr**2 / 3.0 - zr**3 / 4.0 + zr**4 / 5.0)
        S0_m1_zr = np.where(
            zr > 1e-4, (S0 - 1.0) / zr, -0.5 + zr / 3.0 - zr**2 / 4.0 + zr**3 / 5.0 - zr**4 / 6.0
        )
        S0_m2_zr2 = np.where(
            zr > 1e-3,
            (S0 - 1.0 + 0.5 * zr) / (zr**2),
            1.0 / 3.0 - zr / 4.0 + zr**2 / 5.0 - zr**3 / 6.0 + zr**4 / 7.0,
        )
        S1 = 0.5 * (-r * S0 - z * S0_m1_zr)
        S2 = 0.25 * (r**2) * S0 + (0.5 * S0 - 0.25) + 0.25 * (z**2) * S0_m2_zr2
        pref = (0.5 * math.pi) * r * z / (Q1**2 * Q2**2)
        return pref * S0, pref * S1, pref * S2

    # Independent cross-check of exact Gegenbauer angular integrals _ang_I, _ang_J against 128-pt theta GL
    q1_chk, q2_chk, M2_chk = 0.37, 0.81, 0.15
    s1_chk = math.sqrt(1.0 + 4.0 * m_mu**2 / q1_chk**2)
    s2_chk = math.sqrt(1.0 + 4.0 * m_mu**2 / q2_chk**2)
    z_chk = (q1_chk * q2_chk / (4.0 * m_mu**2)) * (s1_chk - 1.0) * (s2_chk - 1.0)
    th_chk, wth_chk = _composite_gl(0.0, math.pi, 128)
    t_chk = np.cos(th_chk)
    xs_chk = np.sin(th_chk)
    wt_chk = wth_chk * (xs_chk**2)
    Q3sq_chk = q1_chk**2 + q2_chk**2 + 2.0 * q1_chk * q2_chk * t_chk
    X_chk = np.arctan(z_chk * xs_chk / (1.0 - z_chk * t_chk)) / (q1_chk * q2_chk * xs_chk)
    I_an = _ang_I(np.array([q1_chk]), np.array([q2_chk]), M2_chk)
    J_an = _ang_J(np.array([q1_chk]), np.array([q2_chk]), M2_chk, np.array([z_chk]))
    max_ang_err = 0.0
    for k in range(3):
        I_num = float(np.sum(wt_chk * (t_chk**k) / (Q3sq_chk + M2_chk)))
        J_num = float(np.sum(wt_chk * (t_chk**k) * X_chk / (Q3sq_chk + M2_chk)))
        max_ang_err = max(max_ang_err, abs(float(I_an[k][0]) - I_num), abs(float(J_an[k][0]) - J_num))
    assert max_ang_err < 1e-13

    def eval_hlbl_vmd_2d(nq: int) -> Tuple[float, float, float]:
        # Split (Q1, Q2) along diagonal Q1 = Q2 into two C^infty triangles (Q1 < Q2 and Q2 < Q1)
        # mapped to (Q_rad in (0, inf), eta in (0, 1)) with nq x nq Gauss-Legendre nodes.
        u, wu = leggauss(nq)
        scale = 0.4
        Q_rad = scale * (1.0 + u) / (1.0 - u)
        dQ_rad = scale * 2.0 / ((1.0 - u) ** 2) * wu
        eta = 0.5 * (u + 1.0)
        deta = 0.5 * wu

        def eval_tri(Q1: np.ndarray, Q2: np.ndarray, jac: np.ndarray) -> Tuple[float, float]:
            s1 = np.sqrt(1.0 + 4.0 * m_mu**2 / Q1**2)
            s2 = np.sqrt(1.0 + 4.0 * m_mu**2 / Q2**2)
            r1 = 2.0 / (1.0 + s1)
            r2 = 2.0 / (1.0 + s2)
            z = (m_mu**2 / (Q1 * Q2)) * r1 * r2

            I0_0, I1_0, I2_0 = _ang_I(Q1, Q2, 0.0)
            I0_V, I1_V, I2_V = _ang_I(Q1, Q2, M_V**2)
            I0_p, I1_p, I2_p = _ang_I(Q1, Q2, m_pi0**2)
            J0_0, J1_0, J2_0 = _ang_J(Q1, Q2, 0.0, z)
            J0_V, J1_V, J2_V = _ang_J(Q1, Q2, M_V**2, z)
            J0_p, J1_p, J2_p = _ang_J(Q1, Q2, m_pi0**2, z)

            # T1 partial fraction: 1/(Q3^2 (Q3^2 + M_V^2)) = (1/M_V^2)(1/Q3^2 - 1/(Q3^2 + M_V^2))
            c1 = 1.0 / (M_V**2)
            I0_1, I1_1, I2_1 = c1 * (I0_0 - I0_V), c1 * (I1_0 - I1_V), c1 * (I2_0 - I2_V)
            J0_1, J2_1 = c1 * (J0_0 - J0_V), c1 * (J2_0 - J2_V)

            f1_X0 = 2.0 * Q1**3 * Q2 * (2.0 * m_mu**2 - Q2**2)
            f1_0 = 2.0 * Q1 * Q2 * r1 * m_mu**2
            f1_1 = Q1**2 * m_mu**2 * (1.0 - r1) - (r1**2) * (m_mu**4)
            f1_2 = -2.0 * Q1 * Q2 * r1 * m_mu**2
            ang1 = (Q2 / (2.0 * Q1 * m_mu**2)) * (
                f1_X0 * (J0_1 - J2_1) + f1_0 * I0_1 + f1_1 * I1_1 + f1_2 * I2_1
            )
            term1 = (
                (Q1 * Q2) * (F00**2 * M_V**6)
                / ((Q1**2 + M_V**2) * (Q2**2 + M_V**2) * (Q2**2 + m_pi0**2))
                * ang1
            )

            # T2 partial fraction: 1/(Q3^2 (Q3^2 + m_pi0^2) (Q3^2 + M_V^2))
            c2_0 = 1.0 / (m_pi0**2 * M_V**2)
            c2_p = -1.0 / (m_pi0**2 * (M_V**2 - m_pi0**2))
            c2_V = 1.0 / (M_V**2 * (M_V**2 - m_pi0**2))
            I0_2 = c2_0 * I0_0 + c2_p * I0_p + c2_V * I0_V
            I1_2 = c2_0 * I1_0 + c2_p * I1_p + c2_V * I1_V
            J0_2 = c2_0 * J0_0 + c2_p * J0_p + c2_V * J0_V
            J1_2 = c2_0 * J1_0 + c2_p * J1_p + c2_V * J1_V
            J2_2 = c2_0 * J2_0 + c2_p * J2_p + c2_V * J2_V

            f3_X0 = (Q1**4 * Q2**2 + Q1**2 * Q2**4) / m_mu**2 + 2.0 * Q1**2 * Q2**2
            f3_X1 = (2.0 * Q1**3 * Q2**3) / m_mu**2
            f3_X2 = -2.0 * Q1**2 * Q2**2
            f3_0 = -Q1**2 * r2 - Q2**2 * r1
            f3_1 = (
                Q1 * Q2 * (1.0 - 1.5 * r1 - 1.5 * r2)
                - Q1 * r2**2 * m_mu**2 / (2.0 * Q2)
                - Q2 * r1**2 * m_mu**2 / (2.0 * Q1)
            )
            ang3 = f3_X0 * J0_2 + f3_X1 * J1_2 + f3_X2 * J2_2 + f3_0 * I0_2 + f3_1 * I1_2
            term3 = (Q1 * Q2) * (F00**2 * M_V**6) / ((Q1**2 + M_V**2) * (Q2**2 + M_V**2)) * ang3

            pref = (8.0 * math.pi / 3.0) * ((alpha / math.pi) ** 3)
            return float(pref * np.sum(jac * 2.0 * term1)), float(pref * np.sum(jac * term3))

        Q2g, etag = np.meshgrid(Q_rad, eta, indexing="ij")
        W2g, Wetag = np.meshgrid(dQ_rad, deta, indexing="ij")
        jac = Q2g * W2g * Wetag
        a1_A, a3_A = eval_tri(etag * Q2g, Q2g, jac)
        a1_B, a3_B = eval_tri(Q2g, etag * Q2g, jac)
        t1_tot = a1_A + a1_B
        t2_tot = a3_A + a3_B
        return t1_tot, t2_tot, t1_tot + t2_tot

    hlbl_32 = eval_hlbl_vmd_2d(32)
    hlbl_48 = eval_hlbl_vmd_2d(48)
    hlbl_drift = abs(hlbl_48[2] - hlbl_32[2]) / abs(hlbl_48[2])
    assert hlbl_48[2] > 0.0  # Strictly positive Knecht-Nyffeler sign!
    assert hlbl_drift < 1e-8, f"HLbL 32^2->48^2 drift={hlbl_drift}"
    assert 5.4e-10 <= hlbl_48[2] <= 6.6e-10, f"HLbL out of benchmark range: {hlbl_48[2]}"

    print("\n[3.2 Exact SymPy N_c = 3 WZW pi^0 -> gamma gamma & 2-Grid Positive Pion-Pole HLbL]")
    print(f"  SymPy WZW F_pi0gg(0,0) = {F_pi_gg_sym}  (res={res_F_wzw})")
    print(f"  SymPy Gamma(pi0->gg)   = {Gamma_sym}  (res={res_Gamma_wzw})")
    print(
        f"  Gamma(pi0->gg) by N_c  : N_c=1: {gamma_by_Nc[1]:.3f} eV | N_c=2: {gamma_by_Nc[2]:.3f} eV |"
        f" N_c=3: {gamma_by_Nc[3]:.3f} eV (PDG 7.80+-0.12 eV, diff={100*gamma_rel_err_nc3:.2f}%)"
    )
    print(f"  Gegenbauer angular kernel check err : {max_ang_err:.3e} (< 1e-13)")
    print(f"  Knecht-Nyffeler VMD HLbL [32^2]     : T1={hlbl_32[0]*1e10:+.8f}, T2={hlbl_32[1]*1e10:+.8f}, tot={hlbl_32[2]*1e10:+.8f} x 10^-10")
    print(f"  Knecht-Nyffeler VMD HLbL [48^2]     : T1={hlbl_48[0]*1e10:+.8f}, T2={hlbl_48[1]*1e10:+.8f}, tot={hlbl_48[2]*1e10:+.8f} x 10^-10")
    print(f"  2D grid drift (32^2 -> 48^2)        : {hlbl_drift:.3e} (< 1e-8, strictly POSITIVE)")

    return {
        "c2_vp_144": c2_vp_144,
        "c2_vp_drift_96_144": c2_vp_drift_96_144,
        "c2_vp_err_vs_elend": c2_vp_err_vs_elend,
        "a_mu_hvp_144": hvp_144["a_tot"],
        "hvp_drift": hvp_drift,
        "gamma_pi0_nc3_eV": gamma_by_Nc[3],
        "a_mu_hlbl_48": hlbl_48[2],
        "hlbl_drift": hlbl_drift,
    }


def main() -> None:
    t0 = time.perf_counter()
    s1 = section1_ostrogradsky_nogo_and_israel_stewart_viscous_nec()
    s2 = section2_rarita_schwinger_decoupling_and_nogo()
    s3 = section3_dispersive_hvp_and_wzw_pion_hlbl()
    loaded_pft5 = verify_zero_exploratory_imports()
    elapsed = time.perf_counter() - t0

    print("\n" + "=" * 84)
    print("ROUND 17 TRACK 17C SUMMARY & IMPORT HYGIENE AUDIT")
    print("=" * 84)
    print(f"  Loaded pft5 modules                 : {loaded_pft5} (ZERO exploratory imports)")
    print(f"  Section 1 (L0.4.7 + NG-IV.44)       : PASS (RK4 p={s1['p_rk4_fin']:.3f}, Bianchi={s1['max_bianchi']:.2e}, NS p={s1['p_rk2_ns']:.3f})")
    print(f"  Section 2 (L6.1.8 + NG-IV.45)       : PASS (P32 bank={s2['max_bank_err']:.2e}, spin1/2 leak={s2['max_pt_prop_spin12_leak']:.2e}, dnu={s2['dnu_Lamb_2S_Delta_kHz']:.4f} kHz)")
    print(f"  Section 3 (L6.4.7 EFT Benchmark)    : PASS (HVP={s3['a_mu_hvp_144']*1e10:.2f}e-10, HLbL=+{s3['a_mu_hlbl_48']*1e10:.4f}e-10, Gamma_pi0={s3['gamma_pi0_nc3_eV']:.3f} eV)")
    print(f"  Total wall-clock runtime            : {elapsed:.2f} s (< 25 s target)")
    assert elapsed < 25.0, f"Exceeded 25s runtime target: {elapsed:.2f}s"
    print("ALL ROUND 17 TRACK 17C ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
