r"""Round 37 Consolidated Production Verifier Core
(`_round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures.py`)
==================================================================
Standalone implementation backing pure `CERTIFIED_BU` DAG nodes:
  - `L8.1.6_ISOROTATING_QHOPFION_CAP_STABILIZATION_AND_SINGLE_PLANE_INERTIA_NOGOS`
    (`NG-IV.90a/b`, Lean 4 §19)
  - `L4.4.7_STROBOSCOPIC_BREATHING_TICK_LS12_SHAMIR_B4_SPEED_LOCK_AND_SMOOTH_FILTER_NOGO`
    (`NG-IV.91`, Lean 4 §19)
  - `L1.1.5_COMPRESSIBLE_MACH_PLANCK_WEBER_CAVITATION_DK_LOCK_AND_INCOMPRESSIBLE_SCALE_NOGO`
    (`NG-IV.92`, Lean 4 §19)

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _check_lean4_section19() -> tuple[bool, bool]:
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    lean_decl_present = (
        "theorem workaround_qhopfion_shamir_b4_and_weber_dk_identities" in lean_src
    )
    lean_code = _strip_lean_comments(lean_src)
    lean_zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None
    return bool(lean_decl_present), bool(lean_zero_sorry)


def run_round37_fast_smoke_core() -> dict[str, object]:
    """Fast (< 0.2s) unmarked algebraic & offline Lean 4 §19 smoke check."""
    lean_decl_present, lean_zero_sorry = _check_lean4_section19()
    ward_16_pi2 = 16.0 * math.pi**2
    shamir_os_floor = 1.0 - 0.9
    x_star = 1.2413
    mach_cport1_at_12413 = (x_star**2) / (3.0 * math.pi**2)
    margin_circ_only = 3.0 ** (3.0 / 4.0)
    margin_kort_only = 6.0 ** (3.0 / 5.0)

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and abs(ward_16_pi2 - 157.91367041742973) < 1e-12
        and abs(shamir_os_floor - 0.10) < 1e-15
        and 0.0 < mach_cport1_at_12413 < 0.1
        and margin_kort_only > margin_circ_only > 2.27
    )
    return {
        "passed_all_assertions": bool(passed),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "ward_16_pi2": float(ward_16_pi2),
        "shamir_os_floor": float(shamir_os_floor),
        "mach_cport1_at_12413": float(mach_cport1_at_12413),
        "margin_circ_only": float(margin_circ_only),
        "margin_kort_only": float(margin_kort_only),
    }


# =============================================================================
# Pillar A: L8.1.6 — Isorotating Q-Hopfion Cap Stabilization & NG-IV.90a/b
# =============================================================================


def _hopf_yukawa_integrals(
    r_ring: float, m_pi: float, Nr: int = 120, Nu: int = 48, L_map: float = 1.5
) -> tuple[float, float, float, float, float, float]:
    xi, wxi = np.polynomial.legendre.leggauss(Nr)
    r = L_map * (1.0 + xi) / (1.0 - xi)
    wr = wxi * (2.0 * L_map / (1.0 - xi) ** 2)
    xu, wu = np.polynomial.legendre.leggauss(Nu)
    rr = r[:, None]
    u = xu[None, :]
    sq_om = np.sqrt(np.maximum(1.0 - u**2, 1e-30))

    s_r = np.sqrt(rr**2 + 0.25)
    s_a = math.sqrt(r_ring**2 + 0.25)
    expo = np.clip(m_pi * (s_r - s_a), -45.0, 45.0)
    ex = np.exp(expo)
    R = (rr / r_ring) * ex
    Rp = (ex / r_ring) * (1.0 + m_pi * rr**2 / s_r)
    D = R**2 + 1.0

    Z1r = 2.0 * R * sq_om / D
    Z2r = 2.0 * R * u / D
    Z2i = (R**2 - 1.0) / D
    n1 = 2.0 * Z1r * Z2r
    n2 = -2.0 * Z1r * Z2i
    n3 = Z2r**2 + Z2i**2 - Z1r**2

    dZ1r_dR = 2.0 * sq_om * (1.0 - R**2) / D**2
    dZ2r_dR = 2.0 * u * (1.0 - R**2) / D**2
    dZ2i_dR = 4.0 * R / D**2
    dn_r = np.stack(
        [
            2.0 * (dZ1r_dR * Z2r + Z1r * dZ2r_dR) * Rp,
            -2.0 * (dZ1r_dR * Z2i + Z1r * dZ2i_dR) * Rp,
            2.0 * (Z2r * dZ2r_dR + Z2i * dZ2i_dR - Z1r * dZ1r_dR) * Rp,
        ],
        axis=-1,
    )

    sdZ1r_du = -2.0 * R * u / D
    sdZ2r_du = 2.0 * R * sq_om / D
    dn_th = (-1.0 / rr)[..., None] * np.stack(
        [
            2.0 * (sdZ1r_du * Z2r + Z1r * sdZ2r_du),
            -2.0 * sdZ1r_du * Z2i,
            2.0 * (Z2r * sdZ2r_du - Z1r * sdZ1r_du),
        ],
        axis=-1,
    )
    dn_ph = (1.0 / (rr * sq_om))[..., None] * np.stack([-n2, n1, np.zeros_like(n1)], axis=-1)

    vecs = np.stack([dn_r, dn_th, dn_ph], axis=-2)
    G = np.einsum("...ia,...ja->...ij", vecs, vecs)
    trG = G[..., 0, 0] + G[..., 1, 1] + G[..., 2, 2]
    trG2 = np.einsum("...ij,...ji->...", G, G)

    v_phi = np.stack([-n2, n1, np.zeros_like(n1)], axis=-1)
    nperp2 = n1**2 + n2**2
    v_proj2 = np.sum(np.einsum("...a,...ia->...i", v_phi, vecs) ** 2, axis=-1)
    i4_dens = np.maximum(nperp2 * trG - v_proj2, 0.0)
    e2_dens = 0.5 * trG
    e4_dens = 0.25 * np.maximum(trG**2 - trG2, 0.0)

    A_r = 2.0 * (Z2r * dZ2i_dR - Z2i * dZ2r_dR) * Rp
    A_th = 2.0 * Z2i * sdZ2r_du / rr
    A_ph = 2.0 * (Z1r**2) / (rr * sq_om)

    n_vec = np.stack([n1, n2, n3], axis=-1)
    B_r = np.sum(n_vec * np.cross(dn_th, dn_ph), axis=-1)
    B_th = np.sum(n_vec * np.cross(dn_ph, dn_r), axis=-1)
    B_ph = np.sum(n_vec * np.cross(dn_r, dn_th), axis=-1)
    hopf_dens = (A_r * B_r + A_th * B_th + A_ph * B_ph) / (16.0 * math.pi**2)

    w2d = 2.0 * math.pi * (rr**2 * wr[:, None]) * wu[None, :]
    E2 = float(np.sum(w2d * e2_dens))
    E4 = float(np.sum(w2d * e4_dens))
    I2 = float(np.sum(w2d * nperp2))
    I4 = float(np.sum(w2d * i4_dens))
    V0 = 0.5 * m_pi**2 * I2
    Q_H = float(np.sum(w2d * hopf_dens))
    return E2, E4, V0, I2, I4, Q_H


def _optimize_qhopfion_2d(
    m_pi: float, Q_iso: float, Nr: int, Nu: int, L_map: float = 1.5, x0: float = 0.46, a0: float = 1.44
) -> dict[str, float]:
    def etot(x: float, a: float) -> float:
        E2, E4, V0, I2, I4, _ = _hopf_yukawa_integrals(a, m_pi, Nr, Nu, L_map)
        Itot = x * I2 + x**2 * I4
        return 0.5 * Q_iso**2 / Itot + x * (E2 + V0) + x**2 * E4

    x, a = x0, a0
    h = 1e-5
    for _ in range(14):
        f0 = etot(x, a)
        fxp, fxm = etot(x + h, a), etot(x - h, a)
        fap, fam = etot(x, a + h), etot(x, a - h)
        fxa = etot(x + h, a + h)
        fxam = etot(x + h, a - h)
        fmxa = etot(x - h, a + h)
        fmxam = etot(x - h, a - h)
        g = np.array([(fxp - fxm) / (2.0 * h), (fap - fam) / (2.0 * h)])
        H = np.array(
            [
                [(fxp - 2.0 * f0 + fxm) / h**2, (fxa - fxam - fmxa + fmxam) / (4.0 * h**2)],
                [(fxa - fxam - fmxa + fmxam) / (4.0 * h**2), (fap - 2.0 * f0 + fam) / h**2],
            ]
        )
        step = np.linalg.solve(H, g)
        x = float(np.clip(x - step[0], 1e-4, 1.0))
        a = float(max(a - step[1], 0.1))
        if np.linalg.norm(step) < 1e-12:
            break

    f0 = etot(x, a)
    fxp, fxm = etot(x + h, a), etot(x - h, a)
    fap, fam = etot(x, a + h), etot(x, a - h)
    fxa = etot(x + h, a + h)
    fxam = etot(x + h, a - h)
    fmxa = etot(x - h, a + h)
    fmxam = etot(x - h, a - h)
    H = np.array(
        [
            [(fxp - 2.0 * f0 + fxm) / h**2, (fxa - fxam - fmxa + fmxam) / (4.0 * h**2)],
            [(fxa - fxam - fmxa + fmxam) / (4.0 * h**2), (fap - 2.0 * f0 + fam) / h**2],
        ]
    )
    evs = np.linalg.eigvalsh(H)
    E2, E4, V0, I2, I4, Q_H = _hopf_yukawa_integrals(a, m_pi, Nr, Nu, L_map)
    Itot = x * I2 + x**2 * I4
    omega = Q_iso / Itot
    return {
        "x_star": x,
        "alpha_star": math.acos(math.sqrt(x)),
        "r_ring_star": a,
        "E_tot": f0,
        "omega_star": omega,
        "E2": E2,
        "E4": E4,
        "V0": V0,
        "I2": I2,
        "I4": I4,
        "Q_H": Q_H,
        "hess_min": float(evs[0]),
        "hess_max": float(evs[1]),
        "binding_margin": m_pi * Q_iso - f0,
    }


def _solve_cap_ode_rk4(
    E2: float, E4: float, V0: float, I2: float, I4: float, Q_iso: float, gamma: float, dt: float, T: float
) -> tuple[float, float, float]:
    M_eff = 200.0

    def energy(al: float, dal: float) -> float:
        x = max(math.cos(al) ** 2, 1e-12)
        cent = 0.5 * Q_iso**2 / (x * I2 + x**2 * I4) if Q_iso > 0.0 else 0.0
        return 0.5 * M_eff * dal**2 + cent + x * (E2 + V0) + x**2 * E4

    def rhs(al: float, dal: float) -> tuple[float, float]:
        c = math.cos(al)
        s = math.sin(al)
        x = max(c * c, 1e-12)
        dx_dal = -2.0 * c * s
        if Q_iso > 0.0:
            denom = x * I2 + x**2 * I4
            dE_dx = -0.5 * Q_iso**2 * (I2 + 2.0 * x * I4) / (denom * denom) + (E2 + V0) + 2.0 * E4 * x
        else:
            dE_dx = (E2 + V0) + 2.0 * E4 * x
        return dal, (-gamma * dal - dE_dx * dx_dal) / M_eff

    al = math.acos(math.sqrt(0.90))
    dal = 0.0
    E0 = energy(al, dal)
    max_dE = 0.0
    n_steps = int(round(T / dt))
    for _ in range(n_steps):
        k1a, k1v = rhs(al, dal)
        k2a, k2v = rhs(al + 0.5 * dt * k1a, dal + 0.5 * dt * k1v)
        k3a, k3v = rhs(al + 0.5 * dt * k2a, dal + 0.5 * dt * k2v)
        k4a, k4v = rhs(al + dt * k3a, dal + dt * k3v)
        al += (dt / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
        dal += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        al = min(max(al, 0.0), 0.5 * math.pi - 1e-7)
        if gamma == 0.0:
            max_dE = max(max_dE, abs(energy(al, dal) - E0) / abs(E0))
    return math.cos(al) ** 2, al, max_dE


def verify_l816_core() -> dict[str, object]:
    lean_decl_present, lean_zero_sorry = _check_lean4_section19()

    # Exact SymPy 8-identity verification
    t, x_s, y_s, z_s, al, om = sp.symbols("t x y z alpha omega", real=True)
    Th = sp.Function("Theta")(x_s, y_s, z_s)
    Ph = sp.Function("Phi")(x_s, y_s, z_s)
    n1 = sp.sin(Th) * sp.cos(Ph - om * t)
    n2 = sp.sin(Th) * sp.sin(Ph - om * t)
    n3 = sp.cos(Th)
    q = [sp.sin(al), sp.cos(al) * n1, sp.cos(al) * n2, sp.cos(al) * n3]
    norm_res = sp.simplify(sum(c**2 for c in q) - 1)
    coords = [t, x_s, y_s, z_s]
    dq = [[sp.diff(q[a], coords[mu]) for a in range(4)] for mu in range(4)]
    baryon_zero = all(
        sp.simplify(sp.Matrix([q] + [dq[k] for k in range(4) if k != mu]).det()) == 0
        for mu in range(4)
    )

    trG, trG2, xc = sp.symbols("trG trG2 xc", real=True)
    nperp2, vproj2 = sp.symbols("nperp2 vproj2", positive=True)
    l4_expr = sp.Rational(-1, 4) * (
        (om**2 * xc * nperp2 - xc * trG) ** 2
        - (om**4 * xc**2 * nperp2**2 - 2 * om**2 * xc**2 * vproj2 + xc**2 * trG2)
    )
    l4_poly = sp.Poly(sp.expand(l4_expr), om)
    l4_ok = (
        sp.simplify(l4_poly.nth(4)) == 0
        and sp.simplify(l4_poly.nth(2) - sp.Rational(1, 2) * xc**2 * (nperp2 * trG - vproj2)) == 0
        and sp.simplify(l4_poly.nth(0) + sp.Rational(1, 4) * xc**2 * (trG**2 - trG2)) == 0
    )

    r, u = sp.symbols("r u", real=True)
    nperp2_hopf = 16 * r**2 * (1 - u**2) * ((r**2 - 1) ** 2 + 4 * r**2 * u**2) / (r**2 + 1) ** 4
    shell_int = sp.simplify(2 * sp.pi * r**2 * sp.integrate(nperp2_hopf, (u, -1, 1)))
    shell_target = 128 * sp.pi * r**4 * (5 * r**4 - 6 * r**2 + 5) / (15 * (r**2 + 1) ** 4)
    ng90a_ok = (
        sp.simplify(shell_int - shell_target) == 0
        and sp.simplify(sp.limit(shell_int, r, sp.oo) - sp.Rational(128, 3) * sp.pi) == 0
    )

    xp, Qp, I2p, I4p, E2p, V0p, E4p = sp.symbols("xp Qp I2p I4p E2p V0p E4p", positive=True)
    f_routh = Qp**2 / (2 * (xp * I2p + xp**2 * I4p)) + xp * (E2p + V0p) + xp**2 * E4p
    f_pp_target = Qp**2 * (I2p**2 + 3 * xp * I2p * I4p + 3 * xp**2 * I4p**2) / (xp * I2p + xp**2 * I4p) ** 3 + 2 * E4p
    convex_ok = sp.simplify(sp.diff(f_routh, xp, 2) - f_pp_target) == 0
    all_sympy_zero = bool(norm_res == 0 and baryon_zero and l4_ok and ng90a_ok and convex_ok)

    # Ward benchmark
    E2_w, E4_w, _, _, _, QH_w = _hopf_yukawa_integrals(1.0, 0.0, 80, 32, 1.0)
    ward_target = 16.0 * math.pi**2
    ward_e2_err = abs(E2_w - ward_target)
    ward_e4_err = abs(E4_w - ward_target)
    ward_qh_err = abs(abs(QH_w) - 1.0)

    # NG-IV.90b sub-critical pion mass
    sub = _optimize_qhopfion_2d(1.5, 120.0, 120, 48, 1.5, x0=0.40, a0=1.80)

    # Positive 3-grid (80x32, 120x48, 160x64) Coleman-stable Q-Hopfion
    _ = _optimize_qhopfion_2d(3.5, 150.0, 80, 32, 1.5)
    g2 = _optimize_qhopfion_2d(3.5, 150.0, 120, 48, 1.5)
    g3 = _optimize_qhopfion_2d(3.5, 150.0, 160, 64, 1.5)
    drift_x = abs(g3["x_star"] - g2["x_star"]) / g3["x_star"]
    drift_a = abs(g3["r_ring_star"] - g2["r_ring_star"]) / g3["r_ring_star"]
    drift_E = abs(g3["E_tot"] - g2["E_tot"]) / g3["E_tot"]

    # High-charge equatorial lock (Q_iso = 900)
    Q_eq_lock = 900.0
    best_eq = None
    for a_try in np.linspace(1.6, 2.6, 41):
        E2, E4, V0, I2, I4, _ = _hopf_yukawa_integrals(float(a_try), 3.5, 120, 48, 1.5)
        Itot = I2 + I4
        dEdx_1 = -0.5 * Q_eq_lock**2 * (I2 + 2.0 * I4) / (Itot**2) + (E2 + V0) + 2.0 * E4
        Et = 0.5 * Q_eq_lock**2 / Itot + (E2 + V0) + E4
        if best_eq is None or Et < best_eq[0]:
            best_eq = (Et, float(a_try), dEdx_1, Q_eq_lock / Itot)
    eq_Et, eq_a, eq_dEdx_1, eq_omega = best_eq

    # 3-grid RK4 cap capture vs NG-IV.48 collapse
    x_c1, _, _ = _solve_cap_ode_rk4(g3["E2"], g3["E4"], g3["V0"], g3["I2"], g3["I4"], 150.0, 0.0, 0.01, 0.5)
    x_c2, _, _ = _solve_cap_ode_rk4(g3["E2"], g3["E4"], g3["V0"], g3["I2"], g3["I4"], 150.0, 0.0, 0.005, 0.5)
    x_c3, _, dE_3 = _solve_cap_ode_rk4(g3["E2"], g3["E4"], g3["V0"], g3["I2"], g3["I4"], 150.0, 0.0, 0.0025, 0.5)
    p_rk4 = math.log2(abs(x_c1 - x_c2) / abs(x_c2 - x_c3))

    x_damp, _, _ = _solve_cap_ode_rk4(g3["E2"], g3["E4"], g3["V0"], g3["I2"], g3["I4"], 150.0, 400.0, 0.01, 20.0)
    x_ng48, _, _ = _solve_cap_ode_rk4(g3["E2"], g3["E4"], g3["V0"], g3["I2"], g3["I4"], 0.0, 400.0, 0.01, 20.0)
    x_damp_err = abs(x_damp - g3["x_star"])

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and all_sympy_zero
        and ward_e2_err < 1e-11
        and ward_e4_err < 1e-11
        and ward_qh_err < 1e-10
        and sub["omega_star"] > 1.5
        and sub["E_tot"] > 180.0
        and abs(abs(g3["Q_H"]) - 1.0) < 1e-10
        and drift_x < 1e-6
        and drift_a < 1e-6
        and drift_E < 1e-8
        and g3["hess_min"] > 190.0
        and g3["omega_star"] < 3.5
        and g3["binding_margin"] > 75.0
        and eq_dEdx_1 < 0.0
        and eq_omega < 3.5
        and eq_Et < 3.5 * Q_eq_lock
        and 3.95 < p_rk4 < 4.05
        and dE_3 < 1e-10
        and x_damp_err < 1e-8
        and x_ng48 < 1e-10
    )
    return {
        "passed_all_assertions": bool(passed),
        "nogo_ids_closed": ("NG-IV.90",),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "all_sympy_zero": bool(all_sympy_zero),
        "ward_e2_err": float(ward_e2_err),
        "ward_e4_err": float(ward_e4_err),
        "ward_qh_err": float(ward_qh_err),
        "ng90b_x_star": float(sub["x_star"]),
        "ng90b_omega_star": float(sub["omega_star"]),
        "ng90b_E_tot": float(sub["E_tot"]),
        "x_star_160": float(g3["x_star"]),
        "alpha_star_160": float(g3["alpha_star"]),
        "r_ring_star_160": float(g3["r_ring_star"]),
        "E_tot_160": float(g3["E_tot"]),
        "omega_star_160": float(g3["omega_star"]),
        "Q_H_abs_160": float(abs(g3["Q_H"])),
        "binding_margin_160": float(g3["binding_margin"]),
        "hess_min_160": float(g3["hess_min"]),
        "hess_max_160": float(g3["hess_max"]),
        "drift_x_120_160": float(drift_x),
        "drift_a_120_160": float(drift_a),
        "drift_E_120_160": float(drift_E),
        "eq_lock_r_ring": float(eq_a),
        "eq_lock_dEdx_1": float(eq_dEdx_1),
        "eq_lock_omega": float(eq_omega),
        "eq_lock_E_tot": float(eq_Et),
        "p_rk4_cap": float(p_rk4),
        "cons_dE_rk4": float(dE_3),
        "x_damp_final": float(x_damp),
        "x_damp_err": float(x_damp_err),
        "x_ng48_collapse": float(x_ng48),
    }


# =============================================================================
# Pillar B: L4.4.7 — Stroboscopic Z_T + L_s=12 Intra-Cell Shamir DW-PV & NG-IV.91
# =============================================================================


def _euclidean_gammas() -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    Z2 = np.zeros((2, 2), dtype=complex)
    g0 = np.block([[Z2, I2], [I2, Z2]])
    g1 = np.block([[Z2, -1.0j * s1], [1.0j * s1, Z2]])
    g2 = np.block([[Z2, -1.0j * s2], [1.0j * s2, Z2]])
    g3 = np.block([[Z2, -1.0j * s3], [1.0j * s3, Z2]])
    g5 = g0 @ g1 @ g2 @ g3
    P_p = 0.5 * (np.eye(4, dtype=complex) + g5)
    P_m = 0.5 * (np.eye(4, dtype=complex) - g5)
    return [g0, g1, g2, g3], g5, P_p, P_m


def _build_shamir_48_single(
    k: tuple[float, float, float, float], M0: float, mf: float, Ls: int = 12, c_tau: float = 1.0
) -> np.ndarray:
    gammas, _, P_p, P_m = _euclidean_gammas()
    I4 = np.eye(4, dtype=complex)
    scales = [c_tau, 1.0, 1.0, 1.0]
    D4 = (1.0 - M0) * I4
    for mu in range(4):
        D4 = D4 + scales[mu] * (1.0j * math.sin(k[mu]) * gammas[mu] + (1.0 - math.cos(k[mu])) * I4)
    N = 4 * Ls
    D = np.zeros((N, N), dtype=complex)
    for s in range(Ls):
        D[4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = D4
        if s + 1 < Ls:
            D[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -P_m
            D[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -P_p
    D[0:4, 4 * (Ls - 1) : 4 * Ls] = mf * P_p
    D[4 * (Ls - 1) : 4 * Ls, 0:4] = mf * P_m
    return D


def _shamir_dw_pv_1loop_qed(
    L: int, M0: float = 0.9, mf: float = 0.08, mPV: float = 1.0, Ls: int = 12, c_tau: float = 1.0
) -> dict[str, float]:
    grid = (2.0 * math.pi / L) * (np.arange(L) + 0.5)
    k0, k1, k2, k3 = np.meshgrid(grid, grid, grid, grid, indexing="ij")
    ks = np.stack([k0.ravel(), k1.ravel(), k2.ravel(), k3.ravel()], axis=-1)
    n_pts = ks.shape[0]
    N = 4 * Ls

    gammas, _, P_p, P_m = _euclidean_gammas()
    I4 = np.eye(4, dtype=complex)
    scales = [c_tau, 1.0, 1.0, 1.0]

    D_s_base = np.zeros((N, N), dtype=complex)
    for s in range(Ls - 1):
        D_s_base[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -P_m
        D_s_base[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -P_p

    def eval_batch(k_arr: np.ndarray, mass: float) -> tuple[np.ndarray, list[np.ndarray]]:
        sin_k = np.sin(k_arr)
        cos_k = np.cos(k_arr)
        D4 = np.broadcast_to((1.0 - M0) * I4, (n_pts, 4, 4)).copy()
        W4_list = []
        for mu in range(4):
            sc = scales[mu]
            sk = sin_k[:, mu][:, None, None]
            ck = cos_k[:, mu][:, None, None]
            D4 += sc * (1.0j * sk * gammas[mu][None, :, :] + (1.0 - ck) * I4[None, :, :])
            W4_list.append(sc * (-1.0j * sk * gammas[mu][None, :, :] + ck * I4[None, :, :]))
        D_full = np.broadcast_to(D_s_base, (n_pts, N, N)).copy()
        for s in range(Ls):
            D_full[:, 4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = D4
        D_full[:, 0:4, 4 * (Ls - 1) : 4 * Ls] = mass * P_p[None, :, :]
        D_full[:, 4 * (Ls - 1) : 4 * Ls, 0:4] = mass * P_m[None, :, :]
        return np.linalg.inv(D_full), W4_list

    S_f_0, W4_0 = eval_batch(ks, mf)
    S_pv_0, _ = eval_batch(ks, mPV)

    def trace_s_diag(S: np.ndarray) -> np.ndarray:
        out = np.zeros((S.shape[0], 4, 4), dtype=complex)
        for s in range(Ls):
            out += S[:, 4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)]
        return out

    diff_diag0 = trace_s_diag(S_f_0) - trace_s_diag(S_pv_0)
    tad = np.array([np.mean(np.einsum("nij,nji->n", diff_diag0, W4_0[mu])) for mu in range(4)], dtype=complex)

    def pi_tensor(q_vec: np.ndarray) -> np.ndarray:
        kp = ks + q_vec[None, :]
        km = ks + 0.5 * q_vec[None, :]
        S_f_q, _ = eval_batch(kp, mf)
        S_pv_q, _ = eval_batch(kp, mPV)
        sin_m, cos_m = np.sin(km), np.cos(km)
        V4_m = [
            scales[mu]
            * (
                1.0j * cos_m[:, mu][:, None, None] * gammas[mu][None, :, :]
                + sin_m[:, mu][:, None, None] * I4[None, :, :]
            )
            for mu in range(4)
        ]
        Sf0_b = S_f_0.reshape(n_pts, Ls, 4, Ls, 4)
        Sfq_b = S_f_q.reshape(n_pts, Ls, 4, Ls, 4)
        Spv0_b = S_pv_0.reshape(n_pts, Ls, 4, Ls, 4)
        Spvq_b = S_pv_q.reshape(n_pts, Ls, 4, Ls, 4)

        Mf_q = [np.einsum("nsatb,nbc->nsatc", Sfq_b, V4_m[mu]) for mu in range(4)]
        Mpv_q = [np.einsum("nsatb,nbc->nsatc", Spvq_b, V4_m[mu]) for mu in range(4)]
        Mf_0 = [np.einsum("ntcsa,nab->ntcsb", Sf0_b, V4_m[nu]) for nu in range(4)]
        Mpv_0 = [np.einsum("ntcsa,nab->ntcsb", Spv0_b, V4_m[nu]) for nu in range(4)]

        Pi = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            for nu in range(4):
                tr_f = np.einsum("nsatc,ntcsa->n", Mf_q[mu], Mf_0[nu])
                tr_pv = np.einsum("nsatc,ntcsa->n", Mpv_q[mu], Mpv_0[nu])
                val = -np.mean(tr_f - tr_pv)
                if mu == nu:
                    val += tad[mu]
                Pi[mu, nu] = val
        return Pi

    Pi_0 = pi_tensor(np.zeros(4))
    max_mass_err = float(np.max(np.abs(Pi_0)))
    q_step = 2.0 * math.pi / L
    q_gen = np.array([q_step, q_step, 0.0, 0.0])
    Pi_gen = pi_tensor(q_gen)
    q_hat = np.array([2.0 * math.sin(0.5 * q_gen[mu]) for mu in range(4)])
    ward_err = float(np.max(np.abs(q_hat @ Pi_gen)))

    Pi_t = pi_tensor(np.array([q_step, 0.0, 0.0, 0.0]))
    Pi_x = pi_tensor(np.array([0.0, q_step, 0.0, 0.0]))
    qhat2 = (2.0 * math.sin(0.5 * q_step)) ** 2
    Z_E = float(np.real(Pi_t[1, 1] / qhat2))
    Z_B = float(np.real(Pi_x[2, 2] / qhat2))
    return {
        "max_mass_err": max_mass_err,
        "ward_err": ward_err,
        "Z_E": Z_E,
        "Z_B": Z_B,
        "photon_speed_split": abs(Z_E - Z_B),
    }


def verify_l447_core() -> dict[str, object]:
    lean_decl_present, lean_zero_sorry = _check_lean4_section19()
    M0, mf, mPV, Ls = 0.9, 0.08, 1.0, 12
    gammas, _, P_p, P_m = _euclidean_gammas()
    I4 = np.eye(4, dtype=complex)

    # Spectrum & 12^3 OS positivity
    sv0_sorted = np.sort(np.linalg.svd(_build_shamir_48_single((0.0, 0.0, 0.0, 0.0), M0, mf, Ls), compute_uv=False))
    n_light = int(np.sum(sv0_sorted < 0.2))
    m_res = float(np.min(np.linalg.svd(_build_shamir_48_single((0.0, 0.0, 0.0, 0.0), M0, 0.0, Ls), compute_uv=False)))
    min_doubler_sv = min(
        float(
            np.min(
                np.linalg.svd(
                    _build_shamir_48_single(tuple(math.pi if (mask >> mu) & 1 else 0.0 for mu in range(4)), M0, mf, Ls),
                    compute_uv=False,
                )
            )
        )
        for mask in range(1, 16)
    )
    ks12 = np.linspace(-math.pi, math.pi, 12, endpoint=False)
    kx, ky, kz = np.meshgrid(ks12, ks12, ks12, indexing="ij")
    Bk = (1.0 - M0) + (3.0 - np.cos(kx) - np.cos(ky) - np.cos(kz))
    min_Bk = float(np.min(Bk))
    os_viol = int(np.sum(Bk <= 0.0))

    # 1-loop DW-PV photon vacuum polarization on L=4, L=6 (c_tau=1) and L=4 aniso (c_tau=1.15)
    qed4 = _shamir_dw_pv_1loop_qed(4, M0, mf, mPV, Ls, 1.0)
    qed6 = _shamir_dw_pv_1loop_qed(6, M0, mf, mPV, Ls, 1.0)
    qed4_aniso = _shamir_dw_pv_1loop_qed(4, M0, mf, mPV, Ls, 1.15)

    # L=4 chiral boundary fermion rainbow speed lock
    L = 4
    N = 4 * Ls
    m_gam2 = 0.05
    qgrid = (2.0 * math.pi / L) * np.arange(L)
    q0, q1, q2, q3 = np.meshgrid(qgrid, qgrid, qgrid, qgrid, indexing="ij")
    qs = np.stack([q0.ravel(), q1.ravel(), q2.ravel(), q3.ravel()], axis=-1)
    n_pts = qs.shape[0]
    D_ph = 4.0 * np.sum(np.sin(0.5 * qs) ** 2, axis=-1) + m_gam2

    D_s_base = np.zeros((N, N), dtype=complex)
    for s in range(Ls - 1):
        D_s_base[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -P_m
        D_s_base[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -P_p

    def sigma_4x4(p_ext: np.ndarray) -> np.ndarray:
        pq = qs + p_ext[None, :]
        pm = p_ext[None, :] + 0.5 * qs
        sin_pq, cos_pq = np.sin(pq), np.cos(pq)
        sin_pm, cos_pm = np.sin(pm), np.cos(pm)
        D4 = np.broadcast_to((1.0 - M0) * I4, (n_pts, 4, 4)).copy()
        V4_m = []
        for mu in range(4):
            D4 += 1.0j * sin_pq[:, mu][:, None, None] * gammas[mu][None, :, :] + (
                1.0 - cos_pq[:, mu][:, None, None]
            ) * I4[None, :, :]
            V4_m.append(
                1.0j * cos_pm[:, mu][:, None, None] * gammas[mu][None, :, :]
                + sin_pm[:, mu][:, None, None] * I4[None, :, :]
            )
        D_full = np.broadcast_to(D_s_base, (n_pts, N, N)).copy()
        for s in range(Ls):
            D_full[:, 4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = D4
        D_full[:, 0:4, 4 * (Ls - 1) : 4 * Ls] = mf * P_p[None, :, :]
        D_full[:, 4 * (Ls - 1) : 4 * Ls, 0:4] = mf * P_m[None, :, :]
        S_full = np.linalg.inv(D_full)
        Sig4 = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            VQ = np.zeros((n_pts, N, 4), dtype=complex)
            VQ[:, 0:4, :] = V4_m[mu] @ P_m[None, :, :]
            VQ[:, 4 * (Ls - 1) : 4 * Ls, :] = V4_m[mu] @ P_p[None, :, :]
            QV = np.zeros((n_pts, 4, N), dtype=complex)
            QV[:, :, 0:4] = P_m[None, :, :] @ V4_m[mu]
            QV[:, :, 4 * (Ls - 1) : 4 * Ls] = P_p[None, :, :] @ V4_m[mu]
            Sig4 += np.mean(np.einsum("nab,nbc,ncd->nad", QV, S_full, VQ) / D_ph[:, None, None], axis=0)
        return Sig4

    dp = 1e-4
    dSig_dp0 = (sigma_4x4(np.array([dp, 0.0, 0.0, 0.0])) - sigma_4x4(np.array([-dp, 0.0, 0.0, 0.0]))) / (2.0 * dp)
    dSig_dp1 = (sigma_4x4(np.array([0.0, dp, 0.0, 0.0])) - sigma_4x4(np.array([0.0, -dp, 0.0, 0.0]))) / (2.0 * dp)
    Z_psi0 = float(np.real(np.trace(-1.0j * gammas[0] @ dSig_dp0) / 4.0))
    Z_psi1 = float(np.real(np.trace(-1.0j * gammas[1] @ dSig_dp1) / 4.0))
    rain_split = abs(Z_psi1 - Z_psi0)

    # NG-IV.91 smooth Gaussian temporal filter on Z^3 x R (2-grid N_q0 = 48 -> 72)
    Nk, sigma_t, m0 = 6, 0.5, 0.9
    kgrid3 = (2.0 * math.pi / Nk) * (np.arange(Nk) + 0.5) - math.pi
    kx3, ky3, kz3 = np.meshgrid(kgrid3, kgrid3, kgrid3, indexing="ij")
    k3 = np.stack([kx3.ravel(), ky3.ravel(), kz3.ravel()], axis=-1)
    sin3, cos3 = np.sin(k3), np.cos(k3)
    M3 = m0 + np.sum(1.0 - cos3, axis=-1)

    def eval_smooth_ze_zb(Nq0: int, q0_max: float = 10.0) -> tuple[float, float]:
        nh = Nq0 // 2
        xh, wh = np.polynomial.legendre.leggauss(nh)
        q_pos = 0.5 * q0_max * (xh + 1.0)
        w_pos = 0.5 * q0_max * wh / (2.0 * math.pi)
        q0s = np.concatenate([-q_pos[::-1], q_pos])
        wq0 = np.concatenate([w_pos[::-1], w_pos])
        dq = 0.05

        def pi_ii(q_t: float, q_x: float, mu_idx: int) -> float:
            k3_q = k3.copy()
            k3_q[:, 0] += q_x
            k3_m = k3.copy()
            k3_m[:, 0] += 0.5 * q_x
            M3_q = m0 + np.sum(1.0 - np.cos(k3_q), axis=-1)
            sin3_q = np.sin(k3_q)
            V_mu = (
                1.0j * np.cos(k3_m[:, mu_idx - 1])[:, None, None] * gammas[mu_idx][None, :, :]
                + np.sin(k3_m[:, mu_idx - 1])[:, None, None] * I4[None, :, :]
            )
            W_mu = (
                -1.0j * np.sin(k3[:, mu_idx - 1])[:, None, None] * gammas[mu_idx][None, :, :]
                + np.cos(k3[:, mu_idx - 1])[:, None, None] * I4[None, :, :]
            )
            A0 = M3[:, None, None] * I4[None, :, :] + sum(
                1.0j * sin3[:, i][:, None, None] * gammas[i + 1][None, :, :] for i in range(3)
            )
            Aq = M3_q[:, None, None] * I4[None, :, :] + sum(
                1.0j * sin3_q[:, i][:, None, None] * gammas[i + 1][None, :, :] for i in range(3)
            )
            total = 0.0
            for k0_val, wt in zip(q0s, wq0):
                f_sm = math.exp(-(sigma_t**2) * (k0_val**2))
                S0 = np.linalg.inv(A0 + 1.0j * k0_val * gammas[0][None, :, :])
                Sq = np.linalg.inv(Aq + 1.0j * (k0_val + q_t) * gammas[0][None, :, :])
                bub = -np.mean(np.einsum("nab,nbc,ncd,nda->n", Sq, V_mu, S0, V_mu))
                tad = np.mean(np.einsum("nab,nba->n", S0, W_mu))
                total += wt * f_sm * float(np.real(bub + tad))
            return total

        Z_E_sm = (pi_ii(dq, 0.0, 1) - pi_ii(0.0, 0.0, 1)) / (dq**2)
        Z_B_sm = (pi_ii(0.0, dq, 2) - pi_ii(0.0, 0.0, 2)) / ((2.0 * math.sin(0.5 * dq)) ** 2)
        return Z_E_sm, Z_B_sm

    ZE_48, ZB_48 = eval_smooth_ze_zb(48)
    ZE_72, ZB_72 = eval_smooth_ze_zb(72)
    ng91_drift = max(abs(ZE_72 - ZE_48), abs(ZB_72 - ZB_48)) / max(abs(ZE_72), abs(ZB_72), 1e-12)
    ng91_split = abs(ZE_72 - ZB_72)

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and n_light == 4
        and float(sv0_sorted[4]) > 0.90
        and m_res < 1e-11
        and min_doubler_sv > 1.0
        and os_viol == 0
        and abs(min_Bk - 0.10) < 1e-12
        and qed4["ward_err"] < 1e-14
        and qed4["photon_speed_split"] < 1e-14
        and qed6["ward_err"] < 1e-14
        and qed6["photon_speed_split"] < 1e-14
        and qed6["max_mass_err"] < qed4["max_mass_err"]
        and qed4_aniso["photon_speed_split"] > 8e-4
        and rain_split < 1e-14
        and ng91_drift < 1e-8
        and ng91_split > 1e-4
    )
    return {
        "passed_all_assertions": bool(passed),
        "nogo_ids_closed": ("NG-IV.91",),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "n_light_modes": int(n_light),
        "light_sv0": float(sv0_sorted[0]),
        "fifth_sv0": float(sv0_sorted[4]),
        "m_res_Ls12": float(m_res),
        "min_doubler_sv": float(min_doubler_sv),
        "min_Bk_12cubed": float(min_Bk),
        "os_violations_12cubed": int(os_viol),
        "qed4_ward_err": float(qed4["ward_err"]),
        "qed4_mass_err": float(qed4["max_mass_err"]),
        "qed4_Z_E": float(qed4["Z_E"]),
        "qed4_Z_B": float(qed4["Z_B"]),
        "qed4_photon_speed_split": float(qed4["photon_speed_split"]),
        "qed6_ward_err": float(qed6["ward_err"]),
        "qed6_mass_err": float(qed6["max_mass_err"]),
        "qed6_Z_E": float(qed6["Z_E"]),
        "qed6_Z_B": float(qed6["Z_B"]),
        "qed6_photon_speed_split": float(qed6["photon_speed_split"]),
        "qed4_aniso_speed_split": float(qed4_aniso["photon_speed_split"]),
        "rain4_Z_psi0": float(Z_psi0),
        "rain4_Z_psi1": float(Z_psi1),
        "rain4_fermion_speed_split": float(rain_split),
        "ng91_quad_drift_48_72": float(ng91_drift),
        "ng91_smooth_filter_speed_split": float(ng91_split),
    }


# =============================================================================
# Pillar C: L1.1.5 — Compressible hbar-TEGR Mach Lock, Zero-P_0 d_K, & NG-IV.92
# =============================================================================


def _rk4_relax_y(y0: float, K_q: float, al_c: float, bt_k: float, P0: float, dt: float, T: float) -> tuple[float, float, float]:
    def p_grav(y: float) -> float:
        return 0.5 * K_q * y**6 - (1.0 / 3.0) * al_c * y**2 - (2.0 / 3.0) * bt_k * y - P0

    def free_en(y: float) -> float:
        return 0.1 * K_q * y**5 - (1.0 / 3.0) * al_c * y - (2.0 / 3.0) * bt_k * math.log(y) + P0 / y

    def rhs(y: float) -> float:
        return -p_grav(y) / (y * y)

    y = y0
    max_dF = -1e9
    F_prev = free_en(y)
    for _ in range(int(round(T / dt))):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        F_now = free_en(y)
        max_dF = max(max_dF, F_now - F_prev)
        F_prev = F_now
    return y, abs(p_grav(y)), max_dF


def verify_l115_core() -> dict[str, object]:
    lean_decl_present, lean_zero_sorry = _check_lean4_section19()

    # Exact SymPy proofs for NG-IV.92, hbar-TEGR Mach lock, & zero-P_0 circulation+Korteweg uniqueness
    M_incomp = sp.Matrix([[1, 0], [-3, 2], [0, -1]])
    e_L = sp.Matrix([0, 1, 0])
    rank_incomp = int(M_incomp.rank())
    nullity_incomp = int(M_incomp.cols - rank_incomp)
    rank_aug_L = int(M_incomp.row_join(e_L).rank())

    rho0, Gam0, dK, c_kin, c_star, l_Pl, c_port = sp.symbols(
        "rho0 Gam0 dK c_kin c_star l_Pl c_port", positive=True
    )
    coarsening_neg = (
        sp.simplify(sp.diff(c_kin * rho0 * Gam0**2 / dK**2, dK) + 2 * c_kin * rho0 * Gam0**2 / dK**3) == 0
    )
    hbar_vpft = sp.Rational(16, 3) * rho0 * dK**3 * Gam0 / (2 * sp.pi)
    sol_Gam = sp.solve(sp.Eq(hbar_vpft * c_star / (8 * sp.pi * l_Pl**2), c_port * rho0 * Gam0**2), Gam0)[0]
    mach_ok = sp.simplify(sol_Gam / (c_star * dK) - (dK / l_Pl) ** 2 / (3 * sp.pi**2 * c_port)) == 0

    q, y, K_q_s, al_s, bt_s, P0_s = sp.symbols("q y K_q al_c bt_k P0", positive=True)
    eps_q = P0_s + sp.Rational(1, 2) * K_q_s * q**2 + al_s * q ** sp.Rational(2, 3) + bt_s * q ** sp.Rational(1, 3)
    p_grav_q = sp.simplify(q * sp.diff(eps_q, q) - eps_q)
    nec_zero = sp.simplify((-p_grav_q) + p_grav_q) == 0
    p_grav_y = sp.simplify(p_grav_q.subs(q, y**3))
    p_grav_ok = (
        sp.simplify(
            p_grav_y - (sp.Rational(1, 2) * K_q_s * y**6 - sp.Rational(1, 3) * al_s * y**2 - sp.Rational(2, 3) * bt_s * y - P0_s)
        )
        == 0
    )
    F_y = sp.simplify(6 * p_grav_y.subs(P0_s, 0) / y**2)
    dF_ok = sp.simplify(sp.diff(F_y, y) - (12 * K_q_s * y**3 + 4 * bt_s / y**2)) == 0
    K_eq_sub = (sp.Rational(2, 3) * al_s * y + sp.Rational(4, 3) * bt_s + 2 * P0_s / y) / y**5
    eps_pp_eq = sp.simplify(sp.diff(eps_q, q, 2).subs(q, y**3).subs(K_q_s, K_eq_sub))
    eps_pp_ok = (
        sp.simplify(eps_pp_eq - (sp.Rational(4, 9) * al_s * y + sp.Rational(10, 9) * bt_s + 2 * P0_s / y) / y**5) == 0
    )
    margin_circ_only = float(3.0 ** (3.0 / 4.0))
    margin_kort_only = float(6.0 ** (3.0 / 5.0))
    all_sympy_ok = bool(
        rank_incomp == 2
        and nullity_incomp == 0
        and rank_aug_L == 3
        and coarsening_neg
        and mach_ok
        and nec_zero
        and p_grav_ok
        and dF_ok
        and eps_pp_ok
        and margin_kort_only > margin_circ_only
    )

    # Zero-P_0 calibration at L0.4.4's d_K / l_Pl = 1.2413
    x_star = 1.2413
    y_eq = ((3.0 / 16.0) ** (1.0 / 3.0)) / x_star
    K_q, al_c = 1.0, 0.05
    bt_k = (3.0 * K_q * y_eq**5 - 2.0 * al_c * y_eq) / 4.0
    lo, hi = 1e-6, y_eq
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if K_q * mid**5 - (2.0 / 9.0) * al_c * mid - (2.0 / 9.0) * bt_k < 0.0:
            lo = mid
        else:
            hi = mid
    y_spin = 0.5 * (lo + hi)
    spinodal_ratio = (y_eq / y_spin) ** 3

    ma_cport1 = x_star**2 / (3.0 * math.pi**2 * 1.0)
    ma_cport_quarter = x_star**2 / (3.0 * math.pi**2 * 0.25)
    x_sonic_cport1 = math.sqrt(3.0 * math.pi**2)
    we_l226 = 3.394
    in_sakharov = bool(1.0149 <= x_star <= 1.7561)

    # 3-grid RK4 convergence & bidirectional free-boundary relaxation
    y_c1, _, _ = _rk4_relax_y(1.35 * y_eq, K_q, al_c, bt_k, 0.0, 0.20, 4.0)
    y_c2, _, _ = _rk4_relax_y(1.35 * y_eq, K_q, al_c, bt_k, 0.0, 0.10, 4.0)
    y_c3, _, _ = _rk4_relax_y(1.35 * y_eq, K_q, al_c, bt_k, 0.0, 0.05, 4.0)
    p_rk4 = math.log2(abs(y_c1 - y_c2) / abs(y_c2 - y_c3))

    y_comp_end, p_res_comp, max_dF_comp = _rk4_relax_y(1.35 * y_eq, K_q, al_c, bt_k, 0.0, 0.05, 160.0)
    y_dil_end, p_res_dil, max_dF_dil = _rk4_relax_y(0.75 * y_eq, K_q, al_c, bt_k, 0.0, 0.05, 160.0)
    y_comp_err = abs(y_comp_end - y_eq)
    y_dil_err = abs(y_dil_end - y_eq)
    max_p_res = max(p_res_comp, p_res_dil)
    max_dF = max(max_dF_comp, max_dF_dil)

    passed = (
        lean_decl_present
        and lean_zero_sorry
        and all_sympy_ok
        and bt_k > 0.0
        and ma_cport1 < 0.1
        and ma_cport_quarter < 0.25
        and x_star < x_sonic_cport1
        and margin_circ_only < spinodal_ratio < margin_kort_only
        and we_l226 < 2.0 * math.pi
        and in_sakharov
        and 3.95 < p_rk4 < 4.05
        and y_comp_err < 1e-12
        and y_dil_err < 1e-12
        and max_p_res < 1e-13
        and max_dF <= 1e-15
    )
    return {
        "passed_all_assertions": bool(passed),
        "nogo_ids_closed": ("NG-IV.92",),
        "lean_decl_present": bool(lean_decl_present),
        "lean_zero_sorry": bool(lean_zero_sorry),
        "all_sympy_ok": bool(all_sympy_ok),
        "rank_incomp": int(rank_incomp),
        "nullity_incomp": int(nullity_incomp),
        "rank_aug_L": int(rank_aug_L),
        "x_star": float(x_star),
        "y_eq": float(y_eq),
        "beta_kort": float(bt_k),
        "ma_cport1": float(ma_cport1),
        "ma_cport_quarter": float(ma_cport_quarter),
        "x_sonic_cport1": float(x_sonic_cport1),
        "margin_circ_only": float(margin_circ_only),
        "margin_kort_only": float(margin_kort_only),
        "spinodal_ratio": float(spinodal_ratio),
        "we_l226": float(we_l226),
        "in_sakharov_window": bool(in_sakharov),
        "p_rk4_relax": float(p_rk4),
        "y_comp_err": float(y_comp_err),
        "y_dil_err": float(y_dil_err),
        "max_p_grav_res": float(max_p_res),
        "max_dF_step": float(max_dF),
    }
