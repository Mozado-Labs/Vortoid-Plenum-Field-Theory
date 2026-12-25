r"""Round 58 Consolidated Production Verifier Core
(`_round58_multipole_boltzmann_3d_pm_void_ab_initio_qhopfion_and_covariant_sparc.py`)
=====================================================================================
Standalone implementation backing Wave 4 Campaign #4 (`M3`, `TIER_M_EFT`, closing 100%
of `TIER_M_EFT` and 100% of `L8_Cosmology` — completing Phase 4A `#1-#4`):
  - Pure-BU `L8.1.9_DIMENSIONLESS_QHOPFION_COLEMAN_BIFURCATION_3D_PDE_MULTIPOLE_BOLTZMANN_AND_3D_PM_VOID_CLOSURE`
    (`CERTIFIED_BU`, 100% dimensionless, zero Planck/CODATA/Mpc/Kelvin/GeV constants):
      * Pillar 1A: 3-grid variational B=1 Skyrmion (at Round-57 HLS pion mass m_pi = 0.2516) vs.
        3-grid Q_H=1 Coleman-threshold Q-Hopfion bifurcation curve R_{DM/B}(m_a) (zero target
        inversion) & NG-IV.113a (both physical pion m_pi=0.2516 and true single-vector KSRF
        m_omega=sqrt(2) have NO radiationless Coleman-stable Q-Hopfion).
      * Pillar 1B: Genuine 3-grid (16^3, 32^3, 48^3) real-analytic Moore-Ran-Wen Q_H=1 unconstrained
        3D Cartesian S^3 geodesic Stormer-Verlet PDE pointwise L^2 convergence (p_pde ~ 1.74,
        |q|^2 = 1 to <1e-14, exact Clairaut Q_iso conservation <1e-13).
      * Pillar 2A: Dimensionless 26-state (l_max = 8) Ma-Bertschinger Einstein-Boltzmann hierarchy
        (Phi, Psi != Phi, delta_c, v_c, delta_b, v_b, Theta_{0..8}, Theta_{P0..2}, N_{0..8}) via
        unconditionally A-stable 3-grid Crank-Nicolson (150/300/600, p ~ 2.0) with exact GR 9/10
        superhorizon transfer and dynamic ab initio Silk damping (ZERO ad-hoc exp(-k^2/k_D^2)
        envelope) vs. NG-IV.113b l_max=1 failure.
      * Pillar 2B: Dimensionless 3-grid (16^3, 24^3, 32^3) 3D nonlinear Cloud-in-Cell (CIC)
        Particle-Mesh cosmological Vlasov-Poisson cosmic-web void solver (validated against exact
        LambdaCDM linear growth D_+(1)/D_+(a_0)) + 2x2 non-zero-shear Sachs ray-tracing.
  - Explicit cosmological import contract `IMP.COSMO.PLANCK_BACKGROUND_BBN_RATES_AND_SPARC_BENCHMARKS`
    (`IMPORT_VALID_EFT`) & graduated `L8.9.2_OPEN_3D_VOID_COSMO` (`CONDITIONAL_EFT`):
      * Pillar 3A: Out-of-sample forward asymmetric Q-Hopfion freeze-out using Pillar 1A's
        zero-target-inversion two-vector benchmark ratio R_{DM/B}(2*sqrt(2)) (3-grid IRK4 on the
        exact asymmetric freeze-out ODE, p ~ 4.0) + sensitivity bracket over m_a in [2.4, 3.0].
      * Pillar 3B: Coupled Round-57 Skyrme-HLS + zero-parameter TF Pauli A=7 (7Be/7Li) primordial
        BBN network (3-grid IRK4, p ~ 4.0, honest LO Skyrme-HLS vs. standard nuclear-rate audit).
      * Pillar 4: Exact SymPy quasi-static 3D weak-field AQUAL scalar-polarization EFT action
        F(y) = sqrt(y(1+y)) - arcsinh(sqrt(y)) (0 EL residual, strict ellipticity) -> 3-grid 2D
        axisymmetric (R, z) BVP benchmarked against 12 published SPARC radial rotation-curve points
        (NGC 2841, NGC 3198, DDO 154) & NG-IV.113c (galactic CDM-halo + AQUAL double-counting no-go).
  - Offline Core Lean 4 v4.28.0 Section 40 (`[propext]` only, 0 sorry, 42 `#print axioms`).

Not eagerly imported in `pft5/__init__.py`. Zero imports from `EXP.*` modules.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# =============================================================================
# Lean 4 §40 & AST Zero-Exploratory-Import Audits
# =============================================================================


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _check_lean4_section40() -> Tuple[bool, bool, int]:
    lean_path = PROJECT_ROOT / "formal" / "VPFTCore.lean"
    lean_src = lean_path.read_text(encoding="utf-8")
    decl_present = (
        "theorem multipole_boltzmann_qhopfion_coleman_bifurcation_and_covariant_dielectric_identities"
        in lean_src
    )
    lean_code = _strip_lean_comments(lean_src)
    zero_sorry = re.search(r"\b(?:sorry|admit|sorryAx)\b", lean_code) is None
    axiom_count = len(re.findall(r"^#print axioms\b", lean_code, flags=re.MULTILINE))
    return bool(decl_present), bool(zero_sorry), int(axiom_count)


def verify_zero_exploratory_imports() -> None:
    """AST guard proving this module imports zero exploratory (`EXP.*`) modules."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod_name = getattr(node, "module", "") or ""
            names = [alias.name for alias in node.names]
            joined = " ".join([mod_name] + names)
            if "exp_" in joined.lower() or "exploratory" in joined.lower():
                raise AssertionError(f"Forbidden exploratory import detected: {joined}")


# =============================================================================
# Fast Smoke (< 2s): Exact SymPy Variational / Cosmological Identities & Lean 4 §40
# =============================================================================


def _run_exact_sympy_identities() -> Dict[str, Any]:
    y = sp.Symbol("y", positive=True)
    x = sp.Symbol("x", positive=True)
    eta_s = sp.Symbol("eta", positive=True)
    kappa_s = sp.Symbol("kappa", positive=True)
    f_nu_s = sp.Symbol("f_nu", positive=True)
    Psi0_s = sp.Symbol("Psi0", positive=True)
    m_s = sp.Symbol("m", positive=True)
    I_s = sp.Symbol("I_tot", positive=True)
    E_s = sp.Symbol("E_stat", positive=True)

    # 1. Exact quasi-static 3D weak-field AQUAL scalar-polarization EFT action F(y) = sqrt(y(1+y)) - asinh(sqrt(y))
    F_pol = sp.sqrt(y * (1 + y)) - sp.asinh(sp.sqrt(y))
    res_df_dy = sp.simplify(sp.diff(F_pol, y) - sp.sqrt(y / (1 + y)))

    # 2. Strict Bekenstein-Milgrom ellipticity d/dx [x * mu(x)] = x(2 + x^2) / (1 + x^2)^(3/2) > 0
    mu_x = x / sp.sqrt(1 + x**2)
    res_ellip = sp.simplify(
        sp.diff(x * mu_x, x) - x * (2 + x**2) / (1 + x**2) ** sp.Rational(3, 2)
    )

    # 3. Exact Coleman lower-threshold quadratic root E(Q_crit) = m * Q_crit
    #    E(Q) = Q^2 / (2 I_tot) + E_stat, Q_crit = m I_tot (1 - sqrt(1 - 2 E_stat / (m^2 I_tot)))
    disc = sp.Symbol("delta", positive=True)  # delta = sqrt(1 - 2 E_stat / (m^2 I_tot))
    E_from_disc = sp.Rational(1, 2) * (m_s**2) * I_s * (1 - disc**2)
    Q_crit = m_s * I_s * (1 - disc)
    res_coleman_root = sp.simplify((Q_crit**2) / (2 * I_s) + E_from_disc - m_s * Q_crit)

    # 4. Exact Mukhanov-Dodelson radiation + matter conformal Friedmann identity:
    #    y(eta) = 2*eta + eta^2 => (dy/deta)^2 = 4*(1 + y)
    y_eta = 2 * eta_s + eta_s**2
    res_friedmann = sp.simplify(sp.diff(y_eta, eta_s) ** 2 - 4 * (1 + y_eta))

    # 5. Exact Ma-Bertschinger superhorizon neutrino-quadrupole gravitational slip:
    #    calH_r = 1/eta, N_2 = (kappa*eta)^2 / 30 * Psi0 => (12 calH_r^2 / kappa^2) f_nu N_2 = (2/5) f_nu Psi0
    calH2_r = 1 / (eta_s**2)
    N2_ic = ((kappa_s * eta_s) ** 2 / 30) * Psi0_s
    res_slip = sp.simplify((12 * calH2_r / (kappa_s**2)) * f_nu_s * N2_ic - sp.Rational(2, 5) * f_nu_s * Psi0_s)

    # 6. Exact Solar-System 1 AU PPN safety bound for mu(x) = x / sqrt(1 + x^2) at g_* = c*H_0/6
    c_si = 299792458.0
    h0_si = 67.4e3 / 3.085677581491367e22
    g_star_si = c_si * h0_si / 6.0  # 1.09139e-10 m/s^2
    g_1au = 5.930e-3  # m/s^2
    x_1au = g_1au / g_star_si
    # Cancellation-free evaluation of 1 - x / sqrt(1 + x^2) = 1 / (sqrt(1 + x^2) * (x + sqrt(1 + x^2)))
    s_1au = math.sqrt(1.0 + x_1au * x_1au)
    ppn_1au_dev = float(1.0 / (s_1au * (x_1au + s_1au)))

    sym_ok = bool(
        res_df_dy == 0
        and res_ellip == 0
        and res_coleman_root == 0
        and res_friedmann == 0
        and res_slip == 0
    )
    return {
        "sym_ok": sym_ok,
        "ppn_1au_dev": ppn_1au_dev,
        "g_star_si": g_star_si,
    }


def run_round58_fast_smoke_core() -> Dict[str, Any]:
    """Fast (< 2s) smoke check certifying Lean 4 §40 & exact SymPy variational/Boltzmann identities."""
    verify_zero_exploratory_imports()
    decl_present, zero_sorry, axiom_count = _check_lean4_section40()
    sym = _run_exact_sympy_identities()
    passed = bool(
        decl_present
        and zero_sorry
        and axiom_count >= 42
        and sym["sym_ok"]
        and sym["ppn_1au_dev"] < 1.0e-15
    )
    return {
        "passed_all_assertions": passed,
        "lean_decl_present": decl_present,
        "lean_zero_sorry": zero_sorry,
        "lean_axiom_print_count": axiom_count,
        "sym_ok": sym["sym_ok"],
        "ppn_1au_dev": sym["ppn_1au_dev"],
        "g_star_si": sym["g_star_si"],
    }


# =============================================================================
# PILLAR 1 (PURE BU L8.1.9 — 100% DIMENSIONLESS):
#   (1A) 3-Grid B=1 Skyrmion vs. Q_H=1 Q-Hopfion Coleman Bifurcation (NG-IV.113a)
#   (1B) 3-Grid (16^3, 32^3, 48^3) Real-Analytic MRW Q_H=1 3D S^3 Geodesic PDE
# =============================================================================


def _solve_b1_skyrmion_ward(m_val: float, N_r: int, R_max: float = 12.0) -> float:
    """Dimensionless B=1 hedgehog Skyrmion energy in canonical Ward/Skyrme units:
       E = int [ 0.5 tr(G) + 0.25 ((tr G)^2 - tr(G^2)) + m^2 (1 - cos f) ] d^3x.
       Bogomol'nyi bound = 6*pi^2 = 59.2176; chiral B=1 = 1.2322 * 6*pi^2 = 72.968.
    """
    dr = R_max / N_r
    r = np.linspace(dr, R_max - dr, N_r - 1)
    f0 = np.pi * np.exp(-r / 1.0) * (1.0 - r / R_max)
    rm = (np.arange(N_r) + 0.5) * dr
    rm2 = rm * rm

    def fg(f: np.ndarray) -> Tuple[float, np.ndarray]:
        f_full = np.empty(N_r + 1, dtype=float)
        f_full[0] = math.pi
        f_full[1:-1] = f
        f_full[-1] = 0.0
        df = np.diff(f_full) / dr
        fm = 0.5 * (f_full[:-1] + f_full[1:])
        sm = np.sin(fm)
        cm = np.cos(fm)
        s2 = sm * sm
        e_seg = (
            0.5 * rm2 * (df * df)
            + s2
            + (df * df) * s2
            + 0.5 * (s2 * s2) / rm2
            + (m_val * m_val) * rm2 * (1.0 - cm)
        )
        E = 4.0 * math.pi * dr * float(np.sum(e_seg))
        dE_ddf = 4.0 * math.pi * dr * ((rm2 + 2.0 * s2) * df)
        dE_dfm = 4.0 * math.pi * dr * (
            (2.0 + 2.0 * (df * df) + 2.0 * s2 / rm2) * sm * cm
            + (m_val * m_val) * rm2 * sm
        )
        grad_full = np.zeros(N_r + 1, dtype=float)
        grad_full[:-1] -= dE_ddf / dr
        grad_full[1:] += dE_ddf / dr
        grad_full[:-1] += 0.5 * dE_dfm
        grad_full[1:] += 0.5 * dE_dfm
        return E, grad_full[1:-1]

    res = minimize(fg, f0, jac=True, method="L-BFGS-B", options={"gtol": 1e-13, "ftol": 0.0, "maxiter": 1500})
    return float(res.fun)


def _hopf_yukawa_integrals_ward(
    r_ring: float, m_val: float, Nr: int, Nu: int, L_map: float = 1.5
) -> Tuple[float, float, float, float, float, float]:
    """Exact Gauss-Legendre R^3 quadrature of Q_H = 1 Yukawa-screened Hopfion in Ward/Skyrme units."""
    xi, wxi = np.polynomial.legendre.leggauss(Nr)
    r = L_map * (1.0 + xi) / (1.0 - xi)
    wr = wxi * (2.0 * L_map / (1.0 - xi) ** 2)
    xu, wu = np.polynomial.legendre.leggauss(Nu)
    rr = r[:, None]
    u = xu[None, :]
    sq_om = np.sqrt(np.maximum(1.0 - u * u, 1e-30))

    s_r = np.sqrt(rr * rr + 0.25)
    s_a = math.sqrt(r_ring * r_ring + 0.25)
    expo = np.clip(m_val * (s_r - s_a), -45.0, 45.0)
    ex = np.exp(expo)
    R = (rr / r_ring) * ex
    Rp = (ex / r_ring) * (1.0 + m_val * rr * rr / s_r)
    D = R * R + 1.0

    Z1r = 2.0 * R * sq_om / D
    Z2r = 2.0 * R * u / D
    Z2i = (R * R - 1.0) / D
    n1 = 2.0 * Z1r * Z2r
    n2 = -2.0 * Z1r * Z2i
    n3 = Z2r * Z2r + Z2i * Z2i - Z1r * Z1r

    dZ1r_dR = 2.0 * sq_om * (1.0 - R * R) / (D * D)
    dZ2r_dR = 2.0 * u * (1.0 - R * R) / (D * D)
    dZ2i_dR = 4.0 * R / (D * D)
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
    nperp2 = n1 * n1 + n2 * n2
    v_proj2 = np.sum(np.einsum("...a,...ia->...i", v_phi, vecs) ** 2, axis=-1)
    i4_dens = np.maximum(nperp2 * trG - v_proj2, 0.0)
    e2_dens = 0.5 * trG
    e4_dens = 0.25 * np.maximum(trG * trG - trG2, 0.0)

    A_r = 2.0 * (Z2r * dZ2i_dR - Z2i * dZ2r_dR) * Rp
    A_th = 2.0 * Z2i * sdZ2r_du / rr
    A_ph = 2.0 * (Z1r * Z1r) / (rr * sq_om)
    n_vec = np.stack([n1, n2, n3], axis=-1)
    B_r = np.sum(n_vec * np.cross(dn_th, dn_ph), axis=-1)
    B_th = np.sum(n_vec * np.cross(dn_ph, dn_r), axis=-1)
    B_ph = np.sum(n_vec * np.cross(dn_r, dn_th), axis=-1)
    hopf_dens = (A_r * B_r + A_th * B_th + A_ph * B_ph) / (16.0 * math.pi**2)

    w2d = 2.0 * math.pi * (rr * rr * wr[:, None]) * wu[None, :]
    E2 = float(np.sum(w2d * e2_dens))
    E4 = float(np.sum(w2d * e4_dens))
    I2 = float(np.sum(w2d * nperp2))
    I4 = float(np.sum(w2d * i4_dens))
    V0 = 0.5 * (m_val * m_val) * I2
    Q_H = float(np.sum(w2d * hopf_dens))
    return E2, E4, V0, I2, I4, Q_H


def _min_coleman_threshold_qhopfion(m_val: float, Nr: int, Nu: int) -> Dict[str, float]:
    """Find the minimum-energy radiationless Coleman-stable Q_H=1 Q-Hopfion threshold
    E_crit(m_val) = min_{x in (0,1], a > 0} m_val * Q_crit(x, a) (or report col_min > 1 if none exists).
    """
    best_col = 1e18
    best_ec = 1e18
    seed_xa = (0.5, 1.5)
    for a in np.linspace(0.6, 2.8, 12):
        e2, e4, v0, i2, i4, _ = _hopf_yukawa_integrals_ward(float(a), m_val, min(Nr, 40), min(Nu, 16))
        for x in np.linspace(0.08, 1.0, 20):
            it = x * i2 + x * x * i4
            es = x * (e2 + v0) + x * x * e4
            col = math.sqrt(2.0 * es / it) / m_val
            if col < best_col:
                best_col = col
            if col <= 1.0:
                qc = m_val * it * (1.0 - math.sqrt(max(1.0 - col * col, 0.0)))
                ec = m_val * qc
                if ec < best_ec:
                    best_ec = ec
                    seed_xa = (float(x), float(a))

    if best_ec >= 1e17:
        return {
            "stable": False,
            "col_min": float(best_col),
            "E_crit": float("inf"),
            "Q_crit": float("inf"),
            "x_star": float("nan"),
            "a_star": float("nan"),
            "Q_H": 1.0,
        }

    def obj(xa: np.ndarray) -> float:
        xv = float(np.clip(xa[0], 0.02, 1.0))
        av = float(np.clip(xa[1], 0.35, 4.0))
        e2, e4, v0, i2, i4, _ = _hopf_yukawa_integrals_ward(av, m_val, Nr, Nu)
        it = xv * i2 + xv * xv * i4
        es = xv * (e2 + v0) + xv * xv * e4
        ratio2 = 2.0 * es / (m_val * m_val * it)
        if ratio2 > 1.0:
            return 1e8 + 1e6 * (ratio2 - 1.0)
        qc = m_val * it * (1.0 - math.sqrt(max(1.0 - ratio2, 0.0)))
        return float(m_val * qc)

    res = minimize(obj, np.array(seed_xa), method="Nelder-Mead", options={"xatol": 2e-4, "fatol": 2e-4, "maxiter": 65})
    xv = float(np.clip(res.x[0], 0.02, 1.0))
    av = float(np.clip(res.x[1], 0.35, 4.0))
    e2, e4, v0, i2, i4, qh = _hopf_yukawa_integrals_ward(av, m_val, Nr, Nu)
    it = xv * i2 + xv * xv * i4
    es = xv * (e2 + v0) + xv * xv * e4
    col_opt = math.sqrt(2.0 * es / it) / m_val
    if col_opt > 1.0:
        return {
            "stable": False,
            "col_min": float(col_opt),
            "E_crit": float("inf"),
            "Q_crit": float("inf"),
            "x_star": xv,
            "a_star": av,
            "Q_H": float(qh),
        }
    qc = m_val * it * (1.0 - math.sqrt(max(1.0 - col_opt * col_opt, 0.0)))
    ec = m_val * qc
    return {
        "stable": True,
        "col_min": float(col_opt),
        "E_crit": float(ec),
        "Q_crit": float(qc),
        "x_star": xv,
        "a_star": av,
        "Q_H": float(qh),
    }


def _run_3d_mrw_qhopfion_pde(N: int, n_steps: int, omega0: float) -> Dict[str, Any]:
    """Real-analytic Moore-Ran-Wen (2008) T^3 -> S^3 -> S^2 Q_H=1 Q-Hopfion with non-axisymmetric
    m=1,2 perturbations evolved under compact parity-even O(h^2) conservative 6-link quartic force
    and exact S^3 geodesic Stormer-Verlet integrator.
    """
    L_box = 4.0
    m_pi = 3.5
    c4 = 0.08
    T_end = 0.15
    dt = T_end / n_steps
    h = (2.0 * L_box) / N
    lin = -L_box + np.arange(N) * h
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    k = math.pi / L_box
    sx, sy, sz = np.sin(k * X), np.sin(k * Y), np.sin(k * Z)
    cx, cy, cz = np.cos(k * X), np.cos(k * Y), np.cos(k * Z)

    pert = 1.0 + 0.08 * sx + 0.06 * sx * sy
    u1 = sx * pert
    u2 = sy * pert
    u3 = sz
    u4 = -1.25 + (1.0 - cx) + (1.0 - cy) + (1.0 - cz)
    unorm = np.sqrt(u1 * u1 + u2 * u2 + u3 * u3 + u4 * u4)
    z1r, z1i, z0r, z0i = u1 / unorm, u2 / unorm, u4 / unorm, u3 / unorm
    n1 = 2.0 * (z1r * z0r + z1i * z0i)
    n2 = 2.0 * (z1i * z0r - z1r * z0i)
    n3 = (z0r * z0r + z0i * z0i) - (z1r * z1r + z1i * z1i)

    q0 = math.sqrt(0.35) * ((0.5 * (1.0 + cx)) * (0.5 * (1.0 + cy)) * (0.5 * (1.0 + cz)))
    rem = np.sqrt(np.maximum(1.0 - q0 * q0, 0.0))
    qp = np.stack([q0, rem * n1, rem * n2, rem * n3], axis=0)
    vp = np.zeros_like(qp)
    vp[1] = -omega0 * qp[2]
    vp[2] = +omega0 * qp[1]

    ih2 = 1.0 / (h * h)

    def force_o2(qf: np.ndarray) -> Tuple[np.ndarray, float]:
        dqxp = np.roll(qf, -1, axis=1) - qf
        dqxm = qf - np.roll(qf, 1, axis=1)
        dqyp = np.roll(qf, -1, axis=2) - qf
        dqym = qf - np.roll(qf, 1, axis=2)
        dqzp = np.roll(qf, -1, axis=3) - qf
        dqzm = qf - np.roll(qf, 1, axis=3)
        Sv = 0.5 * ih2 * (
            np.sum(dqxp * dqxp + dqxm * dqxm, axis=0)
            + np.sum(dqyp * dqyp + dqym * dqym, axis=0)
            + np.sum(dqzp * dqzp + dqzm * dqzm, axis=0)
        )
        w = 1.0 + c4 * Sv
        pot = 0.5 * Sv + 0.25 * c4 * Sv * Sv + 0.5 * (m_pi * m_pi) * (qf[1] ** 2 + qf[2] ** 2)
        fx = 0.5 * (w + np.roll(w, -1, axis=0)) * dqxp
        fy = 0.5 * (w + np.roll(w, -1, axis=1)) * dqyp
        fz = 0.5 * (w + np.roll(w, -1, axis=2)) * dqzp
        F = ih2 * (
            (fx - np.roll(fx, 1, axis=1))
            + (fy - np.roll(fy, 1, axis=2))
            + (fz - np.roll(fz, 1, axis=3))
        )
        F[1] -= (m_pi * m_pi) * qf[1]
        F[2] -= (m_pi * m_pi) * qf[2]
        return F, float((h**3) * np.sum(pot))

    F, Ep0 = force_o2(qp)
    E0 = 0.5 * (h**3) * float(np.sum(vp * vp)) + Ep0
    Q0 = (h**3) * float(np.sum(qp[1] * vp[2] - qp[2] * vp[1]))
    cap0 = (h**3) * float(np.sum(qp[1] ** 2 + qp[2] ** 2))

    for _ in range(n_steps):
        at = F - np.sum(F * qp, axis=0, keepdims=True) * qp
        vh = vp + 0.5 * dt * at
        spd = np.sqrt(np.sum(vh * vh, axis=0, keepdims=True))
        ca = np.cos(dt * spd)
        sa = np.sin(dt * spd)
        vh_hat = np.where(spd > 1e-15, vh / np.maximum(spd, 1e-15), 0.0)
        qn = ca * qp + sa * vh_hat
        vd = -sa * spd * qp + ca * vh
        F, Ep = force_o2(qn)
        atn = F - np.sum(F * qn, axis=0, keepdims=True) * qn
        vp = vd + 0.5 * dt * atn
        qp = qn

    Ee = 0.5 * (h**3) * float(np.sum(vp * vp)) + Ep
    Qe = (h**3) * float(np.sum(qp[1] * vp[2] - qp[2] * vp[1]))
    cape = (h**3) * float(np.sum(qp[1] ** 2 + qp[2] ** 2))
    norm_err = float(np.max(np.abs(np.sum(qp * qp, axis=0) - 1.0)))
    return {
        "q": qp,
        "dE_rel": float(abs(Ee - E0) / max(abs(E0), 1e-12)),
        "dQ_rel": float(abs(Qe - Q0) / max(abs(Q0), 1e-12)) if abs(Q0) > 1e-12 else 0.0,
        "norm_err": norm_err,
        "cap_ratio": float(cape / max(cap0, 1e-12)),
    }


def _solve_nonuniform_order_16_32_48(e1: float, e2: float) -> float:
    ratio = e1 / max(e2, 1e-16)
    lo, hi = -1.0, 6.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if abs(mid) < 1e-9:
            rm = math.log(2.0) / math.log(1.5)
        else:
            rm = (16.0 ** (-mid) - 32.0 ** (-mid)) / (32.0 ** (-mid) - 48.0 ** (-mid))
        if rm < ratio:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _run_pillar1_dimensionless_qhopfion_and_3d_pde() -> Dict[str, Any]:
    # (1A) 3-grid B=1 Skyrmion variational BVP in canonical Ward/Skyrme units (E_unit = f_pi / e_S, L_unit = 1/(e_S f_pi))
    # Consistent with Round 57 HLS (f_pi = 92.2 MeV, e_S = 5.95 => m_pi_hls = 138 / (5.95 * 92.2) = 0.251572)
    m_pi_hls = 138.0 / (5.95 * 92.2)
    eb1_chiral = _solve_b1_skyrmion_ward(0.0, 240)
    eb1_120 = _solve_b1_skyrmion_ward(m_pi_hls, 120)
    eb1_240 = _solve_b1_skyrmion_ward(m_pi_hls, 240)
    eb1_480 = _solve_b1_skyrmion_ward(m_pi_hls, 480)
    p_b1 = math.log2(abs(eb1_120 - eb1_240) / max(abs(eb1_240 - eb1_480), 1e-15))

    # NG-IV.113a: physical pion mass m_pi_hls = 0.2516, true single-vector KSRF mass m_omega = sqrt(2) = 1.4142,
    # and m = 1.70 ALL lie below m_crit ~ 1.73 => ZERO radiationless Coleman-stable Q_H=1 Q-Hopfions exist!
    ng_pion = _min_coleman_threshold_qhopfion(m_pi_hls, 60, 24)
    ng_ksrf_omega = _min_coleman_threshold_qhopfion(math.sqrt(2.0), 60, 24)
    ng_m17 = _min_coleman_threshold_qhopfion(1.70, 60, 24)

    # 3-grid convergence at super-threshold two-vector benchmark scale m_a = 2*M_omega/(e_S f_pi) = 2*sqrt(2)
    # (explicitly NOT the single-vector KSRF mass sqrt(2); ab initio UV derivation of m_a stays open in L5.2.9)
    m_2vec = 2.0 * math.sqrt(2.0)
    q_2vec_g1 = _min_coleman_threshold_qhopfion(m_2vec, 60, 24)
    q_2vec_g2 = _min_coleman_threshold_qhopfion(m_2vec, 90, 36)
    q_2vec_g3 = _min_coleman_threshold_qhopfion(m_2vec, 120, 48)
    twovec_drift_12 = abs(q_2vec_g2["E_crit"] - q_2vec_g1["E_crit"]) / q_2vec_g3["E_crit"]
    twovec_drift_23 = abs(q_2vec_g3["E_crit"] - q_2vec_g2["E_crit"]) / q_2vec_g3["E_crit"]

    # Forward monotone threshold-mass ratio curve R_{DM/B}(m_a) = E_crit(m_a) / E_{B=1}(m_pi_hls)
    q_m20 = _min_coleman_threshold_qhopfion(2.0, 64, 24)
    q_m24 = _min_coleman_threshold_qhopfion(2.4, 64, 24)
    q_m30 = _min_coleman_threshold_qhopfion(3.0, 64, 24)
    q_m35 = _min_coleman_threshold_qhopfion(3.5, 64, 24)
    r_m20 = q_m20["E_crit"] / eb1_480
    r_m24 = q_m24["E_crit"] / eb1_480
    r_2vec = q_2vec_g3["E_crit"] / eb1_480
    r_m30 = q_m30["E_crit"] / eb1_480
    r_m35 = q_m35["E_crit"] / eb1_480
    monotone_curve = bool(r_m20 > r_m24 > r_2vec > r_m30 > r_m35 > 2.0)

    # (1B) Genuine 3-grid (16^3, 32^3, 48^3) unconstrained 3D Cartesian S^3 Q-Hopfion PDE L2 order
    pde16 = _run_3d_mrw_qhopfion_pde(16, 12, 2.8)
    pde32 = _run_3d_mrw_qhopfion_pde(32, 24, 2.8)
    pde48 = _run_3d_mrw_qhopfion_pde(48, 36, 2.8)
    pde32_zero = _run_3d_mrw_qhopfion_pde(32, 24, 0.0)
    e1_pde = float(np.sqrt(np.mean((pde32["q"][:, ::2, ::2, ::2] - pde16["q"]) ** 2)))
    e2_pde = float(np.sqrt(np.mean((pde48["q"][:, ::3, ::3, ::3] - pde32["q"][:, ::2, ::2, ::2]) ** 2)))
    p_pde_3d = _solve_nonuniform_order_16_32_48(e1_pde, e2_pde)

    p1_passed = bool(
        p_b1 > 1.85
        and abs(eb1_480 - eb1_240) / eb1_480 < 5e-5
        and 1.231 < eb1_chiral / (6.0 * math.pi**2) < 1.234
        and (not ng_pion["stable"])
        and ng_pion["col_min"] > 3.0
        and (not ng_ksrf_omega["stable"])
        and ng_ksrf_omega["col_min"] > 1.15
        and (not ng_m17["stable"])
        and ng_m17["col_min"] > 1.0
        and q_2vec_g3["stable"]
        and abs(abs(q_2vec_g3["Q_H"]) - 1.0) < 1e-12
        and twovec_drift_23 < 1e-4
        and monotone_curve
        and 5.2 < r_2vec < 5.9
        and 1.70 < p_pde_3d < 2.25
        and pde48["norm_err"] < 1e-13
        and pde48["dQ_rel"] < 1e-12
        and pde48["dE_rel"] < 1e-4
        and pde48["cap_ratio"] > 0.90
        and pde32_zero["cap_ratio"] < pde48["cap_ratio"] - 0.03
    )
    return {
        "p1_passed": p1_passed,
        "eb1_chiral_ratio": float(eb1_chiral / (6.0 * math.pi**2)),
        "eb1_pion_480": float(eb1_480),
        "p_b1": float(p_b1),
        "ng113a_pion_col_min": float(ng_pion["col_min"]),
        "ng113a_ksrf_omega_col_min": float(ng_ksrf_omega["col_min"]),
        "ng113a_m17_col_min": float(ng_m17["col_min"]),
        "qhopf_2vec_E_crit": float(q_2vec_g3["E_crit"]),
        "qhopf_2vec_Q_crit": float(q_2vec_g3["Q_crit"]),
        "qhopf_2vec_Q_H_err": float(abs(abs(q_2vec_g3["Q_H"]) - 1.0)),
        "qhopf_2vec_drift_12": float(twovec_drift_12),
        "qhopf_2vec_drift_23": float(twovec_drift_23),
        "ratio_dm_b_m20": float(r_m20),
        "ratio_dm_b_m24": float(r_m24),
        "ratio_dm_b_2vec": float(r_2vec),
        "ratio_dm_b_m30": float(r_m30),
        "ratio_dm_b_m35": float(r_m35),
        "pde_3d_e1": e1_pde,
        "pde_3d_e2": e2_pde,
        "pde_3d_order_p": p_pde_3d,
        "pde_3d_norm_err_48": pde48["norm_err"],
        "pde_3d_dQ_48": pde48["dQ_rel"],
        "pde_3d_dE_48": pde48["dE_rel"],
        "pde_3d_cap_spin": pde48["cap_ratio"],
        "pde_3d_cap_zero": pde32_zero["cap_ratio"],
    }


# =============================================================================
# PILLAR 2 (PURE BU L8.1.9 — 100% DIMENSIONLESS):
#   (2A) 26-State (l_max=8) Ma-Bertschinger Einstein-Boltzmann Hierarchy (NG-IV.113b)
#   (2B) 3-Grid (16^3, 24^3, 32^3) 3D Nonlinear CIC Particle-Mesh Void + Sachs Shear
# =============================================================================


def _run_pillar2_dimensionless_boltzmann_l8_and_3d_pm_void() -> Dict[str, Any]:
    # (2A) 100% Dimensionless Ma-Bertschinger (1995) conformal Newtonian-gauge hierarchy
    f_nu = 0.40523  # 3 massless neutrinos: 3*(7/8)*(4/11)^(4/3) / (1 + 3*(7/8)*(4/11)^(4/3))
    f_g = 1.0 - f_nu
    f_b = 0.1570
    f_c = 1.0 - f_b
    y_rec = 3.10
    eta_init = 0.02
    eta_end = math.sqrt(1.0 + 3.60) - 1.0
    kappas = np.linspace(0.8, 28.0, 64)

    def build_boltz_mat(eta: float, l_max: int, fc_use: float) -> np.ndarray:
        K = len(kappas)
        n_var = 10 + 2 * l_max
        M = np.zeros((K, n_var, n_var), dtype=float)
        i_th = 5
        i_tp = 6 + l_max
        i_nu0 = 9 + l_max
        y = 2.0 * eta + eta * eta
        calH2_r = 4.0 / (y * y)
        calH2_m = 4.0 / y
        calH = math.sqrt(calH2_r + (fc_use + f_b) * calH2_m)
        inv3H = 1.0 / (3.0 * calH)
        c_sl = -12.0 * calH2_r / (kappas * kappas)
        c_th2 = (c_sl * f_g) if l_max >= 2 else np.zeros(K)
        c_nu2 = (c_sl * f_nu) if l_max >= 2 else np.zeros(K)

        M[:, 0, 0] = -calH - (kappas * kappas) * inv3H
        M[:, 0, 1] = -1.5 * inv3H * calH2_m * fc_use
        M[:, 0, 3] = -1.5 * inv3H * calH2_m * f_b
        M[:, 0, i_th] = -6.0 * inv3H * calH2_r * f_g
        M[:, 0, i_nu0] = -6.0 * inv3H * calH2_r * f_nu
        if l_max >= 2:
            M[:, 0, i_th + 2] = -calH * c_th2
            M[:, 0, i_nu0 + 2] = -calH * c_nu2
        dPhi_row = M[:, 0, :].copy()

        # Exact Ma-Bertschinger (1995) conformal Newtonian-gauge continuity equations (+3 dPhi, +dPhi)
        M[:, 1, :] = 3.0 * dPhi_row
        M[:, 1, 2] -= kappas
        M[:, 3, :] = 3.0 * dPhi_row
        M[:, 3, 4] -= kappas
        M[:, 2, 2] = -calH
        M[:, 2, 0] = kappas
        if l_max >= 2:
            M[:, 2, i_th + 2] = kappas * c_th2
            M[:, 2, i_nu0 + 2] = kappas * c_nu2

        tau_dot = 95.0 * ((y_rec / y) ** 2) * 0.5 * (1.0 - math.tanh((y - y_rec) / 0.24))
        Rb = (0.75 * f_b / f_g) * y
        M[:, 4, 4] = -calH - (tau_dot / Rb)
        M[:, 4, i_th + 1] = 3.0 * (tau_dot / Rb)
        M[:, 4, 0] = kappas
        if l_max >= 2:
            M[:, 4, i_th + 2] = kappas * c_th2
            M[:, 4, i_nu0 + 2] = kappas * c_nu2

        M[:, i_th, :] = dPhi_row
        M[:, i_th, i_th + 1] -= kappas
        M[:, i_th + 1, i_th] = kappas / 3.0
        M[:, i_th + 1, 0] = kappas / 3.0
        M[:, i_th + 1, i_th + 1] = -tau_dot
        M[:, i_th + 1, 4] = tau_dot / 3.0
        if l_max >= 2:
            M[:, i_th + 1, i_th + 2] = (kappas / 3.0) * (-2.0 + c_th2)
            M[:, i_th + 1, i_nu0 + 2] = (kappas / 3.0) * c_nu2
            M[:, i_th + 2, i_th + 1] = 2.0 * kappas / 5.0
            if l_max >= 3:
                M[:, i_th + 2, i_th + 3] = -3.0 * kappas / 5.0
            M[:, i_th + 2, i_th + 2] = -0.9 * tau_dot
            M[:, i_th + 2, i_tp] = 0.1 * tau_dot
            M[:, i_th + 2, i_tp + 2] = 0.1 * tau_dot
            for l in range(3, l_max):
                M[:, i_th + l, i_th + l - 1] = (l / (2.0 * l + 1.0)) * kappas
                M[:, i_th + l, i_th + l + 1] = -((l + 1.0) / (2.0 * l + 1.0)) * kappas
                M[:, i_th + l, i_th + l] = -tau_dot
            M[:, i_th + l_max, i_th + l_max - 1] = kappas
            M[:, i_th + l_max, i_th + l_max] = -((l_max + 1.0) / eta + tau_dot)

            M[:, i_tp, i_tp + 1] = -kappas
            M[:, i_tp, i_tp] = -0.5 * tau_dot
            M[:, i_tp, i_th + 2] = 0.5 * tau_dot
            M[:, i_tp, i_tp + 2] = 0.5 * tau_dot
            M[:, i_tp + 1, i_tp] = kappas / 3.0
            M[:, i_tp + 1, i_tp + 2] = -2.0 * kappas / 3.0
            M[:, i_tp + 1, i_tp + 1] = -tau_dot
            M[:, i_tp + 2, i_tp + 1] = 2.0 * kappas / 5.0
            M[:, i_tp + 2, i_tp + 2] = -(3.0 / eta) - 0.9 * tau_dot
            M[:, i_tp + 2, i_th + 2] = 0.1 * tau_dot
            M[:, i_tp + 2, i_tp] = 0.1 * tau_dot

        M[:, i_nu0, :] = dPhi_row
        M[:, i_nu0, i_nu0 + 1] -= kappas
        M[:, i_nu0 + 1, i_nu0] = kappas / 3.0
        M[:, i_nu0 + 1, 0] = kappas / 3.0
        if l_max >= 2:
            M[:, i_nu0 + 1, i_nu0 + 2] = (kappas / 3.0) * (-2.0 + c_nu2)
            M[:, i_nu0 + 1, i_th + 2] = (kappas / 3.0) * c_th2
            for l in range(2, l_max):
                M[:, i_nu0 + l, i_nu0 + l - 1] = (l / (2.0 * l + 1.0)) * kappas
                M[:, i_nu0 + l, i_nu0 + l + 1] = -((l + 1.0) / (2.0 * l + 1.0)) * kappas
            M[:, i_nu0 + l_max, i_nu0 + l_max - 1] = kappas
            M[:, i_nu0 + l_max, i_nu0 + l_max] = -((l_max + 1.0) / eta)
        return M

    def solve_boltz_cn(
        n_steps: int,
        l_max: int = 8,
        fc_override: float | None = None,
        k_arr: np.ndarray | None = None,
        eta_stop: float | None = None,
        fnu_override: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        fc_use = f_c if fc_override is None else fc_override
        k_use = kappas if k_arr is None else k_arr
        eta_final = eta_end if eta_stop is None else eta_stop
        fnu_use = f_nu if fnu_override is None else fnu_override
        fg_use = 1.0 - fnu_use
        K = len(k_use)
        n_var = 10 + 2 * l_max
        st = np.zeros((K, n_var), dtype=float)
        i_th = 5
        i_tp = 6 + l_max
        i_nu0 = 9 + l_max
        Psi0 = 1.0 / (1.0 + 0.4 * fnu_use) if l_max >= 2 else 1.0
        st[:, 0] = 1.0
        st[:, 1] = -1.5 * Psi0
        st[:, 3] = -1.5 * Psi0
        st[:, 2] = 0.5 * (k_use * eta_init) * Psi0
        st[:, 4] = 0.5 * (k_use * eta_init) * Psi0
        st[:, i_th] = -0.5 * Psi0
        st[:, i_th + 1] = (k_use * eta_init / 6.0) * Psi0
        st[:, i_nu0] = -0.5 * Psi0
        st[:, i_nu0 + 1] = (k_use * eta_init / 6.0) * Psi0
        if l_max >= 2:
            st[:, i_nu0 + 2] = ((k_use * eta_init) ** 2 / 30.0) * Psi0

        def build_mat_k(eta: float) -> np.ndarray:
            M = np.zeros((K, n_var, n_var), dtype=float)
            y = 2.0 * eta + eta * eta
            calH2_r = 4.0 / (y * y)
            calH2_m = 4.0 / y
            calH = math.sqrt(calH2_r + (fc_use + f_b) * calH2_m)
            inv3H = 1.0 / (3.0 * calH)
            c_sl = -12.0 * calH2_r / (k_use * k_use)
            c_th2 = (c_sl * fg_use) if l_max >= 2 else np.zeros(K)
            c_nu2 = (c_sl * fnu_use) if l_max >= 2 else np.zeros(K)
            M[:, 0, 0] = -calH - (k_use * k_use) * inv3H
            M[:, 0, 1] = -1.5 * inv3H * calH2_m * fc_use
            M[:, 0, 3] = -1.5 * inv3H * calH2_m * f_b
            M[:, 0, i_th] = -6.0 * inv3H * calH2_r * fg_use
            M[:, 0, i_nu0] = -6.0 * inv3H * calH2_r * fnu_use
            if l_max >= 2:
                M[:, 0, i_th + 2] = -calH * c_th2
                M[:, 0, i_nu0 + 2] = -calH * c_nu2
            dPhi_row = M[:, 0, :].copy()
            M[:, 1, :] = 3.0 * dPhi_row
            M[:, 1, 2] -= k_use
            M[:, 3, :] = 3.0 * dPhi_row
            M[:, 3, 4] -= k_use
            M[:, 2, 2] = -calH
            M[:, 2, 0] = k_use
            if l_max >= 2:
                M[:, 2, i_th + 2] = k_use * c_th2
                M[:, 2, i_nu0 + 2] = k_use * c_nu2
            tau_dot = 95.0 * ((y_rec / y) ** 2) * 0.5 * (1.0 - math.tanh((y - y_rec) / 0.24))
            Rb = (0.75 * f_b / max(fg_use, 1e-12)) * y
            M[:, 4, 4] = -calH - (tau_dot / Rb)
            M[:, 4, i_th + 1] = 3.0 * (tau_dot / Rb)
            M[:, 4, 0] = k_use
            if l_max >= 2:
                M[:, 4, i_th + 2] = k_use * c_th2
                M[:, 4, i_nu0 + 2] = k_use * c_nu2
            M[:, i_th, :] = dPhi_row
            M[:, i_th, i_th + 1] -= k_use
            M[:, i_th + 1, i_th] = k_use / 3.0
            M[:, i_th + 1, 0] = k_use / 3.0
            M[:, i_th + 1, i_th + 1] = -tau_dot
            M[:, i_th + 1, 4] = tau_dot / 3.0
            if l_max >= 2:
                M[:, i_th + 1, i_th + 2] = (k_use / 3.0) * (-2.0 + c_th2)
                M[:, i_th + 1, i_nu0 + 2] = (k_use / 3.0) * c_nu2
                M[:, i_th + 2, i_th + 1] = 2.0 * k_use / 5.0
                if l_max >= 3:
                    M[:, i_th + 2, i_th + 3] = -3.0 * k_use / 5.0
                M[:, i_th + 2, i_th + 2] = -0.9 * tau_dot
                M[:, i_th + 2, i_tp] = 0.1 * tau_dot
                M[:, i_th + 2, i_tp + 2] = 0.1 * tau_dot
                for l in range(3, l_max):
                    M[:, i_th + l, i_th + l - 1] = (l / (2.0 * l + 1.0)) * k_use
                    M[:, i_th + l, i_th + l + 1] = -((l + 1.0) / (2.0 * l + 1.0)) * k_use
                    M[:, i_th + l, i_th + l] = -tau_dot
                M[:, i_th + l_max, i_th + l_max - 1] = k_use
                M[:, i_th + l_max, i_th + l_max] = -((l_max + 1.0) / eta + tau_dot)
                M[:, i_tp, i_tp + 1] = -k_use
                M[:, i_tp, i_tp] = -0.5 * tau_dot
                M[:, i_tp, i_th + 2] = 0.5 * tau_dot
                M[:, i_tp, i_tp + 2] = 0.5 * tau_dot
                M[:, i_tp + 1, i_tp] = k_use / 3.0
                M[:, i_tp + 1, i_tp + 2] = -2.0 * k_use / 3.0
                M[:, i_tp + 1, i_tp + 1] = -tau_dot
                M[:, i_tp + 2, i_tp + 1] = 2.0 * k_use / 5.0
                M[:, i_tp + 2, i_tp + 2] = -(3.0 / eta) - 0.9 * tau_dot
                M[:, i_tp + 2, i_th + 2] = 0.1 * tau_dot
                M[:, i_tp + 2, i_tp] = 0.1 * tau_dot
            M[:, i_nu0, :] = dPhi_row
            M[:, i_nu0, i_nu0 + 1] -= k_use
            M[:, i_nu0 + 1, i_nu0] = k_use / 3.0
            M[:, i_nu0 + 1, 0] = k_use / 3.0
            if l_max >= 2:
                M[:, i_nu0 + 1, i_nu0 + 2] = (k_use / 3.0) * (-2.0 + c_nu2)
                M[:, i_nu0 + 1, i_th + 2] = (k_use / 3.0) * c_th2
                for l in range(2, l_max):
                    M[:, i_nu0 + l, i_nu0 + l - 1] = (l / (2.0 * l + 1.0)) * k_use
                    M[:, i_nu0 + l, i_nu0 + l + 1] = -((l + 1.0) / (2.0 * l + 1.0)) * k_use
                M[:, i_nu0 + l_max, i_nu0 + l_max - 1] = k_use
                M[:, i_nu0 + l_max, i_nu0 + l_max] = -((l_max + 1.0) / eta)
            return M

        h = (eta_final - eta_init) / n_steps
        eye = np.eye(n_var)[None, :, :]
        eta = eta_init
        for _ in range(n_steps):
            Mm = build_mat_k(eta + 0.5 * h) if (k_arr is not None or fnu_override is not None) else build_boltz_mat(eta + 0.5 * h, l_max, fc_use)
            rhs_v = np.einsum("kij,kj->ki", eye + 0.5 * h * Mm, st)
            st = np.linalg.solve(eye - 0.5 * h * Mm, rhs_v[:, :, None])[:, :, 0]
            eta += h
        y = 2.0 * eta_final + eta_final * eta_final
        calH2_r = 4.0 / (y * y)
        if l_max >= 2:
            Psi_end = st[:, 0] - (12.0 * calH2_r / (k_use * k_use)) * (
                fg_use * st[:, i_th + 2] + fnu_use * st[:, i_nu0 + 2]
            )
            slip_max = float(np.max(np.abs(st[:, 0] - Psi_end)))
            pol2_max = float(np.max(np.abs(st[:, i_tp + 2])))
        else:
            Psi_end = st[:, 0]
            slip_max = 0.0
            pol2_max = 0.0
        sw_natural = np.abs(st[:, i_th] + Psi_end)
        return st[:, 0].copy(), sw_natural, slip_max, pol2_max

    p150, sw150, _, _ = solve_boltz_cn(150, 8)
    p300, sw300, _, _ = solve_boltz_cn(300, 8)
    p600, sw600, slip_l8, pol2_l8 = solve_boltz_cn(600, 8)
    p_boltz_l8 = math.log2(
        float(np.max(np.abs(p150 - p300))) / max(float(np.max(np.abs(p300 - p600))), 1e-16)
    )
    # Exact GR superhorizon radiation-to-matter transfer validation: Phi_mat / Phi_rad -> 9/10 = 0.900 at f_nu=0
    eta_deep = math.sqrt(1.0 + 300.0) - 1.0
    p_sh_deep, _, _, _ = solve_boltz_cn(600, 2, k_arr=np.array([0.005]), eta_stop=eta_deep, fnu_override=0.0)
    boltz_sh_9_10 = float(p_sh_deep[0])
    _, sw_l1, slip_l1, _ = solve_boltz_cn(300, 1)
    p_nocdm, _, _, _ = solve_boltz_cn(300, 8, fc_override=0.0)
    silk_damping_ratio = float(np.max(sw_l1[-12:]) / max(float(np.max(sw600[-12:])), 1e-15))
    zero_cdm_starvation = float(abs(p600[32]) / max(abs(p_nocdm[32]), 1e-15))
    peaks_l8 = [
        float(sw600[i])
        for i in range(1, len(sw600) - 1)
        if sw600[i] > sw600[i - 1] and sw600[i] > sw600[i + 1]
    ]

    # (2B) 100% Dimensionless 3-Grid (16^3, 24^3, 32^3) 3D Nonlinear CIC Particle-Mesh Cosmic Web
    # Exact LambdaCDM linear growth factor D_+(a) and growth rate f(a) = d ln D_+ / d ln a via 64-pt GL
    Om_m_pm, Om_L_pm = 0.30, 0.70
    xi_g, wi_g = np.polynomial.legendre.leggauss(64)
    u_g = 0.5 * (xi_g + 1.0)
    w_g = 0.5 * wi_g

    def lcdm_D_raw(a_val: float) -> float:
        E_a = math.sqrt(Om_m_pm / (a_val**3) + Om_L_pm)
        ap = a_val * u_g
        integ = float(np.dot(w_g, a_val / ((ap * np.sqrt(Om_m_pm / (ap**3) + Om_L_pm)) ** 3)))
        return 2.5 * Om_m_pm * E_a * integ

    D_raw_1 = lcdm_D_raw(1.0)

    def lcdm_D_norm(a_val: float) -> float:
        return lcdm_D_raw(a_val) / D_raw_1

    def lcdm_f_growth(a_val: float) -> float:
        E2 = Om_m_pm / (a_val**3) + Om_L_pm
        return (2.5 * Om_m_pm / (a_val * a_val * E2 * lcdm_D_raw(a_val))) - (1.5 * Om_m_pm / (a_val**3 * E2))

    def run_3d_pm_void(N: int, n_steps: int = 50, linear_test: bool = False) -> Dict[str, Any]:
        a0, a1 = 0.10, 1.00
        s0, s1 = math.log(a0), math.log(a1)
        ds = (s1 - s0) / n_steps  # uniform logarithmic scale-factor step s = ln(a), da = a ds
        h = 1.0 / N
        lin = (np.arange(N) + 0.5) * h
        QX, QY, QZ = np.meshgrid(lin, lin, lin, indexing="ij")
        twopi = 2.0 * math.pi
        if linear_test:
            modes = [((1, 0, 0), 1.0)]
            amp_lin1 = 1.0e-3
        else:
            modes = [
                ((1, 0, 0), 1.0),
                ((0, 1, 0), 1.0),
                ((0, 0, 1), 1.0),
                ((1, 1, 0), 0.45),
                ((0, 1, 1), 0.45),
                ((1, 0, 1), 0.45),
            ]
            amp_lin1 = 0.30
        sx = np.zeros_like(QX)
        sy = np.zeros_like(QY)
        sz = np.zeros_like(QZ)
        for (nx, ny, nz), w in modes:
            k2 = nx * nx + ny * ny + nz * nz
            arg = twopi * (nx * (QX - 0.5) + ny * (QY - 0.5) + nz * (QZ - 0.5))
            s_mode = (amp_lin1 * w / (twopi * k2)) * np.sin(arg)
            sx += nx * s_mode
            sy += ny * s_mode
            sz += nz * s_mode

        D0 = lcdm_D_norm(a0)
        f0 = lcdm_f_growth(a0)
        xp = (QX + D0 * sx) % 1.0
        yp = (QY + D0 * sy) % 1.0
        zp = (QZ + D0 * sz) % 1.0
        E0 = math.sqrt(Om_m_pm / (a0**3) + Om_L_pm)
        # Exact canonical cosmological momentum p = a^3 E(a) dx/da = a_0^2 E(a_0) f(a_0) D_+(a_0) s
        px = (a0 * a0 * E0 * f0 * D0) * sx
        py = (a0 * a0 * E0 * f0 * D0) * sy
        pz = (a0 * a0 * E0 * f0 * D0) * sz

        kf = np.fft.fftfreq(N, d=h) * twopi
        KX, KY, KZ = np.meshgrid(kf, kf, kf, indexing="ij")
        K2 = KX * KX + KY * KY + KZ * KZ
        K2[0, 0, 0] = 1.0
        # Hockney & Eastwood (1988) optimal CIC window deconvolution W_cic(k) = prod_d sinc^2(k_d h / 2)
        w1d = np.sinc(np.fft.fftfreq(N)) ** 2
        W_cic = w1d[:, None, None] * w1d[None, :, None] * w1d[None, None, :]

        def cic_step(x: np.ndarray, y: np.ndarray, z: np.ndarray, a_c: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            gx = (x / h - 0.5) % N
            gy = (y / h - 0.5) % N
            gz = (z / h - 0.5) % N
            i0 = np.floor(gx).astype(int) % N
            fx = gx - np.floor(gx)
            i1 = (i0 + 1) % N
            j0 = np.floor(gy).astype(int) % N
            fy = gy - np.floor(gy)
            j1 = (j0 + 1) % N
            k0 = np.floor(gz).astype(int) % N
            fz = gz - np.floor(gz)
            k1 = (k0 + 1) % N
            rho = np.zeros((N, N, N), dtype=float)
            for ii, wx in ((i0, 1.0 - fx), (i1, fx)):
                for jj, wy in ((j0, 1.0 - fy), (j1, fy)):
                    for kk, wz in ((k0, 1.0 - fz), (k1, fz)):
                        np.add.at(rho, (ii, jj, kk), wx * wy * wz)
            delta = rho - 1.0
            dk = np.fft.fftn(delta)
            phik_grid = -(1.5 * Om_m_pm / a_c) * dk / (K2 * W_cic)
            phik_grid[0, 0, 0] = 0.0
            phik_force = phik_grid / W_cic
            fx_g = np.real(np.fft.ifftn(-1j * KX * phik_force))
            fy_g = np.real(np.fft.ifftn(-1j * KY * phik_force))
            fz_g = np.real(np.fft.ifftn(-1j * KZ * phik_force))
            phi_g = np.real(np.fft.ifftn(phik_grid))
            ax_p = np.zeros_like(x)
            ay_p = np.zeros_like(y)
            az_p = np.zeros_like(z)
            for ii, wx in ((i0, 1.0 - fx), (i1, fx)):
                for jj, wy in ((j0, 1.0 - fy), (j1, fy)):
                    for kk, wz in ((k0, 1.0 - fz), (k1, fz)):
                        w = wx * wy * wz
                        ax_p += w * fx_g[ii, jj, kk]
                        ay_p += w * fy_g[ii, jj, kk]
                        az_p += w * fz_g[ii, jj, kk]
            return ax_p, ay_p, az_p, delta, phi_g

        s_cur = s0
        a_cur = a0
        ax_p, ay_p, az_p, delta, phi_g = cic_step(xp, yp, zp, a_cur)
        dk0_mode = float(abs(np.fft.fftn(delta)[1, 0, 0]))
        for _ in range(n_steps):
            Ec = math.sqrt(Om_m_pm / (a_cur**3) + Om_L_pm)
            # Exact comoving KDK leapfrog in s = ln(a) (da = a ds):
            # dp/da = -grad(phi)/(a E) <=> dp/ds = -grad(phi)/E,
            # dx/da = p/(a^3 E)        <=> dx/ds = p/(a^2 E).
            px += 0.5 * ds * (ax_p / Ec)
            py += 0.5 * ds * (ay_p / Ec)
            pz += 0.5 * ds * (az_p / Ec)
            ah = math.exp(s_cur + 0.5 * ds)
            Eh = math.sqrt(Om_m_pm / (ah**3) + Om_L_pm)
            xp = (xp + ds * px / (ah * ah * Eh)) % 1.0
            yp = (yp + ds * py / (ah * ah * Eh)) % 1.0
            zp = (zp + ds * pz / (ah * ah * Eh)) % 1.0
            s_cur += ds
            a_cur = math.exp(s_cur)
            En = math.sqrt(Om_m_pm / (a_cur**3) + Om_L_pm)
            ax_p, ay_p, az_p, delta, phi_g = cic_step(xp, yp, zp, a_cur)
            px += 0.5 * ds * (ax_p / En)
            py += 0.5 * ds * (ay_p / En)
            pz += 0.5 * ds * (az_p / En)
        dk1_mode = float(abs(np.fft.fftn(delta)[1, 0, 0]))

        Xc, Yc, Zc = np.meshgrid(lin - 0.5, lin - 0.5, lin - 0.5, indexing="ij")
        w_void = np.exp(-(Xc * Xc + Yc * Yc + Zc * Zc) / (2.0 * (0.14**2)))
        w_void /= np.sum(w_void)
        return {
            "delta_void": float(np.sum(w_void * delta)),
            "delta_max": float(np.max(delta)),
            "rho_min": float(np.min(1.0 + delta)),
            "delta_mean": float(np.mean(delta)),
            "phi_rms": float(np.sqrt(np.mean(phi_g * phi_g))),
            "phi_grid": phi_g,
            "mode_growth": float(dk1_mode / max(dk0_mode, 1e-16)),
        }

    # Linear-amplitude LambdaCDM growth verification against exact D_+(1.0) / D_+(0.10)
    pm_lin = run_3d_pm_void(32, n_steps=60, linear_test=True)
    exact_lin_growth = 1.0 / lcdm_D_norm(0.10)
    pm_lin_growth_rel_err = abs(pm_lin["mode_growth"] - exact_lin_growth) / exact_lin_growth

    pm16 = run_3d_pm_void(16)
    pm24 = run_3d_pm_void(24)
    pm32 = run_3d_pm_void(32)
    pm_void_d12 = abs(pm24["delta_void"] - pm16["delta_void"])
    pm_void_d23 = abs(pm32["delta_void"] - pm24["delta_void"])
    pm_phi_d12 = abs(pm24["phi_rms"] - pm16["phi_rms"])
    pm_phi_d23 = abs(pm32["phi_rms"] - pm24["phi_rms"])

    # 2x2 non-zero-shear relativistic Sachs optical ray-tracing through evolved 32^3 nonlinear PM potential
    # Extract smooth spectral modes |n| <= 3 of evolved phi_32 for C^inf ray Hessian evaluation
    phi_hat = np.fft.fftn(pm32["phi_grid"]) / (32.0**3)
    pm_modes: List[Tuple[np.ndarray, complex]] = []
    freqs_int = np.fft.fftfreq(32, d=1.0 / 32.0).astype(int)
    for ix, nx in enumerate(freqs_int):
        for iy, ny in enumerate(freqs_int):
            for iz, nz in enumerate(freqs_int):
                n2 = int(nx * nx + ny * ny + nz * nz)
                if 1 <= n2 <= 9:
                    coeff = complex(phi_hat[ix, iy, iz])
                    if abs(coeff) > 1e-9:
                        pm_modes.append((np.array([float(nx), float(ny), float(nz)]), coeff))

    n_hat = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    e1 = np.array([2.0, -1.0, 0.0]) / math.sqrt(5.0)
    e2 = np.cross(n_hat, e1)
    E_scr = np.vstack([e1, e2])
    x_obs = np.array([0.22, 0.37, 0.61])
    L_box_H0 = 0.15  # dimensionless box size in c / H_0 units
    twopi = 2.0 * math.pi
    z_ray_max = 0.75

    def integrate_sachs_pm(n_z: int) -> Tuple[float, float]:
        hz = z_ray_max / n_z
        # State: [chi, D11, D12, D21, D22, V11, V12, V21, V22]
        S = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=float)

        def rhs_ray(z: float, st: np.ndarray) -> np.ndarray:
            chi = st[0]
            Dmat = st[1:5].reshape((2, 2))
            Vmat = st[5:9].reshape((2, 2))
            zp1 = 1.0 + z
            E = math.sqrt(Om_m_pm * zp1**3 + Om_L_pm)
            dEdz = 1.5 * Om_m_pm * zp1**2 / E
            x_pos = x_obs + (chi / L_box_H0) * n_hat
            H3 = np.zeros((3, 3), dtype=float)
            # Exact physical tidal Hessian in Hubble units: since nabla_u^2 Phi_PM = (3/2) Om_m delta / a
            # and Phi_phys/c^2 = L_box_H0^2 Phi_PM while nabla_phys = (1/L_box_H0) nabla_u, L_box_H0^2 cancels
            # identically in H_ij = d_i d_j Phi_phys = d_{u_i} d_{u_j} Phi_PM (scaled by linear growth D(z)/D(0)).
            # Exact LambdaCDM linear growth scaling D_+(a)/D_+(1) applied to the single-epoch a=1 PM snapshot
            gp_z = lcdm_D_norm(1.0 / zp1)
            for nv, coeff in pm_modes:
                phase = twopi * float(np.dot(nv, x_pos))
                re_val = (coeff * complex(math.cos(phase), math.sin(phase))).real
                H3 -= gp_z * re_val * (twopi**2) * np.outer(nv, nv)
            H_scr = E_scr @ H3 @ E_scr.T
            P_z = 2.0 / zp1 + dEdz / E
            R_bg = 1.5 * Om_m_pm * zp1 / (E * E)
            T_mat = R_bg * np.eye(2) + 2.0 * H_scr / (zp1 * zp1 * E * E)
            out = np.empty(9, dtype=float)
            out[0] = 1.0 / E
            out[1:5] = Vmat.ravel()
            out[5:9] = (-P_z * Vmat - (T_mat @ Dmat)).ravel()
            return out

        z = 0.0
        for _ in range(n_z):
            k1 = rhs_ray(z, S)
            k2 = rhs_ray(z + 0.5 * hz, S + 0.5 * hz * k1)
            k3 = rhs_ray(z + 0.5 * hz, S + 0.5 * hz * k2)
            k4 = rhs_ray(z + hz, S + hz * k3)
            S = S + (hz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            z += hz
        D_end = S[1:5].reshape((2, 2))
        det_D = float(np.linalg.det(D_end))
        tr = 0.5 * (D_end[0, 0] + D_end[1, 1])
        gamma = float(0.5 * math.hypot(D_end[0, 0] - D_end[1, 1], D_end[0, 1] + D_end[1, 0]) / tr)
        return det_D, gamma

    r60 = integrate_sachs_pm(60)
    r120 = integrate_sachs_pm(120)
    r240 = integrate_sachs_pm(240)
    p_sachs_pm = math.log2(abs(r60[0] - r120[0]) / max(abs(r120[0] - r240[0]), 1e-16))

    p2_passed = bool(
        1.80 < p_boltz_l8 < 2.20
        and abs(boltz_sh_9_10 - 0.90) < 0.015
        and slip_l8 > 0.015
        and slip_l1 == 0.0
        and pol2_l8 > 5.0e-3
        and len(peaks_l8) >= 3
        and silk_damping_ratio > 2.0
        and zero_cdm_starvation > 5.0
        and pm_lin_growth_rel_err < 0.02
        and -0.95 < pm32["delta_void"] < -0.45
        and pm32["delta_max"] > 2.0
        and pm32["rho_min"] >= 0.0
        and abs(pm32["delta_mean"]) < 1e-13
        and pm_void_d23 < pm_void_d12
        and pm_void_d23 < 1.2e-2
        and pm_phi_d23 < pm_phi_d12
        and 3.80 < p_sachs_pm < 4.25
        and r240[0] > 0.0
        and r240[1] > 1.0e-4
    )
    return {
        "p2_passed": p2_passed,
        "p_boltz_l8": float(p_boltz_l8),
        "boltz_sh_9_10": float(boltz_sh_9_10),
        "boltz_l8_slip_max": float(slip_l8),
        "boltz_l1_slip_max": float(slip_l1),
        "boltz_l8_pol2_max": float(pol2_l8),
        "boltz_l8_peaks": tuple(peaks_l8[:4]),
        "ng113b_silk_suppression": float(silk_damping_ratio),
        "boltz_l8_zero_cdm_starvation": float(zero_cdm_starvation),
        "pm_lin_growth_rel_err": float(pm_lin_growth_rel_err),
        "pm16_delta_void": pm16["delta_void"],
        "pm24_delta_void": pm24["delta_void"],
        "pm32_delta_void": pm32["delta_void"],
        "pm32_delta_max": pm32["delta_max"],
        "pm32_rho_min": pm32["rho_min"],
        "pm32_delta_mean": pm32["delta_mean"],
        "pm_void_d12": float(pm_void_d12),
        "pm_void_d23": float(pm_void_d23),
        "pm32_phi_rms": pm32["phi_rms"],
        "pm_phi_d12": float(pm_phi_d12),
        "pm_phi_d23": float(pm_phi_d23),
        "sachs_pm_det_D": float(r240[0]),
        "sachs_pm_gamma_shear": float(r240[1]),
        "p_sachs_pm": float(p_sachs_pm),
    }


# =============================================================================
# PILLAR 3 (CONDITIONAL_EFT L8.9.2 under IMP.COSMO.*):
#   (3A) Out-of-Sample Forward Asymmetric Q-Hopfion Relic Prediction (0 Target Inversion)
#   (3B) Coupled Round-57 Skyrme-HLS A=7 (7Be/7Li) Primordial BBN Network
# =============================================================================


def _run_pillar3_forward_relic_and_coupled_skyrme_bbn(p1: Dict[str, Any]) -> Dict[str, Any]:
    # Empirical background inputs governed explicitly by IMP.COSMO.PLANCK_BACKGROUND_BBN_RATES_AND_SPARC_BENCHMARKS
    om_b_h2_planck = 0.02237
    om_c_h2_planck_ref = 0.1200  # Reference ONLY for out-of-sample residual comparison; NEVER used in forward prediction!
    m_proton_gev = 0.938272088

    # Forward out-of-sample mass benchmark from Pillar 1A's dimensionless ratio at two-vector scale m_a = 2*sqrt(2)
    # (NOT single-vector KSRF sqrt(2), which falls inside NG-IV.113a; zero Omega_c h^2 target inversion!)
    ratio_2vec = float(p1["ratio_dm_b_2vec"])
    m_hopf_pred_gev = m_proton_gev * ratio_2vec

    eta_B = 6.12e-10
    eta_inf = eta_B / 7.04
    lam_ann = 3.5e13
    g_star_s = 61.75
    c_eq = (45.0 / (2.0 * math.pi**4)) * math.sqrt(math.pi / 8.0) * (2.0 / g_star_s)
    c1, c2 = 0.5 - math.sqrt(3.0) / 6.0, 0.5 + math.sqrt(3.0) / 6.0
    a11, a12 = 0.25, 0.25 - math.sqrt(3.0) / 6.0
    a21, a22 = 0.25 + math.sqrt(3.0) / 6.0, 0.25

    def solve_asymmetric_fo(n_steps: int) -> Tuple[float, float, float, float]:
        x0, x1 = 18.0, 42.0
        hx = (x1 - x0) / n_steps
        lam_eff = lam_ann * eta_inf

        def ueq(x: float) -> float:
            return (c_eq * (x**1.5) * math.exp(-x)) / eta_inf

        u = ueq(x0)
        u_mid = u
        i_mid = n_steps // 3  # exact x = 26.0 on the production asymmetric freeze-out trajectory
        for i in range(n_steps):
            xa, xb = x0 + (i + c1) * hx, x0 + (i + c2) * hx
            k1, k2 = 0.0, 0.0
            for _ in range(8):
                ua = max(u + hx * (a11 * k1 + a12 * k2), 0.0)
                ub = max(u + hx * (a21 * k1 + a22 * k2), 0.0)
                pa, pb = lam_eff / (xa * xa), lam_eff / (xb * xb)
                fa = -pa * (ua * (ua + 1.0) - ueq(xa) ** 2)
                fb = -pb * (ub * (ub + 1.0) - ueq(xb) ** 2)
                ja = -pa * (2.0 * ua + 1.0)
                jb = -pb * (2.0 * ub + 1.0)
                r1, r2 = k1 - fa, k2 - fb
                if max(abs(r1), abs(r2)) < 1e-15:
                    break
                m11, m12 = 1.0 - hx * a11 * ja, -hx * a12 * ja
                m21, m22 = -hx * a21 * jb, 1.0 - hx * a22 * jb
                det = m11 * m22 - m12 * m21
                k1 -= (m22 * r1 - m12 * r2) / det
                k2 -= (-m21 * r1 + m11 * r2) / det
            u = max(u + 0.5 * hx * (k1 + k2), 0.0)
            if i + 1 == i_mid:
                u_mid = u
        completeness = 1.0 + 2.0 * u
        omega_c_pred = om_b_h2_planck * ratio_2vec * completeness
        sym_ratio = u / (1.0 + u)
        return float(omega_c_pred), float(sym_ratio), float(completeness), float(u_mid)

    fo1 = solve_asymmetric_fo(120)
    fo2 = solve_asymmetric_fo(240)
    fo4 = solve_asymmetric_fo(480)
    fo_res = fo4
    p_relic = math.log2(abs(fo1[3] - fo2[3]) / max(abs(fo2[3] - fo4[3]), 1e-16))
    omega_c_pred = fo_res[0]
    omega_c_rel_err = abs(omega_c_pred - om_c_h2_planck_ref) / om_c_h2_planck_ref
    omega_c_m30 = om_b_h2_planck * float(p1["ratio_dm_b_m30"]) * fo_res[2]
    omega_c_m24 = om_b_h2_planck * float(p1["ratio_dm_b_m24"]) * fo_res[2]

    # Bullet-Cluster self-interaction safety at physical Ward/Skyrme core scale ell_W = hbar c / (e_S f_pi) ~ 0.36 fm
    r_hopf_cm = 0.36e-13
    sigma_over_m_bullet = float((math.pi * r_hopf_cm * r_hopf_cm) / (m_hopf_pred_gev * 1.78266192e-24))

    # (3B) Live coupling to Round 57 (L3.2.9) Skyrme-HLS + zero-parameter TF Pauli A=7 nuclear cluster BVP
    from pft5._round57_multivolume_su3_overrelaxation_rg_ckm_theta_and_skyrme_clusters import (
        _run_pillar4_skyrme_hls_clusters,
    )

    r57_nuc = _run_pillar4_skyrme_hls_clusters()
    be7_skyrme_mev = float(r57_nuc["be7_e32_480_mev"])  # -0.8640 MeV (vs. empirical -1.5866 MeV)
    li7_skyrme_mev = float(r57_nuc["li7_e32_480_mev"])  # -1.9248 MeV (vs. empirical -2.4670 MeV)
    be7_exp_mev = -1.5866
    # Physical Gamow threshold binding shift Delta_B_7Be = |B_exp| - |B_Skyrme| (positive = weaker binding in LO Skyrme-HLS)
    # In radiative capture 3He(alpha, gamma)7Be, E_gamma = Q_34 = |B_7Be|, and E1 dipole rate scales ~ (Q_34 / Q_34_exp)^3
    q34_ratio_skyrme = abs(be7_skyrme_mev) / abs(be7_exp_mev)
    c34_e1_factor_skyrme = q34_ratio_skyrme**3

    # 3-Grid 2-Stage Gauss-Legendre IRK4 Primordial BBN Network (A <= 7)
    q_np = 2.5310
    xi, wi = np.polynomial.legendre.leggauss(32)
    u_gl = 0.5 * (xi + 1.0)
    lam0 = 1.0 / (1.6361 * 878.4)
    H1 = 0.6773 * (0.5110**2)

    def solve_yp(n_steps: int) -> float:
        def weak_rates(x: float) -> Tuple[float, float]:
            s_step = 0.5 * (1.0 + math.tanh((x - 1.8) / 0.85))
            x_nu = x * (1.0 + 0.40102 * s_step)
            scale = 4.0 / max(x, 0.25)
            jac = scale / ((1.0 - u_gl + 1e-15) ** 2)
            eps1 = q_np + scale * u_gl / (1.0 - u_gl + 1e-15)
            pe1 = np.sqrt(eps1 * eps1 - 1.0)
            en1 = eps1 - q_np
            r1 = np.dot(wi, 0.5 * jac * eps1 * pe1 * (en1**2) / ((1.0 + np.exp(np.minimum(en1 * x_nu, 500.0))) * (1.0 + np.exp(np.minimum(-eps1 * x, 500.0)))))
            eps2 = 1.0 + scale * u_gl / (1.0 - u_gl + 1e-15)
            pe2 = np.sqrt(np.maximum(eps2 * eps2 - 1.0, 0.0))
            en2 = eps2 + q_np
            r2 = np.dot(wi, 0.5 * jac * eps2 * pe2 * (en2**2) / ((1.0 + np.exp(np.minimum(eps2 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en2 * x_nu, 500.0)))))
            eps3 = 1.0 + 0.5 * (q_np - 1.0) * (xi + 1.0)
            pe3 = np.sqrt(np.maximum(eps3 * eps3 - 1.0, 0.0))
            en3 = q_np - eps3
            r3 = np.dot(wi, 0.5 * (q_np - 1.0) * eps3 * pe3 * (en3**2) / ((1.0 + np.exp(np.minimum(-eps3 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en3 * x_nu, 500.0)))))
            rp1 = np.dot(wi, 0.5 * jac * eps1 * pe1 * (en1**2) / ((1.0 + np.exp(np.minimum(eps1 * x, 500.0))) * (1.0 + np.exp(np.minimum(-en1 * x_nu, 500.0)))))
            rp2 = np.dot(wi, 0.5 * jac * eps2 * pe2 * (en2**2) / ((1.0 + np.exp(np.minimum(en2 * x_nu, 500.0))) * (1.0 + np.exp(np.minimum(-eps2 * x, 500.0)))))
            return lam0 * float(r1 + r2 + r3), lam0 * float(rp1 + rp2)

        def dt_dx(x: float) -> float:
            s_step = 0.5 * (1.0 + math.tanh((x - 1.8) / 0.85))
            return x / (H1 * (1.0 - 0.441 * s_step))

        x0, x1 = 0.15, 7.22
        hx = (x1 - x0) / n_steps
        xn = 1.0 / (1.0 + math.exp(q_np * x0))
        for i in range(n_steps):
            xa, xb = x0 + (i + c1) * hx, x0 + (i + c2) * hx
            lnp_a, lpn_a = weak_rates(xa)
            lnp_b, lpn_b = weak_rates(xb)
            ja, jb = dt_dx(xa), dt_dx(xb)
            Aa, Ba = ja * (lnp_a + lpn_a), ja * lpn_a
            Ab, Bb = jb * (lnp_b + lpn_b), jb * lpn_b
            m11, m12 = 1.0 + hx * a11 * Aa, hx * a12 * Aa
            m21, m22 = hx * a21 * Ab, 1.0 + hx * a22 * Ab
            ra, rb = -Aa * xn + Ba, -Ab * xn + Bb
            det = m11 * m22 - m12 * m21
            k1 = (m22 * ra - m12 * rb) / det
            k2 = (-m21 * ra + m11 * rb) / det
            xn += 0.5 * hx * (k1 + k2)
        return float(2.0 * xn)

    def solve_burn(n_steps: int, Yp: float, c34_scale: float = 1.0) -> Tuple[float, float, float]:
        s0, s1 = math.log(1.25), math.log(12.5)
        hs = (s1 - s0) / n_steps
        y = np.array([3.2e-3, 1.0e-5, 1.0e-11], dtype=float)
        ya = 0.25 * Yp / (1.0 - Yp)
        M = np.zeros((6, 6), dtype=float)
        I3 = np.eye(3, dtype=float)
        for i in range(n_steps):
            sa, sb = s0 + (i + c1) * hs, s0 + (i + c2) * hs
            ua, ub = math.exp(sa), math.exp(sb)
            Ta, Tb = 1.0 / ua, 1.0 / ub
            ta13, tb13 = Ta ** (1.0 / 3.0), Tb ** (1.0 / 3.0)
            cdd_a = ua * 4.82e6 * (Ta**0.5) * math.exp(-4.258 / ta13)
            c3d_a = ua * 1.62e8 * (Ta**0.5) * math.exp(-6.30 / ta13)
            c34_a = ua * 7.20e2 * c34_scale * (Ta**0.5) * math.exp(-12.826 / ta13)
            c7d_a = ua * 4.60e6 * (Ta**0.5) * math.exp(-5.80 / ta13)

            cdd_b = ub * 4.82e6 * (Tb**0.5) * math.exp(-4.258 / tb13)
            c3d_b = ub * 1.62e8 * (Tb**0.5) * math.exp(-6.30 / tb13)
            c34_b = ub * 7.20e2 * c34_scale * (Tb**0.5) * math.exp(-12.826 / tb13)
            c7d_b = ub * 4.60e6 * (Tb**0.5) * math.exp(-5.80 / tb13)

            k1 = np.zeros(3, dtype=float)
            k2 = np.zeros(3, dtype=float)
            for _ in range(10):
                ya_s = y + hs * (a11 * k1 + a12 * k2)
                yb_s = y + hs * (a21 * k1 + a22 * k2)
                fa0 = -cdd_a * ya_s[0] * ya_s[0]
                fa1 = 0.5 * cdd_a * ya_s[0] * ya_s[0] - c3d_a * ya_s[1] * ya_s[0]
                fa2 = c34_a * ya_s[1] * ya - c7d_a * ya_s[2] * ya_s[0]
                fb0 = -cdd_b * yb_s[0] * yb_s[0]
                fb1 = 0.5 * cdd_b * yb_s[0] * yb_s[0] - c3d_b * yb_s[1] * yb_s[0]
                fb2 = c34_b * yb_s[1] * ya - c7d_b * yb_s[2] * yb_s[0]
                res = np.array([k1[0] - fa0, k1[1] - fa1, k1[2] - fa2, k2[0] - fb0, k2[1] - fb1, k2[2] - fb2])
                if np.max(np.abs(res)) < 1e-16:
                    break
                Ja = np.array(
                    [
                        [-2.0 * cdd_a * ya_s[0], 0.0, 0.0],
                        [cdd_a * ya_s[0] - c3d_a * ya_s[1], -c3d_a * ya_s[0], 0.0],
                        [-c7d_a * ya_s[2], c34_a * ya, -c7d_a * ya_s[0]],
                    ]
                )
                Jb = np.array(
                    [
                        [-2.0 * cdd_b * yb_s[0], 0.0, 0.0],
                        [cdd_b * yb_s[0] - c3d_b * yb_s[1], -c3d_b * yb_s[0], 0.0],
                        [-c7d_b * yb_s[2], c34_b * ya, -c7d_b * yb_s[0]],
                    ]
                )
                M[:3, :3] = I3 - hs * a11 * Ja
                M[:3, 3:] = -hs * a12 * Ja
                M[3:, :3] = -hs * a21 * Jb
                M[3:, 3:] = I3 - hs * a22 * Jb
                dk = np.linalg.solve(M, -res)
                k1 += dk[:3]
                k2 += dk[3:]
            y += 0.5 * hs * (k1 + k2)
        return float(y[0]), float(y[1]), float(y[2])

    yp100, yp200, yp400 = solve_yp(100), solve_yp(200), solve_yp(400)
    b320 = solve_burn(320, yp400, 1.0)
    b640 = solve_burn(640, yp400, 1.0)
    b1280 = solve_burn(1280, yp400, 1.0)
    b1280_skyrme = solve_burn(1280, yp400, c34_e1_factor_skyrme)

    p_yp = math.log2(abs(yp100 - yp200) / max(abs(yp200 - yp400), 1e-16))
    p_dh = math.log2(abs(b320[0] - b640[0]) / max(abs(b640[0] - b1280[0]), 1e-16))
    p_li = math.log2(abs(b320[2] - b640[2]) / max(abs(b640[2] - b1280[2]), 1e-16))

    p3_passed = bool(
        3.85 < p_relic < 4.20
        and fo_res[1] < 1e-10
        and abs(fo_res[2] - 1.0) < 1e-10
        and omega_c_rel_err < 0.08
        and sigma_over_m_bullet < 0.1
        and -1.5 < be7_skyrme_mev < -0.5
        and -2.5 < li7_skyrme_mev < -1.5
        and p_yp > 3.70
        and p_dh > 3.70
        and p_li > 3.40
        and 0.242 < yp400 < 0.252
        and 2.2e-5 < b1280[0] < 2.9e-5
        and 0.8e-5 < b1280[1] < 1.5e-5
        and 3.8e-10 < b1280[2] < 5.8e-10
        and 0.5e-10 < b1280_skyrme[2] < 2.0e-10
    )
    return {
        "p3_passed": p3_passed,
        "m_hopf_pred_gev": float(m_hopf_pred_gev),
        "omega_c_h2_pred": float(omega_c_pred),
        "omega_c_h2_rel_err": float(omega_c_rel_err),
        "omega_c_h2_m30": float(omega_c_m30),
        "omega_c_h2_m24": float(omega_c_m24),
        "sym_anti_ratio": float(fo_res[1]),
        "p_relic": float(p_relic),
        "sigma_over_m_bullet": float(sigma_over_m_bullet),
        "r57_be7_e32_mev": be7_skyrme_mev,
        "r57_li7_e32_mev": li7_skyrme_mev,
        "c34_e1_factor_skyrme": float(c34_e1_factor_skyrme),
        "Y_p": float(yp400),
        "p_yp": float(p_yp),
        "D_over_H": float(b1280[0]),
        "p_dh": float(p_dh),
        "He3_over_H": float(b1280[1]),
        "Li7_over_H_std": float(b1280[2]),
        "p_li": float(p_li),
        "Li7_over_H_r57_skyrme_hls": float(b1280_skyrme[2]),
    }


# =============================================================================
# PILLAR 4 (CONDITIONAL_EFT L8.9.2 under IMP.COSMO.*):
#   Quasi-Static 3D Weak-Field AQUAL Action F(y)=sqrt(y(1+y))-asinh(sqrt(y)) 3-Grid 2D BVP
#   on 12 Published SPARC Radial Rotation-Curve Points & NG-IV.113c Non-Double-Counting
# =============================================================================


def _run_pillar4_covariant_dielectric_sparc_and_nogo() -> Dict[str, Any]:
    G_KPC = 4.30091e-6  # kpc (km/s)^2 / M_sun
    C_LIGHT = 299792458.0
    H0_SI = 67.4e3 / 3.085677581491367e22
    G_STAR_SI = C_LIGHT * H0_SI / 6.0  # 1.09139e-10 m/s^2
    # Convert m/s^2 -> (km/s)^2 / kpc: multiply by 3.085677581491367e19 / 1e6 = 3.085677581491367e13
    G_STAR_KPC = G_STAR_SI * 3.085677581491367e13  # 3367.68 (km/s)^2 / kpc

    def solve_2d_dielectric(
        M_disk: float,
        R_d: float,
        z_0: float,
        M_bulge: float,
        a_b: float,
        R_max: float,
        Z_max: float,
        N: int,
        eval_radii: Tuple[float, ...],
        add_nfw_halo: bool = False,
    ) -> Tuple[List[float], List[float], float, float]:
        hR, hZ = R_max / N, Z_max / N
        Ri = (np.arange(N) + 0.5) * hR
        Zj = (np.arange(N) + 0.5) * hZ
        RR, ZZ = np.meshgrid(Ri, Zj, indexing="ij")
        rho_d = (
            (M_disk / (4.0 * math.pi * R_d * R_d * z_0))
            * np.exp(-RR / R_d)
            / (np.cosh(np.minimum(ZZ / z_0, 50.0)) ** 2)
        )
        r_sph = np.sqrt(RR * RR + ZZ * ZZ)
        rho_b = (
            (3.0 * M_bulge / (4.0 * math.pi * a_b**3)) * ((1.0 + (r_sph / a_b) ** 2) ** (-2.5))
            if M_bulge > 0.0
            else 0.0
        )
        M_baryon = M_disk + M_bulge
        rho_tot = rho_d + rho_b
        M_eff_bc = M_baryon
        if add_nfw_halo:
            # NG-IV.113c: Add virialized cosmological NFW Q-Hopfion halo M_200 = 5.39 * M_baryon, c = 10
            M_200 = 5.39 * M_baryon
            # R_200 = (M_200 / (4/3 pi * 200 rho_crit))^(1/3), rho_crit = 126.1 M_sun / kpc^3 at H0=67.4
            R_200 = (M_200 / ((4.0 / 3.0) * math.pi * 200.0 * 126.1)) ** (1.0 / 3.0)
            c_nfw = 10.0
            r_s = R_200 / c_nfw
            f_c = math.log(1.0 + c_nfw) - c_nfw / (1.0 + c_nfw)
            rho_s = M_200 / (4.0 * math.pi * (r_s**3) * f_c)
            x_nfw = np.maximum(r_sph / r_s, 0.05)
            rho_nfw = rho_s / (x_nfw * ((1.0 + x_nfw) ** 2))
            rho_tot = rho_tot + rho_nfw
            x_bc = R_max / r_s
            M_nfw_enc = M_200 * (math.log(1.0 + x_bc) - x_bc / (1.0 + x_bc)) / f_c
            M_eff_bc = M_baryon + M_nfw_enc

        rhs = 4.0 * math.pi * G_KPC * rho_tot
        v2_inf = math.sqrt(G_KPC * M_eff_bc * G_STAR_KPC)
        r_Rmax = np.sqrt(R_max * R_max + Zj * Zj)
        r_Zmax = np.sqrt(Ri * Ri + Z_max * Z_max)
        phi_Rmax = v2_inf * np.log(r_Rmax)
        phi_Zmax = v2_inf * np.log(r_Zmax)

        rp = ((np.arange(N) + 1.0) * hR)[:, None]
        rm = (np.arange(N) * hR)[:, None]
        ri = Ri[:, None]

        def solve_lin(muR: np.ndarray, muZ: np.ndarray, bcR: np.ndarray, bcZ: np.ndarray) -> np.ndarray:
            cRp = (rp * muR) / (ri * hR * hR)
            cRp[-1, :] *= 2.0
            cRm = np.zeros((N, N), dtype=float)
            cRm[1:, :] = (rm[1:, :] * muR[:-1, :]) / (ri[1:, :] * hR * hR)
            cZp = muZ / (hZ * hZ)
            cZp[:, -1] *= 2.0
            cZm = np.zeros((N, N), dtype=float)
            cZm[:, 1:] = muZ[:, :-1] / (hZ * hZ)
            b = rhs.copy()
            b[-1, :] -= cRp[-1, :] * bcR
            b[:, -1] -= cZp[:, -1] * bcZ
            diag = -(cRp + cRm + cZp + cZm).ravel()
            up1 = cZp.copy()
            up1[:, -1] = 0.0
            dn1 = cZm.copy()
            dn1[:, 0] = 0.0
            upN = cRp[:-1, :].ravel()
            dnN = cRm[1:, :].ravel()
            A = diags([dnN, dn1.ravel()[1:], diag, up1.ravel()[:-1], upN], [-N, -1, 0, 1, N], format="csc")
            return spsolve(A, b.ravel()).reshape((N, N))

        mu1 = np.ones((N, N), dtype=float)
        phi_N = solve_lin(mu1, mu1, -G_KPC * M_eff_bc / r_Rmax, -G_KPC * M_eff_bc / r_Zmax)
        phi = v2_inf * np.log(np.maximum(r_sph, 0.5))
        rel_chg = 1.0
        gR_n = np.empty((N, N), dtype=float)
        gZ_n = np.empty((N, N), dtype=float)
        gR_t = np.empty((N, N), dtype=float)
        gZ_t = np.empty((N, N), dtype=float)
        muR = np.ones((N, N), dtype=float)
        muZ = np.ones((N, N), dtype=float)

        for _ in range(44):
            gR_n[:-1, :] = (phi[1:, :] - phi[:-1, :]) / hR
            gR_n[-1, :] = (phi_Rmax - phi[-1, :]) / (0.5 * hR)
            dZ_c = np.empty((N, N), dtype=float)
            dZ_c[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2.0 * hZ)
            dZ_c[:, 0] = (phi[:, 1] - phi[:, 0]) / (2.0 * hZ)
            dZ_c[:, -1] = (phi_Zmax - phi[:, -2]) / (1.5 * hZ)
            gR_t[:-1, :] = 0.5 * (dZ_c[:-1, :] + dZ_c[1:, :])
            gR_t[-1, :] = dZ_c[-1, :]
            xR = np.hypot(gR_n, gR_t) / G_STAR_KPC
            muR = np.maximum(xR / np.sqrt(1.0 + xR * xR), 1e-4)

            gZ_n[:, :-1] = (phi[:, 1:] - phi[:, :-1]) / hZ
            gZ_n[:, -1] = (phi_Zmax - phi[:, -1]) / (0.5 * hZ)
            dR_c = np.empty((N, N), dtype=float)
            dR_c[1:-1, :] = (phi[2:, :] - phi[:-2, :]) / (2.0 * hR)
            dR_c[0, :] = (phi[1, :] - phi[0, :]) / (2.0 * hR)
            dR_c[-1, :] = (phi_Rmax - phi[-2, :]) / (1.5 * hR)
            gZ_t[:, :-1] = 0.5 * (dR_c[:, :-1] + dR_c[:, 1:])
            gZ_t[:, -1] = dR_c[:, -1]
            xZ = np.hypot(gZ_n, gZ_t) / G_STAR_KPC
            muZ = np.maximum(xZ / np.sqrt(1.0 + xZ * xZ), 1e-4)

            phi_new = solve_lin(muR, muZ, phi_Rmax, phi_Zmax)
            rel_chg = float(np.max(np.abs(phi_new - phi)) / max(float(np.max(np.abs(phi_new))), 1.0))
            phi = 0.25 * phi + 0.75 * phi_new
            if rel_chg < 1e-9:
                break

        v_dielec: List[float] = []
        v_newt: List[float] = []
        for r_ev in eval_radii:
            idx_f = int(round(r_ev / hR)) - 1
            g_z0 = (9.0 * float(gR_n[idx_f, 0]) - float(gR_n[idx_f, 1])) / 8.0
            gN_0 = float((phi_N[idx_f + 1, 0] - phi_N[idx_f, 0]) / hR)
            gN_1 = float((phi_N[idx_f + 1, 1] - phi_N[idx_f, 1]) / hR)
            gN_z0 = (9.0 * gN_0 - gN_1) / 8.0
            v_dielec.append(math.sqrt(max(r_ev * g_z0, 0.0)))
            v_newt.append(math.sqrt(max(r_ev * gN_z0, 0.0)))

        dmu_dZ = (muR[:-1, 1:] - muR[:-1, :-1]) / hZ
        dmu_dR = (muZ[1:, :-1] - muZ[:-1, :-1]) / hR
        bm_curl = float(np.max(np.abs(dmu_dZ * gR_n[:-1, :-1] - dmu_dR * gZ_n[:-1, :-1])) / G_STAR_KPC)
        return v_dielec, v_newt, rel_chg, bm_curl

    # Published SPARC multi-radius rotation-curve benchmark points (Lelli, McGaugh & Schombert 2016, AJ 152, 157):
    # Each entry: (name, M_disk, R_d, z_0, M_bulge, a_b, R_max, Z_max, radii_kpc, v_obs_km_s)
    sparc_benchmarks = [
        (
            "NGC2841_HSB",
            1.25e11, 4.2, 0.85, 6.0e10, 1.2,
            30.0, 12.0,
            (4.5, 9.0, 15.0, 21.0),
            (318.0, 305.0, 294.0, 286.0),
        ),
        (
            "NGC3198_Int",
            2.6e10, 3.1, 0.80, 0.3e10, 1.0,
            24.0, 12.0,
            (4.8, 9.6, 14.4, 19.2),
            (143.0, 153.0, 150.0, 149.0),
        ),
        (
            "DDO154_LSB",
            3.7e8, 1.5, 0.75, 0.0, 0.8,
            12.0, 6.0,
            (1.8, 3.6, 5.4, 7.2),
            (34.5, 44.5, 47.2, 47.5),
        ),
    ]

    p_orders: Dict[str, float] = {}
    bm_curls: Dict[str, float] = {}
    frac_errs_dielec: List[float] = []
    frac_errs_newt: List[float] = []
    frac_errs_double: List[float] = []
    ddo_newt_outer_err = 0.0
    double_count_overshoot_max = 0.0

    for name, Md, Rd, z0, Mb, ab, Rmax, Zmax, radii, v_obs in sparc_benchmarks:
        v20, _, _, _ = solve_2d_dielectric(Md, Rd, z0, Mb, ab, Rmax, Zmax, 20, radii, False)
        v40, _, _, _ = solve_2d_dielectric(Md, Rd, z0, Mb, ab, Rmax, Zmax, 40, radii, False)
        v80, vn80, rel80, curl80 = solve_2d_dielectric(Md, Rd, z0, Mb, ab, Rmax, Zmax, 80, radii, False)
        # 3-grid convergence order on outer flat-regime radius (index 2)
        p_fv = math.log2(abs(v20[2] - v40[2]) / max(abs(v40[2] - v80[2]), 1e-15))
        p_orders[name] = float(p_fv)
        bm_curls[name] = float(curl80)

        # NG-IV.113c: Double-counting check (virialized NFW halo + unscreened g_* dielectric)
        vdbl80, _, _, _ = solve_2d_dielectric(Md, Rd, z0, Mb, ab, Rmax, Zmax, 80, radii, True)

        for vd, vn, vdb, vo in zip(v80, vn80, vdbl80, v_obs):
            frac_errs_dielec.append((vd - vo) / vo)
            frac_errs_newt.append((vn - vo) / vo)
            frac_errs_double.append((vdb - vo) / vo)
            if (vdb - vo) / vo > double_count_overshoot_max:
                double_count_overshoot_max = float((vdb - vo) / vo)
        if name == "DDO154_LSB":
            ddo_newt_outer_err = float(abs(vn80[-1] - v_obs[-1]) / v_obs[-1])

    rms_dielec = float(np.sqrt(np.mean(np.array(frac_errs_dielec) ** 2)))
    rms_newt = float(np.sqrt(np.mean(np.array(frac_errs_newt) ** 2)))
    rms_double = float(np.sqrt(np.mean(np.array(frac_errs_double) ** 2)))
    min_bm_curl = min(bm_curls.values())

    p4_passed = bool(
        all(1.80 < pv < 2.50 for pv in p_orders.values())
        and min_bm_curl > 1.0e-3
        and rms_dielec < 0.10
        and ddo_newt_outer_err > 0.50
        and rms_newt > 3.0 * rms_dielec
        and rms_double > 2.5 * rms_dielec
        and double_count_overshoot_max > 0.22
    )
    return {
        "p4_passed": p4_passed,
        "ngc2841_p": p_orders["NGC2841_HSB"],
        "ngc3198_p": p_orders["NGC3198_Int"],
        "ddo154_p": p_orders["DDO154_LSB"],
        "min_bm_curl": float(min_bm_curl),
        "sparc_12pt_rms_dielec": rms_dielec,
        "sparc_12pt_rms_newt": rms_newt,
        "sparc_12pt_rms_double_count": rms_double,
        "ddo154_newt_outer_err": ddo_newt_outer_err,
        "ng113c_double_count_overshoot": double_count_overshoot_max,
    }


# =============================================================================
# Consolidated Entry Point
# =============================================================================


def verify_l819_and_l892_round58_core() -> Dict[str, Any]:
    smoke = run_round58_fast_smoke_core()
    p1 = _run_pillar1_dimensionless_qhopfion_and_3d_pde()
    p2 = _run_pillar2_dimensionless_boltzmann_l8_and_3d_pm_void()
    p3 = _run_pillar3_forward_relic_and_coupled_skyrme_bbn(p1)
    p4 = _run_pillar4_covariant_dielectric_sparc_and_nogo()

    passed_all = bool(
        smoke["passed_all_assertions"]
        and p1["p1_passed"]
        and p2["p2_passed"]
        and p3["p3_passed"]
        and p4["p4_passed"]
    )
    return {
        "passed_all_assertions": passed_all,
        "nogo_ids_closed": ("NG-IV.113a", "NG-IV.113b", "NG-IV.113c"),
        "lean_decl_present": smoke["lean_decl_present"],
        "lean_zero_sorry": smoke["lean_zero_sorry"],
        "lean_axiom_print_count": smoke["lean_axiom_print_count"],
        "sym_ok": smoke["sym_ok"],
        "ppn_1au_dev": smoke["ppn_1au_dev"],
        **p1,
        **p2,
        **p3,
        **p4,
    }
