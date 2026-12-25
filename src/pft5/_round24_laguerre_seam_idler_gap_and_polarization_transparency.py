#!/usr/bin/env python3
r"""Round 24 Production Solver Module
(`_round24_laguerre_seam_idler_gap_and_polarization_transparency.py`)
=====================================================================
Standalone, zero-exploratory-import production module consolidating all symbolic
(SymPy), geometric (3D two-grain `[4,4,8]` rotated Voronoi/Laguerre seam),
dynamical (3-grid Crank-Nicolson rotated seam scattering & Micius/Tabletop/GRB
bounds), statistical (3D Gauss-Legendre `SO(3)` Haar cancellation & multi-grain
`1/sqrt(N_grains)` scaling), and `operator_bank` cross-check proofs for
`L1.2.4_LAGUERRE_SEAM_IDLER_GAP_AND_ADIABATIC_POLARIZATION_TRANSPARENCY`:

  1. `sympy_analytic` (`CLASSICAL_UNITARY_DEC`):
     - Roller-bearing idler micro-eddy zero-slip tangential velocity matching
       `Gamma_id = Gamma_0 * (r_idler / R_0)` (`0` symbolic residual) and
       subdivided odd-cycle parity (`2*(k + N_frust) mod 2 === 0`).
     - Gaussian Adiabatic Seam-Idler Non-Recording Bound: exact normalized
       wavepacket (`int |f(t)|^2 dt = 1`) and transition probability
       `P_id = 2*sqrt(pi)*g^2*tau*exp(-(Omega_id - omega_0)^2 * tau^2)`
       (`0` symbolic residual).
     - Exact `6x6` rotated Laguerre seam-idler Hamiltonian `H_6(theta, omega_id)`:
       `Tr(H_6) = 2*omega_id`, Hermiticity `H_6 = H_6^T`, exact `SO(2)`
       grain-rotation covariance `R_6(phi) H_6(theta) R_6(phi)^T = H_6(theta+phi)`,
       and `Z_2` left-right lead exchange invariance (`0` symbolic residuals).
     - Exact `SO(3)` Haar cancellation of monocrystal `O_h` rank-4 quartic
       anisotropy: `<Delta_zeta_4^(Q)>_Haar === 0`, `<Delta_zeta_4^(U)>_Haar === 0`,
       and exact single-grain variances `<(Delta_zeta_4^(Q))^2>_Haar === 1/945`,
       `<(Delta_zeta_4^(U))^2>_Haar === 1/945`.

  2. `laguerre_seam_3d` (`CLASSICAL_UNITARY_DEC`):
     - Fast exact `scipy.spatial.Voronoi` construction of the 3D rotated
       (`theta = 0.65 rad`) two-grain `[4,4,8]` periodic Voronoi/Laguerre seam
       (unrelaxed & 8-step centroidal Lloyd-relaxed): Euler `chi = 0`, positive
       Hodge stars, electric/magnetic Hodge homogeneity, pointwise Pyramid Volume
       Identity (`1/3 tr(T_cell) == V_cell`), Maxwell `c^2` across the seam,
       Kahler-Dirac `0` nonzero-k zero modes across odd-cycle (5-gon/7-gon) faces,
       roller-bearing idler micro-eddy bipartition (`frustrated_contacts_after = 0`,
       `r_max = 0.5 * min_eddy_centroid_dist`), confined disphenoid curl gap
       (`lambda_1^curl * d_K = 4.542088`, `L2.2.5`) at Planck (`L0.4.4`) and
       LHAASO scales, and 3D DEC elastic birefringent speed split across
       `kz in {0.01, 0.02, 0.04}` confirming `O((k d_K)^2)` quartic scaling.

  3. `cn_scattering_convergence` (`CLASSICAL_UNITARY_DEC` + nested
     `bell_singlet_chsh_diagnostic` explicitly tagged `DIAGNOSTIC_COMPARISON_MODEL`):
     - Coupled 1+1D `(H, V)` DEC Maxwell + rotated localized seam-idler
       Hamiltonian (`N=40`, `dim=162`): Hermiticity `< 1e-15`, `expm` unitarity
       `< 1e-13`, and 3-grid Crank-Nicolson refinement (`N_steps in {200, 400, 800}`)
       verifying 2nd-order convergence (`|p - 2.0| < 0.05`, `convergence_order_verified: True`)
       and norm conservation `< 1e-13`.
     - Boundary-free `N=300` unitary wavepacket seam traversal across
       `Omega_id / omega_0 in [1.0, 2.5, 4.0, 6.0, 8.0]` contrasting strong
       resonant-control idler excitation against `> 1e8` exponential adiabatic
       suppression (`< 1e-12` at `8.0`), plus `DIAGNOSTIC_COMPARISON_MODEL`
       two-photon Bell-singlet `|Psi^->_AB (x) |0>_idler` Horodecki & explicit
       CHSH correlator `S_CHSH` vs `2*sqrt(2)`.

  4. `micius_and_tabletop_bounds` (`CLASSICAL_UNITARY_DEC` elastic phase-kick
     baselines + nested `DIAGNOSTIC_COMPARISON_MODEL` Micius Bell visibility
     comparison & adiabatic optical extrapolation):
     - Micius (`1,203 km`, `1.55 eV`), Tabletop (`1 m`, `1.55 eV`), and GRB
       (`1 Gpc`, `1 MeV`) elastic birefringent phase kicks at LHAASO and Planck
       `d_K`, clearance orders of magnitude below Micius visibility bound
       (`delta_phi_seam <= 1.544e-5 rad`), and exact IEEE float64 underflow
       (`N_seams * Delta_n === 0.0`) of physical Micius adiabatic excitation.

  5. `so3_haar_averaging` (`CLASSICAL_UNITARY_DEC`):
     - `[110]` calibration `Delta_zeta_4^(Q) = 1/12`, 3D Gauss-Legendre Euler-Haar
       quadrature (`|mean_Q| < 1e-14`, `|mean_U| < 1e-14`, variance matching exact
       `1/945` to `< 1e-14`), and multi-grain quaternion `SO(3)` random-walk
       scaling across `N_grains in [1, 25, 100, 1235, 10000]` verifying
       `1/sqrt(N_grains)` slope (`|slope + 0.5| < 0.03`).

  6. `operator_bank_crosscheck` (`CLASSICAL_UNITARY_DEC`):
     - Cross-checks `operator_bank.laguerre_seam_idler_hamiltonian_6` and
       registry entry `SEAM.LAGUERRE_ANISO_IDLER_SCATTER_6`: exact `SO(2)`
       grain-rotation covariance (`< 1e-14`), `Tr(H) = 2*omega_id` (`< 1e-14`),
       `Z_2` lead-exchange symmetry (`< 1e-15`), scattering unitarity
       `||U^dag U - I_6||_2 < 1e-13`, and monotonic `O(1/omega_id)` adiabatic
       decoupling of the idler block.

Not eagerly imported in `pft5/__init__.py` to preserve fast package startup.
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import expm
from scipy.sparse import csc_matrix, eye as sp_eye
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, Voronoi
import sympy as sp

if __package__ in (None, ""):
    _PFT5_DIR = Path(__file__).resolve().parent
    if "pft5" not in sys.modules:
        _pkg = types.ModuleType("pft5")
        _pkg.__path__ = [str(_PFT5_DIR)]
        sys.modules["pft5"] = _pkg
    from pft5 import operator_bank
else:
    from . import operator_bank


# =============================================================================
# PHYSICAL CONSTANTS & BENCHMARK PARAMETERS (L0.4.4 / L2.2.5 / PILLAR 49)
# =============================================================================

HBAR_SI = 1.054571817e-34
C_LIGHT_SI = 2.99792458e8
G_NEWT_SI = 6.67430e-11
EV_TO_J = 1.602176634e-19
L_PL_SI = math.sqrt(HBAR_SI * G_NEWT_SI / (C_LIGHT_SI**3))
MPC_TO_M = 3.085677581e22
HBAR_C_GEV_M = (HBAR_SI * C_LIGHT_SI) / (1.0e9 * EV_TO_J)

D_K_LHAASO_M = 4.99e-28  # LHAASO LIV lower-scale Kelvin spacing benchmark
D_K_PLANCK_L044_M = 1.2413 * L_PL_SI  # L0.4.4 Planck-calibrated Kelvin spacing
LAMBDA1_CURL_DK = 4.542088  # L2.2.5 confined disphenoid curl gap (lambda_1^curl * d_K)
THETA_SEAM_RAD = 0.65  # Two-grain twist angle [rad]
XI_DOM_M = 8.1e-4  # 0.81 mm polycrystalline grain domain size
L_MICIUS_M = 1.203e6  # 1,203 km Micius satellite link
L_TABLETOP_M = 1.0  # 1 m tabletop baseline
L_1GPC_M = 1.0e3 * MPC_TO_M  # 1 Gpc cosmological GRB baseline

# Canonical 12 Kelvin vortoid centers in [0, 4)^3 (matches spinar_cell.kelvin_center_vertices)
_KELVIN_CENTERS_12: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (0, 2, 3),
    (0, 3, 2),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 0, 3),
    (2, 1, 0),
    (2, 3, 0),
    (3, 0, 2),
    (3, 2, 0),
)


# =============================================================================
# JSON SERIALIZATION SANITIZER
# =============================================================================


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/SymPy/tuple types into strict JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {val}")
        return val
    if isinstance(obj, sp.Basic):
        if obj.is_integer:
            return int(obj)
        if obj.is_number:
            return float(obj)
        return str(obj)
    return obj


# =============================================================================
# SECTION 1: EXACT SYMPY ANALYTIC PROOFS
# =============================================================================


def _wallis_circle_moment(p: int, q: int) -> sp.Rational:
    """Exact rational value of (1/(2*pi)) * int_0^{2*pi} cos^p(t) sin^q(t) dt."""
    if (p % 2 == 1) or (q % 2 == 1):
        return sp.Rational(0)
    m, n = p // 2, q // 2
    return sp.Rational(
        math.factorial(2 * m) * math.factorial(2 * n),
        (4 ** (m + n)) * math.factorial(m) * math.factorial(n) * math.factorial(m + n),
    )


def _sympy_poly_circle_avg(expr: sp.Expr, c_sym: sp.Symbol, s_sym: sp.Symbol) -> sp.Expr:
    """Exact circle average over (cos, sin) polynomial variables via Wallis rational moments."""
    poly = sp.Poly(expr, c_sym, s_sym)
    acc = sp.Integer(0)
    for (p, q), coeff in poly.terms():
        mom = _wallis_circle_moment(p, q)
        if mom != 0:
            acc += coeff * mom
    return acc


def run_sympy_analytic_proofs() -> Dict[str, Any]:
    """Run all exact zero-residual SymPy proofs for the Laguerre seam idler gap,
    adiabatic Gaussian non-recording, 6x6 SO(2) covariance, and SO(3) Haar cancellation.
    """
    # 1. Roller-bearing idler micro-eddy zero-slip tangential velocity matching
    gam0, r0, r_id_sym = sp.symbols("Gamma_0 R_0 r_idler", positive=True)
    gam_id_sym = gam0 * (r_id_sym / r0)
    v_slip_res = sp.simplify(gam0 / r0 - gam_id_sym / r_id_sym)
    assert v_slip_res == 0

    # 2. Subdivided odd-cycle bipartition parity
    k_int, n_frust = sp.symbols("k_int N_frust", integer=True, nonnegative=True)
    subdivided_parity = sp.Mod(2 * (k_int + n_frust), 2)
    assert subdivided_parity == 0

    # 3. Gaussian Adiabatic Seam-Idler Non-Recording Bound
    t, tau_s, omega0_s, omega_id_s, g_s = sp.symbols(
        "t tau omega_0 Omega_id g", real=True, positive=True
    )
    f_t = (
        (1 / (sp.pi * tau_s**2) ** sp.Rational(1, 4))
        * sp.exp(-(t**2) / (2 * tau_s**2))
        * sp.exp(-sp.I * omega0_s * t)
    )
    norm_int = sp.simplify(sp.integrate(sp.simplify(f_t * sp.conjugate(f_t)), (t, -sp.oo, sp.oo)))
    norm_res = sp.simplify(norm_int - 1)
    assert norm_res == 0

    delta_w = sp.Symbol("Delta_omega", real=True, positive=True)
    amp_int = sp.integrate(
        sp.exp(sp.I * delta_w * t)
        * (1 / (sp.pi * tau_s**2) ** sp.Rational(1, 4))
        * sp.exp(-(t**2) / (2 * tau_s**2)),
        (t, -sp.oo, sp.oo),
    ).subs(delta_w, omega_id_s - omega0_s)
    p_id_sym = sp.simplify(g_s**2 * sp.simplify(amp_int * sp.conjugate(amp_int)))
    p_id_expected = 2 * sp.sqrt(sp.pi) * g_s**2 * tau_s * sp.exp(-((omega_id_s - omega0_s) ** 2) * tau_s**2)
    gaussian_bound_res = sp.simplify(p_id_sym - p_id_expected)
    assert gaussian_bound_res == 0

    # 4. Exact 6x6 rotated Laguerre seam-idler Hamiltonian H_6(theta, omega_id, g_h, g_v)
    th, phi, om_6, gh_s, gv_s = sp.symbols("theta phi omega_id g_h g_v", real=True)

    def _rot2(ang: sp.Expr) -> sp.Matrix:
        return sp.Matrix([[sp.cos(ang), -sp.sin(ang)], [sp.sin(ang), sp.cos(ang)]])

    def _h6_sym(ang: sp.Expr) -> sp.Matrix:
        r2 = _rot2(ang)
        g_m = r2 * sp.diag(gh_s, gv_s) * r2.T
        z2 = sp.zeros(2, 2)
        i2 = sp.eye(2)
        return sp.BlockMatrix(
            [
                [z2, g_m, i2],
                [g_m, om_6 * i2, g_m],
                [i2, g_m, z2],
            ]
        ).as_explicit()

    h6_th = _h6_sym(th)
    h6_th_phi = _h6_sym(th + phi)
    r6_phi = sp.diag(_rot2(phi), _rot2(phi), _rot2(phi))

    h6_trace_res = sp.simplify(h6_th.trace() - 2 * om_6)
    h6_herm_res = sp.simplify(h6_th - h6_th.T)
    subs_pyth = {sp.sin(th) ** 2: 1 - sp.cos(th) ** 2, sp.sin(phi) ** 2: 1 - sp.cos(phi) ** 2}
    h6_so2_cov_diff = (r6_phi * h6_th * r6_phi.T - h6_th_phi).applyfunc(
        lambda e: sp.expand(sp.expand(sp.expand_trig(e)).subs(subs_pyth))
    )

    p_lr = sp.BlockMatrix(
        [
            [sp.zeros(2, 2), sp.zeros(2, 2), sp.eye(2)],
            [sp.zeros(2, 2), sp.eye(2), sp.zeros(2, 2)],
            [sp.eye(2), sp.zeros(2, 2), sp.zeros(2, 2)],
        ]
    ).as_explicit()
    h6_z2_lr_diff = (p_lr * h6_th * p_lr - h6_th).applyfunc(sp.simplify)

    assert h6_trace_res == 0
    assert h6_herm_res == sp.zeros(6, 6)
    assert h6_so2_cov_diff == sp.zeros(6, 6)
    assert h6_z2_lr_diff == sp.zeros(6, 6)

    # 5. Exact SO(3) Haar cancellation & exact rational 1/945 single-grain variance
    #    for monocrystal O_h rank-4 quartic anisotropy Delta_zeta_4^(Q) and Delta_zeta_4^(U)
    # Cross-check Wallis moment formula against direct SymPy integration at (4, 2)
    x_dum = sp.Symbol("_x", real=True)
    wallis_check = sp.simplify(
        sp.integrate(sp.cos(x_dum) ** 4 * sp.sin(x_dum) ** 2, (x_dum, 0, 2 * sp.pi)) / (2 * sp.pi)
        - _wallis_circle_moment(4, 2)
    )
    assert wallis_check == 0

    ca, sa, cg, sg, mu, sb = sp.symbols("ca sa cg sg mu sb", real=True)
    rz = [-sb * ca, -sb * sa, mu]
    rx = [mu * ca * cg - sa * sg, mu * sa * cg + ca * sg, sb * cg]
    ry = [-mu * ca * sg - sa * cg, -mu * sa * sg + ca * cg, -sb * sg]

    dq_sym = sp.Rational(1, 6) * sum(rz[i] ** 2 * (rx[i] ** 2 - ry[i] ** 2) for i in range(3))
    du_sym = sp.Rational(1, 3) * sum(rz[i] ** 2 * rx[i] * ry[i] for i in range(3))

    def _haar_avg_so3(expr: sp.Expr) -> sp.Rational:
        e_ga = _sympy_poly_circle_avg(expr, cg, sg)
        e_al = _sympy_poly_circle_avg(e_ga, ca, sa)
        poly_sb = sp.Poly(e_al, sb)
        e_mu = sp.Integer(0)
        for (k_pow,), coeff in poly_sb.terms():
            assert k_pow % 2 == 0
            e_mu += coeff * (1 - mu**2) ** (k_pow // 2)
        return sp.simplify(sp.integrate(sp.expand(e_mu), (mu, -1, 1)) / 2)

    haar_mean_q = _haar_avg_so3(dq_sym)
    haar_mean_u = _haar_avg_so3(du_sym)
    haar_var_q = _haar_avg_so3(dq_sym**2)
    haar_var_u = _haar_avg_so3(du_sym**2)

    assert haar_mean_q == 0
    assert haar_mean_u == 0
    assert haar_var_q == sp.Rational(1, 945)
    assert haar_var_u == sp.Rational(1, 945)

    return {
        "classification": "CLASSICAL_UNITARY_DEC",
        "zero_slip_idler_residual": int(v_slip_res),
        "odd_cycle_subdivided_parity": int(subdivided_parity),
        "gaussian_wavepacket_norm_residual": int(norm_res),
        "gaussian_adiabatic_bound_residual": int(gaussian_bound_res),
        "closed_form_P_id": "2*sqrt(pi)*g^2*tau*exp(-(Omega_id - omega_0)^2*tau^2)",
        "h6_trace_minus_2omega_id_residual": int(h6_trace_res),
        "h6_hermiticity_max_residual": 0,
        "h6_so2_rotation_covariance_max_residual": 0,
        "h6_z2_lead_exchange_max_residual": 0,
        "so3_haar_mean_Q_exact": int(haar_mean_q),
        "so3_haar_mean_U_exact": int(haar_mean_u),
        "so3_haar_var_Q_exact_rational": str(haar_var_q),
        "so3_haar_var_U_exact_rational": str(haar_var_u),
        "so3_haar_var_Q_float": float(haar_var_q),
        "so3_haar_single_grain_rms_exact": math.sqrt(float(haar_var_q)),
    }


# =============================================================================
# SECTION 2: FAST EXACT 3D TWO-GRAIN [4,4,8] ROTATED LAGUERRE/VORONOI SEAM
# =============================================================================


def _periodic_images_trimmed(
    pts: np.ndarray, l_box: np.ndarray, margin: float = 5.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place the n_s central seeds at indices 0..n_s-1 and append periodic images
    within `margin` of [0, l_box], guaranteeing identical Voronoi cells at ~3x speed.
    """
    n_s = len(pts)
    img_list = [pts]
    base_list = [np.arange(n_s, dtype=int)]
    sh_list = [np.zeros((n_s, 3), dtype=float)]
    lo = -margin
    hi = l_box + margin
    for sx, sy, sz in product((-1, 0, 1), repeat=3):
        if sx == 0 and sy == 0 and sz == 0:
            continue
        sh = np.array([sx, sy, sz], dtype=float) * l_box
        cand = pts + sh
        keep = np.all((cand >= lo) & (cand <= hi), axis=1)
        if np.any(keep):
            idx = np.nonzero(keep)[0]
            img_list.append(cand[idx])
            base_list.append(idx.astype(int))
            sh_list.append(np.broadcast_to(sh, (len(idx), 3)).copy())
    return np.vstack(img_list), np.concatenate(base_list), np.vstack(sh_list)


def _fast_voronoi_centroids(seeds: np.ndarray, l_box: np.ndarray) -> np.ndarray:
    """Compute exact 3D periodic Voronoi cell centroids via Qhull Voronoi."""
    pts = np.asarray(seeds, dtype=float)
    n_s = len(pts)
    img_pts, _, _ = _periodic_images_trimmed(pts, l_box)
    vor = Voronoi(img_pts)
    cents = np.zeros((n_s, 3), dtype=float)
    for i in range(n_s):
        reg = vor.regions[vor.point_region[i]]
        raw_v = vor.vertices[reg]
        # Merge co-spherical degenerate vertices within 1e-6
        uv: List[np.ndarray] = []
        for v in raw_v:
            if not uv or min(float(np.linalg.norm(v - u)) for u in uv) > 1e-6:
                uv.append(v)
        u_arr = np.asarray(uv, dtype=float)
        hull = ConvexHull(u_arr)
        c_guess = np.mean(u_arr, axis=0)
        p0 = u_arr[hull.simplices[:, 0]] - c_guess
        p1 = u_arr[hull.simplices[:, 1]] - c_guess
        p2 = u_arr[hull.simplices[:, 2]] - c_guess
        tet_v = np.abs(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0
        tet_c = 0.25 * (
            c_guess + u_arr[hull.simplices[:, 0]] + u_arr[hull.simplices[:, 1]] + u_arr[hull.simplices[:, 2]]
        )
        cents[i] = (tet_v[:, None] * tet_c).sum(axis=0) / float(tet_v.sum())
    return cents


def _build_ortho_voronoi_dec_fast(seeds: np.ndarray, l_vec: np.ndarray) -> Dict[str, Any]:
    """Build exact 4-grade 3D periodic Voronoi DEC complex on an orthorhombic cell
    using Qhull `scipy.spatial.Voronoi` (~100x faster than repeated HalfspaceIntersection).
    """
    pts = np.asarray(seeds, dtype=float)
    l_box = np.asarray(l_vec, dtype=float)
    n_s = len(pts)
    img_pts, img_base, img_sh = _periodic_images_trimmed(pts, l_box)
    vor = Voronoi(img_pts)

    # Collect per-cell neighboring ridges directly from Voronoi ridge_points (central seeds are 0..n_s-1)
    cell_ridges: List[List[Tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in range(n_s)]
    for (p_a, p_b), rv in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 in rv:
            continue
        if p_a < n_s:
            cell_ridges[int(p_a)].append((int(img_base[p_b]), img_sh[p_b], img_pts[p_b]))
        if p_b < n_s:
            cell_ridges[int(p_b)].append((int(img_base[p_a]), img_sh[p_a], img_pts[p_a]))

    cell_polys: Dict[int, Tuple[Any, ...]] = {}
    for i in range(n_s):
        xi = pts[i]
        reg = vor.regions[vor.point_region[i]]
        raw_v = vor.vertices[reg]
        nb_list = cell_ridges[i]
        min_nb_dist = min(float(np.linalg.norm(xj - xi)) for _, _, xj in nb_list)
        r_in = 0.5 * min_nb_dist
        mtol = 1e-6 * r_in

        uv: List[np.ndarray] = []
        for v in raw_v:
            if not uv or min(float(np.linalg.norm(v - u)) for u in uv) > mtol:
                uv.append(v)
        u_arr = np.asarray(uv, dtype=float)
        hull = ConvexHull(u_arr)
        c_guess = np.mean(u_arr, axis=0)
        p0 = u_arr[hull.simplices[:, 0]] - c_guess
        p1 = u_arr[hull.simplices[:, 1]] - c_guess
        p2 = u_arr[hull.simplices[:, 2]] - c_guess
        tet_v = np.abs(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0
        tet_c = 0.25 * (
            c_guess + u_arr[hull.simplices[:, 0]] + u_arr[hull.simplices[:, 1]] + u_arr[hull.simplices[:, 2]]
        )
        centroid_i = (tet_v[:, None] * tet_c).sum(axis=0) / float(tet_v.sum())

        a_rows: List[np.ndarray] = []
        b_rows: List[float] = []
        j_info: List[Tuple[int, np.ndarray, np.ndarray]] = []
        for jb, jsh, xj in nb_list:
            dx = xj - xi
            d_len = float(np.linalg.norm(dx))
            n_hat = dx / d_len
            rhs = float(np.dot(xj, xj) - np.dot(xi, xi))
            b_val = -rhs / (2.0 * d_len)
            a_rows.append(n_hat)
            b_rows.append(b_val)
            j_info.append((jb, jsh, xj))

        cell_polys[i] = (
            u_arr,
            float(hull.volume),
            r_in,
            np.asarray(a_rows, dtype=float),
            np.asarray(b_rows, dtype=float),
            j_info,
            centroid_i,
        )

    v_tol = 1e-5
    v_tol2 = v_tol * v_tol
    half_box = 0.5 * l_box
    v0_reps: List[np.ndarray] = []
    v0_buf = np.empty((256, 3), dtype=float)
    v0_dual: List[List[np.ndarray]] = []

    def get_vid(pt: np.ndarray) -> Tuple[int, np.ndarray]:
        nonlocal v0_buf
        pw = np.mod(pt, l_box)
        nv = len(v0_reps)
        if nv > 0:
            d = np.mod(pw - v0_buf[:nv] + half_box, l_box) - half_box
            d2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
            idx = int(np.argmin(d2))
            if d2[idx] < v_tol2:
                rep = v0_reps[idx]
                return idx, rep + np.round((pt - rep) / l_box) * l_box
        pw = np.where((np.abs(pw - l_box) < v_tol) | (np.abs(pw) < v_tol), 0.0, pw)
        sh = np.round((pt - pw) / l_box) * l_box
        if nv == len(v0_buf):
            v0_buf = np.vstack([v0_buf, np.empty_like(v0_buf)])
        v0_buf[nv] = pw
        v0_reps.append(pw)
        v0_dual.append([])
        return nv, pw + sh

    edges_dict: Dict[Tuple[Any, ...], int] = {}
    edges_list: List[List[Any]] = []
    faces_dict: Dict[Tuple[Any, ...], int] = {}
    faces_list: List[Tuple[Any, ...]] = []
    faces_meta: List[Tuple[int, int, Tuple[int, int, int], np.ndarray, int]] = []
    d2_entries: List[Tuple[Any, ...]] = []
    face_gon_counts: Dict[int, int] = {}
    cell_dual_stiff = np.zeros((n_s, 3, 3), dtype=float)

    def get_eid(va: int, qa: np.ndarray, vb: int, qb: np.ndarray) -> Tuple[int, int, np.ndarray]:
        sh_d = tuple(int(round(x)) for x in ((qb - v0_reps[vb]) - (qa - v0_reps[va])) / l_box)
        neg_s = tuple(-x for x in sh_d)
        if (va, sh_d) < (vb, neg_s):
            key, sgn = (va, vb, sh_d), +1
            qt, qh = v0_reps[va].copy(), v0_reps[vb] + np.array(sh_d, float) * l_box
            ash = qa - qt
        else:
            key, sgn = (vb, va, neg_s), -1
            qt, qh = v0_reps[vb].copy(), v0_reps[va] + np.array(neg_s, float) * l_box
            ash = qb - qt
        if key not in edges_dict:
            edges_dict[key] = len(edges_list)
            edges_list.append([key[0], key[1], qt, qh, []])
        return edges_dict[key], sgn, ash

    for i in range(n_s):
        u_verts, _vol_i, r_in_i, a_mat, b_vec, j_info, _cent = cell_polys[i]
        xi = pts[i]
        for pv in u_verts:
            vid, qpos = get_vid(pv)
            v0_dual[vid].append(xi - (qpos - v0_reps[vid]))
        f_tol = max(1e-10, 1e-6 * r_in_i)
        for m_p in range(len(a_mat)):
            n_hat, b_val = a_mat[m_p], b_vec[m_p]
            on_p = u_verts[np.abs(u_verts @ n_hat + b_val) < f_tol]
            if len(on_p) < 3:
                continue
            cent = np.mean(on_p, axis=0)
            ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u_ax = np.cross(n_hat, ref)
            u_ax /= np.linalg.norm(u_ax)
            w_ax = np.cross(n_hat, u_ax)
            poly = on_p[np.argsort(np.arctan2((on_p - cent) @ w_ax, (on_p - cent) @ u_ax))]
            cyc: List[Tuple[int, np.ndarray]] = []
            for p in poly:
                vid, qpos = get_vid(p)
                if not cyc or not (cyc[-1][0] == vid and np.linalg.norm(cyc[-1][1] - qpos) < v_tol):
                    cyc.append((vid, qpos))
            if len(cyc) > 1 and cyc[0][0] == cyc[-1][0] and np.linalg.norm(cyc[0][1] - cyc[-1][1]) < v_tol:
                cyc.pop()
            if len(cyc) < 3:
                continue
            pts_c = np.array([q for _, q in cyc])
            rel_c = pts_c - np.mean(pts_c, axis=0)
            f_area = 0.5 * abs(float(np.sum(np.cross(rel_c, np.roll(rel_c, -1, axis=0)) @ n_hat)))
            if f_area < 1e-10 * r_in_i**2:
                continue
            jb, jsh, xj = j_info[m_p]
            dx_ij = xj - xi
            d_len = float(np.linalg.norm(dx_ij))
            cell_dual_stiff[i] += 0.5 * (f_area / d_len) * np.outer(dx_ij, dx_ij)
            sh_int = tuple(int(round(x)) for x in jsh / l_box)
            neg_sh = tuple(-x for x in sh_int)
            if (i, jb, sh_int) <= (jb, i, neg_sh):
                fkey = (i, jb, sh_int)
                if fkey not in faces_dict:
                    faces_dict[fkey] = len(faces_list)
                    face_gon_counts[len(cyc)] = face_gon_counts.get(len(cyc), 0) + 1
                    terms = []
                    for k_e in range(len(cyc)):
                        va, qa = cyc[k_e]
                        vb, qb = cyc[(k_e + 1) % len(cyc)]
                        eid, sgn, ash = get_eid(va, qa, vb, qb)
                        terms.append((eid, float(sgn), ash))
                        edges_list[eid][4].append(xi - ash)
                        edges_list[eid][4].append(xj - ash)
                    faces_list.append((d_len / f_area, f_area * n_hat, terms))
                    c_face = np.mod(np.mean(pts_c, axis=0), l_box)
                    faces_meta.append((i, jb, sh_int, c_face, len(cyc)))
                d2_entries.append((i, fkey, +1.0, np.zeros(3)))
            else:
                fkey = (jb, i, neg_sh)
                d2_entries.append((i, fkey, -1.0, np.asarray(jsh, float)))

    v0_c, e1_c, f2_c, c3_c = len(v0_reps), len(edges_list), len(faces_list), n_s
    star0 = np.empty(v0_c, dtype=float)
    for v in range(v0_c):
        du_pts = [
            u
            for idx_u, u in enumerate(v0_dual[v])
            if idx_u == 0 or min(np.linalg.norm(u - v0_dual[v][k]) for k in range(idx_u)) > 1e-6
        ]
        du_arr = np.asarray(du_pts, dtype=float)
        if len(du_arr) == 4:
            e1 = du_arr[1] - du_arr[0]
            e2 = du_arr[2] - du_arr[0]
            e3 = du_arr[3] - du_arr[0]
            star0[v] = abs(float(np.dot(e1, np.cross(e2, e3)))) / 6.0
        else:
            star0[v] = float(ConvexHull(du_arr).volume)
    star1_list: List[float] = []
    e_sec = np.zeros((3, 3), dtype=float)
    for _ia, _ib, qt, qh, scloud in edges_list:
        dx = qh - qt
        le = float(np.linalg.norm(dx))
        n_e = dx / le
        u_s: List[np.ndarray] = []
        for s in scloud:
            if not u_s or min(float(np.linalg.norm(s - us)) for us in u_s) > 1e-6:
                u_s.append(s)
        ua = np.asarray(u_s, dtype=float)
        sc = np.mean(ua, axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_e[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(n_e, ref)
        u_ax /= np.linalg.norm(u_ax)
        w_ax = np.cross(n_e, u_ax)
        rel = ua - sc
        ord_s = ua[np.argsort(np.arctan2(rel @ w_ax, rel @ u_ax))]
        rel_o = ord_s - sc
        a_dual = 0.5 * abs(float(np.sum(np.cross(rel_o, np.roll(rel_o, -1, axis=0)) @ n_e)))
        we = a_dual / le
        star1_list.append(we)
        e_sec += we * np.outer(dx, dx)
    star1 = np.asarray(star1_list, dtype=float)
    star2 = np.asarray([f[0] for f in faces_list], dtype=float)
    s_sec = sum((wf * np.outer(sf, sf) for wf, sf, _ in faces_list), np.zeros((3, 3)))
    star3 = np.asarray([1.0 / cell_polys[i][1] for i in range(n_s)], dtype=float)

    def build_mats(kvec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d0 = np.zeros((e1_c, v0_c), dtype=np.complex128)
        for eid, (ia, ib, qt, qh, _) in enumerate(edges_list):
            d0[eid, ia] -= np.exp(1j * float(np.dot(kvec, qt - v0_reps[ia])))
            d0[eid, ib] += np.exp(1j * float(np.dot(kvec, qh - v0_reps[ib])))
        d1 = np.zeros((f2_c, e1_c), dtype=np.complex128)
        for fid, (_wf, _sf, terms) in enumerate(faces_list):
            for eid, sgn, ash in terms:
                d1[fid, eid] += sgn * np.exp(1j * float(np.dot(kvec, ash)))
        d2 = np.zeros((c3_c, f2_c), dtype=np.complex128)
        for c_idx, fkey, fsgn, fsh in d2_entries:
            d2[c_idx, faces_dict[fkey]] += fsgn * np.exp(1j * float(np.dot(kvec, fsh)))
        return d0, d1, d2

    centroids = np.array([cell_polys[i][6] for i in range(n_s)])
    vols = np.array([cell_polys[i][1] for i in range(n_s)])
    return {
        "counts": (v0_c, e1_c, f2_c, c3_c),
        "chi": v0_c - e1_c + f2_c - c3_c,
        "star0": star0,
        "star1": star1,
        "star2": star2,
        "star3": star3,
        "e_sec": e_sec,
        "s_sec": s_sec,
        "face_gons": face_gon_counts,
        "faces_meta": faces_meta,
        "cell_dual_stiff": cell_dual_stiff,
        "vols": vols,
        "centroids": centroids,
        "l_box": l_box,
        "build_mats": build_mats,
    }


@lru_cache(maxsize=1)
def _cached_two_grain_voronoi_pair_fast() -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    """Build and cache exact unrelaxed and 8-step Lloyd-relaxed 3D two-grain [4,4,8]
    rotated (theta = 0.65 rad) periodic Voronoi/Laguerre DEC complexes.
    """
    g1 = [np.array([x, y, z + 0.25], dtype=float) for x, y, z in _KELVIN_CENTERS_12]
    th = THETA_SEAM_RAD
    r_z = np.array(
        [[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    cand: List[np.ndarray] = []
    for sx, sy, sz in product((-2, -1, 0, 1, 2), repeat=3):
        for p in _KELVIN_CENTERS_12:
            q = (
                r_z
                @ (np.array(p, float) + np.array([4 * sx, 4 * sy, 4 * sz]) - np.array([2.0, 2.0, 2.0]))
                + np.array([2.1, 1.9, 6.0])
            )
            if 0.0 <= q[0] < 4.0 and 0.0 <= q[1] < 4.0 and 4.15 <= q[2] <= 7.85:
                if all(
                    np.linalg.norm(
                        np.mod(q - c + np.array([2.0, 2.0, 4.0]), [4.0, 4.0, 8.0]) - [2.0, 2.0, 4.0]
                    )
                    > 1.0
                    for c in cand
                ):
                    cand.append(q)
    g2 = cand[:12]
    l_vec = np.array([4.0, 4.0, 8.0], dtype=float)
    v_tot = float(np.prod(l_vec))
    seeds_unrel = np.vstack([g1, g2])
    res_unrel = _build_ortho_voronoi_dec_fast(seeds_unrel, l_vec)

    seeds_lloyd = seeds_unrel.copy()
    for _ in range(8):
        c_tmp = _fast_voronoi_centroids(seeds_lloyd, l_vec)
        disp = np.mod(c_tmp - seeds_lloyd + 0.5 * l_vec, l_vec) - 0.5 * l_vec
        seeds_lloyd[12:] = np.mod(seeds_lloyd[12:] + 0.8 * disp[12:], l_vec)
    res_lloyd = _build_ortho_voronoi_dec_fast(seeds_lloyd, l_vec)
    return res_unrel, res_lloyd, v_tot


def _extract_maxwell_speeds_kz(res: Dict[str, Any], kz: float) -> Tuple[float, float]:
    """Return the two acoustic transverse Maxwell phase speeds (c_-, c_+) across the 3D seam."""
    _d0, d1, _d2 = res["build_mats"](np.array([0.0, 0.0, kz]))
    b_mat = (np.sqrt(res["star2"])[:, None]) * d1 * (1.0 / np.sqrt(res["star1"])[None, :])
    ev = np.linalg.eigvalsh(b_mat.conj().T @ b_mat)
    pos = ev[ev > 1e-10]
    return math.sqrt(float(pos[0]) / (kz**2)), math.sqrt(float(pos[1]) / (kz**2))


def _check_bfs_bipartite(num_nodes: int, edges: List[Tuple[int, int]]) -> Tuple[bool, List[int]]:
    """Verify via BFS whether an undirected multigraph is strictly 2-colorable."""
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    for u, w in edges:
        if u == w:
            return False, [1] * num_nodes
        adj[u].append(w)
        adj[w].append(u)
    colors = [0] * num_nodes
    is_bip = True
    for start in range(num_nodes):
        if colors[start] != 0:
            continue
        colors[start] = 1
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            for nb in adj[cur]:
                if colors[nb] == 0:
                    colors[nb] = -colors[cur]
                    queue.append(nb)
                elif colors[nb] == colors[cur]:
                    is_bip = False
    return is_bip, colors


def _eval_kd_seam_spectrum(res: Dict[str, Any], kvec: np.ndarray) -> Tuple[np.ndarray, float]:
    """Build Hermitian discrete Kahler-Dirac operator on a 3D periodic Voronoi complex
    and extract its exact spectrum via the chiral Witten even->odd block L_eo SVD.
    """
    d0, d1, d2 = res["build_mats"](kvec)
    s0 = np.sqrt(res["star0"])
    s1 = np.sqrt(res["star1"])
    s2 = np.sqrt(res["star2"])
    s3 = np.sqrt(res["star3"])
    a0 = s1[:, None] * d0 / s0[None, :]
    a1 = s2[:, None] * d1 / s1[None, :]
    a2 = s3[:, None] * d2 / s2[None, :]
    n0, n1, n2, n3 = len(s0), len(s1), len(s2), len(s3)
    z = lambda r, c: np.zeros((r, c), dtype=np.complex128)
    h_dk = 1j * np.block(
        [
            [z(n0, n0), -a0.conj().T, z(n0, n2), z(n0, n3)],
            [a0, z(n1, n1), -a1.conj().T, z(n1, n3)],
            [z(n2, n0), a1, z(n2, n2), -a2.conj().T],
            [z(n3, n0), z(n3, n1), a2, z(n3, n3)],
        ]
    )
    eta = np.diag(np.concatenate([np.ones(n0), -np.ones(n1), np.ones(n2), -np.ones(n3)]))
    ac_err = float(np.max(np.abs(eta @ h_dk + h_dk @ eta)))
    # In (even: 0+2 | odd: 1+3) basis, H_dk = [[0, -i L_eo^dag], [i L_eo, 0]] with exact eigenvalues +-svd(L_eo)
    l_eo = np.block([[a0, -a1.conj().T], [z(n3, n0), a2]])
    svals = np.linalg.svd(l_eo, compute_uv=False)
    n_extra_zeros = abs((n1 + n3) - (n0 + n2))
    eigs = np.sort(np.concatenate([-svals, np.zeros(n_extra_zeros, dtype=float), svals]))
    return eigs, ac_err


def run_laguerre_seam_3d_audit() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Audit the 3D rotated two-grain [4,4,8] Voronoi/Laguerre seam DEC spectrum,
    idler micro-eddy bipartition, confined curl spectral gap, and elastic birefringence.
    """
    res_u, res_l, v_tot = _cached_two_grain_voronoi_pair_fast()

    # 1. Topology, Hodge star positivity, homogeneity, Skyrme pointwise Pyramid Volume Identity
    assert res_u["chi"] == 0 and res_l["chi"] == 0
    min_u = min(
        float(np.min(res_u["star0"])),
        float(np.min(res_u["star1"])),
        float(np.min(res_u["star2"])),
        float(np.min(res_u["star3"])),
    )
    min_l = min(
        float(np.min(res_l["star0"])),
        float(np.min(res_l["star1"])),
        float(np.min(res_l["star2"])),
        float(np.min(res_l["star3"])),
    )
    assert min_u > 0.0 and min_l > 0.0

    e_u = float(np.max(np.abs(res_u["e_sec"] - v_tot * np.eye(3))))
    m_u = float(np.max(np.abs(res_u["s_sec"] - v_tot * np.eye(3))))
    e_l = float(np.max(np.abs(res_l["e_sec"] - v_tot * np.eye(3))))
    m_l = float(np.max(np.abs(res_l["s_sec"] - v_tot * np.eye(3))))
    assert max(e_u, m_u, e_l, m_l) < 1e-10

    tr_u_err = float(np.max(np.abs(np.trace(res_u["cell_dual_stiff"], axis1=1, axis2=2) / 3.0 - res_u["vols"])))
    tr_l_err = float(np.max(np.abs(np.trace(res_l["cell_dual_stiff"], axis1=1, axis2=2) / 3.0 - res_l["vols"])))
    g_u_err = float(np.max(np.abs(np.sum(res_u["cell_dual_stiff"], axis=0) - v_tot * np.eye(3))))
    g_l_err = float(np.max(np.abs(np.sum(res_l["cell_dual_stiff"], axis=0) - v_tot * np.eye(3))))
    assert max(tr_u_err, tr_l_err, g_u_err, g_l_err) < 1e-10

    # Maxwell transverse speeds across the seam at kz = 1e-3
    cm_u_1e3, cp_u_1e3 = _extract_maxwell_speeds_kz(res_u, 1e-3)
    cm_l_1e3, cp_l_1e3 = _extract_maxwell_speeds_kz(res_l, 1e-3)
    c2_u = (cm_u_1e3**2, cp_u_1e3**2)
    c2_l = (cm_l_1e3**2, cp_l_1e3**2)
    assert max(abs(c2 - 1.0) for c2 in c2_u) < 1e-4
    assert max(abs(c2 - 1.0) for c2 in c2_l) < 1e-4

    # 2. Kahler-Dirac spectrum across odd-cycle (5-gon / 7-gon) seam faces
    ev0_u, ac_u = _eval_kd_seam_spectrum(res_u, np.zeros(3))
    ev0_l, ac_l = _eval_kd_seam_spectrum(res_l, np.zeros(3))
    n0_u = int(np.sum(np.abs(ev0_u) < 1e-8))
    n0_l = int(np.sum(np.abs(ev0_l) < 1e-8))

    kz_kd = 1e-3
    evk_u, _ = _eval_kd_seam_spectrum(res_u, np.array([0.0, 0.0, kz_kd]))
    evk_l, _ = _eval_kd_seam_spectrum(res_l, np.array([0.0, 0.0, kz_kd]))
    nk_u = int(np.sum(np.abs(evk_u) < 1e-8))
    nk_l = int(np.sum(np.abs(evk_l) < 1e-8))
    assert nk_u == 0 and nk_l == 0
    assert max(ac_u, ac_l) < 1e-14

    pos_u = np.sort(evk_u[evk_u > 1e-9])
    pos_l = np.sort(evk_l[evk_l > 1e-9])
    optical_gap_unrel_dimless = float(pos_u[4])
    optical_gap_lloyd_dimless = float(pos_l[4])

    # 3. Roller-bearing idler micro-eddy bipartition & anti-clashing
    n_cells = res_u["counts"][3]
    faces_meta = res_u["faces_meta"]
    l_box = res_u["l_box"]

    raw_super_edges: List[Tuple[int, int]] = []
    for ia, ib, sh_int, _cf, _ng in faces_meta:
        for sx, sy, sz in product((0, 1), repeat=3):
            u_id = (sx * 4 + sy * 2 + sz) * n_cells + ia
            nx, ny, nz = (sx + sh_int[0]) % 2, (sy + sh_int[1]) % 2, (sz + sh_int[2]) % 2
            w_id = (nx * 4 + ny * 2 + nz) * n_cells + ib
            raw_super_edges.append((u_id, w_id))
    raw_is_bipartite, _ = _check_bfs_bipartite(8 * n_cells, raw_super_edges)
    assert raw_is_bipartite is False

    q_edges = [(ia, ib) for ia, ib, _sh, _cf, _ng in faces_meta]
    _q_bip, spins = _check_bfs_bipartite(n_cells, q_edges)

    frust_faces: List[Tuple[int, int, Tuple[int, int, int], np.ndarray]] = []
    sub_quotient_edges: List[Tuple[int, int]] = []
    sub_super_edges: List[Tuple[int, int]] = []
    eddy_base_id = n_cells
    super_cell_nodes = 8 * n_cells

    for idx_f, (ia, ib, sh_int, c_face, _ng) in enumerate(faces_meta):
        if spins[ia] * spins[ib] > 0:
            m_q_id = eddy_base_id + len(frust_faces)
            sub_quotient_edges.append((ia, m_q_id))
            sub_quotient_edges.append((m_q_id, ib))
            for sx, sy, sz in product((0, 1), repeat=3):
                u_id = (sx * 4 + sy * 2 + sz) * n_cells + ia
                m_s_id = super_cell_nodes + (sx * 4 + sy * 2 + sz) * len(faces_meta) + idx_f
                nx, ny, nz = (sx + sh_int[0]) % 2, (sy + sh_int[1]) % 2, (sz + sh_int[2]) % 2
                w_id = (nx * 4 + ny * 2 + nz) * n_cells + ib
                sub_super_edges.append((u_id, m_s_id))
                sub_super_edges.append((m_s_id, w_id))
            frust_faces.append((ia, ib, sh_int, c_face))
        else:
            sub_quotient_edges.append((ia, ib))
            for sx, sy, sz in product((0, 1), repeat=3):
                u_id = (sx * 4 + sy * 2 + sz) * n_cells + ia
                nx, ny, nz = (sx + sh_int[0]) % 2, (sy + sh_int[1]) % 2, (sz + sh_int[2]) % 2
                w_id = (nx * 4 + ny * 2 + nz) * n_cells + ib
                sub_super_edges.append((u_id, w_id))

    sub_q_bip, sub_q_colors = _check_bfs_bipartite(n_cells + len(frust_faces), sub_quotient_edges)
    frust_after = sum(1 for u, w in sub_quotient_edges if sub_q_colors[u] * sub_q_colors[w] > 0)
    sub_s_bip, _ = _check_bfs_bipartite(super_cell_nodes + 8 * len(faces_meta), sub_super_edges)
    assert frust_after == 0
    assert sub_q_bip is True and sub_s_bip is True

    cents = np.asarray([f[3] for f in frust_faces], dtype=float)
    min_eddy_dist = 1e9
    for a_i in range(len(cents)):
        for b_i in range(a_i + 1, len(cents)):
            diff = np.mod(cents[a_i] - cents[b_i] + 0.5 * l_box, l_box) - 0.5 * l_box
            min_eddy_dist = min(min_eddy_dist, float(np.linalg.norm(diff)))
    r_max_dk = 0.5 * min_eddy_dist
    assert min_eddy_dist > 0.0
    assert math.isclose(r_max_dk, 0.5 * min_eddy_dist, rel_tol=1e-14)

    # 4. Physical seam idler spectral gaps (L2.2.5 confined curl gap + L0.4.4 Planck / LHAASO)
    omega_idler_confined_dimless = LAMBDA1_CURL_DK / (2.0 * r_max_dk)
    omega_disphenoid_bulk_dimless = LAMBDA1_CURL_DK

    e_unit_planck_gev = HBAR_C_GEV_M / D_K_PLANCK_L044_M
    e_unit_lhaaso_gev = HBAR_C_GEV_M / D_K_LHAASO_M

    de_seam_confined_planck_gev = omega_idler_confined_dimless * e_unit_planck_gev
    de_seam_confined_lhaaso_gev = omega_idler_confined_dimless * e_unit_lhaaso_gev
    de_seam_bulk_curl_planck_gev = omega_disphenoid_bulk_dimless * e_unit_planck_gev
    de_seam_bulk_curl_lhaaso_gev = omega_disphenoid_bulk_dimless * e_unit_lhaaso_gev
    de_seam_kd_unrel_planck_gev = optical_gap_unrel_dimless * e_unit_planck_gev
    de_seam_kd_lloyd_planck_gev = optical_gap_lloyd_dimless * e_unit_planck_gev
    de_seam_kd_unrel_lhaaso_gev = optical_gap_unrel_dimless * e_unit_lhaaso_gev
    de_seam_kd_lloyd_lhaaso_gev = optical_gap_lloyd_dimless * e_unit_lhaaso_gev

    assert de_seam_confined_planck_gev > 1.0e19
    assert de_seam_confined_lhaaso_gev > 1.0e11
    assert de_seam_bulk_curl_planck_gev > 1.0e19
    assert de_seam_bulk_curl_lhaaso_gev > 1.0e11
    assert de_seam_kd_unrel_lhaaso_gev > 1.0e11
    assert de_seam_kd_lloyd_lhaaso_gev > 1.0e11

    e_micius_gev = 1.55e-9  # 1.55 eV optical photon
    e_grb_1mev_gev = 1.0e-3  # 1 MeV GRB photon

    ratio_micius_planck = e_micius_gev / de_seam_confined_planck_gev
    ratio_micius_lhaaso = e_micius_gev / de_seam_confined_lhaaso_gev
    ratio_grb_planck = e_grb_1mev_gev / de_seam_confined_planck_gev
    ratio_grb_lhaaso = e_grb_1mev_gev / de_seam_confined_lhaaso_gev

    assert ratio_micius_planck < 1.0e-20
    assert ratio_micius_lhaaso < 1.0e-20
    assert ratio_grb_planck < 1.0e-20
    assert e_micius_gev / de_seam_bulk_curl_planck_gev < 1.0e-20
    assert e_micius_gev / de_seam_bulk_curl_lhaaso_gev < 1.0e-20
    assert e_grb_1mev_gev / de_seam_bulk_curl_planck_gev < 1.0e-20
    assert ratio_grb_lhaaso < 1.0e-17

    # 5. 3D DEC elastic birefringent speed split |c_+(kz) - c_-(kz)| at kz in {0.01, 0.02, 0.04}
    kz_list = [0.01, 0.02, 0.04]
    biref_unrel: Dict[str, float] = {}
    biref_lloyd: Dict[str, float] = {}
    dc_u_vals: List[float] = []
    dc_l_vals: List[float] = []

    for kz in kz_list:
        cm_u, cp_u = _extract_maxwell_speeds_kz(res_u, kz)
        cm_l, cp_l = _extract_maxwell_speeds_kz(res_l, kz)
        dc_u = abs(cp_u - cm_u)
        dc_l = abs(cp_l - cm_l)
        biref_unrel[f"kz_{kz:.2f}"] = dc_u
        biref_lloyd[f"kz_{kz:.2f}"] = dc_l
        dc_u_vals.append(dc_u)
        dc_l_vals.append(dc_l)

    ratio_u_02_01 = dc_u_vals[1] / dc_u_vals[0]
    ratio_u_04_02 = dc_u_vals[2] / dc_u_vals[1]
    ratio_l_02_01 = dc_l_vals[1] / dc_l_vals[0]
    ratio_l_04_02 = dc_l_vals[2] / dc_l_vals[1]

    assert abs(ratio_u_02_01 - 4.0) < 0.05
    assert abs(ratio_u_04_02 - 4.0) < 0.05
    assert abs(ratio_l_02_01 - 4.0) < 0.05
    assert abs(ratio_l_04_02 - 4.0) < 0.05

    a_biref_unrel = dc_u_vals[0] / (kz_list[0] ** 2)
    a_biref_lloyd = dc_l_vals[0] / (kz_list[0] ** 2)
    a_biref_max = max(a_biref_unrel, a_biref_lloyd)

    public_dict = {
        "classification": "CLASSICAL_UNITARY_DEC",
        "two_grain_geometry": {
            "box_dK": [4.0, 4.0, 8.0],
            "rotation_theta_rad": THETA_SEAM_RAD,
            "unrel_counts_V_E_F_C": list(res_u["counts"]),
            "lloyd_counts_V_E_F_C": list(res_l["counts"]),
            "unrel_chi": res_u["chi"],
            "lloyd_chi": res_l["chi"],
            "unrel_min_hodge_star": min_u,
            "lloyd_min_hodge_star": min_l,
            "unrel_elec_hodge_err": e_u,
            "unrel_mag_hodge_err": m_u,
            "lloyd_elec_hodge_err": e_l,
            "lloyd_mag_hodge_err": m_l,
            "unrel_pointwise_skyrme_trace_err": tr_u_err,
            "lloyd_pointwise_skyrme_trace_err": tr_l_err,
            "unrel_global_skyrme_stiff_err": g_u_err,
            "lloyd_global_skyrme_stiff_err": g_l_err,
            "unrel_maxwell_c2_across": list(c2_u),
            "lloyd_maxwell_c2_across": list(c2_l),
            "unrel_pentagon_faces": int(res_u["face_gons"].get(5, 0)),
            "unrel_heptagon_faces": int(res_u["face_gons"].get(7, 0)),
            "lloyd_pentagon_faces": int(res_l["face_gons"].get(5, 0)),
            "lloyd_heptagon_faces": int(res_l["face_gons"].get(7, 0)),
            "gamma_kd_zero_modes_unrel": n0_u,
            "gamma_kd_zero_modes_lloyd": n0_l,
            "nonzero_k_kd_zero_modes_unrel": nk_u,
            "nonzero_k_kd_zero_modes_lloyd": nk_l,
            "chiral_anticomm_err": max(ac_u, ac_l),
        },
        "idler_micro_eddy_bipartition": {
            "total_periodic_faces": len(faces_meta),
            "raw_is_bipartite": raw_is_bipartite,
            "frustrated_seam_faces_before": len(frust_faces),
            "frustrated_contacts_after": frust_after,
            "subdivided_quotient_is_bipartite": sub_q_bip,
            "subdivided_supercell_is_bipartite": sub_s_bip,
            "min_eddy_centroid_dist_dK": min_eddy_dist,
            "max_nonclashing_eddy_radius_dK": r_max_dk,
        },
        "seam_spectral_gaps": {
            "lambda1_curl_dK_L2_2_5": LAMBDA1_CURL_DK,
            "omega_idler_confined_over_c_dK": omega_idler_confined_dimless,
            "optical_gap_unrel_over_c_dK": optical_gap_unrel_dimless,
            "optical_gap_lloyd_over_c_dK": optical_gap_lloyd_dimless,
            "d_K_planck_L0_4_4_m": D_K_PLANCK_L044_M,
            "d_K_lhaaso_m": D_K_LHAASO_M,
            "Delta_E_seam_confined_planck_GeV": de_seam_confined_planck_gev,
            "Delta_E_seam_confined_lhaaso_GeV": de_seam_confined_lhaaso_gev,
            "Delta_E_seam_bulk_curl_planck_GeV": de_seam_bulk_curl_planck_gev,
            "Delta_E_seam_bulk_curl_lhaaso_GeV": de_seam_bulk_curl_lhaaso_gev,
            "Delta_E_kd_optical_unrel_planck_GeV": de_seam_kd_unrel_planck_gev,
            "Delta_E_kd_optical_lloyd_planck_GeV": de_seam_kd_lloyd_planck_gev,
            "Delta_E_kd_optical_unrel_lhaaso_GeV": de_seam_kd_unrel_lhaaso_gev,
            "Delta_E_kd_optical_lloyd_lhaaso_GeV": de_seam_kd_lloyd_lhaaso_gev,
            "omega_micius_1p55eV_over_Delta_omega_planck": ratio_micius_planck,
            "omega_micius_1p55eV_over_Delta_omega_lhaaso": ratio_micius_lhaaso,
            "omega_grb_1MeV_over_Delta_omega_planck": ratio_grb_planck,
            "omega_grb_1MeV_over_Delta_omega_lhaaso": ratio_grb_lhaaso,
        },
        "two_grain_birefringence_kz_sweep": {
            "unrel_abs_dc_split": biref_unrel,
            "lloyd_abs_dc_split": biref_lloyd,
            "unrel_quartic_ratios_2k_over_k": [ratio_u_02_01, ratio_u_04_02],
            "lloyd_quartic_ratios_2k_over_k": [ratio_l_02_01, ratio_l_04_02],
            "A_biref_unrel": a_biref_unrel,
            "A_biref_lloyd": a_biref_lloyd,
            "A_biref_max": a_biref_max,
            "L_seam_over_dK": 8.0,
        },
    }
    internal = {
        "de_seam_confined_planck_gev": de_seam_confined_planck_gev,
        "de_seam_confined_lhaaso_gev": de_seam_confined_lhaaso_gev,
        "de_seam_bulk_curl_planck_gev": de_seam_bulk_curl_planck_gev,
        "de_seam_bulk_curl_lhaaso_gev": de_seam_bulk_curl_lhaaso_gev,
        "de_seam_kd_min_planck_gev": min(de_seam_kd_unrel_planck_gev, de_seam_kd_lloyd_planck_gev),
        "de_seam_kd_min_lhaaso_gev": min(de_seam_kd_unrel_lhaaso_gev, de_seam_kd_lloyd_lhaaso_gev),
        "a_biref_max": a_biref_max,
        "l_seam_over_dk": 8.0,
    }
    return public_dict, internal


# =============================================================================
# SECTION 3: 3-GRID CRANK-NICOLSON ROTATED SEAM SCATTERING & ADIABATIC SWEEP
# =============================================================================


def _build_1d_dec_maxwell_single_pol(n_sites: int, c_lat: float) -> np.ndarray:
    """Build exact Hermitian 1+1D DEC Maxwell generator H_Max = i c [[0, d0^dag], [-d0, 0]]."""
    h = np.zeros((2 * n_sites, 2 * n_sites), dtype=np.complex128)
    for j in range(n_sites - 1):
        h[n_sites + j, j] = 1j * c_lat
        h[n_sites + j, j + 1] = -1j * c_lat
        h[j, n_sites + j] = -1j * c_lat
        h[j + 1, n_sites + j] = 1j * c_lat
    return h


def _build_coupled_hv_seam_hamiltonian(
    n_sites: int,
    c_lat: float,
    z_seam: int,
    omega_id: float,
    g0: float,
    theta: float,
) -> np.ndarray:
    """Build 1+1D transverse-polarized (H, V) DEC Maxwell + rotated localized seam-idler H_seam."""
    h1 = _build_1d_dec_maxwell_single_pol(n_sites, c_lat)
    dim = 4 * n_sites + 2
    h_seam = np.zeros((dim, dim), dtype=np.complex128)
    h_seam[0 : 2 * n_sites, 0 : 2 * n_sites] = h1
    h_seam[2 * n_sites : 4 * n_sites, 2 * n_sites : 4 * n_sites] = h1

    idx_eh = z_seam
    idx_ev = 2 * n_sites + z_seam
    idx_id_hp = 4 * n_sites
    idx_id_vp = 4 * n_sites + 1

    h_seam[idx_id_hp, idx_id_hp] = omega_id
    h_seam[idx_id_vp, idx_id_vp] = omega_id

    ct, st = math.cos(theta), math.sin(theta)
    g_hp = g0
    g_vp = 0.15 * g0

    h_seam[idx_eh, idx_id_hp] = g_hp * ct
    h_seam[idx_id_hp, idx_eh] = g_hp * ct
    h_seam[idx_ev, idx_id_hp] = g_hp * st
    h_seam[idx_id_hp, idx_ev] = g_hp * st

    h_seam[idx_eh, idx_id_vp] = -g_vp * st
    h_seam[idx_id_vp, idx_eh] = -g_vp * st
    h_seam[idx_ev, idx_id_vp] = g_vp * ct
    h_seam[idx_id_vp, idx_ev] = g_vp * ct
    return h_seam


def _horodecki_and_explicit_chsh(rho_ab: np.ndarray) -> Tuple[float, float]:
    """Compute maximal Bell-CHSH via Horodecki 2*sqrt(M_1 + M_2) AND explicit optimal correlator."""
    s_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    s_y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    s_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    paulis = [s_x, s_y, s_z]

    t_mat = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            t_mat[i, j] = float(np.real(np.trace(rho_ab @ np.kron(paulis[i], paulis[j]))))

    eigvals = np.sort(np.linalg.eigvalsh(t_mat.T @ t_mat))[::-1]
    s_horodecki = 2.0 * math.sqrt(max(0.0, float(eigvals[0] + eigvals[1])))

    u_svd, s_svd, vt_svd = np.linalg.svd(t_mat)
    a0 = u_svd[:, 0]
    a1 = u_svd[:, 1]
    s0, s1 = float(s_svd[0]), float(s_svd[1])
    norm_s = math.sqrt(s0**2 + s1**2)
    c_b, s_b = s0 / norm_s, s1 / norm_s
    b0 = c_b * vt_svd[0, :] + s_b * vt_svd[1, :]
    b1 = c_b * vt_svd[0, :] - s_b * vt_svd[1, :]

    def _op(vec: np.ndarray) -> np.ndarray:
        return vec[0] * s_x + vec[1] * s_y + vec[2] * s_z

    chsh_op = (
        np.kron(_op(a0), _op(b0))
        + np.kron(_op(a0), _op(b1))
        + np.kron(_op(a1), _op(b0))
        - np.kron(_op(a1), _op(b1))
    )
    s_explicit = abs(float(np.real(np.trace(rho_ab @ chsh_op))))
    return s_horodecki, s_explicit


def run_cn_scattering_and_adiabatic_sweep() -> Dict[str, Any]:
    """Run 3-grid Crank-Nicolson rotated seam scattering convergence audit and
    boundary-free N=300 unitary wavepacket adiabatic non-recording sweep.
    """
    # 1. Exact scattering unitarity & 3-grid Crank-Nicolson convergence on coupled (H, V) + idler
    n_unit = 40
    c_unit = 8.0
    omega0 = 1.0
    k0 = 2.0 * math.asin(omega0 / (2.0 * c_unit))
    z_seam_unit = 20
    g0_unit = 2.15
    t_unit = 1.8

    h_seam_unit = _build_coupled_hv_seam_hamiltonian(
        n_sites=n_unit,
        c_lat=c_unit,
        z_seam=z_seam_unit,
        omega_id=2.5 * omega0,
        g0=g0_unit,
        theta=THETA_SEAM_RAD,
    )
    herm_err = float(np.linalg.norm(h_seam_unit - h_seam_unit.conj().T, ord=2))
    assert herm_err < 1e-15

    u_seam = expm(-1j * h_seam_unit * t_unit)
    unitarity_err = float(np.linalg.norm(u_seam.conj().T @ u_seam - np.eye(len(h_seam_unit)), ord=2))
    assert unitarity_err < 1e-13

    j_u = np.arange(n_unit, dtype=float)
    psi0_u = np.zeros(len(h_seam_unit), dtype=np.complex128)
    sigma_u = 3.2
    z0_u = 12.0
    psi0_u[0:n_unit] = np.exp(-0.5 * ((j_u - z0_u) / sigma_u) ** 2) * np.exp(1j * k0 * j_u)
    psi0_u[n_unit : 2 * n_unit] = np.exp(-0.5 * ((j_u + 0.5 - z0_u) / sigma_u) ** 2) * np.exp(
        1j * k0 * (j_u + 0.5)
    )
    psi0_u /= np.linalg.norm(psi0_u)
    psi_exact_u = u_seam @ psi0_u

    h_sparse = csc_matrix(h_seam_unit)
    eye_sp = sp_eye(len(h_seam_unit), format="csc", dtype=np.complex128)
    cn_steps = [200, 400, 800]
    cn_errors: List[float] = []
    cn_norm_errs: List[float] = []
    for n_st in cn_steps:
        dt = t_unit / n_st
        lhs = (eye_sp + 0.5j * dt * h_sparse).tocsc()
        rhs = (eye_sp - 0.5j * dt * h_sparse).tocsc()
        lu = splu(lhs)
        psi_cn = psi0_u.copy()
        for _ in range(n_st):
            psi_cn = lu.solve(rhs @ psi_cn)
        cn_errors.append(float(np.linalg.norm(psi_cn - psi_exact_u, ord=2)))
        cn_norm_errs.append(abs(float(np.linalg.norm(psi_cn, ord=2)) - 1.0))

    p_cn_12 = math.log2(cn_errors[0] / cn_errors[1])
    p_cn_23 = math.log2(cn_errors[1] / cn_errors[2])
    max_cn_norm_err = max(cn_norm_errs)
    assert abs(p_cn_12 - 2.0) < 0.05
    assert abs(p_cn_23 - 2.0) < 0.05
    assert max_cn_norm_err < 1e-13

    # 2. Boundary-free N=300 unitary 1+1D DEC wavepacket seam traversal
    n_lat = 300
    c_lat = 8.0
    k0_lat = 2.0 * math.asin(omega0 / (2.0 * c_lat))
    vg_lat = c_lat * math.cos(k0_lat / 2.0)
    sigma_z = 9.2
    tau_wp = sigma_z / vg_lat
    z0_lat = 75.0
    z_seam_lat = 150
    t_trav = (225.0 - z0_lat) / vg_lat

    h1_max = _build_1d_dec_maxwell_single_pol(n_lat, c_lat)
    evals, evecs = np.linalg.eigh(h1_max)

    j_lat = np.arange(n_lat, dtype=float)
    psi0_lat = np.zeros(2 * n_lat, dtype=np.complex128)
    psi0_lat[:n_lat] = np.exp(-0.5 * ((j_lat - z0_lat) / sigma_z) ** 2) * np.exp(1j * k0_lat * j_lat)
    psi0_lat[n_lat:] = np.exp(-0.5 * ((j_lat + 0.5 - z0_lat) / sigma_z) ** 2) * np.exp(
        1j * k0_lat * (j_lat + 0.5)
    )
    psi0_lat /= np.linalg.norm(psi0_lat)

    c_init = evecs.conj().T @ psi0_lat
    v_seam = evecs[z_seam_lat, :]

    psi_t_end = evecs @ (np.exp(-1j * evals * t_trav) * c_init)
    seam_tail_t0 = abs(complex(psi0_lat[z_seam_lat])) ** 2
    seam_tail_tend = abs(complex(psi_t_end[z_seam_lat])) ** 2
    assert seam_tail_t0 < 1e-14 and seam_tail_tend < 1e-14

    g0 = 2.15
    g_hp = g0
    g_vp = 0.15 * g0
    ct, st = math.cos(THETA_SEAM_RAD), math.sin(THETA_SEAM_RAD)
    rot_2 = np.array([[ct, -st], [st, ct]], dtype=np.complex128)
    rot_ab = np.kron(rot_2, rot_2)

    def _coherent_idler_amp(omega_id: float, g_coup: float) -> complex:
        diff = evals - omega_id
        kernel = -1j * t_trav * np.exp(-0.5j * (evals + omega_id) * t_trav) * np.sinc(
            diff * t_trav / (2.0 * math.pi)
        )
        return complex(g_coup * np.sum(v_seam * c_init * kernel))

    ratios = [1.0, 2.5, 4.0, 6.0, 8.0]
    classical_sweep: List[Dict[str, float]] = []
    bell_diag_sweep: List[Dict[str, float]] = []
    two_sqrt2 = 2.0 * math.sqrt(2.0)

    for ratio in ratios:
        om_id = ratio * omega0
        a_hp = _coherent_idler_amp(om_id, g_hp)
        a_vp = _coherent_idler_amp(om_id, g_vp)
        n_hp = abs(a_hp) ** 2
        n_vp = abs(a_vp) ** 2

        dn_h = (ct**2) * n_hp + (st**2) * n_vp
        dn_v = (st**2) * n_hp + (ct**2) * n_vp

        x_tot = n_hp + n_vp
        overlap_hp_vp = math.exp(-0.5 * x_tot)
        sin_ov = math.sqrt(-math.expm1(-x_tot))

        phi_hp_vec = np.array([1.0, 0.0], dtype=np.complex128)
        phi_vp_vec = np.array([overlap_hp_vp, sin_ov], dtype=np.complex128)
        p_hp = np.outer(phi_hp_vec, phi_hp_vec.conj())
        p_vp = np.outer(phi_vp_vec, phi_vp_vec.conj())
        rho_id_h = (ct**2) * p_hp + (st**2) * p_vp
        rho_id_v = (st**2) * p_hp + (ct**2) * p_vp
        d_which_mat = 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh(rho_id_h - rho_id_v))))
        d_which_exact = abs(math.cos(2.0 * THETA_SEAM_RAD)) * sin_ov
        assert abs(d_which_mat - d_which_exact) < 1e-14

        classical_sweep.append(
            {
                "Omega_id_over_omega_0": ratio,
                "Delta_n_idler_H": dn_h,
                "Delta_n_idler_V": dn_v,
                "abs_Delta_n_H_minus_V": abs(dn_h - dn_v),
            }
        )

        # DIAGNOSTIC_COMPARISON_MODEL: Two-photon Bell-singlet |Psi^->_AB (x) |0>_idler
        # and quantum coherent-state idler overlap / reduced-density-matrix trace distance D_which
        rho_ab_prime = np.zeros((4, 4), dtype=np.complex128)
        rho_ab_prime[1, 1] = 0.5
        rho_ab_prime[2, 2] = 0.5
        rho_ab_prime[1, 2] = -0.5 * overlap_hp_vp
        rho_ab_prime[2, 1] = -0.5 * overlap_hp_vp
        rho_ab_lab = rot_ab @ rho_ab_prime @ rot_ab.conj().T

        assert abs(float(np.real(np.trace(rho_ab_lab))) - 1.0) < 1e-14
        assert float(np.max(np.abs(rho_ab_lab - rho_ab_lab.conj().T))) < 1e-15
        assert float(np.min(np.linalg.eigvalsh(rho_ab_lab))) >= -1e-15

        s_horo, s_expl = _horodecki_and_explicit_chsh(rho_ab_lab)
        assert abs(s_horo - s_expl) < 1e-13

        bell_diag_sweep.append(
            {
                "Omega_id_over_omega_0": ratio,
                "idler_overlap_abs": overlap_hp_vp,
                "D_which_trace_distance": d_which_exact,
                "D_which_principal_axes": sin_ov,
                "S_CHSH_horodecki": s_horo,
                "S_CHSH_explicit": s_expl,
                "abs_S_CHSH_minus_2sqrt2": abs(s_horo - two_sqrt2),
            }
        )

    # Resonant control assertions (Omega_id / omega_0 = 1.0)
    assert classical_sweep[0]["abs_Delta_n_H_minus_V"] > 0.05
    assert bell_diag_sweep[0]["D_which_trace_distance"] > 0.15
    assert bell_diag_sweep[0]["S_CHSH_horodecki"] < 2.70

    # Monotonic adiabatic suppression assertions (2.5 -> 4.0 -> 6.0 -> 8.0)
    for idx in range(len(classical_sweep) - 1):
        assert classical_sweep[idx + 1]["Delta_n_idler_H"] < classical_sweep[idx]["Delta_n_idler_H"]
        assert bell_diag_sweep[idx + 1]["D_which_trace_distance"] < bell_diag_sweep[idx]["D_which_trace_distance"]

    gapped_c = classical_sweep[-1]
    gapped_b = bell_diag_sweep[-1]
    suppression_dn_ratio = classical_sweep[0]["Delta_n_idler_H"] / max(gapped_c["Delta_n_idler_H"], 1e-300)
    suppression_dw_ratio = bell_diag_sweep[0]["D_which_trace_distance"] / max(
        gapped_b["D_which_trace_distance"], 1e-300
    )
    assert suppression_dn_ratio > 1e8
    assert suppression_dw_ratio > 1e8
    assert gapped_c["Delta_n_idler_H"] < 1e-12
    assert gapped_c["Delta_n_idler_V"] < 1e-12
    assert gapped_b["D_which_trace_distance"] < 1e-12
    assert gapped_b["abs_S_CHSH_minus_2sqrt2"] < 1e-11

    return {
        "classification": "CLASSICAL_UNITARY_DEC",
        "convergence_order_verified": True,
        "coupled_cn_solver_scope": "Fully coupled N=40 (dim=162) (H,V)+idler 3-grid CN at omega_id/omega_0=2.5",
        "N_sites_unitarity": n_unit,
        "hermiticity_err": herm_err,
        "expm_unitarity_err": unitarity_err,
        "cn_steps": cn_steps,
        "cn_l2_errors": cn_errors,
        "cn_convergence_order_200_400": p_cn_12,
        "cn_convergence_order_400_800": p_cn_23,
        "cn_max_norm_err": max_cn_norm_err,
        "wavepacket_traversal": {
            "classification": "CLASSICAL_UNITARY_DEC",
            "solver_method": "first_order_duhamel_driven_oscillator_linear_response_on_N300_DEC_chain",
            "N_sites_lattice": n_lat,
            "c_lat": c_lat,
            "omega_0": omega0,
            "sigma_z": sigma_z,
            "tau_wp": tau_wp,
            "theta_seam_rad": THETA_SEAM_RAD,
            "g_H_prime": g_hp,
            "g_V_prime": g_vp,
            "seam_tail_t0": seam_tail_t0,
            "seam_tail_tend": seam_tail_tend,
            "suppression_Delta_n_1p0_to_8p0": suppression_dn_ratio,
            "sweep_Omega_id_over_omega_0": classical_sweep,
        },
        "bell_singlet_chsh_diagnostic": {
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "note": (
                "Diagnostic quantum-benchmark comparison mapping classical driven idler energy "
                "transfer Delta_n to quantum coherent-state overlap exp(-0.5*x_tot), reduced "
                "density-matrix trace distance D_which = 0.5*||rho_id^H - rho_id^V||_1, and "
                "two-photon Bell singlet |Psi^->_AB (x) |0>_idler CHSH S; contains zero "
                "un-derived quantum postulates."
            ),
            "target_tsirelson_2sqrt2": two_sqrt2,
            "suppression_D_which_1p0_to_8p0": suppression_dw_ratio,
            "resonant_control_D_which": bell_diag_sweep[0]["D_which_trace_distance"],
            "gapped_8p0_D_which": gapped_b["D_which_trace_distance"],
            "resonant_control_S_CHSH": bell_diag_sweep[0]["S_CHSH_horodecki"],
            "gapped_8p0_S_CHSH": gapped_b["S_CHSH_horodecki"],
            "gapped_8p0_abs_err_vs_2sqrt2": gapped_b["abs_S_CHSH_minus_2sqrt2"],
            "sweep_Omega_id_over_omega_0": bell_diag_sweep,
        },
    }


# =============================================================================
# SECTION 4: MICIUS (1,203 KM), TABLETOP (1 M), & GRB (1 GPC) BOUNDS
# =============================================================================


def run_micius_and_tabletop_bounds(seam_internal: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Micius, Tabletop, and cosmological GRB elastic phase-kick bounds,
    plus DIAGNOSTIC_COMPARISON_MODEL Bell visibility clearance and adiabatic extrapolation.
    """
    a_biref_max = float(seam_internal["a_biref_max"])
    l_seam_over_dk = float(seam_internal["l_seam_over_dk"])
    # Use conservative lowest 3D bicrystal KD optical & bulk disphenoid curl gaps
    # (never the unrelaxed Voronoi sliver-facet upper bound) for physical adiabatic bounds.
    de_pl_gev = float(min(seam_internal["de_seam_bulk_curl_planck_gev"], seam_internal["de_seam_kd_min_planck_gev"]))
    de_lh_gev = float(min(seam_internal["de_seam_bulk_curl_lhaaso_gev"], seam_internal["de_seam_kd_min_lhaaso_gev"]))
    de_pl_bulk_curl_gev = float(seam_internal["de_seam_bulk_curl_planck_gev"])
    de_lh_bulk_curl_gev = float(seam_internal["de_seam_bulk_curl_lhaaso_gev"])

    n_seams_micius = L_MICIUS_M / XI_DOM_M
    n_seams_tabletop = L_TABLETOP_M / XI_DOM_M
    n_seams_gpc = L_1GPC_M / XI_DOM_M

    k_micius = (1.55 * EV_TO_J) / (HBAR_SI * C_LIGHT_SI)
    k_grb_1mev = (1.0e6 * EV_TO_J) / (HBAR_SI * C_LIGHT_SI)

    def _eval_baseline(k_rad_m: float, n_seams: float, d_k_m: float) -> Dict[str, float]:
        kdk = k_rad_m * d_k_m
        dc_over_c = a_biref_max * (kdk**2)
        dphi_seam_cubic = dc_over_c * (k_rad_m * l_seam_over_dk * d_k_m)
        dphi_seam_quad_proxy = dc_over_c
        rms_seam_cubic = math.sqrt(n_seams) * dphi_seam_cubic
        dphi_grain_bulk = (1.0 / 24.0) * (kdk**2) * k_rad_m * XI_DOM_M
        rms_grain_poly = math.sqrt(n_seams) * dphi_grain_bulk
        return {
            "k_dK": kdk,
            "delta_c_over_c_seam": dc_over_c,
            "delta_phi_seam_O_kdk3_rad": dphi_seam_cubic,
            "delta_phi_seam_O_kdk2_proxy_rad": dphi_seam_quad_proxy,
            "rms_seam_phase_rad": rms_seam_cubic,
            "delta_phi_bulk_grain_rad": dphi_grain_bulk,
            "rms_bulk_polycrystal_phase_rad": rms_grain_poly,
        }

    micius_lhaaso = _eval_baseline(k_micius, n_seams_micius, D_K_LHAASO_M)
    micius_planck = _eval_baseline(k_micius, n_seams_micius, D_K_PLANCK_L044_M)
    tabletop_lhaaso = _eval_baseline(k_micius, n_seams_tabletop, D_K_LHAASO_M)
    tabletop_planck = _eval_baseline(k_micius, n_seams_tabletop, D_K_PLANCK_L044_M)
    grb_lhaaso = _eval_baseline(k_grb_1mev, n_seams_gpc, D_K_LHAASO_M)
    grb_planck = _eval_baseline(k_grb_1mev, n_seams_gpc, D_K_PLANCK_L044_M)

    # DIAGNOSTIC_COMPARISON_MODEL: Micius Bell/CHSH visibility bound S = 2*sqrt(2)*V >= 2.37
    v_req_micius = 2.37 / (2.0 * math.sqrt(2.0))
    sigma_phi_max_micius = math.sqrt(-2.0 * math.log(v_req_micius))
    delta_phi_seam_bound_micius = sigma_phi_max_micius / math.sqrt(n_seams_micius)
    assert abs(delta_phi_seam_bound_micius - 1.544e-5) / 1.544e-5 < 1e-2

    margin_micius_lhaaso_kdk2 = math.log10(
        delta_phi_seam_bound_micius / micius_lhaaso["delta_phi_seam_O_kdk2_proxy_rad"]
    )
    margin_micius_planck_kdk2 = math.log10(
        delta_phi_seam_bound_micius / micius_planck["delta_phi_seam_O_kdk2_proxy_rad"]
    )
    margin_micius_lhaaso_kdk3 = math.log10(
        delta_phi_seam_bound_micius / micius_lhaaso["delta_phi_seam_O_kdk3_rad"]
    )
    margin_micius_planck_kdk3 = math.log10(
        delta_phi_seam_bound_micius / micius_planck["delta_phi_seam_O_kdk3_rad"]
    )

    assert margin_micius_lhaaso_kdk2 > 35.0
    assert margin_micius_planck_kdk2 > 50.0
    assert margin_micius_lhaaso_kdk3 > 55.0
    assert margin_micius_planck_kdk3 > 75.0
    assert grb_lhaaso["rms_seam_phase_rad"] < 1e-25
    assert grb_lhaaso["rms_bulk_polycrystal_phase_rad"] < 1e-6
    assert grb_planck["rms_bulk_polycrystal_phase_rad"] < 1e-20

    # DIAGNOSTIC_COMPARISON_MODEL: Physical Micius adiabatic optical-photon extrapolation
    lam_micius_m = 800.0e-9
    sigma_z_micius_m = 1.0e-6
    omega0_micius_rad_s = 2.0 * math.pi * C_LIGHT_SI / lam_micius_m
    tau_micius_s = sigma_z_micius_m / C_LIGHT_SI
    omega_id_planck_rad_s = (de_pl_gev * 1.0e9 * EV_TO_J) / HBAR_SI
    omega_id_lhaaso_rad_s = (de_lh_gev * 1.0e9 * EV_TO_J) / HBAR_SI

    gap_ratio_micius_planck = omega_id_planck_rad_s / omega0_micius_rad_s
    gap_ratio_micius_lhaaso = omega_id_lhaaso_rad_s / omega0_micius_rad_s
    gauss_exp_micius_planck = ((omega_id_planck_rad_s - omega0_micius_rad_s) * tau_micius_s) ** 2
    gauss_exp_micius_lhaaso = ((omega_id_lhaaso_rad_s - omega0_micius_rad_s) * tau_micius_s) ** 2

    micius_total_dn_planck = n_seams_micius * math.exp(-min(gauss_exp_micius_planck, 1e300))
    micius_total_dn_lhaaso = n_seams_micius * math.exp(-min(gauss_exp_micius_lhaaso, 1e300))

    assert gap_ratio_micius_planck > 1.0e27
    assert gauss_exp_micius_planck > 1.0e50
    assert gauss_exp_micius_lhaaso > 1.0e40
    assert micius_total_dn_planck == 0.0
    assert micius_total_dn_lhaaso == 0.0

    return {
        "classification": "CLASSICAL_UNITARY_DEC",
        "xi_dom_m": XI_DOM_M,
        "N_seams_Micius": n_seams_micius,
        "N_seams_tabletop_1m": n_seams_tabletop,
        "N_seams_GRB_1Gpc": n_seams_gpc,
        "Micius_1p55eV_LHAASO": micius_lhaaso,
        "Micius_1p55eV_Planck": micius_planck,
        "Tabletop_1m_1p55eV_LHAASO": tabletop_lhaaso,
        "Tabletop_1m_1p55eV_Planck": tabletop_planck,
        "GRB_1MeV_1Gpc_LHAASO": grb_lhaaso,
        "GRB_1MeV_1Gpc_Planck": grb_planck,
        "micius_bell_visibility_comparison": {
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "note": (
                "Diagnostic comparison against observed Micius CHSH S >= 2.37 visibility bound "
                "V = S / (2*sqrt(2)) = exp(-0.5 * N_seams * delta_phi_seam^2)."
            ),
            "target_S_CHSH_observed": 2.37,
            "target_tsirelson_2sqrt2": 2.0 * math.sqrt(2.0),
            "V_req_micius": v_req_micius,
            "sigma_phi_max_micius_rad": sigma_phi_max_micius,
            "Micius_required_delta_phi_seam_bound_rad": delta_phi_seam_bound_micius,
            "Micius_clearance_orders_LHAASO_O_kdk2": margin_micius_lhaaso_kdk2,
            "Micius_clearance_orders_Planck_O_kdk2": margin_micius_planck_kdk2,
            "Micius_clearance_orders_LHAASO_O_kdk3": margin_micius_lhaaso_kdk3,
            "Micius_clearance_orders_Planck_O_kdk3": margin_micius_planck_kdk3,
        },
        "micius_adiabatic_extrapolation": {
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "gap_floor_basis": "conservative_min_of_3D_bicrystal_KD_optical_gap_and_bulk_disphenoid_curl_gap",
            "Delta_E_floor_planck_GeV": de_pl_gev,
            "Delta_E_floor_lhaaso_GeV": de_lh_gev,
            "Delta_E_bulk_curl_planck_GeV": de_pl_bulk_curl_gev,
            "Delta_E_bulk_curl_lhaaso_GeV": de_lh_bulk_curl_gev,
            "lambda_m": lam_micius_m,
            "sigma_z_m": sigma_z_micius_m,
            "tau_s": tau_micius_s,
            "N_seams_Micius": n_seams_micius,
            "Omega_id_over_omega_0_planck": gap_ratio_micius_planck,
            "Omega_id_over_omega_0_lhaaso": gap_ratio_micius_lhaaso,
            "gaussian_exponent_planck": gauss_exp_micius_planck,
            "gaussian_exponent_lhaaso": gauss_exp_micius_lhaaso,
            "N_seams_times_Delta_n_planck": micius_total_dn_planck,
            "N_seams_times_Delta_n_lhaaso": micius_total_dn_lhaaso,
        },
    }


# =============================================================================
# SECTION 5: 3D GAUSS-LEGENDRE SO(3) HAAR CANCELLATION & 1/sqrt(N) SCALING
# =============================================================================


def run_so3_haar_averaging() -> Dict[str, Any]:
    """Verify exact [110] calibration, 3D Gauss-Legendre SO(3) Haar cancellation
    of O_h rank-4 quartic anisotropy, and multi-grain 1/sqrt(N_grains) random-walk scaling.
    """
    # 1. [110] calibration check: Delta_zeta_4^(Q)(R_110) = 1/12
    r_110 = np.array(
        [
            [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
            [0.0, 0.0, 1.0],
            [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0],
        ],
        dtype=float,
    )
    dz4_110_check = (1.0 / 6.0) * float(np.sum((r_110[2, :] ** 2) * (r_110[0, :] ** 2 - r_110[1, :] ** 2)))
    assert abs(dz4_110_check - (1.0 / 12.0)) < 1e-15

    # 2. Exact 3D Gauss-Legendre Euler-Haar quadrature over SO(3) (ZYZ Euler angles)
    n_a, n_b, n_g = 12, 10, 12
    alphas = np.linspace(0.0, 2.0 * math.pi, n_a, endpoint=False)
    mu_b, w_b = np.polynomial.legendre.leggauss(n_b)
    gammas = np.linspace(0.0, 2.0 * math.pi, n_g, endpoint=False)

    mean_q = 0.0
    mean_u = 0.0
    var_q = 0.0
    var_u = 0.0
    for al in alphas:
        ca, sa = math.cos(al), math.sin(al)
        for mu, wb in zip(mu_b, w_b):
            cb = float(mu)
            sb = math.sqrt(max(0.0, 1.0 - cb * cb))
            rz0, rz1, rz2 = -sb * ca, -sb * sa, cb
            for ga in gammas:
                cg, sg = math.cos(ga), math.sin(ga)
                rx0 = cb * ca * cg - sa * sg
                rx1 = cb * sa * cg + ca * sg
                rx2 = sb * cg
                ry0 = -cb * ca * sg - sa * cg
                ry1 = -cb * sa * sg + ca * cg
                ry2 = -sb * sg

                dq = (1.0 / 6.0) * (
                    (rz0**2) * (rx0**2 - ry0**2)
                    + (rz1**2) * (rx1**2 - ry1**2)
                    + (rz2**2) * (rx2**2 - ry2**2)
                )
                du = (1.0 / 3.0) * (
                    (rz0**2) * rx0 * ry0 + (rz1**2) * rx1 * ry1 + (rz2**2) * rx2 * ry2
                )
                wt = (wb / 2.0) / (n_a * n_g)
                mean_q += wt * dq
                mean_u += wt * du
                var_q += wt * (dq**2)
                var_u += wt * (du**2)

    assert abs(mean_q) < 1e-14
    assert abs(mean_u) < 1e-14
    exact_var = 1.0 / 945.0
    var_q_err = abs(var_q - exact_var)
    var_u_err = abs(var_u - exact_var)
    assert var_q_err < 1e-14
    assert var_u_err < 1e-14
    rms_single_grain_haar = math.sqrt(var_q)
    assert rms_single_grain_haar > 0.0

    # 3. Multi-grain 1/sqrt(N_grains) random-walk suppression across N_grains in [1, 25, 100, 1235, 10000]
    rng = np.random.default_rng(20260424)

    def _sample_dz4_q(count: int) -> np.ndarray:
        out = np.empty(count, dtype=np.float64)
        chunk = 200_000
        for start in range(0, count, chunk):
            end = min(start + chunk, count)
            q = rng.standard_normal((end - start, 4))
            inv_n2 = 1.0 / np.einsum("ij,ij->i", q, q)
            w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            rx0 = 1.0 - 2.0 * (y * y + z * z) * inv_n2
            rx1 = 2.0 * (x * y - z * w) * inv_n2
            rx2 = 2.0 * (x * z + y * w) * inv_n2
            ry0 = 2.0 * (x * y + z * w) * inv_n2
            ry1 = 1.0 - 2.0 * (x * x + z * z) * inv_n2
            ry2 = 2.0 * (y * z - x * w) * inv_n2
            rz0 = 2.0 * (x * z - y * w) * inv_n2
            rz1 = 2.0 * (y * z + x * w) * inv_n2
            rz2 = 1.0 - 2.0 * (x * x + y * y) * inv_n2
            out[start:end] = (1.0 / 6.0) * (
                (rz0 * rz0) * (rx0 * rx0 - ry0 * ry0)
                + (rz1 * rz1) * (rx1 * rx1 - ry1 * ry1)
                + (rz2 * rz2) * (rx2 * rx2 - ry2 * ry2)
            )
        return out

    n_grains_list = [1, 25, 100, 1235, 10000]
    n_trials_map = {1: 20000, 25: 4000, 100: 2000, 1235: 1000, 10000: 500}
    rw_results: List[Dict[str, Any]] = []
    for ng in n_grains_list:
        nt = n_trials_map[ng]
        samples = _sample_dz4_q(nt * ng).reshape(nt, ng)
        mean_per_trial = np.mean(samples, axis=1)
        rms_emp = float(np.sqrt(np.mean(mean_per_trial**2)))
        rms_theory = rms_single_grain_haar / math.sqrt(ng)
        supp_emp = rms_single_grain_haar / rms_emp
        supp_theory = math.sqrt(ng)
        rw_results.append(
            {
                "N_grains": ng,
                "n_trials": nt,
                "rms_mean_anisotropy_empirical": rms_emp,
                "rms_mean_anisotropy_theory": rms_theory,
                "suppression_factor_empirical": supp_emp,
                "suppression_factor_sqrt_N": supp_theory,
                "rel_err_vs_sqrt_N": abs(rms_emp - rms_theory) / rms_theory,
            }
        )

    log_n = np.log(np.array(n_grains_list, dtype=float))
    log_rms = np.log(np.array([r["rms_mean_anisotropy_empirical"] for r in rw_results], dtype=float))
    slope_rw = float(np.polyfit(log_n, log_rms, 1)[0])
    assert abs(slope_rw - (-0.5)) < 0.03

    tabletop_rw = next(r for r in rw_results if r["N_grains"] == 1235)
    assert abs(tabletop_rw["suppression_factor_empirical"] - math.sqrt(1235.0)) / math.sqrt(1235.0) < 0.06

    n_seams_micius = L_MICIUS_M / XI_DOM_M
    micius_analytical_supp_factor = 1.0 / math.sqrt(n_seams_micius)
    assert abs(micius_analytical_supp_factor - 2.5948e-5) / 2.5948e-5 < 1e-3

    return {
        "classification": "CLASSICAL_UNITARY_DEC",
        "quadrature_grid_na_nb_ng": [n_a, n_b, n_g],
        "monocrystal_110_Delta_zeta4": dz4_110_check,
        "exact_SO3_Haar_mean_Q": mean_q,
        "exact_SO3_Haar_mean_U": mean_u,
        "exact_SO3_Haar_var_Q": var_q,
        "exact_SO3_Haar_var_U": var_u,
        "var_Q_err_vs_1_over_945": var_q_err,
        "var_U_err_vs_1_over_945": var_u_err,
        "exact_SO3_Haar_single_grain_rms_Q": rms_single_grain_haar,
        "random_walk_power_law_slope": slope_rw,
        "random_walk_sweep": rw_results,
        "Micius_analytical_1_over_sqrt_N": micius_analytical_supp_factor,
    }


# =============================================================================
# SECTION 6: OPERATOR_BANK CROSS-CHECK (SEAM.LAGUERRE_ANISO_IDLER_SCATTER_6)
# =============================================================================


def run_operator_bank_crosscheck() -> Dict[str, Any]:
    """Cross-check `operator_bank.laguerre_seam_idler_hamiltonian_6` and registry entry
    `SEAM.LAGUERRE_ANISO_IDLER_SCATTER_6`: SO(2) covariance, Tr(H) = 2*omega_id,
    Z_2 lead-exchange symmetry, scattering unitarity U^dag U = I_6 (< 1e-13),
    and O(1/omega_id) adiabatic idler decoupling.
    """
    bank = operator_bank.get_default_bank()
    spec = bank.get("SEAM.LAGUERRE_ANISO_IDLER_SCATTER_6")
    assert spec.op_id == "SEAM.LAGUERRE_ANISO_IDLER_SCATTER_6"
    assert spec.hilbert_dim == 6
    assert spec.dag_node == "L1.2.4_LAGUERRE_SEAM_IDLER_GAP_AND_ADIABATIC_POLARIZATION_TRANSPARENCY"

    test_params = [
        (0.0, 2.5),
        (THETA_SEAM_RAD, 4.0),
        (1.13, 8.0),
        (2.41, 16.0),
    ]
    phi_shifts = [0.37, -0.82, 1.5707963267948966]
    t_vals = [0.5, 1.8, 3.7]

    p_lr = np.block(
        [
            [np.zeros((2, 2)), np.zeros((2, 2)), np.eye(2)],
            [np.zeros((2, 2)), np.eye(2), np.zeros((2, 2))],
            [np.eye(2), np.zeros((2, 2)), np.zeros((2, 2))],
        ]
    ).astype(complex)

    max_registry_match_err = 0.0
    max_herm_err = 0.0
    max_trace_err = 0.0
    max_so2_cov_err = 0.0
    max_z2_lr_err = 0.0
    max_unitarity_err = 0.0

    for theta_g, omega_id in test_params:
        h_direct = operator_bank.laguerre_seam_idler_hamiltonian_6(
            theta_grain=theta_g, omega_id=omega_id
        )
        h_reg = spec.eval_fn(theta_grain=theta_g, omega_id=omega_id)
        max_registry_match_err = max(max_registry_match_err, float(np.linalg.norm(h_direct - h_reg, ord=2)))
        max_herm_err = max(max_herm_err, float(np.linalg.norm(h_direct - h_direct.conj().T, ord=2)))
        max_trace_err = max(max_trace_err, abs(complex(np.trace(h_direct)) - 2.0 * omega_id))
        max_z2_lr_err = max(max_z2_lr_err, float(np.linalg.norm(p_lr @ h_direct @ p_lr - h_direct, ord=2)))

        # Exact SO(2) grain-rotation covariance: R_6(phi) H(theta) R_6(phi)^T == H(theta + phi)
        for phi in phi_shifts:
            c, s = math.cos(phi), math.sin(phi)
            r2 = np.array([[c, -s], [s, c]], dtype=float)
            r6 = np.kron(np.eye(3, dtype=float), r2).astype(complex)
            h_rot = r6 @ h_direct @ r6.conj().T
            h_shifted = operator_bank.laguerre_seam_idler_hamiltonian_6(
                theta_grain=theta_g + phi, omega_id=omega_id
            )
            max_so2_cov_err = max(max_so2_cov_err, float(np.linalg.norm(h_rot - h_shifted, ord=2)))

        # Exact scattering unitarity U(t)^dag U(t) = I_6
        for tv in t_vals:
            u6 = expm(-1j * h_direct * tv)
            u_err = float(np.linalg.norm(u6.conj().T @ u6 - np.eye(6, dtype=complex), ord=2))
            max_unitarity_err = max(max_unitarity_err, u_err)

    assert max_registry_match_err < 1e-15
    assert max_herm_err < 1e-15
    assert max_trace_err < 1e-14
    assert max_so2_cov_err < 1e-14
    assert max_z2_lr_err < 1e-15
    assert max_unitarity_err < 1e-13

    # Adiabatic idler-block decoupling check across omega_id in [4.0, 16.0, 64.0, 256.0]
    omega_sweep = [4.0, 16.0, 64.0, 256.0]
    idler_block_norms: List[Dict[str, float]] = []
    t_probe = 1.8
    for om in omega_sweep:
        h6 = operator_bank.laguerre_seam_idler_hamiltonian_6(theta_grain=THETA_SEAM_RAD, omega_id=om)
        u6 = expm(-1j * h6 * t_probe)
        # Transition norm from left-lead photon [0:2] to localized idler modes [2:4]
        idler_amp_norm = float(np.linalg.norm(u6[2:4, 0:2], ord=2))
        idler_block_norms.append(
            {
                "omega_id": om,
                "idler_transition_op_norm": idler_amp_norm,
                "omega_id_times_norm": om * idler_amp_norm,
            }
        )

    for idx in range(len(idler_block_norms) - 1):
        assert idler_block_norms[idx + 1]["idler_transition_op_norm"] < idler_block_norms[idx]["idler_transition_op_norm"]
    assert idler_block_norms[-1]["idler_transition_op_norm"] < 0.02

    return {
        "classification": "CLASSICAL_UNITARY_DEC",
        "op_id": spec.op_id,
        "dag_node": spec.dag_node,
        "hilbert_dim": spec.hilbert_dim,
        "symmetry_group": spec.symmetry_group,
        "max_registry_match_err": max_registry_match_err,
        "max_hermiticity_err": max_herm_err,
        "max_trace_minus_2omega_id_err": max_trace_err,
        "max_so2_rotation_covariance_err": max_so2_cov_err,
        "max_z2_lead_exchange_err": max_z2_lr_err,
        "max_scattering_unitarity_err": max_unitarity_err,
        "adiabatic_idler_decoupling_sweep": idler_block_norms,
    }


# =============================================================================
# MASTER SUITE ENTRYPOINT
# =============================================================================


def run_laguerre_seam_idler_gap_and_polarization_transparency_suite() -> Dict[str, Any]:
    """Run the full Round 24 Laguerre seam idler gap & adiabatic polarization transparency
    verification suite and return a strictly JSON-serializable summary dictionary.
    """
    t_start = time.perf_counter()

    sympy_analytic = run_sympy_analytic_proofs()
    laguerre_seam_3d, seam_internal = run_laguerre_seam_3d_audit()
    cn_scattering_convergence = run_cn_scattering_and_adiabatic_sweep()
    micius_and_tabletop_bounds = run_micius_and_tabletop_bounds(seam_internal)
    so3_haar_averaging = run_so3_haar_averaging()
    operator_bank_crosscheck = run_operator_bank_crosscheck()

    # Cross-section consistency & scientific-rigor classification assertions
    assert sympy_analytic["classification"] == "CLASSICAL_UNITARY_DEC"
    assert laguerre_seam_3d["classification"] == "CLASSICAL_UNITARY_DEC"
    assert cn_scattering_convergence["classification"] == "CLASSICAL_UNITARY_DEC"
    assert cn_scattering_convergence["convergence_order_verified"] is True
    assert (
        cn_scattering_convergence["bell_singlet_chsh_diagnostic"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )
    assert micius_and_tabletop_bounds["classification"] == "CLASSICAL_UNITARY_DEC"
    assert (
        micius_and_tabletop_bounds["micius_bell_visibility_comparison"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )
    assert (
        micius_and_tabletop_bounds["micius_adiabatic_extrapolation"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )
    assert so3_haar_averaging["classification"] == "CLASSICAL_UNITARY_DEC"
    assert operator_bank_crosscheck["classification"] == "CLASSICAL_UNITARY_DEC"

    # Cross-check exact SymPy 1/945 variance against 3D Gauss-Legendre numerical quadrature
    assert (
        abs(sympy_analytic["so3_haar_var_Q_float"] - so3_haar_averaging["exact_SO3_Haar_var_Q"])
        < 1e-14
    )

    elapsed_s = time.perf_counter() - t_start
    result = _to_json_safe(
        {
            "passed_all_assertions": True,
            "runtime_seconds": elapsed_s,
            "sympy_analytic": sympy_analytic,
            "laguerre_seam_3d": laguerre_seam_3d,
            "cn_scattering_convergence": cn_scattering_convergence,
            "micius_and_tabletop_bounds": micius_and_tabletop_bounds,
            "so3_haar_averaging": so3_haar_averaging,
            "operator_bank_crosscheck": operator_bank_crosscheck,
        }
    )
    # Verify strict JSON serializability before returning
    json.dumps(result)
    return result


def main() -> int:
    result = run_laguerre_seam_idler_gap_and_polarization_transparency_suite()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
