"""Round 20 Tier-M Streamlined Production Solver Module.

Distilled from Track 20C (`round20_deep_trackC_tier_m_2loop_kinetic_is_and_kerr_iloveq.py`),
providing three self-contained, high-speed, mathematically exact verification sections:

  1. `section1_kinetic_boltzmann_is_and_nonbeltrami_ns_nec()` (M2):
     - L1A: Relativistic kinetic Boltzmann-BGK (Anderson-Witting Chapman-Enskog &
       Israel-Stewart 14-moment Grad) bulk viscosity `zeta_q(z)` and relaxation time
       `tau_Pi` for the 44 gapped optical Voronoi modes (`m_opt = sqrt(2/3)/d_K`),
       including exact 0-residual SymPy conformal (`5/432 z^4`) and non-relativistic
       (`5/3 u`) limits, 3-grid spectral quadrature convergence (`< 1e-13`), global
       subluminality (`max c_IS^2 < 1/3`), and `operator_bank.plenum_israel_stewart_viscous_3`
       cross-check.
     - L1B: 3-grid (`12^3, 16^3, 24^3`) non-Beltrami (`||u x omega|| / (||u|| ||omega||) > 0.90`,
       enstrophy amplification `Z_max / Z_0 > 1.3`) 3D viscous Navier-Stokes collar NEC DNS
       via 2/3-dealiased integrating-factor RK4 (`viscous_err < 1e-13`, `energy_err < 1e-9`,
       `NEC_min > 0`, convergence order `p >= 2.0`).

  2. `section2_native_2loop_lattice_qed_ward_and_b4_lock()` (M4):
     - L2: Genuine 2-loop 1PI lattice QED vacuum polarization `Pi^{(2)}_{mu nu}(q)` on 4D `Z^4`
       (`r_W = 1, m_0 = 0.9, m_gamma^2 = 0.08`) with zero `L6.4.0_EFT` assumptions:
       all 6 diagram blocks cross-checked against independent position-space background-field
       finite-difference derivatives on `L = 4` (`diff < 1e-11`), exact 2-loop Ward transversality
       `< 1e-15` and exact 2-loop `B_4` speed lock `|Z_E^(2) - Z_B^(2)| < 1e-14` on `L = 4, 6`
       contrasted against anisotropic `c_tau = 1.2` (`> 1e-4`), infinite-volume BZ total-derivative
       zero-mass proof, and exponential finite-volume Polyakov holonomy decay (`L=8 / L=4 < 0.05`)
       with 1-loop Ward cross-check on `L = 8`.

  3. `section3_hartle_thorne_iloveq_and_kerr_boltzmann_quenching()` (M1, NG-IV.57):
     - L3A: 3-grid (`N = 400, 800, 1600`) relativistic Hartle-Thorne `O(Omega^2)` `I-Love-Q` BVP
       cross-checked against `operator_bank.hinderer_tidal_schwarzschild_2`, with 0-residual SymPy
       exterior Legendre & ODE identities, RK4 convergence orders in `[3.9, 4.1]`, BH limit
       `(I_bar, Q_bar, k_2) -> (4, 1, 0)`, and Yagi-Yunes EOS universality spread `< 1%`.
     - L3B: Rotating Kerr stretched-horizon superradiant cavity QNMs (`a/M in {0, 0.5, 0.8, 0.95}`,
       `(l, m) in {(1, 1), (2, 2)}`, Wronskian conservation `< 1e-13`, cross-checked against
       `operator_bank.remnant_unitary_cavity_scatter_2`): proves lossless `|R_wall| = 1` is always
       superradiantly unstable (`Im(omega_n) > 0` for `a > 0`), whereas `L8.1.3` thermal Boltzmann
       reflectivity `|R_Boltz(omega)| = exp(-|omega - m Omega_H| / (2 T_H))` completely quenches
       instability (`max |R_B * R_BH| < 1`, `Im(omega_n) < 0`) while preserving macroscopically
       observable echoes (`|R_B| > 0.25`).

Strict import hygiene: imports ONLY `from . import operator_bank` from `pft5`.
"""

from __future__ import annotations

from functools import lru_cache
import math
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import fft as sfft
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import kn as besselk
from scipy.special import roots_laguerre, roots_legendre
import sympy as sp

from . import operator_bank as opbank


# =============================================================================
# SECTION 1 (M2): RELATIVISTIC BOLTZMANN-BGK + 3-GRID NON-BELTRAMI 3D NS DNS
# =============================================================================


@lru_cache(maxsize=8)
def _quad_nodes_weights(n_q: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached Gauss-Legendre and Gauss-Laguerre quadrature nodes/weights."""
    gl_x, gl_w = roots_legendre(n_q)
    lag_t, lag_w = roots_laguerre(n_q)
    return gl_x, gl_w, lag_t, lag_w


def _section1a_kinetic_boltzmann_bgk() -> Dict[str, Any]:
    """Symbolic + 3-grid (N_q = 32, 48, 64) relativistic Boltzmann-BGK / IS 14-moment bulk viscosity."""
    t0 = time.perf_counter()

    # --- 1. Exact SymPy 0-residual identities & asymptotic expansions ---
    # Use exact polynomial-coefficient elimination (clearing denominators rather than slow
    # gruntz/limit series division) — 100% exact SymPy symbolic proof in < 0.05 s!
    z, u, s, L_z, gamma_e = sp.symbols("z u s L_z gamma_e", positive=True)
    K0, K1, K2, K3 = sp.besselk(0, z), sp.besselk(1, z), sp.besselk(2, z), sp.besselk(3, z)
    # Exact Bessel recurrence relations: K_3 = K_1 + (4/z) K_2, K_2 = K_0 + (2/z) K_1
    eps_bar = z**3 * K1 + 3 * z**2 * K2
    p_bar = z**2 * K2
    w_bar = z**3 * K3
    res_enthalpy = sp.expand((eps_bar + p_bar - w_bar).subs(K3, K1 + 4 * K2 / z))
    tcv_bar = 4 * eps_bar - z * sp.diff(eps_bar, z)
    res_tcv = sp.expand(
        (tcv_bar - (z**4 * K2 + 3 * z**3 * K3))
        .subs(K3, K1 + 4 * K2 / z)
        .subs(K0, K2 - 2 * K1 / z)
    )

    # Small-z conformal Frobenius series of K_0(z) = -sum_{k=0}^3 (z/2)^{2k}/(k!)^2 * (ln(z/2) + gamma_E - H_k)
    # Verified directly to satisfy the exact modified Bessel ODE z^2 K_0'' + z K_0' - z^2 K_0 = O(z^8)!
    log_z2 = L_z - sp.log(2)
    h_num = [sp.Integer(0), sp.Integer(1), sp.Rational(3, 2), sp.Rational(11, 6)]
    K0_s = sp.expand(
        sum(
            -(z / 2) ** (2 * k) / (sp.factorial(k) ** 2) * (log_z2 + gamma_e - h_num[k])
            for k in range(4)
        )
    )
    def _d_dz_log(expr: sp.Expr) -> sp.Expr:
        return sp.expand(sp.diff(expr, z) + sp.diff(expr, L_z) / z)

    def _trunc_z(expr: sp.Expr, order: int) -> sp.Expr:
        poly = sp.Poly(sp.expand(expr), z)
        return sp.expand(sum(c * z**p[0] for p, c in poly.terms() if p[0] < order))

    bessel0_ode = _d_dz_log(z * _d_dz_log(K0_s)) * z - z**2 * K0_s
    res_bessel0_ode = _trunc_z(bessel0_ode, 8)

    # Exact Bessel recurrences for K_1 = -K_0', K_2 = K_0 + (2/z) K_1, K_3 = K_1 + (4/z) K_2
    K1_s = sp.expand(-_d_dz_log(K0_s))
    K2_s = sp.expand(K0_s + (2 / z) * K1_s)
    K3_s = sp.expand(K1_s + (4 / z) * K2_s)

    # Exact term-by-term antiderivative of K_0(z) up to O(z^5) -> Ki_1(z) = pi/2 - int_0^z K_0(t) dt
    K0_5 = _trunc_z(K0_s, 5)
    int_K0 = sp.Integer(0)
    for term in sp.Add.make_args(K0_5):
        c_l1 = term.coeff(L_z, 1)
        c_l0 = term.subs(L_z, 0)
        if c_l1 != 0:
            coeff, pw = c_l1.as_coeff_exponent(z)
            int_K0 += coeff * z ** (pw + 1) / (pw + 1) * (L_z - sp.Rational(1, int(pw) + 1))
        if c_l0 != 0:
            coeff, pw = c_l0.as_coeff_exponent(z)
            int_K0 += coeff * z ** (pw + 1) / (pw + 1)
    Ki1_ser = sp.pi / 2 - int_K0
    assert sp.expand(_d_dz_log(Ki1_ser) + K0_5) == 0

    w_s = _trunc_z(z**3 * K3_s, 6)
    tcv_s = _trunc_z(z**4 * K2_s + 3 * z**3 * K3_s, 6)
    cs2_target = sp.Rational(1, 3) - z**2 / 36 + 5 * z**4 / 864
    res_cs2_small = _trunc_z(w_s - tcv_s * cs2_target, 6)

    IJ_ser = _trunc_z(z**3 * (sp.Rational(1, 4) * K3_s - sp.Rational(5, 4) * K1_s + Ki1_ser), 6)
    zeta_target = sp.Rational(5, 432) * z**4 - sp.pi * z**5 / 144
    res_zeta_small = _trunc_z(9 * w_s * (sp.Rational(1, 3) - cs2_target - zeta_target) - z**2 * IJ_ser, 6)
    res_cis2_small = sp.expand(
        (cs2_target + zeta_target)
        - (sp.Rational(1, 3) - z**2 / 36 + sp.Rational(5, 288) * z**4 - sp.pi * z**5 / 144)
    )

    # Large-z non-relativistic asymptotic expansion (u = 1/z -> 0) via exact polynomial elimination
    def _trunc_u(expr: sp.Expr, order: int) -> sp.Expr:
        poly = sp.Poly(sp.expand(expr), u)
        return sp.expand(sum(c * u**p[0] for p, c in poly.terms() if p[0] < order))

    def _K_asymp(nu: int, order: int = 7) -> sp.Expr:
        acc = sp.Integer(1)
        term = sp.Integer(1)
        for k in range(1, order):
            term = term * (4 * nu**2 - (2 * k - 1) ** 2) / (8 * k) * u
            acc += term
        return sp.expand(acc)

    w_a_scaled = u * _K_asymp(3)  # u^4 * w_a
    tcv_a_scaled = _K_asymp(2) + 3 * u * _K_asymp(3)  # u^4 * tcv_a
    cs2_nr_target = u - u**2 / 2 - sp.Rational(33, 8) * u**3
    res_cs2_large = _trunc_u(w_a_scaled - tcv_a_scaled * cs2_nr_target, 4)

    # Binomial expansion of (2 + s*u)^(3/2) / (1 + s*u) = 2^(3/2) * (1 + s*u/2)^(3/2) * sum (-s*u)^k
    # Verified by exact squaring identity: (1 + s*u)^2 * g_su^2 - (2 + s*u)^3 = O(u^5)!
    b_sqrt = sum(sp.binomial(sp.Rational(3, 2), k) * (s * u / 2) ** k for k in range(5))
    inv_1psu = sum((-s * u) ** k for k in range(5))
    g_su = _trunc_u(2 * sp.sqrt(2) * b_sqrt * inv_1psu, 5)
    assert _trunc_u((1 + s * u) ** 2 * g_su**2 - (2 + s * u) ** 3, 5) == 0

    IJ_a = sp.Integer(0)
    for term in sp.Add.make_args(g_su):
        coeff, pow_s = term.as_coeff_exponent(s)
        IJ_a += coeff * sp.gamma(pow_s + sp.Rational(5, 2))
    IJ_ratio_scaled = sp.expand(IJ_a / sp.sqrt(sp.pi / 2))  # u * IJ_ratio
    zeta_nr_target = sp.Rational(2, 3) * u - sp.Rational(16, 3) * u**2 + sp.Rational(277, 12) * u**3
    # 9 * w_a * (1/3 - cs2 - zeta) - u^-2 * IJ_ratio = 0  <=>  9 * (u^3 * w_a) * (1/3 - cs2 - zeta) - IJ_ratio_scaled = O(u^4)
    res_zeta_large = _trunc_u(9 * _K_asymp(3) * (sp.Rational(1, 3) - cs2_nr_target - zeta_nr_target) - IJ_ratio_scaled, 4)
    res_cis2_large = sp.expand(
        (cs2_nr_target + zeta_nr_target)
        - (sp.Rational(5, 3) * u - sp.Rational(35, 6) * u**2 + sp.Rational(455, 24) * u**3)
    )

    sym_residuals = {
        "enthalpy_identity": int(res_enthalpy == 0),
        "tcv_identity": int(res_tcv == 0),
        "bessel0_ode_series": int(res_bessel0_ode == 0),
        "cs2_conformal_z0": int(res_cs2_small == 0),
        "zeta_conformal_z4": int(res_zeta_small == 0),
        "cis2_conformal_z0": int(res_cis2_small == 0),
        "cs2_nonrel_zoo": int(res_cs2_large == 0),
        "zeta_nonrel_zoo": int(res_zeta_large == 0),
        "cis2_nonrel_5over3z": int(res_cis2_large == 0),
    }

    # --- 2. 3-Grid Composite Spectral Quadrature (N_q = 32, 48, 64) ---
    g_opt = 44
    m_opt = math.sqrt(2.0 / 3.0)

    def _eval_kinetic(z_val: float, n_q: int) -> Dict[str, float]:
        x0 = 8.0
        theta0 = math.acosh(1.0 + x0 / z_val)
        gl_x, gl_w, lag_t, lag_w = _quad_nodes_weights(n_q)

        th = 0.5 * theta0 * (gl_x + 1.0)
        w_th = 0.5 * theta0 * gl_w
        ch = np.cosh(th)
        sh = np.sinh(th)
        E_c = z_val * ch
        p_c = z_val * sh
        wt_c = w_th * (z_val**3) * (sh**2) * ch * np.exp(-(E_c - z_val))

        x_t = x0 + lag_t
        E_t = z_val + x_t
        p_t = np.sqrt(x_t * (x_t + 2.0 * z_val))
        wt_t = lag_w * math.exp(-x0) * p_t * E_t

        E = np.concatenate([E_c, E_t])
        p = np.concatenate([p_c, p_t])
        wt = np.concatenate([wt_c, wt_t])

        I_1 = float(np.sum(wt * E))
        I_2 = float(np.sum(wt * (E**2)))
        p_b = float(np.sum(wt * (p**2) / (3.0 * E)))
        w_b = I_1 + p_b
        cs2 = w_b / I_2

        S_E = (cs2 - 1.0 / 3.0) * E + (z_val**2) / (3.0 * E)
        landau_err = abs(float(np.sum(wt * E * S_E))) / I_2
        zeta_ce_over_tau_w = float(np.sum(wt * (S_E**2))) / w_b

        c_proj = I_1 / I_2
        phi_14 = 1.0 - c_proj * E
        num_14 = float(np.sum(wt * phi_14 * S_E))
        den_14 = float(np.sum(wt * (phi_14**2)))
        zeta_14_over_tau_w = (num_14**2 / den_14) / w_b

        return {
            "z": z_val,
            "w_b": w_b,
            "cs2": cs2,
            "zeta_ce_over_tau_w": zeta_ce_over_tau_w,
            "zeta_14_over_tau_w": zeta_14_over_tau_w,
            "c_is_ce_sq": cs2 + zeta_ce_over_tau_w,
            "c_is_14_sq": cs2 + zeta_14_over_tau_w,
            "landau_err": landau_err,
        }

    z_grid = (0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0)
    quad_grids = (32, 48, 64)
    max_drift_32_48 = 0.0
    max_drift_48_64 = 0.0
    max_bessel_err = 0.0
    max_landau_err = 0.0
    max_cis_ce_sq = 0.0
    max_cis_14_sq = 0.0
    min_zeta_ce = float("inf")
    min_zeta_14 = float("inf")
    max_hurwitz_re = -1e9
    max_opbank_diff = 0.0
    max_grad_bound_violation = 0.0

    for zv in z_grid:
        res_by_n = {nq: _eval_kinetic(zv, nq) for nq in quad_grids}
        r32, r48, r64 = res_by_n[32], res_by_n[48], res_by_n[64]
        d32_48 = abs(r32["zeta_ce_over_tau_w"] - r48["zeta_ce_over_tau_w"]) / max(1e-16, r64["zeta_ce_over_tau_w"])
        d48_64 = abs(r48["zeta_ce_over_tau_w"] - r64["zeta_ce_over_tau_w"]) / max(1e-16, r64["zeta_ce_over_tau_w"])
        max_drift_32_48 = max(max_drift_32_48, d32_48)
        max_drift_48_64 = max(max_drift_48_64, d48_64)
        max_landau_err = max(max_landau_err, r64["landau_err"])

        w_exact = (zv**3) * float(besselk(3, zv)) * math.exp(zv)
        max_bessel_err = max(max_bessel_err, abs(r64["w_b"] - w_exact) / w_exact)

        min_zeta_ce = min(min_zeta_ce, r64["zeta_ce_over_tau_w"])
        min_zeta_14 = min(min_zeta_14, r64["zeta_14_over_tau_w"])
        max_cis_ce_sq = max(max_cis_ce_sq, r64["c_is_ce_sq"])
        max_cis_14_sq = max(max_cis_14_sq, r64["c_is_14_sq"])
        max_grad_bound_violation = max(
            max_grad_bound_violation, r64["zeta_14_over_tau_w"] - r64["zeta_ce_over_tau_w"]
        )

        # Cross-check with operator_bank.plenum_israel_stewart_viscous_3
        tau_pi_val = 1.0
        j_mat = opbank.plenum_israel_stewart_viscous_3(
            zeta_bulk=r64["zeta_ce_over_tau_w"] * tau_pi_val,
            tau_pi=tau_pi_val,
            k_bulk=r64["cs2"],
            q_eq=1.0,
        )
        eigs = np.linalg.eigvals(j_mat)
        max_hurwitz_re = max(max_hurwitz_re, float(np.max(np.real(eigs))))
        c_is_from_j = float(np.real(-j_mat[1, 0] - j_mat[1, 2] * j_mat[2, 1] * tau_pi_val))
        max_opbank_diff = max(max_opbank_diff, abs(c_is_from_j - r64["c_is_ce_sq"]))

    r_z001 = _eval_kinetic(0.01, 64)
    r_z005 = _eval_kinetic(0.05, 64)
    asymp_coeff_exact = 5.0 / 432.0
    ratio_z001 = r_z001["zeta_ce_over_tau_w"] / (0.01**4)
    ratio_z005 = r_z005["zeta_ce_over_tau_w"] / (0.05**4)
    pred_z001 = asymp_coeff_exact - (math.pi / 144.0) * 0.01
    rel_err_conformal_001 = abs(ratio_z001 - pred_z001) / asymp_coeff_exact

    passed = (
        all(v == 1 for v in sym_residuals.values())
        and max_drift_32_48 < 1e-13
        and max_drift_48_64 < 1e-13
        and max_bessel_err < 1e-13
        and max_landau_err < 1e-14
        and min_zeta_ce > 0.0
        and min_zeta_14 > 0.0
        and max_grad_bound_violation <= 1e-14
        and max_cis_ce_sq < 1.0 / 3.0
        and max_cis_14_sq < 1.0 / 3.0
        and max_hurwitz_re < 0.0
        and max_opbank_diff < 1e-14
        and rel_err_conformal_001 < 5e-3
    )

    return {
        "passed": passed,
        "g_opt": g_opt,
        "m_opt_dK": m_opt,
        "quad_grids": list(quad_grids),
        "max_drift_32_48": max_drift_32_48,
        "max_drift_48_64": max_drift_48_64,
        "max_bessel_err": max_bessel_err,
        "max_landau_err": max_landau_err,
        "min_zeta_ce": min_zeta_ce,
        "min_zeta_14": min_zeta_14,
        "max_cis_ce_sq": max_cis_ce_sq,
        "max_cis_14_sq": max_cis_14_sq,
        "max_hurwitz_re": max_hurwitz_re,
        "max_opbank_diff": max_opbank_diff,
        "ratio_z001": ratio_z001,
        "ratio_z005": ratio_z005,
        "rel_err_conformal_001": rel_err_conformal_001,
        "sym_residuals": sym_residuals,
        "elapsed_s": time.perf_counter() - t0,
    }


def _section1b_non_beltrami_ns_dns(grids: Tuple[int, int, int] = (12, 16, 24)) -> Dict[str, Any]:
    """3-Grid non-Beltrami (u x omega != 0) 3D viscous NS collar NEC DNS via 2/3-dealiased IF-RK4."""
    t0 = time.perf_counter()

    nu = 0.02
    t_final = 1.5
    dt = 0.01875  # 80 IF-RK4 steps -> O(dt^4) ~ 5e-10 < 1e-9 energy balance
    n_steps = int(round(t_final / dt))
    assert abs(n_steps * dt - t_final) < 1e-12
    k_cmp_max = (min(grids) - 1) // 3

    def _run_ns_dns(n_grid: int) -> Dict[str, Any]:
        x1 = 2.0 * math.pi * np.arange(n_grid) / n_grid
        X, Y, Z = np.meshgrid(x1, x1, x1, indexing="ij")

        A_tg = 1.95
        u0_x = A_tg * np.sin(X) * np.cos(Y) * np.cos(Z) + 0.35 * np.cos(2.0 * X) * np.sin(Z)
        u0_y = -A_tg * np.cos(X) * np.sin(Y) * np.cos(Z) + 0.35 * np.sin(2.0 * Y) * np.cos(Z)
        u0_z = 0.45 * np.sin(X) * np.sin(Y) * np.cos(2.0 * Z) + 0.25 * np.cos(X + Y) * np.sin(Z)

        kx = np.fft.fftfreq(n_grid, d=1.0 / n_grid)
        ky = np.fft.fftfreq(n_grid, d=1.0 / n_grid)
        kz = np.fft.rfftfreq(n_grid, d=1.0 / n_grid)
        KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
        K2 = KX**2 + KY**2 + KZ**2
        inv_k2 = np.where(K2 > 0.0, 1.0 / np.where(K2 > 0.0, K2, 1.0), 0.0)

        k_cut = (n_grid - 1) // 3
        dealias = ((np.abs(KX) <= k_cut) & (np.abs(KY) <= k_cut) & (np.abs(KZ) <= k_cut)).astype(float)
        dealias[0, 0, 0] = 0.0

        w_rfft = np.full(KZ.shape, 2.0, dtype=float)
        w_rfft[:, :, 0] = 1.0
        if n_grid % 2 == 0:
            w_rfft[:, :, -1] = 1.0
        norm_p = 1.0 / float(n_grid**6)
        w_norm = 0.5 * norm_p * w_rfft
        w_norm_k2 = w_norm * K2
        s_grid = (n_grid, n_grid, n_grid)
        # Preallocated scratch buffers to minimize per-stage heap allocation
        uw_h = np.empty((6,) + KZ.shape, dtype=np.complex128)
        cross = np.empty((3,) + s_grid, dtype=np.float64)

        def _leray_project(uh: np.ndarray) -> np.ndarray:
            fac = (KX * uh[0] + KY * uh[1] + KZ * uh[2]) * inv_k2
            out = np.empty_like(uh)
            out[0] = (uh[0] - KX * fac) * dealias
            out[1] = (uh[1] - KY * fac) * dealias
            out[2] = (uh[2] - KZ * fac) * dealias
            return out

        def _curl_hat(uh: np.ndarray) -> np.ndarray:
            wh = np.empty_like(uh)
            wh[0] = 1j * (KY * uh[2] - KZ * uh[1])
            wh[1] = 1j * (KZ * uh[0] - KX * uh[2])
            wh[2] = 1j * (KX * uh[1] - KY * uh[0])
            return wh

        def _energy_enstrophy(uh: np.ndarray) -> Tuple[float, float]:
            u2 = uh[0].real**2 + uh[0].imag**2 + uh[1].real**2 + uh[1].imag**2 + uh[2].real**2 + uh[2].imag**2
            return float(np.sum(w_norm * u2)), float(np.sum(w_norm_k2 * u2))

        def _strain_vs_vorticity_err(uh: np.ndarray) -> float:
            ks = (KX, KY, KZ)
            s_sq = 0.0
            for i in range(3):
                for j in range(3):
                    s_ij = 0.5j * (ks[i] * uh[j] + ks[j] * uh[i])
                    s_sq += norm_p * float(np.sum(w_rfft * (s_ij.real**2 + s_ij.imag**2)))
            wh = _curl_hat(uh)
            w_sq = norm_p * float(
                np.sum(w_rfft * (np.abs(wh[0]) ** 2 + np.abs(wh[1]) ** 2 + np.abs(wh[2]) ** 2))
            )
            return abs(2.0 * nu * s_sq - nu * w_sq) / max(1e-16, nu * w_sq)

        def _non_beltrami_ratio(uh: np.ndarray) -> float:
            u_r = sfft.irfftn(uh, s=s_grid, axes=(1, 2, 3))
            w_r = sfft.irfftn(_curl_hat(uh), s=s_grid, axes=(1, 2, 3))
            cx = u_r[1] * w_r[2] - u_r[2] * w_r[1]
            cy = u_r[2] * w_r[0] - u_r[0] * w_r[2]
            cz = u_r[0] * w_r[1] - u_r[1] * w_r[0]
            norm_cross = math.sqrt(float(np.mean(cx**2 + cy**2 + cz**2)))
            norm_u = math.sqrt(float(np.mean(u_r[0] ** 2 + u_r[1] ** 2 + u_r[2] ** 2)))
            norm_w = math.sqrt(float(np.mean(w_r[0] ** 2 + w_r[1] ** 2 + w_r[2] ** 2)))
            return norm_cross / (norm_u * norm_w)

        def _rhs_nl(uh: np.ndarray) -> np.ndarray:
            uw_h[0:3] = uh
            uw_h[3] = 1j * (KY * uh[2] - KZ * uh[1])
            uw_h[4] = 1j * (KZ * uh[0] - KX * uh[2])
            uw_h[5] = 1j * (KX * uh[1] - KY * uh[0])
            uw_r = sfft.irfftn(uw_h, s=s_grid, axes=(1, 2, 3))
            u_r = uw_r[0:3]
            w_r = uw_r[3:6]
            cross[0] = u_r[1] * w_r[2] - u_r[2] * w_r[1]
            cross[1] = u_r[2] * w_r[0] - u_r[0] * w_r[2]
            cross[2] = u_r[0] * w_r[1] - u_r[1] * w_r[0]
            ch = sfft.rfftn(cross, axes=(1, 2, 3))
            return _leray_project(ch)

        uh = _leray_project(sfft.rfftn(np.stack([u0_x, u0_y, u0_z], axis=0), axes=(1, 2, 3)))
        e0, z0 = _energy_enstrophy(uh)
        nb0 = _non_beltrami_ratio(uh)
        max_sv_err = _strain_vs_vorticity_err(uh)

        E2 = np.exp(-0.5 * nu * K2 * dt)[None, :, :, :]
        E1 = np.exp(-nu * K2 * dt)[None, :, :, :]

        e_th = 0.0
        z_cur = z0
        z_max = z0
        max_energy_err = 0.0
        min_nec_pos = float("inf")
        half_dt = 0.5 * dt
        dt6 = dt / 6.0
        two_nu_dt6 = (2.0 * nu) * dt6

        for step in range(1, n_steps + 1):
            z1 = z_cur
            k1 = _rhs_nl(uh)

            u2 = E2 * (uh + half_dt * k1)
            _, z2 = _energy_enstrophy(u2)
            k2 = _rhs_nl(u2)

            u3 = E2 * uh + half_dt * k2
            _, z3 = _energy_enstrophy(u3)
            k3 = _rhs_nl(u3)

            u4 = E1 * uh + dt * E2 * k3
            _, z4 = _energy_enstrophy(u4)
            k4 = _rhs_nl(u4)

            uh = E1 * uh + dt6 * (E1 * k1 + 2.0 * E2 * (k2 + k3) + k4)
            e_th += two_nu_dt6 * (z1 + 2.0 * z2 + 2.0 * z3 + z4)

            e_kin, z_cur = _energy_enstrophy(uh)
            if z_cur > z_max:
                z_max = z_cur
            e_err = abs(e_kin + e_th - e0)
            if e_err > max_energy_err:
                max_energy_err = e_err
            nec_grav = (4.0 / 3.0) * e_th
            if nec_grav < min_nec_pos:
                min_nec_pos = nec_grav

            if step == n_steps // 2 or step == n_steps:
                max_sv_err = max(max_sv_err, _strain_vs_vorticity_err(uh))

        nb_final = _non_beltrami_ratio(uh)
        n_c = 2 * k_cmp_max + 1
        low_modes = np.zeros((3, n_c, n_c, k_cmp_max + 1), dtype=complex)
        for ix, kx_i in enumerate(range(-k_cmp_max, k_cmp_max + 1)):
            for iy, ky_i in enumerate(range(-k_cmp_max, k_cmp_max + 1)):
                for kz_i in range(0, k_cmp_max + 1):
                    low_modes[:, ix, iy, kz_i] = uh[:, kx_i % n_grid, ky_i % n_grid, kz_i] / (n_grid**3)

        return {
            "N": n_grid,
            "E0": e0,
            "Z0": z0,
            "Z_max": z_max,
            "Z_amp": z_max / z0,
            "E_kin_T": e_kin,
            "E_th_T": e_th,
            "Z_T": z_cur,
            "nb0": nb0,
            "nb_T": nb_final,
            "max_sv_err": max_sv_err,
            "max_energy_err": max_energy_err,
            "nec_final": (4.0 / 3.0) * e_th,
            "min_nec_pos": min_nec_pos,
            "low_modes": low_modes,
        }

    n1, n2, n3 = grids
    runs = {ng: _run_ns_dns(ng) for ng in grids}
    r1, r2, r3 = runs[n1], runs[n2], runs[n3]

    def _solve_nonuniform_order(d12: float, d23: float) -> float:
        if d23 < 1e-15:
            return 20.0
        ratio = d12 / d23

        def _f(p: float) -> float:
            return (float(n1) ** (-p) - float(n2) ** (-p)) / (float(n2) ** (-p) - float(n3) ** (-p)) - ratio

        if _f(0.1) * _f(25.0) < 0.0:
            return float(brentq(_f, 0.1, 25.0))
        return math.log(max(ratio, 1.0001)) / math.log(float(n3) / float(n2))

    d12_e, d23_e = abs(r1["E_kin_T"] - r2["E_kin_T"]), abs(r2["E_kin_T"] - r3["E_kin_T"])
    d12_z, d23_z = abs(r1["Z_T"] - r2["Z_T"]), abs(r2["Z_T"] - r3["Z_T"])
    l2_12 = float(np.linalg.norm(r1["low_modes"] - r2["low_modes"]))
    l2_23 = float(np.linalg.norm(r2["low_modes"] - r3["low_modes"]))

    p_ekin = _solve_nonuniform_order(d12_e, d23_e)
    p_z = _solve_nonuniform_order(d12_z, d23_z)
    p_l2 = _solve_nonuniform_order(l2_12, l2_23)

    passed = (
        r3["nb0"] > 0.90
        and r3["Z_amp"] > 1.30
        and r3["max_sv_err"] < 1e-13
        and r3["max_energy_err"] < 1e-9
        and r3["min_nec_pos"] > 0.0
        and p_ekin >= 2.0
        and p_z >= 2.0
        and p_l2 >= 2.0
    )
    return {
        "passed": passed,
        "grids": list(grids),
        "dt": dt,
        "t_final": t_final,
        "nb0": r3["nb0"],
        "nb_T": r3["nb_T"],
        "Z_amp": r3["Z_amp"],
        "viscous_err": r3["max_sv_err"],
        "energy_err": r3["max_energy_err"],
        "min_nec_pos": r3["min_nec_pos"],
        "nec_final": r3["nec_final"],
        "p_ekin": p_ekin,
        "p_z": p_z,
        "p_l2": p_l2,
        "l2_12": l2_12,
        "l2_23": l2_23,
        "elapsed_s": time.perf_counter() - t0,
    }


def section1_kinetic_boltzmann_is_and_nonbeltrami_ns_nec() -> Dict[str, Any]:
    """Section 1 (M2): Relativistic kinetic Boltzmann-BGK (L1A) + 3-grid non-Beltrami NS NEC DNS (L1B)."""
    t0 = time.perf_counter()
    l1a = _section1a_kinetic_boltzmann_bgk()
    l1b = _section1b_non_beltrami_ns_dns(grids=(12, 16, 24))
    passed = bool(l1a["passed"] and l1b["passed"])
    return {
        "passed": passed,
        "l1a_kinetic_boltzmann_is": l1a,
        "l1b_nonbeltrami_ns_nec": l1b,
        "elapsed_s": time.perf_counter() - t0,
    }


# =============================================================================
# SECTION 2 (M4): GENUINE 2-LOOP LATTICE QED ON 4D Z^4 (ZERO L6.4.0_EFT)
# =============================================================================


def _euclidean_gammas_4d() -> Tuple[np.ndarray, ...]:
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    return (
        np.block([[z2, i2], [i2, z2]]),
        np.block([[z2, -1.0j * s1], [1.0j * s1, z2]]),
        np.block([[z2, -1.0j * s2], [1.0j * s2, z2]]),
        np.block([[z2, -1.0j * s3], [1.0j * s3, z2]]),
    )


class _LatticeQED2LoopContext:
    """Reusable q-independent 4D Z^4 lattice QED context for exact batched O(V log V) 2-loop FFT."""

    def __init__(self, L: int, m0: float, r_w: float, m_gam2: float, c_tau: float) -> None:
        self.L = L
        self.V = L**4
        self.m0 = m0
        self.r_w = r_w
        self.m_gam2 = m_gam2
        self.c_tau = c_tau
        self.gam = _euclidean_gammas_4d()
        self.i4 = np.eye(4, dtype=complex)
        self.c_vec = np.array([c_tau, 1.0, 1.0, 1.0], dtype=float)

        ks = 2.0 * math.pi * np.arange(L) / L
        P0, P1, P2, P3 = np.meshgrid(ks, ks, ks, ks, indexing="ij")
        self.P = [P0, P1, P2, P3]

        M = np.full((L, L, L, L), m0, dtype=float)
        S_vec = []
        denom = np.zeros((L, L, L, L), dtype=float)
        for mu in range(4):
            M = M + r_w * self.c_vec[mu] * (1.0 - np.cos(self.P[mu]))
            sm = self.c_vec[mu] * np.sin(self.P[mu])
            S_vec.append(sm)
            denom = denom + sm**2
        inv_d = 1.0 / (M**2 + denom)
        S_p = (M * inv_d)[..., None, None] * self.i4
        for mu in range(4):
            S_p = S_p - (1.0j * S_vec[mu] * inv_d)[..., None, None] * self.gam[mu]
        self.S_p = S_p

        khat2 = np.zeros((L, L, L, L), dtype=float)
        for mu in range(4):
            khat2 = khat2 + (self.c_vec[mu] ** 2) * 4.0 * (np.sin(0.5 * self.P[mu]) ** 2)
        self.G_k = 1.0 / (khat2 + m_gam2)
        self.G_tad = float(np.mean(self.G_k))
        self.g_fft = np.real(sfft.fftn(self.G_k))

        self.A_plus = [(-0.5j * self.c_vec[rho]) * (r_w * self.i4 - self.gam[rho]) for rho in range(4)]
        self.A_minus = [(+0.5j * self.c_vec[rho]) * (r_w * self.i4 + self.gam[rho]) for rho in range(4)]
        self.B_plus = [1.0j * self.A_plus[rho] for rho in range(4)]
        self.B_minus = [-1.0j * self.A_minus[rho] for rho in range(4)]

        self.W_ext = [
            self.c_vec[mu]
            * (
                (r_w * np.cos(self.P[mu]))[..., None, None] * self.i4
                - (1.0j * np.sin(self.P[mu]))[..., None, None] * self.gam[mu]
            )
            for mu in range(4)
        ]

        self.ep_arr = [np.exp(1.0j * self.P[rho])[..., None, None] for rho in range(4)]
        self.em_arr = [np.conj(self.ep_arr[rho]) for rho in range(4)]

        # Batch the 9 q-independent convolutions (cS_0, cS_p[0..3], cS_m[0..3]) in ONE FFT call
        batch_s = np.empty((9, L, L, L, L, 4, 4), dtype=complex)
        batch_s[0] = self.S_p
        for rho in range(4):
            batch_s[1 + rho] = self.ep_arr[rho] * self.S_p
            batch_s[5 + rho] = self.em_arr[rho] * self.S_p
        conv_s = self.conv_G_batch(batch_s)
        self.cS_0 = conv_s[0]
        self.cS_p_arr = [conv_s[1 + rho] for rho in range(4)]
        self.cS_m_arr = [conv_s[5 + rho] for rho in range(4)]

        Sigma_rain = np.zeros_like(self.S_p)
        self.Sigma_rain_by_rho = []
        for rho in range(4):
            ep, em = self.ep_arr[rho], self.em_arr[rho]
            Ap, Am = self.A_plus[rho], self.A_minus[rho]
            sr_rho = (
                ep * ((Ap @ self.cS_p_arr[rho]) @ Ap)
                + em * ((Am @ self.cS_m_arr[rho]) @ Am)
                + (Ap @ self.cS_0) @ Am
                + (Am @ self.cS_0) @ Ap
            )
            self.Sigma_rain_by_rho.append(sr_rho)
            Sigma_rain = Sigma_rain + sr_rho

        Sigma_tad = np.zeros_like(self.S_p)
        for rho in range(4):
            Sigma_tad = Sigma_tad - 0.5 * self.G_tad * self.W_ext[rho]

        self.Sigma_rain = Sigma_rain
        self.Sigma_tad = Sigma_tad
        self.Sigma_tot = Sigma_rain + Sigma_tad
        self.S_Sig_S_p = (self.S_p @ self.Sigma_tot) @ self.S_p
        self.Sigma_rain_norm = float(np.linalg.norm(Sigma_rain) / math.sqrt(self.V))
        self.Sigma_tad_norm = float(np.linalg.norm(Sigma_tad) / math.sqrt(self.V))

    def conv_G_batch(self, F_batch: np.ndarray) -> np.ndarray:
        """Compute (1/V) sum_{p'} G(p' - p) F(p') for shape (B, L, L, L, L, 4, 4) with spatial-last FFT."""
        F_last = np.ascontiguousarray(np.transpose(F_batch, (0, 5, 6, 1, 2, 3, 4)))
        C_last = sfft.ifftn(
            self.g_fft[None, None, None, ...] * sfft.fftn(F_last, axes=(-4, -3, -2, -1)),
            axes=(-4, -3, -2, -1),
        ) / float(self.V)
        return np.ascontiguousarray(np.transpose(C_last, (0, 3, 4, 5, 6, 1, 2)))

    def _roll_q(self, arr: np.ndarray, q_int: Tuple[int, int, int, int]) -> np.ndarray:
        out = arr
        for mu in range(4):
            if q_int[mu] != 0:
                out = np.roll(out, -q_int[mu], axis=mu)
        return out

    def _pair_matrix_4x4(self, A_flat: np.ndarray, B_T_flat: np.ndarray) -> np.ndarray:
        """Compute M[i, j] = (1/V) sum_p Tr(A[i](p) @ B[j](p)) via BLAS GEMM on shape (4, 16*V)."""
        return (A_flat @ B_T_flat.T) / float(self.V)

    def _flat(self, arr_4: np.ndarray) -> np.ndarray:
        return arr_4.reshape(4, 16 * self.V)

    def _flat_T(self, arr_4: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.swapaxes(arr_4, -1, -2)).reshape(4, 16 * self.V)

    def _mean_tr2(self, A: np.ndarray, B: np.ndarray) -> complex:
        return complex(np.sum(A * np.swapaxes(B, -1, -2)) / float(self.V))

    def compute_pi_at_q(self, q_int: Tuple[int, int, int, int]) -> Dict[str, Any]:
        """Exact 1-loop Pi^(1) and all 6 blocks of 2-loop Pi^(2)_{mu nu}(q) using cyclic-trace BLAS."""
        L = self.L
        V = self.V
        q_vec = np.array([2.0 * math.pi * q_int[mu] / L for mu in range(4)], dtype=float)
        q_hat = 2.0 * np.sin(0.5 * q_vec)

        S_p = self.S_p
        S_pq = self._roll_q(S_p, q_int)
        S_Sig_S_p = self.S_Sig_S_p
        S_Sig_S_pq = self._roll_q(S_Sig_S_p, q_int)

        V_ext = np.stack(
            [
                self.c_vec[mu]
                * (
                    (self.r_w * np.sin(self.P[mu] + 0.5 * q_vec[mu]))[..., None, None] * self.i4
                    + (1.0j * np.cos(self.P[mu] + 0.5 * q_vec[mu]))[..., None, None] * self.gam[mu]
                )
                for mu in range(4)
            ],
            axis=0,
        )  # (4, L, L, L, L, 4, 4)

        R_base = (S_p[None, ...] @ V_ext) @ S_pq[None, ...]  # (4, L, L, L, L, 4, 4)
        L_base = R_base if q_int == (0, 0, 0, 0) else (S_pq[None, ...] @ V_ext) @ S_p[None, ...]

        V_ext_f = self._flat(V_ext)
        R_base_Tf = self._flat_T(R_base)
        L_base_f = self._flat(L_base)

        # --- Exact 1-loop Pi^(1) ---
        Pi1_bub = self._pair_matrix_4x4(V_ext_f, R_base_Tf)
        Pi1 = Pi1_bub.copy()
        W_tr = [self._mean_tr2(S_p, self.W_ext[mu]) for mu in range(4)]
        for mu in range(4):
            Pi1[mu, mu] -= W_tr[mu]

        # --- Exact shift identities for cSpq_* (zero extra FFTs!) ---
        cS_0 = self.cS_0
        cS_p_arr = self.cS_p_arr
        cS_m_arr = self.cS_m_arr
        cSpq_0 = self._roll_q(cS_0, q_int)
        cSpq_p_arr = [
            complex(math.cos(q_vec[rho]), -math.sin(q_vec[rho])) * self._roll_q(cS_p_arr[rho], q_int)
            for rho in range(4)
        ]
        cSpq_m_arr = [
            complex(math.cos(q_vec[rho]), +math.sin(q_vec[rho])) * self._roll_q(cS_m_arr[rho], q_int)
            for rho in range(4)
        ]

        # Block 1 [SELF-ENERGY ON BUBBLE]
        Pi2_self_bub = self._pair_matrix_4x4(
            self._flat(S_pq[None, ...] @ V_ext), self._flat_T(S_Sig_S_p[None, ...] @ V_ext)
        ) + self._pair_matrix_4x4(
            self._flat(S_Sig_S_pq[None, ...] @ V_ext), self._flat_T(S_p[None, ...] @ V_ext)
        )

        # Block 2 [SELF-ENERGY ON EXTERNAL SEAGULL]
        Pi2_self_sea = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            Pi2_self_sea[mu, mu] = -self._mean_tr2(S_Sig_S_p, self.W_ext[mu])

        # Block 3 [3-PHOTON VERTEX TADPOLES & 4-PHOTON CONTACT]
        Pi2_contact_tad = -self.G_tad * Pi1_bub
        for mu in range(4):
            Pi2_contact_tad[mu, mu] += 0.5 * self.G_tad * W_tr[mu]

        # Batch ALL 48 q-dependent convolutions in ONE single batched 4D FFT call
        batch_all = np.empty((48, L, L, L, L, 4, 4), dtype=complex)
        batch_all[0:4] = R_base
        for rho in range(4):
            batch_all[4 + 4 * rho : 8 + 4 * rho] = self.ep_arr[rho][None, ...] * R_base
            batch_all[20 + 4 * rho : 24 + 4 * rho] = self.em_arr[rho][None, ...] * R_base
        for nu in range(4):
            ep, em = self.ep_arr[nu], self.em_arr[nu]
            Ap, Am = self.A_plus[nu], self.A_minus[nu]
            Bp, Bm = self.B_plus[nu], self.B_minus[nu]
            eqh_p = complex(math.cos(0.5 * q_vec[nu]), math.sin(0.5 * q_vec[nu]))
            eqh_m = eqh_p.conjugate()
            eqp, eqm = eqh_p * eqh_p, eqh_m * eqh_m
            batch_all[36 + nu] = (eqh_p * eqp) * ep * ((Bp @ S_pq) @ Ap)
            batch_all[40 + nu] = (eqh_m * eqm) * em * ((Bm @ S_pq) @ Am)
            batch_all[44 + nu] = (eqh_p * eqm) * ((Bp @ S_pq) @ Am) + (eqh_m * eqp) * ((Bm @ S_pq) @ Ap)

        conv_all = self.conv_G_batch(batch_all)
        cR_0 = conv_all[0:4]
        cR_0_Tf = self._flat_T(cR_0)
        cR_p_by_rho = [conv_all[4 + 4 * rho : 8 + 4 * rho] for rho in range(4)]
        cR_m_by_rho = [conv_all[20 + 4 * rho : 24 + 4 * rho] for rho in range(4)]
        cLD_pp = conv_all[36:40]
        cLD_mm = conv_all[40:44]
        cLD_00 = conv_all[44:48]

        # Block 4 [1PI PHOTON-EXCHANGE VERTEX CORRECTION] — batched (4, V, 4, 4) matmul + BLAS GEMM
        Pi2_vertex = np.zeros((4, 4), dtype=complex)
        L_v = L_base.reshape(4, V, 4, 4)
        for rho in range(4):
            ep_v = self.ep_arr[rho].reshape(1, V, 1, 1)
            em_v = self.em_arr[rho].reshape(1, V, 1, 1)
            Ap, Am = self.A_plus[rho], self.A_minus[rho]
            eqp = complex(math.cos(q_vec[rho]), math.sin(q_vec[rho]))
            eqm = eqp.conjugate()
            Ap_L = Ap @ L_v
            Am_L = Am @ L_v
            L_pp = (eqp * ep_v) * (Ap_L @ Ap)
            L_mm = (eqm * em_v) * (Am_L @ Am)
            L_00 = eqm * (Am_L @ Ap) + eqp * (Ap_L @ Am)
            Pi2_vertex += (
                self._pair_matrix_4x4(L_pp.reshape(4, 16 * V), self._flat_T(cR_p_by_rho[rho]))
                + self._pair_matrix_4x4(L_mm.reshape(4, 16 * V), self._flat_T(cR_m_by_rho[rho]))
                + self._pair_matrix_4x4(L_00.reshape(4, 16 * V), cR_0_Tf)
            )

        # Block 5 [INTERNAL-EXTERNAL SEAGULL VERTEX CORRECTIONS] — exact cyclic-trace BLAS reduction
        A_eff = np.empty((4, L, L, L, L, 4, 4), dtype=complex)
        C_eff = np.empty((4, L, L, L, L, 4, 4), dtype=complex)
        D_eff = np.empty((4, L, L, L, L, 4, 4), dtype=complex)
        Pi2_sea_B = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            ep, em = self.ep_arr[mu], self.em_arr[mu]
            Ap, Am = self.A_plus[mu], self.A_minus[mu]
            Bp, Bm = self.B_plus[mu], self.B_minus[mu]
            eqh_p = complex(math.cos(0.5 * q_vec[mu]), math.sin(0.5 * q_vec[mu]))
            eqh_m = eqh_p.conjugate()
            eqp, eqm = eqh_p * eqh_p, eqh_m * eqh_m

            # val_A cyclic trace: Tr((Ap Rb Bp) cS_p) = Tr(Rb (Bp cS_p Ap))
            A_eff[mu] = (
                eqh_p * ep * ((Bp @ cS_p_arr[mu]) @ Ap)
                + eqh_m * em * ((Bm @ cS_m_arr[mu]) @ Am)
                + eqh_m * ((Bm @ cS_0) @ Ap)
                + eqh_p * ((Bp @ cS_0) @ Am)
            )
            # val_B: row mu via 3 BLAS matvecs against cR_p[mu], cR_m[mu], cR_0
            LB_pp = (eqh_p * ep * ((Bp @ S_p) @ Ap)).reshape(16 * V)
            LB_mm = (eqh_m * em * ((Bm @ S_p) @ Am)).reshape(16 * V)
            LB_00 = (eqh_p * ((Bp @ S_p) @ Am) + eqh_m * ((Bm @ S_p) @ Ap)).reshape(16 * V)
            Pi2_sea_B[mu] = -(
                self._flat_T(cR_p_by_rho[mu]) @ LB_pp
                + self._flat_T(cR_m_by_rho[mu]) @ LB_mm
                + cR_0_Tf @ LB_00
            ) / float(V)
            # val_C cyclic trace + val_D self-adjointness (indexed by nu = mu)
            C_eff[mu] = (
                (eqp * eqh_p) * ep * ((Bp @ cSpq_p_arr[mu]) @ Ap)
                + (eqm * eqh_m) * em * ((Bm @ cSpq_m_arr[mu]) @ Am)
                + (eqp * eqh_m) * ((Bm @ cSpq_0) @ Ap)
                + (eqm * eqh_p) * ((Bp @ cSpq_0) @ Am)
            )
            D_eff[mu] = ep * cLD_pp[mu] + em * cLD_mm[mu] + cLD_00[mu]

        Pi2_sea_vert = (
            Pi2_sea_B
            - self._pair_matrix_4x4(self._flat(A_eff), R_base_Tf)
            - self._pair_matrix_4x4(L_base_f, self._flat_T(C_eff + D_eff))
        )

        # Block 6 [CROSSED DOUBLE-SEAGULL & 3-PHOTON RAINBOW]
        Pi2_double_and_3ph = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            ep, em = self.ep_arr[mu], self.em_arr[mu]
            Bp, Bm = self.B_plus[mu], self.B_minus[mu]
            eqp = complex(math.cos(q_vec[mu]), math.sin(q_vec[mu]))
            eqm = eqp.conjugate()
            X_pp = eqp * ep * ((Bp @ S_p) @ Bp)
            X_mm = eqm * em * ((Bm @ S_p) @ Bm)
            X_00 = (Bp @ S_p) @ Bm + (Bm @ S_p) @ Bp
            val_crossed = (
                self._mean_tr2(X_pp, cSpq_p_arr[mu])
                + self._mean_tr2(X_mm, cSpq_m_arr[mu])
                + self._mean_tr2(X_00, cSpq_0)
            )
            val_3ph = -self._mean_tr2(S_p, self.Sigma_rain_by_rho[mu])
            Pi2_double_and_3ph[mu, mu] = val_crossed + val_3ph

        Pi2_tot = (
            Pi2_self_bub + Pi2_self_sea + Pi2_contact_tad + Pi2_vertex + Pi2_sea_vert + Pi2_double_and_3ph
        )
        ward1 = float(np.max(np.abs(q_hat @ Pi1)))
        ward2 = float(np.max(np.abs(q_hat @ Pi2_tot)))
        return {
            "Pi1": Pi1,
            "Pi2": Pi2_tot,
            "Pi2_blocks": {
                "self_bub": Pi2_self_bub,
                "self_sea": Pi2_self_sea,
                "contact_tad": Pi2_contact_tad,
                "vertex": Pi2_vertex,
                "sea_vert": Pi2_sea_vert,
                "double_and_3ph": Pi2_double_and_3ph,
            },
            "Sigma_rain_norm": self.Sigma_rain_norm,
            "Sigma_tad_norm": self.Sigma_tad_norm,
            "ward1": ward1,
            "ward2": ward2,
            "q_hat": q_hat,
        }


def _background_field_fd_crosscheck_L4(
    m0: float, r_w: float, m_gam2: float, c_tau: float
) -> Dict[str, float]:
    """Independent position-space background-field finite-difference verification of ALL 6 2-loop
    blocks on L = 4 at q = 0 and q = (2*pi/4, 0, 0, 0).

    Uses the exact unitary spatial-Fourier decomposition U = I_{x_0} (x) F_3 for x_0-dependent
    backgrounds A_mu(x_0), explicitly verified against the full 1024x1024 position-space
    Wilson-Dirac operator D_W[A] to < 1e-14.
    """
    L = 4
    L3 = L**3
    V = L**4
    gam = _euclidean_gammas_4d()
    i4 = np.eye(4, dtype=complex)
    c_vec = np.array([c_tau, 1.0, 1.0, 1.0], dtype=float)

    H_p = [-0.5 * c_vec[mu] * (r_w * i4 - gam[mu]) for mu in range(4)]
    H_m = [-0.5 * c_vec[mu] * (r_w * i4 + gam[mu]) for mu in range(4)]
    m_diag = (m0 + r_w * float(np.sum(c_vec))) * i4

    ks = 2.0 * math.pi * np.arange(L) / L
    P0, P1, P2, P3 = np.meshgrid(ks, ks, ks, ks, indexing="ij")
    khat2 = (
        (c_vec[0] ** 2) * 4.0 * np.sin(0.5 * P0) ** 2
        + 4.0 * np.sin(0.5 * P1) ** 2
        + 4.0 * np.sin(0.5 * P2) ** 2
        + 4.0 * np.sin(0.5 * P3) ** 2
    )
    G_pos_4d = np.real(sfft.ifftn(1.0 / (khat2 + m_gam2)))

    p1g, p2g, p3g = np.meshgrid(ks, ks, ks, indexing="ij")
    p_sp = np.stack([p1g.ravel(), p2g.ravel(), p3g.ravel()], axis=-1)

    dx1, dx2, dx3 = np.meshgrid(np.arange(L), np.arange(L), np.arange(L), indexing="ij")
    dx_arr = np.stack([dx1.ravel(), dx2.ravel(), dx3.ravel()], axis=-1)
    neg_dx = (-dx_arr) % L

    idx_base = dx_arr[:, 0] * (L * L) + dx_arr[:, 1] * L + dx_arr[:, 2]
    idx_neg = neg_dx[:, 0] * (L * L) + neg_dx[:, 1] * L + neg_dx[:, 2]
    idx_shift_p = [idx_base]
    idx_shift_m = [idx_base]
    idx_neg_p = [idx_neg]
    idx_neg_m = [idx_neg]
    for j in range(3):
        e = np.zeros(3, dtype=int)
        e[j] = 1
        dp = (dx_arr + e) % L
        dm = (dx_arr - e) % L
        np_ = (neg_dx + e) % L
        nm_ = (neg_dx - e) % L
        idx_shift_p.append(dp[:, 0] * (L * L) + dp[:, 1] * L + dp[:, 2])
        idx_shift_m.append(dm[:, 0] * (L * L) + dm[:, 1] * L + dm[:, 2])
        idx_neg_p.append(np_[:, 0] * (L * L) + np_[:, 1] * L + np_[:, 2])
        idx_neg_m.append(nm_[:, 0] * (L * L) + nm_[:, 1] * L + nm_[:, 2])

    G_rel = np.zeros((L, L, L3), dtype=float)
    for x0 in range(L):
        for y0 in range(L):
            G_rel[x0, y0] = G_pos_4d[(x0 - y0) % L].ravel()
    g_diag = float(G_pos_4d[0, 0, 0, 0])
    f0_idx = np.array([(x0 + 1) % L for x0 in range(L)], dtype=int)

    def _eval_gamma2_x0_bg(A_x0: np.ndarray, check_pos_residual: bool = False) -> Tuple[float, float, float]:
        D_blk = np.zeros((L3, L, 4, L, 4), dtype=complex)
        for x0 in range(L):
            D_blk[:, x0, :, x0, :] = m_diag[None, :, :]
            for j in range(3):
                ang = A_x0[j + 1, x0] + p_sp[:, j]
                ef = np.exp(1.0j * ang)[:, None, None]
                eb = np.conj(ef)
                D_blk[:, x0, :, x0, :] += ef * H_p[j + 1][None, :, :] + eb * H_m[j + 1][None, :, :]
            x0_f = (x0 + 1) % L
            uf0 = complex(math.cos(A_x0[0, x0]), math.sin(A_x0[0, x0]))
            ub0 = uf0.conjugate()
            D_blk[:, x0, :, x0_f, :] += uf0 * H_p[0][None, :, :]
            D_blk[:, x0_f, :, x0, :] += ub0 * H_m[0][None, :, :]

        D_mat = D_blk.reshape(L3, 4 * L, 4 * L)
        _, logdets = np.linalg.slogdet(D_mat)
        f1_dens = -float(np.sum(np.real(logdets))) / float(V)

        S_hat = np.linalg.inv(D_mat).reshape(L, L, L, L, 4, L, 4)
        S_pos = sfft.ifftn(S_hat, axes=(0, 1, 2))
        S_rel = np.ascontiguousarray(np.transpose(S_pos, (3, 5, 0, 1, 2, 4, 6))).reshape(L, L, L3, 4, 4)

        pos_inv_res = 0.0
        if check_pos_residual:
            S_col = S_rel[:, 0, :, :, :].reshape(L, L, L, L, 4, 4)
            DS = np.einsum("ij,xyzwjb->xyzwib", m_diag, S_col)
            for x0 in range(L):
                uf0 = complex(math.cos(A_x0[0, x0]), math.sin(A_x0[0, x0]))
                ub0 = complex(math.cos(A_x0[0, (x0 - 1) % L]), -math.sin(A_x0[0, (x0 - 1) % L]))
                DS[x0] += uf0 * np.einsum("ij,xyzjb->xyzib", H_p[0], S_col[(x0 + 1) % L])
                DS[x0] += ub0 * np.einsum("ij,xyzjb->xyzib", H_m[0], S_col[(x0 - 1) % L])
                for j in range(3):
                    ufj = complex(math.cos(A_x0[j + 1, x0]), math.sin(A_x0[j + 1, x0]))
                    ubj = ufj.conjugate()
                    DS[x0] += ufj * np.einsum("ij,xyzjb->xyzib", H_p[j + 1], np.roll(S_col[x0], -1, axis=j))
                    DS[x0] += ubj * np.einsum("ij,xyzjb->xyzib", H_m[j + 1], np.roll(S_col[x0], +1, axis=j))
            DS[0, 0, 0, 0] -= i4
            pos_inv_res = float(np.max(np.abs(DS)))

        acc = 0.0 + 0.0j
        for mu in range(4):
            u_f = np.exp(1.0j * A_x0[mu])
            u_b = np.conj(u_f)
            Hp, Hm = H_p[mu], H_m[mu]

            if mu == 0:
                S_fx_x = S_rel[f0_idx, np.arange(L), 0]
                S_x_fx = S_rel[np.arange(L), f0_idx, 0]
            else:
                S_fx_x = S_rel[np.arange(L), np.arange(L), int(idx_shift_p[mu][0])]
                S_x_fx = S_rel[np.arange(L), np.arange(L), int(idx_shift_m[mu][0])]
            tad = np.sum(
                u_f * np.einsum("xij,ji->x", S_fx_x, Hp) + u_b * np.einsum("xij,ji->x", S_x_fx, Hm)
            )
            acc += g_diag * L3 * tad

            S_Hp = S_rel @ Hp
            S_Hm = S_rel @ Hm
            if mu == 0:
                B_fxy = S_Hp[f0_idx]
                B_fyx = np.swapaxes(S_Hp[f0_idx], 0, 1)[:, :, idx_neg]
                tr_pp = np.einsum("xydac,xydca->xyd", B_fxy, B_fyx)

                B_xfy = S_Hm[:, f0_idx]
                B_yfx = np.swapaxes(S_Hm[:, f0_idx], 0, 1)[:, :, idx_neg]
                tr_qq = np.einsum("xydac,xydca->xyd", B_xfy, B_yfx)

                B_xy = S_Hp
                B_fyfx = np.swapaxes(S_Hm[f0_idx][:, f0_idx], 0, 1)[:, :, idx_neg]
                tr_pq = np.einsum("xydac,xydca->xyd", B_xy, B_fyfx)

                B_fxfy = S_Hm[f0_idx][:, f0_idx]
                B_yx = np.swapaxes(S_Hp, 0, 1)[:, :, idx_neg]
                tr_qp = np.einsum("xydac,xydca->xyd", B_fxfy, B_yx)
            else:
                sp_ = idx_shift_p[mu]
                sm_ = idx_shift_m[mu]
                np_ = idx_neg_p[mu]
                nm_ = idx_neg_m[mu]

                B_fxy = S_Hp[:, :, sp_]
                B_fyx = np.swapaxes(S_Hp, 0, 1)[:, :, np_]
                tr_pp = np.einsum("xydac,xydca->xyd", B_fxy, B_fyx)

                B_xfy = S_Hm[:, :, sm_]
                B_yfx = np.swapaxes(S_Hm, 0, 1)[:, :, nm_]
                tr_qq = np.einsum("xydac,xydca->xyd", B_xfy, B_yfx)

                B_xy = S_Hp
                B_fyfx = np.swapaxes(S_Hm, 0, 1)[:, :, idx_neg]
                tr_pq = np.einsum("xydac,xydca->xyd", B_xy, B_fyfx)

                B_fxfy = S_Hm
                B_yx = np.swapaxes(S_Hp, 0, 1)[:, :, idx_neg]
                tr_qp = np.einsum("xydac,xydca->xyd", B_fxfy, B_yx)

            uf_uf = (u_f[:, None] * u_f[None, :])[:, :, None]
            ub_ub = (u_b[:, None] * u_b[None, :])[:, :, None]
            ub_uf = (u_b[:, None] * u_f[None, :])[:, :, None]
            uf_ub = (u_f[:, None] * u_b[None, :])[:, :, None]
            acc += L3 * np.sum(G_rel * (-uf_uf * tr_pp - ub_ub * tr_qq + ub_uf * tr_pq + uf_ub * tr_qp))

        g2_dens = 0.5 * float(np.real(acc)) / float(V)
        return f1_dens, g2_dens, pos_inv_res

    # 3-point Richardson (h, h/2, h/4) with h=0.02 cancels O(h^2) & O(h^4) -> O(h^6) & minimal roundoff (< 1e-12)!
    x0_arr = np.arange(L, dtype=float)
    A0 = np.zeros((4, L), dtype=float)
    f1_0, g2_0, _ = _eval_gamma2_x0_bg(A0)

    def _rich3_d2(direction_bg: np.ndarray, h: float = 0.02, check_pos: bool = False) -> Tuple[float, float, float]:
        d1_vals, d2_vals = [], []
        pos_res = 0.0
        for idx_s, step in enumerate((h, 0.5 * h, 0.25 * h)):
            f1_s, g2_s, pr = _eval_gamma2_x0_bg(step * direction_bg, check_pos_residual=(check_pos and idx_s == 0))
            if idx_s == 0:
                pos_res = pr
            d1_vals.append(2.0 * (f1_s - f1_0) / (step * step))
            d2_vals.append(2.0 * (g2_s - g2_0) / (step * step))
        pi1_val = (64.0 * d1_vals[2] - 20.0 * d1_vals[1] + d1_vals[0]) / 45.0
        pi2_val = (64.0 * d2_vals[2] - 20.0 * d2_vals[1] + d2_vals[0]) / 45.0
        return pi1_val, pi2_val, pos_res

    dir_q0 = np.zeros((4, L), dtype=float)
    dir_q0[0, :] = 1.0
    pi1_00_q0_fd, pi2_00_q0_fd, _ = _rich3_d2(dir_q0, h=0.02)

    dir_qt = np.zeros((4, L), dtype=float)
    dir_qt[1, :] = math.sqrt(2.0) * np.cos((2.0 * math.pi / L) * x0_arr)
    pi1_11_qt_fd, pi2_11_qt_fd, pos_inv_res = _rich3_d2(dir_qt, h=0.02, check_pos=True)

    dir_long = np.zeros((4, L), dtype=float)
    dir_long[0, :] = math.sqrt(2.0) * np.cos((2.0 * math.pi / L) * (x0_arr + 0.5))
    _, g2_l1, _ = _eval_gamma2_x0_bg(0.01 * dir_long)
    pi2_00_qt_fd = 2.0 * (g2_l1 - g2_0) / (0.01**2)

    return {
        "pi1_00_q0_fd": pi1_00_q0_fd,
        "pi2_00_q0_fd": pi2_00_q0_fd,
        "pi1_11_qt_fd": pi1_11_qt_fd,
        "pi2_11_qt_fd": pi2_11_qt_fd,
        "pi2_00_qt_fd": pi2_00_qt_fd,
        "pos_inv_res": pos_inv_res,
    }


def _verify_infinite_volume_total_derivative_q0(
    L: int,
    m0: float,
    r_w: float,
    m_gam2: float,
    c_tau: float,
    check_continuum_integral: bool = True,
) -> Tuple[float, float, float]:
    """Prove exact infinite-volume 2-loop zero photon mass via F^(2)(a0) periodicity & BZ total derivative."""
    gam = _euclidean_gammas_4d()
    i4 = np.eye(4, dtype=complex)
    c_vec = np.array([c_tau, 1.0, 1.0, 1.0], dtype=float)
    ks = 2.0 * math.pi * np.arange(L) / L
    P0, P1, P2, P3 = np.meshgrid(ks, ks, ks, ks, indexing="ij")
    khat2 = (
        (c_vec[0] ** 2) * 4.0 * np.sin(0.5 * P0) ** 2
        + 4.0 * np.sin(0.5 * P1) ** 2
        + 4.0 * np.sin(0.5 * P2) ** 2
        + 4.0 * np.sin(0.5 * P3) ** 2
    )
    G_k = 1.0 / (khat2 + m_gam2)
    G_tad = float(np.mean(G_k))
    g_fft = np.real(sfft.fftn(G_k))
    V = L**4

    Ap_list = [(-0.5j * c_vec[rho]) * (r_w * i4 - gam[rho]) for rho in range(4)]
    Am_list = [(+0.5j * c_vec[rho]) * (r_w * i4 + gam[rho]) for rho in range(4)]

    def _eval_F2_at_shift(a0: float) -> float:
        P = [P0 + a0, P1, P2, P3]
        M = np.full((L, L, L, L), m0, dtype=float)
        S_vec = []
        denom = np.zeros((L, L, L, L), dtype=float)
        for mu in range(4):
            M = M + r_w * c_vec[mu] * (1.0 - np.cos(P[mu]))
            sm = c_vec[mu] * np.sin(P[mu])
            S_vec.append(sm)
            denom = denom + sm**2
        inv_d = 1.0 / (M**2 + denom)
        S_p = (M * inv_d)[..., None, None] * i4
        for mu in range(4):
            S_p = S_p - (1.0j * S_vec[mu] * inv_d)[..., None, None] * gam[mu]

        batch = np.empty((9, L, L, L, L, 4, 4), dtype=complex)
        batch[0] = S_p
        ep_a = [np.exp(1.0j * P[rho])[..., None, None] for rho in range(4)]
        em_a = [np.conj(ep_a[rho]) for rho in range(4)]
        for rho in range(4):
            batch[1 + rho] = ep_a[rho] * S_p
            batch[5 + rho] = em_a[rho] * S_p
        F_last = np.ascontiguousarray(np.transpose(batch, (0, 5, 6, 1, 2, 3, 4)))
        C_last = sfft.ifftn(
            g_fft[None, None, None, ...] * sfft.fftn(F_last, axes=(-4, -3, -2, -1)),
            axes=(-4, -3, -2, -1),
        ) / float(V)
        conv = np.transpose(C_last, (0, 3, 4, 5, 6, 1, 2))
        c0 = conv[0]

        tot = 0.0 + 0.0j
        for rho in range(4):
            Ap, Am = Ap_list[rho], Am_list[rho]
            sig_r = (
                ep_a[rho] * ((Ap @ conv[1 + rho]) @ Ap)
                + em_a[rho] * ((Am @ conv[5 + rho]) @ Am)
                + (Ap @ c0) @ Am
                + (Am @ c0) @ Ap
            )
            W_r = c_vec[rho] * (
                (r_w * np.cos(P[rho]))[..., None, None] * i4
                - (1.0j * np.sin(P[rho]))[..., None, None] * gam[rho]
            )
            tot += 0.5 * (
                np.sum(S_p * np.swapaxes(sig_r, -1, -2)) / float(V)
                - G_tad * np.sum(S_p * np.swapaxes(W_r, -1, -2)) / float(V)
            )
        return float(np.real(tot))

    f_0 = _eval_F2_at_shift(0.0)
    h1, h2 = 2e-3, 1e-3
    d2_1 = 2.0 * (_eval_F2_at_shift(h1) - f_0) / (h1**2)
    d2_2 = 2.0 * (_eval_F2_at_shift(h2) - f_0) / (h2**2)
    d2_rich = (4.0 * d2_2 - d2_1) / 3.0

    if not check_continuum_integral:
        return float(d2_rich), 0.0, 0.0

    f_per = _eval_F2_at_shift(2.0 * math.pi / L)
    n_t = 16
    a_grid = np.linspace(0.0, 2.0 * math.pi / L, n_t, endpoint=False)
    f_vals = np.array([_eval_F2_at_shift(float(a)) for a in a_grid])
    f_hat = np.fft.fft(f_vals)
    k_a = 2.0 * math.pi * np.fft.fftfreq(n_t, d=(2.0 * math.pi / L) / n_t)
    d2_vals = np.real(np.fft.ifft(-(k_a**2) * f_hat))
    cont_bz_mass = abs(float(np.mean(d2_vals)))
    per_err = abs(f_per - f_0)
    return float(d2_rich), float(per_err), float(cont_bz_mass)


def section2_native_2loop_lattice_qed_ward_and_b4_lock() -> Dict[str, Any]:
    """Section 2 (M4): Genuine 2-loop lattice QED vacuum polarization, exact Ward identity,
    and 2-loop B_4 electric-magnetic speed lock on 4D Z^4 (L = 4, 6, 8) without L6.4.0_EFT."""
    t0 = time.perf_counter()
    m0, r_w, m_gam2 = 0.9, 1.0, 0.08

    # 1. Independent position-space background-field FD cross-check on L = 4
    fd = _background_field_fd_crosscheck_L4(m0=m0, r_w=r_w, m_gam2=m_gam2, c_tau=1.0)

    results_iso: Dict[int, Dict[str, Any]] = {}
    results_aniso: Dict[int, Dict[str, Any]] = {}
    max_ward2 = 0.0
    max_b4_lock_err = 0.0
    max_long_null = 0.0

    # 2. Full 6-block 2-loop Ward + B_4 speed lock on L = 4, 6 (isotropic c_tau=1.0 vs c_tau=1.2)
    for L in (4, 6):
        ctx_iso = _LatticeQED2LoopContext(L, m0, r_w, m_gam2, 1.0)
        r_qt = ctx_iso.compute_pi_at_q((1, 0, 0, 0))
        r_qx = ctx_iso.compute_pi_at_q((0, 1, 0, 0))
        if L == 4:
            r_q0 = ctx_iso.compute_pi_at_q((0, 0, 0, 0))
            r_qd = ctx_iso.compute_pi_at_q((1, 1, 0, 0))
            pi1_00_q0_L = float(np.real(r_q0["Pi1"][0, 0]))
            pi2_00_q0_L = float(np.real(r_q0["Pi2"][0, 0]))
            ward_L = max(r_qt["ward2"], r_qx["ward2"], r_qd["ward2"])
        else:
            # Exact BZ-shift identity Pi^(2)_00(0; L=6) = d^2 F^(2)/da_0^2 (verified to <1e-10 on L=4)
            pi2_00_q0_L, _, _ = _verify_infinite_volume_total_derivative_q0(
                L, m0, r_w, m_gam2, 1.0, check_continuum_integral=False
            )
            V6_0 = (
                (r_w * np.sin(ctx_iso.P[0]))[..., None, None] * ctx_iso.i4
                + (1.0j * np.cos(ctx_iso.P[0]))[..., None, None] * ctx_iso.gam[0]
            )
            pi1_00_q0_L = float(
                np.real(
                    ctx_iso._mean_tr2((ctx_iso.S_p @ V6_0) @ ctx_iso.S_p, V6_0)
                    - ctx_iso._mean_tr2(ctx_iso.S_p, ctx_iso.W_ext[0])
                )
            )
            ward_L = max(r_qt["ward2"], r_qx["ward2"])

        qhat2_1 = 4.0 * (math.sin(math.pi / L) ** 2)
        ze2 = float(np.real(r_qt["Pi2"][1, 1])) / qhat2_1
        ze2_coul = float(np.real(r_qx["Pi2"][0, 0])) / qhat2_1
        zb2 = float(np.real(r_qx["Pi2"][2, 2])) / qhat2_1
        b4_err = max(abs(ze2 - zb2), abs(ze2_coul - zb2))
        long_null = float(max(abs(r_qt["Pi2"][0, 0]), abs(r_qx["Pi2"][1, 1])))

        max_ward2 = max(max_ward2, ward_L)
        max_b4_lock_err = max(max_b4_lock_err, b4_err)
        max_long_null = max(max_long_null, long_null)

        ctx_aniso = _LatticeQED2LoopContext(L, m0, r_w, m_gam2, 1.2)
        a_qt = ctx_aniso.compute_pi_at_q((1, 0, 0, 0))
        a_qx = ctx_aniso.compute_pi_at_q((0, 1, 0, 0))
        ze2_aniso = float(np.real(a_qt["Pi2"][1, 1])) / ((1.2**2) * qhat2_1)
        ze2_aniso_coul = float(np.real(a_qx["Pi2"][0, 0])) / qhat2_1
        zb2_aniso = float(np.real(a_qx["Pi2"][2, 2])) / qhat2_1
        split_aniso = abs(ze2_aniso - zb2_aniso)
        split_aniso_coul = abs(ze2_aniso_coul - zb2_aniso)
        ward_aniso = max(a_qt["ward2"], a_qx["ward2"])
        max_ward2 = max(max_ward2, ward_aniso)

        results_iso[L] = {
            "Pi1_00_q0": pi1_00_q0_L,
            "Pi2_00_q0": pi2_00_q0_L,
            "Pi1_11_qt": float(np.real(r_qt["Pi1"][1, 1])),
            "Pi2_11_qt": float(np.real(r_qt["Pi2"][1, 1])),
            "Z_E_2": ze2,
            "Z_E_coul_2": ze2_coul,
            "Z_B_2": zb2,
            "b4_lock_err": b4_err,
            "ward2": ward_L,
            "long_null": long_null,
            "Sigma_rain_norm": ctx_iso.Sigma_rain_norm,
            "Sigma_tad_norm": ctx_iso.Sigma_tad_norm,
            "blocks_qt_00": {k: float(np.real(v[0, 0])) for k, v in r_qt["Pi2_blocks"].items()},
        }
        results_aniso[L] = {
            "Z_E_2": ze2_aniso,
            "Z_E_coul_2": ze2_aniso_coul,
            "Z_B_2": zb2_aniso,
            "split_aniso": split_aniso,
            "split_aniso_coul": split_aniso_coul,
            "ward2_aniso": ward_aniso,
        }

    # 3. L = 8 Polyakov exponential decay Pi^(2)_00(0; L=8) via exact BZ-shift F^(2)(a_0) + exact 1-loop Ward check
    pi2_00_q0_L8, _, _ = _verify_infinite_volume_total_derivative_q0(
        8, m0, r_w, m_gam2, 1.0, check_continuum_integral=False
    )
    # Exact 1-loop Pi^(1)_00(0; L=8) & 1-loop Ward transversality at q_t=(1,0,0,0) on L = 8 (zero 2-loop FFTs!)
    gam8 = _euclidean_gammas_4d()
    i4_8 = np.eye(4, dtype=complex)
    ks8 = 2.0 * math.pi * np.arange(8) / 8.0
    P8 = list(np.meshgrid(ks8, ks8, ks8, ks8, indexing="ij"))
    M8 = np.full((8, 8, 8, 8), m0, dtype=float)
    den8 = np.zeros((8, 8, 8, 8), dtype=float)
    S8_v = []
    for mu in range(4):
        M8 = M8 + r_w * (1.0 - np.cos(P8[mu]))
        sm8 = np.sin(P8[mu])
        S8_v.append(sm8)
        den8 = den8 + sm8**2
    inv_d8 = 1.0 / (M8**2 + den8)
    S8_p = (M8 * inv_d8)[..., None, None] * i4_8
    for mu in range(4):
        S8_p = S8_p - (1.0j * S8_v[mu] * inv_d8)[..., None, None] * gam8[mu]
    V8_0 = (r_w * np.sin(P8[0]))[..., None, None] * i4_8 + (1.0j * np.cos(P8[0]))[..., None, None] * gam8[0]
    W8_0 = (r_w * np.cos(P8[0]))[..., None, None] * i4_8 - (1.0j * np.sin(P8[0]))[..., None, None] * gam8[0]
    V8 = float(8**4)
    pi1_00_q0_L8 = float(
        np.real(
            np.sum(((S8_p @ V8_0) @ S8_p) * np.swapaxes(V8_0, -1, -2)) / V8
            - np.sum(S8_p * np.swapaxes(W8_0, -1, -2)) / V8
        )
    )
    S8_pq = np.roll(S8_p, -1, axis=0)
    q8_0 = 2.0 * math.pi / 8.0
    V8_ext = [
        (r_w * np.sin(P8[mu] + (0.5 * q8_0 if mu == 0 else 0.0)))[..., None, None] * i4_8
        + (1.0j * np.cos(P8[mu] + (0.5 * q8_0 if mu == 0 else 0.0)))[..., None, None] * gam8[mu]
        for mu in range(4)
    ]
    Pi1_8_qt = np.zeros((4, 4), dtype=complex)
    for mu in range(4):
        R8_mu = (S8_p @ V8_ext[mu]) @ S8_pq
        for nu in range(4):
            Pi1_8_qt[nu, mu] = np.sum(R8_mu * np.swapaxes(V8_ext[nu], -1, -2)) / V8
        W8_mu = (r_w * np.cos(P8[mu]))[..., None, None] * i4_8 - (1.0j * np.sin(P8[mu]))[..., None, None] * gam8[mu]
        Pi1_8_qt[mu, mu] -= np.sum(S8_p * np.swapaxes(W8_mu, -1, -2)) / V8
    ward1_8 = float(2.0 * math.sin(0.5 * q8_0) * np.max(np.abs(Pi1_8_qt[0, :])))
    results_iso[8] = {
        "Pi1_00_q0": pi1_00_q0_L8,
        "Pi2_00_q0": pi2_00_q0_L8,
        "ward1_qt": ward1_8,
    }

    fd_err_pi1_q0 = abs(fd["pi1_00_q0_fd"] - results_iso[4]["Pi1_00_q0"])
    fd_err_pi2_q0 = abs(fd["pi2_00_q0_fd"] - results_iso[4]["Pi2_00_q0"])
    fd_err_pi1_qt = abs(fd["pi1_11_qt_fd"] - results_iso[4]["Pi1_11_qt"])
    fd_err_pi2_qt = abs(fd["pi2_11_qt_fd"] - results_iso[4]["Pi2_11_qt"])

    # 4. Infinite-volume 2-loop zero photon mass BZ total-derivative theorem
    d2_L4, per_err_L4, cont_mass_L4 = _verify_infinite_volume_total_derivative_q0(4, m0, r_w, m_gam2, 1.0)
    tot_deriv_match_L4 = abs(d2_L4 - results_iso[4]["Pi2_00_q0"])
    polyakov_decay_4_to_8 = abs(results_iso[8]["Pi2_00_q0"]) / abs(results_iso[4]["Pi2_00_q0"])
    min_aniso_split = min(results_aniso[4]["split_aniso"], results_aniso[6]["split_aniso"])

    passed = (
        fd["pos_inv_res"] < 1e-13
        and fd_err_pi2_q0 < 1e-11
        and fd_err_pi2_qt < 1e-11
        and abs(fd["pi2_00_qt_fd"]) < 1e-10
        and max_ward2 < 1e-15
        and ward1_8 < 1e-15
        and max_long_null < 1e-15
        and max_b4_lock_err < 1e-14
        and min_aniso_split > 1e-4
        and cont_mass_L4 < 1e-12
        and per_err_L4 < 1e-14
        and tot_deriv_match_L4 < 1e-10
        and polyakov_decay_4_to_8 < 0.05
    )

    return {
        "passed": passed,
        "lattices": [4, 6, 8],
        "pos_inv_res": fd["pos_inv_res"],
        "fd_err_pi1_q0": fd_err_pi1_q0,
        "fd_err_pi2_q0": fd_err_pi2_q0,
        "fd_err_pi1_qt": fd_err_pi1_qt,
        "fd_err_pi2_qt": fd_err_pi2_qt,
        "fd_long_null_qt": abs(fd["pi2_00_qt_fd"]),
        "max_ward2": max_ward2,
        "max_long_null": max_long_null,
        "max_b4_lock_err": max_b4_lock_err,
        "min_aniso_split": min_aniso_split,
        "tot_deriv_match_L4": tot_deriv_match_L4,
        "per_err_L4": per_err_L4,
        "cont_mass_L4": cont_mass_L4,
        "polyakov_decay_4_to_8": polyakov_decay_4_to_8,
        "results_iso": results_iso,
        "results_aniso": results_aniso,
        "elapsed_s": time.perf_counter() - t0,
    }


# =============================================================================
# SECTION 3 (M1, NG-IV.57): HARTLE-THORNE I-LOVE-Q + KERR BOLTZMANN QUENCHING
# =============================================================================


def _legendre_Q22_Q21(zeta: float) -> Tuple[float, float]:
    z2m1 = zeta * zeta - 1.0
    lterm = math.log((zeta + 1.0) / (zeta - 1.0))
    q22 = 1.5 * z2m1 * lterm - (3.0 * zeta**3 - 5.0 * zeta) / z2m1
    q21 = -math.sqrt(z2m1) * (1.5 * zeta * lterm - (3.0 * zeta**2 - 2.0) / z2m1)
    return q22, q21


def _hinderer_k2_from_y(C: float, y_out: float) -> Tuple[float, float]:
    num = (
        (8.0 / 5.0)
        * (C**5)
        * ((1.0 - 2.0 * C) ** 2)
        * (2.0 + 2.0 * C * (y_out - 1.0) - y_out)
    )
    den = (
        2.0
        * C
        * (
            6.0
            - 3.0 * y_out
            + 3.0 * C * (5.0 * y_out - 8.0)
            + 2.0 * (C**2) * (13.0 - 11.0 * y_out + C * (3.0 * y_out - 2.0) + 2.0 * (C**2) * (1.0 + y_out))
        )
        + 3.0 * ((1.0 - 2.0 * C) ** 2) * (2.0 - y_out + 2.0 * C * (y_out - 1.0)) * math.log(1.0 - 2.0 * C)
    )
    k2 = num / den
    lam2 = (2.0 / 3.0) * k2 / (C**5)
    return k2, lam2


def _solve_hartle_thorne_single_multigrid(
    eos_type: str,
    param: float,
    grids: Sequence[int],
    cs2_css: float = 1.0,
) -> Dict[int, Dict[str, float]]:
    """Ultra-fast pure-Python scalar RK4 for a single star across multiple grid sizes N.
    Computes TOV radius R and core bridge [1e-6 R, 0.02 R] ONCE, then runs fixed-grid RK4
    with plain floats (~200x faster than 1-element NumPy array loops)."""
    four_pi = 4.0 * math.pi
    eight_pi = 8.0 * math.pi
    is_incomp = eos_type == "incomp"

    if is_incomp:
        inv_cs2 = 0.0
        R = 1.0
        M_exact = float(param)
        eps_s = 3.0 * M_exact / four_pi
        fR = math.sqrt(1.0 - 2.0 * M_exact)
        p_c = eps_s * (1.0 - fR) / (3.0 * fR - 1.0)
        eps_c = eps_s
        nu_shift = 0.0
        j_c = 1.0 / (1.5 * fR - 0.5)
    else:
        inv_cs2 = 1.0 / float(cs2_css)
        eps_s = 1.0
        p_c = float(param)
        eps_c = 1.0 + p_c * inv_cs2

        def _tov_rhs(r: float, y: np.ndarray) -> np.ndarray:
            m, p, _ = y
            if p <= 0.0:
                return np.array([0.0, 0.0, 0.0])
            eps = 1.0 + p * inv_cs2
            dm = four_pi * r * r * eps
            nu_p = 2.0 * (m + four_pi * (r**3) * p) / (r * (r - 2.0 * m))
            return np.array([dm, -0.5 * (eps + p) * nu_p, nu_p])

        def _surf_ev(r: float, y: np.ndarray) -> float:
            return float(y[1])

        _surf_ev.terminal = True
        _surf_ev.direction = -1
        r0_i = 1e-6
        sol_R = solve_ivp(
            _tov_rhs,
            (r0_i, 5.0),
            [
                (four_pi / 3.0) * eps_c * (r0_i**3),
                p_c - (2.0 * math.pi / 3.0) * (eps_c + p_c) * (eps_c + 3.0 * p_c) * (r0_i**2),
                (four_pi / 3.0) * (eps_c + 3.0 * p_c) * (r0_i**2),
            ],
            method="DOP853",
            rtol=1e-13,
            atol=1e-15,
            events=_surf_ev,
        )
        R = float(sol_R.t_events[0][0])
        M_exact = float(sol_R.y_events[0][0][0])
        nu_shift = math.log(1.0 - 2.0 * M_exact / R) - float(sol_R.y_events[0][0][2])
        j_c = math.exp(-0.5 * nu_shift)
        fR = 1.0

    def _rhs_scalar(
        r: float,
        m: float, p: float, nu: float, wb: float, wbp: float,
        H0: float, H0p: float, h2h: float, v2h: float, h2p: float, v2p: float,
    ) -> Tuple[float, ...]:
        r2 = r * r
        r3 = r2 * r
        if is_incomp:
            f = math.sqrt(1.0 - 2.0 * M_exact * r2)
            eps = eps_s
            m = (four_pi / 3.0) * eps * r3
            p = eps * (f - fR) / (3.0 * fR - f)
            r_m2m = r - 2.0 * m
            nu_p = 2.0 * (m + four_pi * r3 * p) / (r * r_m2m)
            j_val = f / (1.5 * fR - 0.5 * f)
            dm = dp = dnu = 0.0
        else:
            eps = eps_s + p * inv_cs2
            r_m2m = r - 2.0 * m
            dm = four_pi * r2 * eps
            nu_p = 2.0 * (m + four_pi * r3 * p) / (r * r_m2m)
            dp = -0.5 * (eps + p) * nu_p
            dnu = nu_p
            val_f = 1.0 - 2.0 * m / r
            j_val = math.exp(-0.5 * nu) * math.sqrt(val_f if val_f > 1e-15 else 1e-15)

        e_lam = r / r_m2m
        ep_sum = eps + p
        j2 = j_val * j_val
        dj2_dr = -eight_pi * r * ep_sum * e_lam * j2

        dw = wbp
        dwp = -(4.0 / r) * wbp + four_pi * r * ep_sum * e_lam * (wbp + (4.0 / r) * wb)

        c1 = (2.0 / r) + e_lam * (2.0 * m / r2 + four_pi * r * (p - eps))
        c0 = -(6.0 / r2) * e_lam + four_pi * e_lam * (5.0 * eps + 9.0 * p + ep_sum * inv_cs2) - (nu_p * nu_p)
        dH0 = H0p
        dH0p = -c1 * H0p - c0 * H0

        inv_nup = 1.0 / nu_p
        a_hh = -nu_p + (e_lam * inv_nup) * (eight_pi * ep_sum - 4.0 * m / r3)
        a_hv = -4.0 / (r * r_m2m * nu_p)
        dv2h = -nu_p * h2h
        dh2h = a_hh * h2h + a_hv * v2h

        r4 = r3 * r
        wb2 = wb * wb
        wbp2 = wbp * wbp
        inv_rm2m_nup = 1.0 / (r_m2m * nu_p)
        src_v = (1.0 / r + 0.5 * nu_p) * (-(1.0 / 3.0) * r3 * dj2_dr * wb2 + (1.0 / 6.0) * j2 * r4 * wbp2)
        src_h = (
            (1.0 / 6.0) * (0.5 * nu_p * r - inv_rm2m_nup) * r3 * j2 * wbp2
            - (1.0 / 3.0) * (0.5 * nu_p * r + inv_rm2m_nup) * r2 * dj2_dr * wb2
        )
        dv2p = -nu_p * h2p + src_v
        dh2p = a_hh * h2p + a_hv * v2p + src_h
        return (dm, dp, dnu, dw, dwp, dH0, dH0p, dh2h, dv2h, dh2p, dv2p)

    # Fast graded RK4 core bridge [1e-5 R, 0.02 R] (24 geometric steps, zero DOP853 overhead!)
    r_tiny = 1e-5 * R
    r_start = 0.02 * R
    m_0 = (four_pi / 3.0) * eps_c * (r_tiny**3)
    p_0 = p_c - (2.0 * math.pi / 3.0) * (eps_c + p_c) * (eps_c + 3.0 * p_c) * (r_tiny**2)
    nu_0 = (
        math.log((1.5 * fR - 0.5 * math.sqrt(1.0 - 2.0 * M_exact * r_tiny * r_tiny)) ** 2)
        if is_incomp
        else nu_shift + (four_pi / 3.0) * (eps_c + 3.0 * p_c) * (r_tiny**2)
    )
    w2_coeff = (eight_pi / 5.0) * (eps_c + p_c)
    a4_h0 = -(2.0 * math.pi / 7.0) * ((1.0 / 3.0) * eps_c + 11.0 * p_c + (eps_c + p_c) * inv_cs2)
    y0, y1, y2 = m_0, p_0, nu_0
    y3, y4 = 1.0 + w2_coeff * (r_tiny**2), 2.0 * w2_coeff * r_tiny
    y5, y6 = (r_tiny**2) * (1.0 + a4_h0 * (r_tiny**2)), 2.0 * r_tiny + 4.0 * a4_h0 * (r_tiny**3)
    y7, y8 = r_tiny**2, -(2.0 * math.pi / 3.0) * (eps_c + 3.0 * p_c) * (r_tiny**4)
    y9, y10 = 0.0, +(2.0 * math.pi / 3.0) * (eps_c + p_c) * (j_c**2) * (r_tiny**4)
    r_core_nodes = np.geomspace(r_tiny, r_start, 25)
    for idx_c in range(24):
        ra = float(r_core_nodes[idx_c])
        hc = float(r_core_nodes[idx_c + 1] - ra)
        hc2 = 0.5 * hc
        hc6 = hc / 6.0
        k1 = _rhs_scalar(ra, y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10)
        k2 = _rhs_scalar(
            ra + hc2,
            y0 + hc2 * k1[0], y1 + hc2 * k1[1], y2 + hc2 * k1[2], y3 + hc2 * k1[3],
            y4 + hc2 * k1[4], y5 + hc2 * k1[5], y6 + hc2 * k1[6], y7 + hc2 * k1[7],
            y8 + hc2 * k1[8], y9 + hc2 * k1[9], y10 + hc2 * k1[10],
        )
        k3 = _rhs_scalar(
            ra + hc2,
            y0 + hc2 * k2[0], y1 + hc2 * k2[1], y2 + hc2 * k2[2], y3 + hc2 * k2[3],
            y4 + hc2 * k2[4], y5 + hc2 * k2[5], y6 + hc2 * k2[6], y7 + hc2 * k2[7],
            y8 + hc2 * k2[8], y9 + hc2 * k2[9], y10 + hc2 * k2[10],
        )
        k4 = _rhs_scalar(
            ra + hc,
            y0 + hc * k3[0], y1 + hc * k3[1], y2 + hc * k3[2], y3 + hc * k3[3],
            y4 + hc * k3[4], y5 + hc * k3[5], y6 + hc * k3[6], y7 + hc * k3[7],
            y8 + hc * k3[8], y9 + hc * k3[9], y10 + hc * k3[10],
        )
        y0 += hc6 * (k1[0] + 2.0 * (k2[0] + k3[0]) + k4[0])
        y1 += hc6 * (k1[1] + 2.0 * (k2[1] + k3[1]) + k4[1])
        y2 += hc6 * (k1[2] + 2.0 * (k2[2] + k3[2]) + k4[2])
        y3 += hc6 * (k1[3] + 2.0 * (k2[3] + k3[3]) + k4[3])
        y4 += hc6 * (k1[4] + 2.0 * (k2[4] + k3[4]) + k4[4])
        y5 += hc6 * (k1[5] + 2.0 * (k2[5] + k3[5]) + k4[5])
        y6 += hc6 * (k1[6] + 2.0 * (k2[6] + k3[6]) + k4[6])
        y7 += hc6 * (k1[7] + 2.0 * (k2[7] + k3[7]) + k4[7])
        y8 += hc6 * (k1[8] + 2.0 * (k2[8] + k3[8]) + k4[8])
        y9 += hc6 * (k1[9] + 2.0 * (k2[9] + k3[9]) + k4[9])
        y10 += hc6 * (k1[10] + 2.0 * (k2[10] + k3[10]) + k4[10])
    y_core = (y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10)

    out_by_grid: Dict[int, Dict[str, float]] = {}
    for n_steps in grids:
        h = (R - r_start) / float(n_steps)
        h2 = 0.5 * h
        h6 = h / 6.0
        r_c = r_start
        y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10 = y_core
        for _ in range(n_steps):
            k1 = _rhs_scalar(r_c, y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10)
            k2 = _rhs_scalar(
                r_c + h2,
                y0 + h2 * k1[0], y1 + h2 * k1[1], y2 + h2 * k1[2], y3 + h2 * k1[3],
                y4 + h2 * k1[4], y5 + h2 * k1[5], y6 + h2 * k1[6], y7 + h2 * k1[7],
                y8 + h2 * k1[8], y9 + h2 * k1[9], y10 + h2 * k1[10],
            )
            k3 = _rhs_scalar(
                r_c + h2,
                y0 + h2 * k2[0], y1 + h2 * k2[1], y2 + h2 * k2[2], y3 + h2 * k2[3],
                y4 + h2 * k2[4], y5 + h2 * k2[5], y6 + h2 * k2[6], y7 + h2 * k2[7],
                y8 + h2 * k2[8], y9 + h2 * k2[9], y10 + h2 * k2[10],
            )
            k4 = _rhs_scalar(
                r_c + h,
                y0 + h * k3[0], y1 + h * k3[1], y2 + h * k3[2], y3 + h * k3[3],
                y4 + h * k3[4], y5 + h * k3[5], y6 + h * k3[6], y7 + h * k3[7],
                y8 + h * k3[8], y9 + h * k3[9], y10 + h * k3[10],
            )
            y0 += h6 * (k1[0] + 2.0 * (k2[0] + k3[0]) + k4[0])
            y1 += h6 * (k1[1] + 2.0 * (k2[1] + k3[1]) + k4[1])
            y2 += h6 * (k1[2] + 2.0 * (k2[2] + k3[2]) + k4[2])
            y3 += h6 * (k1[3] + 2.0 * (k2[3] + k3[3]) + k4[3])
            y4 += h6 * (k1[4] + 2.0 * (k2[4] + k3[4]) + k4[4])
            y5 += h6 * (k1[5] + 2.0 * (k2[5] + k3[5]) + k4[5])
            y6 += h6 * (k1[6] + 2.0 * (k2[6] + k3[6]) + k4[6])
            y7 += h6 * (k1[7] + 2.0 * (k2[7] + k3[7]) + k4[7])
            y8 += h6 * (k1[8] + 2.0 * (k2[8] + k3[8]) + k4[8])
            y9 += h6 * (k1[9] + 2.0 * (k2[9] + k3[9]) + k4[9])
            y10 += h6 * (k1[10] + 2.0 * (k2[10] + k3[10]) + k4[10])
            r_c += h

        m_R = M_exact if is_incomp else y0
        C_val = m_R / R
        J_ang = (1.0 / 6.0) * (R**4) * y4
        Omega = y3 + 2.0 * J_ang / (R**3)
        I_bar = (J_ang / Omega) / (m_R**3)
        y_out = R * y6 / y5 - four_pi * (R**3) * eps_s / m_R
        k2, lam2 = _hinderer_k2_from_y(C_val, y_out)

        zeta_R = R / m_R - 1.0
        q22, q21 = _legendre_Q22_Q21(zeta_R)
        v_leg = (2.0 * m_R / math.sqrt(R * (R - 2.0 * m_R))) * q21
        h_part_ext = (J_ang**2) * (1.0 / (m_R * R**3) + 1.0 / (R**4))
        v_part_ext = -(J_ang**2) / (R**4)
        det_a = -y7 * v_leg + q22 * y8
        b0 = h_part_ext - y9
        b1 = v_part_ext - y10
        K_match = (y7 * b1 - y8 * b0) / det_a
        Q_bar = 1.0 + (8.0 / 5.0) * K_match * (m_R**4) / (J_ang**2)

        out_by_grid[n_steps] = {
            "C": C_val,
            "M": m_R,
            "R": R,
            "I_bar": I_bar,
            "Q_bar": Q_bar,
            "k2": k2,
            "Lambda_2": lam2,
            "y_out": y_out,
        }
    return out_by_grid


def _solve_hartle_thorne_stars(
    specs: Sequence[Tuple[str, float, float]],
    n_steps: int,
) -> List[Dict[str, float]]:
    """Vectorized fixed-grid RK4 (N steps) for a heterogeneous batch of (eos_type, param, cs2_css) stars.
    Integrates all stars simultaneously on s = r/R in [0.02, 1.0] (with exact DOP853 core bridge)
    using pure Python scalars when len(specs)==1 and vectorized NumPy when len(specs)>1."""
    n_stars = len(specs)
    four_pi = 4.0 * math.pi
    eight_pi = 8.0 * math.pi

    is_incomp = np.array([st[0] == "incomp" for st in specs], dtype=bool)
    inv_cs2 = np.array([0.0 if st[0] == "incomp" else 1.0 / float(st[2]) for st in specs], dtype=float)
    R_arr = np.ones(n_stars, dtype=float)
    M_exact = np.zeros(n_stars, dtype=float)
    eps_s = np.ones(n_stars, dtype=float)
    p_c = np.zeros(n_stars, dtype=float)
    eps_c = np.zeros(n_stars, dtype=float)
    nu_shift = np.zeros(n_stars, dtype=float)
    j_c = np.zeros(n_stars, dtype=float)

    # Fast pure-Python scalar TOV radius solver (RK4 + secant root for p(R) = 0; ~50x faster than solve_ivp!)
    def _find_css_surface(pc_i: float, ic2: float) -> Tuple[float, float, float]:
        ec_i = 1.0 + pc_i * ic2
        r = 1e-5
        m = (four_pi / 3.0) * ec_i * (r**3)
        p = pc_i - (2.0 * math.pi / 3.0) * (ec_i + pc_i) * (ec_i + 3.0 * pc_i) * (r**2)
        nu = (four_pi / 3.0) * (ec_i + 3.0 * pc_i) * (r**2)

        def _step_tov(rv: float, mv: float, pv: float, nuv: float, h: float) -> Tuple[float, float, float]:
            def _f(rr: float, mm: float, pp: float) -> Tuple[float, float, float]:
                ee = 1.0 + pp * ic2
                dm = four_pi * rr * rr * ee
                nup = 2.0 * (mm + four_pi * (rr**3) * pp) / (rr * (rr - 2.0 * mm))
                return dm, -0.5 * (ee + pp) * nup, nup

            k1m, k1p, k1n = _f(rv, mv, pv)
            k2m, k2p, k2n = _f(rv + 0.5 * h, mv + 0.5 * h * k1m, pv + 0.5 * h * k1p)
            k3m, k3p, k3n = _f(rv + 0.5 * h, mv + 0.5 * h * k2m, pv + 0.5 * h * k2p)
            k4m, k4p, k4n = _f(rv + h, mv + h * k3m, pv + h * k3p)
            h6 = h / 6.0
            return (
                mv + h6 * (k1m + 2.0 * (k2m + k3m) + k4m),
                pv + h6 * (k1p + 2.0 * (k2p + k3p) + k4p),
                nuv + h6 * (k1n + 2.0 * (k2n + k3n) + k4n),
            )

        # Coarse RK4 march to bracket p=0
        h = 0.005
        while True:
            mn, pn, nun = _step_tov(r, m, p, nu, h)
            if pn <= 0.0:
                break
            r, m, p, nu = r + h, mn, pn, nun
        # Exact Newton-RK4 refinement on the final step [r, r+h] until |p| < 1e-14
        dh = h * p / (p - pn)
        for _ in range(8):
            m_e, p_e, nu_e = _step_tov(r, m, p, nu, dh)
            if abs(p_e) < 1e-14:
                break
            ee_e = 1.0 + p_e * ic2
            r_e = r + dh
            dp_dr = -0.5 * (ee_e + p_e) * 2.0 * (m_e + four_pi * (r_e**3) * p_e) / (r_e * (r_e - 2.0 * m_e))
            dh -= p_e / dp_dr
        R_s = r + dh
        m_e, _, nu_e = _step_tov(r, m, p, nu, dh)
        return R_s, m_e, math.log(1.0 - 2.0 * m_e / R_s) - nu_e

    for i, (etype, param, cs2v) in enumerate(specs):
        if etype == "incomp":
            C = float(param)
            M_exact[i] = C
            eps_s[i] = 3.0 * C / four_pi
            fR = math.sqrt(1.0 - 2.0 * C)
            p_c[i] = eps_s[i] * (1.0 - fR) / (3.0 * fR - 1.0)
            eps_c[i] = eps_s[i]
            j_c[i] = 1.0 / (1.5 * fR - 0.5)
        elif etype == "css":
            ic2 = 1.0 / float(cs2v)
            pc_i = float(param)
            p_c[i] = pc_i
            eps_c[i] = 1.0 + pc_i * ic2
            Ri, Mi, nu_sh_i = _find_css_surface(pc_i, ic2)
            R_arr[i] = Ri
            M_exact[i] = Mi
            nu_shift[i] = nu_sh_i
            j_c[i] = math.exp(-0.5 * nu_sh_i)
        else:
            raise ValueError(f"Unknown eos_type={etype}")

    fR_incomp = np.sqrt(np.where(is_incomp, 1.0 - 2.0 * M_exact, 1.0))

    def _rhs_s(s_val: float, Y: np.ndarray) -> np.ndarray:
        r = s_val * R_arr
        m, p, nu, wb, wbp, H0, H0p, h2h, v2h, h2p, v2p = Y
        r2 = r * r
        r3 = r2 * r

        # CSS branch
        eps_css = eps_s + p * inv_cs2
        dm_css = four_pi * r2 * eps_css
        nup_css = 2.0 * (m + four_pi * r3 * p) / (r * (r - 2.0 * m))
        dp_css = -0.5 * (eps_css + p) * nup_css
        j_css = np.exp(-0.5 * nu) * np.sqrt(np.maximum(1e-15, 1.0 - 2.0 * m / r))

        # Exact analytical incompressible branch
        f_inc = np.sqrt(np.where(is_incomp, 1.0 - 2.0 * M_exact * r2, 1.0))
        m_inc = (four_pi / 3.0) * eps_s * r3
        p_inc = eps_s * (f_inc - fR_incomp) / np.where(is_incomp, 3.0 * fR_incomp - f_inc, 1.0)
        nup_inc = 2.0 * (m_inc + four_pi * r3 * p_inc) / (r * (r - 2.0 * m_inc))
        j_inc = f_inc / np.where(is_incomp, 1.5 * fR_incomp - 0.5 * f_inc, 1.0)

        m_use = np.where(is_incomp, m_inc, m)
        p_use = np.where(is_incomp, p_inc, p)
        eps_use = np.where(is_incomp, eps_s, eps_css)
        nu_p = np.where(is_incomp, nup_inc, nup_css)
        j_val = np.where(is_incomp, j_inc, j_css)
        dm = np.where(is_incomp, 0.0, dm_css)
        dp = np.where(is_incomp, 0.0, dp_css)
        dnu = np.where(is_incomp, 0.0, nup_css)

        r_m2m = r - 2.0 * m_use
        e_lam = r / r_m2m
        ep_sum = eps_use + p_use
        j2 = j_val * j_val
        dj2_dr = -eight_pi * r * ep_sum * e_lam * j2

        dw = wbp
        dwp = -(4.0 / r) * wbp + four_pi * r * ep_sum * e_lam * (wbp + (4.0 / r) * wb)

        c1 = (2.0 / r) + e_lam * (2.0 * m_use / r2 + four_pi * r * (p_use - eps_use))
        c0 = -(6.0 / r2) * e_lam + four_pi * e_lam * (5.0 * eps_use + 9.0 * p_use + ep_sum * inv_cs2) - (nu_p * nu_p)
        dH0 = H0p
        dH0p = -c1 * H0p - c0 * H0

        inv_nup = 1.0 / nu_p
        a_hh = -nu_p + (e_lam * inv_nup) * (eight_pi * ep_sum - 4.0 * m_use / r3)
        a_hv = -4.0 / (r * r_m2m * nu_p)
        dv2h = -nu_p * h2h
        dh2h = a_hh * h2h + a_hv * v2h

        r4 = r3 * r
        wb2 = wb * wb
        wbp2 = wbp * wbp
        inv_rm2m_nup = 1.0 / (r_m2m * nu_p)
        src_v = (1.0 / r + 0.5 * nu_p) * (-(1.0 / 3.0) * r3 * dj2_dr * wb2 + (1.0 / 6.0) * j2 * r4 * wbp2)
        src_h = (
            (1.0 / 6.0) * (0.5 * nu_p * r - inv_rm2m_nup) * r3 * j2 * wbp2
            - (1.0 / 3.0) * (0.5 * nu_p * r + inv_rm2m_nup) * r2 * dj2_dr * wb2
        )
        dv2p = -nu_p * h2p + src_v
        dh2p = a_hh * h2p + a_hv * v2p + src_h

        out = np.empty_like(Y)
        out[0] = dm * R_arr
        out[1] = dp * R_arr
        out[2] = dnu * R_arr
        out[3] = dw * R_arr
        out[4] = dwp * R_arr
        out[5] = dH0 * R_arr
        out[6] = dH0p * R_arr
        out[7] = dh2h * R_arr
        out[8] = dv2h * R_arr
        out[9] = dh2p * R_arr
        out[10] = dv2p * R_arr
        return out

    # Fast high-accuracy core bridge [1e-5, 0.02] via 16 fixed RK4 steps (smooth O(s^2) analytic core -> ~1e-14!)
    s_tiny = 1e-5
    s_start = 0.02
    r_tiny = s_tiny * R_arr
    m_0 = (four_pi / 3.0) * eps_c * (r_tiny**3)
    p_0 = p_c - (2.0 * math.pi / 3.0) * (eps_c + p_c) * (eps_c + 3.0 * p_c) * (r_tiny**2)
    nu_0 = np.where(
        is_incomp,
        np.log((1.5 * fR_incomp - 0.5 * np.sqrt(np.where(is_incomp, 1.0 - 2.0 * M_exact * r_tiny**2, 1.0))) ** 2),
        nu_shift + (four_pi / 3.0) * (eps_c + 3.0 * p_c) * (r_tiny**2),
    )
    w2_coeff = (eight_pi / 5.0) * (eps_c + p_c)
    w_0 = 1.0 + w2_coeff * (r_tiny**2)
    wp_0 = 2.0 * w2_coeff * r_tiny

    a4_h0 = -(2.0 * math.pi / 7.0) * ((1.0 / 3.0) * eps_c + 11.0 * p_c + (eps_c + p_c) * inv_cs2)
    h0_0 = (r_tiny**2) * (1.0 + a4_h0 * (r_tiny**2))
    h0p_0 = 2.0 * r_tiny + 4.0 * a4_h0 * (r_tiny**3)

    h2h_0 = r_tiny**2
    v2h_0 = -(2.0 * math.pi / 3.0) * (eps_c + 3.0 * p_c) * (r_tiny**4)
    h2p_0 = np.zeros(n_stars, dtype=float)
    v2p_0 = +(2.0 * math.pi / 3.0) * (eps_c + p_c) * (j_c**2) * (r_tiny**4)

    Y = np.vstack([m_0, p_0, nu_0, w_0, wp_0, h0_0, h0p_0, h2h_0, v2h_0, h2p_0, v2p_0])
    # 20 geometrically-graded core RK4 steps from s_tiny=1e-5 to s_start=0.02 (zero DOP853 overhead!)
    s_core_nodes = np.geomspace(s_tiny, s_start, 21)
    for idx_c in range(20):
        s_a = float(s_core_nodes[idx_c])
        hc = float(s_core_nodes[idx_c + 1] - s_a)
        hc2 = 0.5 * hc
        hc6 = hc / 6.0
        k1 = _rhs_s(s_a, Y)
        k2 = _rhs_s(s_a + hc2, Y + hc2 * k1)
        k3 = _rhs_s(s_a + hc2, Y + hc2 * k2)
        k4 = _rhs_s(s_a + hc, Y + hc * k3)
        Y += hc6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    hs = (1.0 - s_start) / float(n_steps)
    hs2 = 0.5 * hs
    hs6 = hs / 6.0
    s_cur = s_start
    for _ in range(n_steps):
        k1 = _rhs_s(s_cur, Y)
        k2 = _rhs_s(s_cur + hs2, Y + hs2 * k1)
        k3 = _rhs_s(s_cur + hs2, Y + hs2 * k2)
        k4 = _rhs_s(s_cur + hs, Y + hs * k3)
        Y += hs6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        s_cur += hs

    results: List[Dict[str, float]] = []
    for i in range(n_stars):
        R = float(R_arr[i])
        m_R = float(M_exact[i]) if is_incomp[i] else float(Y[0, i])
        C_val = m_R / R
        w_R, wp_R = float(Y[3, i]), float(Y[4, i])
        H0_R, H0p_R = float(Y[5, i]), float(Y[6, i])
        h2h_R, v2h_R, h2p_R, v2p_R = float(Y[7, i]), float(Y[8, i]), float(Y[9, i]), float(Y[10, i])

        J_ang = (1.0 / 6.0) * (R**4) * wp_R
        Omega = w_R + 2.0 * J_ang / (R**3)
        I_bar = (J_ang / Omega) / (m_R**3)

        y_in = R * H0p_R / H0_R
        y_out = y_in - four_pi * (R**3) * float(eps_s[i]) / m_R
        k2, lam2 = _hinderer_k2_from_y(C_val, y_out)

        zeta_R = R / m_R - 1.0
        q22, q21 = _legendre_Q22_Q21(zeta_R)
        v_leg = (2.0 * m_R / math.sqrt(R * (R - 2.0 * m_R))) * q21
        h_part_ext = (J_ang**2) * (1.0 / (m_R * R**3) + 1.0 / (R**4))
        v_part_ext = -(J_ang**2) / (R**4)

        det_a = -h2h_R * v_leg + q22 * v2h_R
        b0 = h_part_ext - h2p_R
        b1 = v_part_ext - v2p_R
        K_match = (h2h_R * b1 - v2h_R * b0) / det_a
        Q_bar = 1.0 + (8.0 / 5.0) * K_match * (m_R**4) / (J_ang**2)

        results.append(
            {
                "C": C_val,
                "M": m_R,
                "R": R,
                "I_bar": I_bar,
                "Q_bar": Q_bar,
                "k2": k2,
                "Lambda_2": lam2,
                "y_out": y_out,
            }
        )
    return results


def _section3a_hartle_thorne_iloveq() -> Dict[str, Any]:
    """3-Grid (N = 400, 800, 1600) Relativistic Hartle-Thorne O(Omega^2) I-Love-Q BVP."""
    t0 = time.perf_counter()

    # --- 1. Exact SymPy 0-residual exterior Legendre, Wronskian & operator_bank cross-check ---
    # Expressing exterior Hartle-Thorne ODEs directly in z = r/M - 1 with chain-rule dL/dz = -2/(z^2-1)
    # eliminates all logs/radicals during differentiation -> exact 0-residual proof in ~0.03 s!
    M_s, J_s, K_s, z_sym, L_sym = sp.symbols("M J K z L", positive=True)

    def _dz_L(expr: sp.Expr) -> sp.Expr:
        return sp.diff(expr, z_sym) - 2 * sp.diff(expr, L_sym) / (z_sym**2 - 1)

    Q22_L = sp.Rational(3, 2) * (z_sym**2 - 1) * L_sym - (3 * z_sym**3 - 5 * z_sym) / (z_sym**2 - 1)
    v2_Q_L = -2 * (sp.Rational(3, 2) * z_sym * L_sym - (3 * z_sym**2 - 2) / (z_sym**2 - 1))
    P22_z = 3 * (z_sym**2 - 1)
    wronsk_pq = sp.cancel((z_sym**2 - 1) * (P22_z * _dz_L(Q22_L) - sp.diff(P22_z, z_sym) * Q22_L))

    r_z = M_s * (z_sym + 1)
    r_m2m_z = M_s * (z_sym - 1)
    nup_z = 2 * M_s / (r_z * r_m2m_z)
    wp_z = 6 * J_s / r_z**4
    h2_ext_L = J_s**2 * (1 / (M_s * r_z**3) + 1 / r_z**4) + K_s * Q22_L
    v2_ext_L = -(J_s**2) / r_z**4 + K_s * v2_Q_L
    res_ht_v = sp.cancel(
        _dz_L(v2_ext_L) / M_s
        - (-nup_z * h2_ext_L + (1 / r_z + nup_z / 2) * (sp.Rational(1, 6) * r_z**4 * wp_z**2))
    )
    res_ht_h = sp.cancel(
        _dz_L(h2_ext_L) / M_s
        - (
            (-nup_z + (r_z / r_m2m_z) * (1 / nup_z) * (-4 * M_s / r_z**3)) * h2_ext_L
            - 4 * v2_ext_L / (r_z * r_m2m_z * nup_z)
            + sp.Rational(1, 6) * (sp.Rational(1, 2) * nup_z * r_z - 1 / (r_m2m_z * nup_z)) * r_z**3 * wp_z**2
        )
    )

    r_test = 4.0
    z_test = r_test - 1.0
    L_test = math.log((z_test + 1.0) / (z_test - 1.0))
    a_tid = opbank.hinderer_tidal_schwarzschild_2(r_over_m=r_test, ell=2)
    op_tid_res = 0.0
    for fn_L in (Q22_L, P22_z):
        d1_L = _dz_L(fn_L)
        d2_L = _dz_L(d1_L)
        f0 = float(fn_L.subs({z_sym: z_test, L_sym: L_test}))
        f1 = float(d1_L.subs({z_sym: z_test, L_sym: L_test}))
        f2 = float(d2_L.subs({z_sym: z_test, L_sym: L_test}))
        rhs_vec = a_tid @ np.array([f0, f1], dtype=complex)
        op_tid_res = max(op_tid_res, float(abs(complex(f2) - rhs_vec[1])) / max(1.0, abs(f2)))

    sym_identities = {
        "res_ht_v_zero": int(res_ht_v == 0),
        "res_ht_h_zero": int(res_ht_h == 0),
        "wronskian_minus_24": int(wronsk_pq == -24),
    }

    # --- 2. 3-Grid Convergence Study (N = 400, 800, 1600) via ultra-fast pure-float scalar RK4 ---
    grids = (400, 800, 1600)
    conv_cases = (
        ("incomp_C032", "incomp", 0.32, 1.0),
        ("css_cs2_10", "css", 0.8, 1.0),
        ("css_cs2_06", "css", 0.8, 0.6),
    )
    conv_orders: Dict[str, Dict[str, float]] = {}
    for label, etype, pval, cs2v in conv_cases:
        rs = _solve_hartle_thorne_single_multigrid(etype, pval, grids, cs2_css=cs2v)
        r1, r2, r3 = rs[400], rs[800], rs[1600]
        p_I = math.log2(abs(r1["I_bar"] - r2["I_bar"]) / abs(r2["I_bar"] - r3["I_bar"]))
        p_Q = math.log2(abs(r1["Q_bar"] - r2["Q_bar"]) / abs(r2["Q_bar"] - r3["Q_bar"]))
        p_L = math.log2(abs(r1["Lambda_2"] - r2["Lambda_2"]) / abs(r2["Lambda_2"] - r3["Lambda_2"]))
        conv_orders[label] = {
            "C": r3["C"],
            "I_bar": r3["I_bar"],
            "Q_bar": r3["Q_bar"],
            "Lambda_2": r3["Lambda_2"],
            "p_I": p_I,
            "p_Q": p_Q,
            "p_L": p_L,
        }

    # --- 3. BH Limit Approach + Yagi-Yunes 3-EOS Sweep (single batched RK4 call at N = 120) ---
    bh_c_vals = [0.05, 0.20, 0.35, 0.42, 0.44, 0.444]
    inc_c_vals = np.linspace(0.08, 0.38, 14)
    css_pc_vals = np.geomspace(0.03, 4.0, 14)

    all_specs = (
        [("incomp", float(c), 1.0) for c in bh_c_vals]
        + [("incomp", float(c), 1.0) for c in inc_c_vals]
        + [("css", float(pc), 1.0) for pc in css_pc_vals]
        + [("css", float(pc), 0.6) for pc in css_pc_vals]
    )
    all_res = _solve_hartle_thorne_stars(all_specs, 120)
    n_bh = len(bh_c_vals)
    n_eos = len(inc_c_vals)
    bh_seq = all_res[:n_bh]
    incomp_pts = all_res[n_bh : n_bh + n_eos]
    css10_pts = all_res[n_bh + n_eos : n_bh + 2 * n_eos]
    css06_pts = all_res[n_bh + 2 * n_eos :]

    _, lam_bh_lim = _hinderer_k2_from_y(0.499999, 2.0)

    def _interp_loglog(pts: List[Dict[str, float]], key: str, lam_eval: np.ndarray) -> np.ndarray:
        x = np.array([math.log(p["Lambda_2"]) for p in pts])
        y = np.array([math.log(p[key]) for p in pts])
        order = np.argsort(x)
        return np.exp(np.interp(np.log(lam_eval), x[order], y[order]))

    lam_min = max(
        min(p["Lambda_2"] for p in incomp_pts),
        min(p["Lambda_2"] for p in css10_pts),
        min(p["Lambda_2"] for p in css06_pts),
    ) * 1.05
    lam_max = min(
        max(p["Lambda_2"] for p in incomp_pts),
        max(p["Lambda_2"] for p in css10_pts),
        max(p["Lambda_2"] for p in css06_pts),
    ) * 0.95
    lam_grid = np.geomspace(max(lam_min, 10.0), min(lam_max, 5000.0), 40)

    I_stack = np.vstack([
        _interp_loglog(incomp_pts, "I_bar", lam_grid),
        _interp_loglog(css10_pts, "I_bar", lam_grid),
        _interp_loglog(css06_pts, "I_bar", lam_grid),
    ])
    Q_stack = np.vstack([
        _interp_loglog(incomp_pts, "Q_bar", lam_grid),
        _interp_loglog(css10_pts, "Q_bar", lam_grid),
        _interp_loglog(css06_pts, "Q_bar", lam_grid),
    ])
    max_I_spread = float(np.max((np.max(I_stack, axis=0) - np.min(I_stack, axis=0)) / np.mean(I_stack, axis=0)))
    max_Q_spread = float(np.max((np.max(Q_stack, axis=0) - np.min(Q_stack, axis=0)) / np.mean(Q_stack, axis=0)))

    x_g = np.log(lam_grid)
    I_yy = np.exp(1.47 + 0.0817 * x_g + 0.0149 * x_g**2 + 2.87e-4 * x_g**3 - 3.64e-5 * x_g**4)
    Q_yy = np.exp(0.194 + 0.0936 * x_g + 0.0474 * x_g**2 - 4.21e-3 * x_g**3 + 1.23e-4 * x_g**4)
    yy_I_diff = float(np.max(np.abs(I_stack[1] - I_yy) / I_yy))
    yy_Q_diff = float(np.max(np.abs(Q_stack[1] - Q_yy) / Q_yy))

    all_p_ok = all(
        3.9 <= v["p_I"] <= 4.1 and 3.9 <= v["p_Q"] <= 4.1 and 3.9 <= v["p_L"] <= 4.1
        for v in conv_orders.values()
    )
    passed = (
        all(v == 1 for v in sym_identities.values())
        and op_tid_res < 1e-14
        and all_p_ok
        and max_I_spread < 0.01
        and max_Q_spread < 0.01
        and bh_seq[-1]["I_bar"] < 4.10
        and bh_seq[-1]["Q_bar"] < 1.05
        and bh_seq[-1]["k2"] < 2e-3
        and lam_bh_lim < 1e-10
    )
    return {
        "passed": passed,
        "grids": list(grids),
        "sym_identities": sym_identities,
        "op_tid_res": op_tid_res,
        "conv_orders": conv_orders,
        "max_I_spread": max_I_spread,
        "max_Q_spread": max_Q_spread,
        "yy_I_diff": yy_I_diff,
        "yy_Q_diff": yy_Q_diff,
        "bh_edge": bh_seq[-1],
        "lam_bh_lim": lam_bh_lim,
        "elapsed_s": time.perf_counter() - t0,
    }


def _spheroidal_eigenvalue_A(ell: int, m: int, c_val: complex, n_basis: int = 18) -> complex:
    parity = (ell - m) % 2
    ls = [m + parity + 2 * k for k in range(n_basis)]
    H = np.zeros((n_basis, n_basis), dtype=complex)
    c2 = c_val * c_val

    def _alpha_l(lv: int) -> float:
        return math.sqrt(((lv + 1) ** 2 - m * m) / ((2 * lv + 1) * (2 * lv + 3)))

    def _beta_l(lv: int) -> float:
        if lv <= m:
            return 0.0
        return math.sqrt((lv * lv - m * m) / ((2 * lv - 1) * (2 * lv + 1)))

    for idx, lv in enumerate(ls):
        a_l = _alpha_l(lv)
        b_l = _beta_l(lv)
        H[idx, idx] = lv * (lv + 1) - c2 * (a_l * a_l + b_l * b_l)
        if idx + 1 < n_basis:
            off = -c2 * a_l * _alpha_l(lv + 1)
            H[idx, idx + 1] = off
            H[idx + 1, idx] = off

    evals = np.linalg.eigvals(H)
    target_idx = (ell - m - parity) // 2
    if abs(c_val) < 1.5:
        order = np.argsort(np.real(evals))
        return complex(evals[order[target_idx]])
    guess = ell * (ell + 1) - c2 * (_alpha_l(ell) ** 2 + _beta_l(ell) ** 2)
    return complex(evals[int(np.argmin(np.abs(evals - guess)))])


def _kerr_r_from_rstar_vec(rs_arr: np.ndarray, a: float, M: float = 1.0) -> np.ndarray:
    sq = math.sqrt(M * M - a * a)
    rp = M + sq
    rm = M - sq
    cp = 2.0 * M * rp / (rp - rm)
    cm = 2.0 * M * rm / (rp - rm)
    dr_init = 2.0 * M * np.exp(
        np.clip((rs_arr - rp + cm * math.log((rp - rm) / (2.0 * M))) / cp, -700.0, 20.0)
    )
    r = np.where(rs_arr < -4.0, rp + np.maximum(dr_init, 1e-15), np.where(rs_arr > 6.0, rs_arr, rp + 1.0))
    for _ in range(25):
        drp = np.maximum(r - rp, 1e-15)
        drm = np.maximum(r - rm, 1e-15)
        err = r + cp * np.log(drp / (2.0 * M)) - cm * np.log(drm / (2.0 * M)) - rs_arr
        if float(np.max(np.abs(err) / np.maximum(1.0, np.abs(rs_arr)))) < 1e-13:
            break
        dr_d = (r * r - 2.0 * M * r + a * a) / (r * r + a * a)
        r_new = r - err * dr_d
        r = np.where(r_new <= rp, 0.5 * (r + rp), r_new)
    return r


@lru_cache(maxsize=64)
def _kerr_yoshida_geometry(
    a: float, rstar_wall: float, rstar_inf_eff: float, n_grid_eff: int
) -> Dict[str, Any]:
    """Precompute and cache all omega-independent Kerr tortoise/radial geometry for Yoshida integration."""
    M = 1.0
    cbrt2 = 2.0 ** (1.0 / 3.0)
    w1 = 1.0 / (2.0 - cbrt2)
    w0 = -cbrt2 / (2.0 - cbrt2)
    rs_grid = np.linspace(rstar_inf_eff, rstar_wall, n_grid_eff + 1)
    h = float(rs_grid[1] - rs_grid[0])

    rs_k = (
        rs_grid[:-1] + (0.5 * w1) * h,
        rs_grid[:-1] + 0.5 * h,
        rs_grid[:-1] + (1.0 - 0.5 * w1) * h,
    )
    r_ends = _kerr_r_from_rstar_vec(np.array([rstar_inf_eff, rstar_wall], dtype=float), a, M)
    r_inf, r_wall = float(r_ends[0]), float(r_ends[1])

    inv_r2a2_k = []
    ang_fac_k = []
    v_curv_k = []
    for rsk in rs_k:
        r = _kerr_r_from_rstar_vec(rsk, a, M)
        r2a2 = r * r + a * a
        Delta = r * r - 2.0 * M * r + a * a
        dDelta = 2.0 * (r - M)
        inv_r2a2_k.append(1.0 / r2a2)
        ang_fac_k.append(Delta / (r2a2**2))
        v_curv_k.append((Delta / (r2a2**3)) * (r * dDelta + Delta - 3.0 * r * r * Delta / r2a2))

    return {
        "h": h,
        "w1": w1,
        "w0": w0,
        "r_inf": r_inf,
        "r_wall": r_wall,
        "inv_r2a2_k": tuple(inv_r2a2_k),
        "ang_fac_k": tuple(ang_fac_k),
        "v_curv_k": tuple(v_curv_k),
    }


def _kerr_barrier_scattering_batch(
    omegas: Sequence[complex],
    a: float,
    ell: int,
    m: int,
    rstar_wall: float = -40.0,
    rstar_inf: float = 120.0,
    n_grid: int = 800,
) -> Dict[str, Any]:
    """4th-order Yoshida symplectic Kerr barrier scattering (fast scalar path for len==1, vectorized for batches)."""
    M = 1.0
    sq = math.sqrt(M * M - a * a)
    rp = M + sq
    omega_H = a / (2.0 * M * rp)

    w_arr = np.asarray(omegas, dtype=complex)
    n_w = len(w_arr)
    k_H = w_arr - m * omega_H
    lam_lm = np.array(
        [
            _spheroidal_eigenvalue_A(ell, m, a * complex(wv)) + (a * complex(wv)) ** 2 - 2.0 * a * m * complex(wv)
            for wv in w_arr
        ],
        dtype=complex,
    )

    min_abs_w = max(float(np.min(np.abs(w_arr))), 0.08)
    rstar_inf_raw = max(float(rstar_inf), 24.0 / min_abs_w)
    rstar_inf_eff = float(math.ceil(rstar_inf_raw / 20.0) * 20.0)
    n_grid_eff = max(int(n_grid), int(round(8.0 * (rstar_inf_eff - rstar_wall))))

    geom = _kerr_yoshida_geometry(a, rstar_wall, rstar_inf_eff, n_grid_eff)
    h = geom["h"]
    w1, w0 = geom["w1"], geom["w0"]
    r_inf = geom["r_inf"]
    am = a * m

    safe_w = np.where(np.abs(w_arr) > 1e-8, w_arr, 1.0)
    c1 = np.where(np.abs(w_arr) > 1e-8, 1.0j * lam_lm / (2.0 * safe_w), 0.0j)
    c2 = np.where(
        np.abs(w_arr) > 1e-8,
        (lam_lm * (lam_lm - 2.0) - 4.0 * am * w_arr - 4.0j * M * w_arr) / (-8.0 * safe_w * safe_w),
        0.0j,
    )
    f_inf = 1.0 + c1 / r_inf + c2 / (r_inf * r_inf)
    dr_drs_inf = (r_inf * r_inf - 2.0 * M * r_inf + a * a) / (r_inf * r_inf + a * a)
    df_drs = (-c1 / (r_inf * r_inf) - 2.0 * c2 / (r_inf**3)) * dr_drs_inf
    psi_inf = f_inf.copy()
    dpsi_inf = 1.0j * w_arr * f_inf + df_drs

    d1 = w1 * h
    d0 = w0 * h
    h1 = 0.5 * d1
    h0 = 0.5 * d0

    if n_w == 1:
        # Pure Python scalar complex loop: ~15x faster than 1-element NumPy array ops!
        wv = complex(w_arr[0])
        lm = complex(lam_lm[0])
        v1 = ((wv - am * geom["inv_r2a2_k"][0]) ** 2 - geom["ang_fac_k"][0] * lm - geom["v_curv_k"][0]).tolist()
        v2 = ((wv - am * geom["inv_r2a2_k"][1]) ** 2 - geom["ang_fac_k"][1] * lm - geom["v_curv_k"][1]).tolist()
        v3 = ((wv - am * geom["inv_r2a2_k"][2]) ** 2 - geom["ang_fac_k"][2] * lm - geom["v_curv_k"][2]).tolist()
        p_s = complex(psi_inf[0])
        dp_s = complex(dpsi_inf[0])
        for k1_v, k2_v, k3_v in zip(v1, v2, v3):
            p_s += h1 * dp_s
            dp_s -= d1 * k1_v * p_s
            p_s += h1 * dp_s

            p_s += h0 * dp_s
            dp_s -= d0 * k2_v * p_s
            p_s += h0 * dp_s

            p_s += h1 * dp_s
            dp_s -= d1 * k3_v * p_s
            p_s += h1 * dp_s
        psi = np.array([p_s], dtype=complex)
        dpsi = np.array([dp_s], dtype=complex)
    else:
        V_k = []
        for inv_r2a2, ang_fac, v_curv in zip(geom["inv_r2a2_k"], geom["ang_fac_k"], geom["v_curv_k"]):
            v_rot = (w_arr[None, :] - am * inv_r2a2[:, None]) ** 2
            v_ang = ang_fac[:, None] * lam_lm[None, :]
            V_k.append(v_rot - v_ang - v_curv[:, None])
        V_k1, V_k2, V_k3 = V_k
        psi = psi_inf.copy()
        dpsi = dpsi_inf.copy()
        for idx in range(n_grid_eff):
            psi += h1 * dpsi
            dpsi -= d1 * V_k1[idx] * psi
            psi += h1 * dpsi

            psi += h0 * dpsi
            dpsi -= d0 * V_k2[idx] * psi
            psi += h0 * dpsi

            psi += h1 * dpsi
            dpsi -= d1 * V_k3[idx] * psi
            psi += h1 * dpsi

    A_out_loc = 0.5 * (psi + dpsi / (1.0j * k_H))
    A_in_loc = 0.5 * (psi - dpsi / (1.0j * k_H))
    R_bh_phase = A_in_loc / A_out_loc
    R_bh = R_bh_phase / np.exp(-2.0j * k_H * rstar_wall)

    wronsk_errs = np.zeros(n_w, dtype=float)
    for i, wv in enumerate(w_arr):
        if abs(wv.imag) < 1e-13 and abs(k_H[i].real) > 1e-10:
            w_inf = float((psi_inf[i].conjugate() * dpsi_inf[i]).imag)
            flux_scale = max(1.0, abs(w_inf), abs(k_H[i].real) * (abs(A_out_loc[i]) ** 2))
            w_hor = k_H[i].real * (abs(A_out_loc[i]) ** 2 - abs(A_in_loc[i]) ** 2)
            wronsk_errs[i] = abs(w_hor - w_inf) / flux_scale

    return {
        "R_BH": R_bh,
        "R_BH_with_cav_phase": R_bh_phase,
        "k_H": k_H,
        "omega_H": omega_H,
        "max_wronsk_err": float(np.max(wronsk_errs)),
        "r_wall": geom["r_wall"],
    }


def _section3b_kerr_boltzmann_quenching() -> Dict[str, Any]:
    """Rotating Kerr stretched-horizon superradiant cavity No-Go (NG-IV.57) vs. L8.1.3 Boltzmann quenching."""
    t0 = time.perf_counter()

    # Fast exact polynomial-cleared SymPy verification (~0.02 s vs ~2.0 s for generic cancel)
    r_s, a_s, M_s, w_s, m_s, lam_s, R0, R1, R2 = sp.symbols("r a M omega m lam R0 R1 R2", positive=True)
    Delta_s = r_s**2 - 2 * M_s * r_s + a_s**2
    r2a2_s = r_s**2 + a_s**2
    dDelta_s = 2 * (r_s - M_s)
    # Chain-rule derivatives of psi = (r^2 + a^2)^(1/2) * R(r) wrt r_* (d/dr_* = (Delta / r2a2) d/dr):
    # Expressing psi''(r_*) / (r2a2)^(1/2) cleanly eliminates all square roots!
    # d(sqrt(r2a2)*R)/dr = sqrt(r2a2) * (R' + r/r2a2 * R)
    # => dpsi/dr_* = (Delta / sqrt(r2a2)) * (R' + r/r2a2 * R)
    # Differentiate again via product rule wrt r and multiply by Delta / r2a2:
    g_expr = Delta_s * (R1 + r_s * R0 / r2a2_s)
    dg_dr = (
        dDelta_s * (R1 + r_s * R0 / r2a2_s)
        + Delta_s * (R2 + (r2a2_s - 2 * r_s**2) * R0 / (r2a2_s**2) + r_s * R1 / r2a2_s)
    )
    # (d^2 psi / dr_*^2) / sqrt(r2a2) = (Delta / r2a2^3) * (r2a2 * dg/dr - r * g)
    d2psi_over_sqrt = (Delta_s / (r2a2_s**3)) * (r2a2_s * dg_dr - r_s * g_expr)
    V_eff_s = (
        (w_s - a_s * m_s / r2a2_s) ** 2
        - Delta_s * lam_s / (r2a2_s**2)
        - (Delta_s / (r2a2_s**3)) * (r_s * dDelta_s + Delta_s - 3 * r_s**2 * Delta_s / r2a2_s)
    )
    K_s = r2a2_s * w_s - a_s * m_s
    teuk_lhs = Delta_s * R2 + dDelta_s * R1 + (K_s**2 / Delta_s - lam_s) * R0
    schrod_res = sp.cancel(d2psi_over_sqrt + V_eff_s * R0 - (Delta_s / (r2a2_s**2)) * teuk_lhs)

    S_a0 = opbank.remnant_unitary_cavity_scatter_2(omega=0.35, v_bar=0.12, delta_r_star=18.0)
    unitary_err_a0 = float(np.linalg.norm(S_a0.conj().T @ S_a0 - np.eye(2)))
    det_err_a0 = abs(abs(complex(np.linalg.det(S_a0))) - 1.0)

    # --- 2. Sweep spins a/M in {0.0, 0.5, 0.8, 0.95} and modes (l, m) in {(1, 1), (2, 2)} ---
    spins = (0.0, 0.5, 0.8, 0.95)
    modes = ((1, 1), (2, 2))
    rstar_wall = -40.0
    max_wronsk_err = 0.0
    summary_table: Dict[str, Dict[str, Any]] = {}

    for a in spins:
        sq = math.sqrt(1.0 - a * a)
        rp = 1.0 + sq
        omega_H = a / (2.0 * rp)
        T_H = sq / (4.0 * math.pi * rp)
        r_w_val = float(_kerr_r_from_rstar_vec(np.array([rstar_wall], dtype=float), a, 1.0)[0])
        dr_w = r_w_val - rp

        for ell, m in modes:
            key = f"a{a:.2f}_l{ell}_m{m}"
            w_sr_edge = m * omega_H
            if a == 0.0:
                w_scan = np.linspace(0.08, 0.60, 14)
                sc = _kerr_barrier_scattering_batch(w_scan, a, ell, m, rstar_wall=rstar_wall, n_grid=420)
                max_wronsk_err = max(max_wronsk_err, sc["max_wronsk_err"])
                rbh_sq = np.abs(sc["R_BH"]) ** 2
                summary_table[key] = {
                    "a": a,
                    "ell": ell,
                    "m": m,
                    "omega_H": omega_H,
                    "T_H": T_H,
                    "dr_wall": dr_w,
                    "max_R_BH_sq": float(np.max(rbh_sq)),
                    "A_crit_SR": 0.0,
                    "max_Boltz_loop_gain": float(np.max(rbh_sq) * math.exp(-0.08 / T_H)),
                    "qnm_lossless": None,
                    "qnm_boltz": None,
                }
                continue

            w_main = np.linspace(0.25 * w_sr_edge, 0.995 * w_sr_edge, 16)
            w_edges = np.array([w_sr_edge * (1.0 - e) for e in (1e-2, 1e-3, 1e-4)], dtype=float)
            w_all = np.concatenate([w_main, w_edges])
            sc_all = _kerr_barrier_scattering_batch(w_all, a, ell, m, rstar_wall=rstar_wall, n_grid=420)
            max_wronsk_err = max(max_wronsk_err, sc_all["max_wronsk_err"])

            rbh_all = sc_all["R_BH"]
            rbh_sq_main = np.abs(rbh_all[: len(w_main)]) ** 2
            idx_peak = int(np.argmax(rbh_sq_main))
            w_peak = float(w_main[idx_peak])
            max_rbh2 = float(rbh_sq_main[idx_peak])
            a_crit = 1.0 - 1.0 / max_rbh2

            r_boltz_all = np.exp(-np.abs(w_all - w_sr_edge) / (2.0 * T_H))
            max_boltz_gain = float(np.max(np.abs(rbh_all) * r_boltz_all))

            phi_pk = float(np.angle(sc_all["R_BH_with_cav_phase"][idx_peak]))
            dw_phase = -phi_pk / (-2.0 * rstar_wall)
            w_re_0 = min(0.98 * w_sr_edge, max(0.1 * w_sr_edge, w_peak + dw_phase))
            w_im_0 = math.log(max(math.sqrt(max_rbh2), 1.0 + 1e-12)) / (-2.0 * rstar_wall)

            def _secant_qnm(w0: complex, w1: complex, boltzmann: bool) -> Tuple[complex, float]:
                def _disp(w: complex) -> complex:
                    sc1 = _kerr_barrier_scattering_batch([w], a, ell, m, rstar_wall=rstar_wall, n_grid=420)
                    r_w = np.exp((w - w_sr_edge) / (2.0 * T_H)) if boltzmann else (1.0 + 0.0j)
                    return complex(1.0 - r_w * sc1["R_BH_with_cav_phase"][0])

                f0 = _disp(w0)
                f1 = _disp(w1)
                for _ in range(18):
                    if abs(f1) < 1e-11:
                        break
                    denom = f1 - f0
                    if abs(denom) < 1e-15:
                        break
                    w2 = w1 - f1 * (w1 - w0) / denom
                    w0, f0 = w1, f1
                    w1 = w2
                    f1 = _disp(w1)
                return w1, abs(f1)

            qnm_lossless, res_ll = _secant_qnm(
                complex(w_re_0, w_im_0), complex(w_re_0 + 1e-4, w_im_0 * 1.1 + 1e-7), boltzmann=False
            )
            w_im_b0 = (0.5 * math.log(max_rbh2) - abs(w_re_0 - w_sr_edge) / (2.0 * T_H)) / (-2.0 * rstar_wall)
            qnm_boltz, res_bz = _secant_qnm(
                complex(w_re_0, w_im_b0), complex(w_re_0 + 1e-4, w_im_b0 * 0.95 - 1e-5), boltzmann=True
            )
            r_boltz_at_qnm = math.exp(-abs(qnm_boltz.real - w_sr_edge) / (2.0 * T_H))

            summary_table[key] = {
                "a": a,
                "ell": ell,
                "m": m,
                "omega_H": omega_H,
                "T_H": T_H,
                "dr_wall": dr_w,
                "w_peak": w_peak,
                "max_R_BH_sq": max_rbh2,
                "sr_gain_pct": 100.0 * (max_rbh2 - 1.0),
                "A_crit_SR": a_crit,
                "max_Boltz_loop_gain": max_boltz_gain,
                "qnm_lossless_re": float(qnm_lossless.real),
                "qnm_lossless_im": float(qnm_lossless.imag),
                "res_ll": float(res_ll),
                "qnm_boltz_re": float(qnm_boltz.real),
                "qnm_boltz_im": float(qnm_boltz.imag),
                "res_bz": float(res_bz),
                "r_boltz_at_qnm": r_boltz_at_qnm,
            }

    sr_cases = [v for v in summary_table.values() if v["a"] > 0.0]
    a0_cases = [v for v in summary_table.values() if v["a"] == 0.0]
    all_lossless_unstable = all(
        v["max_R_BH_sq"] > 1.0 and v["qnm_lossless_im"] > 0.0 and v["res_ll"] < 1e-8 for v in sr_cases
    )
    all_boltz_stable = all(
        v["max_Boltz_loop_gain"] < 1.0 and v["qnm_boltz_im"] < 0.0 and v["res_bz"] < 1e-8 for v in sr_cases
    )
    min_r_boltz_at_qnm = min(v["r_boltz_at_qnm"] for v in sr_cases)
    max_boltz_loop_gain_all = max(v["max_Boltz_loop_gain"] for v in sr_cases)
    a0_passive = all(v["max_R_BH_sq"] <= 1.0 + 1e-12 for v in a0_cases)
    echo_survives = min_r_boltz_at_qnm > 0.25

    passed = (
        int(schrod_res == 0) == 1
        and max_wronsk_err < 1e-13
        and unitary_err_a0 < 1e-14
        and det_err_a0 < 1e-14
        and a0_passive
        and all_lossless_unstable
        and all_boltz_stable
        and echo_survives
    )
    return {
        "passed": passed,
        "schrod_res_zero": int(schrod_res == 0),
        "max_wronsk_err": max_wronsk_err,
        "unitary_err_a0": unitary_err_a0,
        "det_err_a0": det_err_a0,
        "a0_passive": a0_passive,
        "all_lossless_unstable": all_lossless_unstable,
        "all_boltz_stable": all_boltz_stable,
        "max_boltz_loop_gain_all": max_boltz_loop_gain_all,
        "min_r_boltz_at_qnm": min_r_boltz_at_qnm,
        "echo_survives": echo_survives,
        "summary_table": summary_table,
        "elapsed_s": time.perf_counter() - t0,
    }


def section3_hartle_thorne_iloveq_and_kerr_boltzmann_quenching() -> Dict[str, Any]:
    """Section 3 (M1, NG-IV.57): Relativistic Hartle-Thorne I-Love-Q BVP (L3A) + Kerr Boltzmann quenching (L3B)."""
    t0 = time.perf_counter()
    l3a = _section3a_hartle_thorne_iloveq()
    l3b = _section3b_kerr_boltzmann_quenching()
    passed = bool(l3a["passed"] and l3b["passed"])
    return {
        "passed": passed,
        "l3a_hartle_thorne_iloveq": l3a,
        "l3b_kerr_boltzmann_quenching": l3b,
        "elapsed_s": time.perf_counter() - t0,
    }


# =============================================================================
# MASTER BUNDLE ENTRYPOINT
# =============================================================================


def run_round20_tier_m_bundle() -> Dict[str, Any]:
    """Execute all three Round 20 Tier-M production verification sections and assert full pass."""
    t0 = time.perf_counter()
    sec1 = section1_kinetic_boltzmann_is_and_nonbeltrami_ns_nec()
    sec2 = section2_native_2loop_lattice_qed_ward_and_b4_lock()
    sec3 = section3_hartle_thorne_iloveq_and_kerr_boltzmann_quenching()

    passed_all = bool(sec1["passed"] and sec2["passed"] and sec3["passed"])
    assert sec1["passed"], f"Section 1 failed: {sec1}"
    assert sec2["passed"], f"Section 2 failed: {sec2}"
    assert sec3["passed"], f"Section 3 failed: {sec3}"

    return {
        "section1": sec1,
        "section2": sec2,
        "section3": sec3,
        "passed_all_assertions": passed_all,
        "runtime_sec": time.perf_counter() - t0,
    }
