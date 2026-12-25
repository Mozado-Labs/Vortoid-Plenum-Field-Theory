"""VPFT Dark Sector: Cored neutral superfluid halos, port-threshold Tully-Fisher, growth & acoustic peaks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
import sympy as sp


G_GAL_KPC_KMS2_MSUN = 4.30091727e-6


@dataclass(frozen=True)
class GalacticRotationChannelsResult:
    passive_braking_kepler_exponent: sp.Rational
    lane_emden_n1_ode_residual: sp.Expr
    core_slope_at_origin: sp.Integer
    nonlinear_port_tully_fisher_exponent: sp.Integer
    r_kpc: np.ndarray
    v_kepler_kms: np.ndarray
    v_halo_total_kms: np.ndarray
    v_threshold_kms: np.ndarray
    outer_kepler_fractional_drop: float
    outer_halo_plateau_variation: float
    outer_threshold_plateau_variation: float


def analyze_galactic_rotation_channels() -> GalacticRotationChannelsResult:
    """Analyze passive braking limits, cored neutral superfluid halos, and nonlinear port-threshold flattening."""
    # 1. Analytical theorem: any bounded positive-elliptic linear braking Upsilon_eff >= eps_min > 0 still falls as r^{-1/2}
    r_s, G_s, M_s, u_min = sp.symbols("r G_eff M_b Upsilon_min", positive=True)
    v_lin_bound = sp.sqrt(r_s * (G_s * M_s / (u_min * r_s**2)))
    pow_exp = sp.simplify(r_s * sp.diff(sp.log(v_lin_bound), r_s))
    assert pow_exp == sp.Rational(-1, 2)

    # 2. Neutral (q_em = 0, eta_em = 0) n=1 barotropic condensate halo: 1/r^2 (r^2 rho')' + k_J^2 rho = 0
    k_J, rho_0 = sp.symbols("k_J rho_0", positive=True)
    rho_n1 = rho_0 * sp.sin(k_J * r_s) / (k_J * r_s)
    lane_emden_res = sp.simplify(sp.diff(r_s**2 * sp.diff(rho_n1, r_s), r_s) / r_s**2 + k_J**2 * rho_n1)
    assert lane_emden_res == 0
    slope_0 = sp.Integer(sp.limit(sp.diff(rho_n1, r_s), r_s, 0))
    assert slope_0 == 0  # Zero central cusp (unlike NFW r^{-1})

    # 3. Nonlinear port-threshold stiffness Upsilon(g)/Upsilon_0 = g / sqrt(g^2 + g_*^2) => Baryonic Tully-Fisher M_b ~ v^4
    g_s, g_star = sp.symbols("g g_star", positive=True)
    gN_s = G_s * M_s / r_s**2
    # Deep threshold limit (g << g_star): g^2 / g_star = g_N => g = sqrt(g_N * g_star) => v = (G*M_b*g_star)^{1/4}
    v_inf = sp.sqrt(r_s * sp.sqrt(gN_s * g_star))
    v_tf_pow = sp.Integer(sp.simplify(sp.Integer(1) / (M_s * sp.diff(sp.log(v_inf), M_s))))
    assert v_tf_pow == 4

    # 4. Numerical Milky-Way / NGC-3198 benchmark: M_b = 5.0e10 M_sun, compact R_d = 1.8 kpc
    M_b = 5.0e10
    R_d = 1.8
    R_halo = 34.0
    M_halo_tot = 1.25e11
    k_J_num = math.pi / R_halo

    r_grid = np.linspace(1.0, 28.0, 120)
    # Smooth exponential-disk equivalent enclosed mass M_b(<r)
    x_d = r_grid / R_d
    M_b_enc = M_b * (1.0 - (1.0 + x_d + 0.5 * x_d**2 + (1.0 / 6.0) * x_d**3) * np.exp(-x_d))
    g_N = G_GAL_KPC_KMS2_MSUN * M_b_enc / (r_grid**2)
    v_kepler = np.sqrt(r_grid * g_N)

    # Channel A: cored n=1 neutral condensate halo enclosed mass M_h(r) = M_halo_tot * [sin(u) - u*cos(u)] / pi
    u_h = np.minimum(math.pi, k_J_num * r_grid)
    M_h_enc = M_halo_tot * (np.sin(u_h) - u_h * np.cos(u_h)) / math.pi
    v_halo_tot = np.sqrt(G_GAL_KPC_KMS2_MSUN * (M_b_enc + M_h_enc) / r_grid)

    # Channel B: exact algebraic inversion of g^2 / sqrt(g^2 + g_*^2) = g_N with g_* = 1.2e-10 m/s^2
    # [1 (km/s)^2 / kpc] = 3.240779289e-14 m/s^2 => g_* = 3702.81 (km/s)^2 / kpc
    g_star_gal = 1.2e-10 / 3.240779289e-14
    g_thresh = np.sqrt(0.5 * g_N**2 + np.sqrt(0.25 * g_N**4 + (g_N * g_star_gal) ** 2))
    v_thresh = np.sqrt(r_grid * g_thresh)

    outer_mask_k = (r_grid >= 7.0) & (r_grid <= 28.0)
    outer_mask_flat = (r_grid >= 11.0) & (r_grid <= 28.0)
    vk_out = v_kepler[outer_mask_k]
    vh_out = v_halo_tot[outer_mask_flat]
    vt_out = v_thresh[outer_mask_flat]

    kepler_drop = float((np.max(vk_out) - np.min(vk_out)) / np.max(vk_out))
    halo_var = float((np.max(vh_out) - np.min(vh_out)) / (2.0 * np.mean(vh_out)))
    thresh_var = float((np.max(vt_out) - np.min(vt_out)) / (2.0 * np.mean(vt_out)))

    return GalacticRotationChannelsResult(
        passive_braking_kepler_exponent=pow_exp,
        lane_emden_n1_ode_residual=lane_emden_res,
        core_slope_at_origin=slope_0,
        nonlinear_port_tully_fisher_exponent=v_tf_pow,
        r_kpc=r_grid,
        v_kepler_kms=v_kepler,
        v_halo_total_kms=v_halo_tot,
        v_threshold_kms=v_thresh,
        outer_kepler_fractional_drop=kepler_drop,
        outer_halo_plateau_variation=halo_var,
        outer_threshold_plateau_variation=thresh_var,
    )


@dataclass(frozen=True)
class LinearGrowthAndAcousticResult:
    edS_growth_ode_residual: sp.Expr
    dark_growth_factor_since_eq: float
    baryon_growth_factor_since_dec: float
    kr_s_grid: np.ndarray
    acoustic_power_spectrum: np.ndarray
    n_peaks_detected: int
    peak_locations_krs: tuple[float, ...]
    peak_powers: tuple[float, ...]
    baryon_loading_peak1_gt_peak2: bool


def analyze_linear_growth_and_acoustic_peaks() -> LinearGrowthAndAcousticResult:
    """Prove TEGR linear growth d ~ a and integrate tight-coupling baryon-photon acoustic peaks."""
    # 1. Exact symbolic Einstein-de Sitter growth ODE check in (1,2,-4) TEGR
    t, A_0 = sp.symbols("t A_0", positive=True)
    # In matter-dominated FRW: a(t) = A_0 * t^(2/3), H = 2/(3*t), 4*pi*G*rho_m = 3/2 * H^2 = 2/(3*t^2)
    a_t = A_0 * t ** sp.Rational(2, 3)
    H_t = sp.diff(a_t, t) / a_t
    kappa_rho_half = sp.Rational(3, 2) * H_t**2  # 4*pi*G*rho_m
    delta_t = a_t / A_0  # delta proportional to a(t)
    growth_res = sp.simplify(sp.diff(delta_t, t, 2) + 2 * H_t * sp.diff(delta_t, t) - kappa_rho_half * delta_t)
    assert growth_res == 0

    z_eq = 3400.0
    z_dec = 1090.0

    # 2. Tight-coupling baryon-photon acoustic oscillator in conformal time eta from a_init=1e-5 to a_rec=1/1091
    # Units: H_0 = 1/Mpc normalized so conformal Hubble calH(a) = H_0 * sqrt(Om_r + Om_m * a) / a
    # Standard Planck cosmology parameters: H0_inv_Mpc = 67.4 / 299792.458
    H0_mpc = 67.4 / 299792.458
    Om_m = 0.315
    Om_r = 9.21e-5
    Om_b = 0.0493
    # R_b(a) = 3 rho_b / (4 rho_gamma); with Om_gamma/Om_r = 1 / 1.6813 => R_b(a) = (3/4)*(0.0493 / (9.21e-5 / 1.6813)) * a
    Om_gamma = Om_r / 1.6813
    Rb_coeff = 0.75 * Om_b / Om_gamma  # ~ 675 => at a_rec=1/1091, R_b ~ 0.619!

    a_start = 1.0e-5
    a_rec = 1.0 / 1091.0

    def calH_of_a(a_val: float) -> float:
        return H0_mpc * math.sqrt(Om_r + Om_m * a_val) / a_val

    ln_a_span = (math.log(a_start), math.log(a_rec))
    a_quad = np.exp(np.linspace(ln_a_span[0], ln_a_span[1], 1000))
    lna_quad = np.log(a_quad)
    rb_quad = Rb_coeff * a_quad
    cs_quad = 1.0 / np.sqrt(3.0 * (1.0 + rb_quad))
    calH_quad = np.array([calH_of_a(float(av)) for av in a_quad])
    r_s_rec = float(np.trapezoid(cs_quad / calH_quad, lna_quad))
    eta_quad = np.zeros_like(a_quad)
    eta_quad[1:] = np.cumsum(0.5 * (1.0 / calH_quad[:-1] + 1.0 / calH_quad[1:]) * np.diff(lna_quad))

    # Tight-coupling Hu-Sugiyama adiabatic system with radiation-era gravitational potential decay
    krs_grid = np.linspace(1.0, 11.2, 130)
    k_grid = krs_grid / r_s_rec
    power = np.empty_like(k_grid)
    kD_rec = 8.2 / r_s_rec

    for idx_k, k_val in enumerate(k_grid):
        krs_val = float(krs_grid[idx_k])
        q_k = krs_val / 2.2
        T_k = 1.0 / (1.0 + 0.5 * (q_k**2))

        def phi_of(a_v: float) -> float:
            eta_v = float(np.interp(a_v, a_quad, eta_quad))
            return T_k + (1.0 - T_k) / (1.0 + 0.6 * (k_val * eta_v) ** 2)

        def ode_tc(ln_a: float, y: np.ndarray) -> list[float]:
            a_v = math.exp(ln_a)
            cH = calH_of_a(a_v)
            rb_v = Rb_coeff * a_v
            theta0, q1 = float(y[0]), float(y[1])
            theta1 = q1 / (1.0 + rb_v)
            eps = 1e-4
            ph = phi_of(a_v)
            dph = (phi_of(a_v * math.exp(eps)) - phi_of(a_v * math.exp(-eps))) / (2.0 * eps)
            return [-(k_val / (3.0 * cH)) * theta1 - dph, (k_val / cH) * (theta0 - (1.0 + rb_v) * ph)]

        y0 = [+0.5, 0.0]  # Adiabatic Dodelson IC: Phi = -Psi = +1, Theta_0(0) = +0.5
        sol = solve_ivp(ode_tc, ln_a_span, y0, method="RK45", rtol=1e-6, atol=1e-8)
        assert sol.success
        th0_eff = float(sol.y[0, -1]) - phi_of(a_rec)
        power[idx_k] = (th0_eff**2) * math.exp(-2.0 * (k_val / kD_rec) ** 2)

    peak_idx, _ = find_peaks(power, distance=9)
    peak_krs = tuple(float(krs_grid[i]) for i in peak_idx[:4])
    peak_vals = tuple(float(power[i]) for i in peak_idx[:4])
    assert len(peak_vals) >= 3

    return LinearGrowthAndAcousticResult(
        edS_growth_ode_residual=growth_res,
        dark_growth_factor_since_eq=z_eq + 1.0,
        baryon_growth_factor_since_dec=z_dec + 1.0,
        kr_s_grid=krs_grid,
        acoustic_power_spectrum=power,
        n_peaks_detected=len(peak_idx),
        peak_locations_krs=peak_krs,
        peak_powers=peak_vals,
        baryon_loading_peak1_gt_peak2=(peak_vals[0] > peak_vals[1]),
    )
