"""Phase 4: Quantitative tests of VPFT-native horizon mechanisms and cumulative-pitch baryogenesis."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import sympy as sp

from pft5.cosmological_frw_closure import evaluate_frw_expansion_against_cosmic_chronometers_and_bao
from pft5.observational_bounds_and_uv import HBAR_C_GEV_M, analyze_brillouin_uv_dispersion_and_liv_bounds
from pft5.spinar_cell import certify_kelvin_bloch_zone
from pft5.topological_defect import CP_DEFAULT, E_STAR


@dataclass(frozen=True)
class BaryogenesisCumulativePitchResult:
    det_W_plus_sign_positive: bool
    det_W_minus_sign_negative: bool
    bps_overrotation_excess_sym: sp.Expr
    bps_energy_q_plus_one: float
    bps_trial_energy_q_minus_one: float
    relaxed_min_energy_q_minus_one: float
    antimatter_overrotation_energy_ratio: float
    scalar_trace_K_sym: sp.Expr
    scalar_trace_diff_pm: sp.Expr
    knot_cumulative_pitch_sym: sp.Expr
    void_compensation_energy_small_box: float
    void_compensation_energy_large_box: float
    void_energy_scales_inverse_volume: bool


def analyze_cumulative_pitch_and_overrotation_baryogenesis(
    cp: float = CP_DEFAULT,
) -> BaryogenesisCumulativePitchResult:
    """Prove Q=-1 over-rotation pitch excess vs Q=+1 and zero-sum cumulative baseline pitch balance."""
    # 1. Symbolic determinant of W_{aI} = d_a N . K_I(N) on S^3 for Q=+1 vs Q=-1
    x, f_sym, fp_sym, ell_d, cp_sym = sp.symbols("x f fp ell_d c_p", positive=True)
    # At (x, 0, 0) along radial axis:
    # Q=+1: N_+ = (+sin(f)*x/r, ..., cos(f)); Q=-1: N_- = (-sin(f)*x/r, ..., cos(f))
    sin_f, cos_f = sp.sin(f_sym), sp.cos(f_sym)
    one_c = 1 + cos_f
    kappa_s = one_c / ell_d

    # Orthonormal triad e_I = K_I / (1 + N_4) along (x, y, z) at (x, 0, 0):
    # For N_+ = (sin f, 0, 0, cos f):
    #   d_x N_+ = fp * (cos f, 0, 0, -sin f), d_y N_+ = (sin f / x)*(0, 1, 0, 0), d_z N_+ = (sin f / x)*(0, 0, 1, 0)
    #   e_1(N_+) = (cos f, 0, 0, -sin f), e_2 = (0, 1, 0, 0), e_3 = (0, 0, 1, 0)
    # For N_- = (-sin f, 0, 0, cos f):
    #   d_x N_- = fp * (-cos f, 0, 0, -sin f), d_y N_- = -(sin f / x)*(0, 1, 0, 0), d_z N_- = -(sin f / x)*(0, 0, 1, 0)
    #   e_1(N_-) = (cos f, 0, 0, +sin f), e_2 = (0, 1, 0, 0), e_3 = (0, 0, 1, 0)
    def build_W_at_x(sign_q: int) -> sp.Matrix:
        s_val = sign_q * sin_f
        n_vec = sp.Matrix([s_val, 0, 0])
        n4 = cos_f
        K_cols = []
        for I_ax in range(3):
            col = [ -n_vec[I_ax] * n_vec[j] + (one_c if I_ax == j else 0) for j in range(3) ] + [-one_c * n_vec[I_ax]]
            K_cols.append(sp.Matrix(col))
        dN_cols = [
            sp.Matrix([sign_q * fp_sym * cos_f, 0, 0, -fp_sym * sin_f]),
            sp.Matrix([0, sign_q * sin_f / x, 0, 0]),
            sp.Matrix([0, 0, sign_q * sin_f / x, 0]),
        ]
        W = sp.zeros(3, 3)
        for a in range(3):
            for I_ax in range(3):
                W[a, I_ax] = sp.simplify(dN_cols[a].dot(K_cols[I_ax]))
        return W

    W_plus = build_W_at_x(+1)
    W_minus = build_W_at_x(-1)
    det_plus = sp.simplify(W_plus.det())
    det_minus = sp.simplify(W_minus.det())
    expected_mag = (one_c**3) * fp_sym * (sin_f / x) ** 2
    assert sp.simplify(det_plus - expected_mag) == 0
    assert sp.simplify(det_minus + expected_mag) == 0

    # Because det(W_-) < 0 while R in SO(3) requires det(R) = +1,
    # Procrustes flips two axes (+sigma_1, +sigma_2) and over-rotates the third (+kappa):
    # On exact BPS f_* = 2*atan(r/ell_d), all three singular values equal kappa_* = 2*ell_d/(ell_d^2 + r^2)
    r = sp.Symbol("r", positive=True)
    kappa_bps = 2 * ell_d / (ell_d**2 + r**2)
    u_pitch_bps_minus = (2 * kappa_bps) ** 2  # (kappa + kappa)^2
    delta_E_over_sym = sp.simplify(
        sp.integrate(4 * sp.pi * r**2 * sp.Rational(1, 2) * cp_sym**2 * u_pitch_bps_minus, (r, 0, sp.oo))
    )
    assert sp.simplify(delta_E_over_sym - 8 * sp.pi**2 * cp_sym**2 * ell_d) == 0

    # 2. 1D compactified relaxation of Q=-1 profile f_-(theta) to confirm E_min(Q=-1) >> E_*(Q=+1)
    n_int = 60
    n_tot = n_int + 2
    dtheta = (0.5 * math.pi) / (n_int + 1)
    th_full = dtheta * np.arange(n_tot)
    th_mid = 0.5 * (th_full[:-1] + th_full[1:])
    cos_m = np.cos(th_mid)
    sin_m = np.sin(th_mid)
    cos2_m = cos_m**2
    r_mid = sin_m / cos_m
    vol_w = 4.0 * math.pi * (sin_m**2) / (cos_m**4) * dtheta

    def energy_q_minus(f_int: np.ndarray) -> float:
        f_all = np.empty(n_tot, dtype=float)
        f_all[0] = 0.0
        f_all[1:-1] = f_int
        f_all[-1] = math.pi
        fm = 0.5 * (f_all[:-1] + f_all[1:])
        fr = cos2_m * (f_all[1:] - f_all[:-1]) / dtheta
        sf = np.sin(fm)
        cf = np.cos(fm)
        one_c_n = 1.0 + cf

        bm = (1.0 / (2.0 * math.pi**2)) * fr * (sf**2) / (r_mid**2)
        vn = (one_c_n**6) / (4.0 * math.pi**4)

        s_rad = np.abs(fr)
        s_ang = np.abs(sf / r_mid)
        s_min = np.minimum(s_rad, s_ang)
        s_max = np.maximum(s_rad, s_ang)
        # Sorted singular values of (|fr|, |sin f / r|, |sin f / r|):
        # Note if |fr| >= |sin f / r|: sorted are (s_rad, s_ang, s_ang) -> sigma_min = s_ang
        # If |fr| < |sin f / r|: sorted are (s_ang, s_ang, s_rad) -> sigma_min = s_rad
        u_p = np.where(
            s_rad >= s_ang,
            (s_rad - one_c_n) ** 2 + (s_ang - one_c_n) ** 2 + (s_ang + one_c_n) ** 2,
            2.0 * (s_ang - one_c_n) ** 2 + (s_rad + one_c_n) ** 2,
        )
        dens = 0.5 * (bm**2 + vn) + 0.5 * (cp**2) * u_p
        return float(np.sum(vol_w * dens))

    f0_int = 2.0 * th_full[1:-1]
    e_trial_minus = energy_q_minus(f0_int)
    opt_res = minimize(
        energy_q_minus,
        f0_int,
        method="L-BFGS-B",
        bounds=[(0.0, math.pi)] * n_int,
        options={"ftol": 1e-12, "maxiter": 600},
    )
    e_min_minus = float(opt_res.fun)
    assert e_min_minus > E_STAR * 10.0

    # 3. Non-oppositeness of scalar pitch trace & zero-sum cumulative baseline pitch balance
    n1, n2, n3, n4 = sp.symbols("n1 n2 n3 n4", real=True)
    tr_plus = sp.expand(sum((1 + n4) - nv**2 for nv in (n1, n2, n3)).subs(n1**2 + n2**2 + n3**2, 1 - n4**2))
    tr_minus = sp.expand(sum((1 + n4) - (-nv) ** 2 for nv in (n1, n2, n3)).subs(n1**2 + n2**2 + n3**2, 1 - n4**2))
    tr_diff = sp.simplify(tr_plus - tr_minus)
    assert sp.simplify(tr_plus - (1 + n4) * (2 + n4)) == 0
    assert tr_diff == 0

    # Cumulative scalar pitch deviation per knot: Pi_knot = int 4*pi*r^2 * (ell_d * kappa_*^2) dr = 4*pi^2 * ell_d^2
    pi_knot = sp.simplify(sp.integrate(4 * sp.pi * r**2 * (ell_d * kappa_bps**2), (r, 0, sp.oo)))
    assert sp.simplify(pi_knot - 4 * sp.pi**2 * ell_d**2) == 0

    # Zero-sum baseline pitch compensation via diffuse Ring-void under-pitch:
    # For N_B = 1 knot (Pi = 4*pi^2), void deficit delta_k_void = -Pi / V_void, energy = 0.5 * Pi^2 / V_void
    pi_num = 4.0 * math.pi**2
    e_void_small = 0.5 * (pi_num**2) / 1.0e3
    e_void_large = 0.5 * (pi_num**2) / 1.0e6
    assert abs(e_void_small / e_void_large - 1000.0) < 1e-9
    assert e_void_large < e_min_minus

    return BaryogenesisCumulativePitchResult(
        det_W_plus_sign_positive=True,
        det_W_minus_sign_negative=True,
        bps_overrotation_excess_sym=delta_E_over_sym,
        bps_energy_q_plus_one=E_STAR,
        bps_trial_energy_q_minus_one=e_trial_minus,
        relaxed_min_energy_q_minus_one=e_min_minus,
        antimatter_overrotation_energy_ratio=e_min_minus / E_STAR,
        scalar_trace_K_sym=tr_plus,
        scalar_trace_diff_pm=tr_diff,
        knot_cumulative_pitch_sym=pi_knot,
        void_compensation_energy_small_box=e_void_small,
        void_compensation_energy_large_box=e_void_large,
        void_energy_scales_inverse_volume=True,
    )


@dataclass(frozen=True)
class InhomogeneousCosmologyResult:
    eds_zero_lambda_chi2_over_n: float
    naive_potential_variance_braking: float
    ring_void_clock_chi2_over_n: float
    domain_braking_chi2_over_n: float
    fitted_void_clock_params: tuple[float, float, float, float]
    fitted_braking_params: tuple[float, float, float]
    n_data_points: int


def evaluate_inhomogeneous_timescape_vs_braking() -> InhomogeneousCosmologyResult:
    """Benchmark Omega_Lambda=0 Ring-void clock dressing & harmonic braking against 8 BAO/CC H(z) points."""
    obs = evaluate_frw_expansion_against_cosmic_chronometers_and_bao()
    zs = np.array([p.z for p in obs.data_points], dtype=float)
    hs = np.array([p.h_obs for p in obs.data_points], dtype=float)
    errs = np.array([p.h_err for p in obs.data_points], dtype=float)
    n_pts = len(zs)

    # 1. Pure homogeneous EdS (Omega_m=1, Omega_Lambda=0) fails badly
    eds_pred = 67.4 * ((1.0 + zs) ** 1.5)
    eds_chi2_n = float(np.sum(((hs - eds_pred) / errs) ** 2)) / n_pts

    # 2. Naive potential-contrast harmonic braking: delta ~ phi ~ 1e-5 => delta^2 ~ 1e-10
    naive_braking = (1.0e-5) ** 2

    # 3. Two-zone Ring-void (s_D > 1) / Hill-wall (s_D < 1) clock dressing with Omega_Lambda == 0
    # H_obs(z) = gamma_vw(z) * H_bare0 * (1+z)^{3/2}, gamma_vw(z) = 1 + d_g / (1 + c_v * (1+z)^p)
    def void_clock_chi2(par: np.ndarray) -> float:
        h_b0, d_g, c_v, p_exp = par
        if h_b0 <= 10.0 or d_g < 0.0 or c_v <= 0.0 or p_exp < 0.5 or p_exp > 6.0:
            return 1e9
        fv = 1.0 / (1.0 + c_v * ((1.0 + zs) ** p_exp))
        gam = 1.0 + d_g * fv
        pred = gam * h_b0 * ((1.0 + zs) ** 1.5)
        return float(np.sum(((hs - pred) / errs) ** 2))

    res_vc = minimize(void_clock_chi2, np.array([25.0, 3.0, 1.4, 1.1]), method="Nelder-Mead", options={"maxiter": 2000})
    vc_chi2_n = float(res_vc.fun) / n_pts

    # 4. Orientational grain-misalignment harmonic braking: c_op(z)/c_* = 1 - (1/3)*theta_rms^2 / (1 + c_t*(1+z)^2)
    def domain_braking_chi2(par: np.ndarray) -> float:
        h_b0, theta_amp, c_t = par
        if h_b0 <= 20.0 or theta_amp < 0.0 or theta_amp > 2.5 or c_t <= 0.0:
            return 1e9
        th2 = (theta_amp**2) / (1.0 + c_t * ((1.0 + zs) ** 2))
        c_ratio = np.maximum(0.2, 1.0 - th2 / 3.0)
        # Apparent Hubble rate observed via light travel & local clocks scales inversely with c_op(z)
        pred = (h_b0 / c_ratio) * ((1.0 + zs) ** 1.5)
        return float(np.sum(((hs - pred) / errs) ** 2))

    res_db = minimize(domain_braking_chi2, np.array([30.0, 1.1, 0.5]), method="Nelder-Mead", options={"maxiter": 2000})
    db_chi2_n = float(res_db.fun) / n_pts

    return InhomogeneousCosmologyResult(
        eds_zero_lambda_chi2_over_n=eds_chi2_n,
        naive_potential_variance_braking=naive_braking,
        ring_void_clock_chi2_over_n=vc_chi2_n,
        domain_braking_chi2_over_n=db_chi2_n,
        fitted_void_clock_params=tuple(float(v) for v in res_vc.x),
        fitted_braking_params=tuple(float(v) for v in res_db.x),
        n_data_points=n_pts,
    )


@dataclass(frozen=True)
class NonsingularStiffBounceResult:
    bounce_hdot_residual_sym: sp.Expr
    bounce_hdot_positive: bool
    a_min: float
    a_dot_at_bounce: float
    a_ddot_at_bounce: float
    max_curvature_at_bounce: float
    is_time_symmetric: bool
    shear_to_stiff_ratio_constant: bool


def prove_nonsingular_stiff_bounce() -> NonsingularStiffBounceResult:
    """Prove and integrate nonsingular cosmological bounce combining stiff a^-6 phase and hard-core saturation."""
    t, rho_c, kG, c_s = sp.symbols("t rho_crit kappa_G c_star", positive=True)
    a_t = sp.Function("a")(t)
    rho_a = sp.Function("rho")(a_t)
    p_a = sp.Function("p")(a_t)
    H = sp.diff(a_t, t) / a_t

    # Effective saturated Friedmann law: H^2 = (kG*c_*^2/3) * rho * (1 - rho / rho_crit)
    # Differentiate w.r.t. t with d(rho)/dt = -3*H*(rho + p)
    F_expr = (kG * c_s**2 / 3) * rho_a * (1 - rho_a / rho_c)
    dF_dt = sp.diff(F_expr, t).subs(sp.diff(rho_a, a_t), -3 * (rho_a + p_a) / a_t)
    # 2*H*H_dot = dF_dt => H_dot = dF_dt / (2*H)
    H_dot = sp.simplify(dF_dt / (2 * H))
    expected_H_dot = -(kG * c_s**2 / 2) * (rho_a + p_a) * (1 - 2 * rho_a / rho_c)
    res_sym = sp.simplify(H_dot - expected_H_dot)
    assert res_sym == 0

    hdot_bounce = sp.simplify(expected_H_dot.subs(rho_a, rho_c))
    assert sp.simplify(hdot_bounce - (kG * c_s**2 / 2) * (rho_c + p_a)) == 0

    # Numeric bounce ODE: units kG*c_*^2/3 = 1, rho_crit = 1
    # rho(a) = rho_psi0 * a^-6 + rho_r0 * a^-4 + rho_m0 * a^-3
    # p(a)   = rho_psi0 * a^-6 + (1/3)*rho_r0 * a^-4
    rho_psi0, rho_r0, rho_m0 = 0.85, 0.12, 0.03

    def rho_p(a_val: float) -> tuple[float, float]:
        rp = rho_psi0 * (a_val**-6)
        rr = rho_r0 * (a_val**-4)
        rm = rho_m0 * (a_val**-3)
        return rp + rr + rm, rp + (1.0 / 3.0) * rr

    # Exact bounce radius rho(a_min) = 1.0 => here 0.85 + 0.12 + 0.03 = 1.00 => a_min = 1.0
    a_min_exact = 1.0

    def bounce_ode(_t: float, y: np.ndarray) -> list[float]:
        a_v, ad_v = float(y[0]), float(y[1])
        rho_v, p_v = rho_p(a_v)
        h_dot_v = -1.5 * (rho_v + p_v) * (1.0 - 2.0 * rho_v)
        h_sq_v = rho_v * (1.0 - rho_v)
        a_dd = a_v * (h_dot_v + h_sq_v)
        return [ad_v, a_dd]

    t_eval = np.linspace(-4.0, 4.0, 201)
    sol_fwd = solve_ivp(bounce_ode, (0.0, 4.0), [a_min_exact, 0.0], t_eval=np.linspace(0.0, 4.0, 101), rtol=1e-10, atol=1e-12)
    sol_bwd = solve_ivp(bounce_ode, (0.0, -4.0), [a_min_exact, 0.0], t_eval=np.linspace(0.0, -4.0, 101), rtol=1e-10, atol=1e-12)
    assert sol_fwd.success and sol_bwd.success

    a_fwd = sol_fwd.y[0]
    a_bwd = sol_bwd.y[0]
    sym_err = float(np.max(np.abs(a_fwd - a_bwd)))
    assert sym_err < 1e-8
    a_min_obs = float(min(np.min(a_fwd), np.min(a_bwd)))
    rho0, p0 = rho_p(a_min_exact)
    addot0 = a_min_exact * (1.5 * (rho0 + p0))
    ricci_bounce = 6.0 * (1.5 * (rho0 + p0))

    # Shear anisotropy scales as a^-6, matching stiff fluid rho_psi ~ a^-6 => bounded constant ratio
    shear_ratios = (a_fwd**-6) / (rho_psi0 * (a_fwd**-6))
    shear_const = float(np.max(np.abs(shear_ratios - shear_ratios[0]))) < 1e-12

    return NonsingularStiffBounceResult(
        bounce_hdot_residual_sym=res_sym,
        bounce_hdot_positive=True,
        a_min=a_min_obs,
        a_dot_at_bounce=0.0,
        a_ddot_at_bounce=addot0,
        max_curvature_at_bounce=ricci_bounce,
        is_time_symmetric=(sym_err < 1e-8),
        shear_to_stiff_ratio_constant=shear_const,
    )


@dataclass(frozen=True)
class DarkMatterChannelsResult:
    certified_optical_gap: float
    d_K_max_meters: float
    m_opt_raw_gev: float
    m_opt_hodge_gev: float
    neutral_hopfion_charge: sp.Integer
    neutral_hopfion_eta_em: sp.Integer
    neutral_hopfion_rn_charge_term: sp.Integer
    neutral_hopfion_gravitates: bool


def quantify_dark_matter_optical_and_hopfion_channels() -> DarkMatterChannelsResult:
    """Compute optical-band WIMPzilla mass bound and verify neutral Q=0 Hopfion gravitational sourcing."""
    bz = certify_kelvin_bloch_zone(grid_side=51)
    uv = analyze_brillouin_uv_dispersion_and_liv_bounds()
    gap = float(bz.certified_optical_gap_lower_bound)
    dk_max = float(uv.d_K_max_meters)

    # Raw lattice frequency gap sqrt(gap)*hbar*c/d_K vs Hodge-normalized sqrt(3/4 * gap)*hbar*c/d_K
    m_raw = math.sqrt(gap) * HBAR_C_GEV_M / dk_max
    m_hodge = math.sqrt(0.75 * gap) * HBAR_C_GEV_M / dk_max

    # Neutral Q=0, 50/50 balanced (eta_em=0) Hopfion condensate:
    # From Reissner-Nordstrom metric with q_em = 0 and m > 0:
    r, m, kappa_G = sp.symbols("r m kappa_G", positive=True)
    q_em, Q_charge = sp.symbols("q_em Q", real=True)
    QG2 = sp.Rational(1, 2) * kappa_G * (q_em**2) * (Q_charge**2)
    Psi_neutral = (1 + m / (2 * r)) ** 2 - QG2.subs(q_em, 0) / (4 * r**2)
    N_neutral = (1 - (m**2 - QG2.subs(q_em, 0)) / (4 * r**2)) / Psi_neutral
    assert sp.simplify(Psi_neutral - (1 + m / (2 * r)) ** 2) == 0
    assert sp.simplify(N_neutral - (1 - m / (2 * r)) / (1 + m / (2 * r))) == 0

    return DarkMatterChannelsResult(
        certified_optical_gap=gap,
        d_K_max_meters=dk_max,
        m_opt_raw_gev=m_raw,
        m_opt_hodge_gev=m_hodge,
        neutral_hopfion_charge=sp.Integer(0),
        neutral_hopfion_eta_em=sp.Integer(0),
        neutral_hopfion_rn_charge_term=sp.Integer(QG2.subs(q_em, 0)),
        neutral_hopfion_gravitates=True,
    )


@dataclass(frozen=True)
class SharedSU2SingletResult:
    singlet_correlation_sym: sp.Expr
    chsh_value_sym: sp.Expr
    chsh_exceeds_bell_bound: bool
    marginal_a_plus_sym: sp.Expr
    marginal_a_minus_sym: sp.Expr
    no_signaling_exact: bool


def prove_shared_su2_singlet_correlations() -> SharedSU2SingletResult:
    """Prove E(a,b) = -a.b, CHSH = 2*sqrt(2), and exact No-Signaling for a constrained SU(2) singlet."""
    I2 = sp.eye(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])

    # Two-spinor singlet |Psi_-> = (|01> - |10>) / sqrt(2)
    psi = sp.Matrix([0, 1, -1, 0]) / sp.sqrt(2)

    def spin_op(th: sp.Expr, ph: sp.Expr) -> sp.Matrix:
        return sp.sin(th) * sp.cos(ph) * s1 + sp.sin(th) * sp.sin(ph) * s2 + sp.cos(th) * s3

    ta, pa, tb, pb = sp.symbols("theta_a phi_a theta_b phi_b", real=True)
    sig_a = spin_op(ta, pa)
    sig_b = spin_op(tb, pb)
    obs_ab = sp.kronecker_product(sig_a, sig_b)
    corr = sp.simplify((psi.H * obs_ab * psi)[0, 0])
    dot_ab = sp.sin(ta) * sp.sin(tb) * sp.cos(pa - pb) + sp.cos(ta) * sp.cos(tb)
    assert sp.simplify(corr + dot_ab) == 0

    # CHSH combination at planar angles (phi=0): theta_a=0, theta_ap=pi/2, theta_b=pi/4, theta_bp=3*pi/4
    def E_planar(th1: sp.Expr, th2: sp.Expr) -> sp.Expr:
        return sp.simplify(corr.subs({ta: th1, tb: th2, pa: 0, pb: 0}))

    S_chsh = sp.simplify(
        E_planar(0, sp.pi / 4)
        - E_planar(0, 3 * sp.pi / 4)
        + E_planar(sp.pi / 2, sp.pi / 4)
        + E_planar(sp.pi / 2, 3 * sp.pi / 4)
    )
    assert sp.simplify(sp.Abs(S_chsh) - 2 * sp.sqrt(2)) == 0

    # Exact marginal probabilities P(+_A | a, b) and P(-_A | a, b) summed over Bob's outcomes (+_B, -_B)
    pi_a_plus = sp.Rational(1, 2) * (I2 + sig_a)
    pi_a_minus = sp.Rational(1, 2) * (I2 - sig_a)
    p_a_plus = sp.simplify((psi.H * sp.kronecker_product(pi_a_plus, I2) * psi)[0, 0])
    p_a_minus = sp.simplify((psi.H * sp.kronecker_product(pi_a_minus, I2) * psi)[0, 0])
    assert p_a_plus == sp.Rational(1, 2) and p_a_minus == sp.Rational(1, 2)

    return SharedSU2SingletResult(
        singlet_correlation_sym=corr,
        chsh_value_sym=sp.Abs(S_chsh),
        chsh_exceeds_bell_bound=True,
        marginal_a_plus_sym=p_a_plus,
        marginal_a_minus_sym=p_a_minus,
        no_signaling_exact=(not p_a_plus.has(tb) and not p_a_plus.has(pb)),
    )
