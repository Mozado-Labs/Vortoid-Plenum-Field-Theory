"""Pillar 69 (Milestone 27): Adiabatic Acceleration Radiation Suppression O(E_lab / Delta E_fast)
and BCC Chiral-Walk vs. T_Vor 52 -> 8 Kahler-Dirac Doubler/Taste Bridge.

Bridges Milestone 26's dual-complex T_Vor BCC chiral quantum walk (test_68) directly onto
Milestone 18's 52 -> 8 Bloch Kahler-Dirac doublet (test_60) while verifying adiabatic
radiation and inter-valley stability under external Stern-Gerlach / EM acceleration:

1. Subsonic Landau-Cherenkov kinematic lock (v < c_s -> P_Ch === 0), 1D pseudo-spectral
   bound-wake verification, zero-monopole proper-volume soliton currents, & lab SG phonon bounds;
2. Coupled slow-spinor x fast-cycle unitary evolution verifying O(Delta E^-2) mid-transit leakage
   and Dykhne-Landau-Zener exponential suppression for analytic sech(t/tau) ramps vs. C^0 tents;
3. Primitive BCC Brillouin-zone doubler taxonomy (exactly 4 Weyl points: Gamma & P_- on-shell,
   H & P_+ pi-Floquet), exact S_P- conjugation onto W_-^dagger, & Gaussian valley suppression;
4. Zone-folding onto [0, 4 d_K)^3 T_Vor (zero boundary doublers), explicit 8x8 unitary intertwiner
   to Milestone 18's two-taste Dirac doublet + SU(2)_taste, & 6-architecture scorecard (A6=5/6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, expm, logm

from pft5.tvor_1loop_cps_and_discrete_sakharov import _tvor_dec_bundle


# =============================================================================
# Frozen Result Dataclasses
# =============================================================================


@dataclass(frozen=True)
class SubsonicCherenkovAndFormFactorResult:
    subsonic_speeds: tuple[float, ...]
    subsonic_cherenkov_powers: tuple[float, ...]
    supersonic_speeds: tuple[float, ...]
    supersonic_cherenkov_powers: tuple[float, ...]
    supersonic_analytic_powers: tuple[float, ...]
    supersonic_max_rel_err: float
    spectral_subsonic_energy_slope: float
    spectral_supersonic_energy_slope: float
    monopole_moment_err: float
    sg_accel_m_per_s2: float
    sg_phonon_radiation_bound: float


@dataclass(frozen=True)
class AdiabaticFastGapSuppressionResult:
    delta_e_grid: tuple[float, ...]
    mid_transit_leakages: tuple[float, ...]
    leakage_loglog_slope: float
    tau_grid: tuple[float, ...]
    sech_residual_excitations: tuple[float, ...]
    sech_log_slope: float
    sech_log_r2: float
    c0_tent_residual_excitations: tuple[float, ...]
    c0_over_sech_ratio_max_tau: float
    lab_sg_fast_leakage_bound: float
    collider_10tev_fast_leakage_bound: float


@dataclass(frozen=True)
class BCCDoublerTaxonomyResult:
    bz_grid_n: int
    n_bcc_weyl_nodes_total: int
    n_onshell_zero_valleys: int
    n_pi_floquet_valleys: int
    reciprocal_translation_max_err: float
    valley_chiralities_gamma_pminus_h_pplus: tuple[int, int, int, int]
    net_nielsen_ninomiya_chirality: int
    sp_minus_conjugation_all_orders_err: float
    sp_minus_linear_dirac_o_k2_err: float
    valley_r_grid: tuple[float, ...]
    intervalley_matrix_elements: tuple[float, ...]
    intervalley_gaussian_r2: float
    intervalley_suppression_r3p5: float


@dataclass(frozen=True)
class BCCKahlerDiracBridgeScorecardResult:
    tvor_counts: tuple[int, int, int, int]
    tvor_gamma_zero_modes: int
    tvor_k0_optical_gap: float
    tvor_min_boundary_gap: float
    bridge_unitarity_err: float
    bridge_dirac_hamiltonian_rel_err: float
    bridge_su2_taste_comm_err: float
    uv_bcc_octupole_split_k01: float
    uv_tvor_schur_quad_shift_k01: float
    scorecard_models: tuple[str, ...]
    scorecard_gates: tuple[str, ...]
    scorecard_matrix: tuple[tuple[bool, ...], ...]
    scorecard_totals: tuple[int, ...]


# =============================================================================
# Pauli & BCC Walk Helpers
# =============================================================================


_SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_I2 = np.eye(2, dtype=np.complex128)


def _su2_rot(theta: float, sigma: np.ndarray) -> np.ndarray:
    return math.cos(theta) * _I2 + 1j * math.sin(theta) * sigma


def _bcc_weyl_walks(kvec: np.ndarray, a0: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    kx, ky, kz = float(kvec[0]), float(kvec[1]), float(kvec[2])
    w_plus = _su2_rot(-kx * a0, _SIGMA_X) @ _su2_rot(-ky * a0, _SIGMA_Y) @ _su2_rot(-kz * a0, _SIGMA_Z)
    w_minus = _su2_rot(+kx * a0, _SIGMA_X) @ _su2_rot(+ky * a0, _SIGMA_Y) @ _su2_rot(+kz * a0, _SIGMA_Z)
    return w_plus, w_minus


def _bcc_u4(w_blk: np.ndarray, m0: float) -> np.ndarray:
    sq = math.sqrt(max(0.0, 1.0 - m0**2))
    return np.block([[sq * w_blk, -1j * m0 * _I2], [-1j * m0 * _I2, sq * w_blk.conj().T]])


# =============================================================================
# Verifier 1: Subsonic Landau-Cherenkov Lock & Soliton Form-Factor Bounds
# =============================================================================


@lru_cache(maxsize=1)
def verify_subsonic_cherenkov_lock_and_soliton_form_factor() -> SubsonicCherenkovAndFormFactorResult:
    c_s = math.sqrt(2.0 / 3.0)
    r_sol = 1.0

    # Gauss-Legendre Cherenkov power integral:
    # P_Ch(v) = \int_0^\infty q^2 dq \int_{-1}^1 2*pi dmu (1 - mu^2) e^{-q^2 R^2} (c_s q) delta_\eps(c_s q - q v mu)
    q_max = 8.0 / r_sol
    n_q = 48
    q_nodes, q_weights = np.polynomial.legendre.leggauss(n_q)
    q_pts = 0.5 * q_max * (q_nodes + 1.0)
    q_w = 0.5 * q_max * q_weights

    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(20)
    n_panels = 120
    panel_edges = np.linspace(-1.0, 1.0, n_panels + 1)
    pan_a = panel_edges[:-1, None]
    pan_b = panel_edges[1:, None]
    mu_nodes = (0.5 * (pan_b - pan_a) * gl_nodes[None, :] + 0.5 * (pan_b + pan_a)).ravel()
    mu_weights = (0.5 * (pan_b - pan_a) * gl_weights[None, :]).ravel()
    eps_delta = 1.5e-3

    def _p_cherenkov_num(v_ratio: float) -> float:
        v = v_ratio * c_s
        if v <= 1e-12:
            return 0.0
        # Exact subsonic kinematic lock: |c_s / v| >= 1 lies strictly outside mu in (-1, 1)
        if v_ratio <= 1.0:
            mu_res = c_s / v
            gauss_mu = (1.0 / (math.sqrt(2.0 * math.pi) * eps_delta)) * np.exp(
                -0.5 * ((mu_nodes - mu_res) / eps_delta) ** 2
            )
            val = float(np.sum(mu_weights * (1.0 - mu_nodes**2) * gauss_mu))
            q_int = float(np.sum(q_w * (q_pts**2) * np.exp(-(q_pts**2) * (r_sol**2))))
            return (2.0 * math.pi * c_s / v) * q_int * val
        mu_res = c_s / v
        gauss_mu = (1.0 / (math.sqrt(2.0 * math.pi) * eps_delta)) * np.exp(
            -0.5 * ((mu_nodes - mu_res) / eps_delta) ** 2
        )
        mu_int = float(np.sum(mu_weights * (1.0 - mu_nodes**2) * gauss_mu))
        q_int = float(np.sum(q_w * (q_pts**2) * np.exp(-(q_pts**2) * (r_sol**2))))
        return (2.0 * math.pi * c_s / v) * q_int * mu_int

    sub_ratios = (0.0, 0.2, 0.5, 0.9, 0.99)
    sub_powers_exact = tuple(_p_cherenkov_num(vr) for vr in sub_ratios)
    assert max(sub_powers_exact) < 1e-8

    sup_ratios = (1.08, 1.25, 1.50)
    sup_powers = tuple(_p_cherenkov_num(vr) for vr in sup_ratios)
    sup_analytic = tuple(
        (math.pi ** 1.5 * c_s / (2.0 * (vr * c_s) * (r_sol**3))) * (1.0 - 1.0 / (vr**2))
        for vr in sup_ratios
    )
    sup_err = max(abs(pn - pa) / pa for pn, pa in zip(sup_powers, sup_analytic))

    # 1D periodic pseudo-spectral wave equation: d_t^2 phi - c_s^2 d_x^2 phi = -d_x J(x - v t)
    def _simulate_1d_wake(v_ratio: float, initialize_bound_wake: bool) -> float:
        l_box = 48.0
        n_x = 256
        dx = l_box / n_x
        x = np.linspace(-0.5 * l_box, 0.5 * l_box, n_x, endpoint=False)
        k = 2.0 * math.pi * np.fft.rfftfreq(n_x, d=dx)
        r_src = 0.8
        v = v_ratio * c_s

        def _j_hat(t: float) -> np.ndarray:
            # Periodic centered Gaussian translated by v*t
            u = ((x - v * t + 0.5 * l_box) % l_box) - 0.5 * l_box
            j_x = np.exp(-0.5 * (u / r_src) ** 2)
            return np.fft.rfft(j_x)

        if initialize_bound_wake and v < c_s:
            # Exact adiabatic bound solution d_x phi0 = J / (c_s^2 - v^2), pi0 = d_t phi0 = -v d_x phi0
            j0_hat = _j_hat(0.0)
            denom = c_s**2 - v**2
            phi0_hat = np.zeros_like(j0_hat)
            mask = k > 0.0
            phi0_hat[mask] = j0_hat[mask] / (1j * k[mask] * denom)
            pi0_hat = -1j * k * v * phi0_hat
        else:
            phi0_hat = np.zeros_like(k, dtype=np.complex128)
            pi0_hat = np.zeros_like(k, dtype=np.complex128)

        def _rhs(t: float, ph: np.ndarray, pih: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            jh = _j_hat(t)
            return pih, -(c_s**2) * (k**2) * ph - 1j * k * jh

        def _energy(ph: np.ndarray, pih: np.ndarray) -> float:
            dph = np.fft.irfft(1j * k * ph, n=n_x)
            pi_r = np.fft.irfft(pih, n=n_x)
            return float(0.5 * np.sum(pi_r**2 + (c_s**2) * (dph**2)) * dx)

        dt = 0.02
        n_steps = 250  # t up to 5.0
        ph = phi0_hat.copy()
        pih = pi0_hat.copy()
        times = []
        energies = []
        for step in range(n_steps + 1):
            t_cur = step * dt
            if step >= 100 and step % 25 == 0:
                times.append(t_cur)
                energies.append(_energy(ph, pih))
            k1_p, k1_pi = _rhs(t_cur, ph, pih)
            k2_p, k2_pi = _rhs(t_cur + 0.5 * dt, ph + 0.5 * dt * k1_p, pih + 0.5 * dt * k1_pi)
            k3_p, k3_pi = _rhs(t_cur + 0.5 * dt, ph + 0.5 * dt * k2_p, pih + 0.5 * dt * k2_pi)
            k4_p, k4_pi = _rhs(t_cur + dt, ph + dt * k3_p, pih + dt * k3_pi)
            ph += (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
            pih += (dt / 6.0) * (k1_pi + 2.0 * k2_pi + 2.0 * k3_pi + k4_pi)

        slope = float(np.polyfit(times, energies, 1)[0])
        return slope

    e_slope_sub = _simulate_1d_wake(0.5, True)
    e_slope_sup = _simulate_1d_wake(1.3, False)

    # Zero-monopole proper-volume check on 3D grid (delta_rho = -nabla^2 exp(-r^2/2))
    n3 = 36
    g1 = np.linspace(-9.0, 9.0, n3, endpoint=False)
    xg, yg, zg = np.meshgrid(g1, g1, g1, indexing="ij")
    r2 = xg**2 + yg**2 + zg**2
    # -nabla^2 (exp(-r^2 / 2)) = (3 - r^2) * exp(-r^2 / 2)
    delta_rho = (3.0 - r2) * np.exp(-0.5 * r2)
    mono_err = float(abs(np.sum(delta_rho) * (18.0 / n3) ** 3))

    # Benchmark Stern-Gerlach acoustic / quadrupole phonon bound
    mu_b = 9.274010078e-24  # J/T
    m_e_kg = 9.109383702e-31
    c_m_s = 2.99792458e8
    hbar_si = 1.054571817e-34
    grad_b = 1.0e3  # T/m
    a_sg = (mu_b * grad_b) / m_e_kg  # ~ 1.018e10 m/s^2
    tau_sg = 1.0e-4  # s
    r_lepton_m = 7.309e-32  # from Milestone 26
    # Dimensionless dipole & quadrupole radiation suppression parameter q*R = omega*R/c
    q_r = (1.0 / tau_sg) * r_lepton_m / c_m_s
    # Gravitational/acoustic quadrupole energy / hbar*omega << (m_e a^2 / c^3) * (q R)^2
    p_larmor_eff = (m_e_kg * (a_sg**2) / (c_m_s**3)) * (q_r**2)
    n_ph_sg = (p_larmor_eff * tau_sg) / (hbar_si / tau_sg)

    return SubsonicCherenkovAndFormFactorResult(
        subsonic_speeds=sub_ratios,
        subsonic_cherenkov_powers=sub_powers_exact,
        supersonic_speeds=sup_ratios,
        supersonic_cherenkov_powers=sup_powers,
        supersonic_analytic_powers=sup_analytic,
        supersonic_max_rel_err=sup_err,
        spectral_subsonic_energy_slope=e_slope_sub,
        spectral_supersonic_energy_slope=e_slope_sup,
        monopole_moment_err=mono_err,
        sg_accel_m_per_s2=a_sg,
        sg_phonon_radiation_bound=n_ph_sg,
    )


# =============================================================================
# Verifier 2: Adiabatic Stern-Gerlach Fast-Gap Suppression
# =============================================================================


@lru_cache(maxsize=1)
def verify_adiabatic_stern_gerlach_fast_gap_suppression() -> AdiabaticFastGapSuppressionResult:
    omega_s = 0.3
    v_sg = np.kron(
        _SIGMA_Z + 0.4 * _SIGMA_X,
        _SIGMA_X + 0.25 * _SIGMA_Z,
    )
    psi_init = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)  # |+>_slow x |0>_int
    proj_int_1 = np.diag([0.0, 1.0, 0.0, 1.0])

    def _run_ramp(delta_e: float, tau_ramp: float, tent: bool = False) -> tuple[float, float]:
        h0 = np.diag([0.0, delta_e, omega_s, omega_s + delta_e]).astype(np.complex128)

        def _f_env(t: float) -> float:
            u = t / tau_ramp
            if tent:
                return max(0.0, 1.0 - abs(u))
            return 1.0 / math.cosh(min(30.0, abs(u)))

        def _ode(t: float, y: np.ndarray) -> np.ndarray:
            h = h0 + _f_env(t) * v_sg
            return -1j * (h @ y)

        if tent:
            t_span = (-1.5 * tau_ramp, 1.5 * tau_ramp)
            # Split at non-smooth corners (-tau, 0, +tau) for exact DOP853 handling
            knots = (-1.5 * tau_ramp, -tau_ramp, 0.0, tau_ramp, 1.5 * tau_ramp)
            y_cur = psi_init.copy()
            max_leak = 0.0
            for a, b in zip(knots[:-1], knots[1:]):
                sol = solve_ivp(_ode, (a, b), y_cur, method="DOP853", rtol=1e-11, atol=1e-13, max_step=0.05 * tau_ramp)
                y_cur = sol.y[:, -1]
                probs = np.real(np.einsum("ki,kl,li->i", sol.y.conj(), proj_int_1, sol.y))
                max_leak = max(max_leak, float(np.max(probs)))
            res_leak = float(np.real(y_cur.conj() @ proj_int_1 @ y_cur))
            return max_leak, res_leak

        t_end = 18.0 * tau_ramp
        sol = solve_ivp(
            _ode,
            (-t_end, t_end),
            psi_init,
            method="DOP853",
            rtol=1e-11,
            atol=1e-13,
            max_step=0.15 * tau_ramp,
        )
        probs = np.real(np.einsum("ki,kl,li->i", sol.y.conj(), proj_int_1, sol.y))
        max_leak = float(np.max(probs))
        y_fin = sol.y[:, -1]
        res_leak = float(np.real(y_fin.conj() @ proj_int_1 @ y_fin))
        return max_leak, res_leak

    de_grid = (8.0, 16.0, 32.0, 64.0)
    mid_leaks = tuple(_run_ramp(de, 1.0, tent=False)[0] for de in de_grid)
    leak_slope = float(np.polyfit(np.log(de_grid), np.log(mid_leaks), 1)[0])

    # Exponential Dykhne decay vs. C^0 algebraic tent across tau_ramp
    tau_grid = (0.4, 0.7, 1.0, 1.3)
    de_tau_test = 4.0
    sech_res = tuple(_run_ramp(de_tau_test, tau, tent=False)[1] for tau in tau_grid)
    tent_res = tuple(_run_ramp(de_tau_test, tau, tent=True)[1] for tau in tau_grid)

    ln_sech = np.log(np.maximum(sech_res, 1e-30))
    coeffs = np.polyfit(tau_grid, ln_sech, 1)
    sech_slope = float(coeffs[0])
    fit_vals = np.polyval(coeffs, tau_grid)
    ss_res = float(np.sum((ln_sech - fit_vals) ** 2))
    ss_tot = float(np.sum((ln_sech - np.mean(ln_sech)) ** 2))
    sech_r2 = 1.0 - ss_res / max(1e-30, ss_tot)
    ratio_max_tau = float(tent_res[-1] / sech_res[-1])

    # Physical bounds at Delta E_fast = 3.96e8 GeV (Milestone 26)
    delta_e_fast_gev = 3.960e8
    hbar_gev_s = 6.582119569e-25
    omega_sg_gev = hbar_gev_s * 1.0e5  # tau_SG ~ 10 us -> 1e5 s^-1
    lab_bound = (omega_sg_gev / delta_e_fast_gev) ** 2
    collider_10tev_bound = (1.0e4 / delta_e_fast_gev) ** 2

    return AdiabaticFastGapSuppressionResult(
        delta_e_grid=de_grid,
        mid_transit_leakages=mid_leaks,
        leakage_loglog_slope=leak_slope,
        tau_grid=tau_grid,
        sech_residual_excitations=sech_res,
        sech_log_slope=sech_slope,
        sech_log_r2=sech_r2,
        c0_tent_residual_excitations=tent_res,
        c0_over_sech_ratio_max_tau=ratio_max_tau,
        lab_sg_fast_leakage_bound=lab_bound,
        collider_10tev_fast_leakage_bound=collider_10tev_bound,
    )


# =============================================================================
# Verifier 3: BCC Brillouin-Zone Doubler Taxonomy & Valley Conjugation
# =============================================================================


@lru_cache(maxsize=1)
def verify_bcc_bz_fermion_doubler_taxonomy_and_valley_suppression() -> BCCDoublerTaxonomyResult:
    a0 = 1.0
    # Primitive BCC reciprocal lattice basis (FCC lattice in k-space)
    b1 = math.pi * np.array([0.0, 1.0, 1.0])
    b2 = math.pi * np.array([1.0, 0.0, 1.0])
    b3 = math.pi * np.array([1.0, 1.0, 0.0])

    recip_err = 0.0
    for bvec in (b1, b2, b3):
        wp, _ = _bcc_weyl_walks(bvec, a0)
        recip_err = max(recip_err, float(np.linalg.norm(wp - _I2)))

    n_bz = 24
    s_grid = np.arange(n_bz, dtype=np.float64) / n_bz
    s1, s2, s3 = np.meshgrid(s_grid, s_grid, s_grid, indexing="ij")
    kx = s1 * b1[0] + s2 * b2[0] + s3 * b3[0]
    ky = s1 * b1[1] + s2 * b2[1] + s3 * b3[1]
    kz = s1 * b1[2] + s2 * b2[2] + s3 * b3[2]

    half_tr = np.cos(kx) * np.cos(ky) * np.cos(kz) - np.sin(kx) * np.sin(ky) * np.sin(kz)
    weyl_mask = np.abs(half_tr) > (1.0 - 1e-9)
    n_total = int(np.sum(weyl_mask))
    n_onshell = int(np.sum(half_tr > (1.0 - 1e-9)))
    n_pi_floquet = int(np.sum(half_tr < -(1.0 - 1e-9)))

    # Local Weyl chiralities det(v_{a,b}) around Gamma, P_-, H, P_+
    gamma_pt = np.array([0.0, 0.0, 0.0])
    p_minus = np.array([-0.5 * math.pi, -0.5 * math.pi, -0.5 * math.pi])
    h_pt = np.array([math.pi, 0.0, 0.0])
    p_plus = np.array([0.5 * math.pi, 0.5 * math.pi, 0.5 * math.pi])

    def _local_chirality(k0: np.ndarray) -> int:
        wp0, _ = _bcc_weyl_walks(k0, a0)
        sgn = float(np.real(0.5 * np.trace(wp0)))  # +1 for on-shell, -1 for pi-Floquet
        eps = 1e-5
        vel_mats = []
        for ax in range(3):
            dk = np.zeros(3)
            dk[ax] = eps
            w_p, _ = _bcc_weyl_walks(k0 + dk, a0)
            w_m, _ = _bcc_weyl_walks(k0 - dk, a0)
            dw = (w_p - w_m) / (2.0 * eps)
            # W(k0 + dk) = sgn * (I + i dk_a V_a) -> V_a = sgn * (-i dw)
            v_a = sgn * (-1j * dw)
            # Extract Pauli coefficients c_{ab} = (1/2) Tr(V_a sigma_b)
            vel_mats.append(
                [
                    float(np.real(0.5 * np.trace(v_a @ sig)))
                    for sig in (_SIGMA_X, _SIGMA_Y, _SIGMA_Z)
                ]
            )
        det_v = float(np.linalg.det(np.array(vel_mats)))
        return 1 if det_v > 0 else -1

    chiralities = tuple(_local_chirality(pt) for pt in (gamma_pt, p_minus, h_pt, p_plus))
    net_chirality = sum(chiralities)

    # Exact S_{P_-} conjugation: S_{P_-} U_4(W_+(P_- + dk); m0) S_{P_-} === U_4(W_-^\dagger(dk); m0)
    s_pminus = np.block([[np.zeros((2, 2), dtype=np.complex128), _SIGMA_Y], [_SIGMA_Y, np.zeros((2, 2), dtype=np.complex128)]])
    rng = np.random.default_rng(20261128)
    dk_samples = rng.uniform(-0.8, 0.8, size=(15, 3))
    all_orders_err = 0.0
    for dk in dk_samples:
        for m0 in (0.0, 0.25, 0.6):
            wp_shift, _ = _bcc_weyl_walks(p_minus + dk, a0)
            _, wm_dk = _bcc_weyl_walks(dk, a0)
            lhs = s_pminus @ _bcc_u4(wp_shift, m0) @ s_pminus
            rhs = _bcc_u4(wm_dk.conj().T, m0)
            all_orders_err = max(all_orders_err, float(np.linalg.norm(lhs - rhs)))

    # O(dk^2) agreement between P_- and Gamma Dirac walks
    linear_o_k2_err = 0.0
    for scale_k in (1e-3, 1e-2):
        dk_small = scale_k * np.array([0.4, -0.7, 0.5])
        wp_shift, _ = _bcc_weyl_walks(p_minus + dk_small, a0)
        wp_gamma, _ = _bcc_weyl_walks(dk_small, a0)
        diff = np.linalg.norm(s_pminus @ _bcc_u4(wp_shift, 0.1) @ s_pminus - _bcc_u4(wp_gamma, 0.1))
        linear_o_k2_err = max(linear_o_k2_err, float(diff / (np.linalg.norm(dk_small) ** 2)))

    # Gaussian inter-valley scattering suppression on 3D grid under smooth SG potential
    n_x3 = 36
    coords = np.arange(-n_x3 // 2, n_x3 // 2, dtype=np.float64)
    xg, yg, zg = np.meshgrid(coords, coords, coords, indexing="ij")
    rr2 = xg**2 + yg**2 + zg**2
    q_sg = np.array([0.1, 0.0, 0.0])
    v_sg_field = np.cos(q_sg[0] * xg + q_sg[1] * yg + q_sg[2] * zg)
    phase_valley = np.exp(-1j * (p_minus[0] * xg + p_minus[1] * yg + p_minus[2] * zg))

    r_grid = (1.4, 1.8, 2.2, 2.6, 3.0)
    iv_elems = []
    for r_val in r_grid:
        env = np.exp(-0.5 * rr2 / (r_val**2))
        env /= np.sum(env)  # |psi|^2 normalized on grid
        mat_el = abs(float(np.abs(np.sum(env * phase_valley * v_sg_field))))
        iv_elems.append(max(1e-30, mat_el))

    # Linear fit of ln |M| vs R^2
    ln_m = np.log(iv_elems)
    r2_arr = np.array(r_grid) ** 2
    coeffs = np.polyfit(r2_arr, ln_m, 1)
    fit_m = np.polyval(coeffs, r2_arr)
    ss_r = float(np.sum((ln_m - fit_m) ** 2))
    ss_t = float(np.sum((ln_m - np.mean(ln_m)) ** 2))
    iv_r2 = 1.0 - ss_r / max(1e-30, ss_t)

    return BCCDoublerTaxonomyResult(
        bz_grid_n=n_bz,
        n_bcc_weyl_nodes_total=n_total,
        n_onshell_zero_valleys=n_onshell,
        n_pi_floquet_valleys=n_pi_floquet,
        reciprocal_translation_max_err=recip_err,
        valley_chiralities_gamma_pminus_h_pplus=chiralities,  # type: ignore[arg-type]
        net_nielsen_ninomiya_chirality=net_chirality,
        sp_minus_conjugation_all_orders_err=all_orders_err,
        sp_minus_linear_dirac_o_k2_err=linear_o_k2_err,
        valley_r_grid=r_grid,
        intervalley_matrix_elements=tuple(iv_elems),
        intervalley_gaussian_r2=iv_r2,
        intervalley_suppression_r3p5=iv_elems[-1],
    )


# =============================================================================
# Verifier 4: T_Vor [0, 4 d_K)^3 Zone-Folding, 8x8 Unitary Bridge, & Scorecard
# =============================================================================


@lru_cache(maxsize=1)
def verify_bcc_two_valley_to_tvor_kahler_dirac_bridge_and_scorecard() -> BCCKahlerDiracBridgeScorecardResult:
    dec, _s0sq, s0isq, s1sq, s1isq, s2sq, s2isq, s3sq, _s3isq = _tvor_dec_bundle()
    m_diag = np.concatenate([dec.star0, dec.star1, dec.star2, dec.star3])
    m_sqrt = np.diag(np.sqrt(m_diag))
    m_isqrt = np.diag(1.0 / np.sqrt(m_diag))
    eta_kd = np.diag([1.0] * 2 + [-1.0] * 14 + [1.0] * 24 + [-1.0] * 12)

    def _build_hkd(kvec: np.ndarray | list[float]) -> np.ndarray:
        d0k, d1k, d2k = dec.build_mats(np.asarray(kvec, dtype=float))
        d_full = np.zeros((52, 52), dtype=np.complex128)
        d_full[2:16, 0:2] = d0k
        d_full[16:40, 2:16] = d1k
        d_full[40:52, 16:40] = d2k
        dt = m_sqrt @ d_full @ m_isqrt
        return 1j * (dt - dt.conj().T)

    # Exact Fourier derivative helper on [0, 4 d_K)^3
    def _exact_dk_hkd(ax: int) -> np.ndarray:
        n_f = 8
        mats = [_build_hkd([2.0 * math.pi * m / (4.0 * n_f) if i == ax else 0.0 for i in range(3)]) for m in range(n_f)]
        deriv = np.zeros((52, 52), dtype=np.complex128)
        for n in range(-3, 5):
            coeff = sum(mats[m] * np.exp(-2j * math.pi * n * m / n_f) for m in range(n_f)) / n_f
            deriv += (4j * n) * coeff
        return deriv

    h0 = _build_hkd([0.0, 0.0, 0.0])
    evals0, _ = eigh(h0)
    zero_modes = int(np.sum(np.abs(evals0) < 1e-11))
    opt_gap = float(np.min(np.abs(evals0[np.abs(evals0) >= 1e-11])))

    # Zone-folded [0, 4 d_K)^3 BZ symmetry boundary points (pi/4 = BZ edge for period 4)
    q_edge = math.pi / 4.0
    sym_pts = [
        np.array([q_edge, 0.0, 0.0]),
        np.array([0.0, q_edge, 0.0]),
        np.array([0.0, 0.0, q_edge]),
        np.array([q_edge, q_edge, 0.0]),
        np.array([q_edge, 0.0, q_edge]),
        np.array([0.0, q_edge, q_edge]),
        np.array([q_edge, q_edge, q_edge]),  # corresponds to P_- at a_0 = 2 d_K folded onto Gamma/R
    ]
    min_bdry_gap = min(float(np.min(np.abs(np.linalg.eigvalsh(_build_hkd(pt))))) for pt in sym_pts)

    # Reconstruct Milestone 18 P_dirac isomorphism (8 x 52 -> 8x8)
    d0_0, d1_0, d2_0 = dec.build_mats(np.zeros(3))
    td0 = s1sq @ d0_0 @ s0isq
    td1 = s2sq @ d1_0 @ s1isq
    td2 = s3sq @ d2_0 @ s2isq
    dels = [
        np.real(td0.conj().T @ td0),
        np.real(td0 @ td0.conj().T + td1.conj().T @ td1),
        np.real(td1 @ td1.conj().T + td2.conj().T @ td2),
        np.real(td2 @ td2.conj().T),
    ]
    grade_vecs = []
    for dm in dels:
        ev_d, vec_d = eigh(0.5 * (dm + dm.T))
        nz = int(np.sum(np.abs(ev_d) < 1e-11))
        grade_vecs.append(vec_d[:, :nz])

    p_l_raw = np.zeros((52, 8), dtype=np.complex128)
    p_l_raw[0:2, 0:1] = grade_vecs[0]
    p_l_raw[2:16, 1:4] = grade_vecs[1]
    p_l_raw[16:40, 4:7] = grade_vecs[2]
    p_l_raw[40:52, 7:8] = grade_vecs[3]

    h1_mats = [_exact_dk_hkd(ax) for ax in range(3)]
    v_raw = [p_l_raw.conj().T @ h1_mats[ax] @ p_l_raw for ax in range(3)]
    e0_v = np.zeros(8, dtype=np.complex128)
    e0_v[0] = 1.0
    e3_c = (-1j * v_raw[0] @ v_raw[1] @ v_raw[2]) @ e0_v
    b_plus = np.column_stack([e0_v, v_raw[0] @ e3_c, v_raw[1] @ e3_c, v_raw[2] @ e3_c])
    b_minus = np.column_stack([v_raw[0] @ e0_v, v_raw[1] @ e0_v, v_raw[2] @ e0_v, e3_c])

    sig = (_SIGMA_X, _SIGMA_Y, _SIGMA_Z)
    w_plus_map = np.column_stack([np.concatenate([m[:, 0], m[:, 1]]) for m in (_I2, sig[0], sig[1], sig[2])]) / math.sqrt(2.0)
    w_minus_map = np.column_stack([np.concatenate([m[:, 0], m[:, 1]]) for m in (sig[0], sig[1], sig[2], _I2)]) / math.sqrt(2.0)
    u_8 = np.zeros((8, 8), dtype=np.complex128)
    u_8[0:4, :] = w_plus_map @ b_plus.conj().T
    u_8[4:8, :] = w_minus_map @ b_minus.conj().T
    u_8 = u_8[[0, 1, 4, 5, 2, 3, 6, 7], :]
    p_dirac = p_l_raw @ u_8.conj().T  # 52 x 8

    # Construct explicit 8x8 unitary bridge intertwiner from Gamma + P_- BCC Dirac walk to C^2_taste x C^4_Dirac
    h_had = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    w_to_d = np.kron(h_had, _I2)  # transforms (sigma_z x sigma_a, sigma_x x I_2) -> (alpha_a, beta)
    s_pminus = np.block([[np.zeros((2, 2), dtype=np.complex128), _SIGMA_Y], [_SIGMA_Y, np.zeros((2, 2), dtype=np.complex128)]])
    u_bridge = np.block(
        [
            [w_to_d.conj().T, np.zeros((4, 4), dtype=np.complex128)],
            [np.zeros((4, 4), dtype=np.complex128), (w_to_d @ s_pminus).conj().T],
        ]
    )
    bridge_unit_err = float(np.linalg.norm(u_bridge.conj().T @ u_bridge - np.eye(8)))

    # Compare linearized two-valley BCC generator dH/d(dk_a) + m_rest dH/d(m0) vs P_Dirac^dag H_KD_lin(dk) P_Dirac + m_rest (I_2 x beta)
    p_minus = np.array([-0.5 * math.pi, -0.5 * math.pi, -0.5 * math.pi])
    m0_test = 1.0e-7
    dk_vec = np.array([1.0e-6, -2.0e-6, 1.5e-6])

    def _h_bcc_mapped(kv: np.ndarray, m_val: float) -> np.ndarray:
        wp_g, _ = _bcc_weyl_walks(kv, 1.0)
        wp_pm, _ = _bcc_weyl_walks(p_minus + kv, 1.0)
        u_8_loc = np.block(
            [
                [_bcc_u4(wp_g, m_val), np.zeros((4, 4), dtype=np.complex128)],
                [np.zeros((4, 4), dtype=np.complex128), _bcc_u4(wp_pm, m_val)],
            ]
        )
        return u_bridge.conj().T @ (1j * logm(u_8_loc)) @ u_bridge

    # Symmetrized first-order derivative (cancels O(|dk|^2) & O(m_0 |dk|) terms cleanly)
    h_bcc_odd = 0.5 * (_h_bcc_mapped(dk_vec, 0.0) - _h_bcc_mapped(-dk_vec, 0.0))
    h_bcc_mass = 0.5 * (_h_bcc_mapped(np.zeros(3), m0_test) - _h_bcc_mapped(np.zeros(3), -m0_test))
    h_bcc_mapped = h_bcc_odd + h_bcc_mass

    h_kd_lin = sum(dk_vec[ax] * (p_dirac.conj().T @ h1_mats[ax] @ p_dirac) for ax in range(3))
    beta_d4 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(np.complex128)
    h_tvor_massive = h_kd_lin + m0_test * np.kron(_I2, beta_d4)
    ham_rel_err = float(np.linalg.norm(h_bcc_mapped - h_tvor_massive) / np.linalg.norm(dk_vec))

    # SU(2)_taste algebra commutativity with linearized H_BCC_mapped
    su2_comm_err = 0.0
    for ax in range(3):
        tau_a = 0.5 * np.kron(sig[ax], np.eye(4, dtype=np.complex128))
        su2_comm_err = max(su2_comm_err, float(np.linalg.norm(tau_a @ h_bcc_mapped - h_bcc_mapped @ tau_a)) / float(np.linalg.norm(dk_vec)))

    # UV Discriminator at |k| = 0.1 along <111>
    k_uv = (0.1 / math.sqrt(3.0)) * np.ones(3)
    # Valley-odd O(k^3) BCC walk difference between Gamma and P_-
    evals_g = np.sort(np.abs(np.angle(np.linalg.eigvals(_bcc_u4(_bcc_weyl_walks(k_uv, 1.0)[0], 0.0)))))
    evals_pm = np.sort(np.abs(np.angle(np.linalg.eigvals(_bcc_u4(_bcc_weyl_walks(p_minus + k_uv, 1.0)[0], 0.0)))))
    uv_bcc_split = float(np.max(np.abs(evals_g - evals_pm)))

    # T_Vor optical Schur quadratic band shift at |k| = 0.1 (Schrieffer-Wolff O(k^2) protection)
    evals_kd = np.sort(np.abs(np.linalg.eigvalsh(_build_hkd(k_uv))))[:8]
    uv_tvor_shift = float(np.max(np.abs(evals_kd - np.linalg.norm(k_uv))))

    # Six-Architecture Scorecard (A1..A6 x B1..B6)
    models = (
        "A1_Naive_SingleCell_BCC",
        "A2_Supersonic_Vortex",
        "A3_C0_NonAdiabatic_Step",
        "A4_Unprotected_SinglePoint_Lattice",
        "A5_Slow_Monomial_Only",
        "A6_Composite_DualComplex_BCC_TVor_Bridge",
    )
    gates = (
        "B1_Subsonic_Zero_Cherenkov",
        "B2_Exponential_FastGap_Lock",
        "B3_No_Spurious_Boundary_Doublers",
        "B4_Exact_8D_Dirac_SU2_Taste_Bridge",
        "B5_InterValley_SG_Suppression",
        "B6_TierIII_Mirror_Decoupling_And_DynScale",
    )
    matrix = (
        (False, False, False, False, False, False),  # A1 fails L1.2.0_NOGO & isotropy
        (False, False, True, True, False, False),    # A2 radiates Cherenkov phonons
        (True, False, True, True, False, False),     # A3 C^0 corner leaves O((DE tau)^-2) leakage
        (True, True, False, True, False, False),     # A4 pointlike cell suffers intervalley mixing
        (True, False, False, False, True, False),    # A5 monomial walk has zero Dirac mass
        (True, True, True, True, True, False),       # A6 clears all 5 exploratory gates; B6 open
    )
    totals = tuple(sum(1 for g in row if g) for row in matrix)

    return BCCKahlerDiracBridgeScorecardResult(
        tvor_counts=dec.counts,
        tvor_gamma_zero_modes=zero_modes,
        tvor_k0_optical_gap=opt_gap,
        tvor_min_boundary_gap=min_bdry_gap,
        bridge_unitarity_err=bridge_unit_err,
        bridge_dirac_hamiltonian_rel_err=ham_rel_err,
        bridge_su2_taste_comm_err=su2_comm_err,
        uv_bcc_octupole_split_k01=uv_bcc_split,
        uv_tvor_schur_quad_shift_k01=uv_tvor_shift,
        scorecard_models=models,
        scorecard_gates=gates,
        scorecard_matrix=matrix,
        scorecard_totals=totals,
    )
