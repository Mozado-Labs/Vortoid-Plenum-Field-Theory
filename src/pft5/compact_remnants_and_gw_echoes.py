"""Horizonless Poloidal-Hill remnants: finite tortoise depth, unitary core reflection & GW echoes."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import find_peaks, hilbert

from pft5.unified_coupled_action import solve_self_consistent_gravitating_soliton_bvp


@dataclass(frozen=True)
class CoupledSolitonTortoiseResult:
    epsilon_G: float
    min_lapse: float
    origin_lapse: float
    finite_tortoise_depth_at_10: float
    origin_pot_prefactor: float


def prove_finite_tortoise_depth_on_coupled_soliton() -> CoupledSolitonTortoiseResult:
    """Verify strictly positive lapse and finite tortoise coordinate on epsilon_G = 0.08 BVP."""
    bvp = solve_self_consistent_gravitating_soliton_bvp(epsilon_G=0.08, r_max=1000.0)
    mask = bvp.r_grid <= 10.0
    r_sub = bvp.r_grid[mask]
    N_sub = bvp.N_grid[mask]
    Psi_sub = bvp.Psi_grid[mask]

    min_N = float(np.min(N_sub))
    assert min_N > 0.0
    # Add regular [0, r_min] linear piece plus trapezoidal integral over BVP grid
    dr_star_0 = float(Psi_sub[0] / N_sub[0]) * float(r_sub[0])
    r_star_10 = dr_star_0 + float(np.trapezoid(Psi_sub / N_sub, r_sub))
    assert math.isfinite(r_star_10) and r_star_10 > 0.0

    pref_0 = float((N_sub[0] / Psi_sub[0]) ** 2)
    return CoupledSolitonTortoiseResult(
        epsilon_G=0.08,
        min_lapse=min_N,
        origin_lapse=float(N_sub[0]),
        finite_tortoise_depth_at_10=r_star_10,
        origin_pot_prefactor=pref_0,
    )


@dataclass(frozen=True)
class UnitaryEchoesResult:
    cavity_tortoise_width: float
    expected_echo_delay: float
    max_symplectic_energy_rel_drift: float
    t_grid: np.ndarray
    u_obs_waveform: np.ndarray
    burst_times: tuple[float, ...]
    n_post_ringdown_echoes: int
    measured_echo_delay: float
    delay_rel_error: float


def simulate_1plus1d_unitary_ringdown_and_gw_echoes() -> UnitaryEchoesResult:
    """Evolve unitary 1+1D GW perturbations on a horizonless Poloidal-Hill cavity with echoes."""
    # Analytical horizonless Poloidal-Hill compact metric in isotropic M = m = 1 units
    m_mass = 1.0
    eta_core = 0.015  # smooth lapse floor at pseudo-throat r = 0.5
    r_core_reg = 0.35

    r_dense = np.linspace(0.0, 220.0, 14000)
    N_metric = np.sqrt(((r_dense - 0.5 * m_mass) ** 2 + eta_core**2) / ((r_dense + 0.5 * m_mass) ** 2))
    Psi_metric = (1.0 + 0.5 * m_mass / np.sqrt(r_dense**2 + r_core_reg**2)) ** 2
    R_areal = r_dense * Psi_metric

    # Tortoise integral from r = 0 outward
    integrand = Psi_metric / N_metric
    r_star_dense = np.zeros_like(r_dense)
    r_star_dense[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(r_dense))

    # Effective l=2 Regge-Wheeler photon-sphere barrier smoothed inside the core bounce radius
    R_reg = np.sqrt(R_areal**2 + 0.40**2)
    m_loc = m_mass * (r_dense**3) / (r_dense**3 + 0.05**3)
    V_rw_dense = (N_metric**2) * (6.0 / (R_reg**2) - 6.0 * m_loc / (R_reg**3))
    V_rw_dense = np.maximum(0.0, V_rw_dense)

    # Locate photon-sphere barrier peak outside throat
    throat_mask = r_dense > 0.7
    peak_local_idx = int(np.argmax(V_rw_dense[throat_mask]))
    barrier_idx = int(np.flatnonzero(throat_mask)[peak_local_idx])
    r_star_bar = float(r_star_dense[barrier_idx])
    V_bar = float(V_rw_dense[barrier_idx])

    # Uniform tortoise spatial grid r_* in [0, L_box] well beyond observer so zero outer reflections occur
    L_box = 540.0
    dr_star = 0.10
    r_star = np.arange(0.0, L_box + 0.5 * dr_star, dr_star)
    V_eff = np.interp(r_star, r_star_dense, V_rw_dense)
    V_eff[0] = 0.0
    V_eff[-1] = 0.0

    # Symplectic leapfrog: Courant c = dt / dr_* = 0.45
    dt = 0.45 * dr_star
    inv_dr2 = 1.0 / (dr_star**2)

    # Launch ingoing Gaussian wave packet just outside the photon-sphere barrier
    r_init = r_star_bar + 12.0
    sig = 3.0
    omega_carr = 0.90 * math.sqrt(V_bar)
    # Exact WKB round-trip cavity delay between core wall and photon-sphere turning point
    cav_mask = (r_star > 0.1) & (r_star < r_star_bar) & (V_eff < (omega_carr**2) * 0.999)
    r_cav_grid = r_star[cav_mask]
    vg_inv = 1.0 / np.sqrt(1.0 - V_eff[cav_mask] / (omega_carr**2))
    cavity_width = float(r_cav_grid[-1] - r_cav_grid[0])
    expected_dt = 2.0 * float(np.trapezoid(vg_inv, r_cav_grid))

    u_0 = np.exp(-0.5 * ((r_star - r_init) / sig) ** 2) * np.cos(omega_carr * (r_star - r_init))
    # Smoothly zero boundary at wall r_* = 0 and L_box
    u_0[0] = 0.0
    u_0[-1] = 0.0

    # Ingoing wave: du/dt = +du/dr_* initially
    du_dr_0 = np.gradient(u_0, dr_star)
    du_dt_0 = +du_dr_0
    lap_0 = np.zeros_like(u_0)
    lap_0[1:-1] = (u_0[2:] - 2.0 * u_0[1:-1] + u_0[:-2]) * inv_dr2
    u_prev = u_0 - dt * du_dt_0 + 0.5 * (dt**2) * (lap_0 - V_eff * u_0)
    u_prev[0] = 0.0
    u_prev[-1] = 0.0

    def symplectic_energy(u_new: np.ndarray, u_old: np.ndarray) -> float:
        ut = (u_new - u_old) / dt
        dux_new = (u_new[1:] - u_new[:-1]) / dr_star
        dux_old = (u_old[1:] - u_old[:-1]) / dr_star
        return 0.5 * float(np.sum(ut**2) + np.sum(dux_new * dux_old) + np.sum(V_eff * u_new * u_old)) * dr_star

    E_init = symplectic_energy(u_0, u_prev)
    max_energy_err = 0.0

    t_max = 300.0
    n_steps = int(round(t_max / dt))
    r_obs = r_star_bar + 36.0
    obs_idx = int(round(r_obs / dr_star))

    t_vals = np.empty(n_steps, dtype=float)
    u_obs = np.empty(n_steps, dtype=float)

    u_cur = u_0.copy()
    u_old = u_prev.copy()
    dt2 = dt**2
    c2_coeff = dt2 * inv_dr2

    for step in range(n_steps):
        t_cur = step * dt
        t_vals[step] = t_cur
        u_obs[step] = float(u_cur[obs_idx])

        u_next = np.zeros_like(u_cur)
        u_next[1:-1] = (
            2.0 * u_cur[1:-1]
            - u_old[1:-1]
            + c2_coeff * (u_cur[2:] - 2.0 * u_cur[1:-1] + u_cur[:-2])
            - dt2 * V_eff[1:-1] * u_cur[1:-1]
        )
        E_cur = symplectic_energy(u_next, u_cur)
        rel_drift = abs(E_cur - E_init) / max(E_init, 1e-15)
        max_energy_err = max(max_energy_err, rel_drift)

        u_old = u_cur
        u_cur = u_next

    # Smooth analytic Hilbert envelope excluding endpoint artifacts
    env = np.abs(hilbert(u_obs))
    env[t_vals < 20.0] = 0.0
    env[t_vals > t_max - 12.0] = 0.0

    burst_idx, _ = find_peaks(env, height=0.02 * float(np.max(env)), distance=int(round(0.65 * expected_dt / dt)))
    burst_times = tuple(float(t_vals[i]) for i in burst_idx)
    assert len(burst_times) >= 3  # Prompt ringdown + at least 2 distinct echoes

    echo_delays = np.diff(burst_times[1:])
    meas_delay = float(np.mean(echo_delays)) if len(echo_delays) > 0 else float(burst_times[1] - burst_times[0])
    delay_err = abs(meas_delay - expected_dt) / expected_dt

    return UnitaryEchoesResult(
        cavity_tortoise_width=cavity_width,
        expected_echo_delay=expected_dt,
        max_symplectic_energy_rel_drift=max_energy_err,
        t_grid=t_vals,
        u_obs_waveform=u_obs,
        burst_times=burst_times,
        n_post_ringdown_echoes=len(burst_times) - 1,
        measured_echo_delay=meas_delay,
        delay_rel_error=delay_err,
    )
