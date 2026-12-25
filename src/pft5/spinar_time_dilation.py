"""Pillar 9: Microscopic Spinar deformation time-dilation & neighbor-variance braking laws."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
import sympy as sp

from pft5.spinar_cell import PERIOD, compute_exact_vortex_family, kelvin_center_vertices


@dataclass(frozen=True)
class MicroscopicClockLawResult:
    transfer_speed_1pn_series: sp.Expr
    coordinate_ruler_1pn_series: sp.Expr
    clock_rate_1pn_series: sp.Expr
    varphi_grid: np.ndarray
    grav_transfer_speed: np.ndarray
    grav_clock_rate: np.ndarray
    s_D_grid: np.ndarray
    R_over_R0: np.ndarray
    r_over_r0: np.ndarray
    iso_volume_transfer_speed: np.ndarray


def prove_microscopic_spinar_transfer_and_clock_law() -> MicroscopicClockLawResult:
    """Derive 1PN state-transfer slowdown (1 - 2*varphi) and clock dilation (1 - varphi) bottom-up.

    Enforcing space-filling Voronoi disphenoid cell incompressibility h_prop = R_prop + sqrt(2)*r_prop = h_0 = const
    with proper radii R_prop = Psi * R_coord, r_prop = Psi * r_coord (Psi = e^alpha, R = R0*exp(lambda_R),
    r = r0*exp(lambda_r), coordinate cell step h_coord = e^{-alpha} h_0):
    - Normalized Voronoi collar conductance ratio sigma_eff ~ (R_prop*r_prop)/h_prop^2
      and turnover inertia ratio rho_eff ~ r_prop^2/h_prop^2 cancel h_prop^2 identically in cell-hop rate
      omega_hop = (c_*/h_0) * sqrt((R_prop/R0)/(r_prop/r0)), so proper wave speed per coordinate time is
      ds_prop/dt = c_* * sqrt((R/R0)/(r/r0)) = c_* * exp(alpha + beta), and coordinate light speed is
        c_op / c_* = (h_coord * omega_hop) / c_* = exp(-alpha) * sqrt((R/R0)/(r/r0)) = exp(beta).
    - Linearized proper cell incompressibility (lam_R_tilde + sqrt(2)*lam_r_tilde = 0) gives conformal scale
      alpha = -(lam_R + sqrt(2)*lam_r)/(1 + sqrt(2)), so coordinate ruler contraction ell_coord / ell_0 = exp(-alpha)
      cancels exp(-alpha) in the internal defect clock rate:
        d_tau / dt = (c_op / c_*) / (ell_coord / ell_0) = sqrt((R/R0)/(r/r0)) = exp(alpha + beta).
    Under the PPN=1 morphing coordinate strain (lam_R = -(5 - 2*sqrt(2))*varphi, lam_r = -(3 - 2*sqrt(2))*varphi,
    with proper strains tilde_lam_R = -2*(2 - sqrt(2))*varphi < 0 and tilde_lam_r = +2*(sqrt(2) - 1)*varphi > 0),
    both match 1 - 2*varphi and 1 - varphi identically.
    """
    varphi = sp.Symbol("varphi", real=True)
    lam_R = -(5 - 2 * sp.sqrt(2)) * varphi
    lam_r = -(3 - 2 * sp.sqrt(2)) * varphi

    R_rat = sp.exp(lam_R)
    r_rat = sp.exp(lam_r)
    k_rat = R_rat * r_rat
    J_rat = r_rat**2

    alpha_expr = sp.simplify(-(lam_R + sp.sqrt(2) * lam_r) / (1 + sp.sqrt(2)))
    c_op_rat = sp.simplify(sp.exp(-alpha_expr) * sp.sqrt(k_rat / J_rat))
    ruler_rat = sp.simplify(sp.exp(-alpha_expr))
    clock_rat = sp.simplify(c_op_rat / ruler_rat)

    assert sp.simplify(alpha_expr - varphi) == 0
    assert sp.simplify((lam_R - lam_r) / 2 + varphi) == 0
    assert sp.simplify((lam_R - lam_r) / 2 - alpha_expr + 2 * varphi) == 0
    assert sp.simplify(clock_rat - sp.sqrt(R_rat / r_rat)) == 0

    c_ser = sp.series(c_op_rat, varphi, 0, 3).removeO()
    ruler_ser = sp.series(ruler_rat, varphi, 0, 3).removeO()
    clock_ser = sp.series(clock_rat, varphi, 0, 3).removeO()

    assert sp.simplify(c_ser.coeff(varphi, 1) + 2) == 0
    assert sp.simplify(ruler_ser.coeff(varphi, 1) + 1) == 0
    assert sp.simplify(clock_ser.coeff(varphi, 1) + 1) == 0

    # Physical gravitational morphing trajectory (alpha = +varphi, beta = -2*varphi)
    phi_grid = np.linspace(0.0, 0.12, 61)
    grav_c = np.exp(-2.0 * phi_grid)
    grav_tau = np.exp(-1.0 * phi_grid)

    # Iso-coordinate-volume Hill <-> Horn <-> Ring curve (alpha = 0 => clock = transfer speed)
    vortex = compute_exact_vortex_family(R0=1.0)
    horn_ip = vortex.horn_torus_I_pol
    s_arr = np.asarray([s.s_D for s in vortex.samples], dtype=float)
    R_arr = s_arr.copy()
    r_arr = np.asarray([math.sqrt(s.I_pol / horn_ip) for s in vortex.samples], dtype=float)
    c_iso = np.sqrt(R_arr / r_arr)

    return MicroscopicClockLawResult(
        transfer_speed_1pn_series=c_ser,
        coordinate_ruler_1pn_series=ruler_ser,
        clock_rate_1pn_series=clock_ser,
        varphi_grid=phi_grid,
        grav_transfer_speed=grav_c,
        grav_clock_rate=grav_tau,
        s_D_grid=s_arr,
        R_over_R0=R_arr,
        r_over_r0=r_arr,
        iso_volume_transfer_speed=c_iso,
    )


@dataclass(frozen=True)
class NeighborVarianceBrakingResult:
    symbolic_series: sp.Expr
    linear_variance_coeff: sp.Integer
    quad_delta_coeff: sp.Integer
    quad_theta_coeff: sp.Rational
    amplitudes: list[float]
    harmonic_speed_ratios: list[float]
    arithmetic_speed_ratios: list[float]
    min_eigenvalues: list[float]


def analyze_neighbor_variance_and_impedance_braking(
    amplitudes: tuple[float, ...] = (0.0, 0.3, 0.7, 1.1),
    n_cells_x: int = 8,
) -> NeighborVarianceBrakingResult:
    """Prove O(delta^2 + theta^2/3) scaling of neighbor mismatch & harmonic braking on 96-Spinar supercell."""
    k_bar, d, th = sp.symbols("k_bar d th", real=True)
    k_a = k_bar * (1 - d)
    k_b = k_bar * (1 + d)
    k_ij = (2 * k_a * k_b / (k_a + k_b)) * (1 + 2 * sp.cos(th)) / 3
    k_norm = sp.simplify(k_ij / k_bar)

    eps_ord = sp.Symbol("eps_ord", real=True)
    k_ij_eps = k_norm.subs({d: eps_ord * d, th: eps_ord * th})
    ser_dt = sp.series(k_ij_eps, eps_ord, 0, 3).removeO().subs(eps_ord, 1)
    expected = 1 - d**2 - sp.Rational(1, 3) * th**2
    assert sp.simplify(ser_dt - expected) == 0

    lin_coeff = sp.Integer(ser_dt.diff(d).subs({d: 0, th: 0}) + ser_dt.diff(th).subs({d: 0, th: 0}))
    assert lin_coeff == 0

    # Build periodic n_cells_x * 12 Spinar Kelvin supercell along x (period_x = n_cells_x * 4)
    unit_verts = kelvin_center_vertices()
    pos_list = []
    # Map (cx, local_i) -> global index
    for cx in range(n_cells_x):
        for v in unit_verts:
            pos_list.append((cx * PERIOD + v[0], v[1], v[2]))
    pos_arr = np.asarray(pos_list, dtype=float)
    n_sites = len(pos_arr)
    Lx = float(n_cells_x * PERIOD)
    Ly = float(PERIOD)

    # Precompute all supercell nearest-neighbor undirected bonds (u, v, x_shift_super)
    lookup = {(int(round(p[0])), int(round(p[1])), int(round(p[2]))): idx for idx, p in enumerate(pos_arr)}
    bonds: list[tuple[int, int, float]] = []
    nbr_deltas = [
        (sx * d1, sy * d2, sz * d3)
        for sx in (1, -1)
        for sy in (1, -1)
        for sz in (1, -1)
        for d1, d2, d3 in ((1, 1, 0), (1, 0, 1), (0, 1, 1))
    ]
    # Exact 24 undirected bonds per unit cell -> iterate ordered offsets matching sum(delta^2)==2
    step_vecs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx * dx + dy * dy + dz * dz == 2:
                    step_vecs.append((dx, dy, dz))

    seen_pairs: set[tuple[int, int]] = set()
    for u in range(n_sites):
        ux, uy, uz = (int(round(pos_arr[u, 0])), int(round(pos_arr[u, 1])), int(round(pos_arr[u, 2])))
        for dx, dy, dz in step_vecs:
            nx_raw = ux + dx
            sx_wrap = 0.0
            if nx_raw < 0:
                nx = nx_raw + int(round(Lx))
                sx_wrap = -Lx
            elif nx_raw >= int(round(Lx)):
                nx = nx_raw - int(round(Lx))
                sx_wrap = Lx
            else:
                nx = nx_raw
            ny = (uy + dy) % PERIOD
            nz = (uz + dz) % PERIOD
            v = lookup.get((nx, ny, nz))
            if v is None or u == v:
                continue
            pair = (min(u, v), max(u, v))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            bonds.append((u, v, sx_wrap))
    assert len(bonds) == n_cells_x * 24

    qx = 1e-3

    def acoustic_speed_ratio(k_site: np.ndarray, mode: str) -> tuple[float, float]:
        Kmat = np.zeros((n_sites, n_sites), dtype=np.complex128)
        for u, v, sx_wrap in bonds:
            ku, kv = float(k_site[u]), float(k_site[v])
            k_link = (2.0 * ku * kv / (ku + kv)) if mode == "harmonic" else 0.5 * (ku + kv)
            ph = np.exp(1.0j * qx * sx_wrap)
            Kmat[u, u] += k_link
            Kmat[v, v] += k_link
            Kmat[u, v] -= k_link * ph
            Kmat[v, u] -= k_link * np.conj(ph)
        eigs = np.linalg.eigvalsh(Kmat)
        min_e = float(np.min(eigs))
        c_eff = math.sqrt(max(0.0, float(eigs[0])) / (qx**2))
        return c_eff, min_e

    c0_harm = None
    c0_arith = None
    harm_ratios, arith_ratios, min_eigs = [], [], []
    for amp in amplitudes:
        k_raw = np.exp(-amp * np.cos(2.0 * math.pi * pos_arr[:, 0] / Lx))
        # Normalize site stiffness by arithmetic mean so ONLY neighbor variance varies
        k_norm_sites = k_raw / float(np.mean(k_raw))
        c_h, min_e = acoustic_speed_ratio(k_norm_sites, "harmonic")
        c_a, _ = acoustic_speed_ratio(k_norm_sites, "arithmetic")
        if c0_harm is None:
            c0_harm = c_h
            c0_arith = c_a
        harm_ratios.append(c_h / c0_harm)
        arith_ratios.append(c_a / c0_arith)
        min_eigs.append(min_e)

    return NeighborVarianceBrakingResult(
        symbolic_series=ser_dt,
        linear_variance_coeff=lin_coeff,
        quad_delta_coeff=sp.Integer(-1),
        quad_theta_coeff=sp.Rational(-1, 3),
        amplitudes=list(amplitudes),
        harmonic_speed_ratios=harm_ratios,
        arithmetic_speed_ratios=arith_ratios,
        min_eigenvalues=min_eigs,
    )
