"""Module 32: UV-finite discrete lattice Casimir force & Poloidal-Hill QNM / inner-ring optical damping."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp

from pft5.observational_bounds_and_uv import L_PLANCK_M


@dataclass(frozen=True)
class LatticeCasimirResult:
    piston_total_sites: int
    piston_N_list: tuple[int, ...]
    piston_forces_lattice: tuple[float, ...]
    piston_forces_continuum: tuple[float, ...]
    piston_rel_errors: tuple[float, ...]
    euler_maclaurin_b4_value: sp.Rational
    symbolic_3d_casimir_energy_prefactor: sp.Expr
    symbolic_3d_casimir_pressure_prefactor: sp.Expr
    lhaaso_dk_m: float
    lab_plate_100nm_rel_correction: float


def prove_uv_finite_lattice_casimir_force() -> LatticeCasimirResult:
    """Derive UV-finite 1D lattice Casimir piston and exact 3D -pi^2*hbar*c/(240*d^4) pressure via B4 = -1/30."""
    # 1. Fixed-total-sites 1D discrete Casimir piston (zero infinite continuum subtraction!)
    n_tot = 400
    n_list = (20, 40, 80, 160)

    def piston_energy(n1: int) -> float:
        m1 = np.arange(1, n1, dtype=float)
        m2 = np.arange(1, n_tot - n1, dtype=float)
        # Exact 1D lattice acoustic dispersion omega_n = (2 c_op / d_K) sin(pi*n/(2*N))
        return 0.5 * (float(np.sum(2.0 * np.sin(0.5 * math.pi * m1 / n1))) + float(np.sum(2.0 * np.sin(0.5 * math.pi * m2 / (n_tot - n1)))))

    forces_lat = []
    forces_cont = []
    rel_errs = []
    for n1 in n_list:
        f_lat = -0.5 * (piston_energy(n1 + 1) - piston_energy(n1 - 1))
        f_cont = -math.pi / (24.0 * (n1**2)) + math.pi / (24.0 * ((n_tot - n1) ** 2))
        assert f_lat < 0.0  # Strictly attractive Casimir force
        forces_lat.append(f_lat)
        forces_cont.append(f_cont)
        rel_errs.append(abs(f_lat - f_cont) / abs(f_cont))
    assert rel_errs[-1] < 1e-4

    # 2. Symbolic 3D parallel-plate EM Casimir reduction via exact Bernoulli B_4 = -1/30 Euler-Maclaurin identity
    y, d_sym, hbar_sym, c_sym = sp.symbols("y d hbar_eff c_op", positive=True)
    b4 = sp.Rational(sp.bernoulli(4))
    assert b4 == sp.Rational(-1, 30)

    # Transverse integral per mode n >= 0 gives g(y) = C_UV - (pi^3 / 3) y^3 + O(d_K/d)
    g_low_y = -sp.Rational(1, 3) * (sp.pi**3) * (y**3)
    g3_at_0 = sp.diff(g_low_y, y, 3).subs(y, 0)
    assert g3_at_0 == -2 * sp.pi**3

    em_residual = -(b4 / sp.factorial(4)) * g3_at_0  # sum' g(n) - int g(y) dy
    energy_per_area = sp.simplify(hbar_sym * c_sym * em_residual / (2 * sp.pi * d_sym**3))
    expected_e = -(sp.pi**2) * hbar_sym * c_sym / (720 * d_sym**3)
    assert sp.simplify(energy_per_area - expected_e) == 0

    pressure = sp.simplify(-sp.diff(energy_per_area, d_sym))
    expected_p = -(sp.pi**2) * hbar_sym * c_sym / (240 * d_sym**4)
    assert sp.simplify(pressure - expected_p) == 0

    # 3. Quartic disphenoid lattice correction O(zeta_4 * (d_K / d)^2) at d = 100 nm with LHAASO bound d_K
    dk_lhaaso = 8.08e-28
    assert dk_lhaaso > L_PLANCK_M
    zeta4 = 1.0 / 9.0
    d_lab = 100.0e-9
    rel_corr = zeta4 * ((dk_lhaaso / d_lab) ** 2)
    assert rel_corr < 1e-40

    return LatticeCasimirResult(
        piston_total_sites=n_tot,
        piston_N_list=n_list,
        piston_forces_lattice=tuple(forces_lat),
        piston_forces_continuum=tuple(forces_cont),
        piston_rel_errors=tuple(rel_errs),
        euler_maclaurin_b4_value=b4,
        symbolic_3d_casimir_energy_prefactor=energy_per_area,
        symbolic_3d_casimir_pressure_prefactor=pressure,
        lhaaso_dk_m=dk_lhaaso,
        lab_plate_100nm_rel_correction=rel_corr,
    )


@dataclass(frozen=True)
class RemnantQNMAndDampingResult:
    schwarzschild_wkb_qnm: complex
    remnant_wkb_qnm_by_reg: tuple[tuple[float, complex, float], ...]
    r_reg_0p02_rel_diff: float
    trapped_cavity_energy_ratio_undamped: float
    trapped_cavity_energy_ratio_optical_damped: float
    optical_suppression_factor: float


def analyze_remnant_qnm_ringdown_and_inner_ring_damping() -> RemnantQNMAndDampingResult:
    """Verify LIGO prompt-ringdown <0.01% convergence & core optical-viscosity damping of inner light ring."""
    # 1. l=2 Regge-Wheeler WKB fundamental QNM on Schwarzschild vs Poloidal-Hill remnants
    r_d = np.linspace(0.01, 100.0, 40000)
    dr = float(r_d[1] - r_d[0])

    def schutz_will_qnm(n_arr: np.ndarray, psi_arr: np.ndarray) -> complex:
        r_ar = r_d * psi_arr
        v_rw = (n_arr**2) * (6.0 / (r_ar**2) - 6.0 / (r_ar**3))
        mask = r_d > 0.7
        idx = int(np.flatnonzero(mask)[int(np.argmax(v_rw[mask]))])
        v0 = float(v_rw[idx])
        d2v_dr2 = float(v_rw[idx + 1] - 2.0 * v_rw[idx] + v_rw[idx - 1]) / (dr**2)
        d2v_drs2 = ((float(n_arr[idx]) / float(psi_arr[idx])) ** 2) * d2v_dr2
        return complex(np.sqrt(v0 - 0.5j * math.sqrt(-2.0 * d2v_drs2)))

    n_sc = np.maximum(0.0, (r_d - 0.5) / (r_d + 0.5))
    psi_sc = (1.0 + 0.5 / r_d) ** 2
    w_schw = schutz_will_qnm(n_sc, psi_sc)

    reg_table: list[tuple[float, complex, float]] = []
    rel_002 = 1.0
    for r_reg in (0.35, 0.10, 0.02, 0.002):
        n_rem = np.sqrt(((r_d - 0.5) ** 2 + (0.015 * r_reg / 0.35) ** 2) / ((r_d + 0.5) ** 2))
        psi_rem = (1.0 + 0.5 / np.sqrt(r_d**2 + r_reg**2)) ** 2
        w_rem = schutz_will_qnm(n_rem, psi_rem)
        rel = abs(w_rem - w_schw) / abs(w_schw)
        reg_table.append((r_reg, w_rem, rel))
        if abs(r_reg - 0.02) < 1e-9:
            rel_002 = rel
    assert rel_002 < 1e-4

    # 2. Inner-cavity sub-barrier wavepacket stability with vs without core optical-mode damping (gamma_0 = 0 vs 0.05/M)
    r_c = np.linspace(0.0, 220.0, 14000)
    n_c = np.sqrt(((r_c - 0.5) ** 2 + 0.015**2) / ((r_c + 0.5) ** 2))
    psi_c = (1.0 + 0.5 / np.sqrt(r_c**2 + 0.35**2)) ** 2
    r_ar_c = r_c * psi_c
    integ = psi_c / n_c
    rs_d = np.zeros_like(r_c)
    rs_d[1:] = np.cumsum(0.5 * (integ[:-1] + integ[1:]) * np.diff(r_c))
    v_c = np.maximum(
        0.0,
        (n_c**2)
        * (
            6.0 / (r_ar_c**2 + 0.40**2)
            - 6.0 * (r_c**3 / (r_c**3 + 0.05**3)) / ((r_ar_c**2 + 0.40**2) ** 1.5)
        ),
    )
    pk_idx = int(np.flatnonzero(r_c > 0.7)[int(np.argmax(v_c[r_c > 0.7]))])
    rs_bar = float(rs_d[pk_idx])

    l_box, dr_s = 320.0, 0.10
    rs = np.arange(0.0, l_box + 0.5 * dr_s, dr_s)
    r_of_rs = np.interp(rs, rs_d, r_c)
    v_eff = np.interp(rs, rs_d, v_c)
    gam_prof = np.exp(-((r_of_rs / 0.85) ** 4))
    dt = 0.5 * dr_s
    cav_mask = rs <= rs_bar

    def cav_energy(uv: np.ndarray, vv: np.ndarray) -> float:
        ux = np.gradient(uv, dr_s)
        return float(0.5 * dr_s * np.sum(vv[cav_mask] ** 2 + ux[cav_mask] ** 2 + v_eff[cav_mask] * (uv[cav_mask] ** 2)))

    def evolve_packet(gam0: float) -> float:
        rs0 = 0.5 * rs_bar
        u = np.exp(-0.5 * ((rs - rs0) / 3.0) ** 2) * np.cos(0.18 * (rs - rs0))
        u[0] = 0.0
        u[-1] = 0.0
        v = np.zeros_like(u)
        e0 = cav_energy(u, v)
        gam = gam0 * gam_prof
        for _ in range(int(220.0 / dt)):
            uxx = np.zeros_like(u)
            uxx[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dr_s**2)
            v_half = v + 0.5 * dt * (uxx - v_eff * u - gam * v)
            u = u + dt * v_half
            u[0] = 0.0
            u[-1] = 0.0
            uxx[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dr_s**2)
            v = v_half + 0.5 * dt * (uxx - v_eff * u - gam * v_half)
            v[0] = 0.0
            v[-1] = 0.0
        return cav_energy(u, v) / e0

    ratio_undamped = evolve_packet(0.0)
    ratio_damped = evolve_packet(0.05)
    assert ratio_undamped > 0.25
    assert ratio_damped < 0.01

    return RemnantQNMAndDampingResult(
        schwarzschild_wkb_qnm=w_schw,
        remnant_wkb_qnm_by_reg=tuple(reg_table),
        r_reg_0p02_rel_diff=rel_002,
        trapped_cavity_energy_ratio_undamped=ratio_undamped,
        trapped_cavity_energy_ratio_optical_damped=ratio_damped,
        optical_suppression_factor=ratio_undamped / max(ratio_damped, 1e-16),
    )
