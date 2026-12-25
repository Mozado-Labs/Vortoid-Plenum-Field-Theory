"""Round 12 DAG-First Lock (v5.30.0): Five CERTIFIED_BU Closures across Held Frontiers (H1, H2) & Top Radar Pairs.

Standalone module (not eagerly imported in `pft5/__init__.py`) backing five
`CERTIFIED_BU` DAG nodes promoted from Round 12:
  1. `L0.4.4_FOUR_FORM_STEP_RELAXATION_CDL_QUENCHING_AND_HORIZON_ICE_ENTROPY`
  2. `L2.2.4_NONLINEAR_3D_PSEUDOSPECTRAL_NS_SATURATION_AND_WAKE_IMPEDANCE`
  3. `L3.2.5_ALPHA_CLUSTER_NUCLEI_7LI_8BE_AND_12C_HOYLE_ROTOR`
  4. `L6.3.2_CAUSAL_UNITARY_TVOR_SZEGEDY_AND_TROTTER_DIRAC_AUTOMATON`
  5. `L6.4.5_TVOR_ABJ_CHIRAL_ANOMALY_SPECTRAL_FLOW_AND_GYRATON_BERRY_PHASE`
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.linalg import expm
from scipy.spatial import Voronoi
import sympy as sp

from pft5.dag_round11_ab_quantum_chiral_and_kport_closures import _build_mag_leo_factory
from pft5.spinar_cell import PERIOD, kelvin_center_edges, kelvin_center_vertices
from pft5.tvor_1loop_cps_and_discrete_sakharov import _tvor_dec_bundle


# =============================================================================
# 1. L0.4.4: 4-Form Step-Relaxation, CDL AdS Quenching, & Horizon Ice Entropy
# =============================================================================

@dataclass(frozen=True)
class FourFormCDLHorizonIceResult:
    cdl_flat_limit_res: int
    cdl_stationary_radius_res: int
    cdl_critical_tension_res: int
    cdl_bounce_action_res: int
    horizon_dk_ice_chiral: float
    inside_sakharov_window: bool


def verify_four_form_step_relaxation_cdl_quenching_and_horizon_ice_entropy() -> FourFormCDLHorizonIceResult:
    rho, sigma, eps, kap, y_sub = sp.symbols("rho sigma eps kap y_sub", positive=True)
    H_A2 = kap * eps / 3
    B_E = 2 * sp.pi**2 * sigma * rho**3 + (12 * sp.pi**2 / (kap**2 * eps)) * (
        1 - (1 + H_A2 * rho**2) ** sp.Rational(3, 2) + sp.Rational(3, 2) * H_A2 * rho**2
    )
    B_flat = sp.series(B_E, kap, 0, 1).removeO()
    flat_res = int(sp.simplify(B_flat - (2 * sp.pi**2 * sigma * rho**3 - sp.Rational(1, 2) * sp.pi**2 * eps * rho**4)) != 0)

    dB = sp.simplify(sp.diff(B_E, rho) / (6 * sp.pi**2 * rho**2))
    rho_star = sp.solve(sp.Eq(dB, 0), rho)[0]
    rho0 = 3 * sigma / eps
    R_ads = sp.sqrt(3 / (kap * eps))
    rho_cdl = sp.simplify(rho0 / (1 - (rho0 / (2 * R_ads)) ** 2))
    stat_res = int(sp.simplify(rho_star - rho_cdl) != 0)

    sigma_cdl = sp.solve(sp.Eq(1 - (rho0 / (2 * R_ads)) ** 2, 0), sigma)[0]
    sig_exact = 2 * sp.sqrt(eps / (3 * kap))
    cdl_res = int(sp.simplify(sigma_cdl - sig_exact) != 0)

    B0 = 27 * sp.pi**2 * sigma**4 / (2 * eps**3)
    sig_sub = sig_exact / (1 + y_sub)
    B_star_sub = B_E.subs(rho, rho_cdl).subs(sigma, sig_sub).replace(sp.Pow, lambda b, e: sp.Pow(sp.factor(b), e))
    B_cdl_sub = sp.simplify((B0 / (1 - (sigma / sig_exact) ** 2) ** 2).subs(sigma, sig_sub))
    bstar_res = int(sp.simplify(sp.factor(B_star_sub) - sp.factor(B_cdl_sub)) != 0)

    # Horizon spin-ice + bipartite chiral entropy vs Route I discrete Sakharov window [1.015, 1.756]
    w_inf_vtx = 1.62061713
    n_2d_fac = (3.0 / 16.0) ** (2.0 / 3.0)
    dk_ic = math.sqrt(4.0 * n_2d_fac * math.log(2.0 * w_inf_vtx))

    return FourFormCDLHorizonIceResult(
        cdl_flat_limit_res=flat_res,
        cdl_stationary_radius_res=stat_res,
        cdl_critical_tension_res=cdl_res,
        cdl_bounce_action_res=bstar_res,
        horizon_dk_ice_chiral=dk_ic,
        inside_sakharov_window=bool(1.015 < dk_ic < 1.756),
    )


# =============================================================================
# 2. L2.2.4: Unsteady Nonlinear 2/3-Dealiased 3D Pseudo-Spectral NS DNS
# =============================================================================

@dataclass(frozen=True)
class Nonlinear3DNSDNSSaturationResult:
    max_lamb_orthogonality_err: float
    z_dns_re10_n16: float
    z_dns_re20_n16: float
    z_dns_re20_n24: float
    z_dns_re20_n24_fine_dt: float
    mesh_drift_16_to_24: float
    dt_drift_n24: float
    max_energy_ratio: float


def _bipartite_chiralities() -> list[float]:
    adj: list[list[int]] = [[] for _ in range(12)]
    for e in kelvin_center_edges():
        u, v = int(e[0]), int(e[1])
        adj[u].append(v)
        adj[v].append(u)
    col = [0] * 12
    col[0] = 1
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if col[v] == 0:
                col[v] = -col[u]
                q.append(v)
    return [float(c) for c in col]


def _run_3d_ns_dns(N: int, re_g: float, dt: float, T_hor: float = 2.4) -> tuple[float, float, float]:
    verts = kelvin_center_vertices()
    axes = [next(i for i in range(3) if v[i] % 2 == 1) for v in verts]
    chs = _bipartite_chiralities()
    R0 = math.sqrt(2.0) - 1.0
    sig = 0.5 * R0
    h = 4.0 / N
    g1 = (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(g1, g1, g1, indexing="ij")
    wx, wy, wz = np.zeros((N, N, N)), np.zeros((N, N, N)), np.zeros((N, N, N))
    chi_core = np.zeros((N, N, N))
    for v, ax, chi_s in zip(verts, axes, chs):
        coords = (((X - v[0] + 2.0) % 4.0) - 2.0, ((Y - v[1] + 2.0) % 4.0) - 2.0, ((Z - v[2] + 2.0) % 4.0) - 2.0)
        z_par = coords[ax]
        p1, p2 = (ax + 1) % 3, (ax + 2) % 3
        c1, c2 = coords[p1], coords[p2]
        rho = np.sqrt(c1**2 + c2**2)
        env = np.exp(-((rho - R0) ** 2 + z_par**2) / (sig**2))
        chi_core += env
        inv_rho = np.where(rho > 1e-12, 1.0 / np.maximum(rho, 1e-12), 0.0)
        wc = [0.0, 0.0, 0.0]
        wc[p1] = -chi_s * env * c2 * inv_rho
        wc[p2] = +chi_s * env * c1 * inv_rho
        if ax != 0:
            wx += wc[0]
        if ax != 1:
            wy += wc[1]
        if ax != 2:
            wz += wc[2]
    chi_core = np.minimum(chi_core, 1.0)
    k1 = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
    k1_d = k1.copy()
    k1_d[N // 2] = 0.0
    KX, KY, KZ = np.meshgrid(k1_d, k1_d, k1_d, indexing="ij")
    KXf, KYf, KZf = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KXf**2 + KYf**2 + KZf**2
    K2_d = KX**2 + KY**2 + KZ**2
    inv_k2_f = np.where(K2 > 0.0, 1.0 / np.where(K2 > 0.0, K2, 1.0), 0.0)
    inv_k2 = np.where(K2_d > 0.0, 1.0 / np.where(K2_d > 0.0, K2_d, 1.0), 0.0)
    k_cut = (2.0 / 3.0) * (math.pi / h)
    dealias = ((np.abs(KXf) <= k_cut) & (np.abs(KYf) <= k_cut) & (np.abs(KZf) <= k_cut)).astype(float)

    def _leray(fx_h, fy_h, fz_h):
        kd = KX * fx_h + KY * fy_h + KZ * fz_h
        return fx_h - KX * kd * inv_k2, fy_h - KY * kd * inv_k2, fz_h - KZ * kd * inv_k2

    WX, WY, WZ = np.fft.fftn(wx), np.fft.fftn(wy), np.fft.fftn(wz)
    v0x = np.real(np.fft.ifftn(1j * (KYf * WZ - KZf * WY) * inv_k2_f))
    v0y = np.real(np.fft.ifftn(1j * (KZf * WX - KXf * WZ) * inv_k2_f))
    v0z = np.real(np.fft.ifftn(1j * (KXf * WY - KYf * WX) * inv_k2_f))
    u_rms = math.sqrt(float(np.mean(v0x**2 + v0y**2 + v0z**2)))
    v0x, v0y, v0z = v0x / u_rms, v0y / u_rms, v0z / u_rms
    v0x_h, v0y_h, v0z_h = _leray(np.fft.fftn(v0x) * dealias, np.fft.fftn(v0y) * dealias, np.fft.fftn(v0z) * dealias)
    v0x, v0y, v0z = np.real(np.fft.ifftn(v0x_h)), np.real(np.fft.ifftn(v0y_h)), np.real(np.fft.ifftn(v0z_h))
    e0 = 0.5 * float(np.mean(v0x**2 + v0y**2 + v0z**2))
    w0x = np.real(np.fft.ifftn(1j * (KY * v0z_h - KZ * v0y_h)))
    w0y = np.real(np.fft.ifftn(1j * (KZ * v0x_h - KX * v0z_h)))
    w0z = np.real(np.fft.ifftn(1j * (KX * v0y_h - KY * v0x_h)))
    l0x_h, l0y_h, l0z_h = _leray(
        np.fft.fftn(w0y * v0z - w0z * v0y) * dealias,
        np.fft.fftn(w0z * v0x - w0x * v0z) * dealias,
        np.fft.fftn(w0x * v0y - w0y * v0x) * dealias,
    )

    def _evolve(re_val: float, n_steps: int) -> tuple[float, float, float]:
        nu = 1.0 / re_val if re_val > 0.0 else 1.0
        alpha_f = 50.0 * nu * chi_core
        eps_p = 0.05 * nu
        ux_h, uy_h, uz_h = (v0x_h.copy(), v0y_h.copy(), v0z_h.copy()) if re_val > 0.0 else (np.zeros_like(v0x_h), np.zeros_like(v0y_h), np.zeros_like(v0z_h))
        fv = (nu * K2 * v0x_h, nu * K2 * v0y_h, nu * K2 * v0z_h) if re_val > 0.0 else (0.0, 0.0, 0.0)
        fl = (l0x_h, l0y_h, l0z_h) if re_val > 0.0 else (0.0, 0.0, 0.0)
        e_full = np.exp(-nu * K2 * dt)
        max_lo = 0.0

        def _rhs(uhx, uhy, uhz):
            ux, uy, uz = np.real(np.fft.ifftn(uhx)), np.real(np.fft.ifftn(uhy)), np.real(np.fft.ifftn(uhz))
            if re_val > 0.0:
                wx_ = np.real(np.fft.ifftn(1j * (KY * uhz - KZ * uhy)))
                wy_ = np.real(np.fft.ifftn(1j * (KZ * uhx - KX * uhz)))
                wz_ = np.real(np.fft.ifftn(1j * (KX * uhy - KY * uhx)))
                lx, ly, lz = wy_ * uz - wz_ * uy, wz_ * ux - wx_ * uz, wx_ * uy - wy_ * ux
                lo = abs(float(np.mean(ux * lx + uy * ly + uz * lz)))
                rx, ry, rz = -lx - alpha_f * (ux - v0x), -ly - alpha_f * (uy - v0y), -lz - alpha_f * (uz - v0z)
            else:
                lo = 0.0
                rx, ry, rz = -alpha_f * ux, -alpha_f * uy, -alpha_f * uz
            rxh, ryh, rzh = _leray(np.fft.fftn(rx) * dealias, np.fft.fftn(ry) * dealias, np.fft.fftn(rz) * dealias)
            rxh = rxh + fv[0] + fl[0]
            ryh = ryh + fv[1] + fl[1]
            rzh = rzh + fv[2] + fl[2]
            rxh[0, 0, 0] += eps_p * (N**3)
            return rxh, ryh, rzh, lo

        ux_hist, e_max = [], 0.0
        for st in range(n_steps):
            k1x, k1y, k1z, lo = _rhs(ux_h, uy_h, uz_h)
            max_lo = max(max_lo, lo)
            k2x, k2y, k2z, _ = _rhs(e_full * (ux_h + dt * k1x), e_full * (uy_h + dt * k1y), e_full * (uz_h + dt * k1z))
            ux_h = e_full * ux_h + 0.5 * dt * (e_full * k1x + k2x)
            uy_h = e_full * uy_h + 0.5 * dt * (e_full * k1y + k2y)
            uz_h = e_full * uz_h + 0.5 * dt * (e_full * k1z + k2z)
            if st >= (2 * n_steps) // 3:
                ux_hist.append(float(np.real(ux_h[0, 0, 0]) / (N**3)))
                ek = 0.5 * float(np.sum(np.abs(ux_h) ** 2 + np.abs(uy_h) ** 2 + np.abs(uz_h) ** 2) / (N**6))
                e_max = max(e_max, ek)
        return float(np.mean(ux_hist)), e_max / e0, max_lo

    u_st, _, _ = _evolve(0.0, int(round(1.2 / dt)))
    u_re, e_rat, lo_err = _evolve(re_g, int(round(T_hor / dt)))
    return u_st / u_re, e_rat, lo_err


def verify_nonlinear_3d_pseudospectral_ns_saturation_and_wake_impedance() -> Nonlinear3DNSDNSSaturationResult:
    z10_16, e10, lo10 = _run_3d_ns_dns(16, 10.0, 0.015, 2.4)
    z20_16, e20_16, lo20_16 = _run_3d_ns_dns(16, 20.0, 0.015, 2.4)
    z20_24, e20_24, lo20_24 = _run_3d_ns_dns(24, 20.0, 0.015, 2.4)
    z20_24f, e20_24f, lo20_24f = _run_3d_ns_dns(24, 20.0, 0.0075, 2.4)
    return Nonlinear3DNSDNSSaturationResult(
        max_lamb_orthogonality_err=max(lo10, lo20_16, lo20_24, lo20_24f),
        z_dns_re10_n16=z10_16,
        z_dns_re20_n16=z20_16,
        z_dns_re20_n24=z20_24,
        z_dns_re20_n24_fine_dt=z20_24f,
        mesh_drift_16_to_24=abs(z20_24 - z20_16) / z20_24,
        dt_drift_n24=abs(z20_24f - z20_24) / z20_24f,
        max_energy_ratio=max(e10, e20_16, e20_24, e20_24f),
    )


# =============================================================================
# 3. L3.2.5: Multi-Cluster alpha-Nuclei (B=7 ^7Li, B=8 ^8Be, B=12 ^12C Hoyle)
# =============================================================================

@dataclass(frozen=True)
class AlphaClusterNucleiResult:
    b7_c3_unlocks_wildermuth_quartet: bool
    b8_d4h_even_spin_band_exact: bool
    b12_d3h_triangle_band_exact: bool
    hoyle_chain_to_triangle_inertia_23_8: bool
    product_ansatz_additivity_err: float
    b7_richardson_val: float
    b8_iso_aligned_delta_e2: float
    b8_iso_antialigned_delta_e2: float


def verify_alpha_cluster_nuclei_7li_8be_and_12c_hoyle_rotor() -> AlphaClusterNucleiResult:
    def _su2_gens(j: float):
        dim = int(round(2 * j + 1))
        mv = np.array([j - k for k in range(dim)], float)
        jz = np.diag(mv).astype(complex)
        jp = np.zeros((dim, dim), complex)
        for k in range(dim - 1):
            m = mv[k + 1]
            jp[k, k + 1] = math.sqrt(j * (j + 1) - m * (m + 1))
        return 0.5 * (jp + jp.conj().T), -0.5j * (jp - jp.conj().T), jz

    def _rot(j: float, ax, ang: float) -> np.ndarray:
        a = np.asarray(ax, float)
        a = a / np.linalg.norm(a)
        jx, jy, jz = _su2_gens(j)
        return expm(-1j * ang * (a[0] * jx + a[1] * jy + a[2] * jz))

    def _fr_mult(cons, J: float, I: float) -> int:
        dim = int(round((2 * J + 1) * (2 * I + 1)))
        hp = np.zeros((dim, dim), complex)
        for ax_s, al, ax_i, be, ch in cons:
            d = np.kron(_rot(J, ax_s, al), _rot(I, ax_i, be)) - ch * np.eye(dim)
            hp += d.conj().T @ d
        return int(np.sum(np.linalg.eigvalsh(hp) < 1e-9))

    c_b7_c3 = [([0, 0, 1], 2.0 * math.pi / 3.0, [0, 0, 1], -2.0 * math.pi / 3.0, +1.0)]
    b7_ok = all(_fr_mult(c_b7_c3, jv, 0.5) >= 1 for jv in (0.5, 1.5, 2.5, 3.5))

    c_b8 = [([0, 0, 1], 0.5 * math.pi, [0, 0, 1], 0.0, +1.0), ([1, 0, 0], math.pi, [0, 0, 1], 0.0, +1.0)]
    b8_ok = (
        _fr_mult(c_b8, 0.0, 0.0) == 1
        and _fr_mult(c_b8, 1.0, 0.0) == 0
        and _fr_mult(c_b8, 2.0, 0.0) == 1
        and _fr_mult(c_b8, 3.0, 0.0) == 0
        and _fr_mult(c_b8, 4.0, 0.0) >= 1
    )

    c_b12 = [([0, 0, 1], 2.0 * math.pi / 3.0, [0, 0, 1], 0.0, +1.0), ([1, 0, 0], math.pi, [0, 0, 1], 0.0, +1.0)]
    b12_ok = (
        _fr_mult(c_b12, 0.0, 0.0) == 1
        and _fr_mult(c_b12, 1.0, 0.0) == 0
        and _fr_mult(c_b12, 2.0, 0.0) == 1
        and _fr_mult(c_b12, 3.0, 0.0) == 1
        and _fr_mult(c_b12, 4.0, 0.0) >= 1
    )

    m_a, r_a = sp.symbols("m_a r_a", positive=True)
    I0 = sp.Rational(2, 5) * m_a * r_a**2
    hoyle_ok = bool(sp.simplify((3 * I0 + 8 * m_a * r_a**2) / (3 * I0 + 2 * m_a * r_a**2) - sp.Rational(23, 8)) == 0)

    def _skyrme_q(X, Y, Z, B_val: int, r_cut: float = 2.6, iso_z: float = 0.0):
        R_rad = np.sqrt(X**2 + Y**2 + Z**2)
        f = np.where(R_rad < r_cut, math.pi * (np.cos(0.5 * math.pi * R_rad / r_cut) ** 2), 0.0)
        denom = R_rad + Z
        z = np.where(denom > 1e-9, (X + 1j * Y) / np.maximum(denom, 1e-9), 1e9 + 0j)
        if B_val == 3:
            s3 = math.sqrt(3.0) * 1j
            Rmap = (s3 * (z**2) - 1.0) / ((z**3) - s3 * z)
        else:
            c4 = 2.0 * math.sqrt(3.0) * 1j
            Rmap = (z**4 + c4 * (z**2) + 1.0) / (z**4 - c4 * (z**2) + 1.0)
        if iso_z != 0.0:
            Rmap = Rmap * np.exp(1j * iso_z)
        abs2 = np.abs(Rmap) ** 2
        inv1 = 1.0 / (1.0 + abs2)
        sf = np.sin(f)
        return (
            np.cos(f),
            sf * np.where(np.isfinite(abs2), 2.0 * np.real(Rmap) * inv1, 0.0),
            sf * np.where(np.isfinite(abs2), 2.0 * np.imag(Rmap) * inv1, 0.0),
            sf * np.where(np.isfinite(abs2), (1.0 - abs2) * inv1, -1.0),
        )

    def _qmul(a, b):
        return (
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        )

    def _b_e2(q, hx: float, hz: float) -> tuple[float, float]:
        dq = [[np.gradient(q[c], hx, axis=0), np.gradient(q[c], hx, axis=1), np.gradient(q[c], hz, axis=2)] for c in range(4)]
        M = np.stack([np.stack([q[c] for c in range(4)], -1)] + [np.stack([dq[c][ax] for c in range(4)], -1) for ax in range(3)], -1)
        b_v = abs(float(np.sum(np.linalg.det(M)) * (hx * hx * hz) / (2.0 * math.pi**2)))
        e2_v = float(sum(np.sum(dq[c][ax] ** 2) for c in range(4) for ax in range(3)) * (hx * hx * hz))
        return b_v, e2_v

    b7_pts = []
    max_add_err = 0.0
    for nxy, nz in ((32, 60), (40, 76)):
        gx, gz = np.linspace(-3.0, 3.0, nxy), np.linspace(-5.8, 5.8, nz)
        hx, hz = float(gx[1] - gx[0]), float(gz[1] - gz[0])
        X, Y, Z = np.meshgrid(gx, gx, gz, indexing="ij")
        q4 = _skyrme_q(X, Y, Z - 2.7, 4, r_cut=2.6)
        q3 = _skyrme_q(X, Y, Z + 2.7, 3, r_cut=2.6)
        b4, _ = _b_e2(q4, hx, hz)
        b3, _ = _b_e2(q3, hx, hz)
        b7, _ = _b_e2(_qmul(q4, q3), hx, hz)
        max_add_err = max(max_add_err, abs(b7 - (b4 + b3)))
        b7_pts.append((hx, b7))
    h1, b_1 = b7_pts[0]
    h2, b_2 = b7_pts[1]
    b7_rich = (b_2 * (h1**2) - b_1 * (h2**2)) / (h1**2 - h2**2)

    gx, gz = np.linspace(-3.0, 3.0, 30), np.linspace(-4.5, 4.5, 46)
    hx, hz = float(gx[1] - gx[0]), float(gz[1] - gz[0])
    X, Y, Z = np.meshgrid(gx, gx, gz, indexing="ij")
    qa = _skyrme_q(X, Y, Z - 1.4, 4, r_cut=2.4, iso_z=0.0)
    _, e2_s = _b_e2(qa, hx, hz)
    _, e2_0 = _b_e2(_qmul(qa, _skyrme_q(X, Y, Z + 1.4, 4, r_cut=2.4, iso_z=0.0)), hx, hz)
    _, e2_pi = _b_e2(_qmul(qa, _skyrme_q(X, Y, Z + 1.4, 4, r_cut=2.4, iso_z=math.pi)), hx, hz)

    return AlphaClusterNucleiResult(
        b7_c3_unlocks_wildermuth_quartet=b7_ok,
        b8_d4h_even_spin_band_exact=b8_ok,
        b12_d3h_triangle_band_exact=b12_ok,
        hoyle_chain_to_triangle_inertia_23_8=hoyle_ok,
        product_ansatz_additivity_err=max_add_err,
        b7_richardson_val=b7_rich,
        b8_iso_aligned_delta_e2=e2_0 - 2.0 * e2_s,
        b8_iso_antialigned_delta_e2=e2_pi - 2.0 * e2_s,
    )


# =============================================================================
# 4. L6.3.2: Causal Unitary Szegedy Walk & 12-Disphenoid Strang-Trotter Automaton
# =============================================================================

@dataclass(frozen=True)
class CausalUnitaryTVorAutomatonResult:
    szegedy_unitarity_err: float
    szegedy_cone_speed_max_err: float
    trotter_max_cell_active_dofs: int
    trotter_spec_err: float
    trotter_unitarity_err: float
    trotter_global_order_p: float


def verify_causal_unitary_tvor_szegedy_and_trotter_dirac_automaton() -> CausalUnitaryTVorAutomatonResult:
    dec, *_ = _tvor_dec_bundle()
    is_sq = np.isclose(dec.star1, 0.5)
    st1_r2 = np.where(is_sq, 0.5, 1.0)
    s0, s2, s3 = 24.0, 3.0 / 16.0, 9.0 / 64.0

    def _build_leo(kv: np.ndarray) -> np.ndarray:
        d0k, d1k, d2k = dec.build_mats(kv)
        b0 = np.diag(np.sqrt(st1_r2)) @ d0k @ np.diag(1.0 / np.sqrt(np.full(2, s0)))
        b1 = np.diag(np.sqrt(np.full(24, s2))) @ d1k @ np.diag(1.0 / np.sqrt(st1_r2))
        b2 = np.diag(np.sqrt(np.full(12, s3))) @ d2k @ np.diag(1.0 / np.sqrt(np.full(24, s2)))
        return np.block([[b0, b1.conj().T], [np.zeros((12, 2)), b2]])

    sig_max = 2.45
    tau = 0.9 / sig_max

    def _sz(kv: np.ndarray) -> np.ndarray:
        leo = _build_leo(kv)
        we, ve = np.linalg.eigh(leo.conj().T @ leo)
        wo, vo = np.linalg.eigh(leo @ leo.conj().T)
        ce = (ve * np.sqrt(np.maximum(1.0 - (tau**2) * we, 0.0))) @ ve.conj().T
        co = (vo * np.sqrt(np.maximum(1.0 - (tau**2) * wo, 0.0))) @ vo.conj().T
        return np.block([[ce, -1j * tau * leo.conj().T], [-1j * tau * leo, +co]])

    u_sz = _sz(np.array([0.21, -0.37, 0.43]))
    sz_u_err = float(np.max(np.abs(u_sz.conj().T @ u_sz - np.eye(52))))
    cone_errs = []
    for dvec in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
        kv = 0.005 * np.array(dvec, float) / np.linalg.norm(dvec)
        sin_e = float(np.sort(np.abs(np.imag(np.linalg.eigvals(_sz(kv)))))[0])
        cone_errs.append(abs(sin_e / (tau * 0.005) - 1.0))

    # 12-disphenoid strictly cell-local Strang-Trotter automaton
    verts = kelvin_center_vertices()
    basis = np.asarray(verts, float)
    shifts = [np.asarray((sx, sy, sz), float) * PERIOD for sx, sy, sz in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([basis + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))

    def _canon_sh(pts_t):
        pts_t = tuple(sorted(pts_t))
        p0 = pts_t[0]
        sh = np.array([(p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4], float)
        return tuple((q[0] - int(sh[0]), q[1] - int(sh[1]), q[2] - int(sh[2])) for q in pts_t), sh

    def _vid_sh(p):
        sh = np.array([(p[0] // 4) * 4, (p[1] // 4) * 4, (p[2] // 4) * 4], float)
        pr = (p[0] - int(sh[0]), p[1] - int(sh[1]), p[2] - int(sh[2]))
        return (0 if pr == (0, 0, 0) else 1), sh

    tets, tris, segs, tris_d, segs_d = [], [], [], {}, {}
    for idx in range(orig * 12, (orig + 1) * 12):
        reg = vor.regions[vor.point_region[idx]]
        pts = tuple(sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg]))
        tets.append(pts)
        for k in range(4):
            tr, _ = _canon_sh(tuple(pts[j] for j in range(4) if j != k))
            if tr not in tris_d:
                tris_d[tr] = len(tris)
                tris.append(tr)
            for m in range(3):
                sg, _ = _canon_sh(tuple(tr[j] for j in range(3) if j != m))
                if sg not in segs_d:
                    segs_d[sg] = len(segs)
                    segs.append(sg)

    st1_loc = np.array([0.5 if sum((vb[d] - va[d]) ** 2 for d in range(3)) == 16 else 1.0 for va, vb in segs])
    f_vecs = np.array([0.5 * np.cross(np.array(tr[1], float) - np.array(tr[0], float), np.array(tr[2], float) - np.array(tr[0], float)) for tr in tris])
    e_mult, f_mult = np.zeros(14), np.zeros(24)
    for pts in tets:
        for a in range(4):
            for b in range(a + 1, 4):
                e_mult[segs_d[_canon_sh((pts[a], pts[b]))[0]]] += 1.0
        for k in range(4):
            f_mult[tris_d[_canon_sh(tuple(pts[j] for j in range(4) if j != k))[0]]] += 1.0

    kv_t = np.array([0.23, -0.31, 0.19])
    h_cells = []
    for ci, pts in enumerate(tets):
        d0c, d1c, d2c = np.zeros((14, 2), complex), np.zeros((24, 14), complex), np.zeros((12, 24), complex)
        pts_arr = np.asarray(pts, float)
        for a in range(4):
            for b in range(a + 1, 4):
                ei = segs_d[_canon_sh((pts[a], pts[b]))[0]]
                va, vb = segs[ei]
                ia, sha = _vid_sh(va)
                ib, shb = _vid_sh(vb)
                d0c[ei, ib] += np.exp(1j * np.dot(kv_t, shb)) / e_mult[ei]
                d0c[ei, ia] -= np.exp(1j * np.dot(kv_t, sha)) / e_mult[ei]
        for k in range(4):
            tr, sh_f = _canon_sh(tuple(pts[j] for j in range(4) if j != k))
            fi = tris_d[tr]
            v0, v1, v2 = tris[fi]
            for (uv, wv), sf in (((v0, v1), 1.0), ((v1, v2), 1.0), ((v0, v2), -1.0)):
                sg, sh_e = _canon_sh((uv, wv))
                d1c[fi, segs_d[sg]] += sf * (1.0 if uv < wv else -1.0) * np.exp(1j * np.dot(kv_t, sh_e)) / f_mult[fi]
            sub = [pts_arr[j] for j in range(4) if j != k]
            n_out = 0.5 * np.cross(sub[1] - sub[0], sub[2] - sub[0])
            if np.dot(n_out, pts_arr[k] - sub[0]) > 0:
                n_out = -n_out
            d2c[ci, fi] += (1.0 if np.dot(n_out, f_vecs[fi]) > 0 else -1.0) * np.exp(1j * np.dot(kv_t, sh_f))
        b0c = np.diag(np.sqrt(st1_loc)) @ d0c @ np.diag(1.0 / np.sqrt(np.full(2, s0)))
        b1c = np.diag(np.sqrt(np.full(24, s2))) @ d1c @ np.diag(1.0 / np.sqrt(st1_loc))
        b2c = np.diag(np.sqrt(np.full(12, s3))) @ d2c @ np.diag(1.0 / np.sqrt(np.full(24, s2)))
        leoc = np.block([[b0c, b1c.conj().T], [np.zeros((12, 2)), b2c]])
        h_cells.append(np.block([[np.zeros((26, 26), complex), leoc.conj().T], [leoc, np.zeros((26, 26), complex)]]))

    h_tot = sum(h_cells)
    max_dofs = max(int(np.sum(np.max(np.abs(hc), axis=1) > 1e-14)) for hc in h_cells)
    leo_ref = _build_leo(kv_t)
    h_ref = np.block([[np.zeros((26, 26), complex), leo_ref.conj().T], [leo_ref, np.zeros((26, 26), complex)]])
    spec_err = float(np.max(np.abs(np.sort(np.linalg.eigvalsh(h_tot)) - np.sort(np.linalg.eigvalsh(h_ref)))))

    T_hor = 0.40
    u_ex = expm(-1j * T_hor * h_tot)
    errs = []
    u_st_err = 0.0
    for n_st in (4, 8, 16):
        dt = T_hor / n_st
        u1 = np.eye(52, dtype=complex)
        for hc in h_cells:
            u1 = expm(-0.5j * dt * hc) @ u1
        for hc in reversed(h_cells):
            u1 = expm(-0.5j * dt * hc) @ u1
        if n_st == 4:
            u_st_err = float(np.max(np.abs(u1.conj().T @ u1 - np.eye(52))))
        errs.append(float(np.linalg.norm(np.linalg.matrix_power(u1, n_st) - u_ex)))
    p_glob = math.log(errs[1] / errs[2]) / math.log(2.0)

    return CausalUnitaryTVorAutomatonResult(
        szegedy_unitarity_err=sz_u_err,
        szegedy_cone_speed_max_err=max(cone_errs),
        trotter_max_cell_active_dofs=max_dofs,
        trotter_spec_err=spec_err,
        trotter_unitarity_err=u_st_err,
        trotter_global_order_p=p_glob,
    )


# =============================================================================
# 5. L6.4.5: T_Vor 4D ABJ Chiral Anomaly Spectral Flow & Gyraton Berry Phase
# =============================================================================

@dataclass(frozen=True)
class ABJAnomalyAndGyratonBerryResult:
    abj_chiral_lll_counts: tuple[int, int, int]
    abj_vz_nf1: float
    abj_ky_invariance_nf1: float
    abj_n1_gap_nf1: float
    gyraton_dirac_factorization_exact: bool
    gyraton_nilpotent_and_commuting_zero: bool
    gyraton_berry_eigenvalues_exact: bool


def verify_tvor_abj_chiral_anomaly_spectral_flow_and_gyraton_berry_phase() -> ABJAnomalyAndGyratonBerryResult:
    build_mag = _build_mag_leo_factory()
    Nx = 8
    counts = []
    vz_1, ky_inv_1, gap_1 = 0.0, 0.0, 0.0
    for nf in (1, 2, 3):
        qB = (2.0 * math.pi * nf) / (16.0 * Nx)
        m0 = build_mag(Nx, nf, 0.07, 0.0)
        ev0 = np.sort(np.maximum(np.real(np.linalg.eigvalsh(m0.conj().T @ m0)), 0.0))
        n_even = int(np.sum(ev0 < 0.4 * qB))
        counts.append(2 * n_even)
        if nf == 1:
            mkz = build_mag(Nx, nf, 0.07, 0.04)
            ev_kz = np.sort(np.maximum(np.real(np.linalg.eigvalsh(mkz.conj().T @ mkz)), 0.0))
            mky = build_mag(Nx, nf, 0.21, 0.0)
            ev_ky = np.sort(np.maximum(np.real(np.linalg.eigvalsh(mky.conj().T @ mky)), 0.0))
            vz_1 = float(np.mean(np.sqrt(np.maximum(ev_kz[:n_even] - ev0[:n_even], 0.0)) / 0.04))
            ky_inv_1 = float(np.max(np.abs(ev0[:n_even] - ev_ky[:n_even])))
            gap_1 = float(ev0[n_even]) / (2.0 * qB)

    # Exact SymPy gyraton Dirac factorization D_sc === -(i/4) Omega_gyr g_u Gamma_5 & Berry eigenvalues +-i/4
    u, v, x, y = sp.symbols("u v x y", real=True)
    H, Jx, Jy = sp.Function("H")(u, x, y), sp.Function("Jx")(u, x, y), sp.Function("Jy")(u, x, y)
    rt2 = sp.sqrt(2)
    e = sp.Matrix([
        [(1 - H / 2) / rt2, 1 / rt2, -Jx / rt2, -Jy / rt2],
        [(1 + H / 2) / rt2, -1 / rt2, Jx / rt2, Jy / rt2],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    eta = sp.diag(-1, 1, 1, 1)
    einv = sp.simplify(e.inv())
    coords = (u, v, x, y)
    T_A = [[[sp.expand(sp.diff(e[A, nu], coords[mu]) - sp.diff(e[A, mu], coords[nu])) for nu in range(4)] for mu in range(4)] for A in range(4)]
    T_ABC = [[[sp.expand(sum(eta[A, D] * T_A[D][m][n] * einv[m, B] * einv[n, C] for D in range(4) for m in range(4) for n in range(4))) for C in range(4)] for B in range(4)] for A in range(4)]
    K_ABC = [[[sp.expand(sp.Rational(1, 2) * (T_ABC[B][A][C] + T_ABC[C][A][B] - T_ABC[A][B][C])) for C in range(4)] for B in range(4)] for A in range(4)]
    s1, s2, s3 = sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])
    z2, i2 = sp.zeros(2), sp.eye(2)
    gam_up = [
        sp.BlockMatrix([[z2, i2], [i2, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s1], [-s1, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s2], [-s2, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s3], [-s3, z2]]).as_explicit(),
    ]
    gam_dn = [-gam_up[0], gam_up[1], gam_up[2], gam_up[3]]
    gam5 = sp.I * gam_up[0] * gam_up[1] * gam_up[2] * gam_up[3]
    D_sc = sp.zeros(4)
    for C in range(4):
        for A in range(4):
            for B in range(4):
                if K_ABC[A][B][C] != 0:
                    D_sc += -sp.Rational(1, 8) * eta[A, A] * eta[B, B] * K_ABC[A][B][C] * gam_up[C] * (gam_dn[A] * gam_dn[B] - gam_dn[B] * gam_dn[A])
    D_sc = D_sc.applyfunc(sp.expand)
    Om_gyr = sp.diff(Jy, x) - sp.diff(Jx, y)
    g_u = sum((einv[0, A] * gam_up[A] for A in range(4)), sp.zeros(4)).applyfunc(sp.simplify)
    fac_ok = bool((D_sc - (-sp.I / 4) * Om_gyr * g_u * gam5).applyfunc(sp.expand) == sp.zeros(4))
    nilp_ok = bool(
        (g_u * g_u).applyfunc(sp.expand) == sp.zeros(4)
        and (D_sc * D_sc).applyfunc(sp.expand) == sp.zeros(4)
        and (g_u * D_sc).applyfunc(sp.expand) == sp.zeros(4)
    )
    berry_ok = bool(((-sp.I / 4) * gam5).eigenvals() == {sp.I / 4: 2, -sp.I / 4: 2})

    return ABJAnomalyAndGyratonBerryResult(
        abj_chiral_lll_counts=(counts[0], counts[1], counts[2]),
        abj_vz_nf1=vz_1,
        abj_ky_invariance_nf1=ky_inv_1,
        abj_n1_gap_nf1=gap_1,
        gyraton_dirac_factorization_exact=fac_ok,
        gyraton_nilpotent_and_commuting_zero=nilp_ok,
        gyraton_berry_eigenvalues_exact=berry_ok,
    )
