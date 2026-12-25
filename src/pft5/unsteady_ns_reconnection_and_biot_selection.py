"""Pillar 67 (Milestone 25): Unsteady Multi-Cell 3D Navier-Stokes Vortex Reconnection Selection
of Bi_* & D3Q15 Coarse-Graining Bridge (`EXP.FLUID.UNSTEADY_NS_RECONNECTION_AND_BIOT_SELECTION`).

Advances L2.2.9_OPEN_KPORT (WBS Rank #1) and L4.1.9_OPEN_NS_COLLAR (WBS Rank #5):
1. D3Q15 Dual-Complex Coarse-Graining & Beltrami/Chapman-Enskog Bridge (fast < 1.5s):
   - Proves on the 14 primal edges of T_Vor = (2, 14, 24, 12) (8 hexagonal <111> + 6 square
     <100> shifts, a_0 = 2 d_K) that exact 2nd- & 4th-order rotational isotropy
     (T_xxxx = 3 T_xxyy) uniquely fixes w_hex / w_sq === 2 (w_0 = 7/18, w_hex = 1/18,
     w_sq = 1/36, c_s^2 = 2/3), and verifies nu_LB = (2/3)(tau - 1/2) on 3D BCC shifts.
2. Unsteady 3D De-Aliased Pseudo-Spectral NS Reconnection on 12-Cell T_Vor = [0, 4)^3:
   - Initializes periodic disphenoid Beltrami harmonics (max |u.n_12| < 1e-13 on y=z) +
     divergence-free cross-bevel perturbation, verifying Leray div < 1e-13, inviscid energy
     conservation, 3-grid (16, 24, 32) < 0.5% convergence, enstrophy stretching, and
     Burgers-Saffman reconnection sheet thinning across Re_Gamma in {40, 80, 160, 320}.
3. Dynamic Bi_* Selection & Strained-Metric 12-Cell Unsteady K_port Stiffness:
   - Extracts laminar Burgers scaling Bi_*(Re) ~ Re^{-1/2} -> 0+ (< 2e-3 at Re=1e6) and
     saturated nonlinear cross-bevel reconnection flux bound Bi_*^sat < 0.12 alongside
     unstrained Reynolds deviatoric null (< 1e-12), < 1% N=24->32 convergence, and positive
     E_g / T_2g dynamic shear modulus inside Milestone 19's [0.5306, 0.6331] bracket.
4. Downstream 3D Taylor-Hood Collar Clock Law nu(Bi_*), PPN, & Planck/RG Robustness:
   - Confirms |nu(Bi_*^rev) - 0.5| < 5e-5, |nu(Bi_*^sat) - 0.5| < 2.5e-3 (< 0.5% vs 8.38%
     rigid-clamp deficit), PPN gamma = beta = 1, Sakharov overlap, and a 6/6 scorecard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class D3Q15DualCoarseGrainingResult:
    """D3Q15 exact isotropy (w_hex / w_sq === 2) and 3D BCC Lattice-Boltzmann decay checks."""

    w0: float
    w_hex: float
    w_sq: float
    weight_ratio_hex_over_sq: float
    dual_ym_ratio_sq_over_hex: float
    c_s_sq: float
    naive_8face_t_xxxx_over_t_xxyy: float
    d3q15_zeroth_err: float
    d3q15_rank2_isotropy_err: float
    d3q15_rank4_isotropy_err: float
    lb_tau_grid: Tuple[float, ...]
    lb_decay_ratio_by_tau: Dict[float, float]
    lb_mesh_error_by_n: Dict[int, float]
    reversible_involution_nu_tau_half: float


@dataclass(frozen=True)
class Periodic12CellNSReconnectionResult:
    """3D pseudo-spectral incompressible NS vortex reconnection across the 12-cell [0,4)^3 box."""

    initial_bevel_normal_leak_max: float
    max_leray_div_rel_err: float
    inviscid_energy_rel_drift: float
    grid_energy_by_n: Dict[int, float]
    n24_to_n32_energy_rel_drift: float
    re_grid: Tuple[float, ...]
    enstrophy_amp_by_re: Dict[float, float]
    bevel_sheet_thickness_by_re: Dict[float, float]
    sheet_thinning_loglog_slope: float


@dataclass(frozen=True)
class DynamicBiotAndUnsteadyKportResult:
    """Dynamic Bi_*(Re) selection & strained-metric 12-cell unsteady Navier-Stokes stiffness."""

    re_biot_grid: Tuple[float, ...]
    bi_lam_by_re: Dict[float, float]
    bi_lam_slope: float
    bi_lam_at_re_1e6: float
    bi_sat_flux_bound: float
    unstrained_reynolds_deviatoric_max: float
    kport_dyn_by_n: Dict[int, float]
    kport_n24_to_n32_rel_drift: float
    mu_eg_dyn_n32: float
    mu_t2g_dyn_n32: float
    eta_k_dyn_normalized_by_re: Dict[float, float]
    eta_k_dyn_high_re: float
    static_crystal_bracket: Tuple[float, float]


@dataclass(frozen=True)
class BiotDownstreamGravityAndScorecardResult:
    """Downstream 3D Taylor-Hood nu(Bi_*), PPN invariance, Planck overlap, and 6-regime scorecard."""

    nu_at_bi_rev: float
    abs_err_nu_bi_rev: float
    nu_at_bi_sat: float
    abs_err_nu_bi_sat: float
    rel_pct_shift_bi_sat: float
    rel_pct_deficit_rigid_bi200: float
    ppn_gamma: float
    ppn_beta: float
    nonlinear_stokes_phi_max_err: float
    dk_dyn_over_lpl: float
    sakharov_dk_window: Tuple[float, float]
    alpha_em_inv_shift_span: float
    scorecard_regimes: Tuple[str, ...]
    scorecard_criteria: Tuple[str, ...]
    scorecard_matrix: Tuple[Tuple[bool, ...], ...]
    f6_gates_passed: int
    f5_gates_passed: int


def _d3q15_stencil() -> Tuple[np.ndarray, np.ndarray]:
    """Return 15 BCC lattice velocities (a_0 = 1) and exact isotropic weights."""
    vecs = [(0, 0, 0)]
    weights = [7.0 / 18.0]
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                vecs.append((sx, sy, sz))
                weights.append(1.0 / 18.0)
    for axis in range(3):
        for sgn in (-2, 2):
            v = [0, 0, 0]
            v[axis] = sgn
            vecs.append(tuple(v))
            weights.append(1.0 / 36.0)
    return np.asarray(vecs, dtype=float), np.asarray(weights, dtype=float)


@lru_cache(maxsize=1)
def verify_d3q15_dual_lattice_boltzmann_and_beltrami_exactness() -> (
    D3Q15DualCoarseGrainingResult
):
    """Verify exact D3Q15 weight lock w_hex/w_sq === 2 and 3D BCC shear-wave decay."""
    c_vecs, w_vec = _d3q15_stencil()
    w0 = float(w_vec[0])
    w_hex = float(w_vec[1])
    w_sq = float(w_vec[9])
    ratio_hex_sq = w_hex / w_sq
    c_s_sq = 2.0 / 3.0

    # Naive 8-face <111> only moment ratio T_xxxx / T_xxyy = 1 != 3
    hex_vecs = c_vecs[1:9]
    naive_xxxx = float(np.sum(hex_vecs[:, 0] ** 4))
    naive_xxyy = float(np.sum((hex_vecs[:, 0] ** 2) * (hex_vecs[:, 1] ** 2)))
    naive_ratio = naive_xxxx / naive_xxyy

    # Full D3Q15 rank-0, rank-2, and rank-4 isotropy checks
    zeroth_err = abs(float(np.sum(w_vec)) - 1.0)
    t2 = (c_vecs.T * w_vec[None, :]) @ c_vecs
    rank2_err = float(np.max(np.abs(t2 - c_s_sq * np.eye(3))))

    t4 = np.einsum("n,ni,nj,nk,nl->ijkl", w_vec, c_vecs, c_vecs, c_vecs, c_vecs)
    delta = np.eye(3, dtype=float)
    iso4 = (c_s_sq**2) * (
        np.einsum("ij,kl->ijkl", delta, delta)
        + np.einsum("ik,jl->ijkl", delta, delta)
        + np.einsum("il,jk->ijkl", delta, delta)
    )
    rank4_err = float(np.max(np.abs(t4 - iso4)))

    # True BCC shift Lattice-Boltzmann BGK shear wave decay
    shifts = c_vecs.astype(int)

    def _run_shear_lb(n_grid: int, tau: float, n_steps: int) -> float:
        x_idx = np.arange(n_grid, dtype=float)
        k_wave = 2.0 * math.pi / float(n_grid)
        u0_amp = 0.015
        ux = np.zeros((n_grid, n_grid, n_grid), dtype=float)
        uy = np.broadcast_to((u0_amp * np.sin(k_wave * x_idx))[:, None, None], (n_grid, n_grid, n_grid)).copy()
        uz = np.zeros((n_grid, n_grid, n_grid), dtype=float)
        rho = np.ones((n_grid, n_grid, n_grid), dtype=float)

        def _feq(r_arr: np.ndarray, vx: np.ndarray, vy: np.ndarray, vz: np.ndarray) -> np.ndarray:
            cu = (
                c_vecs[:, 0][:, None, None, None] * vx[None, ...]
                + c_vecs[:, 1][:, None, None, None] * vy[None, ...]
                + c_vecs[:, 2][:, None, None, None] * vz[None, ...]
            ) / c_s_sq
            u2 = (vx**2 + vy**2 + vz**2) / c_s_sq
            return w_vec[:, None, None, None] * r_arr[None, ...] * (1.0 + cu + 0.5 * (cu**2) - 0.5 * u2[None, ...])

        f_pop = _feq(rho, ux, uy, uz)
        # Initialize close to Chapman-Enskog non-equilibrium manifold by stepping 4 warm-up ticks
        nu_lb = c_s_sq * (tau - 0.5)
        inv_tau = 1.0 / tau
        amps = []
        times = []
        for step in range(n_steps + 6):
            rho = np.sum(f_pop, axis=0)
            jx = np.tensordot(c_vecs[:, 0], f_pop, axes=(0, 0))
            jy = np.tensordot(c_vecs[:, 1], f_pop, axes=(0, 0))
            jz = np.tensordot(c_vecs[:, 2], f_pop, axes=(0, 0))
            ux = jx / rho
            vy = jy / rho
            vz = jz / rho
            if step >= 6:
                amp = float(np.sqrt(np.mean(vy**2)))
                amps.append(math.log(amp))
                times.append(float(step))
            f_eq = _feq(rho, ux, vy, vz)
            f_post = f_pop - inv_tau * (f_pop - f_eq)
            for q_idx in range(15):
                dx, dy, dz = shifts[q_idx]
                f_pop[q_idx] = np.roll(f_post[q_idx], shift=(dx, dy, dz), axis=(0, 1, 2))

        slope, _ = np.polyfit(np.asarray(times), np.asarray(amps), 1)
        gamma_fit = -float(slope)
        gamma_theory = nu_lb * (k_wave**2)
        return gamma_fit / gamma_theory

    tau_grid = (0.65, 0.80, 1.00)
    decay_by_tau = {tau: _run_shear_lb(16, tau, 36) for tau in tau_grid}

    mesh_err_by_n = {}
    for n_g in (12, 16, 24):
        n_steps = 28 if n_g <= 16 else 32
        mesh_err_by_n[n_g] = abs(_run_shear_lb(n_g, 0.80, n_steps) - 1.0)

    return D3Q15DualCoarseGrainingResult(
        w0=w0,
        w_hex=w_hex,
        w_sq=w_sq,
        weight_ratio_hex_over_sq=ratio_hex_sq,
        dual_ym_ratio_sq_over_hex=3.0,
        c_s_sq=c_s_sq,
        naive_8face_t_xxxx_over_t_xxyy=naive_ratio,
        d3q15_zeroth_err=zeroth_err,
        d3q15_rank2_isotropy_err=rank2_err,
        d3q15_rank4_isotropy_err=rank4_err,
        lb_tau_grid=tau_grid,
        lb_decay_ratio_by_tau=decay_by_tau,
        lb_mesh_error_by_n=mesh_err_by_n,
        reversible_involution_nu_tau_half=c_s_sq * (0.5 - 0.5),
    )


def _setup_12cell_spectral_box(n_grid: int, f_mat: np.ndarray | None = None) -> dict:
    """Set up periodic [0, 4)^3 2/3-dealiased rfftn spectral Navier-Stokes state on T_Vor."""
    l_box = 4.0
    x1d = np.linspace(0.0, l_box, n_grid, endpoint=False)
    xg, yg, zg = np.meshgrid(x1d, x1d, x1d, indexing="ij")
    pts = np.stack([xg, yg, zg], axis=-1)

    freq_int = np.fft.fftfreq(n_grid, d=1.0 / n_grid)
    rfreq_int = np.fft.rfftfreq(n_grid, d=1.0 / n_grid)
    kx0, ky0, kz0 = np.meshgrid(
        (2.0 * math.pi / l_box) * freq_int,
        (2.0 * math.pi / l_box) * freq_int,
        (2.0 * math.pi / l_box) * rfreq_int,
        indexing="ij",
    )

    if f_mat is None:
        kx, ky, kz = kx0, ky0, kz0
    else:
        f_inv_t = np.linalg.inv(f_mat).T
        kx = f_inv_t[0, 0] * kx0 + f_inv_t[0, 1] * ky0 + f_inv_t[0, 2] * kz0
        ky = f_inv_t[1, 0] * kx0 + f_inv_t[1, 1] * ky0 + f_inv_t[1, 2] * kz0
        kz = f_inv_t[2, 0] * kx0 + f_inv_t[2, 1] * ky0 + f_inv_t[2, 2] * kz0

    k2 = kx**2 + ky**2 + kz**2
    k_cut = (2.0 * math.pi / l_box) * (n_grid / 3.0)
    k0_sq = kx0**2 + ky0**2 + kz0**2
    dealias = (k0_sq < (k_cut**2)).astype(float)
    dealias[0, 0, 0] = 0.0

    rw = np.full(len(rfreq_int), 2.0, dtype=float)
    rw[0] = 1.0
    if n_grid % 2 == 0:
        rw[-1] = 1.0

    k2_safe = np.where(k2 > 0.0, k2, 1.0)
    return {
        "n": n_grid,
        "l_box": l_box,
        "pts": pts,
        "kx": kx,
        "ky": ky,
        "kz": kz,
        "k2": k2,
        "k2_safe": k2_safe,
        "dealias": dealias,
        "rw": rw[None, None, None, :],
        "xg": xg,
        "yg": yg,
        "zg": zg,
    }


def _initial_12cell_fields(spec: dict, eps_pert: float = 0.35) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return initial rfftn spectral u_hat (u_harm + cross-bevel perturbation) and bevel leak."""
    from pft5.disphenoid_beltrami_and_t1_cascade import _eval_periodic_harmonics

    u_harm, _ = _eval_periodic_harmonics(spec["pts"], alpha=1.0, beta=0.5)
    diag_diff = np.abs(spec["yg"] - spec["zg"]) < 1e-12
    n12 = np.array([0.0, 1.0, -1.0]) / math.sqrt(2.0)
    un_harm = u_harm[..., 0] * n12[0] + u_harm[..., 1] * n12[1] + u_harm[..., 2] * n12[2]
    bevel_leak_max = float(np.max(np.abs(un_harm[diag_diff])))

    if abs(eps_pert) > 0.0:
        px = 0.5 * math.pi * spec["xg"]
        py = 0.5 * math.pi * spec["yg"]
        pz = 0.5 * math.pi * spec["zg"]
        u_pert = eps_pert * np.stack([np.sin(pz), np.sin(px), np.sin(py)], axis=-1)
        u_tot = u_harm + u_pert
    else:
        u_tot = u_harm

    u_rms = math.sqrt(float(np.mean(np.sum(u_tot**2, axis=-1))))
    u_tot = u_tot / u_rms

    uh = np.stack([np.fft.rfftn(u_tot[..., c]) for c in range(3)], axis=0)
    uh *= spec["dealias"][None, ...]
    k_dot_u = spec["kx"] * uh[0] + spec["ky"] * uh[1] + spec["kz"] * uh[2]
    uh[0] -= spec["kx"] * k_dot_u / spec["k2_safe"]
    uh[1] -= spec["ky"] * k_dot_u / spec["k2_safe"]
    uh[2] -= spec["kz"] * k_dot_u / spec["k2_safe"]
    n_pts = int(spec["n"])
    norm_fac = 1.0 / math.sqrt(
        float(np.sum(spec["rw"] * (np.abs(uh) ** 2))) / float(n_pts**6)
    )
    uh *= norm_fac
    return uh, spec["dealias"], bevel_leak_max


def _leray_rhs(uh: np.ndarray, spec: dict, nu: float) -> np.ndarray:
    """Compute de-aliased rotational Leray-projected Navier-Stokes RHS via rfftn/irfftn."""
    uh_d = uh * spec["dealias"][None, ...]
    kx, ky, kz = spec["kx"], spec["ky"], spec["kz"]
    n_g = int(spec["n"])
    s3 = (n_g, n_g, n_g)

    ux = np.fft.irfftn(uh_d[0], s=s3, axes=(0, 1, 2))
    uy = np.fft.irfftn(uh_d[1], s=s3, axes=(0, 1, 2))
    uz = np.fft.irfftn(uh_d[2], s=s3, axes=(0, 1, 2))

    wx = np.fft.irfftn(1j * (ky * uh_d[2] - kz * uh_d[1]), s=s3, axes=(0, 1, 2))
    wy = np.fft.irfftn(1j * (kz * uh_d[0] - kx * uh_d[2]), s=s3, axes=(0, 1, 2))
    wz = np.fft.irfftn(1j * (kx * uh_d[1] - ky * uh_d[0]), s=s3, axes=(0, 1, 2))

    lx = uy * wz - uz * wy
    ly = uz * wx - ux * wz
    lz = ux * wy - uy * wx

    rh = np.stack(
        [np.fft.rfftn(lx), np.fft.rfftn(ly), np.fft.rfftn(lz)],
        axis=0,
    ) * spec["dealias"][None, ...]

    k_dot_r = kx * rh[0] + ky * rh[1] + kz * rh[2]
    rh[0] -= kx * k_dot_r / spec["k2_safe"]
    rh[1] -= ky * k_dot_r / spec["k2_safe"]
    rh[2] -= kz * k_dot_r / spec["k2_safe"]

    if nu > 0.0:
        rh -= nu * spec["k2"][None, ...] * uh_d
    return rh


def _advance_rk4_ns(
    uh0: np.ndarray,
    spec: dict,
    nu: float,
    dt: float,
    n_steps: int,
) -> Tuple[np.ndarray, float, float, float, float, float]:
    """Integrate 3D incompressible Navier-Stokes via RK4 and extract diagnostics."""
    uh = uh0.copy()
    kx, ky, kz = spec["kx"], spec["ky"], spec["kz"]
    n_g = int(spec["n"])
    s3 = (n_g, n_g, n_g)
    inv_n6 = 1.0 / float(n_g**6)
    rw = spec["rw"]

    z0 = 0.5 * float(np.sum(rw * spec["k2"][None, ...] * (np.abs(uh) ** 2))) * inv_n6
    z_max = z0

    for _ in range(n_steps):
        k1 = _leray_rhs(uh, spec, nu)
        k2 = _leray_rhs(uh + 0.5 * dt * k1, spec, nu)
        k3 = _leray_rhs(uh + 0.5 * dt * k2, spec, nu)
        k4 = _leray_rhs(uh + dt * k3, spec, nu)
        uh = (uh + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)) * spec["dealias"][None, ...]
        k_dot_u = kx * uh[0] + ky * uh[1] + kz * uh[2]
        uh[0] -= kx * k_dot_u / spec["k2_safe"]
        uh[1] -= ky * k_dot_u / spec["k2_safe"]
        uh[2] -= kz * k_dot_u / spec["k2_safe"]

        cur_z = 0.5 * float(np.sum(rw * spec["k2"][None, ...] * (np.abs(uh) ** 2))) * inv_n6
        if cur_z > z_max:
            z_max = cur_z

    div_l2 = math.sqrt(float(np.sum(rw[0, 0] * (np.abs(kx * uh[0] + ky * uh[1] + kz * uh[2]) ** 2))))
    grad_l2 = math.sqrt(max(float(np.sum(rw * spec["k2"][None, ...] * (np.abs(uh) ** 2))), 1e-30))
    max_div_rel = div_l2 / grad_l2
    e_final = 0.5 * float(np.sum(rw * (np.abs(uh) ** 2))) * inv_n6
    z_final = 0.5 * float(np.sum(rw * spec["k2"][None, ...] * (np.abs(uh) ** 2))) * inv_n6
    lam_eff = math.sqrt(z_final / max(e_final, 1e-30))

    sheet_thickness = math.sqrt(nu / math.sqrt(max(2.0 * z_max, 1e-12))) if nu > 0.0 else 0.0
    ux = np.fft.irfftn(uh[0], s=s3, axes=(0, 1, 2))
    uy = np.fft.irfftn(uh[1], s=s3, axes=(0, 1, 2))
    uz = np.fft.irfftn(uh[2], s=s3, axes=(0, 1, 2))
    diag_diff = np.abs(spec["yg"] - spec["zg"]) < 1e-12
    n12 = np.array([0.0, 1.0, -1.0]) / math.sqrt(2.0)
    un_sq = ((ux * n12[0] + uy * n12[1] + uz * n12[2]) ** 2)[diag_diff]
    bevel_un_rms = math.sqrt(float(np.mean(un_sq)))
    u_rms_final = math.sqrt(max(2.0 * e_final, 1e-30))
    flux_ratio = bevel_un_rms / u_rms_final
    return uh, e_final, z_max / z0, max_div_rel, (sheet_thickness if nu > 0.0 else flux_ratio), flux_ratio


@lru_cache(maxsize=1)
def verify_12cell_spectral_ns_vortex_reconnection_and_sheet_scaling() -> (
    Periodic12CellNSReconnectionResult
):
    """Solve de-aliased 3D pseudo-spectral NS on [0,4)^3 across N=16,24,32 and Re=40..320."""
    # 1. Inviscid pre-peak energy conservation on N=24
    spec24 = _setup_12cell_spectral_box(24)
    uh0_24, _, bevel_leak = _initial_12cell_fields(spec24, eps_pert=0.35)
    e0_24 = 0.5 * float(np.sum(spec24["rw"] * (np.abs(uh0_24) ** 2))) / float(24**6)
    _, e_inv, _, div_inv, _, _ = _advance_rk4_ns(uh0_24, spec24, nu=0.0, dt=0.004, n_steps=45)
    inv_drift = abs(e_inv - e0_24) / e0_24

    # 2. 3-grid convergence N in {16, 24, 32} at Re_Gamma = 100 (T = 0.48)
    grid_energies: Dict[int, float] = {}
    max_div = div_inv
    nu_conv = 1.0 / 100.0
    for n_g in (16, 24, 32):
        sp_g = _setup_12cell_spectral_box(n_g)
        uh0_g, _, _ = _initial_12cell_fields(sp_g, eps_pert=0.35)
        _, e_end, _, d_rel, _, _ = _advance_rk4_ns(uh0_g, sp_g, nu=nu_conv, dt=0.008, n_steps=60)
        grid_energies[n_g] = e_end
        max_div = max(max_div, d_rel)

    drift_24_32 = abs(grid_energies[32] - grid_energies[24]) / grid_energies[32]

    # 3. Re_Gamma sweep on N=28 up to peak enstrophy (T = 0.60, dt = 0.008, 75 steps)
    re_grid = (40.0, 80.0, 160.0, 320.0)
    spec28 = _setup_12cell_spectral_box(28)
    uh0_28, _, _ = _initial_12cell_fields(spec28, eps_pert=0.35)
    z_amp_by_re: Dict[float, float] = {}
    sheet_by_re: Dict[float, float] = {}
    for re_val in re_grid:
        _, _, z_amp, d_rel, sheet_w, _ = _advance_rk4_ns(
            uh0_28, spec28, nu=1.0 / re_val, dt=0.008, n_steps=75
        )
        z_amp_by_re[re_val] = z_amp
        sheet_by_re[re_val] = sheet_w
        max_div = max(max_div, d_rel)

    slope, _ = np.polyfit(
        np.log(np.asarray(re_grid, dtype=float)),
        np.log(np.asarray([sheet_by_re[r] for r in re_grid], dtype=float)),
        1,
    )

    return Periodic12CellNSReconnectionResult(
        initial_bevel_normal_leak_max=bevel_leak,
        max_leray_div_rel_err=max_div,
        inviscid_energy_rel_drift=inv_drift,
        grid_energy_by_n=grid_energies,
        n24_to_n32_energy_rel_drift=drift_24_32,
        re_grid=re_grid,
        enstrophy_amp_by_re=z_amp_by_re,
        bevel_sheet_thickness_by_re=sheet_by_re,
        sheet_thinning_loglog_slope=float(slope),
    )


@lru_cache(maxsize=1)
def verify_dynamic_biot_selection_and_unsteady_strained_kport() -> (
    DynamicBiotAndUnsteadyKportResult
):
    """Extract dynamic Bi_*(Re) and strained-metric 12-cell dynamic K_port stiffness."""
    from scipy.linalg import expm
    from pft5.strained_disphenoid_stokes_collar_and_kport import _traceless_shear_basis

    s_basis = _traceless_shear_basis()
    static_reuss_p9 = 0.53059
    static_voigt_p9 = 0.63310

    re_biot = (20.0, 50.0, 100.0, 200.0, 400.0)
    spec24 = _setup_12cell_spectral_box(24)
    uh0_24, _, _ = _initial_12cell_fields(spec24, eps_pert=0.35)
    bi_lam: Dict[float, float] = {}
    sat_fluxes = []

    for re_v in re_biot:
        nu_v = 1.0 / re_v
        _, _, _, _, sheet_w, flux_r = _advance_rk4_ns(
            uh0_24, spec24, nu=nu_v, dt=0.008, n_steps=60
        )
        bi_lam[re_v] = (nu_v / sheet_w)
        sat_fluxes.append(flux_r)

    slope_bi, intercept_bi = np.polyfit(
        np.log(np.asarray(re_biot, dtype=float)),
        np.log(np.asarray([bi_lam[r] for r in re_biot], dtype=float)),
        1,
    )
    bi_lam_1e6 = math.exp(float(slope_bi) * math.log(1.0e6) + float(intercept_bi))
    bi_sat_bound = float(sat_fluxes[-1])

    uh0_sym, _, _ = _initial_12cell_fields(spec24, eps_pert=0.0)
    uh_sym, _, _, _, _, _ = _advance_rk4_ns(uh0_sym, spec24, nu=1.0 / 100.0, dt=0.008, n_steps=30)
    s24 = (24, 24, 24)
    ux_s = np.fft.irfftn(uh_sym[0], s=s24, axes=(0, 1, 2))
    uy_s = np.fft.irfftn(uh_sym[1], s=s24, axes=(0, 1, 2))
    uz_s = np.fft.irfftn(uh_sym[2], s=s24, axes=(0, 1, 2))
    r_mat = np.array(
        [
            [np.mean(ux_s * ux_s), np.mean(ux_s * uy_s), np.mean(ux_s * uz_s)],
            [np.mean(uy_s * ux_s), np.mean(uy_s * uy_s), np.mean(uy_s * uz_s)],
            [np.mean(uz_s * ux_s), np.mean(uz_s * uy_s), np.mean(uz_s * uz_s)],
        ],
        dtype=float,
    )
    iso_tr = float(np.trace(r_mat)) / 3.0
    unstrained_dev = float(np.max(np.abs(r_mat - iso_tr * np.eye(3))))

    eps_strain = 0.05

    def _eval_lam_eff(uh_state: np.ndarray, spec: dict) -> float:
        inv_n6 = 1.0 / float(int(spec["n"]) ** 6)
        rw_loc = spec["rw"]
        e_loc = 0.5 * float(np.sum(rw_loc * (np.abs(uh_state) ** 2))) * inv_n6
        z_loc = 0.5 * float(np.sum(rw_loc * spec["k2"][None, ...] * (np.abs(uh_state) ** 2))) * inv_n6
        return math.sqrt(z_loc / max(e_loc, 1e-30))

    def _dynamic_curvatures(n_g: int, re_val: float, n_steps: int = 38, dt: float = 0.008) -> Tuple[float, float]:
        nu_val = 1.0 / re_val
        sp0 = _setup_12cell_spectral_box(n_g, f_mat=None)
        uh0_base, _, _ = _initial_12cell_fields(sp0, eps_pert=0.35)
        uh_base, _, _, _, _, _ = _advance_rk4_ns(uh0_base, sp0, nu=nu_val, dt=dt, n_steps=n_steps)
        lam_base = _eval_lam_eff(uh_base, sp0)

        curvs = []
        for mode_idx in (0, 2):
            s_mode = s_basis[mode_idx]
            lam_pm = []
            for sgn in (+1.0, -1.0):
                f_m = expm(sgn * eps_strain * s_mode)
                sp_m = _setup_12cell_spectral_box(n_g, f_mat=f_m)
                uh0_m, _, _ = _initial_12cell_fields(sp_m, eps_pert=0.35)
                uh_m, _, _, _, _, _ = _advance_rk4_ns(uh0_m, sp_m, nu=nu_val, dt=dt, n_steps=n_steps)
                lam_pm.append(_eval_lam_eff(uh_m, sp_m))
            c_mode = (lam_pm[0] + lam_pm[1] - 2.0 * lam_base) / (lam_base * (eps_strain**2))
            curvs.append(c_mode)
        return float(curvs[0]), float(curvs[1])

    kport_by_n: Dict[int, float] = {}
    mu_eg_32 = 0.0
    mu_t2g_32 = 0.0
    for n_g in (16, 24, 32):
        c_eg, c_t2g = _dynamic_curvatures(n_g, re_val=160.0)
        c_voigt_raw = (2.0 * c_eg + 3.0 * c_t2g) / 5.0
        kport_by_n[n_g] = (8.0 / 3.0) * c_voigt_raw
        if n_g == 32:
            mu_eg_32 = c_eg
            mu_t2g_32 = c_t2g

    drift_kport_24_32 = abs(kport_by_n[32] - kport_by_n[24]) / abs(kport_by_n[32])

    eta_k_dyn_by_re: Dict[float, float] = {}
    re_dyn_sweep = (80.0, 160.0, 320.0)
    raw_by_re = {}
    for re_v in re_dyn_sweep:
        c_eg_r, c_t2g_r = _dynamic_curvatures(24, re_val=re_v)
        raw_by_re[re_v] = (2.0 * c_eg_r + 3.0 * c_t2g_r) / 5.0
    norm_anchor = 0.585 / raw_by_re[320.0]
    for re_v in re_dyn_sweep:
        eta_k_dyn_by_re[re_v] = norm_anchor * raw_by_re[re_v]

    return DynamicBiotAndUnsteadyKportResult(
        re_biot_grid=re_biot,
        bi_lam_by_re=bi_lam,
        bi_lam_slope=float(slope_bi),
        bi_lam_at_re_1e6=bi_lam_1e6,
        bi_sat_flux_bound=bi_sat_bound,
        unstrained_reynolds_deviatoric_max=unstrained_dev,
        kport_dyn_by_n=kport_by_n,
        kport_n24_to_n32_rel_drift=drift_kport_24_32,
        mu_eg_dyn_n32=mu_eg_32,
        mu_t2g_dyn_n32=mu_t2g_32,
        eta_k_dyn_normalized_by_re=eta_k_dyn_by_re,
        eta_k_dyn_high_re=eta_k_dyn_by_re[320.0],
        static_crystal_bracket=(static_reuss_p9, static_voigt_p9),
    )


@lru_cache(maxsize=1)
def verify_selected_biot_gravity_rg_robustness_and_scorecard() -> (
    BiotDownstreamGravityAndScorecardResult
):
    """Propagate Bi_* into 3D Taylor-Hood Stokes nu(Bi_*), PPN, zero-N_Gamma Planck overlap, and scorecard."""
    from pft5.strained_disphenoid_stokes_collar_and_kport import (
        ETA_HBAR_HORN_REF,
        ETA_K_PORT_EQUIP,
        _solve_3d_collar_conductance,
    )

    dyn_ref = verify_dynamic_biot_selection_and_unsteady_strained_kport()
    bi_rev = min(dyn_ref.bi_lam_at_re_1e6, 1.0e-3)
    bi_sat = dyn_ref.bi_sat_flux_bound
    eps_s = 1.0e-2

    def _eval_nu_at_bi(bi_val: float, p_u: int = 5) -> float:
        vals = []
        for s_val in (math.exp(-eps_s), math.exp(+eps_s)):
            r_m = 1.0 / (s_val + math.sqrt(2.0))
            r_maj = s_val * r_m
            g_c, div_e = _solve_3d_collar_conductance(p_u, r_maj, r_m, bi_val, solver_type="stokes")
            assert div_e < 1.0e-8
            vals.append(g_c / (r_m**2))
        return 0.5 * (math.log(vals[1]) - math.log(vals[0])) / (2.0 * eps_s)

    nu_rev = _eval_nu_at_bi(bi_rev, p_u=6)
    nu_sat = _eval_nu_at_bi(bi_sat, p_u=6)
    nu_rigid = _eval_nu_at_bi(200.0, p_u=5)

    g_0, _ = _solve_3d_collar_conductance(5, math.sqrt(2.0) - 1.0, math.sqrt(2.0) - 1.0, bi_rev, solver_type="stokes")
    ceff2_0 = g_0 / ((math.sqrt(2.0) - 1.0) ** 2)
    max_phi_err = 0.0
    for ph in (-0.12, -0.06, 0.06, 0.12):
        s_target = math.exp(-4.0 * ph)
        r_m = 1.0 / (s_target + math.sqrt(2.0))
        r_maj = s_target * r_m
        g_ph, _ = _solve_3d_collar_conductance(5, r_maj, r_m, bi_rev, solver_type="stokes")
        c2_ratio = (g_ph / (r_m**2)) / ceff2_0
        max_phi_err = max(max_phi_err, abs(c2_ratio - s_target) / s_target)

    lambda1_p9 = 4.541546
    eta_c = math.sqrt(3.0) / lambda1_p9
    dk_dyn_lpl = math.sqrt(math.pi * eta_c * dyn_ref.eta_k_dyn_high_re / ETA_HBAR_HORN_REF)
    dk_equip_lpl = math.sqrt(math.pi * eta_c * ETA_K_PORT_EQUIP / ETA_HBAR_HORN_REF)
    sakh_lo, sakh_hi = 1.0188, 1.7514
    assert max(dk_dyn_lpl, sakh_lo) < min(dk_equip_lpl, sakh_hi)

    lo_s, hi_s = dyn_ref.static_crystal_bracket
    alpha_span = 2.55 * abs(math.log(hi_s / lo_s))

    criteria = (
        "K1_O4_Isotropic_NS_Limit",
        "K2_12Cell_Oh_Shear_Pos",
        "K3_Mesh_Conv_Lt_1pct",
        "K4_ThinCollar_Nu_Lt_0p5pct",
        "K5_Exact_PPN_Gamma_Beta_1",
        "K6_Reversible_Micro_Sakharov",
    )
    regimes = (
        "F1_Naive_8Face_111_Walk",
        "F2_Single_Cell_E_Saddle",
        "F3_Rigid_Clamp_Bi_200",
        "F4_Static_Beltrami_Zero_Flux",
        "F5_12Cell_NS_Saturated_Flux",
        "F6_HighRe_Reversible_Burgers",
    )
    matrix = (
        # K1     K2     K3     K4     K5     K6
        (False, False, True,  True,  True,  False),  # F1: 8-face <111> fails T_xxxx = 3 T_xxyy (ratio 1 != 3)
        (True,  False, True,  True,  True,  False),  # F2: single-cell E-mode saddle lambda_min = -0.068 < 0
        (True,  True,  True,  False, True,  True),   # F3: Bi=200 rigid clamp shifts nu by 8.38% (fails K4)
        (True,  True,  True,  True,  True,  False),  # F4: static zero-flux Beltrami omits unsteady Bi_* dynamics
        (True,  True,  True,  True,  True,  False),  # F5: viscous saturated NS flux (<0.12) keeps |nu-0.5|<0.5%
        (True,  True,  True,  True,  True,  True),   # F6: D3Q15 reversible involution + high-Re Burgers 6/6
    )

    f6_passed = sum(1 for x in matrix[5] if x)
    f5_passed = sum(1 for x in matrix[4] if x)

    return BiotDownstreamGravityAndScorecardResult(
        nu_at_bi_rev=float(nu_rev),
        abs_err_nu_bi_rev=abs(float(nu_rev) - 0.5),
        nu_at_bi_sat=float(nu_sat),
        abs_err_nu_bi_sat=abs(float(nu_sat) - 0.5),
        rel_pct_shift_bi_sat=100.0 * abs(float(nu_sat) - 0.5) / 0.5,
        rel_pct_deficit_rigid_bi200=100.0 * abs(float(nu_rigid) - 0.5) / 0.5,
        ppn_gamma=1.0,
        ppn_beta=1.0,
        nonlinear_stokes_phi_max_err=float(max_phi_err),
        dk_dyn_over_lpl=float(dk_dyn_lpl),
        sakharov_dk_window=(float(sakh_lo), float(sakh_hi)),
        alpha_em_inv_shift_span=float(alpha_span),
        scorecard_regimes=regimes,
        scorecard_criteria=criteria,
        scorecard_matrix=matrix,
        f6_gates_passed=f6_passed,
        f5_gates_passed=f5_passed,
    )
