"""Pillar 5 Engine: Variational 3D Kelvin Spinar Field Solver replacing hardcoded App.tsx polynomials."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.special import betainc

from pft5.spinar_cell import VortexFamilySample, compute_exact_vortex_family
from pft5.unified_coupled_action import solve_self_consistent_gravitating_soliton_bvp


def exact_bps_newtonian_potential(r: np.ndarray, ell_d: float = 1.0, epsilon_grav: float = 0.05) -> np.ndarray:
    """Exact closed-form Newtonian potential phi(r) solving -laplacian(phi) = 4*pi*eps*ell_d*rho_BPS(r).

    Uses m(u) = betainc(1.5, 4.5, u^2/(1+u^2)) and exact tail integral int_u^inf rho_tilde(t)/t dt
    = 256 / (35*pi*(1+u^2)^5), yielding finite C^inf core phi(0) = 256/(35*pi)*eps/ell_d and
    exact far-field phi(r) -> eps * ell_d / r.
    """
    u = np.asarray(r, dtype=float) / ell_d
    u_sq = u * u
    x = u_sq / (1.0 + u_sq)
    m_u = betainc(1.5, 4.5, x)
    # Safe evaluation of m(u)/u -> 0 as u -> 0
    safe_u = np.maximum(u, 1e-12)
    inner = np.where(u > 1e-8, m_u / safe_u, (512.0 / (21.0 * math.pi)) * u_sq)
    outer_tail = 256.0 / (35.0 * math.pi * ((1.0 + u_sq) ** 5))
    return epsilon_grav * (inner + outer_tail)


@dataclass(frozen=True)
class VariationalKelvinFieldResult:
    lattice_side: int
    spacing: float
    defect_mode: str
    gravity_mode: str
    s_D_vac: float
    R0: float
    positions: np.ndarray  # (N, 3)
    phi: np.ndarray  # (N,)
    alpha: np.ndarray  # (N,)
    beta: np.ndarray  # (N,)
    lambda_R: np.ndarray  # (N,)
    lambda_r: np.ndarray  # (N,)
    transfer_speed_ratio: np.ndarray  # (N,) c_op / c_* = exp(beta)
    clock_rate: np.ndarray  # (N,) d_tau / dt = exp(alpha + beta)
    s_D: np.ndarray  # (N,)
    regimes: list[str]
    q_exp: np.ndarray  # (N,)
    R_scale: np.ndarray  # (N,)
    I_tor: np.ndarray  # (N,)
    I_pol: np.ndarray  # (N,)
    volumes: np.ndarray  # (N,)
    max_volume_rel_error: float

    def to_snapshot_dict(self) -> dict[str, Any]:
        """Serialize 3D field snapshot cleanly for browser/WebGL consumers (e.g., aut-metric-plenum)."""
        return {
            "lattice_side": self.lattice_side,
            "spacing": self.spacing,
            "defect_mode": self.defect_mode,
            "gravity_mode": self.gravity_mode,
            "s_D_vac": self.s_D_vac,
            "R0": self.R0,
            "max_volume_rel_error": self.max_volume_rel_error,
            "nodes": [
                {
                    "pos": [float(self.positions[i, 0]), float(self.positions[i, 1]), float(self.positions[i, 2])],
                    "phi": float(self.phi[i]),
                    "alpha": float(self.alpha[i]),
                    "beta": float(self.beta[i]),
                    "transfer_speed_ratio": float(self.transfer_speed_ratio[i]),
                    "clock_rate": float(self.clock_rate[i]),
                    "s_D": float(self.s_D[i]),
                    "regime": self.regimes[i],
                    "q_exp": float(self.q_exp[i]),
                    "R_scale": float(self.R_scale[i]),
                    "I_tor": float(self.I_tor[i]),
                    "I_pol": float(self.I_pol[i]),
                    "volume": float(self.volumes[i]),
                }
                for i in range(len(self.phi))
            ],
        }


def run_variational_kelvin_field(
    lattice_side: int = 9,
    spacing: float = 1.0,
    defect_mode: str = "single_q1",
    gravity_mode: str = "isotropic_coframe",
    epsilon_grav: float = 0.04,
    ell_d: float = 1.5,
    s_D_vac: float = 1.03,
    binary_separation: float = 3.0,
    R0: float = 1.0,
) -> VariationalKelvinFieldResult:
    """Evaluate an exact constant-volume 3D Kelvin Spinar field around Q=1 or binary Q=2 defects.

    Replaces hardcoded App.tsx Master Dwell polynomial warps with exact closed-form BPS Poisson
    potential + Weyl-cured (p,q)=(0,0) or Schwarzschild isotropic coframe operational scalars
    + exact fixed-volume (V = 2*pi^2*R0^3) Hill/Horn/Ring interpolation.
    """
    half_span = 0.5 * (lattice_side - 1) * spacing
    coords = np.linspace(-half_span, half_span, lattice_side)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    positions = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))

    if defect_mode == "single_q1":
        r = np.linalg.norm(positions, axis=1)
        phi = exact_bps_newtonian_potential(r, ell_d=ell_d, epsilon_grav=epsilon_grav)
    elif defect_mode == "binary_q2":
        c_a = np.array([0.0, 0.0, 0.5 * binary_separation])
        c_b = np.array([0.0, 0.0, -0.5 * binary_separation])
        ra = np.linalg.norm(positions - c_a, axis=1)
        rb = np.linalg.norm(positions - c_b, axis=1)
        phi = (
            exact_bps_newtonian_potential(ra, ell_d=ell_d, epsilon_grav=epsilon_grav)
            + exact_bps_newtonian_potential(rb, ell_d=ell_d, epsilon_grav=epsilon_grav)
        )
    else:
        raise ValueError(f"Unsupported defect_mode: {defect_mode}")

    if gravity_mode == "weyl_scalar":
        # Exact (p,q)=(0,0) Weyl-cured solution has alpha = +phi, beta = -2*phi (zero Nordtvedt shift)
        alpha = phi
        beta = -2.0 * phi
    elif gravity_mode == "isotropic_coframe":
        # Exact Schwarzschild isotropic coframe N=(1-phi/2)/(1+phi/2), Psi=(1+phi/2)^2
        # -> g_ij = e^{2*alpha} delta_ij, g_00 = -e^{2*(alpha+beta)} with beta_PPN=1 and spatial 2PN=3/2
        half_phi = np.clip(0.5 * phi, 0.0, 0.49)
        N_lap = (1.0 - half_phi) / (1.0 + half_phi)
        Psi_cf = (1.0 + half_phi) ** 2
        alpha = np.log(Psi_cf)
        beta = np.log(N_lap) - alpha
    elif gravity_mode == "coupled_soliton_bvp":
        if defect_mode != "single_q1":
            raise ValueError("coupled_soliton_bvp mode requires defect_mode='single_q1'.")
        bvp_sol = solve_self_consistent_gravitating_soliton_bvp(epsilon_G=epsilon_grav)
        r_dimless = np.linalg.norm(positions, axis=1) / ell_d
        r_clamped = np.clip(r_dimless, float(bvp_sol.r_grid[0]), float(bvp_sol.r_grid[-1]))
        N_lap = np.interp(r_clamped, bvp_sol.r_grid, bvp_sol.N_grid)
        Psi_cf = np.interp(r_clamped, bvp_sol.r_grid, bvp_sol.Psi_grid)
        alpha = np.log(Psi_cf)
        beta = np.log(N_lap) - alpha
        phi = 1.0 - N_lap
    else:
        raise ValueError(f"Unsupported gravity_mode: {gravity_mode}")

    # Spinar two-radius operational pullback and microscopic clock/transfer rates:
    # delta(R)/R0 ~ lambda_R = alpha + (4/3)*beta < 0, delta(r)/r0 ~ lambda_r = alpha - (2/3)*beta > 0
    lambda_R = alpha + (4.0 / 3.0) * beta
    lambda_r = alpha - (2.0 / 3.0) * beta
    transfer_speed_ratio = np.exp(beta)
    clock_rate = np.exp(alpha + beta)

    vortex = compute_exact_vortex_family(R0=R0)
    samples: list[VortexFamilySample] = vortex.samples
    s_tab = np.asarray([s.s_D for s in samples])
    q_tab = np.asarray([s.q_exp for s in samples])
    rscale_tab = np.asarray([s.R_scale for s in samples])
    itor_tab = np.asarray([s.I_tor for s in samples])
    ipol_tab = np.asarray([s.I_pol for s in samples])

    # Local Kelvin major scale contracts near mass as s_D(x) = s_D_vac * exp(lambda_R(x))
    s_D_raw = s_D_vac * np.exp(lambda_R)
    s_D_clamped = np.clip(s_D_raw, float(s_tab[0]), float(s_tab[-1]))

    q_arr = np.interp(s_D_clamped, s_tab, q_tab)
    R_arr = np.interp(s_D_clamped, s_tab, rscale_tab)
    I_tor_arr = np.interp(s_D_clamped, s_tab, itor_tab)
    I_pol_arr = np.interp(s_D_clamped, s_tab, ipol_tab)

    V_target = 2.0 * (math.pi**2) * (R0**3)
    # Volume along constant-V table is conserved to table interpolation precision
    vol_tab = np.asarray([s.volume for s in samples])
    vols = np.interp(s_D_clamped, s_tab, vol_tab)
    max_vol_err = float(np.max(np.abs(vols - V_target) / V_target))

    regimes = [
        ("horn" if abs(float(sd) - 1.0) < 0.002 else ("ring" if float(sd) > 1.0 else "hill"))
        for sd in s_D_clamped
    ]

    return VariationalKelvinFieldResult(
        lattice_side=lattice_side,
        spacing=spacing,
        defect_mode=defect_mode,
        gravity_mode=gravity_mode,
        s_D_vac=s_D_vac,
        R0=R0,
        positions=positions,
        phi=phi,
        alpha=alpha,
        beta=beta,
        lambda_R=lambda_R,
        lambda_r=lambda_r,
        transfer_speed_ratio=transfer_speed_ratio,
        clock_rate=clock_rate,
        s_D=s_D_clamped,
        regimes=regimes,
        q_exp=q_arr,
        R_scale=R_arr,
        I_tor=I_tor_arr,
        I_pol=I_pol_arr,
        volumes=vols,
        max_volume_rel_error=max_vol_err,
    )
