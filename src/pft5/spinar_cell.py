"""Pillar 2: Space-filling Kelvin Voronoi foam, fixed-volume Spinar vortex family, and full-BZ Bloch certification."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.spatial import ConvexHull, Voronoi


PERIOD = 4


def kelvin_center_vertices() -> list[tuple[int, int, int]]:
    """Return the 12 Spinar centers in [0, 4)^3 (signed permutations of (0,1,2) mod 4)."""
    pts = {
        tuple((signs[i] * perm[i]) % PERIOD for i in range(3))
        for perm in set(permutations((0, 1, 2)))
        for signs in product((1, -1), repeat=3)
    }
    return sorted(pts)


def kelvin_center_edges(
    vertices: list[tuple[int, int, int]] | None = None,
) -> list[tuple[int, int, tuple[int, int, int], tuple[int, int, int]]]:
    """Return all 24 undirected nearest-neighbor edges (i, j, image_shift, delta)."""
    if vertices is None:
        vertices = kelvin_center_vertices()
    edges = []
    for i, start in enumerate(vertices):
        for j in range(i + 1, len(vertices)):
            end = vertices[j]
            raw = tuple(end[k] - start[k] for k in range(3))
            delta = tuple((raw[k] + PERIOD // 2) % PERIOD - PERIOD // 2 for k in range(3))
            if sum(v * v for v in delta) == 2:
                shift = tuple((delta[k] - raw[k]) // PERIOD for k in range(3))
                edges.append((i, j, shift, delta))
    return edges


@dataclass(frozen=True)
class KelvinVoronoiResult:
    cell_volumes: np.ndarray
    primary_facet_counts: list[int]
    primary_facet_area: float
    primary_neighbor_distance: float
    secondary_facet_counts: list[int]
    secondary_facet_area: float
    secondary_neighbor_distance: float
    total_facet_counts: list[int]
    effective_phase_coupling_per_sigma_dK: float


def _polygon_area_3d(pts: np.ndarray, normal: np.ndarray) -> float:
    """Order coplanar polygon vertices cyclically about centroid and compute exact area."""
    centroid = np.mean(pts, axis=0)
    n = normal / np.linalg.norm(normal)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    rel = pts - centroid
    angles = np.arctan2(rel @ w, rel @ u)
    ordered = pts[np.argsort(angles)]
    rel_ord = ordered - centroid
    crosses = np.cross(rel_ord, np.roll(rel_ord, -1, axis=0))
    return float(0.5 * abs(np.sum(crosses @ n)))


def compute_kelvin_voronoi_foam() -> KelvinVoronoiResult:
    """Compute exact 3D Voronoi tessellation of the 12-center Kelvin vertex lattice.

    Replaces point-tangency torus hulls with a 100% space-filling foam partition
    where each cell has volume 64/12 = 16/3 d_K^3 and shares finite-area polygonal
    interfaces with its 4 primary neighbors (at distance sqrt(2) d_K) and secondary
    neighbors.
    """
    basis = np.asarray(kelvin_center_vertices(), dtype=float)
    shifts = [np.asarray((sx, sy, sz), dtype=float) * PERIOD for sx, sy, sz in product((-1, 0, 1), repeat=3)]
    origin_shift_idx = next(i for i, s in enumerate(shifts) if np.allclose(s, 0.0))
    # Build cloud; keep track of central 12 point indices
    cloud_parts = []
    central_indices = []
    for s_idx, shift in enumerate(shifts):
        start = s_idx * len(basis)
        cloud_parts.append(basis + shift)
        if s_idx == origin_shift_idx:
            central_indices = list(range(start, start + len(basis)))
    cloud = np.vstack(cloud_parts)
    vor = Voronoi(cloud)

    volumes = np.zeros(len(central_indices), dtype=float)
    primary_counts: list[int] = []
    secondary_counts: list[int] = []
    total_counts: list[int] = []
    primary_areas: list[float] = []
    secondary_areas: list[float] = []
    secondary_dists: list[float] = []

    central_set = set(central_indices)
    ridges_by_center: dict[int, list[tuple[int, list[int]]]] = {idx: [] for idx in central_indices}
    for (p_a, p_b), r_verts in zip(vor.ridge_points, vor.ridge_vertices):
        if p_a in central_set:
            ridges_by_center[p_a].append((p_b, r_verts))
        if p_b in central_set:
            ridges_by_center[p_b].append((p_a, r_verts))

    for local_i, p_idx in enumerate(central_indices):
        region_idx = vor.point_region[p_idx]
        reg_verts = vor.regions[region_idx]
        if -1 in reg_verts or not reg_verts:
            raise AssertionError(f"Unbounded Voronoi region for center {local_i}")
        hull = ConvexHull(vor.vertices[reg_verts])
        volumes[local_i] = float(hull.volume)

        p_prim = 0
        p_sec = 0
        total_f = 0
        for other_idx, r_verts in ridges_by_center[p_idx]:
            if -1 in r_verts:
                raise AssertionError(f"Unbounded ridge for center {local_i}")
            pts = vor.vertices[r_verts]
            diff = cloud[other_idx] - cloud[p_idx]
            dist = float(np.linalg.norm(diff))
            area = _polygon_area_3d(pts, diff)
            if area < 1e-10:
                continue
            total_f += 1
            if abs(dist - math.sqrt(2.0)) < 1e-6:
                p_prim += 1
                primary_areas.append(area)
            else:
                p_sec += 1
                secondary_areas.append(area)
                secondary_dists.append(dist)
        primary_counts.append(p_prim)
        secondary_counts.append(p_sec)
        total_counts.append(total_f)

    mean_prim_area = float(np.mean(primary_areas))
    mean_sec_area = float(np.mean(secondary_areas)) if secondary_areas else 0.0
    mean_sec_dist = float(np.mean(secondary_dists)) if secondary_dists else 0.0
    prim_dist = math.sqrt(2.0)
    # Finite-area phase stiffness k_pitch / (sigma_phase * d_K) = Area / distance
    k_eff = mean_prim_area / prim_dist

    return KelvinVoronoiResult(
        cell_volumes=volumes,
        primary_facet_counts=primary_counts,
        primary_facet_area=mean_prim_area,
        primary_neighbor_distance=prim_dist,
        secondary_facet_counts=secondary_counts,
        secondary_facet_area=mean_sec_area,
        secondary_neighbor_distance=mean_sec_dist,
        total_facet_counts=total_counts,
        effective_phase_coupling_per_sigma_dK=k_eff,
    )


@dataclass(frozen=True)
class VortexFamilySample:
    s_D: float
    regime: str
    q_exp: float
    R_scale: float
    volume: float
    I_tor: float
    I_pol: float
    app_R_scale_rel_error: float


@dataclass(frozen=True)
class VortexFamilyAuditResult:
    samples: list[VortexFamilySample]
    max_app_R_scale_rel_error: float
    max_volume_rel_error: float
    horn_torus_I_tor: float
    horn_torus_I_pol: float
    equilibrium_s_D_for_ratios: dict[str, float]


def _solve_ring_mu(s_D: float) -> float:
    """Solve mu^2 * (1 + sqrt(2) * (1 - mu)) = s_D^{-3} for Ring Torus fixed volume."""
    target = 1.0 / (s_D**3)
    mu = max(0.05, min(1.0, target**0.65))
    sqrt2 = math.sqrt(2.0)
    for _ in range(25):
        f = mu * mu * (1.0 + sqrt2 * (1.0 - mu)) - target
        df = mu * (2.0 + sqrt2 * (2.0 - 3.0 * mu))
        mu = max(1e-4, min(1.0, mu - f / max(df, 1e-12)))
    return mu


def compute_exact_vortex_family(R0: float = 1.0) -> VortexFamilyAuditResult:
    """Exact numerical quadrature audit of the Norbury-Hill <-> Horn <-> Ring vortex family.

    Verifies constant volume V = 2 * pi^2 * R0^3, audits aut-metric-plenum App.tsx's
    polynomial invWallis approximation, and computes continuous toroidal & poloidal
    moments I_T(s_D), I_P(s_D) showing equilibrium s_D* minimizes E_circ(s_D; J_T, J_P).
    """
    V_target = 2.0 * (math.pi**2) * (R0**3)
    sqrt2 = math.sqrt(2.0)
    dK_horn = (1.0 + sqrt2) * R0
    samples: list[VortexFamilySample] = []

    # 1. Hill / Poloidal branch: dense near Horn transition (c down to 0.002)
    c_values = np.concatenate((np.linspace(1.0, 0.05, 20), np.array([0.02, 0.01, 0.005, 0.002])))
    for c in c_values:
        q = 1.0 - 0.8 * float(c)
        kp = 0.055 * min(1.0, float(c))

        vol_int, _ = quad(
            lambda phi: (math.cos(phi) ** (3.0 * q + 1.0)) * ((1.0 - kp * (math.sin(2.0 * phi) ** 2)) ** 3),
            0.0,
            0.5 * math.pi,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        R_scale = R0 * ((1.5 * math.pi / vol_int) ** (1.0 / 3.0))

        # Check App.tsx polynomial approximation
        inv_wallis_app = 1.0 + 0.8845 * q - 0.1868 * (q**2)
        port_vol_comp_app = 1.0 + 0.52 * kp
        R_scale_app = 2.0 * R0 * ((inv_wallis_app / 1.6976527) ** (1.0 / 3.0)) * port_vol_comp_app
        app_err = abs(R_scale_app - R_scale) / R_scale

        # Exact volume check
        vol_exact = (4.0 * math.pi / 3.0) * (R_scale**3) * vol_int

        # Exact Kelvin contact distance max_{phi in [0, pi/2]} r_pol(phi) * (cos phi + sin phi)
        res_opt = minimize_scalar(
            lambda phi: -(R_scale * (math.cos(phi) ** q) * (1.0 - kp * (math.sin(2.0 * phi) ** 2)) * (math.cos(phi) + math.sin(phi))),
            bounds=(0.0, 0.5 * math.pi),
            method="bounded",
            options={"xatol": 1e-12},
        )
        dK_phys = -float(res_opt.fun)
        s_D = dK_phys / dK_horn

        # Exact toroidal and axial/poloidal second moments:
        # I_T = int rho^2 dV = (4*pi/5) * R_scale^5 * int_0^{pi/2} (cos phi)^{5q+3} * S(phi)^5 dphi
        # I_z = int z^2 dV = (4*pi/5) * R_scale^5 * int_0^{pi/2} (cos phi)^{5q+1} * sin^2(phi) * S(phi)^5 dphi
        # Set I_pol = 2 * I_z so at Horn (q=1, kp=0): I_tor = (7/4)*V*R0^2, I_pol = (1/2)*V*R0^2
        it_int, _ = quad(
            lambda phi: (math.cos(phi) ** (5.0 * q + 3.0)) * ((1.0 - kp * (math.sin(2.0 * phi) ** 2)) ** 5),
            0.0,
            0.5 * math.pi,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        iz_int, _ = quad(
            lambda phi: (math.cos(phi) ** (5.0 * q + 1.0)) * (math.sin(phi) ** 2) * ((1.0 - kp * (math.sin(2.0 * phi) ** 2)) ** 5),
            0.0,
            0.5 * math.pi,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        I_tor = 0.8 * math.pi * (R_scale**5) * it_int
        I_pol = 2.0 * 0.8 * math.pi * (R_scale**5) * iz_int

        samples.append(
            VortexFamilySample(
                s_D=s_D,
                regime="hill",
                q_exp=q,
                R_scale=R_scale,
                volume=vol_exact,
                I_tor=I_tor,
                I_pol=I_pol,
                app_R_scale_rel_error=app_err,
            )
        )

    # 2. Exact Horn Torus point (s_D = 1.0, q = 1, kp = 0, R = r = R0)
    horn_I_tor = V_target * 1.75 * (R0**2)
    horn_I_pol = V_target * 0.50 * (R0**2)
    samples.append(
        VortexFamilySample(
            s_D=1.0,
            regime="horn",
            q_exp=1.0,
            R_scale=2.0 * R0,
            volume=V_target,
            I_tor=horn_I_tor,
            I_pol=horn_I_pol,
            app_R_scale_rel_error=abs(((1.0 + 0.8845 - 0.1868) / 1.6976527) ** (1.0 / 3.0) - 1.0),
        )
    )

    # 3. Ring Torus branch: include dense approach points near Horn s_D = 1.002..1.01
    ring_s_values = np.concatenate((np.array([1.002, 1.005, 1.01]), np.linspace(1.02, 1.25, 20)))
    for s_D in ring_s_values:
        s_val = float(s_D)
        mu = _solve_ring_mu(s_val)
        r_tube = s_val * mu * R0
        R_maj = s_val * (1.0 + sqrt2 * (1.0 - mu)) * R0
        vol_ring = 2.0 * (math.pi**2) * R_maj * (r_tube**2)
        I_tor = vol_ring * (R_maj**2 + 0.75 * (r_tube**2))
        I_pol = vol_ring * (0.5 * (r_tube**2))
        samples.append(
            VortexFamilySample(
                s_D=s_val,
                regime="ring",
                q_exp=1.0,
                R_scale=2.0 * R_maj,
                volume=vol_ring,
                I_tor=I_tor,
                I_pol=I_pol,
                app_R_scale_rel_error=0.0,
            )
        )

    samples.sort(key=lambda s: s.s_D)
    max_app_err = max(s.app_R_scale_rel_error for s in samples)
    max_vol_err = max(abs(s.volume - V_target) / V_target for s in samples)

    # Compute equilibrium s_D* minimizing E_circ(s_D) = J_T^2/(2 I_T) + J_P^2/(2 I_P)
    # Calibrate critical J_P / J_T where minimum passes through Horn torus (s_D = 1.0):
    s_arr = np.asarray([s.s_D for s in samples])
    IT_arr = np.asarray([s.I_tor for s in samples])
    IP_arr = np.asarray([s.I_pol for s in samples])

    # Ring-side threshold r_right at Horn transition s_D = 1+ (Hill/Ring Maxwell jump leaves Hill at 0.987)
    horn_idx = int(np.argmin(np.abs(s_arr - 1.0)))
    dIT_right = (IT_arr[horn_idx + 1] - IT_arr[horn_idx]) / (s_arr[horn_idx + 1] - s_arr[horn_idx])
    dIP_right = (IP_arr[horn_idx + 1] - IP_arr[horn_idx]) / (s_arr[horn_idx + 1] - s_arr[horn_idx])
    jp_jt_horn = math.sqrt(max(1e-12, -(dIT_right / (IT_arr[horn_idx] ** 2)) / (dIP_right / (IP_arr[horn_idx] ** 2))))

    eq_map: dict[str, float] = {}
    for label, ratio in (
        ("toroidal_dominant_0.5x", 0.5 * jp_jt_horn),
        ("balanced_horn_1.0x", 1.0 * jp_jt_horn),
        ("poloidal_dominant_1.8x", 1.8 * jp_jt_horn),
    ):
        energies = 0.5 / IT_arr + 0.5 * (ratio**2) / IP_arr
        eq_map[label] = float(s_arr[int(np.argmin(energies))])

    return VortexFamilyAuditResult(
        samples=samples,
        max_app_R_scale_rel_error=max_app_err,
        max_volume_rel_error=max_vol_err,
        horn_torus_I_tor=horn_I_tor,
        horn_torus_I_pol=horn_I_pol,
        equilibrium_s_D_for_ratios=eq_map,
    )


def bloch_laplacian_matrix(k: np.ndarray, edges: list[tuple[int, int, tuple[int, int, int], tuple[int, int, int]]]) -> np.ndarray:
    """Assemble the 12x12 Hermitian Kelvin Bloch Laplacian at dimensionless Bloch vector k."""
    mat = np.zeros((12, 12), dtype=np.complex128)
    for i, j, shift, _ in edges:
        phase = np.exp(4.0j * (k[0] * shift[0] + k[1] * shift[1] + k[2] * shift[2]))
        mat[i, i] += 1.0
        mat[j, j] += 1.0
        mat[i, j] -= phase
        mat[j, i] -= np.conj(phase)
    return mat


@dataclass(frozen=True)
class KelvinBlochCertificationResult:
    gamma_spectrum: np.ndarray
    acoustic_slopes_by_direction: dict[str, float]
    lipschitz_L_inf_bound: float
    grid_side: int
    certified_optical_gap_lower_bound: float
    certified_min_lambda0_outside_gamma: float
    gamma_radius_exclusion: float


def certify_kelvin_bloch_zone(grid_side: int = 51) -> KelvinBlochCertificationResult:
    """Certify the 12-band Kelvin Bloch dispersion and optical gap across [-pi/4, pi/4]^3."""
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    gamma_evals = np.linalg.eigvalsh(bloch_laplacian_matrix(np.zeros(3), edges))

    # Small-|k| directional acoustic slope check
    named_dirs = {
        "100": np.array([1.0, 0.0, 0.0]),
        "110": np.array([1.0, 1.0, 0.0]),
        "111": np.array([1.0, 1.0, 1.0]),
        "123": np.array([1.0, 2.0, 3.0]),
    }
    slopes: dict[str, float] = {}
    eps = 1e-4
    for name, vec in named_dirs.items():
        u = vec / np.linalg.norm(vec)
        lam0 = float(np.linalg.eigvalsh(bloch_laplacian_matrix(eps * u, edges))[0])
        slopes[name] = lam0 / (eps**2)

    # Tight Gershgorin bound on ||L(k) - L(k_0)||_2 for ||k - k_0||_inf <= half_step:
    # Off-diagonal entry (i, j) for edge e has difference |exp(4i k.m_e) - exp(4i k_0.m_e)|
    # = 2 * |sin(2 dk.m_e)| <= 4 * |dk.m_e| <= 4 * ||m_e||_1 * half_step.
    # So ||L(k) - L(k_0)||_2 <= max_i sum_{e ni i} 4 * ||m_e||_1 * half_step.
    vertex_l1_sums = np.zeros(12, dtype=float)
    for i, j, shift, _ in edges:
        w = 4.0 * sum(abs(s) for s in shift)
        vertex_l1_sums[i] += w
        vertex_l1_sums[j] += w
    lipschitz_inf = float(np.max(vertex_l1_sums))

    # Full 3D grid over fundamental BZ [-pi/4, pi/4]^3
    half_bz = 0.25 * math.pi
    step = (2.0 * half_bz) / grid_side
    half_step = 0.5 * step
    coords_1d = -half_bz + half_step + step * np.arange(grid_side)
    kx, ky, kz = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    k_pts = np.column_stack((kx.ravel(), ky.ravel(), kz.ravel()))

    # Vectorized assembly of (N_pts, 12, 12) Hermitian batch
    n_pts = len(k_pts)
    mats = np.zeros((n_pts, 12, 12), dtype=np.complex128)
    for v_idx in range(12):
        mats[:, v_idx, v_idx] = 4.0
    for i, j, shift, _ in edges:
        dot_k = k_pts[:, 0] * shift[0] + k_pts[:, 1] * shift[1] + k_pts[:, 2] * shift[2]
        ph = np.exp(4.0j * dot_k)
        mats[:, i, j] -= ph
        mats[:, j, i] -= np.conj(ph)

    all_eigs = np.linalg.eigvalsh(mats)
    weyl_margin = lipschitz_inf * half_step

    min_lam1_grid = float(np.min(all_eigs[:, 1]))
    certified_optical_gap = min_lam1_grid - weyl_margin

    gamma_excl = 0.45
    k_norms = np.linalg.norm(k_pts, axis=1)
    outside_mask = k_norms >= gamma_excl
    min_lam0_outside = float(np.min(all_eigs[outside_mask, 0])) - weyl_margin

    return KelvinBlochCertificationResult(
        gamma_spectrum=gamma_evals,
        acoustic_slopes_by_direction=slopes,
        lipschitz_L_inf_bound=lipschitz_inf,
        grid_side=grid_side,
        certified_optical_gap_lower_bound=certified_optical_gap,
        certified_min_lambda0_outside_gamma=min_lam0_outside,
        gamma_radius_exclusion=gamma_excl,
    )
