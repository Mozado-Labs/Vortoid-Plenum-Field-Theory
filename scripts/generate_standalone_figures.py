"""Generate self-contained figures for Vortoid Plenum Field Theory (VPFT)."""

from __future__ import annotations

import argparse
from itertools import permutations, product
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.integrate import quad
from scipy.spatial import ConvexHull, Voronoi

ROOT_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT_DIR.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pft5.coframe_spin2_gate import (
    prove_local_lorentz_coframe_uniqueness,
    solve_weyl_cured_scalar_bvp,
)
from pft5.cosmological_frw_closure import (
    evaluate_frw_expansion_against_cosmic_chronometers_and_bao,
    prove_frw_tegr_friedmann_and_vacuum_neutrality,
)
from pft5.electromagnetic_tp_polarity import (
    analyze_hydrodynamic_tp_rectification,
    simulate_3d_charged_and_neutral_spinar_grouping,
)
from pft5.frame_dragging_and_gw_gate import (
    prove_binary_quadrupole_gw_radiation,
    prove_tegr_lense_thirring_and_preferred_frame_gate,
)
from pft5.gauged_defect_lattice import (
    compute_gauged_q2_rotated_channel,
    compute_periodic_neutral_dipole,
    solve_3d_unfrustrated_q1_relaxation,
)
from pft5.gravity_ppn_gate import solve_nonlinear_radial_ppn_bvp
from pft5.hyperbolicity_and_homogenization import (
    prove_fluid_acoustic_hyperbolicity,
    prove_voronoi_hodge_star_homogenization,
)
from pft5.lattice_selection import (
    compare_candidate_3d_vortex_lattices,
    prove_bevel_port_noslip_and_chirality,
)
from pft5.maxwell_and_spin_half_gate import (
    prove_3plus1_maxwell_lightcone_and_lorentz_force,
    prove_finkelstein_rubinstein_spin_half_and_dipole,
)
from pft5.observational_bounds_and_uv import (
    analyze_brillouin_uv_dispersion_and_liv_bounds,
    analyze_strong_field_nonsingular_core_and_form_factor,
)
from pft5.semiclassical_quantum_bridge import (
    prove_de_broglie_and_klein_gordon_soliton_kinematics,
    prove_su2_collective_coordinate_spin_quantization,
)
from pft5.spinar_cell import (
    PERIOD,
    _solve_ring_mu,
    bloch_laplacian_matrix,
    certify_kelvin_bloch_zone,
    compute_exact_vortex_family,
    compute_kelvin_voronoi_foam,
    kelvin_center_edges,
    kelvin_center_vertices,
)
from pft5.spinar_time_dilation import (
    analyze_neighbor_variance_and_impedance_braking,
    prove_microscopic_spinar_transfer_and_clock_law,
)
from pft5.topological_defect import (
    E_STAR,
    compute_q2_channel_interaction,
    diagnose_periodic_frustration,
    solve_unfrustrated_q1_defect,
)
from pft5.unified_coupled_action import solve_self_consistent_gravitating_soliton_bvp
from pft5.variational_plenum_sim import run_variational_kelvin_field


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#334155",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "font.size": 11.2,
            "axes.labelsize": 11.2,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "axes.titlesize": 11.6,
            "axes.titleweight": "bold",
            "legend.fontsize": 9.4,
            "legend.framealpha": 0.93,
        }
    )


def _add_box(ax, x: float, y: float, w: float, h: float, text: str, facecolor: str,
             edgecolor: str = "#1e293b", lw: float = 1.1, ls: str = "-", fontsize: float = 8.4) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(patch)
    ax.text(x + 0.5 * w, y + 0.5 * h, text, ha="center", va="center", fontsize=fontsize, linespacing=1.28)


def _add_arrow(ax, start: tuple[float, float], end: tuple[float, float], color: str = "#334155", lw: float = 1.3) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=lw,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


def _draw_torus_surface(ax, center: np.ndarray, axis: tuple[float, float, float],
                        major_r: float, minor_r: float, color: str, alpha: float = 0.52) -> None:
    u = np.linspace(0.0, 2.0 * math.pi, 64)
    v = np.linspace(0.0, 2.0 * math.pi, 28)
    uu, vv = np.meshgrid(u, v)
    ax_vec = np.asarray(axis, dtype=float)
    ax_vec /= np.linalg.norm(ax_vec)
    ref = np.array([0.0, 0.0, 1.0]) if abs(ax_vec[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ax_vec, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax_vec, e1)
    radial = np.cos(uu)[..., None] * e1 + np.sin(uu)[..., None] * e2
    pts = (
        np.asarray(center, dtype=float)
        + (major_r + minor_r * np.cos(vv))[..., None] * radial
        + (minor_r * np.sin(vv))[..., None] * ax_vec
    )
    ax.plot_surface(pts[..., 0], pts[..., 1], pts[..., 2], color=color, alpha=alpha, linewidth=0, shade=True)


def _meridional_hill_curve(c: float, r0: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact constant-volume Hill/Horn meridional cross-section (right and left lobes)."""
    q = 1.0 - 0.8 * c
    kp = 0.055 * min(1.0, c)
    vol_int, _ = quad(
        lambda phi: (math.cos(phi) ** (3.0 * q + 1.0)) * ((1.0 - kp * (math.sin(2.0 * phi) ** 2)) ** 3),
        0.0,
        0.5 * math.pi,
        epsabs=1e-11,
        epsrel=1e-11,
    )
    r_scale = r0 * ((1.5 * math.pi / vol_int) ** (1.0 / 3.0))
    phi_grid = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 240)
    rad = r_scale * (np.cos(np.abs(phi_grid)) ** q) * (1.0 - kp * (np.sin(2.0 * phi_grid) ** 2))
    rho = rad * np.cos(phi_grid)
    z = rad * np.sin(phi_grid)
    return rho, z


def make_vpft_fig01(out_dir: Path) -> Path:
    """Conceptual overview: 3-layer stack, constant-volume Vortoid shapes, and 2-channel EM/gravity."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), constrained_layout=True)

    # Panel A: Three-Layer Stack
    ax = axes[0]
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")
    ax.set_title("A. Conceptual Hierarchy of Vortoid Plenum Field Theory", pad=8)

    _add_box(
        ax, 0.5, 7.55, 9.0, 1.95,
        "1. Continuous Incompressible Fluid Plenum\n"
        "Volume-preserving flow (zero vacuum stress & wind-up)\n"
        "Kalb\u2013Ramond\u2013Hopf vorticity & 4-form vacuum neutrality",
        "#e0f2fe", "#0369a1", fontsize=9.4,
    )
    _add_arrow(ax, (5.0, 7.55), (5.0, 6.50))
    _add_box(
        ax, 0.5, 4.40, 9.0, 2.10,
        "2. Space-Filling 4-Facet Disphenoid Foam\n"
        r"12 orthogonal Vortoids per periodic Voronoi cell" "\n"
        "Zero-slip bevel coupling & exact wave homogenization",
        "#dcfce7", "#15803d", fontsize=9.4,
    )
    _add_arrow(ax, (2.2, 4.40), (1.70, 3.25))
    _add_arrow(ax, (5.0, 4.40), (5.0, 3.25))
    _add_arrow(ax, (7.8, 4.40), (8.30, 3.25))

    _add_box(
        ax, 0.20, 0.45, 3.00, 2.80,
        "Baryons & $B=0$ Fermions\n"
        "Skyrme\u2013BPS baryons\n"
        r"($B = Q \in \mathbb{Z}$)" "\n"
        r"Vector-like $\mathcal{D}_{\mathrm{DK}}$ doublet" "\n"
        r"($B=0,\; Q_{\mathrm{em}}=q_{\mathrm{em}}I_2$)",
        "#fef3c7", "#b45309", fontsize=8.9,
    )
    _add_box(
        ax, 3.50, 0.45, 3.00, 2.80,
        "Electromagnetism\n"
        r"50/50 chiral $V_+\oplus V_-$" "\n"
        r"CW / Hopf $U(1)_{\mathrm{em}}$" "\n"
        r"$\chi=0$ $\mathcal{T}_{\mathrm{Vor}}$ DEC" "\n"
        r"$c_{\mathrm{EM}} \equiv c_{\mathrm{op}}$",
        "#fce7f3", "#be185d", fontsize=9.2,
    )
    _add_box(
        ax, 6.80, 0.45, 3.00, 2.80,
        "Gravity & Time\n"
        "Poloidal Hill morphing\n"
        r"Clock $d\tau/dt = e^{-\varphi}$" "\n"
        "Harmonic link braking\n"
        "Spin-2 TEGR coframe",
        "#ede9fe", "#6d28d9", fontsize=9.2,
    )

    # Panel B: Constant-Volume Vortoid Cross Sections (equal volume V = 2 pi^2 R0^3)
    ax = axes[1]
    ax.set_xlim(-2.85, 5.35)
    ax.set_ylim(-3.65, 3.65)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(r"B. Equal-Volume Vortoid Regimes ($V = 2\pi^2 R_0^3$ Meridional Slices)", pad=8)

    scale = 0.68
    # Top: Ring Vortoid (s_D = 1.24)
    y_top = 2.25
    mu_r = _solve_ring_mu(1.24)
    r_r = 1.24 * mu_r * scale
    R_r = 1.24 * (1.0 + math.sqrt(2.0) * (1.0 - mu_r)) * scale
    th = np.linspace(0.0, 2.0 * math.pi, 180)
    for sign in (-1.0, 1.0):
        ax.fill(sign * R_r + r_r * np.cos(th), y_top + r_r * np.sin(th), color="#bfdbfe", edgecolor="#1d4ed8", lw=1.8)
    ax.plot([0.0, 0.0], [y_top - 0.85, y_top + 0.85], ":", color="#64748b", lw=1.0)
    ax.annotate("", xy=(R_r, y_top), xytext=(0.0, y_top), arrowprops={"arrowstyle": "<->", "color": "#0f172a", "lw": 1.1})
    ax.text(0.5 * R_r, y_top + 0.16, "$R$", ha="center", fontsize=9.8, fontweight="bold")
    ax.annotate("", xy=(R_r + r_r, y_top), xytext=(R_r, y_top), arrowprops={"arrowstyle": "<->", "color": "#dc2626", "lw": 1.1})
    ax.text(R_r + 0.45 * r_r, y_top - 0.38, "$r$", ha="center", fontsize=9.8, color="#dc2626", fontweight="bold")
    ax.text(2.10, y_top + 0.25, "Ring Vortoid ($R > r$)", fontsize=10.0, fontweight="bold", color="#1e3a8a")
    ax.text(2.10, y_top - 0.30, "Open center ($s_D > 1$)\nVacuum baseline", fontsize=9.2, color="#334155")

    # Middle: Horn Vortoid (R = r = R0)
    y_mid = 0.0
    r_h = scale
    for sign in (-1.0, 1.0):
        ax.fill(sign * r_h + r_h * np.cos(th), y_mid + r_h * np.sin(th), color="#bbf7d0", edgecolor="#15803d", lw=1.8)
    ax.plot([0.0, 0.0], [y_mid - 0.85, y_mid + 0.85], ":", color="#64748b", lw=1.0)
    ax.scatter([0.0], [y_mid], color="#0f172a", s=26, zorder=5)
    ax.text(2.10, y_mid + 0.25, "Horn Vortoid ($R = r$)", fontsize=10.0, fontweight="bold", color="#14532d")
    ax.text(2.10, y_mid - 0.30, "Pinched center ($s_D = 1$)\n$E_T:E_P = 58.3\\%:41.7\\%$", fontsize=9.2, color="#334155")

    # Bottom: Poloidal Hill Vortoid (c = 0.90 -> q = 0.28)
    y_bot = -2.25
    rho_h, z_h = _meridional_hill_curve(c=0.90, r0=1.0)
    rho_h *= scale
    z_h *= scale
    ax.fill(rho_h, y_bot + z_h, color="#fecaca", edgecolor="#b91c1c", lw=1.8)
    ax.fill(-rho_h, y_bot + z_h, color="#fecaca", edgecolor="#b91c1c", lw=1.8)
    ax.plot([0.0, 0.0], [y_bot - 1.15, y_bot + 1.15], ":", color="#64748b", lw=1.0)
    ax.text(2.10, y_bot + 0.28, "Poloidal Hill ($q < 1$)", fontsize=10.0, fontweight="bold", color="#7f1d1d")
    ax.text(2.10, y_bot - 0.32, "Swollen core ($s_D < 1$)\nMatter & gravity state", fontsize=9.2, color="#334155")

    # Panel C: Charge-Odd vs Charge-Even Coexistence
    ax = axes[2]
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")
    ax.set_title("C. Charge Polarity Cancellation vs. Constructive Gravity", pad=8)

    _add_box(
        ax, 0.35, 5.15, 9.3, 4.30,
        "", "#fff1f2", "#be123c", fontsize=9.2,
    )
    ax.text(5.0, 8.95, r"Channel 1: Chiral $V_+\oplus V_-$ & Callan" "\u2013" r"Witten / Hopf $U(1)_{\mathrm{em}}$", ha="center", va="center",
            fontsize=9.1, fontweight="bold", color="#9f1239")
    _add_box(ax, 0.60, 6.50, 2.65, 1.95, "$+1$ State\nChiral $V_+$, $n_{\\mathrm{em}}=+1$\n$E(+1) \\equiv E(-1)$", "#fee2e2", "#dc2626", fontsize=8.8)
    _add_box(ax, 3.68, 6.50, 2.65, 1.95, "$-1$ State\nChiral $V_-$, $n_{\\mathrm{em}}=-1$\n$E(-1) \\equiv E(+1)$", "#dbeafe", "#1d4ed8", fontsize=8.8)
    _add_box(ax, 6.75, 6.50, 2.65, 1.95, "Neutral Composite\n$\\sum n_{\\mathrm{em}} = 0$\nExact 50/50 balance", "#dcfce7", "#15803d", fontsize=8.7)
    _add_arrow(ax, (3.25, 7.47), (3.68, 7.47), "#475569", 1.1)
    _add_arrow(ax, (6.33, 7.47), (6.75, 7.47), "#15803d", 1.2)
    ax.text(5.0, 5.75, r"All-orders CPT equality; $(2,2,2)$ Stokes equipartition on $V_\pm$",
            ha="center", va="center", fontsize=8.9, color="#334155")

    _add_box(
        ax, 0.35, 0.45, 9.3, 4.20,
        "", "#eef2ff", "#3730a3", fontsize=9.2,
    )
    ax.text(5.0, 4.15, "Channel 2: Charge-Even Metric Morphing (Gravity)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="#312e81")
    ax.text(
        5.0, 2.25,
        r"1. Positive mass/field energy ($Q_G^2 \propto Q^2$) acts equally on $\pm 1$" "\n"
        r"2. Asymmetric stiffness ($I_{\mathrm{tor}}/I_{\mathrm{pol}}=3.5$) rectifies pairs to Hill" "\n"
        r"3. Swollen $r_{\mathrm{prop}}$ slows waves ($e^{-\alpha}\sqrt{R/r}=e^{-2\varphi}$) & clocks ($\sqrt{R/r}=e^{-\varphi}$)" "\n"
        r"4. Neighbor mismatch braking: $k_{ij}/\bar{k} = 1 - \delta^2 - \frac{1}{3}\theta_{ij}^2$",
        ha="center", va="center", fontsize=9.0, linespacing=1.40, color="#1e293b",
    )

    fig.suptitle("Vortoid Plenum Field Theory: Physical Picture, Regime Morphology & Charge\u2013Gravity Coexistence", fontsize=13.0, fontweight="bold")
    out_path = out_dir / "vpft_fig01_conceptual_overview.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig02(out_dir: Path) -> Path:
    """Lattice geometry: 24-vertex cell vs BCC, exact 4-facet Voronoi disphenoid & orthogonal torus port."""
    verts_24 = sorted(
        {
            tuple(signs[k] * perm[k] for k in range(3))
            for perm in set(permutations((0, 1, 2)))
            for signs in product((-1, 1), repeat=3)
        }
    )
    edges_24 = [
        (a, b)
        for i, a in enumerate(verts_24)
        for b in verts_24[i + 1 :]
        if sum((b[k] - a[k]) ** 2 for k in range(3)) == 2
    ]

    fig = plt.figure(figsize=(16.0, 5.6), constrained_layout=True)

    # Panel A: 24-vertex Euclidean polyhedron vs distinct central BCC vertex
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    for a, b in edges_24:
        ax1.plot(*zip(a, b), color="0.52", lw=0.85, alpha=0.82)
    axis_cols = ("#2563eb", "#d97706", "#16a34a")
    for idx, col in enumerate(axis_cols):
        sel = np.asarray([v for v in verts_24 if abs(v[idx]) == 1], dtype=float)
        ax1.scatter(sel[:, 0], sel[:, 1], sel[:, 2], s=38, color=col, edgecolor="black", lw=0.55, depthshade=False)
    ax1.scatter([0.0], [0.0], [0.0], s=65, color="#0f172a", marker="D", depthshade=False)
    ax1.set_xticks((-2, -1, 0, 1, 2))
    ax1.set_yticks((-2, -1, 0, 1, 2))
    ax1.set_zticks((-2, -1, 0, 1, 2))
    ax1.tick_params(labelsize=7, pad=0)
    ax1.set_xlabel(r"$x_1/h$", fontsize=8.5, labelpad=2)
    ax1.set_ylabel(r"$x_2/h$", fontsize=8.5, labelpad=2)
    ax1.set_zlabel(r"$x_3/h$", fontsize=8.5, labelpad=2)
    ax1.set_box_aspect((1, 1, 1))
    ax1.view_init(elev=22, azim=34)
    ax1.set_title("A. Isolated 24-Vertex Cell & Central BCC Point\n(Mod-4 Quotient Pairs Opposite Sites into 12 Centers)", fontsize=9.8)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="black", ms=5.5, label=rf"Owner axis $\hat{{e}}_{i+1}$")
        for i, c in enumerate(axis_cols)
    ] + [Line2D([0], [0], marker="D", color="w", markerfacecolor="#0f172a", ms=5.5, label=r"Distinct BCC center $\mathcal{G}_B$")]
    ax1.legend(handles=handles, loc="upper center", ncol=2, fontsize=7.0, bbox_to_anchor=(0.5, -0.14))

    # Panel B: Exact 4-facet Voronoi disphenoid cell around (0,1,2)
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    basis = np.asarray(kelvin_center_vertices(), dtype=float)
    shifts = [np.asarray((sx, sy, sz), dtype=float) * PERIOD for sx, sy, sz in product((-1, 0, 1), repeat=3)]
    origin_idx = next(i for i, s in enumerate(shifts) if np.allclose(s, 0.0))
    cloud = np.vstack([basis + s for s in shifts])
    c_start = origin_idx * len(basis)
    target_local = 1  # (0, 1, 2) has index 1 in sorted vertices; verify programmatically:
    for idx_v, v in enumerate(basis):
        if tuple(int(round(c)) for c in v) == (0, 1, 2):
            target_local = idx_v
            break
    p_idx = c_start + target_local
    p_center = cloud[p_idx]
    vor = Voronoi(cloud)
    reg_verts = vor.vertices[vor.regions[vor.point_region[p_idx]]]
    hull = ConvexHull(reg_verts)
    faces = [reg_verts[simplex] for simplex in hull.simplices]
    poly = Poly3DCollection(faces, alpha=0.24, facecolor="#38bdf8", edgecolor="#0f172a", linewidth=1.35)
    ax2.add_collection3d(poly)
    ax2.scatter(reg_verts[:, 0], reg_verts[:, 1], reg_verts[:, 2], color="#0f172a", s=34, zorder=5)
    ax2.scatter([p_center[0]], [p_center[1]], [p_center[2]], color="#dc2626", s=55, zorder=6, label=r"Cell center $(0,1,2)$")
    _draw_torus_surface(ax2, p_center, (0.0, 1.0, 0.0), major_r=0.45, minor_r=0.22, color="#f59e0b", alpha=0.58)
    # 4 nearest neighbor directions
    for dv in ((0, 1, -1), (0, 1, 1), (1, -1, 0), (-1, -1, 0)):
        nb_pt = p_center + 0.55 * np.asarray(dv, dtype=float)
        ax2.plot(*zip(p_center, nb_pt), "--", color="#dc2626", lw=1.1)
    pad = 2.05
    ax2.set_xlim(p_center[0] - pad, p_center[0] + pad)
    ax2.set_ylim(p_center[1] - pad, p_center[1] + pad)
    ax2.set_zlim(p_center[2] - pad, p_center[2] + pad)
    ax2.set_box_aspect((1, 1, 1))
    ax2.view_init(elev=22, azim=38)
    ax2.set_axis_off()
    ax2.set_title("B. Exact 4-Facet Voronoi Disphenoid Cell\n($V_{\\mathrm{cell}} = \\frac{16}{3}d_K^3$, 4 Identical Interface Facets)", fontsize=9.8)

    # Panel C: Two adjacent orthogonal Vortoids meeting at shared 45-degree meridian port
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    r_min = 11.0 / 20.0
    R_maj = 1.0 + 9.0 * math.sqrt(2.0) / 20.0
    h_sp = R_maj + math.sqrt(2.0) * r_min
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([h_sp, h_sp, 0.0])
    _draw_torus_surface(ax3, c1, (1.0, 0.0, 0.0), R_maj, r_min, "#3b82f6", alpha=0.46)
    _draw_torus_surface(ax3, c2, (0.0, 1.0, 0.0), R_maj, r_min, "#f59e0b", alpha=0.46)
    ax3.plot(*zip(c1, c2), "--", color="#0f172a", lw=1.2)
    ax3.quiver(*c1, 1.05, 0.0, 0.0, color="#1d4ed8", lw=1.6, arrow_length_ratio=0.18)
    ax3.quiver(*c2, 0.0, 1.05, 0.0, color="#b45309", lw=1.6, arrow_length_ratio=0.18)
    port_pt = np.array([r_min / math.sqrt(2.0), R_maj + r_min / math.sqrt(2.0), 0.0])
    ax3.scatter(*port_pt, color="#dc2626", marker="*", s=130, edgecolor="black", lw=0.7, depthshade=False, zorder=10)
    label_pt = port_pt + np.array([-0.15, -0.55, 1.85])
    ax3.plot(*zip(port_pt, label_pt), color="#0f172a", lw=1.0)
    ax3.text(*label_pt, r"Shared $45^\circ$ Port $\mathcal{G}_P$", ha="center", fontsize=8.2,
             bbox={"facecolor": "white", "edgecolor": "#94a3b8", "pad": 2.4})
    ax3.text2D(0.5, 0.04, r"Spacing $h = R + \sqrt{2}r$; non-neighbor gap $\geq 2(\sqrt{2}-1)r$",
               transform=ax3.transAxes, ha="center", fontsize=8.0)
    ax3.set_zlim(-1.5, 2.2)
    ax3.set_box_aspect((1.15, 1.15, 0.80))
    ax3.view_init(elev=23, azim=-58)
    ax3.set_axis_off()
    ax3.set_title("C. Clash-Free Orthogonal Vortoid Pair\n($\\hat{A}(v)\\perp\\hat{A}(w)$ with Bevel-Gear Meridian Coupling)", fontsize=9.8)

    fig.suptitle("Three-Dimensional Lattice Geometry, 4-Facet Disphenoid Partition, and Clash-Free Port Tangency", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig02_lattice_geometry_and_disphenoid.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig03(out_dir: Path) -> Path:
    """Two Euclidean 3D perspectives of the periodic orthogonal Vortoid plenum."""
    img_str = mpimg.imread(WORKSPACE_ROOT / "PFT_4.35_ref" / "figures" / "plenum_lattice_straight.png")
    img_ang = mpimg.imread(WORKSPACE_ROOT / "PFT_4.35_ref" / "figures" / "plenum_lattice_angled.png")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.9), constrained_layout=True)
    for ax, img, ttl in (
        (axes[0], img_str, "A. Cubic [100] Axis Perspective\n(Aligned Orthogonal Channels Between Neighboring Vortoids)"),
        (axes[1], img_ang, "B. Body-Diagonal [111] Perspective\n(Periodic Space-Filling Orthogonal Toroidal Foam)"),
    ):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(ttl, fontsize=10.5, pad=8)

    fig.suptitle("Three-Dimensional Euclidean Realizations of the Periodic Orthogonal Vortoid Plenum", fontsize=12.4, fontweight="bold")
    out_path = out_dir / "vpft_fig03_3d_plenum_perspectives.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig04(out_dir: Path) -> Path:
    """Constant-volume Vortoid moments, circulation equilibrium selection, and 12-band BZ dispersion."""
    foam = compute_kelvin_voronoi_foam()
    vortex = compute_exact_vortex_family(R0=1.0)
    bloch = certify_kelvin_bloch_zone(grid_side=51)
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)

    s_arr = np.asarray([s.s_D for s in vortex.samples])
    it_arr = np.asarray([s.I_tor for s in vortex.samples])
    ip_arr = np.asarray([s.I_pol for s in vortex.samples])
    vol = vortex.samples[0].volume

    horn_idx = int(np.argmin(np.abs(s_arr - 1.0)))
    dIT_ds = (it_arr[horn_idx + 1] - it_arr[horn_idx]) / (s_arr[horn_idx + 1] - s_arr[horn_idx])
    dIP_ds = (ip_arr[horn_idx + 1] - ip_arr[horn_idx]) / (s_arr[horn_idx + 1] - s_arr[horn_idx])
    jp_jt_horn = math.sqrt(-(dIT_ds / (it_arr[horn_idx] ** 2)) / (dIP_ds / (ip_arr[horn_idx] ** 2)))

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), constrained_layout=True)

    ax = axes[0]
    ax.plot(s_arr, it_arr / vol, color="#1d4ed8", lw=2.3, label=r"$I_{\mathrm{tor}} / V$")
    ax.plot(s_arr, ip_arr / vol, color="#dc2626", lw=2.3, label=r"$I_{\mathrm{pol}} / V$")
    ax.axvline(1.0, color="#0f172a", ls="--", lw=1.2, label="Horn Torus ($s_D = 1$)")
    ax.scatter([1.0, 1.0], [1.75, 0.50], color=["#1d4ed8", "#dc2626"], zorder=5, s=45)
    ax.annotate(
        "Poloidal Hill\n($q < 1$)",
        xy=(0.961, 1.38),
        xytext=(1.032, 2.75),
        fontsize=8.3,
        color="#475569",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.1},
    )
    ax.annotate("Ring Vortoid\n($R > r$)", xy=(1.17, 1.1), fontsize=8.3, color="#475569", ha="center")
    ax.set_xlabel(r"Normalized Vortoid Aspect Scale $s_D = d_K / d_{K,\mathrm{horn}}$")
    ax.set_ylabel(r"Normalized Moment of Inertia ($R_0^2$ units)")
    ax.set_title(
        f"A. Constant-Volume Vortex Moments\n"
        f"(Disphenoid Primary Facet Area $= {foam.primary_facet_area:.3f}\\,d_K^2$)"
    )
    ax.legend(loc="center right")

    ax = axes[1]
    for label, mult, col in (
        (r"Toroidal-dom. ($0.5\,J_P^*$)", 0.5, "#0284c7"),
        (r"Horn-balanced ($1.0\,J_P^*$)", 1.0, "#15803d"),
        (r"Poloidal-dom. ($1.8\,J_P^*$)", 1.8, "#b91c1c"),
    ):
        r_ratio = mult * jp_jt_horn
        e_curve = (0.5 / it_arr + 0.5 * (r_ratio**2) / ip_arr) * vol
        e_min_idx = int(np.argmin(e_curve))
        ax.plot(s_arr, e_curve, lw=2.2, color=col, label=label)
        ax.scatter([s_arr[e_min_idx]], [e_curve[e_min_idx]], color=col, edgecolor="black", s=55, zorder=6)
    ax.axvline(1.0, color="#0f172a", ls=":", lw=1.1)
    ax.set_xlabel(r"Normalized Aspect Scale $s_D$")
    ax.set_ylabel(r"Dimensionless Circulation Energy $E_{\mathrm{circ}} V / J_T^2$")
    ax.set_title("B. Hydrodynamic Vortoid Equilibrium Selection")
    ax.legend(loc="upper center")

    ax = axes[2]
    hbz = 0.25 * math.pi
    pts = [
        (r"$\Gamma$", np.array([0.0, 0.0, 0.0])),
        ("X", np.array([hbz, 0.0, 0.0])),
        ("M", np.array([hbz, hbz, 0.0])),
        ("R", np.array([hbz, hbz, hbz])),
        (r"$\Gamma$", np.array([0.0, 0.0, 0.0])),
    ]
    n_seg = 40
    k_list = []
    ticks = [0]
    tick_labels = [pts[0][0]]
    cum_len = 0.0
    for idx in range(len(pts) - 1):
        p0, p1 = pts[idx][1], pts[idx + 1][1]
        seg_len = float(np.linalg.norm(p1 - p0))
        for t in np.linspace(0.0, 1.0, n_seg, endpoint=(idx == len(pts) - 2)):
            k_list.append((p0 * (1.0 - t) + p1 * t, cum_len + t * seg_len))
        cum_len += seg_len
        ticks.append(cum_len)
        tick_labels.append(pts[idx + 1][0])

    s_path = np.asarray([x[1] for x in k_list])
    bands = np.asarray([np.linalg.eigvalsh(bloch_laplacian_matrix(x[0], edges)) for x in k_list])
    for b in range(12):
        col = "#dc2626" if b == 0 else "#475569"
        lw = 2.4 if b == 0 else 1.0
        alp = 1.0 if b == 0 else 0.72
        lbl = r"Acoustic $\lambda_0(\mathbf{k}) = \frac{4}{3}|\mathbf{k}|^2$" if b == 0 else (r"Optical bands $\lambda_{1..11}$" if b == 1 else None)
        ax.plot(s_path, bands[:, b], color=col, lw=lw, alpha=alp, label=lbl)
    ax.axhline(bloch.certified_optical_gap_lower_bound, color="#0284c7", ls="--", lw=1.2,
               label=f"Optical Gap LB $= {bloch.certified_optical_gap_lower_bound:.2f}$")
    for tk in ticks:
        ax.axvline(tk, color="#cbd5e1", lw=0.8)
    ax.set_xticks(ticks, tick_labels)
    ax.set_ylabel(r"Bloch Laplacian Eigenvalue $\lambda_m(\mathbf{k})$")
    ax.set_title("C. 12-Center Brillouin-Zone Dispersion\n($c_{\\mathrm{macro}}^2 = c_{\\mathrm{micro}}^2$, Zero Free Parameters)")
    ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Vortoid Continuum Mechanics: Equal-Volume Inertia Family & Exact Disphenoid Wave Bridge", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig04_vortoid_moments_and_bloch.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig05(out_dir: Path) -> Path:
    """Q=1 S^3 soliton profile, O(3)-covariant two-soliton interactions & periodic neutral dipole."""
    q1 = solve_unfrustrated_q1_defect(n_interior=120)
    q2_rot = compute_gauged_q2_rotated_channel(separations=(2.0, 3.0, 4.5, 6.0), box_half=8.0, grid_n=48)
    q2_ch = compute_q2_channel_interaction(separations=(1.8, 2.2, 2.8, 3.6, 4.5, 5.5), box_half=8.0, grid_n=64)
    dip = compute_periodic_neutral_dipole(box_half=5.5, grid_n=52, separation=4.4)

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), constrained_layout=True)

    # Panel A: Q=1 exact compactified profile + radial topological density inset
    ax = axes[0]
    th = q1.theta_nodes
    ax.plot(th / math.pi, q1.f_initial / math.pi, "--", color="#64748b", lw=1.9,
            label=r"Stretched trial ($f \neq 2\theta$)")
    ax.plot(th / math.pi, q1.f_bps_exact / math.pi, "-", color="#15803d", lw=2.3,
            label=r"Exact BPS $f_*(\theta)=2\theta$")
    ax.set_xlabel(r"Compactified Coordinate $\theta/\pi$ ($r = \ell_d \tan\theta$)")
    ax.set_ylabel(r"Chiral Profile Angle $f(\theta)/\pi$")
    ax.set_title("A. Exact $Q=1$ Topological Matter Core\n($\\ell_d \\geq 4d_K$ Dynamic Lock, $\\delta^2 E_{\\mathrm{3D}}|_{N_*} \\geq 0$)")
    ax.legend(loc="upper left", fontsize=8.9)

    ax_in = ax.inset_axes([0.51, 0.13, 0.45, 0.37])
    r_dens = np.linspace(0.0, 3.0, 200)
    b0 = 4.0 / ((math.pi**2) * ((1.0 + r_dens**2) ** 3))
    ax_in.plot(r_dens, b0, "-", color="#b91c1c", lw=1.9)
    ax_in.fill_between(r_dens, 0.0, b0, color="#fecaca", alpha=0.45)
    ax_in.set_title(r"Density $\mathcal{B}_0(r)$", fontsize=9.0)
    ax_in.set_xlabel(r"$r/\ell_d$", fontsize=8.6)
    ax_in.tick_params(labelsize=8.4)
    ax_in.grid(True, alpha=0.5)

    # Panel B: O(3)-covariant pair interaction + aligned vs rotated channels
    ax = axes[1]
    seps_rot = np.asarray(q2_rot.separations)
    ax.plot(seps_rot, q2_rot.ungauged_rotated_mismatch, "o--", color="#dc2626", lw=2.0,
            label=r"Fixed-frame $\pi$-rotated")
    ax.plot(seps_rot, q2_rot.gauged_rotated_pitch_energy, "s-", color="#059669", lw=2.3,
            label=r"$O(3)$-covariant $U_{\mathrm{cov}}(R)$")
    seps_c = np.asarray(q2_ch.separations)
    ax.plot(seps_c, np.asarray(q2_ch.aligned_bps_interaction) / E_STAR, "^-", color="#1d4ed8", lw=2.0,
            label=r"Aligned $(E_2-2E_*)/E_*$")
    ax.set_xlabel(r"Inter-Soliton Separation $R/\ell_d$")
    ax.set_ylabel(r"Normalized Two-Soliton Energy")
    ax.set_ylim(0.0, 62.0)
    ax.set_title("B. $O(3)$-Covariant Pitch Symmetry\n& Two-Soliton Interaction Channels")
    ax.legend(loc="upper right", fontsize=8.9)

    # Panel C: Periodic T^3 neutral Q=(+1)+(-1)=0 dipole
    ax = axes[2]
    vmax = float(np.max(np.abs(dip.charge_density_slice_x0)))
    im = ax.imshow(
        dip.charge_density_slice_x0.T,
        origin="lower",
        extent=[-dip.box_half, dip.box_half, -dip.box_half, dip.box_half],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        aspect="equal",
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label(r"Topological Charge Density $b_m$")
    ax.set_xlabel(r"$y / \ell_d$")
    ax.set_ylabel(r"$z / \ell_d$")
    ax.set_title(
        "C. Neutral Composite Pair ($Q_{+} = +1$, $Q_{-} = -1$)\n"
        "Periodic $\\mathbb{T}^3$ Cancellation ($Q_{\\mathrm{tot}} = 0$)"
    )

    fig.suptitle("Collective $S^3$ Matter Solitons: Single-Core Equilibrium, $O(3)$ Frame Covariance & Neutral Dipoles", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig05_topological_soliton_and_pairs.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig06(out_dir: Path) -> Path:
    """Microscopic Vortoid time dilation, harmonic neighbor-variance braking & 3D plenum field."""
    td = prove_microscopic_spinar_transfer_and_clock_law()
    nb = analyze_neighbor_variance_and_impedance_braking(amplitudes=(0.0, 0.25, 0.5, 0.75, 1.0, 1.2), n_cells_x=8)
    sim = run_variational_kelvin_field(
        lattice_side=9,
        spacing=0.9,
        defect_mode="single_q1",
        gravity_mode="isotropic_coframe",
        epsilon_grav=0.05,
        ell_d=1.2,
        s_D_vac=1.03,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), constrained_layout=True)

    # Panel A: Transfer speed & clock rate + fixed-V inset
    ax = axes[0]
    phi = td.varphi_grid
    ax.plot(phi, td.grav_transfer_speed, "-", color="#dc2626", lw=2.3,
            label=r"Transfer speed $c_{\mathrm{op}}/c_* = e^{-\alpha}\sqrt{R/r} = e^{-2\varphi}$")
    ax.plot(phi, 1.0 - 2.0 * phi, "--", color="#991b1b", lw=1.3, label=r"1PN tangent $1 - 2\varphi$")
    ax.plot(phi, td.grav_clock_rate, "-", color="#1d4ed8", lw=2.3,
            label=r"Clock rate $d\tau/dt = \sqrt{(R/R_0)/(r/r_0)} = e^{-\varphi}$")
    ax.plot(phi, 1.0 - phi, ":", color="#1e40af", lw=1.4, label=r"Clock 1PN $1 - \varphi$")
    ax.set_ylim(0.74, 1.04)
    ax.set_xlabel(r"Gravitational Potential $\varphi = -\alpha - \beta$")
    ax.set_ylabel(r"Normalized Rate / Speed Ratio")
    ax.set_title("A. Microscopic Vortoid Transfer & Clock Law\n($\\lambda_R^{\\mathrm{coord}}=-(5-2\\sqrt{2})\\varphi,\\; \\lambda_r^{\\mathrm{coord}}=-(3-2\\sqrt{2})\\varphi$)")
    ax.legend(loc="upper right", fontsize=7.4)

    ax_in = ax.inset_axes([0.07, 0.08, 0.44, 0.36])
    ax_in.plot(td.s_D_grid, td.iso_volume_transfer_speed, "-", color="#059669", lw=1.9)
    ax_in.axvline(1.0, color="#0f172a", ls="--", lw=1.0)
    ax_in.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax_in.set_title(r"Fixed-$V$ ($\alpha=0$)", fontsize=7.5)
    ax_in.set_xlabel(r"$s_D$", fontsize=7.2)
    ax_in.set_ylabel(r"$c_{\mathrm{op}}/c_*$", fontsize=7.2)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(True, alpha=0.5)

    # Panel B: 96-Vortoid supercell variance braking
    ax = axes[1]
    amps = np.asarray(nb.amplitudes)
    hr = np.asarray(nb.harmonic_speed_ratios)
    ar = np.asarray(nb.arithmetic_speed_ratios)
    ax.plot(amps, hr, "o-", color="#dc2626", lw=2.3, label=r"Harmonic link $\frac{2k_i k_j}{k_i+k_j}$")
    ax.plot(amps, ar, "s--", color="#1d4ed8", lw=2.1, label=r"Arithmetic mean $\frac{1}{2}(k_i+k_j)$")
    ax.fill_between(amps, hr, ar, color="#dc2626", alpha=0.14, label="Excess harmonic braking")
    ax.annotate(
        r"Symmetric link law:" + "\n" + r"$k_{ij}/\bar{k} = 1 - \delta^2 - \frac{1}{3}\theta_{ij}^2$",
        xy=(0.50, hr[2]),
        xytext=(0.56, 0.94),
        fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0},
    )
    ax.set_xlabel(r"Modulation Amplitude $A$ ($k \propto e^{-A\cos kx}$)")
    ax.set_ylabel(r"Homogenized Wave Speed $c_{\mathrm{eff}} / c_0$")
    ax.set_title("B. Periodic Disphenoid Neighbor-Variance Braking\n(Zero Linear Term, Strictly Harmonic Slowdown)")
    ax.legend(loc="lower left", fontsize=7.7)

    # Panel C: 3D proper space-filling disphenoid torus morphing around Q=1 soliton (h_prop === h_0)
    ax = axes[2]
    r_nodes = np.linalg.norm(sim.positions, axis=1)
    order = np.argsort(r_nodes)
    r_s = r_nodes[order]
    N_s = sim.clock_rate[order]
    q_tor = N_s ** 2
    sqrt2 = math.sqrt(2.0)
    R_prop_ratio = (1.0 + sqrt2) * q_tor / (q_tor + sqrt2)
    r_prop_ratio = (1.0 + sqrt2) / (q_tor + sqrt2)
    ax.scatter(r_s, r_prop_ratio, color="#059669", s=14, alpha=0.82, label=r"Proper minor $r_{\mathrm{prop}}/r_0 > 1$")
    ax.scatter(r_s, q_tor, color="#dc2626", s=14, alpha=0.82, label=r"Torus aspect $q_{\mathrm{tor}} = R_{\mathrm{prop}}/r_{\mathrm{prop}} = \mathcal{N}^2$")
    ax.scatter(r_s, R_prop_ratio, color="#1d4ed8", s=14, alpha=0.82, label=r"Proper major $R_{\mathrm{prop}}/R_0 < 1$")
    ax.axhline(1.0, color="#0f172a", ls="--", lw=1.2, label=r"Horn vacuum / cell $h_{\mathrm{prop}}/h_0 \equiv 1$")
    ax.set_xlabel(r"Radial Distance $r / \ell_d$")
    ax.set_ylabel(r"Proper Disphenoid Torus Ratios ($h_{\mathrm{prop}} \equiv h_0$)")
    ax.set_title("C. Space-Filling Horn $\\to$ Poloidal Hill Morphing\n($R_{\\mathrm{prop}} + \\sqrt{2}\\,r_{\\mathrm{prop}} \\equiv h_0$, $s_{D,\\mathrm{prop}} \\equiv 1$)")
    ax.legend(loc="lower right", fontsize=7.4)

    fig.suptitle("Microscopic Origin of Time Dilation: Vortoid Morphing, Neighbor-Variance Braking & 3D Field Transition", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig06_time_dilation_and_variance_braking.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig07(out_dir: Path) -> Path:
    """(1,2,-4) coframe spin-2 spectrum, beyond-1PN scalar ceiling vs GR & self-consistent gravitating soliton."""
    cof = prove_local_lorentz_coframe_uniqueness()
    bvp2 = solve_nonlinear_radial_ppn_bvp(xi=2.0, epsilon=2e-3)
    bvp5 = solve_nonlinear_radial_ppn_bvp(xi=5.0, epsilon=2e-3)
    bvp_c = solve_self_consistent_gravitating_soliton_bvp(epsilon_G=0.05)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), constrained_layout=True)

    # Panel A: 16x16 coframe polarization spectrum
    ax = axes[0]
    w_s = cof.w_sweep
    tt_curve = 2.0 - 2.0 * (w_s**2)
    ax.plot(w_s, np.zeros_like(w_s), "-", color="#64748b", lw=2.4, label=r"10 Gauge Zeros (4 Diff + 6 Lorentz)")
    plotted_const = False
    for j in range(cof.tegr_nonzero_bands.shape[1]):
        band = cof.tegr_nonzero_bands[:, j]
        if np.max(np.abs(band)) < 1e-10 or np.max(np.abs(band - tt_curve)) < 1e-8:
            continue
        lbl = r"4 Elliptic Constraint Bands" if not plotted_const else None
        plotted_const = True
        ax.plot(w_s, band, ":", color="#1d4ed8", lw=1.6, label=lbl)
    ax.plot(w_s, tt_curve, "-", color="#dc2626", lw=2.5, label=r"2 Massless TT Modes ($2 - 2\omega^2/k^2$)")
    ax.scatter([1.0], [0.0], color="#dc2626", edgecolor="black", s=60, zorder=6)
    ax.axvline(1.0, color="#0f172a", ls="--", lw=1.1)
    ax.set_xlabel(r"Normalized Frequency $\omega / (c_* |\mathbf{k}|)$")
    ax.set_ylabel(r"Torsion Hessian Eigenvalue / $k^2$")
    ax.set_ylim(-10.5, 11.0)
    ax.set_title(f"A. Unique $(1,2,-4)$ Coframe Polarization Spectrum\nRank: {cof.tegr_offshell_rank} (off-shell) $\\to$ {cof.tegr_onshell_rank} ($\\omega=c_* k$)")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel B: Scalar-only ceiling vs Coframe 2PN & SEP observables
    ax = axes[1]
    xi_p = np.linspace(1.15, 10.0, 200)
    spatial_2pn = 2.0 + 1.0 / (xi_p - 1.0)
    eta_nord = 2.0 / (xi_p - 1.0)
    ax.semilogy(xi_p, spatial_2pn, color="#1d4ed8", lw=2.2, label=r"Scalar-only Spatial 2PN: $2 + (\xi-1)^{-1}$")
    ax.axhline(1.5, color="#15803d", ls="--", lw=1.8, label=r"Coframe & GR Exact 2PN $= 3/2$")
    ax.semilogy(xi_p, eta_nord, color="#dc2626", lw=2.1, label=r"Scalar-only $(2,1)$ Nordtvedt $\eta_N$")
    ax.scatter(
        [2.0, 5.0],
        [
            2.0 * bvp2.fitted_A2 + 2.0 * (bvp2.fitted_A1**2),
            2.0 * bvp5.fitted_A2 + 2.0 * (bvp5.fitted_A1**2),
        ],
        color="#1d4ed8", s=42, zorder=5,
    )
    ax.scatter([2.0, 5.0], [2.0 / 1.0, 2.0 / 4.0], color="#dc2626", s=42, zorder=5)
    ax.set_xlabel(r"Scalar Cross-Coupling Parameter $\xi > 1$")
    ax.set_ylabel(r"Post-Newtonian / SEP Observable")
    ax.set_title("B. Scalar Ceiling ($2\\mathrm{PN}\\geq 2$) vs.\nCoframe Exact Limit ($2\\mathrm{PN}=3/2,\\;\\eta_N=0$)")
    ax.legend(loc="upper right", fontsize=7.7)

    # Panel C: Coupled coframe + S^3 soliton metric profiles (eps_G = 0.05)
    ax = axes[2]
    mask = (bvp_c.r_grid >= 1e-2) & (bvp_c.r_grid <= 1e2)
    r_m = bvp_c.r_grid[mask]
    c_loc = bvp_c.N_grid[mask] / bvp_c.Psi_grid[mask]
    ax.semilogx(r_m, bvp_c.Psi_grid[mask], "-", color="#15803d", lw=2.3, label=r"Spatial scale $\Psi(r) = e^{\alpha}$")
    ax.semilogx(r_m, bvp_c.N_grid[mask], "-", color="#1d4ed8", lw=2.3, label=r"Clock lapse $\mathcal{N}(r) = d\tau/dt$")
    ax.semilogx(r_m, c_loc, "-", color="#dc2626", lw=2.2, label=r"Transfer speed $c_{\mathrm{op}}/c_* = \mathcal{N}/\Psi$")
    ax.axvline(1.0, color="#64748b", ls=":", lw=1.2, label=r"Flat half-radius $\ell_d = 1$")
    ax.axvline(bvp_c.coord_half_radius, color="#0f172a", ls="--", lw=1.4,
               label=r"Contracted core half-radius ($r_{1/2} < \ell_d$)")
    ax.set_xlabel(r"Isotropic Coordinate Radius $r / \ell_d$")
    ax.set_ylabel(r"Self-Consistent Metric Profile")
    ax.set_title(
        "C. Coupled Coframe–$S^3$ Soliton ($\\varepsilon_G=0.05$)\n"
        "(Exact Exterior $\\gamma_{\\mathrm{PPN}}=\\beta_{\\mathrm{PPN}}=1,\\; 2\\mathrm{PN}_{ij}=3/2$)"
    )
    ax.legend(loc="upper right", fontsize=7.4)

    fig.suptitle("Relativistic Gravity: Local-Lorentz Coframe Spin-2 Sector & Self-Consistent Gravitating Matter", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig07_coframe_spin2_and_coupled_soliton.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig08(out_dir: Path) -> Path:
    """Two-channel EM T/P polarity, hydrodynamic rectification & neutral 8-core cluster."""
    rec = analyze_hydrodynamic_tp_rectification(deltas=(0.0, 0.08, 0.15, 0.22))
    sim = simulate_3d_charged_and_neutral_spinar_grouping()
    order = np.argsort(sim.radii)
    r_s = sim.radii[order] / 1.1

    plus = sim.single_plus
    minus = sim.single_minus
    cluster = sim.neutral_8core_cluster

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), constrained_layout=True)

    ax = axes[0]
    r_em = np.linspace(0.05, 6.0, 240)
    v_sol_em = (2.0 / (math.pi * r_em)) * (np.arctan(r_em) + r_em / (1.0 + r_em**2))
    ax.plot(r_em, +v_sol_em, "-", color="#dc2626", lw=2.3,
            label=r"$+1$ ($V_+$ / $n_{\mathrm{em}}=+1$, $E(+1)\equiv E(-1)$)")
    ax.plot(r_em, -v_sol_em, "--", color="#1d4ed8", lw=2.3,
            label=r"$-1$ ($V_-$ / $n_{\mathrm{em}}=-1$, $E(-1)\equiv E(+1)$)")
    ax.axhline(0.0, color="#15803d", lw=2.3,
               label=r"Neutral ($4(+1)+4(-1) \to 50/50$)")
    ax.set_ylim(-1.55, 1.85)
    ax.set_xlabel(r"Radial Distance $r / \ell_d$")
    ax.set_ylabel(r"Core-Regularized CW / Hopf Potential $\pm\hat{V}_{\mathrm{sol}}(r)$")
    ax.set_title("A. Chiral $V_+\\oplus V_-$ & Callan\u2013Witten / Hopf $U(1)_{\\mathrm{em}}$\n(Exact $E(+1)\\equiv E(-1)$ & $50/50$ Neutral Cancellation)")
    ax.legend(loc="upper right", fontsize=8.8)

    ax = axes[1]
    s_grid = np.linspace(0.95, 1.05, 501)
    a1_th41 = -0.5 * (4.0 + 3.0 * math.sqrt(2.0))
    r_loc = np.exp(a1_th41 * (s_grid - 1.0))
    R_loc = np.exp(-2.0 * a1_th41 * (s_grid - 1.0))
    a_T = (7.0 / 4.0) / ((R_loc**2) + 0.75 * (r_loc**2))
    a_P = 0.5 / (0.5 * (r_loc**2))
    u_T0 = math.sqrt(2.0 / 7.0)
    u_P0 = math.sqrt(10.0) / 7.0
    K_cell = 60.0
    th = 0.25
    u_Tp = u_T0 * math.cos(th) - u_P0 * math.sin(th)
    u_Pp = u_P0 * math.cos(th) + u_T0 * math.sin(th)
    u_Tm = u_T0 * math.cos(th) + u_P0 * math.sin(th)
    u_Pm = u_P0 * math.cos(th) - u_T0 * math.sin(th)
    e_p = (u_Tp**2) * a_T + (u_Pp**2) * a_P + 0.5 * K_cell * ((s_grid - 1.0) ** 2)
    e_m = (u_Tm**2) * a_T + (u_Pm**2) * a_P + 0.5 * K_cell * ((s_grid - 1.0) ** 2)
    e_pair = 0.5 * (e_p + e_m)

    ax.plot(s_grid, e_p, "-", color="#dc2626", lw=2.1, label=r"$+1$ ($u_P$ up $\to$ Hill)")
    ax.plot(s_grid, e_m, "--", color="#1d4ed8", lw=2.1, label=r"$-1$ ($u_T$ up $\to$ Ring)")
    ax.plot(s_grid, e_pair, "-", color="#15803d", lw=2.5, label=r"Pair $\frac{1}{2}(E_++E_-)$")
    for curve, col in ((e_p, "#dc2626"), (e_m, "#1d4ed8"), (e_pair, "#15803d")):
        idx_min = int(np.argmin(curve))
        ax.scatter([s_grid[idx_min]], [curve[idx_min]], color=col, edgecolor="black", s=50, zorder=6)
    ax.axvline(1.0, color="#0f172a", ls=":", lw=1.2)
    e_min = float(min(np.min(e_p), np.min(e_m), np.min(e_pair)))
    e_max = float(max(np.max(e_p), np.max(e_m), np.max(e_pair)))
    e_span = max(e_max - e_min, 1e-6)
    ax.set_ylim(e_min - 0.08 * e_span, e_max + 0.78 * e_span)
    ax.set_xlabel(r"Normalized Vortoid Aspect Scale $s_D$")
    ax.set_ylabel(r"Stabilized Cell Energy $E^\pm(s_D; \theta)$")
    ax.set_title(
        f"B. Smooth Isoenergetic Horn Rectification\n"
        f"($\\theta={th:.2f}$, $I_{{\\mathrm{{tor}}}}/I_{{\\mathrm{{pol}}}}={rec.horn_inertia_ratio_Itor_over_Ipol:.1f}$, $K_{{\\mathrm{{cell}}}}={K_cell:.0f} > K_{{\\mathrm{{crit}}}}$)"
    )
    ax.legend(loc="upper right", fontsize=8.8)

    ax_in = ax.inset_axes([0.13, 0.57, 0.39, 0.30])
    thetas = np.linspace(0.0, 0.35, 11)
    s_fine = np.linspace(0.95, 1.05, 4001)
    rf_f = np.exp(a1_th41 * (s_fine - 1.0))
    Rf_f = np.exp(-2.0 * a1_th41 * (s_fine - 1.0))
    a_T_f = (7.0 / 4.0) / ((Rf_f**2) + 0.75 * (rf_f**2))
    a_P_f = 0.5 / (0.5 * (rf_f**2))
    cell_pot_f = 0.5 * K_cell * ((s_fine - 1.0) ** 2)
    s_star_pair = []
    for th_val in thetas:
        utp = u_T0 * math.cos(th_val) - u_P0 * math.sin(th_val)
        upp = u_P0 * math.cos(th_val) + u_T0 * math.sin(th_val)
        utm = u_T0 * math.cos(th_val) + u_P0 * math.sin(th_val)
        upm = u_P0 * math.cos(th_val) - u_T0 * math.sin(th_val)
        ep_th = (utp**2) * a_T_f + (upp**2) * a_P_f + cell_pot_f
        em_th = (utm**2) * a_T_f + (upm**2) * a_P_f + cell_pot_f
        s_star_pair.append(float(s_fine[int(np.argmin(0.5 * (ep_th + em_th)))]))
    ax_in.plot(thetas, s_star_pair, "o-", color="#15803d", lw=1.8, ms=4.0)
    ax_in.set_title(r"Pair $s_D^*$ vs $\theta$", fontsize=8.8)
    ax_in.set_xlabel(r"$\theta$", fontsize=8.4)
    ax_in.set_ylabel(r"$s_D^*$", fontsize=8.4)
    ax_in.tick_params(labelsize=8.2)
    ax_in.grid(True, alpha=0.5)

    ax = axes[2]
    N_cl = cluster.clock_rate[order]
    q_tor_cl = N_cl ** 2
    ax.scatter(r_s, q_tor_cl, color="#15803d", s=15, alpha=0.82,
               label=r"Proper aspect $q_{\mathrm{tor}} = R_{\mathrm{prop}}/r_{\mathrm{prop}} = \mathcal{N}^2 < 1$")
    ax.scatter(r_s, N_cl, color="#1d4ed8", s=15, alpha=0.82,
               label=r"Clock rate $d\tau/dt = \mathcal{N}(r) = e^{-\varphi(r)}$")
    ax.axhline(1.0, color="#0f172a", ls="--", lw=1.2, label=r"Horn vacuum ($q_{\mathrm{tor}} = \mathcal{N} = 1,\; h_{\mathrm{prop}} \equiv h_0$)")
    ax.set_ylim(float(np.min(q_tor_cl)) - 0.03, 1.035)
    ax.set_xlabel(r"Radial Distance $r / \ell_d$ (Neutral Cluster $Q_{\mathrm{tot}}=0$)")
    ax.set_ylabel(r"Proper Aspect $q_{\mathrm{tor}}$ & Clock Rate $\mathcal{N}$")
    ax.set_title("C. Charge-Even Gravity on Neutral Cluster\n($h_{\\mathrm{prop}} \\equiv h_0$ Poloidal Hill $q_{\\mathrm{tor}} < 1$ despite $Q=0$)")
    ax.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Electromagnetic Circulation Polarity & Universal Constructive Poloidal Gravity", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig08_charge_polarity_and_neutral_gravity.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig09(out_dir: Path) -> Path:
    """Maxwell/GW lightcone coincidence, SU(2) spin-1/2 dipole & Lense-Thirring / GW power."""
    mx = prove_3plus1_maxwell_lightcone_and_lorentz_force()
    sp_half = prove_finkelstein_rubinstein_spin_half_and_dipole()
    lt = prove_tegr_lense_thirring_and_preferred_frame_gate()
    gw = prove_binary_quadrupole_gw_radiation()

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), constrained_layout=True)

    ax = axes[0]
    w_s = mx.w_sweep
    ax.plot(w_s, 2.0 * (1.0 - w_s**2), "-", color="#dc2626", lw=2.3,
            label=r"Graviton $2 - 2\omega^2/(c_{\mathrm{op}}^2 k^2)$")
    ax.plot(w_s, mx.photon_transverse_band, "--", color="#1d4ed8", lw=2.2,
            label=r"Photon $1 - \omega^2/(c_{\mathrm{op}}^2 k^2)$")
    ax.axhline(0.0, color="#0f172a", lw=1.0)
    ax.axvline(1.0, color="#15803d", ls=":", lw=1.4, label=r"$c_{\mathrm{EM}} = c_{\mathrm{GW}} = c_{\mathrm{op}}$")
    ax.scatter([1.0], [0.0], color="#15803d", edgecolor="black", s=55, zorder=6)
    ax.set_ylim(-6.5, 3.0)
    ax.set_xlabel(r"Normalized Phase Speed $w = \omega / (c_{\mathrm{op}} |\mathbf{k}|)$")
    ax.set_ylabel(r"Quadratic Action Eigenvalue / $k^2$")
    ax.set_title("A. Coincident Operational Lightcones\n& Topological Spin-$1/2$ Sign Flip")
    ax.legend(loc="upper right", fontsize=8.8)

    ax_in = ax.inset_axes([0.15, 0.11, 0.44, 0.36])
    phi_pi = sp_half.phi_loop / math.pi
    ax_in.plot(phi_pi, sp_half.su2_half_trace, "-", color="#7c3aed", lw=1.9)
    ax_in.scatter([0.0, 2.0, 4.0], [1.0, -1.0, 1.0], color="#dc2626", s=26, zorder=5)
    ax_in.axhline(0.0, color="#94a3b8", lw=0.8)
    ax_in.set_xticks([0, 2, 4])
    ax_in.set_xticklabels([r"$0$", r"$2\pi$", r"$4\pi$"])
    ax_in.set_yticks([-1.0, 0.0, 1.0])
    ax_in.set_title(r"$\frac{1}{2}\mathrm{tr}\,U(\phi)=\cos(\phi/2)$", fontsize=8.8)
    ax_in.set_xlabel(r"Rotation $\phi$", fontsize=8.6)
    ax_in.tick_params(labelsize=8.4)
    ax_in.grid(True, alpha=0.5)

    ax = axes[1]
    r_g = sp_half.r_grid
    ax.loglog(r_g, sp_half.a_mag_grid, "-", color="#dc2626", lw=2.3,
              label=rf"Soliton ($a_{{\mathrm{{mag}}}}(0)=\frac{{1}}{{3\pi^2}}$)")
    ax.loglog(r_g, sp_half.a_mag_singular, "--", color="#475569", lw=1.6,
              label=r"Point dipole $\frac{1}{4\pi r^3}$")
    ax.set_xlabel(r"Radial Distance $r / \ell_d$")
    ax.set_ylabel(r"Dipole Potential Factor $a_{\mathrm{mag}}(r)$")
    ax.set_title("B. Nonsingular Spinning $Q=1$ Magnetic Dipole\n($I_B=2$, Finite Core $\\to$ Exact $\\frac{1}{4\\pi r^3}$ Tail)")
    ax.legend(loc="lower left", fontsize=8.8)

    ax_in2 = ax.inset_axes([0.52, 0.56, 0.44, 0.35])
    ax_in2.semilogx(r_g, sp_half.r3_norm_dipole, "-", color="#1d4ed8", lw=1.8)
    ax_in2.axhline(1.0, color="#0f172a", ls=":", lw=1.0)
    ax_in2.set_title(r"$4\pi r^3 a_{\mathrm{mag}}(r)\to 1$", fontsize=8.8)
    ax_in2.set_xlabel(r"$r/\ell_d$", fontsize=8.5)
    ax_in2.tick_params(labelsize=8.4)
    ax_in2.grid(True, alpha=0.5)

    ax = axes[2]
    ax.loglog(lt.r_grid, lt.w_lt_soliton, "-", color="#15803d", lw=2.3,
              label=r"Soliton ($w(0)=\frac{1024}{105\pi}$)")
    ax.loglog(lt.r_grid, lt.w_lt_point_singular, "--", color="#475569", lw=1.6,
              label=r"Kerr $\frac{2 G J_z}{r^3}=\frac{4}{7r^3}$")
    ax.set_xlabel(r"Radial Distance $r / \ell_d$")
    ax.set_ylabel(r"Frame-Dragging Factor $w_{\mathrm{LT}}(r)$")
    ax.set_title("C. Regular Frame Dragging & Binary GW Power\n($\\alpha_1=\\alpha_2=\\alpha_3=0$, $\\mathcal{P}_{\\mathrm{GW}} \\propto R^{-5}$)")
    ax.legend(loc="lower left", fontsize=8.8)

    ax_in3 = ax.inset_axes([0.52, 0.57, 0.44, 0.34])
    ax_in3.loglog(gw.R_over_ell_grid, gw.normalized_power_ratio, "-", color="#dc2626", lw=1.8)
    ax_in3.minorticks_off()
    ax_in3.set_xticks([2, 5, 10, 20])
    ax_in3.set_xticklabels(["2", "5", "10", "20"])
    ax_in3.set_title(r"$\mathcal{P}_{\mathrm{GW}}/\mathcal{P}_0 \propto R^{-5}$", fontsize=8.8)
    ax_in3.set_xlabel(r"$R/\ell_d$", fontsize=8.5)
    ax_in3.tick_params(labelsize=8.4)
    ax_in3.grid(True, alpha=0.5)

    fig.suptitle("Electrodynamics, Spin-1/2 Statistics, Rotational Frame Dragging & Quadrupole Gravitational Radiation", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig09_maxwell_spinhalf_and_framedragging.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig10(out_dir: Path) -> Path:
    """Appendix A numerical diagnostics: acoustic lightcone, finite-box scaling & 3D L-BFGS convergence."""
    hyp = prove_fluid_acoustic_hyperbolicity(cs_over_cop=0.65, flow_ratios=(0.0, 0.4, 0.75))
    hodge = prove_voronoi_hodge_star_homogenization()
    frust = diagnose_periodic_frustration()
    rel3d = solve_3d_unfrustrated_q1_relaxation(box_half=5.0, grid_n=24)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), constrained_layout=True)

    # Panel A: Relativistic acoustic characteristic cone
    ax = axes[0]
    th = hyp.angles_rad
    phi_c = np.linspace(0.0, 2.0 * math.pi, 200)
    ax.plot(np.cos(phi_c), np.sin(phi_c), "k--", lw=1.3, label=r"Operational lightcone $|v|=c_{\mathrm{op}}$")
    colors = {0.0: "#1d4ed8", 0.4: "#15803d", 0.75: "#dc2626"}
    for beta_f, (vp, _vm) in hyp.speed_profiles.items():
        vx = np.concatenate((vp * np.cos(th), vp[::-1] * np.cos(th[::-1])))
        vy = np.concatenate((vp * np.sin(th), -vp[::-1] * np.sin(th[::-1])))
        ax.plot(vx, vy, color=colors[beta_f], lw=2.2, label=rf"$v_0/c_{{\mathrm{{op}}}}={beta_f:.2f}$ ($c_s=0.65c_{{\mathrm{{op}}}}$)")
    ax.set_aspect("equal")
    ax.set_xlim(-1.12, 1.15)
    ax.set_ylim(-1.12, 1.12)
    ax.set_xlabel(r"$v_{\parallel} / c_{\mathrm{op}}$")
    ax.set_ylabel(r"$v_{\perp} / c_{\mathrm{op}}$")
    ax.set_title(f"A. Relativistic Acoustic Characteristic Cone\n$c_{{\\mathrm{{macro}}}}^2/c_{{\\mathrm{{micro}}}}^2={hodge.micro_to_macro_speed_ratio_sq:.6f}$")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel B: Finite-box O(1/R_out) clamping convergence
    ax = axes[1]
    r_outs = np.asarray([x[0] for x in frust.scaling_ratios])
    ratios = np.asarray([x[1] + 1.0 for x in frust.scaling_ratios])
    ax.loglog(r_outs, ratios - 1.0, "o-", color="#b91c1c", lw=2.2, ms=6,
              label=r"Box-tapered excess $(E_{\mathrm{taper}} - E_*)/E_*$")
    c_ref = (ratios[1] - 1.0) * r_outs[1]
    ax.loglog(r_outs, c_ref / r_outs, "--", color="#0f172a", lw=1.4, label=r"Exact $O(1/R_{\mathrm{out}})$ asymptote")
    ax.scatter(
        [6.0, 8.0],
        [frust.route_c_3_6["E_ratio_to_BPS"] - 1.0, frust.route_c_4_8["E_ratio_to_BPS"] - 1.0],
        color="#d97706", marker="s", s=62, zorder=6,
        label=r"Fixed-box benchmarks ($R_{\mathrm{out}} = 6,\,8\,\ell_d$)",
    )
    ax.set_xlabel(r"Outer Clamping Radius $R_{\mathrm{out}} / \ell_d$")
    ax.set_ylabel(r"Fractional Energy Excess $(E - E_*)/E_*$")
    ax.set_title("B. Finite-Box Boundary Clamping Asymptotics\n(Convergence to $E_* = 7/(8\\pi^2)$ as $R_{\\mathrm{out}}\\to\\infty$)")
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel C: 3D Unconstrained L-BFGS Relaxation
    ax = axes[2]
    iters = np.arange(len(rel3d.energy_history))
    ax.semilogy(iters, rel3d.energy_history, "o-", color="#1d4ed8", lw=2.1, ms=3.5, label=r"3D L-BFGS total energy $E$")
    ax.axhline(rel3d.bps_reference_energy, color="#15803d", ls="--", lw=1.5,
               label=rf"Same-grid unrelaxed BPS ($E = {rel3d.bps_reference_energy:.4f}$)")
    ax.axhline(E_STAR, color="#475569", ls=":", lw=1.4,
               label=rf"Continuum exact limit $E_* = {E_STAR:.4f}$")
    ax.set_xlabel("L-BFGS Iteration Count ($24^3$ Grid on $[-5,5]^3$)")
    ax.set_ylabel("Dimensionless Soliton Energy $E$")
    ax.set_title(
        f"C. Full 3D Unconstrained Adjoint Relaxation\n"
        f"($E: {rel3d.energy_history[0]:.2f} \\to {rel3d.energy_history[-1]:.4f}$, $Q={rel3d.relaxed_charge_4th_order:.3f}$)"
    )
    ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Appendix Numerical Diagnostics: Subluminal Characteristic Cones, Finite-Box Asymptotics & 3D L-BFGS", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig10_numerical_diagnostics.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig11(out_dir: Path) -> Path:
    """Variational 3D lattice selection, de Broglie / Klein-Gordon kinematics & SU(2) spin-1/2 quantization."""
    comp = compare_candidate_3d_vortex_lattices()
    noslip = prove_bevel_port_noslip_and_chirality()
    db = prove_de_broglie_and_klein_gordon_soliton_kinematics()
    spin = prove_su2_collective_coordinate_spin_quantization()

    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.3), constrained_layout=True)

    # Panel A: Candidate 3D lattice selection
    ax = axes[0]
    short_names = ["SC\n($z=6$)", "BCC\n($z=8$)", "FCC\n($z=12$)", "Parallel-12\n($z=4$)", "Disphenoid\n$\\mathcal{G}_V$ ($z=4$)"]
    x_pos = np.arange(len(comp.candidates))
    w_bar = 0.36
    bevel_pct = [100.0 * c.max_bevel_port_fraction for c in comp.candidates]
    frust_pct = [100.0 * c.min_port_frustration_fraction for c in comp.candidates]

    bars1 = ax.bar(x_pos - 0.5 * w_bar, bevel_pct, width=w_bar, color="#15803d", edgecolor="#0f172a", lw=0.8,
                   label=r"Max $45^\circ$ bevel ports (%)")
    bars2 = ax.bar(x_pos + 0.5 * w_bar, frust_pct, width=w_bar, color="#dc2626", alpha=0.85, edgecolor="#0f172a", lw=0.8,
                   label="Min port slip frustration (%)")
    for b, val in zip(bars1, bevel_pct):
        ax.text(b.get_x() + 0.5 * b.get_width(), val + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    for b, val in zip(bars2, frust_pct):
        ax.text(b.get_x() + 0.5 * b.get_width(), val + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#991b1b")

    ax.annotate(
        f"Unique zero-slip lattice ($\\mathcal{{G}}_V$):\n{noslip.toroidal_mismatches}/24 T-slip, {noslip.poloidal_mismatches}/24 P-slip\nIsotropic $(2,2,2)$ + 4-facet Voronoi",
        xy=(4 - 0.5 * w_bar, 100.0),
        xytext=(0.15, 65.0),
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ecfdf5", "edgecolor": "#15803d"},
        arrowprops={"arrowstyle": "->", "color": "#15803d", "lw": 1.3},
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, fontsize=9.4)
    ax.set_ylim(0.0, 128.0)
    ax.set_ylabel("Fraction of Nearest-Neighbor Bonds (%)")
    ax.set_title("A. Variational Selection Over 3D Lattices\n(Unique Unfrustrated Orthogonal Bevel Lattice)")
    ax.legend(loc="upper right", fontsize=8.8)

    # Panel B: Boosted soliton de Broglie wavelength & Klein-Gordon kinematics
    ax = axes[1]
    vc = db.v_over_c_grid
    ax.semilogy(vc, db.lambda_db_over_lambda_c, "-", color="#dc2626", lw=2.4,
                label=r"$\lambda_{\mathrm{dB}}/\lambda_C = (\gamma_{\mathrm{op}} v/c_{\mathrm{op}})^{-1}$")
    ax.semilogy(vc, db.omega_over_omega0, "-", color="#1d4ed8", lw=2.3,
                label=r"$\omega/\omega_0 = \gamma_{\mathrm{op}}$ ($E/E_0$)")
    ax.semilogy(vc, db.k_over_k_compton, "--", color="#15803d", lw=2.1,
                label=r"$k/k_C = \gamma_{\mathrm{op}} v/c_{\mathrm{op}}$")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax.set_ylim(0.14, 38.0)
    ax.set_xlabel(r"Soliton Boost Velocity $v / c_{\mathrm{op}}$")
    ax.set_ylabel("Dimensionless Compton-Scaled Ratio")
    ax.set_title("B. Boosted Soliton Matter-Wave Kinematics\n($\\omega^2 - c_{\\mathrm{op}}^2 k^2 = \\omega_0^2$, $\\lambda_{\\mathrm{dB}} = h_{\\mathrm{eff}}/p$)")
    ax.legend(loc="lower left", fontsize=8.8)

    ax_in = ax.inset_axes([0.50, 0.59, 0.45, 0.34])
    ax_in.plot(vc, db.v_group_over_c, "-", color="#0f172a", lw=2.0)
    ax_in.plot([0, 1], [0, 1], ":", color="#94a3b8", lw=1.1)
    ax_in.set_title(r"$v_g = d\omega/dk = v$", fontsize=9.0)
    ax_in.set_xlabel(r"$v/c_{\mathrm{op}}$", fontsize=8.6)
    ax_in.set_ylabel(r"$v_g/c_{\mathrm{op}}$", fontsize=8.6)
    ax_in.tick_params(labelsize=8.4)
    ax_in.grid(True, alpha=0.5)

    # Panel C: Quantized SU(2) collective-coordinate spin tower
    ax = axes[2]
    j_vals = spin.j_values_numeric
    e_vals = spin.casimir_energies_norm
    mask_f = spin.is_allowed_fermion
    for jv, ev, allowed in zip(j_vals, e_vals, mask_f):
        if allowed:
            mult = int(round(2 * jv + 1))
            lbl_num = f"{int(round(2 * jv))}/2"
            col = "#dc2626" if jv == 0.5 else "#1d4ed8"
            ax.hlines(ev, jv - 0.19, jv + 0.19, color=col, lw=3.2)
            ax.scatter([jv], [ev], color=col, edgecolor="black", s=55, zorder=5)
            ax.text(jv, ev + 0.18, f"$J={lbl_num}$ ({mult}x)\n${ev:.3f}$", ha="center", va="bottom",
                    fontsize=8.9, fontweight="bold", color=col)
        else:
            ax.hlines(ev, jv - 0.16, jv + 0.16, color="#94a3b8", ls="--", lw=2.0)
            ax.scatter([jv], [ev], color="#64748b", marker="x", s=45, zorder=4)
            ax.text(jv, ev - 0.22, f"$J={int(round(jv))}$\n(excl.)", ha="center", va="top",
                    fontsize=8.5, color="#64748b")

    ax.annotate(
        "", xy=(1.26, 1.875), xytext=(1.26, 0.375),
        arrowprops={"arrowstyle": "<->", "color": "#15803d", "lw": 1.6},
    )
    ax.text(1.33, 1.05, r"$\Delta E = \frac{3\hbar_{\mathrm{eff}}^2}{2\Lambda_{\mathrm{rot}}}$",
            color="#15803d", fontsize=9.4, fontweight="bold", va="center")
    legend_handles = [
        Line2D([0], [0], color="#dc2626", lw=3.0, label="Allowed $Q=1$ ($J=1/2$)"),
        Line2D([0], [0], color="#1d4ed8", lw=3.0, label="Allowed ($J=3/2,5/2$)"),
        Line2D([0], [0], color="#94a3b8", lw=2.0, ls="--", label=r"Excluded $(-1)^{2J}=-1$"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.8)
    ax.set_xlim(-0.42, 3.05)
    ax.set_ylim(-0.75, 5.75)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_xticklabels(["0", "1/2", "1", "3/2", "2", "5/2"])
    ax.set_xlabel(r"Total $SU(2)$ Angular Momentum Quantum Number $J$")
    ax.set_ylabel(r"Rotor Energy $(E_J - E_0)\,\Lambda_{\mathrm{rot}}/\hbar_{\mathrm{eff}}^2$")
    ax.set_title("C. $SU(2)$ Collective-Coordinate Spin Spectrum\n(Finkelstein\u2013Rubinstein Selection of Fermion $J=1/2$)")

    fig.suptitle("Lattice Uniqueness & Semiclassical Quantum Bridge: Zero-Slip Selection, De Broglie Waves & Spin-1/2", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig11_lattice_selection_and_quantum_bridge.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_vpft_fig12(out_dir: Path) -> Path:
    """UV Brillouin dispersion (T_Vor LHAASO + r_1=2 isotropy) & SEC-monotonic mu_V=0 core K(r) + F_B(q)."""
    from scipy.integrate import solve_bvp
    import sympy as sp
    from pft5.observational_bounds_and_uv import HBAR_C_GEV_M
    from pft5.sakharov_hopf_vorticity_and_proof_audit import (
        _MUV0_DL_DF,
        _MUV0_DL_DN,
        _MUV0_DL_DP,
        _MUV0_RHO_FN,
    )

    uv = analyze_brillouin_uv_dispersion_and_liv_bounds()
    sf = analyze_strong_field_nonsingular_core_and_form_factor()

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.3), constrained_layout=True)

    # Panel A: Primary T_Vor UV Brillouin dispersion & LHAASO d_K bound
    ax = axes[0]
    kd = uv.kd_grid
    z4_100 = 5.0 / 24.0
    z4_111 = 19.0 / 72.0
    z4_110_max = 7.0 / 24.0
    ax.plot(kd, z4_110_max * (kd**2), "-", color="#7c3aed", lw=2.3,
            label=r"$\mathcal{T}_{\mathrm{Vor}}$ $[110]_{\max}$ ($\zeta_4 = \frac{7}{24}$)")
    ax.plot(kd, z4_111 * (kd**2), "--", color="#dc2626", lw=2.0,
            label=r"$\mathcal{T}_{\mathrm{Vor}}$ $[111]$ ($\zeta_4 = \frac{19}{72}$)")
    ax.plot(kd, z4_100 * (kd**2), ":", color="#1d4ed8", lw=2.2,
            label=r"$\mathcal{T}_{\mathrm{Vor}}$ $[100], [110]_\perp$ ($\frac{5}{24}$)")
    ax.plot(kd, (1.0 / 9.0) * (kd**2), "-.", color="#0f172a", lw=1.7,
            label=r"Scalar $\zeta_4^{\mathrm{sc}} = \frac{1}{9}$ ($\zeta_3 \equiv 0$)")
    ax.plot(kd, (2.0 / 9.0) * (kd**2), "--", color="#059669", lw=1.9,
            label=r"Local $r_1=2$ isotropic ($\Delta\zeta_4 \equiv 0$, $\frac{2}{9}$)")
    ax.set_ylim(-0.015, 0.275)
    ax.set_xlabel(r"Dimensionless Wavenumber $k\,d_K$ ($Q$-Zone Boundary $\pi/4 \approx 0.785$)")
    ax.set_ylabel(r"Fractional Phase-Speed Shift $1 - \omega^2/(c_{\mathrm{op}}^2 k^2)$")
    ax.set_title("A. Primary $\\mathcal{T}_{\\mathrm{Vor}}$ UV Dispersion ($\\zeta_3 \\equiv 0$)\n($O(k^2 d_K^2)$ Directional Modes & $r_1=2$ Spherical Isotropy)")
    ax.legend(loc="upper left", fontsize=8.4)

    ax_in = ax.inset_axes([0.07, 0.28, 0.44, 0.26])
    dk_vor_lhaaso_m = HBAR_C_GEV_M / (math.sqrt(z4_110_max) * 7.32e11)
    dk_em_log = math.log10(dk_vor_lhaaso_m)
    ax_in.axvspan(dk_em_log, -22.0, color="#fecaca", alpha=0.85)
    ax_in.axvspan(-35.0, dk_em_log, color="#dcfce7", alpha=0.92)
    ax_in.axvline(dk_em_log, color="#dc2626", lw=2.0)
    ax_in.text(-31.3, 0.50, "Allowed\n$d_K \\leq 4.99\\times 10^{-28}$ m", ha="center", va="center", fontsize=8.0, color="#166534", fontweight="bold")
    ax_in.text(-24.8, 0.50, "LHAASO\nexcl.", ha="center", va="center", fontsize=8.0, color="#991b1b", fontweight="bold")
    ax_in.set_xlim(-35.2, -22.5)
    ax_in.set_ylim(0, 1)
    ax_in.set_yticks([])
    ax_in.set_xlabel(r"$\log_{10}(d_K / \mathrm{m})$", fontsize=8.4)
    ax_in.set_title(r"LHAASO GRB 221009A Bound", fontsize=8.5)
    ax_in.tick_params(labelsize=8.2)

    # Panel B: SEC-monotonic mu_V=0 (lambda_6=f_pi=e_S=1) core K(R) vs Schwarzschild + Form factor inset
    ax = axes[1]
    r_f_sym, f_f_sym, fp_f_sym = sp.symbols("r f fp", real=True)
    sf_f_sym = sp.sin(f_f_sym)
    rho_f_sym = (
        (fp_f_sym**2 * sf_f_sym**4) / (8 * sp.pi**4 * r_f_sym**4)
        + sp.Rational(1, 2) * (2 * fp_f_sym**2 * sf_f_sym**2 / r_f_sym**2 + sf_f_sym**4 / r_f_sym**4)
        + sp.Rational(1, 2) * (fp_f_sym**2 + 2 * sf_f_sym**2 / r_f_sym**2)
    )
    L_f_sym = -(r_f_sym**2) * rho_f_sym
    A_flat_sym = sf_f_sym**4 / (4 * sp.pi**4 * r_f_sym**4) + 2 * sf_f_sym**2 / r_f_sym**2 + 1
    dLdf_flat_fn = sp.lambdify((r_f_sym, f_f_sym, fp_f_sym), sp.diff(L_f_sym, f_f_sym), modules="numpy")
    A_flat_fn = sp.lambdify((r_f_sym, f_f_sym), A_flat_sym, modules="numpy")

    r_min, r_max = 1e-3, 300.0
    s_min, s_max = math.log(r_min), math.log(r_max)

    def _flat_ode(sv: np.ndarray, y: np.ndarray) -> np.ndarray:
        rv = np.exp(sv)
        fv, pv = y[0], y[1]
        fpv = -pv / ((rv**2) * A_flat_fn(rv, fv))
        return np.vstack([rv * fpv, rv * dLdf_flat_fn(rv, fv, fpv)])

    def _flat_bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        fp_a = -ya[1] / ((r_min**2) * A_flat_fn(r_min, ya[0]))
        fp_b = -yb[1] / ((r_max**2) * A_flat_fn(r_max, yb[0]))
        return np.array([ya[0] - r_min * fp_a, (yb[0] - math.pi) + 0.5 * r_max * fp_b])

    s0 = np.linspace(s_min, s_max, 280)
    rg0 = np.exp(s0)
    f_g0 = 2.0 * np.arctan(rg0)
    fp_g0 = 2.0 / (1.0 + rg0**2)
    p_g0 = -(rg0**2) * A_flat_fn(rg0, f_g0) * fp_g0
    sol_flat = solve_bvp(_flat_ode, _flat_bc, s0, np.vstack([f_g0, p_g0]), tol=1e-10, max_nodes=12000)
    sg_fine = np.linspace(s_min, s_max, 4000)
    rg_fine = np.exp(sg_fine)
    f_fl, pf_fl = sol_flat.sol(sg_fine)
    fp_fl = -pf_fl / ((rg_fine**2) * A_flat_fn(rg_fine, f_fl))
    rho_fl = _MUV0_RHO_FN(rg_fine, np.ones_like(rg_fine), f_fl, fp_fl)
    e_cum = np.zeros_like(rg_fine)
    dm = 4.0 * math.pi * (rg_fine**3) * rho_fl
    e_cum[1:] = np.cumsum(0.5 * (dm[:-1] + dm[1:]) * np.diff(sg_fine))
    e0_flat = float(e_cum[-1])
    r_half = float(np.interp(0.5 * e0_flat, e_cum, rg_fine))

    def _unwrap_muv0(rv: np.ndarray, y: np.ndarray, kG: float):
        Nv, Pv, fv, pN, pP, pf = y
        Ns = np.maximum(Nv, 0.05)
        Ps = np.maximum(Pv, 0.2)
        Pp = (kG / (2.0 * (rv**2))) * pN
        Np = (kG / (2.0 * (rv**2))) * (pP - (Ns / Ps) * pN)
        sfv = np.sin(fv)
        Af = (sfv**4) / (4.0 * (math.pi**4) * (Ps**6) * (rv**4)) + 2.0 * (sfv**2) / (
            (Ps**4) * (rv**2)
        ) + 1.0 / (Ps**2)
        fp = -pf / ((rv**2) * Ns * (Ps**3) * Af)
        return Ns, Ps, fv, Np, Pp, fp

    m_adm_08 = 0.0
    for eps_g, col in ((0.05, "#1d4ed8"), (0.08, "#dc2626")):
        kG = 8.0 * math.pi * eps_g * r_half / e0_flat

        def _ode(sv: np.ndarray, y: np.ndarray, kg: float = kG) -> np.ndarray:
            rv = np.exp(sv)
            Ns, Ps, fv, Np, Pp, fp = _unwrap_muv0(rv, y, kg)
            return np.vstack([
                rv * Np,
                rv * Pp,
                rv * fp,
                rv * _MUV0_DL_DN(rv, Ns, Ps, fv, Np, Pp, fp, kg),
                rv * _MUV0_DL_DP(rv, Ns, Ps, fv, Np, Pp, fp, kg),
                rv * _MUV0_DL_DF(rv, Ns, Ps, fv, Np, Pp, fp, kg),
            ])

        def _bc(ya: np.ndarray, yb: np.ndarray, kg: float = kG) -> np.ndarray:
            _, _, f_a, _, _, fp_a = _unwrap_muv0(np.array([r_min]), ya[:, None], kg)
            Nb, Pb, fb, Npb, Ppb, fpb = _unwrap_muv0(np.array([r_max]), yb[:, None], kg)
            ub = math.sqrt(max(float(Pb[0]), 1e-6))
            mb = 2.0 * r_max * (ub - 1.0)
            return np.array([
                ya[3],
                ya[4],
                float(f_a[0] - r_min * fp_a[0]),
                float(r_max * Npb[0] - 0.5 * (1.0 - Nb[0] ** 2)),
                float(r_max * Ppb[0] + 2.0 * (Pb[0] - ub)),
                float((fb[0] - math.pi) + 0.5 * r_max * fpb[0] - (fb[0] - math.pi) * mb / (4.0 * r_max)),
            ])

        sg = np.linspace(s_min, s_max, 280)
        rg = np.exp(sg)
        m_est = eps_g * r_half
        phi0 = m_est / np.sqrt(r_half**2 + rg**2)
        dphi0 = -m_est * rg / ((r_half**2 + rg**2) ** 1.5)
        u0 = 1.0 + 0.5 * phi0
        P0 = u0**2
        P0p = u0 * dphi0
        N0 = (1.0 - 0.5 * phi0) / (1.0 + 0.5 * phi0)
        N0p = -dphi0 / ((1.0 + 0.5 * phi0) ** 2)
        f0, pf0_fl = sol_flat.sol(sg)
        f0p = -pf0_fl / ((rg**2) * A_flat_fn(rg, f0))
        pN0 = (2.0 * (rg**2) / kG) * P0p
        pP0 = (2.0 * (rg**2) / kG) * (N0p + (N0 / P0) * P0p)
        sf0 = np.sin(f0)
        Af0 = (sf0**4) / (4.0 * (math.pi**4) * (P0**6) * (rg**4)) + 2.0 * (sf0**2) / (
            (P0**4) * (rg**2)
        ) + 1.0 / (P0**2)
        pf0 = -(rg**2) * N0 * (P0**3) * Af0 * f0p
        sol = solve_bvp(_ode, _bc, sg, np.vstack([N0, P0, f0, pN0, pP0, pf0]), tol=1e-10, max_nodes=12000)

        # Origin K(0)
        s0_sol = np.array([s_min])
        N0_c, P0_c, _, _, _, fp0_c = _unwrap_muv0(np.array([r_min]), sol.sol(s0_sol), kG)
        N0_v, P0_v = float(N0_c[0]), float(P0_c[0])
        s0_v = float(fp0_c[0] / P0_v)
        rho0_o = (s0_v**6) / (8.0 * math.pi**4) + 1.5 * (s0_v**4) + 1.5 * (s0_v**2)
        sec0_o = 4.0 * (s0_v**6) / (8.0 * math.pi**4) + 3.0 * (s0_v**4)
        Psi2_o = -(kG * (P0_v**3) / 6.0) * rho0_o
        N2_o = (kG * N0_v * (P0_v**2) / 6.0) * sec0_o
        K0_o = 48.0 * (Psi2_o**2) / (P0_v**6) + 12.0 * (N2_o**2) / ((N0_v**2) * (P0_v**4))

        # Radial profile on r in [0.04, 12.0] via exact algebraic sectional curvatures
        s_plot = np.linspace(math.log(0.04), math.log(12.0), 320)
        r_plot = np.exp(s_plot)
        Np_l, Pp_l, fp_l, dNp_l, dPp_l, dfp_l = _unwrap_muv0(r_plot, sol.sol(s_plot), kG)
        sin_p = np.sin(fp_l)
        rho6_p = (dfp_l**2 * sin_p**4) / (8.0 * (math.pi**4) * (Pp_l**6) * (r_plot**4))
        rho4_p = 0.5 * (2.0 * (dfp_l**2) * (sin_p**2) / ((Pp_l**4) * (r_plot**2)) + (sin_p**4) / ((Pp_l**4) * (r_plot**4)))
        rho2_p = 0.5 * ((dfp_l**2) / (Pp_l**2) + 2.0 * (sin_p**2) / ((Pp_l**2) * (r_plot**2)))
        rho_p = rho6_p + rho4_p + rho2_p
        sec_p = 4.0 * rho6_p + 2.0 * rho4_p
        K02_p = -(dNp_l * (Pp_l + r_plot * dPp_l)) / (Np_l * (Pp_l**3) * r_plot)
        K23_p = -(2.0 * dPp_l + r_plot * (dPp_l**2) / Pp_l) / ((Pp_l**3) * r_plot)
        K12_p = -0.5 * K23_p + 0.5 * kG * rho_p
        K01_p = -2.0 * K02_p - 0.5 * kG * sec_p
        K_prof = 4.0 * (K01_p**2 + 2.0 * (K02_p**2) + 2.0 * (K12_p**2) + K23_p**2)

        r_areal = np.concatenate(([0.045], Pp_l * r_plot))
        k_full_plot = np.concatenate(([K0_o], K_prof))
        lbl = rf"$\mu_V=0$ core $\varepsilon_G={eps_g:.2f}$ ($K(0)={K0_o:.3f}$)"
        ax.loglog(r_areal, k_full_plot, "-", color=col, lw=2.3, label=lbl)

        if abs(eps_g - 0.08) < 1e-6:
            s_ext = np.linspace(math.log(40.0), math.log(260.0), 100)
            r_ext = np.exp(s_ext)
            _, P_e, _, _, _, _ = _unwrap_muv0(r_ext, sol.sol(s_ext), kG)
            m_adm_08 = float(np.median(r_ext * (np.sqrt(P_e) - 1.0) * 2.0))

    r_schw_ar = np.geomspace(0.08, 12.0, 120)
    k_schw_ar = 48.0 * (m_adm_08**2) / (r_schw_ar**6)
    ax.loglog(r_schw_ar, k_schw_ar, "--", color="#475569", lw=1.7,
              label=r"Singular Schwarzschild $48 m^2 / R_{\mathrm{areal}}^6$")
    ax.set_ylim(1e-8, 1e5)
    ax.set_xlim(0.045, 13.0)
    ax.set_xlabel(r"Physical Areal Radius $R_{\mathrm{areal}} / \ell_d = \Psi(r)\,r/\ell_d$")
    ax.set_ylabel(r"Kretschmann Curvature $K = R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}$")
    ax.set_title("B. SEC-Monotonic $\\mu_V=0$ Soliton-Star Core\n(Finite Plateau $K(0) < \\infty$ vs $r^{-6}$ Singularity)")
    ax.legend(loc="lower left", fontsize=8.5)

    ax_in2 = ax.inset_axes([0.53, 0.62, 0.43, 0.32])
    ax_in2.plot(sf.q_grid, sf.form_factor_grid, "-", color="#15803d", lw=2.0)
    ax_in2.set_title(r"$F_B(q) = (1+q\ell_d)e^{-q\ell_d}$", fontsize=8.6)
    ax_in2.set_xlabel(r"$q\,\ell_d$ ($\ell_d \leq 2\times 10^{-20}$ m)", fontsize=8.2)
    ax_in2.set_ylabel(r"$F_B(q)$", fontsize=8.2)
    ax_in2.tick_params(labelsize=8.0)
    ax_in2.grid(True, alpha=0.5)

    fig.suptitle("Ultraviolet Brillouin-Zone Bounds & Nonsingular Strong-Field Soliton-Star Curvature", fontsize=12.2, fontweight="bold")
    out_path = out_dir / "vpft_fig12_uv_bounds_and_cosmology.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate standalone VPFT figures.")
    parser.add_argument("--only", nargs="*", type=int, help="Optional figure numbers (1..12) to regenerate.")
    args = parser.parse_args()
    _setup_style()
    out_dir = ROOT_DIR / "figures" / "vpft"
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        1: make_vpft_fig01,
        2: make_vpft_fig02,
        3: make_vpft_fig03,
        4: make_vpft_fig04,
        5: make_vpft_fig05,
        6: make_vpft_fig06,
        7: make_vpft_fig07,
        8: make_vpft_fig08,
        9: make_vpft_fig09,
        10: make_vpft_fig10,
        11: make_vpft_fig11,
        12: make_vpft_fig12,
    }
    indices = args.only if args.only else sorted(builders)
    for idx in indices:
        p = builders[idx](out_dir)
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
