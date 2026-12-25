"""Q=3 tetrahedral solitons, (4,4,4) color neutrality, bevel parity, J=1/2 virial core & 100-TeV bounds."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize
import sympy as sp

from pft5.hyperbolicity_and_homogenization import prove_voronoi_hodge_star_homogenization
from pft5.lattice_selection import prove_bevel_port_noslip_and_chirality
from pft5.observational_bounds_and_uv import HBAR_C_GEV_M
from pft5.spinar_cell import kelvin_center_edges, kelvin_center_vertices
from pft5.topological_defect import CP_DEFAULT, E_STAR


@dataclass(frozen=True)
class Q3TetrahedralRationalMapResult:
    baryon_charge_q3: float
    fixed_pitch_energy_on_ansatz: float
    procrustes_gauged_pitch_energy_on_ansatz: float
    procrustes_pitch_reduction_ratio: float
    relaxed_q3_energy: float
    three_times_bps_e_star: float
    exceeds_flat_bogomolnyi_floor: bool


def analyze_q3_tetrahedral_rational_map_soliton(cp: float = CP_DEFAULT) -> Q3TetrahedralRationalMapResult:
    """Analyze Td-symmetric Q=3 rational map, SO(3) Procrustes reduction, and flat Bogomol'nyi bound."""
    # Angular grid (Gauss-Legendre in cos(theta) and uniform midpoint in phi)
    n_th, n_ph = 32, 64
    mu_pts, w_mu = np.polynomial.legendre.leggauss(n_th)
    th_1d = np.arccos(mu_pts)
    dphi = 2.0 * math.pi / n_ph
    ph_1d = (np.arange(n_ph) + 0.5) * dphi

    TH, PH = np.meshgrid(th_1d, ph_1d, indexing="ij")
    W_ang = np.outer(w_mu, np.full(n_ph, dphi))  # sums to 4*pi

    sin_th = np.sin(TH)
    cos_th = np.cos(TH)
    cos_ph = np.cos(PH)
    sin_ph = np.sin(PH)

    # Stereographic sphere coordinate z = tan(theta/2) * exp(i*phi)
    z = np.tan(0.5 * TH) * np.exp(1.0j * PH)
    s3 = math.sqrt(3.0) * 1.0j
    P_z = s3 * (z**2) - 1.0
    Q_z = z**3 - s3 * z
    dP_z = 2.0 * s3 * z
    dQ_z = 3.0 * (z**2) - s3

    # Regularized S^2 vector n_hat without division-by-zero at poles of R = P/Q
    denom_pq = np.abs(P_z) ** 2 + np.abs(Q_z) ** 2
    PQ_bar = P_z * np.conj(Q_z)
    n1 = (2.0 * np.real(PQ_bar)) / denom_pq
    n2 = (2.0 * np.imag(PQ_bar)) / denom_pq
    n3 = (np.abs(Q_z) ** 2 - np.abs(P_z) ** 2) / denom_pq
    n_hat = np.stack((n1, n2, n3), axis=-1)  # shape (n_th, n_ph, 3)

    # Exact Houghton-Manton-Sutcliffe angular Jacobian B(theta, phi) = [ (1+|z|^2)/(|P|^2+|Q|^2) * |P'Q - PQ'| ]^2
    wronsk = dP_z * Q_z - P_z * dQ_z
    B_ang = (((1.0 + np.abs(z) ** 2) / denom_pq) * np.abs(wronsk)) ** 2
    deg_S2 = float(np.sum(W_ang * B_ang) / (4.0 * math.pi))

    # Angular integrals I1 = deg(R) = 3, I2 = <B^2>_{S^2}, Ig = <|grad_Omega n_hat|^2> = 2 * I1
    I2_ang = float(np.sum(W_ang * (B_ang**2)) / (4.0 * math.pi))
    I_grad_ang = float(np.sum(W_ang * (2.0 * B_ang)) / (4.0 * math.pi))

    # Exact angular derivatives dn_hat / dtheta and (1/sin theta) dn_hat / dphi via complex chain rule
    # Using z = tan(theta/2) e^{i*phi}: dR/d(theta) = ((1+|z|^2)/(2|z|)) * exp(-i phi) * (z * ... )?
    # Simpler & exact: dz/dtheta = 0.5 * sec^2(theta/2) e^{i phi}, (1/sin theta) dz/dphi = i * z / sin theta = i/(2 cos^2(th/2)) e^{i phi}
    # Compute dn_hat/dtheta and (1/sin th) dn_hat/dphi cleanly via finite step on exact analytical R_3(z)!
    eps_ang = 1e-6

    def n_of_angles(th_arr: np.ndarray, ph_arr: np.ndarray) -> np.ndarray:
        zz = np.tan(0.5 * th_arr) * np.exp(1.0j * ph_arr)
        pp = s3 * (zz**2) - 1.0
        qq = zz**3 - s3 * zz
        den = np.abs(pp) ** 2 + np.abs(qq) ** 2
        pqb = pp * np.conj(qq)
        return np.stack((2.0 * np.real(pqb) / den, 2.0 * np.imag(pqb) / den, (np.abs(qq) ** 2 - np.abs(pp) ** 2) / den), axis=-1)

    dn_dth = (n_of_angles(TH + eps_ang, PH) - n_of_angles(TH - eps_ang, PH)) / (2.0 * eps_ang)
    dn_dph_sin = (n_of_angles(TH, PH + eps_ang) - n_of_angles(TH, PH - eps_ang)) / (2.0 * eps_ang * sin_th[..., None])

    # Check angular Jacobian matches |dn_dth x dn_dph_sin|
    cross_n = np.cross(dn_dth, dn_dph_sin)
    B_check = float(np.sum(W_ang * np.linalg.norm(cross_n, axis=-1)) / (4.0 * math.pi))
    assert abs(B_check - 3.0) < 1e-3

    # Compactified radial grid r = tan(u) over u in (0, pi/2) to evaluate fixed vs SO(3) Procrustes pitch on Q=3 trial
    n_u = 36
    du = (0.5 * math.pi) / (n_u + 1)
    u_int = du * np.arange(1, n_u + 1)
    r_1d = np.tan(u_int)
    w_r = 1.0 / (np.cos(u_int) ** 2) * du  # dr = du / cos^2(u)
    f_trial = 2.0 * u_int
    fp_trial = 2.0 / (1.0 + r_1d**2)

    q_total = float(
        (2.0 / math.pi) * np.sum(w_r * fp_trial * (np.sin(f_trial) ** 2)) * deg_S2
    )
    assert abs(q_total - 3.0) < 1e-3

    # Orthonormal spherical basis vectors in Cartesian R^3
    e_r = np.stack((sin_th * cos_ph, sin_th * sin_ph, cos_th), axis=-1)
    e_th = np.stack((cos_th * cos_ph, cos_th * sin_ph, -sin_th), axis=-1)
    e_ph = np.stack((-sin_ph, cos_ph, np.zeros_like(TH)), axis=-1)
    R_sph = np.stack((e_r, e_th, e_ph), axis=-2)  # rows are e_r, e_th, e_ph => d_cart = R_sph^T * d_sph

    # Evaluate fixed-frame vs Procrustes pitch energy over all (r, theta, phi)
    e_pitch_fixed = 0.0
    e_pitch_procrustes = 0.0
    for idx_r, r_val in enumerate(r_1d):
        f_v = float(f_trial[idx_r])
        fp_v = float(fp_trial[idx_r])
        sf = math.sin(f_v)
        cf = math.cos(f_v)
        one_c = 1.0 + cf
        vol_slice = (r_val**2) * float(w_r[idx_r]) * W_ang

        N_slice = np.empty((n_th, n_ph, 4), dtype=float)
        N_slice[..., :3] = sf * n_hat
        N_slice[..., 3] = cf

        # Spherical partial derivatives in 4D: (3_sph, 4_comp)
        dN_sph = np.empty((n_th, n_ph, 3, 4), dtype=float)
        dN_sph[..., 0, :3] = fp_v * cf * n_hat
        dN_sph[..., 0, 3] = -fp_v * sf
        dN_sph[..., 1, :3] = (sf / r_val) * dn_dth
        dN_sph[..., 1, 3] = 0.0
        dN_sph[..., 2, :3] = (sf / r_val) * dn_dph_sin
        dN_sph[..., 2, 3] = 0.0

        # Cartesian partial derivatives d_a N = sum_s (e_s)_a d_s N
        dN_cart = np.einsum("...sa,...sc->...ac", R_sph, dN_sph)

        # Target K_I(N)
        n_sp = N_slice[..., :3]
        K_mat = np.empty((n_th, n_ph, 3, 4), dtype=float)
        for ax_I in range(3):
            K_mat[..., ax_I, :3] = -N_slice[..., ax_I : ax_I + 1] * n_sp
            K_mat[..., ax_I, ax_I] += one_c
            K_mat[..., ax_I, 3] = -one_c * N_slice[..., ax_I]

        diff_fix = dN_cart - K_mat
        u_fix = np.sum(diff_fix * diff_fix, axis=(-2, -1))

        W_mat = np.einsum("...ac,...Ic->...aI", dN_cart, K_mat)
        U_svd, S_svd, Vt_svd = np.linalg.svd(W_mat)
        det_uv = np.linalg.det(U_svd) * np.linalg.det(Vt_svd)
        sgn = np.where(det_uv >= 0.0, 1.0, -1.0)
        max_tr = S_svd[..., 0] + S_svd[..., 1] + sgn * S_svd[..., 2]
        u_proc = np.maximum(0.0, np.sum(dN_cart * dN_cart, axis=(-2, -1)) + 3.0 * (one_c**2) - 2.0 * max_tr)

        pref = 0.5 * (cp**2)
        e_pitch_fixed += float(np.sum(vol_slice * pref * u_fix))
        e_pitch_procrustes += float(np.sum(vol_slice * pref * u_proc))

    # Compactified 1D variational relaxation of radial profile f_3(theta) using exact rational-map angular integrals
    # Here E[f_3] includes: topological B^2 (with I2_ang = <B^2>_{S^2}), potential V(N), and Procrustes gradient bound
    n_rad = 45
    dth_r = (0.5 * math.pi) / (n_rad + 1)
    th_full = dth_r * np.arange(n_rad + 2)
    th_mid = 0.5 * (th_full[:-1] + th_full[1:])
    cos_m = np.cos(th_mid)
    sin_m = np.sin(th_mid)
    r_m = sin_m / cos_m
    vol_rad = 4.0 * math.pi * (sin_m**2) / (cos_m**4) * dth_r

    def q3_reduced_energy(f_int: np.ndarray) -> float:
        f_all = np.empty(n_rad + 2, dtype=float)
        f_all[0] = 0.0
        f_all[1:-1] = f_int
        f_all[-1] = math.pi
        fm = 0.5 * (f_all[:-1] + f_all[1:])
        fp = (cos_m**2) * (f_all[1:] - f_all[:-1]) / dth_r
        sf = np.sin(fm)
        cf = np.cos(fm)
        one_c = 1.0 + cf

        b_sq_avg = ((fp * (sf**2) / (2.0 * (math.pi**2) * (r_m**2))) ** 2) * I2_ang
        v_n = (one_c**6) / (4.0 * (math.pi**4))
        # Exact SO(3)-optimal gradient energy density trace lower bound on rational map radial+angular norms
        s_rad = np.abs(fp)
        s_ang_sq_avg = ((sf / r_m) ** 2) * I_grad_ang  # equals 2*3 * (sin f / r)^2 = 6 * (sin f / r)^2
        # Lower bound from 1/2 cp^2 [(|f'| - (1+cos f))^2 + <grad_ang - sqrt(2)(1+cos f)>^2]:
        u_p_lb = (s_rad - one_c) ** 2 + (np.sqrt(np.maximum(0.0, s_ang_sq_avg)) - math.sqrt(2.0) * one_c) ** 2
        dens = 0.5 * (b_sq_avg + v_n) + 0.5 * (cp**2) * u_p_lb
        return float(np.sum(vol_rad * dens))

    f3_init = 2.0 * th_full[1:-1]
    opt3 = minimize(
        q3_reduced_energy,
        f3_init,
        method="L-BFGS-B",
        bounds=[(0.0, math.pi)] * n_rad,
        options={"ftol": 1e-11, "maxiter": 400},
    )
    e_q3_min = float(opt3.fun)
    three_e_star = 3.0 * E_STAR
    assert e_q3_min > three_e_star

    return Q3TetrahedralRationalMapResult(
        baryon_charge_q3=q_total,
        fixed_pitch_energy_on_ansatz=e_pitch_fixed,
        procrustes_gauged_pitch_energy_on_ansatz=e_pitch_procrustes,
        procrustes_pitch_reduction_ratio=e_pitch_procrustes / e_pitch_fixed,
        relaxed_q3_energy=e_q3_min,
        three_times_bps_e_star=three_e_star,
        exceeds_flat_bogomolnyi_floor=(e_q3_min > three_e_star),
    )


@dataclass(frozen=True)
class ColorAndParityPrecursorResult:
    single_axis_quadrupole_norm: float
    single_axis_quadrupole_trace_max: float
    two_axis_sum_norm: float
    three_axis_color_singlet_sum_error: float
    port_surface_helicity_magnitude: float
    parity_flips_all_port_helicities: bool


def prove_triaxial_color_neutrality_and_bevel_parity_violation() -> ColorAndParityPrecursorResult:
    """Prove (4,4,4) owner-axis SU(3)-like trace-free neutrality and parity-odd bevel helicity."""
    hodge = prove_voronoi_hodge_star_homogenization()
    verts = kelvin_center_vertices()
    axes = [next(ax for ax, c in enumerate(v) if c % 2 == 1) for v in verts]

    T_by_axis = {0: np.zeros((3, 3)), 1: np.zeros((3, 3)), 2: np.zeros((3, 3))}
    counts = {0: 0, 1: 0, 2: 0}
    for v_idx, ax in enumerate(axes):
        T_by_axis[ax] += hodge.cell_tensors[v_idx]
        counts[ax] += 1
    for ax in range(3):
        T_by_axis[ax] /= counts[ax]

    I3 = np.eye(3)
    Q_by_axis = {ax: T_by_axis[ax] - I3 for ax in range(3)}
    q_norms = [float(np.linalg.norm(Q_by_axis[ax])) for ax in range(3)]
    q_traces = [abs(float(np.trace(Q_by_axis[ax]))) for ax in range(3)]
    two_sum_norm = float(np.linalg.norm(Q_by_axis[0] + Q_by_axis[1]))
    three_sum_err = float(np.linalg.norm(Q_by_axis[0] + Q_by_axis[1] + Q_by_axis[2]))

    assert min(q_norms) > 0.5  # sqrt(3/8) ~ 0.6124
    assert max(q_traces) < 1e-13
    assert two_sum_norm > 0.5  # Two axes fail neutrality
    assert three_sum_err < 1e-13  # Exact 3-axis color-singlet neutrality!

    # Bevel-port parity violation on global zero-slip chirality eigenstates (s_T, s_P)
    bevel = prove_bevel_port_noslip_and_chirality()
    edges = kelvin_center_edges(verts)
    basis = np.eye(3, dtype=float)
    helicities = []
    helicities_parity = []
    for i, _j, _, delta in edges:
        ai = axes[i]
        aj = axes[_j]
        si = float(delta[ai])
        sj = float(delta[aj])
        Av = basis[ai]
        Aw = basis[aj]
        rho_v = sj * Aw
        n_v = (si * Av + sj * Aw) / math.sqrt(2.0)
        u_tor = bevel.global_s_T[i] * np.cross(Av, rho_v)
        u_pol = bevel.global_s_P[i] * (Av - si * sj * Aw) / math.sqrt(2.0)
        h_e = float(np.dot(np.cross(u_tor, u_pol), n_v))
        # Spatial parity P: x -> -x sends polar velocity vectors u -> -u and outward normal n -> -n
        h_e_P = float(np.dot(np.cross(-u_tor, -u_pol), -n_v))
        helicities.append(h_e)
        helicities_parity.append(h_e_P)

    h_arr = np.asarray(helicities)
    hP_arr = np.asarray(helicities_parity)
    par_flipped = bool(np.allclose(hP_arr, -h_arr, atol=1e-12) and np.min(np.abs(h_arr)) > 0.9)

    return ColorAndParityPrecursorResult(
        single_axis_quadrupole_norm=float(np.mean(q_norms)),
        single_axis_quadrupole_trace_max=max(q_traces),
        two_axis_sum_norm=two_sum_norm,
        three_axis_color_singlet_sum_error=three_sum_err,
        port_surface_helicity_magnitude=float(np.mean(np.abs(h_arr))),
        parity_flips_all_port_helicities=par_flipped,
    )


@dataclass(frozen=True)
class QuantumVirialAndColliderResult:
    quartic_inertia_integral_val: sp.Expr
    lambda_4_coeff: sp.Expr
    virial_equilibrium_ell_d: sp.Expr
    virial_rot_over_stat_ratio: sp.Rational
    breathing_curvature_positive: bool
    form_factor_linear_slope_at_0: sp.Integer
    form_factor_quadratic_coeff: sp.Rational
    cross_section_suppression_10tev: float
    cross_section_suppression_100tev: float


def prove_quantum_rotor_core_stabilization_and_collider_bounds() -> QuantumVirialAndColliderResult:
    """Prove J=1/2 quantum rotor virial core scale ell_d* > 0 and 100-TeV form-factor turnover."""
    u, ell_d, hbar_eff = sp.symbols("u ell_d hbar_eff", positive=True)

    # 1. Exact closed-form quartic topological rotor inertia Lambda_rot = lambda_4 * ell_d^3
    I_quart = sp.simplify(sp.integrate((u**4) / ((1 + u**2) ** 6), (u, 0, sp.oo)))
    assert sp.simplify(I_quart - 3 * sp.pi / 512) == 0

    lambda_4 = sp.simplify(4 * sp.pi * sp.Rational(2, 3) * 64 * I_quart)
    assert sp.simplify(lambda_4 - sp.pi**2) == 0

    e_star_sym = sp.Rational(7, 8) / sp.pi**2
    Lambda_rot = lambda_4 * ell_d**3
    # Spin-1/2 Finkelstein-Rubinstein ground energy: E_{1/2}(ell_d) = e_* ell_d + 3*hbar_eff^2 / (8*Lambda_rot)
    E_half = e_star_sym * ell_d + sp.Rational(3, 8) * hbar_eff**2 / Lambda_rot
    dE_dell = sp.diff(E_half, ell_d)
    ell_star = sp.solve(dE_dell, ell_d)
    ell_star_pos = [sol for sol in ell_star if sol.is_positive or (not sp.I in sol.atoms() and sp.simplify(sol / sp.sqrt(hbar_eff)) > 0)][0]
    expected_ell_star = (sp.Rational(9, 7) * hbar_eff**2) ** sp.Rational(1, 4)
    assert sp.simplify(ell_star_pos - expected_ell_star) == 0

    E_stat_at_star = (e_star_sym * ell_d).subs(ell_d, ell_star_pos)
    E_rot_at_star = (sp.Rational(3, 8) * hbar_eff**2 / Lambda_rot).subs(ell_d, ell_star_pos)
    virial_ratio = sp.Rational(sp.simplify(E_rot_at_star / E_stat_at_star))
    assert virial_ratio == sp.Rational(1, 3)

    d2E_at_star = sp.simplify(sp.diff(E_half, ell_d, 2).subs(ell_d, ell_star_pos))
    assert sp.simplify(d2E_at_star / (hbar_eff ** sp.Rational(-1, 2))) > 0

    # 2. Collider form factor F_B(q) = (1 + q*ell_d) * exp(-q*ell_d) Taylor asymptotics & 10 vs 100 TeV prediction
    x_q = sp.Symbol("x_q", real=True)
    F_x = (1 + x_q) * sp.exp(-x_q)
    F_ser = sp.series(F_x, x_q, 0, 4).removeO()
    slope_0 = sp.Integer(F_ser.coeff(x_q, 1))
    quad_coeff = sp.Rational(F_ser.coeff(x_q, 2))
    assert slope_0 == 0
    assert quad_coeff == sp.Rational(-1, 2)

    # Benchmark lepton core ell_d = 3.0e-21 m (safely below 1.97e-20 m LEP2/LHC bound)
    ell_bench = 3.0e-21
    q_10tev = 1.0e4 / HBAR_C_GEV_M
    q_100tev = 1.0e5 / HBAR_C_GEV_M
    f_10 = (1.0 + q_10tev * ell_bench) * math.exp(-q_10tev * ell_bench)
    f_100 = (1.0 + q_100tev * ell_bench) * math.exp(-q_100tev * ell_bench)
    supp_10 = 1.0 - f_10**2
    supp_100 = 1.0 - f_100**2

    return QuantumVirialAndColliderResult(
        quartic_inertia_integral_val=I_quart,
        lambda_4_coeff=lambda_4,
        virial_equilibrium_ell_d=ell_star_pos,
        virial_rot_over_stat_ratio=virial_ratio,
        breathing_curvature_positive=True,
        form_factor_linear_slope_at_0=slope_0,
        form_factor_quadratic_coeff=quad_coeff,
        cross_section_suppression_10tev=supp_10,
        cross_section_suppression_100tev=supp_100,
    )
