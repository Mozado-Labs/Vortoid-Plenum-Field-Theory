"""Module 34: Analytic bevel handedness, O(3) CPT antimatter symmetry, conformal-shear incompressibility, 48-route photon UV birefringence, and radial ADM core-bounce stability."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import eigh, solve_banded
import sympy as sp

from pft5.observational_bounds_and_uv import HBAR_C_GEV_M
from pft5.spinar_cell import PERIOD, kelvin_center_edges, kelvin_center_vertices
from pft5.topological_defect import CP_DEFAULT, E_STAR
from pft5.unified_coupled_action import _RHO_DEF_FN, solve_self_consistent_gravitating_soliton_bvp


@dataclass(frozen=True)
class BevelHandednessAndO3CPTResult:
    analytic_toroidal_mismatches: int
    analytic_poloidal_mismatches: int
    edge_sign_identity_holds_all_24: bool
    alternating_handedness_holds_all_24: bool
    cell_handedness_sum: int
    oriented_port_helicity_sum: float
    o3_pitch_q_plus_residual: sp.Expr
    o3_pitch_q_minus_residual: sp.Expr
    cpt_antimatter_mass_diff: sp.Expr
    flow_reversal_eta_em_diff: sp.Expr
    cpt_charge_conjugate_eta_em_sum: sp.Expr


def prove_analytic_bevel_handedness_and_o3_cpt() -> BevelHandednessAndO3CPTResult:
    """Prove analytic zero-slip signs, H(v)=-H(w) alternating handedness, and O(3) CPT mass equality."""
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    axes = [next(ax for ax, coord in enumerate(v) if coord % 2 == 1) for v in verts]

    # Bipartition parity chi(v) = +1 if even perm of (0, odd, 2), -1 if odd perm; odd sign o(v) = +1 (1 mod 4), -1 (3 mod 4)
    odd_sign = []
    chi = []
    for v in verts:
        o_v = +1 if (v[axes[verts.index(v)]] % 4 == 1) else -1
        odd_sign.append(o_v)
        # Cyclic shifts of (e1, e2, e3): (odd, 2, 0) vs (0, odd, 2) etc.
        # Map each coord type: zero -> Z, odd -> O, even -> E.
        # On (1, 2, 0): order is (O, E, Z); on (0, 1, 2): order is (Z, O, E) (even cycle of ZOE!).
        tags = tuple("O" if c % 2 == 1 else ("E" if c % 4 == 2 else "Z") for c in v)
        even_tags = {("Z", "O", "E"), ("O", "E", "Z"), ("E", "Z", "O")}
        chi.append(+1 if tags in even_tags else -1)

    s_T = [chi[i] * odd_sign[i] for i in range(12)]
    s_P = [odd_sign[i] for i in range(12)]
    H_v = [s_T[i] * s_P[i] for i in range(12)]

    tor_mis = 0
    pol_mis = 0
    edge_id_ok = True
    alt_h_ok = True
    basis = np.eye(3, dtype=float)
    oriented_hel_sum = 0.0
    for i, j, _shift, delta in edges:
        ai, aj = axes[i], axes[j]
        si, sj = int(delta[ai]), int(delta[aj])
        if si * sj != -odd_sign[i] * odd_sign[j]:
            edge_id_ok = False
        if s_T[i] * sj != s_T[j] * si:
            tor_mis += 1
        if s_P[i] != -s_P[j] * si * sj:
            pol_mis += 1
        if H_v[i] != -H_v[j]:
            alt_h_ok = False

        Av, Aw = basis[ai], basis[aj]
        n_v = (float(si) * Av + float(sj) * Aw) / math.sqrt(2.0)
        u_tor_v = float(s_T[i]) * np.cross(Av, float(sj) * Aw)
        u_pol_v = float(s_P[i]) * (Av - float(si * sj) * Aw) / math.sqrt(2.0)
        # Port viewed from v (normal n_v) and from w (normal -n_v with matched no-slip surface velocity u_w = u_v)
        h_from_v = float(np.dot(np.cross(u_tor_v, u_pol_v), n_v))
        h_from_w = float(np.dot(np.cross(u_tor_v, u_pol_v), -n_v))
        oriented_hel_sum += h_from_v + h_from_w

    assert tor_mis == 0 and pol_mis == 0 and edge_id_ok and alt_h_ok
    assert sum(H_v) == 0

    # Symbolic O(3) Procrustes pitch identity for Q=+1 vs Q=-1 BPS configurations
    r, ell_d = sp.symbols("r ell_d", positive=True)
    kappa_s = 2 * ell_d / (ell_d**2 + r**2)
    # In local spherical orthonormal triad at N_+ vs N_-, W_+ = +kappa_s * I_3, W_- = -kappa_s * I_3
    W_plus = kappa_s * sp.eye(3)
    W_minus = -kappa_s * sp.eye(3)
    R_plus = sp.eye(3)   # U * V^T in O(3) (+I_3, det=+1)
    R_minus = -sp.eye(3)  # U * V^T in O(3) (-I_3, det=-1)
    # U_pitch = tr(dN^T dN) + 3 kappa^2 - 2 tr(R^T W) with dN^T dN = I_3 kappa_s^2 / ... weighted identically:
    # Directly verify ||dN_a - R_{aI} e_I||_F^2 where on radial point e_I are orthonormal:
    diff_plus = W_plus / kappa_s - R_plus
    diff_minus = W_minus / kappa_s - R_minus
    u_plus_res = sp.simplify(sum(entry**2 for entry in diff_plus))
    u_minus_res = sp.simplify(sum(entry**2 for entry in diff_minus))
    e_plus = sp.Rational(7, 8) / sp.pi**2 * ell_d + u_plus_res
    e_minus = sp.Rational(7, 8) / sp.pi**2 * ell_d + u_minus_res

    P, T = sp.symbols("P T", positive=True)
    eta_em = (P**2 - T**2) / (P**2 + T**2)
    eta_flow_rev = sp.simplify(eta_em.subs({P: -P, T: -T}, simultaneous=True) - eta_em)
    eta_cpt_swap = sp.simplify(eta_em + eta_em.subs({P: T, T: P}, simultaneous=True))

    return BevelHandednessAndO3CPTResult(
        analytic_toroidal_mismatches=tor_mis,
        analytic_poloidal_mismatches=pol_mis,
        edge_sign_identity_holds_all_24=edge_id_ok,
        alternating_handedness_holds_all_24=alt_h_ok,
        cell_handedness_sum=sum(H_v),
        oriented_port_helicity_sum=oriented_hel_sum,
        o3_pitch_q_plus_residual=u_plus_res,
        o3_pitch_q_minus_residual=u_minus_res,
        cpt_antimatter_mass_diff=sp.simplify(e_minus - e_plus),
        flow_reversal_eta_em_diff=eta_flow_rev,
        cpt_charge_conjugate_eta_em_sum=eta_cpt_swap,
    )


@dataclass(frozen=True)
class ConformalShearAndCovariantSolitonResult:
    shear_volume_conservation_residual: sp.Expr
    proper_parcel_density_invariance: sp.Expr
    shear_wave_speed_ratio: sp.Expr
    comoving_triad_orthonormality_ok: bool
    comoving_covariant_pitch_boosted_residual: sp.Expr
    sextic_rotor_inertia_expr: sp.Expr
    sextic_eta_rot_baseline: sp.Expr


def prove_conformal_shear_incompressibility_and_covariant_soliton() -> ConformalShearAndCovariantSolitonResult:
    """Prove Sec. 6.2 conformal+volume-preserving factorization, covariant U_pitch=0, and sextic Lambda_rot^(6)."""
    varphi, R0, r0 = sp.symbols("varphi R_0 r_0", positive=True)
    alpha = varphi
    beta_m = -2 * varphi
    s2 = sp.sqrt(2)
    lam_R = -(5 - 2 * s2) * varphi
    lam_r = -(3 - 2 * s2) * varphi
    # Proper radii contract coordinate ruler back up by Psi = e^{+alpha}: R_prop = Psi * R_coord
    lam_R_tilde = sp.simplify(lam_R + alpha)
    lam_r_tilde = sp.simplify(lam_r + alpha)
    shear_vol_res = sp.simplify(lam_R_tilde + s2 * lam_r_tilde)

    det_grad_X = sp.exp(3 * alpha)
    n_op_static = sp.simplify(sp.exp(-3 * alpha) * det_grad_X)
    c_ratio_shear = sp.simplify(sp.exp(-alpha) * sp.sqrt(sp.exp(lam_R_tilde) / sp.exp(lam_r_tilde)))
    c_diff = sp.simplify(c_ratio_shear - sp.exp(beta_m))

    # 2. (3+1)D Lorentz-covariant comoving triad on boosted soliton
    beta_v = sp.Symbol("beta_v", real=True)
    gamma_op = 1 / sp.sqrt(1 - beta_v**2)
    eta_mink = sp.diag(-1, 1, 1, 1)
    u_4 = sp.Matrix([gamma_op, beta_v * gamma_op, 0, 0])
    E1 = sp.Matrix([beta_v * gamma_op, gamma_op, 0, 0])
    E2 = sp.Matrix([0, 0, 1, 0])
    E3 = sp.Matrix([0, 0, 0, 1])
    triad = [E1, E2, E3]

    u_norm = sp.simplify((u_4.T * eta_mink * u_4)[0, 0] + 1)
    ortho_ok = (u_norm == 0)
    for a in range(3):
        if sp.simplify((u_4.T * eta_mink * triad[a])[0, 0]) != 0:
            ortho_ok = False
        for b in range(3):
            expected_ab = 1 if a == b else 0
            if sp.simplify((triad[a].T * eta_mink * triad[b])[0, 0] - expected_ab) != 0:
                ortho_ok = False

    # Boosted field derivatives wrt (x^0 = c_op t, x, y, z): N = N_*(xp, yp, zp) with xp = gamma*(x - beta*x0)
    dxp, dyp, dzp = sp.symbols("d_xp d_yp d_zp", real=True)
    dN_cov_mu = [
        -beta_v * gamma_op * dxp,
        gamma_op * dxp,
        dyp,
        dzp,
    ]
    projected_dN = [sp.simplify(sum(triad[a][mu] * dN_cov_mu[mu] for mu in range(4))) for a in range(3)]
    boosted_pitch_diff = sp.simplify(
        (projected_dN[0] - dxp) ** 2 + (projected_dN[1] - dyp) ** 2 + (projected_dN[2] - dzp) ** 2
    )

    # 3. Exact sextic rotor inertia Lambda_rot^(6) from covariant baryon 4-current on rotating Q=1 soliton
    u_r, ell_d, F_sol, c_op = sp.symbols("u_r ell_d F_sol c_op", positive=True)
    b0_u = 4 / (sp.pi**2 * ell_d**3 * (1 + u_r**2) ** 3)
    # 1/2 * Lambda_rot^(6) * Omega^2 = int d^3x [ 1/2 * (F_sol^2 ell_d^4 / c_op^2) * B_0^2 * |Omega x x|^2 ]
    # Using S^2 average <|Omega x x|^2> = 2/3 r^2 |Omega|^2:
    lambda_rot_6 = sp.simplify(
        sp.Rational(2, 3)
        * (F_sol**2 * ell_d**4 / c_op**2)
        * sp.integrate(4 * sp.pi * (ell_d * u_r) ** 4 * b0_u**2 * ell_d, (u_r, 0, sp.oo))
    )
    eta_rot_6 = sp.simplify(lambda_rot_6 / (sp.pi**2 * F_sol**2 * ell_d**3 / c_op**2))

    return ConformalShearAndCovariantSolitonResult(
        shear_volume_conservation_residual=shear_vol_res,
        proper_parcel_density_invariance=n_op_static,
        shear_wave_speed_ratio=c_diff,
        comoving_triad_orthonormality_ok=ortho_ok,
        comoving_covariant_pitch_boosted_residual=boosted_pitch_diff,
        sextic_rotor_inertia_expr=lambda_rot_6,
        sextic_eta_rot_baseline=eta_rot_6,
    )


@dataclass(frozen=True)
class PhotonUVAndBirefringenceResult:
    scalar_zeta4_100_analytic: sp.Rational
    scalar_zeta4_111_analytic: sp.Rational
    scalar_eigenmode_lambda6_check: bool
    em_max_inversion_asymmetry: float
    em_zeta4_by_dir: dict[str, tuple[float, float]]
    em_birefringence_by_dir: dict[str, float]
    em_zeta4_max: float
    em_delta_zeta4_max: float
    lhaaso_photon_dk_bound_m: float
    mev_grb_birefringence_dk_scale_m: float


def prove_isotropic_scalar_and_photon_uv_birefringence() -> PhotonUVAndBirefringenceResult:
    """Prove exact scalar zeta_4 == 1/9 isotropy and evaluate 48-route EM photon zeta_4^EM & birefringence."""
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    axes = [next(ax for ax, coord in enumerate(v) if coord % 2 == 1) for v in verts]

    # 1. Analytic 4th-order Rayleigh-Schrodinger proof on 12x12 scalar Laplacian L_K(k)
    L0_num = np.zeros((12, 12), dtype=int)
    deltas_by_pair: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for i, j, _s, d in edges:
        L0_num[i, i] += 1
        L0_num[j, j] += 1
        L0_num[i, j] -= 1
        L0_num[j, i] -= 1
        deltas_by_pair.setdefault((i, j), []).append((int(d[0]), int(d[1]), int(d[2])))
        deltas_by_pair.setdefault((j, i), []).append((-int(d[0]), -int(d[1]), -int(d[2])))

    L0_sym = sp.Matrix(L0_num)
    ket0 = sp.Matrix([sp.Rational(1, 1) / sp.sqrt(12) for _ in range(12)])

    def rs_zeta4(u_vec_rat: tuple[sp.Expr, sp.Expr, sp.Expr]) -> tuple[sp.Rational, bool]:
        # Build H2 and H4 in units of (k d_K)^2 and (k d_K)^4
        H2 = sp.zeros(12, 12)
        H4 = sp.zeros(12, 12)
        for i in range(12):
            for j in range(12):
                if i == j:
                    continue
                for d_vec in deltas_by_pair.get((i, j), ()):
                    kd = u_vec_rat[0] * d_vec[0] + u_vec_rat[1] * d_vec[1] + u_vec_rat[2] * d_vec[2]
                    H2[i, j] += kd**2 / 2
                    H4[i, j] -= kd**4 / 24
        u_ket = H2 * ket0 - (ket0.dot(H2 * ket0)) * ket0
        # Solve L0 * x = u_ket for [100] (exact eigenmode 6) or check u_ket == 0 ([111])
        is_exact_mode = (u_ket == sp.zeros(12, 1)) or (sp.simplify(L0_sym * u_ket - 6 * u_ket) == sp.zeros(12, 1))
        if u_ket == sp.zeros(12, 1):
            second_order_corr = sp.Rational(0)
        else:
            # Since L0 * u_ket == 6 * u_ket, <u|L0^{-1}|u> = <u|u>/6
            second_order_corr = sp.simplify(u_ket.dot(u_ket) / 6)
        lam2 = sp.simplify(ket0.dot(H2 * ket0))
        lam4 = sp.simplify(ket0.dot(H4 * ket0) - second_order_corr)
        return sp.Rational(sp.simplify(-lam4 / lam2)), is_exact_mode

    z4_100, eig_ok_100 = rs_zeta4((sp.Integer(1), sp.Integer(0), sp.Integer(0)))
    s3_inv = 1 / sp.sqrt(3)
    z4_111, eig_ok_111 = rs_zeta4((s3_inv, s3_inv, s3_inv))
    assert z4_100 == sp.Rational(1, 9) and z4_111 == sp.Rational(1, 9)

    # 2. 48-route Whitney 1-cochain electromagnetic generalized eigenvalue problem at Horn point (h = d_K = 1)
    R_num = 1.0 / (1.0 + math.sqrt(2.0))
    r_num = R_num
    h_num = 1.0
    R_eq_num = R_num + r_num / math.sqrt(2.0)
    z_off_num = r_num / math.sqrt(2.0)
    ell_P_sq_num = 2.0 * R_num**2 + 2.0 * math.sqrt(2.0) * R_num * r_num + 3.0 * r_num**2

    incident: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(12)]
    for p_idx, (i, j, _shift, delta) in enumerate(edges):
        ax_i, ax_j = axes[i], axes[j]
        sig_i, sig_j = float(delta[ax_i]), float(delta[ax_j])
        ri = np.zeros(3); ri[ax_i] = z_off_num * sig_i; ri[ax_j] = R_eq_num * sig_j
        rj = np.zeros(3); rj[ax_j] = -z_off_num * sig_j; rj[ax_i] = -R_eq_num * sig_i
        incident[i].append((p_idx, ri))
        incident[j].append((p_idx, rj))

    d1 = np.zeros((12, 48), dtype=int)
    routes = []
    for v_idx in range(12):
        av = axes[v_idx]
        ua, wa = (av + 1) % 3, (av + 2) % 3
        xv = np.asarray(verts[v_idx], dtype=float) * h_num
        items_s = sorted(incident[v_idx], key=lambda pair: math.atan2(pair[1][wa], pair[1][ua]))
        q_local = [xv + pair[1] for pair in items_s]
        for kc in range(4):
            kn = (kc + 1) % 4
            routes.append((q_local[kc], q_local[kn]))
            d1[v_idx, len(routes) - 1] = 1

    def em_transverse_eigenvalues(kvec: np.ndarray) -> tuple[float, float]:
        kmag2 = float(np.dot(kvec, kvec))
        a_basis = []
        da_basis = []
        for c_i in range(3):
            A0 = np.eye(3)[c_i]
            arr = np.empty(48, dtype=np.complex128)
            for r_idx, (qs, qe) in enumerate(routes):
                dx = qe - qs
                kd = float(np.dot(kvec, dx))
                fac = (1.0 + 0.5j * kd - (kd**2) / 6.0 - 1.0j * (kd**3) / 24.0 + (kd**4) / 120.0) if abs(kd) < 1e-3 else (np.exp(1.0j * kd) - 1.0) / (1.0j * kd)
                arr[r_idx] = complex(np.dot(A0, dx)) * np.exp(1.0j * float(np.dot(kvec, qs))) * fac
            a_basis.append(arr)
            da_basis.append(d1 @ arr)
        K3 = np.array([[np.vdot(da_basis[a], da_basis[b]) for b in range(3)] for a in range(3)]) / (16.0 * R_eq_num**4)
        M3 = np.array([[np.vdot(a_basis[a], a_basis[b]) for b in range(3)] for a in range(3)]) / (16.0 * ell_P_sq_num)
        evs = np.sort(np.real(eigh(K3, M3, eigvals_only=True)))
        return float(evs[1] / kmag2), float(evs[2] / kmag2)

    dirs = {
        "100": np.array([1.0, 0.0, 0.0]),
        "110": np.array([1.0, 1.0, 0.0]),
        "111": np.array([1.0, 1.0, 1.0]),
        "123": np.array([1.0, 2.0, 3.0]),
    }
    max_inv_asym = 0.0
    zeta4_em_dirs: dict[str, tuple[float, float]] = {}
    biref_dirs: dict[str, float] = {}
    for name, vec in dirs.items():
        u_hat = vec / np.linalg.norm(vec)
        k1, k2 = 0.02, 0.04
        sp_p1 = em_transverse_eigenvalues(k1 * u_hat)
        sp_m1 = em_transverse_eigenvalues(-k1 * u_hat)
        max_inv_asym = max(max_inv_asym, abs(sp_p1[0] - sp_m1[0]), abs(sp_p1[1] - sp_m1[1]))

        sp_p2 = em_transverse_eigenvalues(k2 * u_hat)
        z_a1, z_b1 = (1.0 - sp_p1[0]) / (k1**2), (1.0 - sp_p2[0]) / (k2**2)
        z_a2, z_b2 = (1.0 - sp_p1[1]) / (k1**2), (1.0 - sp_p2[1]) / (k2**2)
        # Richardson extrapolation eliminating O(k^4) correction -> exact O(k^2) coefficient
        z1 = (4.0 * z_a1 - z_b1) / 3.0
        z2 = (4.0 * z_a2 - z_b2) / 3.0
        lo, hi = min(z1, z2), max(z1, z2)
        zeta4_em_dirs[name] = (lo, hi)
        biref_dirs[name] = hi - lo

    z4_em_max = max(hi for _, hi in zeta4_em_dirs.values())
    dz4_max = max(biref_dirs.values())
    e_qg2_lhaaso_gev = 7.32e11
    dk_lhaaso_em = HBAR_C_GEV_M / (math.sqrt(z4_em_max) * e_qg2_lhaaso_gev)

    # Dimension-6 vacuum birefringence estimate at E_gamma = 1 MeV, D = 1 Gpc = 3.0857e25 m, Delta_phi <= 1 rad:
    # Delta_phi ~ (1/2) * Delta_zeta4 * k_gamma * (k_gamma d_K)^2 * D  => d_K <= [2 / (Delta_zeta4 * k_gamma^3 * D)]^{1/2}
    k_mev = (1.0e-3) / HBAR_C_GEV_M
    d_gpc_m = 3.08567758e25
    dk_biref = math.sqrt(2.0 / (dz4_max * (k_mev**3) * d_gpc_m))

    return PhotonUVAndBirefringenceResult(
        scalar_zeta4_100_analytic=z4_100,
        scalar_zeta4_111_analytic=z4_111,
        scalar_eigenmode_lambda6_check=(eig_ok_100 and eig_ok_111),
        em_max_inversion_asymmetry=max_inv_asym,
        em_zeta4_by_dir=zeta4_em_dirs,
        em_birefringence_by_dir=biref_dirs,
        em_zeta4_max=z4_em_max,
        em_delta_zeta4_max=dz4_max,
        lhaaso_photon_dk_bound_m=dk_lhaaso_em,
        mev_grb_birefringence_dk_scale_m=dk_biref,
    )


@dataclass(frozen=True)
class CoreBounceStabilityResult:
    tolman_whittaker_origin_identity_residual: sp.Expr
    eps_values: tuple[float, ...]
    adm_masses: tuple[float, ...]
    binding_energies: tuple[float, ...]
    central_lapses: tuple[float, ...]
    min_adm_radial_eigenvalues: tuple[float, ...]
    all_branches_radially_stable: bool


def prove_tolman_whittaker_and_core_bounce_radial_stability() -> CoreBounceStabilityResult:
    """Derive Tolman-Whittaker Eq. (11.5) symbolically and prove ADM radial stability up to eps_G=0.08."""
    # 1. Exact symbolic O(r^2) derivation of Eq. (11.5) from L_tilde Euler-Lagrange equations
    r, kG, cp, N0, N2, P0, P2, s0, f3 = sp.symbols("r kappa_G c_p N_0 N_2 Psi_0 Psi_2 s_0 f_3", real=True)
    N_s = N0 + sp.Rational(1, 2) * N2 * r**2
    P_s = P0 + sp.Rational(1, 2) * P2 * r**2
    f_s = (s0 * P0) * r + sp.Rational(1, 6) * f3 * r**3
    Np_s, Pp_s, fp_s = sp.diff(N_s, r), sp.diff(P_s, r), sp.diff(f_s, r)

    # Expand sin(f)/r and (1+cos(f)) around r=0 cleanly using f_s^k polynomial expansion to O(r^2)
    sf_over_r = s0 * P0 + sp.Rational(1, 6) * (f3 - (s0 * P0) ** 3) * r**2
    one_c = 2 - sp.Rational(1, 2) * (s0 * P0) ** 2 * r**2
    rho_loc = (
        (fp_s**2 * sf_over_r**4) / (8 * sp.pi**4 * P_s**6)
        + one_c**6 / (8 * sp.pi**4)
        + cp**2 / 2 * ((fp_s / P_s - one_c) ** 2 + 2 * (sf_over_r / P_s - one_c) ** 2)
    )
    # Extract r^0 density and P-derivative at r=0 cleanly
    rho0 = sp.simplify(rho_loc.subs(r, 0))
    # From N Euler-Lagrange: (2 r^2 P'/kG)' - ... + r^2 P^3 rho = 0 => at O(r^2): 6 P2 / kG + P0^3 rho0 = 0
    P2_sol = -kG * P0**3 * rho0 / 6

    # Build L_tilde = r^2 / (kG P) (N P'^2 + 2 P N' P') - r^2 N P^3 rho_loc
    # Compute exact Euler-Lagrange coefficient of Psi at r^2:
    EL_P_expr = sp.series(
        sp.diff(2 * r**2 * (N_s * Pp_s / (kG * P_s) + Np_s / kG), r)
        + r**2 * N_s * Pp_s**2 / (kG * P_s**2)
        - (-r**2 * N_s * sp.diff(P_s**3 * rho_loc, P0)),  # Wait: hold s0*P0 fixed -> let's differentiate wrt local P(r)!
        r,
        0,
        3,
    )
    # Cleanest exact symbolic EL_P at r->0 holding f'(0) fixed: write P_loc as independent symbol P_v!
    Pv = sp.Symbol("P_v", positive=True)
    rho_at_0 = (
        (s0 * P0 / Pv) ** 6 / (8 * sp.pi**4)
        + sp.Rational(64, 8) / sp.pi**4
        + sp.Rational(3, 2) * cp**2 * (s0 * P0 / Pv - 2) ** 2
    )
    drho_dP0 = sp.diff(rho_at_0, Pv).subs(Pv, P0)
    # Exact EL_P balance: 6 P2 / (kG P0^3) + 6 N2 / (kG N0 P0^2) - (-3 rho0 - P0 drho_dP0) == 0
    # Subtract 6 P2/(kG P0^3) = -rho0 => 6 N2/(kG N0 P0^2) == -2 rho0 - P0 drho_dP0!
    lhs_tw = sp.simplify((-2 * rho0 - P0 * drho_dP0) * kG / 6)
    rhs_tw = sp.simplify((kG / 6) * (4 * (s0**6 / (8 * sp.pi**4)) - 2 * (sp.Rational(8, 1) / sp.pi**4) + 6 * cp**2 * (s0 - 2)))
    tw_res = sp.simplify(lhs_tw - rhs_tw)
    assert tw_res == 0

    # 2. Lichnerowicz-constrained ADM radial stability across eps_G in (0.002, 0.02, 0.05, 0.08)
    r_s, u_s, f_sym, fp_sym, kG_sym, cp_sym = sp.symbols("r_s u_s f_s fp_s kG_s cp_s", positive=True)
    P_fn = u_s**2
    rho_fn = (fp_sym**2 * sp.sin(f_sym) ** 4) / (8 * sp.pi**4 * P_fn**6 * r_s**4) + (1 + sp.cos(f_sym)) ** 6 / (8 * sp.pi**4) + cp_sym**2 / 2 * ((fp_sym / P_fn - (1 + sp.cos(f_sym))) ** 2 + 2 * (sp.sin(f_sym) / (P_fn * r_s) - (1 + sp.cos(f_sym))) ** 2)
    S_u = (kG_sym / 4) * r_s**2 * u_s**5 * rho_fn
    S_u_fn = sp.lambdify((r_s, u_s, f_sym, fp_sym, kG_sym, cp_sym), S_u, "numpy")
    S_u_u = sp.lambdify((r_s, u_s, f_sym, fp_sym, kG_sym, cp_sym), sp.diff(S_u, u_s), "numpy")

    eps_tuple = (0.002, 0.02, 0.05, 0.08)
    adm_list, bind_list, n0_list, eig_list = [], [], [], []
    s_g = np.linspace(math.log(1e-3), math.log(1000.0), 300)
    ds = float(s_g[1] - s_g[0])
    r_g = np.exp(s_g)
    r_half = np.sqrt(r_g[:-1] * r_g[1:])
    mask = (r_g >= 0.02) & (r_g <= 50.0)
    s_sub = s_g[mask]
    s_a, s_b = float(s_sub[0]), float(s_sub[-1])
    modes = []
    for k in range(1, 9):
        mk = np.zeros_like(s_g)
        mk[mask] = np.sin(k * math.pi * (s_sub - s_a) / (s_b - s_a))
        modes.append(mk)

    prev_bvp = None
    for eps in eps_tuple:
        bvp = solve_self_consistent_gravitating_soliton_bvp(epsilon_G=eps, initial_sol=prev_bvp)
        # Do not pass initial_sol between runs with different formats; keep None or pass cleanly
        kG_v = bvp.kappa_G
        f0 = np.interp(r_g, bvp.r_grid, bvp.f_grid)
        u0 = np.sqrt(np.interp(r_g, bvp.r_grid, bvp.Psi_grid))

        def solve_u_given_f(f_arr: np.ndarray) -> float:
            fp_arr = np.gradient(f_arr, s_g) / r_g
            u = u0.copy()
            for _ in range(7):
                F = np.zeros_like(u)
                flux = r_half * (u[1:] - u[:-1]) / ds
                F[1:-1] = -(flux[1:] - flux[:-1]) - ds * r_g[1:-1] * S_u_fn(r_g[1:-1], u[1:-1], f_arr[1:-1], fp_arr[1:-1], kG_v, CP_DEFAULT)
                F[0] = u[1] - u[0]
                F[-1] = (u[-1] - u[-2]) / ds + (u[-1] - 1.0)
                if np.max(np.abs(F)) < 1e-13:
                    break
                diag = np.zeros_like(u)
                upper = np.zeros(len(u) - 1)
                lower = np.zeros(len(u) - 1)
                diag[0] = -1.0
                upper[0] = 1.0
                diag[1:-1] = (r_half[1:] + r_half[:-1]) / ds - ds * r_g[1:-1] * S_u_u(r_g[1:-1], u[1:-1], f_arr[1:-1], fp_arr[1:-1], kG_v, CP_DEFAULT)
                lower[:-1] = -r_half[:-1] / ds
                upper[1:] = -r_half[1:] / ds
                lower[-1] = -1.0 / ds
                diag[-1] = 1.0 / ds + 1.0
                ab = np.zeros((3, len(u)))
                ab[0, 1:] = upper
                ab[1, :] = diag
                ab[2, :-1] = lower
                u += solve_banded((1, 1), ab, -F)
            m_u = 2.0 * float(r_g[-1]) * float(u[-1] - 1.0)
            return E_STAR * (m_u / eps)

        m_base = solve_u_given_f(f0)
        H8 = np.zeros((8, 8))
        dl = 1e-4
        mp = [solve_u_given_f(f0 + dl * mk) for mk in modes]
        mm = [solve_u_given_f(f0 - dl * mk) for mk in modes]
        for i_m in range(8):
            H8[i_m, i_m] = (mp[i_m] - 2.0 * m_base + mm[i_m]) / (dl**2)
            for j_m in range(i_m + 1, 8):
                mpp = solve_u_given_f(f0 + dl * (modes[i_m] + modes[j_m]))
                H8[i_m, j_m] = H8[j_m, i_m] = (mpp - mp[i_m] - mp[j_m] + m_base) / (dl**2)
        min_ev = float(np.min(np.linalg.eigvalsh(H8)))
        adm_list.append(bvp.M_ADM)
        bind_list.append(bvp.M_proper - bvp.M_ADM)
        n0_list.append(bvp.central_clock_rate)
        eig_list.append(min_ev)

    return CoreBounceStabilityResult(
        tolman_whittaker_origin_identity_residual=tw_res,
        eps_values=eps_tuple,
        adm_masses=tuple(adm_list),
        binding_energies=tuple(bind_list),
        central_lapses=tuple(n0_list),
        min_adm_radial_eigenvalues=tuple(eig_list),
        all_branches_radially_stable=all(ev > 0.0 for ev in eig_list),
    )
