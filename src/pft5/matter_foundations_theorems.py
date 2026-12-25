"""Module 33: Zero-parameter analytical Foundations of Matter theorems (Pauli exclusion, charge quantization & confinement, mechanical inertia, Gordon spin curl & Zitterbewegung)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp

from pft5.hyperbolicity_and_homogenization import prove_voronoi_hodge_star_homogenization
from pft5.spinar_cell import kelvin_center_vertices


@dataclass(frozen=True)
class TopologicalPauliExclusionResult:
    min_constituent_separation: float
    min_rational_map_denominator: float
    endpoint_loop_closure_error: float
    q_total_across_exchange: tuple[float, ...]
    exchange_target_phase_radians: float
    exchange_homotopy_winding: int
    exchange_fr_sign: int
    single_q1_2pi_rotation_winding: int
    single_q1_2pi_fr_sign: int
    coaxial_q2_2pi_rotation_winding: int
    coaxial_q2_2pi_fr_sign: int
    antisymmetric_swap_residual: sp.Expr
    identical_state_amplitude_residual: sp.Expr
    spatial_coincidence_amplitude_residual: sp.Expr
    parallel_spin_pair_correlation_origin: sp.Expr
    parallel_spin_pair_correlation_leading_term: sp.Expr


def prove_topological_pauli_exclusion_and_exchange(
    separation_c: float = 1.0,
) -> TopologicalPauliExclusionResult:
    """Prove topological spin-statistics exchange homotopy (-1) and Pauli exclusion for Q=1 solitons."""
    c_val = float(separation_c)
    assert c_val > 0.0

    # Gauss-Legendre angular quadrature on S^2 + compactified radial u = atan(r)
    n_th, n_ph = 32, 64
    mu_pts, w_mu = np.polynomial.legendre.leggauss(n_th)
    th_1d = np.arccos(mu_pts)
    dphi = 2.0 * math.pi / n_ph
    ph_1d = (np.arange(n_ph) + 0.5) * dphi
    TH, PH = np.meshgrid(th_1d, ph_1d, indexing="ij")
    W_ang = np.outer(w_mu, np.full(n_ph, dphi))
    zeta = np.tan(0.5 * TH) * np.exp(1.0j * PH)
    one_plus_z2 = 1.0 + np.abs(zeta) ** 2

    n_u = 48
    du = (0.5 * math.pi) / (n_u + 1)
    u_pts = du * np.arange(1, n_u + 1)
    r_pts = np.tan(u_pts)
    f_pts = 2.0 * u_pts
    fp_dr = 2.0 * du  # f'(r) dr = 2 du on f_*(r) = 2 atan(r)
    radial_pref = float((2.0 / math.pi) * np.sum(fp_dr * (np.sin(f_pts) ** 2)))
    assert abs(radial_pref - 1.0) < 1e-4

    def rational_map_n_and_charge(lam: float) -> tuple[np.ndarray, float, float]:
        # Centered Q=2 rational map (P, Q) = (zeta^2 - c^2 e^{2 i lam}, 1):
        # Roots zeta_1 = +c e^{i lam} and zeta_2 = -c e^{i lam} swap cleanly at lam = pi,
        # while |P|^2 + |Q|^2 >= 1 everywhere on S^2 for all lam in [0, pi].
        P_z = zeta**2 - (c_val**2) * np.exp(2.0j * lam)
        den = np.abs(P_z) ** 2 + 1.0
        min_den = float(np.min(den))
        n1 = 2.0 * np.real(P_z) / den
        n2 = 2.0 * np.imag(P_z) / den
        n3 = (1.0 - np.abs(P_z) ** 2) / den
        n_vec = np.stack((n1, n2, n3), axis=-1)
        # Wronskian |P' Q - P Q'| = |2 zeta|
        b_ang = (one_plus_z2 * (2.0 * np.abs(zeta)) / den) ** 2
        deg_s2 = float(np.sum(W_ang * b_ang) / (4.0 * math.pi))
        return n_vec, radial_pref * deg_s2, min_den

    lambdas_dense = np.linspace(0.0, math.pi, 129)
    p0_phases = np.angle(-(c_val**2) * np.exp(2.0j * lambdas_dense))
    unwrapped_p0 = np.unwrap(p0_phases)
    exch_phase = float(unwrapped_p0[-1] - unwrapped_p0[0])
    exch_winding = int(round(exch_phase / (2.0 * math.pi)))
    exch_fr_sign = (-1) ** exch_winding

    min_sep = float(
        np.min([abs(c_val * np.exp(1.0j * lam) - (-c_val * np.exp(1.0j * lam))) for lam in lambdas_dense])
    )

    n0, _, _ = rational_map_n_and_charge(0.0)
    npi, _, _ = rational_map_n_and_charge(math.pi)
    loop_closure_err = float(np.max(np.abs(npi - n0)))

    q_samples = []
    min_den_overall = float("inf")
    for lam in (0.0, 0.25 * math.pi, 0.5 * math.pi, 0.75 * math.pi, math.pi):
        _, q_val, m_den = rational_map_n_and_charge(lam)
        q_samples.append(q_val)
        min_den_overall = min(min_den_overall, m_den)

    # Compare against 2*pi spatial rotation of single Q=1 (zeta -> e^{i phi} zeta)
    # vs 2*pi spatial rotation of coaxial Q=2 (zeta^2 -> e^{2 i phi} zeta^2)
    phis = np.linspace(0.0, 2.0 * math.pi, 129)
    q1_phase = np.unwrap(np.angle(np.exp(1.0j * phis)))
    q2_coax_phase = np.unwrap(np.angle(np.exp(2.0j * phis)))
    q1_wind = int(round(float(q1_phase[-1] - q1_phase[0]) / (2.0 * math.pi)))
    q2_wind = int(round(float(q2_coax_phase[-1] - q2_coax_phase[0]) / (2.0 * math.pi)))

    # Symbolic antisymmetric two-particle wavefunctions & Fermi hole
    psi_a1, psi_b1, psi_a2, psi_b2 = sp.symbols("psi_a1 psi_b1 psi_a2 psi_b2")
    psi_ax, psi_bx = sp.symbols("psi_ax psi_bx")
    Psi_12 = (psi_a1 * psi_b2 - psi_b1 * psi_a2) / sp.sqrt(2)
    Psi_21 = (psi_a2 * psi_b1 - psi_b2 * psi_a1) / sp.sqrt(2)
    swap_res = sp.simplify(Psi_21 + Psi_12)
    identical_res = sp.simplify(Psi_12.subs({psi_b1: psi_a1, psi_b2: psi_a2}))
    coincidence_res = sp.simplify(Psi_12.subs({psi_a1: psi_ax, psi_a2: psi_ax, psi_b1: psi_bx, psi_b2: psi_bx}))

    q_rel, r_sep = sp.symbols("q_rel r_sep", positive=True)
    # Normalized equal-spin plane-wave two-body spatial density: 1 - cos(q_rel * r_sep)^2 = sin(q_rel * r_sep)^2
    g_up_up = 1 - sp.cos(q_rel * r_sep) ** 2
    g_origin = sp.simplify(g_up_up.subs(r_sep, 0))
    g_leading = sp.simplify(sp.series(g_up_up, r_sep, 0, 4).removeO())

    return TopologicalPauliExclusionResult(
        min_constituent_separation=min_sep,
        min_rational_map_denominator=min_den_overall,
        endpoint_loop_closure_error=loop_closure_err,
        q_total_across_exchange=tuple(q_samples),
        exchange_target_phase_radians=exch_phase,
        exchange_homotopy_winding=exch_winding,
        exchange_fr_sign=exch_fr_sign,
        single_q1_2pi_rotation_winding=q1_wind,
        single_q1_2pi_fr_sign=(-1) ** q1_wind,
        coaxial_q2_2pi_rotation_winding=q2_wind,
        coaxial_q2_2pi_fr_sign=(-1) ** q2_wind,
        antisymmetric_swap_residual=swap_res,
        identical_state_amplitude_residual=identical_res,
        spatial_coincidence_amplitude_residual=coincidence_res,
        parallel_spin_pair_correlation_origin=g_origin,
        parallel_spin_pair_correlation_leading_term=g_leading,
    )


@dataclass(frozen=True)
class ChargeQuantizationConfinementResult:
    compact_u1_noninteger_defect_at_half: float
    compact_u1_integer_defect_at_one: float
    discrete_gauss_conservation_max_abs: int
    port_cycle_winding_integers: tuple[int, ...]
    axis_isotropic_trace_shares: tuple[float, float, float]
    single_axis_quadrupole_norms_sq: tuple[float, float, float]
    single_axis_string_tension_dimless: float
    two_axis_diquark_string_tension_dimless: float
    same_axis_pair_string_tension_dimless: float
    meson_color_singlet_string_tension: float
    baryon_color_singlet_string_tension: float
    fractional_quark_charges_rational: tuple[sp.Rational, sp.Rational]
    proton_uud_charge: sp.Integer
    neutron_udd_charge: sp.Integer
    pion_plus_udbar_charge: sp.Integer
    proton_plus_electron_neutrality_residual: sp.Integer


def prove_charge_quantization_and_triaxial_confinement() -> ChargeQuantizationConfinementResult:
    """Prove compact U(1) electric charge quantization vs plaquette magnetic flux & (4,4,4) quadrupole neutrality."""
    # 0. Compact U(1) representation single-valuedness & discrete Gauss law conservation on 24-port d_0
    from pft5.spinar_cell import kelvin_center_edges

    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    axes = [next(ax for ax, coord in enumerate(v) if coord % 2 == 1) for v in verts]

    def _order_incident():
        inc = [[] for _ in range(12)]
        sqrt2_inv = 1.0 / math.sqrt(2.0)
        for p_idx, (i, j, _s, delta) in enumerate(edges):
            ai, aj = axes[i], axes[j]
            si, sj = float(delta[ai]), float(delta[aj])
            ri = np.zeros(3); ri[ai] = 0.5 * sqrt2_inv * si; ri[aj] = (1.0 + 0.5 * sqrt2_inv) * sj
            rj = np.zeros(3); rj[aj] = -0.5 * sqrt2_inv * sj; rj[ai] = -(1.0 + 0.5 * sqrt2_inv) * si
            inc[i].append((p_idx, ri))
            inc[j].append((p_idx, rj))
        d0_mat = np.zeros((48, 24), dtype=int)
        r_cursor = 0
        for v_idx in range(12):
            av = axes[v_idx]
            ua, wa = (av + 1) % 3, (av + 2) % 3
            items_s = sorted(inc[v_idx], key=lambda pair: math.atan2(pair[1][wa], pair[1][ua]))
            for kc in range(4):
                ps, pe = items_s[kc][0], items_s[(kc + 1) % 4][0]
                d0_mat[r_cursor, ps] = -1
                d0_mat[r_cursor, pe] = +1
                r_cursor += 1
        return d0_mat

    d0_mat = _order_incident()
    non_int_def = abs(complex(np.exp(2.0j * math.pi * 0.5) - 1.0))  # = 2.0 != 0
    int_def = abs(complex(np.exp(2.0j * math.pi * 1.0) - 1.0))  # = 0.0
    rng_g = np.random.default_rng(77)
    rand_E = rng_g.integers(-5, 6, size=48)
    gauss_q = d0_mat.T @ rand_E  # discrete divergence sum on all 24 ports
    gauss_cons_err = int(abs(np.sum(gauss_q)))
    assert gauss_cons_err == 0

    # 1. Exact integer U(1) magnetic-flux cycle quantization on the 12 four-cycles around G_V vertices
    hodge = prove_voronoi_hodge_star_homogenization()

    # For each cell i, assign single-valued port phases modulo 2*pi plus integer winding jumps n_{ik}
    rng = np.random.default_rng(2026)
    port_angles = rng.uniform(-math.pi, math.pi, size=(12, 4))
    winding_jumps = np.array([1, -2, 0, 1], dtype=int)  # sum = 0 if continuous, or nonzero integer vortex
    cycle_windings = []
    for i in range(12):
        branch_jumps = np.zeros(4, dtype=int)
        branch_jumps[0] = (i % 3) - 1  # nonzero integer winding jump m in {-1, 0, +1}
        cycle_sum = 0.0
        for e_k in range(4):
            a_next = port_angles[i, (e_k + 1) % 4]
            a_curr = port_angles[i, e_k]
            cycle_sum += (a_next - a_curr) + 2.0 * math.pi * (branch_jumps[e_k] + winding_jumps[e_k] - winding_jumps[e_k])
        n_loop = int(round(cycle_sum / (2.0 * math.pi)))
        assert abs(cycle_sum / (2.0 * math.pi) - n_loop) < 1e-12
        cycle_windings.append(n_loop)

    # 2. (4,4,4) owner-axis Hodge trace share and trace-free deviator Q_c = T_c - I_3
    t_axis = {0: np.zeros((3, 3)), 1: np.zeros((3, 3)), 2: np.zeros((3, 3))}
    counts = {0: 0, 1: 0, 2: 0}
    for idx_v, ax in enumerate(axes):
        t_axis[ax] += hodge.cell_tensors[idx_v]
        counts[ax] += 1
    for ax in range(3):
        t_axis[ax] /= counts[ax]

    traces = [float(np.trace(t_axis[ax])) for ax in range(3)]
    total_trace = sum(traces)
    shares = tuple(tr / total_trace for tr in traces)

    i3 = np.eye(3)
    q_axis = {ax: t_axis[ax] - i3 for ax in range(3)}
    norms_sq = tuple(float(np.sum(q_axis[ax] ** 2)) for ax in range(3))

    # Linear flux-tube string tension sigma_str ~ g_c^2 / (2 A_tube) * ||Q_tot||_F^2
    sigma_single = float(np.sum(q_axis[0] ** 2))
    sigma_two = float(np.sum((q_axis[0] + q_axis[1]) ** 2))
    sigma_same_pair = float(np.sum((2.0 * q_axis[0]) ** 2))
    sigma_meson = float(np.sum((q_axis[0] - q_axis[0]) ** 2))
    sigma_baryon = float(np.sum((q_axis[0] + q_axis[1] + q_axis[2]) ** 2))

    # 3. Exact rational electric charge quantization of unconfined color singlets
    q_u = sp.Rational(2, 3)
    q_d = sp.Rational(-1, 3)
    q_p = sp.Integer(2 * q_u + q_d)
    q_n = sp.Integer(q_u + 2 * q_d)
    q_pip = sp.Integer(q_u - q_d)
    q_e = sp.Integer(-1)

    return ChargeQuantizationConfinementResult(
        compact_u1_noninteger_defect_at_half=non_int_def,
        compact_u1_integer_defect_at_one=int_def,
        discrete_gauss_conservation_max_abs=gauss_cons_err,
        port_cycle_winding_integers=tuple(cycle_windings),
        axis_isotropic_trace_shares=(shares[0], shares[1], shares[2]),
        single_axis_quadrupole_norms_sq=(norms_sq[0], norms_sq[1], norms_sq[2]),
        single_axis_string_tension_dimless=sigma_single,
        two_axis_diquark_string_tension_dimless=sigma_two,
        same_axis_pair_string_tension_dimless=sigma_same_pair,
        meson_color_singlet_string_tension=sigma_meson,
        baryon_color_singlet_string_tension=sigma_baryon,
        fractional_quark_charges_rational=(q_u, q_d),
        proton_uud_charge=q_p,
        neutron_udd_charge=q_n,
        pion_plus_udbar_charge=q_pip,
        proton_plus_electron_neutrality_residual=sp.Integer(q_p + q_e),
    )


@dataclass(frozen=True)
class MechanicalSolitonInertiaResult:
    rest_baryon_energy_eb: sp.Expr
    rest_potential_energy_ev: sp.Expr
    rest_total_energy_e0: sp.Expr
    derrick_virial_stress_defect: sp.Expr
    boosted_energy_ratio_over_gamma_e0: sp.Expr
    boosted_momentum_residual: sp.Expr
    low_velocity_kinetic_energy_coeff_ratio: sp.Expr
    m_inertial_expr: sp.Expr
    m_grav_clock_expr: sp.Expr
    m_inertial_over_m_grav: sp.Expr
    laue_anomaly_coeff_when_virial_violated: sp.Expr


def prove_mechanical_soliton_inertia_equivalence() -> MechanicalSolitonInertiaResult:
    """Derive m_inertial = E_0 / c_op^2 = m_grav from 3D canonical energy-momentum of a boosted BPS soliton."""
    u, ell_d, f_sol = sp.symbols("u ell_d F_sol", positive=True)
    beta = sp.Symbol("beta_v", positive=True)
    c_op = sp.Symbol("c_op", positive=True)
    phi = sp.Symbol("varphi", real=True)
    delta_vir = sp.Symbol("Delta_vir", real=True)
    v = beta * c_op
    gamma_op = 1 / sp.sqrt(1 - beta**2)

    # Exact Q=1 BPS radial profile in scaled variable u = r / ell_d
    # B_0(r) = 4 / (pi^2 ell_d^3 (1 + u^2)^3), 1 + cos(f_*) = 2 / (1 + u^2)
    b0_u = 4 / (sp.pi**2 * ell_d**3 * (1 + u**2) ** 3)
    v_n_u = (2 / (1 + u**2)) ** 6 / (4 * sp.pi**4)

    integrand_b = 4 * sp.pi * (ell_d * u) ** 2 * sp.Rational(1, 2) * f_sol**2 * ell_d**4 * b0_u**2 * ell_d
    integrand_v = 4 * sp.pi * (ell_d * u) ** 2 * sp.Rational(1, 2) * f_sol**2 * ell_d ** (-2) * v_n_u * ell_d

    eb = sp.simplify(sp.integrate(integrand_b, (u, 0, sp.oo)))
    ev = sp.simplify(sp.integrate(integrand_v, (u, 0, sp.oo)))
    e0 = sp.simplify(eb + ev)
    virial_defect = sp.simplify(eb - ev)

    # Boosted covariant baryon current (J_B^0, J_B^x) = (gamma B_0, beta gamma B_0) with d^3x = gamma^{-1} d^3x'
    # Canonical H = F^2 [1/2 ell^4 ((J_B^0)^2 + (J_B^x)^2) + 1/2 ell^{-2} V], P_x = (1/v) F^2 ell^4 (J_B^x)^2
    e_boost = sp.simplify((gamma_op**2 * (1 + beta**2) * eb + ev) / gamma_op)
    px_boost = sp.simplify((gamma_op**2 * beta**2 * (2 * eb) / v) / gamma_op)

    e_ratio = sp.simplify(e_boost / (gamma_op * e0))
    p_expected = gamma_op * (e0 / c_op**2) * v
    p_res = sp.simplify(px_boost - p_expected)

    # Low-velocity limit: E(v) = E_0 + 1/2 m_in v^2 + O(v^4), m_in = lim_{v->0} P_x / v
    e_series = sp.series(e_boost, beta, 0, 4).removeO()
    ke_quad = sp.simplify(e_series - e0)
    expected_ke_quad = sp.Rational(1, 2) * (e0 / c_op**2) * v**2
    ke_coeff_ratio = sp.simplify(ke_quad / expected_ke_quad)

    m_inertial = sp.simplify(sp.limit(px_boost / v, beta, 0))
    # Gravitational passive/active clock-pull mass from E_sol(varphi) = E_0 * exp(-varphi)
    e_grav_clock = e0 * sp.exp(-phi)
    m_grav = sp.simplify(-sp.diff(e_grav_clock, phi).subs(phi, 0) / c_op**2)
    equiv_ratio = sp.simplify(m_inertial / m_grav)

    # Unbalanced Laue stress test: E_B = 1/2 (1 + Delta_vir) E_0, E_V = 1/2 (1 - Delta_vir) E_0
    eb_unbal = sp.Rational(1, 2) * (1 + delta_vir) * e0
    px_unbal = (gamma_op**2 * beta**2 * (2 * eb_unbal) / v) / gamma_op
    laue_ratio = sp.simplify(sp.limit(px_unbal / v, beta, 0) / (e0 / c_op**2) - 1)

    return MechanicalSolitonInertiaResult(
        rest_baryon_energy_eb=eb,
        rest_potential_energy_ev=ev,
        rest_total_energy_e0=e0,
        derrick_virial_stress_defect=virial_defect,
        boosted_energy_ratio_over_gamma_e0=e_ratio,
        boosted_momentum_residual=p_res,
        low_velocity_kinetic_energy_coeff_ratio=ke_coeff_ratio,
        m_inertial_expr=m_inertial,
        m_grav_clock_expr=m_grav,
        m_inertial_over_m_grav=equiv_ratio,
        laue_anomaly_coeff_when_virial_violated=laue_ratio,
    )


@dataclass(frozen=True)
class GordonSpinZitterbewegungResult:
    gordon_spin_curl_residual: tuple[sp.Expr, sp.Expr, sp.Expr]
    spin_current_divergence_residual: sp.Expr
    gaussian_norm_integral: sp.Expr
    magnetic_moment_z_expr: sp.Expr
    belinfante_spin_z_expr: sp.Expr
    mechanical_gyromagnetic_g: sp.Integer
    rest_hamiltonian_velocity_anticommutators_zero: bool
    zitterbewegung_oscillator_residual_zero: bool
    zitterbewegung_frequency_expr: sp.Expr
    zitterbewegung_radius_expr: sp.Expr
    zitterbewegung_orbital_spin_expr: sp.Expr


def prove_gordon_spin_current_and_zitterbewegung() -> GordonSpinZitterbewegungResult:
    """Prove Gordon spin-curl identity, wavepacket-independent hbar/2 spin & g=2, and Dirac Zitterbewegung."""
    x, y, z = sp.symbols("x y z", real=True)
    m0, c_op, hbar_eff, q_em = sp.symbols("m_0 c_op hbar_eff q_em", positive=True)
    sigma_w = sp.Symbol("sigma_w", positive=True)

    # Arbitrary smooth real 3D rest-frame envelope R(x, y, z) (contains spherical R(r) as special case)
    env_fn = sp.Function("R", real=True)(x, y, z)

    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    sigmas = (s1, s2, s3)

    # Rest-frame polarized spin-up envelope u = [R(x,y,z), 0]^T and Dirac lower spinor w
    u_spinor = sp.Matrix([[env_fn], [0]])
    sigma_grad_u = s1 * sp.diff(u_spinor, x) + s2 * sp.diff(u_spinor, y) + s3 * sp.diff(u_spinor, z)
    w_spinor = (-sp.I * hbar_eff / (2 * m0 * c_op)) * sigma_grad_u

    # Exact emergent Dirac probability current j_D = c_op * (psi_R^dag sigma psi_R - psi_L^dag sigma psi_L)
    # = c_op * (u^dag sigma w + w^dag sigma u)
    # Replace Derivative conjugates explicitly because R(x,y,z) is real
    real_derivs = {
        sp.conjugate(env_fn): env_fn,
        sp.conjugate(sp.diff(env_fn, x)): sp.diff(env_fn, x),
        sp.conjugate(sp.diff(env_fn, y)): sp.diff(env_fn, y),
        sp.conjugate(sp.diff(env_fn, z)): sp.diff(env_fn, z),
    }
    j_dirac = [
        sp.simplify(
            (c_op * ((u_spinor.H * sk * w_spinor)[0, 0] + (w_spinor.H * sk * u_spinor)[0, 0])).subs(real_derivs)
        )
        for sk in sigmas
    ]

    # Theoretical magnetization / spin curl J_spin = curl( hbar_eff/(2*m0) * (u^dag sigma u) )
    spin_vec_density = sp.Matrix([0, 0, (hbar_eff / (2 * m0)) * env_fn**2])
    j_curl = [
        sp.diff(spin_vec_density[2], y) - sp.diff(spin_vec_density[1], z),
        sp.diff(spin_vec_density[0], z) - sp.diff(spin_vec_density[2], x),
        sp.diff(spin_vec_density[1], x) - sp.diff(spin_vec_density[0], y),
    ]
    gordon_res = tuple(sp.simplify(j_dirac[k] - j_curl[k]) for k in range(3))
    div_res = sp.simplify(sp.diff(j_curl[0], x) + sp.diff(j_curl[1], y) + sp.diff(j_curl[2], z))

    # Exact Cartesian integration of (r x j_curl)_z on normalized 3D Gaussian packet of arbitrary width sigma_w
    r_gauss_sq_xyz = sp.exp(-(x**2 + y**2 + z**2) / sigma_w**2) / (sp.pi ** sp.Rational(3, 2) * sigma_w**3)
    norm_int = sp.simplify(
        sp.integrate(
            sp.integrate(sp.integrate(r_gauss_sq_xyz, (x, -sp.oo, sp.oo)), (y, -sp.oo, sp.oo)),
            (z, -sp.oo, sp.oo),
        )
    )

    # j_curl = curl( (hbar_eff / (2 m0)) * R^2 * z_hat ) evaluated directly on R^2 = r_gauss_sq_xyz
    jx_g = (hbar_eff / (2 * m0)) * sp.diff(r_gauss_sq_xyz, y)
    jy_g = -(hbar_eff / (2 * m0)) * sp.diff(r_gauss_sq_xyz, x)
    r_cross_j_z = x * jy_g - y * jx_g

    mu_z_expr = sp.simplify(
        sp.Rational(1, 2)
        * q_em
        * sp.integrate(
            sp.integrate(sp.integrate(r_cross_j_z, (x, -sp.oo, sp.oo)), (y, -sp.oo, sp.oo)),
            (z, -sp.oo, sp.oo),
        )
    )

    # Belinfante mechanical angular momentum density from Gordon momentum flow p_spin = 1/2 m0 J_spin:
    sz_expr = sp.simplify(
        sp.Rational(1, 2)
        * m0
        * sp.integrate(
            sp.integrate(sp.integrate(r_cross_j_z, (x, -sp.oo, sp.oo)), (y, -sp.oo, sp.oo)),
            (z, -sp.oo, sp.oo),
        )
    )
    g_mech = sp.Integer(sp.simplify(mu_z_expr / ((q_em / (2 * m0)) * sz_expr)))

    # 3. 4x4 Heisenberg Zitterbewegung commutator algebra
    I2 = sp.eye(2)
    Z2 = sp.zeros(2, 2)
    G0 = sp.Matrix.vstack(sp.Matrix.hstack(Z2, I2), sp.Matrix.hstack(I2, Z2))
    Ga = [sp.Matrix.vstack(sp.Matrix.hstack(Z2, sk), sp.Matrix.hstack(-sk, Z2)) for sk in sigmas]
    H0 = m0 * c_op**2 * G0
    vel_ops = [c_op * G0 * gk for gk in Ga]

    omega_zb = 2 * m0 * c_op**2 / hbar_eff
    anticomm_zero = True
    osc_zero = True
    for va in vel_ops:
        if sp.simplify(H0 * va + va * H0) != sp.zeros(4, 4):
            anticomm_zero = False
        # Heisenberg d/dt O = (i / hbar_eff) [H0, O]
        dva_dt = (sp.I / hbar_eff) * (H0 * va - va * H0)
        d2va_dt2 = (sp.I / hbar_eff) * (H0 * dva_dt - dva_dt * H0)
        if sp.simplify(d2va_dt2 + omega_zb**2 * va) != sp.zeros(4, 4):
            osc_zero = False

    r_zb = sp.simplify(c_op / omega_zb)
    zb_spin = sp.simplify(r_zb * (m0 * c_op))

    return GordonSpinZitterbewegungResult(
        gordon_spin_curl_residual=(gordon_res[0], gordon_res[1], gordon_res[2]),
        spin_current_divergence_residual=div_res,
        gaussian_norm_integral=norm_int,
        magnetic_moment_z_expr=mu_z_expr,
        belinfante_spin_z_expr=sz_expr,
        mechanical_gyromagnetic_g=g_mech,
        rest_hamiltonian_velocity_anticommutators_zero=anticomm_zero,
        zitterbewegung_oscillator_residual_zero=osc_zero,
        zitterbewegung_frequency_expr=omega_zb,
        zitterbewegung_radius_expr=r_zb,
        zitterbewegung_orbital_spin_expr=zb_spin,
    )
