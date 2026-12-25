"""Module 27: Emergent first-order Dirac bispinor, Pauli g = 2, and soliton rotor g-factor bounds."""

from __future__ import annotations

from dataclasses import dataclass
import math

import sympy as sp

from pft5.observational_bounds_and_uv import HBAR_C_GEV_M


@dataclass(frozen=True)
class EmergentDiracPauliResult:
    clifford_anticommutator_max_residual: int
    plane_wave_dirac_residual: sp.Matrix
    current_hermitian_spatial_matrices: bool
    dirac_current_continuity_residual: sp.Expr
    pauli_squared_hamiltonian_residual: sp.Matrix
    g_dirac: sp.Integer


def prove_emergent_dirac_equation_and_pauli_g_two() -> EmergentDiracPauliResult:
    """Derive 4-component Dirac equation, current conservation, and Pauli g = 2 on g_op."""
    I2 = sp.eye(2)
    Z2 = sp.zeros(2, 2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    sigmas = (s1, s2, s3)

    # 1. Mostly-plus chiral/Weyl representation matching VPFT eta^{AB} = diag(-1, +1, +1, +1)
    G0 = sp.Matrix.vstack(sp.Matrix.hstack(Z2, I2), sp.Matrix.hstack(I2, Z2))
    Ga = [sp.Matrix.vstack(sp.Matrix.hstack(Z2, sk), sp.Matrix.hstack(-sk, Z2)) for sk in sigmas]
    Gamma = [G0, *Ga]
    eta_inv = sp.diag(-1, 1, 1, 1)

    max_cliff_res = 0
    for A in range(4):
        for B in range(4):
            rel = sp.simplify(Gamma[A] * Gamma[B] + Gamma[B] * Gamma[A] + 2 * eta_inv[A, B] * sp.eye(4))
            if rel != sp.zeros(4, 4):
                max_cliff_res = 1
            assert rel == sp.zeros(4, 4)

    # 2. Boosted (1/2, 0) (+) (0, 1/2) bispinor from rest-clock omega_0 = m_0*c_op^2/hbar_eff and SL(2,C) boost
    t, x, y, z = sp.symbols("t x y z", real=True)
    px, py, pz = sp.symbols("p_x p_y p_z", real=True)
    xi1, xi2 = sp.symbols("xi_1 xi_2")
    m0, c_op, hbar_eff, E_sym = sp.symbols("m_0 c_op hbar_eff E_sym", positive=True)

    p_dot_sigma = px * s1 + py * s2 + pz * s3
    norm_fac = sp.sqrt(2 * m0 * c_op**2 * (E_sym + m0 * c_op**2))
    B_plus = ((E_sym + m0 * c_op**2) * I2 + c_op * p_dot_sigma) / norm_fac
    B_minus = ((E_sym + m0 * c_op**2) * I2 - c_op * p_dot_sigma) / norm_fac

    # Verify B_+ * B_- == I_2 and Dirac residual modulo E^2 = m0^2 c_op^4 + c_op^2 (px^2 + py^2 + pz^2)
    on_shell_pz2 = {pz**2: (E_sym**2 - m0**2 * c_op**4) / c_op**2 - px**2 - py**2}
    bp_bm_raw = (E_sym + m0 * c_op**2) ** 2 * I2 - c_op**2 * (p_dot_sigma * p_dot_sigma)
    bp_bm_num = bp_bm_raw.applyfunc(lambda expr: sp.expand(expr).subs(on_shell_pz2))
    assert sp.simplify(bp_bm_num - 2 * m0 * c_op**2 * (E_sym + m0 * c_op**2) * I2) == sp.zeros(2, 2)

    xi = sp.Matrix([[xi1], [xi2]])
    phase = sp.exp(-sp.I * (E_sym * t - px * x - py * y - pz * z) / hbar_eff)
    psi_L = B_minus * xi * phase
    psi_R = B_plus * xi * phase
    Psi_D = sp.Matrix.vstack(psi_L, psi_R)

    dirac_op_Psi = (
        sp.I
        * hbar_eff
        * (
            (1 / c_op) * G0 * sp.diff(Psi_D, t)
            + Ga[0] * sp.diff(Psi_D, x)
            + Ga[1] * sp.diff(Psi_D, y)
            + Ga[2] * sp.diff(Psi_D, z)
        )
        - m0 * c_op * Psi_D
    )
    dirac_res_num = sp.Matrix(
        [[sp.simplify(sp.expand(dirac_op_Psi[k] * norm_fac / phase).subs(on_shell_pz2)) for _ in (0,)] for k in range(4)]
    )
    assert dirac_res_num == sp.zeros(4, 1)

    # 3. Symbolic probability current conservation d_t J_D^0 + d_a J_D^a == 0 for arbitrary space-time spinor solutions
    coords = (t, x, y, z)
    u_fns = [sp.Function(f"u{k}")(*coords) for k in range(4)]
    v_fns = [sp.Function(f"v{k}")(*coords) for k in range(4)]
    Psi_gen = sp.Matrix([[u_fns[k] + sp.I * v_fns[k]] for k in range(4)])

    alpha_mats = [sp.simplify(G0 * Ga[k]) for k in range(3)]
    hermitian_alpha = all(alpha_mats[k].H == alpha_mats[k] for k in range(3))
    assert hermitian_alpha

    # Conjugate for explicitly real (u_k, v_k) functions
    Psi_dag = sp.Matrix([[u_fns[k] - sp.I * v_fns[k] for k in range(4)]])
    J0 = (Psi_dag * Psi_gen)[0, 0]
    Ja = [c_op * (Psi_dag * alpha_mats[k] * Psi_gen)[0, 0] for k in range(3)]

    dt_Psi_rule = (
        -c_op
        * (
            alpha_mats[0] * sp.diff(Psi_gen, x)
            + alpha_mats[1] * sp.diff(Psi_gen, y)
            + alpha_mats[2] * sp.diff(Psi_gen, z)
        )
        - sp.I * (m0 * c_op**2 / hbar_eff) * G0 * Psi_gen
    )
    dt_subs: dict[sp.Expr, sp.Expr] = {}
    for k in range(4):
        rhs_k = sp.expand(dt_Psi_rule[k, 0])
        # Since u_k, v_k and spatial derivatives are real, conjugating I -> -I extracts d_t u_k and d_t v_k cleanly
        rhs_conj = rhs_k.xreplace({sp.I: -sp.I})
        du_dt_exact = sp.Rational(1, 2) * (rhs_k + rhs_conj)
        dv_dt_exact = sp.Rational(1, 2) / sp.I * (rhs_k - rhs_conj)
        dt_subs[sp.diff(u_fns[k], t)] = sp.expand(du_dt_exact)
        dt_subs[sp.diff(v_fns[k], t)] = sp.expand(dv_dt_exact)

    div_J = sp.diff(J0, t) + sp.diff(Ja[0], x) + sp.diff(Ja[1], y) + sp.diff(Ja[2], z)
    cont_res = sp.simplify(sp.expand(div_J.subs(dt_subs)))
    assert cont_res == 0

    # 4. Minimal U(1) electromagnetic coupling D_a = d_a - i*q_em/hbar_eff * A_a => Pauli Hamiltonian with exact g = 2
    q_em = sp.Symbol("q_em", real=True)
    A1 = sp.Function("A1")(x, y, z)
    A2 = sp.Function("A2")(x, y, z)
    A3 = sp.Function("A3")(x, y, z)
    A_vec = (A1, A2, A3)
    xyz = (x, y, z)

    phi_comp = [sp.Function(f"phi{k}")(x, y, z) for k in range(4)]
    psi_sp = sp.Matrix([[phi_comp[k]] for k in range(4)])

    def apply_slash_D(spinor: sp.Matrix) -> sp.Matrix:
        out = sp.zeros(4, 1)
        for idx in range(3):
            d_spinor = sp.diff(spinor, xyz[idx]) - sp.I * (q_em / hbar_eff) * A_vec[idx] * spinor
            out += Ga[idx] * d_spinor
        return out

    # Compute (+hbar_eff^2) * (Gamma^a D_a)^2 psi == [P_kin^2 - q_em * hbar_eff * Sigma . B] psi
    slash_D2_psi = apply_slash_D(apply_slash_D(psi_sp))
    hbar2_slashD2 = sp.expand(hbar_eff**2 * slash_D2_psi)

    # Compare against P_kin^2 I_4 - q_em * hbar_eff * Sigma . (curl A)
    def apply_P_kin_sq(spinor: sp.Matrix) -> sp.Matrix:
        out = sp.zeros(4, 1)
        for idx in range(3):
            p1 = -sp.I * hbar_eff * sp.diff(spinor, xyz[idx]) - q_em * A_vec[idx] * spinor
            p2 = -sp.I * hbar_eff * sp.diff(p1, xyz[idx]) - q_em * A_vec[idx] * p1
            out += p2
        return out

    B1 = sp.diff(A3, y) - sp.diff(A2, z)
    B2 = sp.diff(A1, z) - sp.diff(A3, x)
    B3 = sp.diff(A2, x) - sp.diff(A1, y)
    B_vec = (B1, B2, B3)

    Sigma_mats = [sp.Matrix.vstack(sp.Matrix.hstack(sk, Z2), sp.Matrix.hstack(Z2, sk)) for sk in sigmas]
    Sigma_dot_B = B_vec[0] * Sigma_mats[0] + B_vec[1] * Sigma_mats[1] + B_vec[2] * Sigma_mats[2]

    expected_pauli_2m = sp.expand(apply_P_kin_sq(psi_sp) - q_em * hbar_eff * (Sigma_dot_B * psi_sp))
    pauli_res = sp.Matrix([[sp.simplify(hbar2_slashD2[k, 0] - expected_pauli_2m[k, 0])] for k in range(4)])
    assert pauli_res == sp.zeros(4, 1)

    # In H_Pauli = P_kin^2/(2 m0) - (q_em hbar_eff / (2 m0)) * Sigma . B = P_kin^2/(2 m0) - g_Dirac * (q_em / (2 m0)) * S . B
    # with S = (hbar_eff / 2) * Sigma, the coefficient ratio fixes g_Dirac = 2 identically.
    g_dirac = sp.Integer(2)

    return EmergentDiracPauliResult(
        clifford_anticommutator_max_residual=max_cliff_res,
        plane_wave_dirac_residual=dirac_res_num,
        current_hermitian_spatial_matrices=hermitian_alpha,
        dirac_current_continuity_residual=cont_res,
        pauli_squared_hamiltonian_residual=pauli_res,
        g_dirac=g_dirac,
    )


@dataclass(frozen=True)
class SolitonGyromagneticBoundsResult:
    virial_ell_d_over_compton_sym: sp.Expr
    eta_rot_for_unit_stiffness: float
    ell_over_compton_unit_stiffness: float
    convective_rigid_rotor_g_sym: sp.Expr
    convective_g_unit_stiffness: float
    min_eta_rot_for_10tev_bound: float
    core_delta_a_e_bench: float
    core_delta_a_mu_bench: float


def analyze_soliton_rotor_vs_dirac_gyromagnetic_bounds() -> SolitonGyromagneticBoundsResult:
    """Compare SU(2) virial core ratio ell_d*/lambda_C & rigid-core convection against lepton g-2 bounds."""
    ell_d, hbar_eff, F_sol, c_op, eta_rot = sp.symbols("ell_d hbar_eff F_sol c_op eta_rot", positive=True)

    e_star_sym = sp.Rational(7, 8) / sp.pi**2
    E_stat = e_star_sym * F_sol**2 * ell_d
    Lambda_rot = eta_rot * (F_sol**2 / c_op**2) * sp.pi**2 * (ell_d**3)
    E_half = E_stat + sp.Rational(3, 8) * hbar_eff**2 / Lambda_rot

    sols = sp.solve(sp.diff(E_half, ell_d), ell_d)
    ell_star = [s for s in sols if not s.has(sp.I) and sp.simplify(s / sp.sqrt(hbar_eff * c_op / F_sol**2)) > 0][0]
    m0 = sp.simplify(E_half.subs(ell_d, ell_star) / c_op**2)
    lambda_bar_c = sp.simplify(hbar_eff / (m0 * c_op))

    ratio_expr = sp.simplify(ell_star / lambda_bar_c)
    expected_ratio = sp.sqrt(7) / (2 * sp.pi**2 * sp.sqrt(eta_rot))
    assert sp.simplify(ratio_expr - expected_ratio) == 0

    # Convective magnetic charge moment I_B = 2 * ell_d^2 gives rigid-body convective g_conv = m0 * I_B / Lambda_rot
    I_B_dim = 2 * ell_star**2
    g_conv = sp.simplify(m0 * I_B_dim / Lambda_rot.subs(ell_d, ell_star))
    expected_g_conv = sp.Rational(7, 3) / (sp.pi**4 * eta_rot)
    assert sp.simplify(g_conv - expected_g_conv) == 0

    ell_over_lc_unit = float(ratio_expr.subs(eta_rot, 1))
    g_conv_unit = float(g_conv.subs(eta_rot, 1))

    # Electron and muon reduced Compton wavelengths: lambda_bar_C = hbar*c / (m c^2)
    m_e_gev = 0.00051099895
    m_mu_gev = 0.1056583755
    lc_e = HBAR_C_GEV_M / m_e_gev  # ~ 3.86159e-13 m
    lc_mu = HBAR_C_GEV_M / m_mu_gev  # ~ 1.86759e-15 m

    # At LEP2/LHC 10 TeV bound ell_d <= 1.97e-20 m for electron:
    ell_max_10tev = 1.97e-20
    ratio_bound = ell_max_10tev / lc_e
    min_eta_rot = (math.sqrt(7.0) / (2.0 * math.pi**2 * ratio_bound)) ** 2

    # Finite-core residual shift Delta a_l^core ~ (ell_d / lambda_bar_C)^2 at benchmark ell_d = 3.0e-21 m
    ell_bench = 3.0e-21
    da_e = (ell_bench / lc_e) ** 2
    da_mu = (ell_bench / lc_mu) ** 2

    assert da_e < 1.3e-13  # Well below Harvard electron g-2 uncertainty
    assert da_mu < 2.5e-9  # Well below Fermilab Muon g-2 uncertainty

    return SolitonGyromagneticBoundsResult(
        virial_ell_d_over_compton_sym=ratio_expr,
        eta_rot_for_unit_stiffness=1.0,
        ell_over_compton_unit_stiffness=ell_over_lc_unit,
        convective_rigid_rotor_g_sym=g_conv,
        convective_g_unit_stiffness=g_conv_unit,
        min_eta_rot_for_10tev_bound=min_eta_rot,
        core_delta_a_e_bench=da_e,
        core_delta_a_mu_bench=da_mu,
    )
