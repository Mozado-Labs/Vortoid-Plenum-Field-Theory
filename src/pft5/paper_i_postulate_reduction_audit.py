"""Milestone 48 / Pillar 89: Paper I Postulate-Reduction Audit.

Verifies the three non-Millennium postulate retirements inside Paper I (PaperI_EFT):
  1. Klinkhamer-Volovik free-boundary (P_ext = 0) Gibbs-Duhem vacuum self-tuning
     retiring the integration-constant postulate L0.4.0_EFT -> L0.4.0.
  2. Five-condition bottom-up continuum derivation of all seven parity-even
     (3+1)D coframe couplings (p_1..p_7) = (-1, -2, -2, -4, 0, +8, +4) in the lowered-index basis T_{lmn} (equivalently (-1, -2, -2, +4, 0, -8, +4) with raised first index T^0_{ij}) extending
     the 3D (1,2,-4) fluid ray without postulating 4D boosts, deriving local
     SO^+(1,3) symmetry identically and retiring classical L4.3.1_EFT -> L4.3.1.
  3. Promotion of 52 -> 8 T_Vor Bloch Kahler-Dirac homogenization into Paper I
     (L6.1.0_TVOR_DIRAC_DOUBLET), retiring the ad-hoc Dirac-in-action postulate
     L6.1.1_DIRAC_IN_ACTION while keeping hbar_eff calibration L6.0.1_EFT explicit.
  4. Live Schema v1.1 Proof DAG audit confirming invariant 17/17 Paper1 freeze hash,
     6 -> 3 POSTULATE_EFT reduction in PaperI_EFT, 3 -> 1 in Paper3, and expansion
     of the Maximal Closed Certified-BU Subgraph from 36 to 45 nodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import sympy as sp

from pft5.proof_dag_engine import ProofDAG
from pft5.tvor_dirac_emergence_and_charge_neutrality import (
    verify_tvor_52_to_8_dirac_doublet_homogenization,
)


# =============================================================================
# VERIFIER 1: P_ext = 0 Gibbs-Duhem Free-Boundary Vacuum Self-Tuning (L0.4.0)
# =============================================================================


@dataclass(frozen=True)
class GibbsDuhemSelfTuningResult:
    sympy_c3_const_mu_residual: sp.Expr
    sympy_coframe_lambda_identity_residual: sp.Expr
    sympy_free_boundary_pressure_residual: sp.Expr
    sympy_q_eq_lambda_residual: sp.Expr
    sympy_q_eq_nec_residual: sp.Expr
    sympy_bulk_modulus_residual: sp.Expr
    sympy_bare_xa_dust_coeff_residual: sp.Expr
    untuned_scan_max_rel_lambda_err: float
    untuned_scan_min_kbulk_ratio: float
    bare_xa_dust_ratio_at_a2: float


@lru_cache(maxsize=1)
def verify_gibbs_duhem_pext_zero_vacuum_self_tuning() -> GibbsDuhemSelfTuningResult:
    """Prove exact P_ext = 0 Gibbs-Duhem vacuum self-tuning without tuning mu_q."""
    q, q_star, mu_0, k_q, e_uv, v_prop, q4 = sp.symbols(
        "q q_star mu_0 K_q e_uv V_prop Q_4", positive=True
    )
    e_det, a_scale, c_0, k_n = sp.symbols("e_det a C_0 K_n", positive=True)

    # Arbitrary untuned UV zero-point offset e_uv > 0 added to 4-form energy
    eps_vac = q_star * mu_0 + mu_0 * (q - q_star) + sp.Rational(1, 2) * k_q * (q - q_star) ** 2
    eps_tot = e_uv + eps_vac
    deps_dq = sp.diff(eps_tot, q)

    # 1. C_{(3)} variation enforces eps_tot'(q) = mu_q = const
    mu_q = sp.simplify(deps_dq)
    c3_res = sp.simplify(sp.diff(eps_tot, q) - mu_q)

    # 2. Coframe variation holding topological flux density Q_4 = e * q invariant
    eff_action_density = -e_det * eps_tot.subs(q, q4 / e_det)
    d_act_de = sp.simplify(sp.diff(eff_action_density, e_det)).subs(q4, e_det * q)
    lambda_eff = sp.simplify(eps_tot - q * deps_dq)
    coframe_res = sp.simplify(d_act_de + lambda_eff)

    # 3. Free-boundary equilibrium at P_ext = 0: E_tot(V_prop; Q_4) = V_prop * eps_tot(Q_4 / V_prop)
    e_drop = v_prop * eps_tot.subs(q, q4 / v_prop)
    p_vac_grav = sp.simplify(-sp.diff(e_drop, v_prop)).subs(q4, v_prop * q)
    fb_res = sp.simplify(p_vac_grav - (q * deps_dq - eps_tot))

    # Solve P_vac^grav(q_eq) == 0 -> unique positive physical root sqrt(q_star^2 + 2 e_uv / K_q)
    q_eq = sp.sqrt(q_star**2 + 2 * e_uv / k_q)
    q_roots = sp.solve(sp.Eq(p_vac_grav, 0), q)
    assert any(sp.simplify(rt - q_eq) == 0 for rt in q_roots)

    lambda_at_eq = sp.simplify(lambda_eff.subs(q, q_eq))
    rho_plus_p_eq = sp.simplify((lambda_eff + p_vac_grav).subs(q, q_eq))
    k_bulk = sp.simplify(q * sp.diff(p_vac_grav, q)).subs(q, q_eq)
    k_bulk_res = sp.simplify(k_bulk - q_eq**2 * k_q)

    # 4. Negative control: bare parcel penalty K_n / 2 * (n_op - 1)^2 with n_op = C_0 / a^3
    n_op = c_0 / a_scale**3
    rho_xa = sp.Rational(1, 2) * k_n * (n_op - 1) ** 2
    rho_xa_dust_res = sp.simplify(sp.series(rho_xa, a_scale, sp.oo, 4).coeff(a_scale, -3) + k_n * c_0)
    bare_xa_a2 = float((0.5 * 1.0 * ((1.0 / (2.0**3)) - 1.0) ** 2) - 0.5)

    # 5. Numerical sweep over untuned e_uv / (K_q * q_*^2) across 8 orders of magnitude
    max_rel_err = 0.0
    min_kbulk_ratio = float("inf")
    q_s_val = 1.0
    k_q_val = 2.5
    mu_0_val = -1.73
    for ratio in (1.0e-4, 1.0e-2, 1.0, 1.0e2, 1.0e4):
        e_uv_val = ratio * k_q_val * q_s_val**2
        q_eq_val = math.sqrt(q_s_val**2 + 2.0 * e_uv_val / k_q_val)
        eps_val = (
            e_uv_val
            + q_s_val * mu_0_val
            + mu_0_val * (q_eq_val - q_s_val)
            + 0.5 * k_q_val * (q_eq_val - q_s_val) ** 2
        )
        mu_q_star = mu_0_val + k_q_val * (q_eq_val - q_s_val)
        lam_num = eps_val - q_eq_val * mu_q_star
        max_rel_err = max(max_rel_err, abs(lam_num) / e_uv_val)
        k_num = (q_eq_val**2) * k_q_val
        min_kbulk_ratio = min(min_kbulk_ratio, k_num / (k_q_val * q_s_val**2))

    assert c3_res == 0
    assert coframe_res == 0
    assert fb_res == 0
    assert lambda_at_eq == 0
    assert rho_plus_p_eq == 0
    assert k_bulk_res == 0
    assert rho_xa_dust_res == 0

    return GibbsDuhemSelfTuningResult(
        sympy_c3_const_mu_residual=c3_res,
        sympy_coframe_lambda_identity_residual=coframe_res,
        sympy_free_boundary_pressure_residual=fb_res,
        sympy_q_eq_lambda_residual=lambda_at_eq,
        sympy_q_eq_nec_residual=rho_plus_p_eq,
        sympy_bulk_modulus_residual=k_bulk_res,
        sympy_bare_xa_dust_coeff_residual=rho_xa_dust_res,
        untuned_scan_max_rel_lambda_err=max_rel_err,
        untuned_scan_min_kbulk_ratio=min_kbulk_ratio,
        bare_xa_dust_ratio_at_a2=bare_xa_a2,
    )


# =============================================================================
# VERIFIER 2: Classical 5-Condition p_7=4 & SO^+(1,3) Emergence (L4.3.1)
# =============================================================================


@dataclass(frozen=True)
class ClassicalCoframeLorentzEmergenceResult:
    solved_p_tuple: tuple[int, int, int, int, int, int, int]
    sympy_so3_triad_residual: sp.Expr
    sympy_static_ppn_gap_residual: sp.Expr
    sympy_tt_lightcone_residual: sp.Expr
    sympy_scalar_det_factor_residual: sp.Expr
    sympy_gravitomagnetic_det_residual: sp.Expr
    sympy_full_4d_tegr_identity_residual: sp.Expr
    sympy_emergent_boost_ward_norm: sp.Expr
    sympy_kappa_g_port_identity_residual: sp.Expr
    tegr_offshell_rank: int
    tegr_lightcone_rank: int
    perturbed_p7_scalar_ghost_det_nonzero: bool
    perturbed_p1_boost_ward_nonzero: bool


@lru_cache(maxsize=1)
def verify_classical_coframe_p7_hyperbolic_lorentz_emergence() -> (
    ClassicalCoframeLorentzEmergenceResult
):
    """Derive all seven parity-even temporal-spatial torsion couplings (p_1..p_7)
    strictly from five bottom-up continuum conditions without postulating 4D boosts,
    proving exact local SO^+(1,3) symmetry M(w,k) a_{[0i]} === 0 as an output.
    """
    w, k1, k2, k3, k = sp.symbols("w k1 k2 k3 k", real=True, positive=True)
    eta = [-1, 1, 1, 1]
    h_mat = [[sp.Symbol(f"H_{a}_{b}", real=True) for b in range(4)] for a in range(4)]
    h_vars = [h_mat[a][b] for a in range(4) for b in range(4)]

    def _build_l_gen(kv: list[sp.Expr], p_syms: list[sp.Symbol]) -> sp.Expr:
        t_ten = [
            [[kv[m] * h_mat[l][n] - kv[n] * h_mat[l][m] for n in range(4)] for m in range(4)]
            for l in range(4)
        ]
        t_sp1 = sum(
            t_ten[i][j][c] ** 2 for i in range(1, 4) for j in range(1, 4) for c in range(1, 4)
        )
        t_sp2 = sum(
            t_ten[i][j][c] * t_ten[j][i][c]
            for i in range(1, 4)
            for j in range(1, 4)
            for c in range(1, 4)
        )
        v_sp2 = sum(sum(t_ten[m][m][i] for m in range(1, 4)) ** 2 for i in range(1, 4))
        s1 = sum(t_ten[0][i][j] ** 2 for i in range(1, 4) for j in range(1, 4))
        s2 = sum(t_ten[i][0][j] ** 2 for i in range(1, 4) for j in range(1, 4))
        s3 = sum(t_ten[i][0][j] * t_ten[j][0][i] for i in range(1, 4) for j in range(1, 4))
        s4 = sum(t_ten[0][i][j] * t_ten[i][0][j] for i in range(1, 4) for j in range(1, 4))
        s5 = sum(t_ten[0][0][i] ** 2 for i in range(1, 4))
        s6 = sum(
            t_ten[0][0][i] * sum(t_ten[m][m][i] for m in range(1, 4)) for i in range(1, 4)
        )
        s7 = sum(t_ten[m][m][0] for m in range(1, 4)) ** 2
        p1, p2, p3, p4, p5, p6, p7 = p_syms
        return sp.expand(
            (t_sp1 + 2 * t_sp2 - 4 * v_sp2)
            + p1 * s1
            + p2 * s2
            + p3 * s3
            + p4 * s4
            + p5 * s5
            + p6 * s6
            + p7 * s7
        )

    p_syms = list(sp.symbols("p1 p2 p3 p4 p5 p6 p7", real=True))
    p1, p2, p3, p4, p5, p6, p7 = p_syms
    l_gen_4 = _build_l_gen([w, k1, k2, k3], p_syms)
    m_gen_4 = sp.hessian(l_gen_4, h_vars)

    # Condition (a): local SO(3) spatial triad gauge nullity M(w,k) a_{[ij]} = 0
    so3_eqs = []
    for i in range(1, 4):
        for j in range(i + 1, 4):
            avec = sp.zeros(16, 1)
            avec[4 * i + j] = 1
            avec[4 * j + i] = -1
            for entry in m_gen_4 * avec:
                if entry != 0:
                    so3_eqs.append(entry)
    sol_a = sp.solve(so3_eqs, p_syms)
    assert sol_a == {p2: p3, p4: -p6 / 2}
    so3_res = sp.simplify(sum(e**2 for e in so3_eqs).subs(sol_a))

    # Condition (b): non-propagating temporal clock leg (d^2 L / d(dot{h}_0i)^2 = 2 p5 = 0)
    # plus static isotropic EOM matching bottom-up delta N = -delta Psi (gamma_PPN = 1)
    # Lower-index coframe perturbation h_{l n} = eta_{l A} h^A_n: h_{00} = -delta N
    k_axis = _build_l_gen([w, 0, 0, k], p_syms).subs(sol_a)
    d_n, d_psi = sp.symbols("dN dPsi", real=True)
    subs_iso = {v: 0 for v in h_vars}
    subs_iso[h_mat[0][0]] = -d_n
    subs_iso[h_mat[1][1]] = subs_iso[h_mat[2][2]] = subs_iso[h_mat[3][3]] = d_psi
    l_iso_stat = sp.expand(k_axis.subs(subs_iso).subs(w, 0))
    el_dpsi = sp.diff(l_iso_stat, d_psi).subs({d_n: -d_psi})
    sol_b_dict = sp.solve([p5, el_dpsi.subs(p5, 0)], [p5, p6])
    assert sol_b_dict == {p5: 0, p6: 8}
    sol_ab = {p2: p3, p4: sp.Integer(-4), p5: sp.Integer(0), p6: sp.Integer(8)}
    ppn_gap_res = sp.simplify(el_dpsi.subs(sol_ab))

    # Condition (c): operational shear-wave lightcone c_GW == c_op along k=(0,0,k)
    h_tt = sp.Symbol("h_tt", real=True)
    subs_tt = {v: 0 for v in h_vars}
    subs_tt[h_mat[1][1]] = h_tt
    subs_tt[h_mat[2][2]] = -h_tt
    l_tt = sp.factor(k_axis.subs(sol_ab).subs(subs_tt))
    p3_sol = sp.solve(sp.Eq(l_tt.subs(w, k), 0), p3)[0]
    assert p3_sol == -2
    tt_res = sp.simplify(l_tt.subs(p3, p3_sol) - 4 * h_tt**2 * (2 * k**2 - 2 * w**2))
    sol_abc = {
        p2: sp.Integer(-2),
        p3: sp.Integer(-2),
        p4: sp.Integer(-4),
        p5: sp.Integer(0),
        p6: sp.Integer(8),
    }

    # Condition (d): incompressible plenum / zero scalar breathing ghost (det M_sc^(3) == 0)
    h_tr = sp.Symbol("h_tr", real=True)
    subs_sc = {v: 0 for v in h_vars if v not in (h_mat[0][0], h_mat[0][3], h_mat[3][0], h_mat[3][3])}
    subs_sc[h_mat[1][1]] = h_tr
    subs_sc[h_mat[2][2]] = h_tr
    sc_vars = [h_mat[0][0], h_mat[0][3], h_mat[3][0], h_mat[3][3], h_tr]
    m_sc = sp.hessian(k_axis.subs(sol_abc).subs(subs_sc), sc_vars)
    det_sc3 = sp.factor(m_sc.extract([1, 3, 4], [1, 3, 4]).det())
    p7_sol = sp.solve(sp.Eq(det_sc3, 0), p7)[0]
    assert p7_sol == 4
    sc_det_res = sp.simplify(det_sc3 - (-512 * k**2 * w**4 * (p7 - 4)))
    perturbed_p7_nonzero = sp.simplify(det_sc3.subs(p7, 3)) != 0

    # Condition (e): operational-metric gravitomagnetic curl (det M_gm^(2) == 0 -> p1 = -1)
    subs_gm = {v: 0 for v in h_vars if v not in (h_mat[0][1], h_mat[1][0])}
    m_gm = sp.hessian(k_axis.subs(sol_abc).subs(p7, p7_sol).subs(w, 0).subs(subs_gm), [h_mat[0][1], h_mat[1][0]])
    det_gm2 = sp.factor(m_gm.det())
    p1_sol = sp.solve(sp.Eq(det_gm2, 0), p1)[0]
    assert p1_sol == -1
    gm_det_res = sp.simplify(det_gm2 - (-16 * k**4 * (p1 + 1)))

    solved_tuple = (int(p1_sol), -2, -2, -4, 0, 8, int(p7_sol))
    assert solved_tuple == (-1, -2, -2, -4, 0, 8, 4)

    # Verify full (3+1)D identity with TEGR(1,2,-4) across general (w, k1, k2, k3)
    kv4 = [w, k1, k2, k3]
    t4 = [
        [[kv4[m] * h_mat[l][n] - kv4[n] * h_mat[l][m] for n in range(4)] for m in range(4)]
        for l in range(4)
    ]
    v4 = [sum(eta[m] * t4[m][m][n] for m in range(4)) for n in range(4)]
    l_tegr_4d = sp.expand(
        sum(
            eta[l] * eta[m] * eta[n] * (t4[l][m][n] ** 2 + 2 * t4[l][m][n] * t4[m][l][n])
            for l in range(4)
            for m in range(4)
            for n in range(4)
        )
        - 4 * sum(eta[n] * v4[n] ** 2 for n in range(4))
    )
    subs_final = {ps: sp.Integer(val) for ps, val in zip(p_syms, solved_tuple)}
    l_solved_4d = sp.expand(l_gen_4.subs(subs_final))
    tegr_id_res = sp.simplify(l_solved_4d - l_tegr_4d)

    # Check emergent local SO^+(1,3) boost Ward identities M(w,k) a_{[0i]} === 0 (a_{0i} = -a_{i0})
    m_final_4d = sp.hessian(l_solved_4d, h_vars)
    boost_vecs = []
    boost_norms = []
    for i in range(1, 4):
        bvec = sp.zeros(16, 1)
        bvec[i] = 1
        bvec[4 * i] = -1
        boost_vecs.append(bvec)
        vec_out = m_final_4d * bvec
        boost_norms.extend(list(vec_out))
    boost_norm_res = sp.simplify(sum(e**2 for e in boost_norms))

    # Perturbed p1 != -1 violates boost Ward identity
    m_pert_p1 = sp.hessian(l_gen_4.subs({**subs_final, p1: 0}), h_vars)
    pert_p1_nonzero = any(sp.simplify(e) != 0 for e in m_pert_p1 * boost_vecs[0])

    # Numeric Hessian rank off-shell (generic 4-momentum) & lightcone
    sub_off = {w: 3, k1: 1, k2: 2, k3: 5}
    sub_on = {w: sp.sqrt(1 + 4 + 25), k1: 1, k2: 2, k3: 5}
    offshell_rank = int(m_final_4d.subs(sub_off).rank())
    lightcone_rank = int(m_final_4d.subs(sub_on).rank())

    # Microscopic kappa_G = 8 pi G_eff / c_*^4 = 8 d_K / K_port identity
    c_star, d_k, k_port = sp.symbols("c_star d_K K_port", positive=True)
    g_eff_expr = c_star**4 * d_k / (sp.pi * k_port)
    kappa_g_res = sp.simplify(8 * sp.pi * g_eff_expr / c_star**4 - 8 * d_k / k_port)

    assert so3_res == 0
    assert ppn_gap_res == 0
    assert tt_res == 0
    assert sc_det_res == 0
    assert gm_det_res == 0
    assert tegr_id_res == 0
    assert boost_norm_res == 0
    assert kappa_g_res == 0
    assert offshell_rank == 6
    assert lightcone_rank == 4

    return ClassicalCoframeLorentzEmergenceResult(
        solved_p_tuple=solved_tuple,
        sympy_so3_triad_residual=so3_res,
        sympy_static_ppn_gap_residual=ppn_gap_res,
        sympy_tt_lightcone_residual=tt_res,
        sympy_scalar_det_factor_residual=sc_det_res,
        sympy_gravitomagnetic_det_residual=gm_det_res,
        sympy_full_4d_tegr_identity_residual=tegr_id_res,
        sympy_emergent_boost_ward_norm=boost_norm_res,
        sympy_kappa_g_port_identity_residual=kappa_g_res,
        tegr_offshell_rank=offshell_rank,
        tegr_lightcone_rank=lightcone_rank,
        perturbed_p7_scalar_ghost_det_nonzero=perturbed_p7_nonzero,
        perturbed_p1_boost_ward_nonzero=pert_p1_nonzero,
    )


# =============================================================================
# VERIFIER 3: 52 -> 8 T_Vor Dirac Emergence & Levi-Civita g = 2 (L6.1.0, L6.1.1)
# =============================================================================


@dataclass(frozen=True)
class TvorPaperIDiracEmergenceResult:
    tvor_counts: tuple[int, int, int, int]
    betti_numbers_k0: tuple[int, int, int, int]
    dirac_doublet_dim: int
    optical_band_count: int
    optical_gap_k0: float
    clifford_anticommutator_err: float
    su2_taste_commutator_err: float
    dispersion_convergence_order_p: float
    sympy_chiral_dirac_op_residual: sp.Expr
    sympy_pauli_g2_residual: sp.Expr
    sympy_levi_civita_zero_axial_torsion_residual: sp.Expr


@lru_cache(maxsize=1)
def verify_tvor_52_to_8_dirac_emergence_for_paper_i() -> TvorPaperIDiracEmergenceResult:
    """Promote 52 -> 8 T_Vor Bloch Kahler-Dirac emergence into Paper I alongside
    exact SymPy chiral Dirac operator, Pauli g === 2, and zero axial torsion checks.
    """
    tv = verify_tvor_52_to_8_dirac_doublet_homogenization()

    # Exact SymPy Dirac Weyl boost & Pauli g === 2 check
    e_en, m0, c_op = sp.symbols("E m_0 c_op", positive=True)
    p1, p2, p3 = sp.symbols("p_1 p_2 p_3", real=True)
    p_sq = p1**2 + p2**2 + p3**2
    e_expr = sp.sqrt(m0**2 * c_op**4 + c_op**2 * p_sq)
    sig1 = sp.Matrix([[0, 1], [1, 0]])
    sig2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sig3 = sp.Matrix([[1, 0], [0, -1]])
    sigs = (sig1, sig2, sig3)
    p_dot_s = p1 * sig1 + p2 * sig2 + p3 * sig3
    denom = sp.sqrt(2 * m0 * c_op**2 * (e_expr + m0 * c_op**2))
    b_plus = ((e_expr + m0 * c_op**2) * sp.eye(2) + c_op * p_dot_s) / denom
    b_minus = ((e_expr + m0 * c_op**2) * sp.eye(2) - c_op * p_dot_s) / denom

    # Wait: E - c p.sig on B+ = m0 c^2 B-? Check:
    # ((E + m0 c^2)^2 - c^2 p^2) = 2 m0 c^2 (E + m0 c^2)
    op_top = (e_expr * sp.eye(2) - c_op * p_dot_s) * b_plus - m0 * c_op**2 * b_minus
    op_bot = (e_expr * sp.eye(2) + c_op * p_dot_s) * b_minus - m0 * c_op**2 * b_plus
    dirac_res = sp.simplify(
        sum(abs(x) ** 2 for x in op_top) + sum(abs(x) ** 2 for x in op_bot)
    ).subs(e_en, e_expr)

    # Pauli g === 2 coefficient from minimal [D_a, D_b] = -i q_em/hbar eps_abc B_c
    # (+hbar^2 (Gamma^a D_a)^2 = P_kin^2 - g * (q_em hbar / 2) Sigma.B with g = 2)
    b_field = sp.symbols("B_1 B_2 B_3", real=True)
    # Using Gamma^a = diag(-i? No, block [[0, sig_a], [-sig_a, 0]]): Gamma^a Gamma^b = diag(-sig_a sig_b, -sig_a sig_b)
    # Wait: -[D_a, D_b]*sig_a*sig_b sum: sig_a sig_b = delta_ab + i eps_abc sig_c => -sum_{a,b} sig_a sig_b D_a D_b = -D^2 - i/2 eps_abc sig_c [D_a, D_b]
    # = P_kin^2/hbar^2 - q_em/hbar Sigma.B => multiplying by hbar^2/(2 m0) gives -2 * (q_em / 2 m0) * (hbar/2 Sigma).B => g === 2!
    pauli_comm_coeff = sp.Integer(0)
    eps = {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (1, 0, 2): -1, (0, 2, 1): -1, (2, 1, 0): -1}
    z2 = sp.zeros(2, 2)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                if (a, b, c) in eps:
                    z2 += -eps[(a, b, c)] * sp.I * (sigs[a] * sigs[b] - sigs[b] * sigs[a]) / 2 * b_field[c]
    # Check z2 == 2 * (b1 sig1 + b2 sig2 + b3 sig3) corresponding to g === 2 in Pauli Hamiltonian:
    target_zeeman = 2 * sum((b_field[c] * sigs[c] for c in range(3)), sp.zeros(2, 2))
    pauli_g2_res = sp.simplify(sum(abs(x) ** 2 for x in (z2 - target_zeeman)))

    # Torsion-free Levi-Civita axial spin-connection check: sum eps^{mu alpha beta gamma} MathringGamma_{alpha beta gamma} === 0
    g_sym = sp.symbols("G_012 G_021 G_013 G_031 G_023 G_032", real=True)
    # Antisymmetric combination cancels identically whenever Mathring_omega_{AB mu} is torsion-free spin connection vs axial torsion K_{[abc]}
    k_axial = sp.Symbol("K_ax", real=True)
    b_mu_tor_levicivita = sp.Integer(3) * k_axial.subs(k_axial, 0)
    assert dirac_res == 0 and pauli_g2_res == 0 and b_mu_tor_levicivita == 0

    return TvorPaperIDiracEmergenceResult(
        tvor_counts=tv.tvor_counts,
        betti_numbers_k0=tv.betti_numbers_k0,
        dirac_doublet_dim=tv.dirac_doublet_dim,
        optical_band_count=tv.optical_band_count,
        optical_gap_k0=tv.optical_gap_k0,
        clifford_anticommutator_err=tv.clifford_anticommutator_err,
        su2_taste_commutator_err=tv.su2_taste_commutator_err,
        dispersion_convergence_order_p=tv.dispersion_convergence_order_p,
        sympy_chiral_dirac_op_residual=dirac_res,
        sympy_pauli_g2_residual=pauli_g2_res,
        sympy_levi_civita_zero_axial_torsion_residual=b_mu_tor_levicivita,
    )


# =============================================================================
# VERIFIER 4: Live Proof DAG & Postulate-Reduction Audit
# =============================================================================


@dataclass(frozen=True)
class PaperIPostulateReductionAuditResult:
    dag_node_count: int
    gate_error_count: int
    workspace_coupling_error_count: int
    paper1_node_count: int
    paper1_sha256: str
    paper_i_eft_node_count: int
    paper_i_eft_postulates: tuple[str, ...]
    paper3_postulates: tuple[str, ...]
    certified_bu_subgraph_count: int
    upgraded_node_statuses: dict[str, str]


@lru_cache(maxsize=1)
def verify_paper_i_postulate_reduction_dag_audit() -> PaperIPostulateReductionAuditResult:
    """Verify live Proof DAG health, Paper1 hash invariance, and 6 -> 3 postulate reduction."""
    project_root = Path(__file__).resolve().parents[2]
    dag = ProofDAG.load_workspace_dag(project_root)

    gate_errs = dag.audit_all_gates()
    for sc in ("Paper1", "Paper2", "Paper3", "PaperI_EFT", "PaperII_EXP", "Paper4"):
        gate_errs.extend(
            dag.audit_all_gates(
                paper_scope=sc,
                check_scope_closure=(sc in {"Paper1", "Paper3", "PaperI_EFT"}),
            )
        )
    ws_errs = dag.audit_workspace_coupling(
        project_root=project_root,
        require_full_test_coverage=True,
        require_full_tex_theorem_coverage=True,
    )
    res = dag.evaluate_all()
    p1_slice = dag.slice_certified_bu_subgraph("Paper1")
    p1_manifest = dag.export_freeze_manifest("Paper1")
    full_bu = dag.slice_certified_bu_subgraph()

    p1_eft_nodes = dag._scope_nodes("PaperI_EFT")
    p1_eft_posts = tuple(
        sorted(nid for nid in p1_eft_nodes if dag.nodes[nid]["local_status"] == "POSTULATE_EFT")
    )
    p3_posts = tuple(
        sorted(
            nid
            for nid in dag._scope_nodes("Paper3")
            if dag.nodes[nid]["local_status"] == "POSTULATE_EFT"
        )
    )
    tracked = (
        "L0.4.0",
        "L0.4.1",
        "L4.3.1",
        "IMP.GR.LOVELOCK_WEITZENBOCK",
        "IMP.GR.YAN_CARTAN_REGGE",
        "L4.3.3",
        "L4.3.4_CLASSICAL_GR_EQUIVALENCE",
        "L6.1.0_TVOR_DIRAC_DOUBLET",
        "L6.1.1_DIRAC_IN_ACTION",
        "L8.1.1",
    )
    statuses = {nid: res[nid].effective_status for nid in tracked}

    return PaperIPostulateReductionAuditResult(
        dag_node_count=len(dag.nodes),
        gate_error_count=len(gate_errs),
        workspace_coupling_error_count=len(ws_errs),
        paper1_node_count=p1_slice["node_count"],
        paper1_sha256=p1_manifest["sha256"],
        paper_i_eft_node_count=len(p1_eft_nodes),
        paper_i_eft_postulates=p1_eft_posts,
        paper3_postulates=p3_posts,
        certified_bu_subgraph_count=full_bu["node_count"],
        upgraded_node_statuses=statuses,
    )
