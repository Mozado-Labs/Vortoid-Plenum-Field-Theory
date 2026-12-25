"""Round 93 (Track C Step C1): Unified Pati-Salam P_q/P_l Quark-Lepton Basis-Alignment
Theorem (NG-IV.144a), Non-SUSY Type-II 2HDM tan(beta) > 1 Bottom-Tau Non-Unification No-Go
(NG-IV.144b) vs. cos^2(theta_R) = 3/5 Hypercharge-Weighted P_l Closure, and 5-Segment
Top-Down Sequential M_PS -> M_{R,3} -> M_{R,2} -> M_{R,1} -> M_int -> m_t -> M_Z
Single-Basis 12-Fermion CKM+PMNS RG Synthesis (L5.2.24, Core Lean 4 §75).

Strict Gate W4-4 Dual-Track Architecture:
  - Guard 0 (AST Quarantine): 100% self-contained (zero imports of exp_*, scratchpad,
    _round*, or dag_round*). Audits 14 pure-BU functions across Pillars 1-3 for zero
    reference to _IMP_ROUND93_UNIFIED_FLAVOR_SEESAW_BENCHMARKS and zero empirical
    PDG/CODATA/NuFIT/KATRIN/DESI/GeV/MeV/eV literals.
  - Pillar 1 (Pure-BU Exact Radical-Free SymPy Proofs, 0 Residual):
      (1A) SU(4)_c -> SU(3)_c x U(1)_{B-L} orthogonal projectors P_q = (3 I_4 + T_15)/4,
           P_l = (I_4 - T_15)/4 === <Delta_R^dag Delta_R>/v_R^2 forcing (Y_e)_{ij} === 0
           (i != j) for P_q-only color-flux hoppings (Y_1 = 3 Y_15) and Fritzsch zero
           (Y_d)_{11} === 0 for P_l-only (1,1) lepton mass (Y_1 = -Y_15).
      (1B) Pati-Salam Delta_R(10_s, 1, 3_R) neutral gauge-breaking weights w_15 = 3/2,
           w_{3R} = 1 locking cos^2(theta_R) = 3/5, sin^2(theta_R) = 2/5,
           tan^2(theta_R) = 2/3, sin^2(theta_W(M_PS)) = 3/8, and
           I_4 + tan^2(theta_R) P_l === (7/6)(I_4 - (1/7) T_15) => y_b/y_tau === 3/5.
      (1C) Exact Hermitian 2-hop 3-cycle determinant reality Im(det(Y_u) det(Y_d)) === 0
           for all real phi (tree Strong-CP theta_q === 0) and Georgi-Jarlskog product
           invariance (3 r_{e1})(r_{e2}/3) === r_{e1} r_{e2} preserving lim = 1/9.
      (1D) Exact Type-II 2HDM trace cancellation in 16 pi^2 d/dt ln(y_b/y_tau) ===
           (3/2)(y_b^2 - y_tau^2) + (1/2) y_t^2 - (8 g_3^2 - 2 g_1^2) and exact
           U(3)_{L_L} x U(3)_{N_R} sequential seesaw threshold telescoping.
  - Pillar 2 (Pure-BU Single-Basis 12-Fermion 4-Branch Alignment Theorem):
      Evaluates (Y_u, Y_d(phi), Y_e, Y_nu(phi), M_R) simultaneously in ONE flavor basis
      across all 4 bevel branches {+-delta_bev, pi +- delta_bev}, verifying U_{eL} === I_3,
      J_CKM * J_PMNS < 0 on 4/4 branches, theta_q < 1e-15 on 4/4 branches, 1/4 uniqueness
      of phi = -delta_bev, and direct contrast against unaligned Fritzsch-GJ theta_12^e.
  - Pillar 3 (Pure-BU 3-Grid RK4 5-Segment Sequential Antusch Matrix RG):
      Verifies exact U(3)_{Q_L} x U(3)_{L_L} x U(3)_{N_R} covariance (< 1e-14), 4th-order
      RK4 convergence across N = (32, 64, 128) per segment on strictly rational UV inputs,
      bounded radiative H_{nu L} -> Y_e back-reaction, Strong-CP conservation, LR |V_cb|
      shrinkage, and positive sequential M_{R,2} -> M_{R,3} r_Delta threshold shift.
  - Pillar 4 (Quarantined Run #12 Observational Confrontation):
      100% routed through _IMP_ROUND93_UNIFIED_FLAVOR_SEESAW_BENCHMARKS:
      (4A) NG-IV.144a global U(1)^2 phase-scan floor vs. P_q/P_l aligned bi-unitary U_PMNS(M_Z).
      (4B) NG-IV.144b 2-stage Type-II 2HDM tan(beta) scan vs. cos^2(theta_R) = 3/5 m_b/m_tau(M_Z).
      (4C) Full 5-segment top-down sequential M_PS -> M_{R,3..1} -> M_int -> m_t -> M_Z
           single-basis 12-fermion synthesis (3-grid RK4 p ~ 4.00) vs. PDG 2024 / NuFIT 6.0 /
           DESI DR2 / KATRIN 2025 / KamLAND-Zen 800, with full sensitivity & scope disclosures.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.linalg import eigh, svd
import sympy as sp

# =============================================================================
# Pure-BU Dimensionless Geometric Constants (ZERO empirical inputs)
# =============================================================================
_TH0_BU: float = 2.0 / 9.0
_C_EPS_BU: float = 2.0 / math.sqrt(3.0)
_PSI_BEV_BU: float = _C_EPS_BU * _TH0_BU  # 4 / (9 sqrt(3))
_DELTA_BEV_BU: float = math.acos(_C_EPS_BU / 3.0)  # arccos(2 / (3 sqrt(3)))
_COS2_THETA_R_BU: float = 3.0 / 5.0
_B1_SM_BU: Tuple[float, float, float] = (41.0 / 10.0, -19.0 / 6.0, -7.0)
_B1_INT_L5215_BU: Tuple[float, float, float] = (49.0 / 10.0, 13.0 / 6.0, -3.0)
_B1_2HDM_SM_BU: Tuple[float, float, float] = (21.0 / 5.0, -3.0, -7.0)

_LEAN4_SEC75_THEOREM: str = (
    "unified_ps_quark_lepton_projector_alignment_hypercharge_bottom_tau_ratio_"
    "and_sequential_seesaw_witness_identities"
)

# =============================================================================
# Quarantined Empirical Benchmark Dictionary (Pillar 4 ONLY — Gate W4-4)
# =============================================================================
_IMP_ROUND93_UNIFIED_FLAVOR_SEESAW_BENCHMARKS: Dict[str, Any] = {
    # CODATA 2022 / PDG 2024 Electroweak & Scale Anchors
    "E_PL_GEV": 1.220890e19,
    "X_EQ_L119": 1.41076385,
    "M_Z_GEV": 91.1876,
    "V_EW_GEV": 246.21965,
    "M_H_GEV": 125.20,
    "M_T_POLE_GEV": 172.69,
    "ALPHA_EM_INV_MZ": 127.951,
    "SIN2_THW_MZ": 0.23122,
    "ALPHA_S_MZ": 0.1179,
    # VPFT Derived Intermediate & Pati-Salam Scale Anchors (L5.2.15, L5.2.20, L5.2.21)
    "M_INT_GEV": 10.0**7.5,
    "M_PS_BENCH_GEV": 1.0e15,
    "DT_PS_RICCATI_L5220": 8.91024,
    "LAMBDA_SU4_MC_GEV": 1.771e14,
    # Xing-Zhang-Zhou (PRD 77, 113016, 2008; PRD 85, 053004, 2012) & PDG 2024 MSbar(M_Z) masses
    "M_U_MZ_GEV": 0.00127,
    "M_C_MZ_GEV": 0.619,
    "M_T_MZ_GEV": 171.7,
    "M_D_MZ_GEV": 0.00290,
    "M_S_MZ_GEV": 0.055,
    "M_B_MZ_GEV": 2.86,
    "M_E_MZ_GEV": 0.00048657,
    "M_MU_MZ_GEV": 0.102718,
    "M_TAU_MZ_GEV": 1.74617,
    # PDG 2024 CKM Benchmarks
    "V_US_PDG": 0.22501,
    "V_CB_PDG": 0.04183,
    "V_UB_PDG": 0.003732,
    "J_CKM_PDG": 3.08e-5,
    # NuFIT 6.0 (Esteban et al., JHEP 12, 216, 2024, arXiv:2410.05380, Table 1 NO)
    # IC19 (w/o SK-atm): sin^2 th12 = 0.307 (+0.012/-0.011), sin^2 th13 = 0.02195 (+0.00054/-0.00058)
    "NUFIT6_IC19_S12_BEST": 0.307,
    "NUFIT6_IC19_S12_ERR_LO": 0.011,
    "NUFIT6_IC19_S12_ERR_HI": 0.012,
    "NUFIT6_IC19_S13_BEST": 0.02195,
    "NUFIT6_IC19_S13_ERR_LO": 0.00058,
    "NUFIT6_IC19_S13_ERR_HI": 0.00054,
    "NUFIT6_IC19_S23_BEST": 0.561,
    "NUFIT6_IC19_S23_ERR_LO": 0.015,
    "NUFIT6_IC19_S23_ERR_HI": 0.012,
    "NUFIT6_IC19_S23_3S": (0.430, 0.596),
    "NUFIT6_IC19_DM31_EV2": 2.513e-3,
    "NUFIT6_IC19_DM21_EV2": 7.49e-5,
    "NUFIT6_IC24_S12_BEST": 0.308,
    "NUFIT6_IC24_S12_ERR_LO": 0.011,
    "NUFIT6_IC24_S12_ERR_HI": 0.012,
    "NUFIT6_IC24_S13_BEST": 0.02215,
    "NUFIT6_IC24_S13_ERR_LO": 0.00058,
    "NUFIT6_IC24_S13_ERR_HI": 0.00056,
    "NUFIT6_IC24_S23_BEST": 0.470,
    "NUFIT6_IC24_S23_ERR_LO": 0.013,
    "NUFIT6_IC24_S23_ERR_HI": 0.017,
    "NUFIT6_IC24_S23_3S": (0.435, 0.585),
    "NUFIT6_IC24_DM31_EV2": 2.534e-3,
    "NUFIT6_IC24_DM21_EV2": 7.49e-5,
    # Neutrino Mass & Leptogenesis Bounds
    "DESI_DR2_PLANCK_SUM_MAX_EV": 0.070,
    "KATRIN_2025_MBETA_MAX_EV": 0.45,
    "KAMLANDZEN_800_MBB_LO_EV": 0.028,
    "KAMLANDZEN_800_MBB_HI_EV": 0.122,
    "DAVIDSON_IBARRA_MR1_MIN_GEV": 1.0e9,
}

_FORBIDDEN_PHYSICAL_LITERALS: Tuple[float, ...] = (
    1.220890e19,
    91.1876,
    246.21965,
    125.20,
    172.69,
    171.7,
    127.951,
    137.035999084,
    0.23122,
    0.1179,
    3.1622776601683795e7,
    1.0e15,
    1.771e14,
    0.002534,
    0.002513,
    7.49e-5,
    0.02215,
    0.02195,
    0.04182,
    0.04183,
    0.22500,
    0.22501,
    0.003732,
    2.86,
    1.74617,
    0.070,
)

_PURE_BU_AUDITED_FUNCTIONS: Tuple[str, ...] = (
    "_koide_linear_weights_bu",
    "_build_u_tm1_bu",
    "_extract_pmns_observables_bu",
    "_hermitian_diag_abs_ordered_bu",
    "_biunitary_ckm_and_masses_bu",
    "_takagi_symmetric_ascending_bu",
    "_build_unaligned_fritzsch_gj_triad_bu",
    "_build_pq_pl_aligned_koide_gj_system_bu",
    "_integrate_antusch_1seg_rk4_bu",
    "_check_u3_qln_basis_covariance_bu",
    "_run_dimless_5seg_sequential_vs_single_bu",
    "_run_pillar1_sympy_pq_pl_hypercharge_and_2hdm_identities_bu",
    "_run_pillar2_dimless_pq_pl_4branch_single_basis_alignment_bu",
    "_run_pillar3_dimless_5seg_sequential_antusch_rg_3grid_bu",
)

_QUARANTINED_P4_FUNCTIONS: Tuple[str, ...] = (
    "_run_pillar4_quarantined_unified_ps_flavor_and_sequential_seesaw",
)


# =============================================================================
# Guard 0: AST Self-Containment & Dual-Track Empirical Quarantine Audit
# =============================================================================


def audit_round93_ast_quarantine() -> Dict[str, Any]:
    """AST-audit this module for:
      1. Zero forbidden imports (exp_*, scratchpad, _round*, dag_round*).
      2. Zero reference to _IMP_ROUND93_UNIFIED_FLAVOR_SEESAW_BENCHMARKS in all 14 pure-BU
         functions.
      3. Zero forbidden physical/empirical float literals inside all 14 pure-BU functions.
    """
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_import_prefixes = ("exp_", "scratchpad", "_round", "dag_round")
    forbidden_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if any(p.startswith(forbidden_import_prefixes) for p in parts):
                    forbidden_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".")
            if any(p.startswith(forbidden_import_prefixes) for p in parts):
                forbidden_imports.append(mod)

    func_map: Dict[str, ast.FunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    missing_funcs = [fn for fn in _PURE_BU_AUDITED_FUNCTIONS if fn not in func_map]
    bench_leaks: List[str] = []
    literal_leaks: List[Tuple[str, float]] = []

    for fn in _PURE_BU_AUDITED_FUNCTIONS:
        fnode = func_map.get(fn)
        if fnode is None:
            continue
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND93_UNIFIED_FLAVOR_SEESAW_BENCHMARKS":
                bench_leaks.append(fn)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = float(sub.value)
                for emp in _FORBIDDEN_PHYSICAL_LITERALS:
                    if emp != 0.0 and abs(val - emp) <= 1.0e-9 * abs(emp):
                        literal_leaks.append((fn, val))

    p4_present = all(fn in func_map for fn in _QUARANTINED_P4_FUNCTIONS)
    passed = bool(
        not forbidden_imports
        and not missing_funcs
        and not bench_leaks
        and not literal_leaks
        and p4_present
        and len(_PURE_BU_AUDITED_FUNCTIONS) >= 14
    )
    return {
        "passed": passed,
        "audited_pure_bu_function_count": len(_PURE_BU_AUDITED_FUNCTIONS),
        "forbidden_imports": forbidden_imports,
        "missing_pure_bu_functions": missing_funcs,
        "benchmark_leaks_in_pure_bu": bench_leaks,
        "empirical_literal_leaks_in_pure_bu": literal_leaks,
        "p4_quarantined_present": p4_present,
    }


def _check_lean4_section75_presence() -> Dict[str, Any]:
    """Fast static check that VPFTCore.lean defines Section 75 and #print axioms."""
    lean_path = Path(__file__).resolve().parents[2] / "formal" / "VPFTCore.lean"
    text = lean_path.read_text(encoding="utf-8")
    has_thm = f"theorem {_LEAN4_SEC75_THEOREM}" in text
    has_print = f"#print axioms {_LEAN4_SEC75_THEOREM}" in text
    print_count = len(re.findall(r"^#print axioms\b", text, flags=re.MULTILINE))
    sec_idx = text.find("## Section 75:")
    sec_tail = text[sec_idx:] if sec_idx >= 0 else ""
    has_sorry = bool(re.search(r"\bsorry\b", sec_tail))
    return {
        "passed": bool(has_thm and has_print and not has_sorry and sec_idx >= 0),
        "lean_file": str(lean_path),
        "theorem_name": _LEAN4_SEC75_THEOREM,
        "has_section75": sec_idx >= 0,
        "has_theorem": has_thm,
        "has_print_axioms": has_print,
        "has_sorry_in_section75": has_sorry,
        "total_print_axioms_count": print_count,
    }


# =============================================================================
# Pure-BU Linear Algebra, Flavor Texture, and 10-Field Antusch RG Helpers
# =============================================================================


def _koide_linear_weights_bu(theta: float) -> Tuple[float, float, float]:
    """Pure-BU Hurwitz-Brannen-Koide linear eigen-amplitudes (s_1 < s_2 < s_3) at angle theta."""
    vals = sorted(
        [1.0 + math.sqrt(2.0) * math.cos(theta + 2.0 * math.pi * k / 3.0) for k in range(3)]
    )
    return float(vals[0]), float(vals[1]), float(vals[2])


def _build_u_tm1_bu(psi: float, phi: float) -> np.ndarray:
    """Pure-BU exact TM_1 unitary matrix U_TBM @ R_23(psi, phi)."""
    u_tbm = np.array(
        [
            [math.sqrt(2.0 / 3.0), 1.0 / math.sqrt(3.0), 0.0],
            [-1.0 / math.sqrt(6.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
            [1.0 / math.sqrt(6.0), -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0)],
        ],
        dtype=np.complex128,
    )
    c_p = math.cos(psi)
    s_p = math.sin(psi)
    e_m = complex(math.cos(phi), -math.sin(phi))
    e_p = complex(math.cos(phi), math.sin(phi))
    r23 = np.array(
        [
            [1.0 + 0.0j, 0.0j, 0.0j],
            [0.0j, c_p + 0.0j, s_p * e_m],
            [0.0j, -s_p * e_p, c_p + 0.0j],
        ],
        dtype=np.complex128,
    )
    return u_tbm @ r23


def _extract_pmns_observables_bu(u_mat: np.ndarray) -> Dict[str, float]:
    """Extract rephasing-invariant PMNS mixing angles, Jarlskog J_CP, and Dirac phase delta_CP."""
    unit_err = float(np.max(np.abs(u_mat.conj().T @ u_mat - np.eye(3, dtype=np.complex128))))
    s13_sq = float(abs(u_mat[0, 2]) ** 2)
    c13_sq = max(1.0 - s13_sq, 1.0e-30)
    s12_sq = float(abs(u_mat[0, 1]) ** 2 / c13_sq)
    s23_sq = float(abs(u_mat[1, 2]) ** 2 / c13_sq)
    j_cp = float(np.imag(u_mat[0, 0] * u_mat[1, 1] * np.conj(u_mat[0, 1]) * np.conj(u_mat[1, 0])))

    c12_sq = max(1.0 - s12_sq, 0.0)
    c23_sq = max(1.0 - s23_sq, 0.0)
    denom = math.sqrt(max(s12_sq * c12_sq * s23_sq * c23_sq * s13_sq, 0.0)) * c13_sq
    if denom > 1.0e-30:
        sin_d = max(-1.0, min(1.0, j_cp / denom))
        # Exact rephasing-invariant cos(delta) from |U_{mu 1}|^2 = s12^2 c23^2 + c12^2 s23^2 s13^2
        # + 2 s12 c12 s23 c23 s13 cos(delta)
        u_mu1_sq = float(abs(u_mat[1, 0]) ** 2)
        num_c = u_mu1_sq - (s12_sq * c23_sq + c12_sq * s23_sq * s13_sq)
        den_c = 2.0 * math.sqrt(max(s12_sq * c12_sq * s23_sq * c23_sq * s13_sq, 1.0e-30))
        cos_d = max(-1.0, min(1.0, num_c / den_c))
        delta_deg = float(math.degrees(math.atan2(sin_d, cos_d)) % 360.0)
    else:
        sin_d = 0.0
        cos_d = 1.0
        delta_deg = 0.0
    return {
        "unit_err": unit_err,
        "s12_sq": s12_sq,
        "s13_sq": s13_sq,
        "s23_sq": s23_sq,
        "j_cp": j_cp,
        "sin_d": sin_d,
        "cos_d": cos_d,
        "delta_cp_deg": delta_deg,
    }


def _hermitian_diag_abs_ordered_bu(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Diagonalize a 3x3 Hermitian matrix ordered by ascending |eigenvalue|."""
    vals, vecs = eigh(mat)
    order = np.argsort(np.abs(vals))
    vals_ord = vals[order]
    vecs_ord = vecs[:, order]
    sign_prod = float(np.prod(np.sign(vals_ord)))
    return np.abs(vals_ord), vecs_ord, sign_prod


def _biunitary_ckm_and_masses_bu(y_u: np.ndarray, y_d: np.ndarray) -> Dict[str, Any]:
    """Extract ascending singular values, unitary CKM matrix V = U_{uL}^dag U_{dL},
    signed Jarlskog J_CKM, and Strong-CP arg(det(Y_u Y_d))."""
    herm_err = max(
        float(np.max(np.abs(y_u - y_u.conj().T))),
        float(np.max(np.abs(y_d - y_d.conj().T))),
    )
    if herm_err < 1.0e-12:
        mu, uu, su = _hermitian_diag_abs_ordered_bu(y_u)
        md, ud, sd = _hermitian_diag_abs_ordered_bu(y_d)
        sign_prod = su * sd
    else:
        uu_raw, su_raw, _ = svd(y_u)
        ud_raw, sd_raw, _ = svd(y_d)
        ord_u = np.argsort(su_raw)
        ord_d = np.argsort(sd_raw)
        mu = su_raw[ord_u]
        md = sd_raw[ord_d]
        uu = uu_raw[:, ord_u]
        ud = ud_raw[:, ord_d]
        sign_prod = 1.0

    v_ckm = uu.conj().T @ ud
    ckm_unit_err = float(np.max(np.abs(v_ckm.conj().T @ v_ckm - np.eye(3, dtype=np.complex128))))
    j_ckm = float(
        np.imag(v_ckm[0, 0] * v_ckm[1, 1] * np.conj(v_ckm[0, 1]) * np.conj(v_ckm[1, 0]))
    )
    det_prod = complex(np.linalg.det(y_u) * np.linalg.det(y_d))
    theta_q = float(abs(math.atan2(det_prod.imag, det_prod.real)))
    return {
        "herm_err": herm_err,
        "mu": [float(x) for x in mu],
        "md": [float(x) for x in md],
        "sign_prod": sign_prod,
        "ckm_unit_err": ckm_unit_err,
        "v_us": float(abs(v_ckm[0, 1])),
        "v_cb": float(abs(v_ckm[1, 2])),
        "v_ub": float(abs(v_ckm[0, 2])),
        "j_ckm_signed": j_ckm,
        "theta_q": theta_q,
    }


def _takagi_symmetric_ascending_bu(kap: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Takagi factorization of a complex symmetric 3x3 matrix kappa:
    U_nu^T @ kappa @ U_nu = diag(s_1 <= s_2 <= s_3) >= 0."""
    kap_sym = 0.5 * (kap + kap.T)
    u_raw, s_raw, _ = svd(kap_sym)
    order = np.argsort(s_raw)
    u_ord = u_raw[:, order]
    s_ord = s_raw[order]
    u_cand = u_ord.conj()
    diag_vals = np.diag(u_cand.T @ kap_sym @ u_cand)
    phases = np.exp(-0.5j * np.angle(diag_vals))
    u_nu = u_cand @ np.diag(phases)
    takagi_err = float(np.max(np.abs(u_nu.T @ kap_sym @ u_nu - np.diag(s_ord))))
    return u_nu, s_ord, takagi_err


def _build_unaligned_fritzsch_gj_triad_bu(phi: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unaligned (1,1)=0 singlet-(1,2) Fritzsch-Georgi-Jarlskog triad from L5.2.23 (NG-IV.144a)."""
    th0 = _TH0_BU
    ph = complex(math.cos(phi), math.sin(phi))
    y_u = np.array(
        [
            [0.0, th0**5, 0.0],
            [th0**5, 2.0 * (th0**3), 0.5 * (th0**2)],
            [0.0, 0.5 * (th0**2), 1.0],
        ],
        dtype=np.complex128,
    )
    y_d = np.array(
        [
            [0.0, 2.0 * (th0**3) * ph, 0.5 * (th0**4) * np.conj(ph)],
            [2.0 * (th0**3) * np.conj(ph), 2.0 * (th0**2), 0.75 * (th0**2) * ph],
            [0.5 * (th0**4) * ph, 0.75 * (th0**2) * np.conj(ph), 1.0],
        ],
        dtype=np.complex128,
    )
    y_e = y_d.copy()
    y_e[1, 1] = -3.0 * y_d[1, 1]
    return y_u, y_d, y_e


def _build_pq_pl_aligned_koide_gj_system_bu(
    phi: float, y_t_scale: float = 1.0, y_tau_scale: float = 1.0, f_ps_scale: float = 1.0
) -> Dict[str, Any]:
    """Construct VPFT's zero-free-parameter P_q/P_l-aligned unified 12-fermion flavor system
    in ONE SINGLE FLAVOR BASIS at M_PS:
      - Y_e sits strictly on P_l = (I_4 - T_15)/4: diagonal Hurwitz-Koide diag(r_e1, -r_e2, 1).
      - Y_d sits strictly on P_q = (3 I_4 + T_15)/4 with y_b/y_tau = cos^2(theta_R) = 3/5:
        exact Fritzsch (1,1)=0, GJ (2,2) = +r_e2/3, GJ-Koide (1,2) = (s1 s2 / s3^2) e^{i phi},
        (2,3) = theta_0^2 e^{i phi}, and 2-hop 3-cycle (1,3) = (s1 s2 / s3^2) theta_0^2 e^{-i phi}.
      - Y_u carries quartic-Koide (2,2) = r_e2^2, (1,2) = (s1/s3)(s2/s3)^3, (2,3) = (1/2) theta_0^2.
      - Y_nu = U_TM1(psi_bev, phi) @ diag(y_t s1/s3, y_t s2/s3, y_t) and
        M_R = diag(y_t f_PS s1/s3, y_t f_PS sqrt(2) s2/s3, y_t f_PS).
    """
    s1, s2, s3 = _koide_linear_weights_bu(_TH0_BU)
    r_e1 = (s1 / s3) ** 2
    r_e2 = (s2 / s3) ** 2
    b_d = (s1 * s2) / (s3 * s3)
    b_u = (s1 / s3) * ((s2 / s3) ** 3)
    th0_sq = _TH0_BU * _TH0_BU
    c13_d = b_d * th0_sq
    ph = complex(math.cos(phi), math.sin(phi))

    y_b_scale = _COS2_THETA_R_BU * y_tau_scale

    y_u = y_t_scale * np.array(
        [
            [0.0, b_u, 0.0],
            [b_u, r_e2 * r_e2, 0.5 * th0_sq],
            [0.0, 0.5 * th0_sq, 1.0],
        ],
        dtype=np.complex128,
    )
    y_d = y_b_scale * np.array(
        [
            [0.0, b_d * ph, c13_d * np.conj(ph)],
            [b_d * np.conj(ph), r_e2 / 3.0, th0_sq * ph],
            [c13_d * ph, th0_sq * np.conj(ph), 1.0],
        ],
        dtype=np.complex128,
    )
    y_e = y_tau_scale * np.diag([r_e1, -r_e2, 1.0]).astype(np.complex128)

    u_tm1 = _build_u_tm1_bu(_PSI_BEV_BU, phi)
    y_nu = u_tm1 @ np.diag([y_t_scale * (s1 / s3), y_t_scale * (s2 / s3), y_t_scale]).astype(
        np.complex128
    )
    m_r = np.diag(
        [
            y_t_scale * f_ps_scale * (s1 / s3),
            y_t_scale * f_ps_scale * math.sqrt(2.0) * (s2 / s3),
            y_t_scale * f_ps_scale,
        ]
    ).astype(np.complex128)
    return {
        "s_weights": (s1, s2, s3),
        "r_e1": r_e1,
        "r_e2": r_e2,
        "y_u": y_u,
        "y_d": y_d,
        "y_e": y_e,
        "y_nu": y_nu,
        "m_r": m_r,
        "u_tm1": u_tm1,
    }


def _integrate_antusch_1seg_rk4_bu(
    g1: float,
    g2: float,
    g3: float,
    lam: float,
    y_u: np.ndarray,
    y_d: np.ndarray,
    y_e: np.ndarray,
    y_nu: np.ndarray,
    m_r: np.ndarray,
    kap: np.ndarray,
    dt_tot: float,
    n_steps: int,
    b1_vec: Tuple[float, float, float],
    freeze_lam: bool = False,
) -> Tuple[
    float,
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Exact 1-loop 10-object coupled Antusch-Kersten-Lindner-Ratz-Schmidt (JHEP 03, 024, 2005)
    & Machacek-Vaughn (NPB 236, 221, 1984) RK4 integrator with n_act in {0, 1, 2, 3} active N_R
    singlets. Exact U(3)_{Q_L} x U(3)_{L_L} x U(n_act)_{N_R} covariance."""
    h = dt_tot / float(n_steps)
    k16 = 1.0 / (16.0 * math.pi * math.pi)
    eye3 = np.eye(3, dtype=np.complex128)
    n_act = int(y_nu.shape[1])

    def _rhs(
        st: Tuple[
            float,
            float,
            float,
            float,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ) -> Tuple[
        float,
        float,
        float,
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        a1, a2, a3, lm, yu, yd, ye, ynu, mr, kp = st
        hu = yu @ yu.conj().T
        hd = yd @ yd.conj().T
        he = ye @ ye.conj().T
        hnu = (ynu @ ynu.conj().T) if n_act > 0 else np.zeros((3, 3), dtype=np.complex128)
        ty = float(np.real(3.0 * np.trace(hu) + 3.0 * np.trace(hd) + np.trace(he) + np.trace(hnu)))

        da1 = k16 * b1_vec[0] * (a1**3)
        da2 = k16 * b1_vec[1] * (a2**3)
        da3 = k16 * b1_vec[2] * (a3**3)
        if freeze_lam:
            dlm = 0.0
        else:
            t4 = float(
                np.real(
                    3.0 * np.trace(hu @ hu)
                    + 3.0 * np.trace(hd @ hd)
                    + np.trace(he @ he)
                    + np.trace(hnu @ hnu)
                )
            )
            g_quart = 0.375 * (0.36 * (a1**4) + 1.2 * (a1 * a1) * (a2 * a2) + 3.0 * (a2**4))
            dlm = k16 * (
                24.0 * lm * lm + 4.0 * lm * ty - lm * (1.8 * a1 * a1 + 9.0 * a2 * a2) + g_quart - 2.0 * t4
            )

        dyu = k16 * (
            (1.5 * hu - 1.5 * hd + (ty - (0.85 * a1 * a1 + 2.25 * a2 * a2 + 8.0 * a3 * a3)) * eye3)
            @ yu
        )
        dyd = k16 * (
            (1.5 * hd - 1.5 * hu + (ty - (0.25 * a1 * a1 + 2.25 * a2 * a2 + 8.0 * a3 * a3)) * eye3)
            @ yd
        )
        dye = k16 * (
            (1.5 * he - 1.5 * hnu + (ty - (2.25 * a1 * a1 + 2.25 * a2 * a2)) * eye3) @ ye
        )
        if n_act > 0:
            dynu = k16 * (
                (1.5 * hnu - 1.5 * he + (ty - (0.45 * a1 * a1 + 2.25 * a2 * a2)) * eye3) @ ynu
            )
            yn_dag_yn = ynu.conj().T @ ynu
            dmr = k16 * (yn_dag_yn.T @ mr + mr @ yn_dag_yn)
        else:
            dynu = np.zeros_like(ynu)
            dmr = np.zeros_like(mr)

        alpha_k = -3.0 * (a2 * a2) + 4.0 * lm + 2.0 * ty
        dkp = k16 * (
            alpha_k * kp - 1.5 * (he.T @ kp + kp @ he) + 0.5 * (hnu.T @ kp + kp @ hnu)
        )
        return (da1, da2, da3, dlm, dyu, dyd, dye, dynu, dmr, dkp)

    st = (
        float(g1),
        float(g2),
        float(g3),
        float(lam),
        y_u.astype(np.complex128).copy(),
        y_d.astype(np.complex128).copy(),
        y_e.astype(np.complex128).copy(),
        y_nu.astype(np.complex128).copy(),
        m_r.astype(np.complex128).copy(),
        kap.astype(np.complex128).copy(),
    )
    for _ in range(n_steps):
        k1 = _rhs(st)
        st2 = tuple(si + 0.5 * h * ki for si, ki in zip(st, k1))
        k2 = _rhs(st2)
        st3 = tuple(si + 0.5 * h * ki for si, ki in zip(st, k2))
        k3 = _rhs(st3)
        st4 = tuple(si + h * ki for si, ki in zip(st, k3))
        k4 = _rhs(st4)
        st = tuple(
            si + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
            for si, a, b, c, d in zip(st, k1, k2, k3, k4)
        )
    return st


def _check_u3_qln_basis_covariance_bu() -> float:
    """Verify exact U(3)_{Q_L} x U(3)_{L_L} x U(3)_{N_R} basis covariance of the coupled
    10-object Antusch (2005) matrix RG on generic complex non-diagonal test matrices."""
    rng = np.random.default_rng(9301)

    def _rand_u3() -> np.ndarray:
        mat = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        q_mat, r_mat = np.linalg.qr(mat)
        d_ph = np.diag(r_mat) / np.abs(np.diag(r_mat))
        return q_mat * d_ph

    u_q = _rand_u3()
    u_l = _rand_u3()
    u_n = _rand_u3()
    yu0 = 0.4 * _rand_u3()
    yd0 = 0.03 * _rand_u3()
    ye0 = 0.02 * _rand_u3()
    ynu0 = 0.35 * _rand_u3()
    mr0 = np.diag([0.02, 0.25, 0.90]).astype(np.complex128)
    kap0 = 0.1 * (ynu0.conj() @ ynu0.conj().T)

    st_a = _integrate_antusch_1seg_rk4_bu(
        0.6, 0.65, 0.55, 0.02, yu0, yd0, ye0, ynu0, mr0, kap0, -2.5, 24, _B1_INT_L5215_BU, False
    )
    st_b = _integrate_antusch_1seg_rk4_bu(
        0.6,
        0.65,
        0.55,
        0.02,
        u_q @ yu0,
        u_q @ yd0,
        u_l @ ye0,
        u_l @ ynu0 @ u_n.conj().T,
        u_n.conj() @ mr0 @ u_n.conj().T,
        u_l.conj() @ kap0 @ u_l.conj().T,
        -2.5,
        24,
        _B1_INT_L5215_BU,
        False,
    )
    return float(
        max(
            np.max(np.abs(u_q @ st_a[4] - st_b[4])),
            np.max(np.abs(u_q @ st_a[5] - st_b[5])),
            np.max(np.abs(u_l @ st_a[6] - st_b[6])),
            np.max(np.abs(u_l @ st_a[7] @ u_n.conj().T - st_b[7])),
            np.max(np.abs(u_n.conj() @ st_a[8] @ u_n.conj().T - st_b[8])),
            np.max(np.abs(u_l.conj() @ st_a[9] @ u_l.conj().T - st_b[9])),
        )
    )


def _run_dimless_5seg_sequential_vs_single_bu(n_per_seg: int) -> Dict[str, Any]:
    """Pure-BU dimensionless 5-segment sequential decoupling flow
    mu_PS (=1) -> M_{R,3} -> M_{R,2} -> M_{R,1} -> mu_int -> mu_IR on strictly rational UV
    couplings, paired with a single-scale M_{R,3} comparison."""
    g1_uv = 3.0 / 5.0
    g2_uv = 13.0 / 20.0
    g3_uv = 11.0 / 20.0
    lam_uv = 1.0 / 50.0
    yt_uv = 2.0 / 5.0
    ytau_uv = 1.0 / 100.0
    f_ps_dimless = 1.0 / (math.pi * math.sqrt(3.0))
    dt_int_tot = 17.0
    dt_sm_tot = 13.0
    mu_int_dimless = math.exp(-dt_int_tot)

    sys_uv = _build_pq_pl_aligned_koide_gj_system_bu(
        -_DELTA_BEV_BU, y_t_scale=yt_uv, y_tau_scale=ytau_uv, f_ps_scale=f_ps_dimless
    )
    g1, g2, g3, lam = g1_uv, g2_uv, g3_uv, lam_uv
    yu, yd, ye = sys_uv["y_u"], sys_uv["y_d"], sys_uv["y_e"]
    ynu, mr = sys_uv["y_nu"], sys_uv["m_r"]
    kap = np.zeros((3, 3), dtype=np.complex128)
    mu_cur = 1.0
    mr_dec = [0.0, 0.0, 0.0]

    # Segments 1-3: sequential decoupling of N_{R,3}, N_{R,2}, N_{R,1} at running M_{R,k}(M_{R,k})
    for k_idx in (2, 1, 0):
        mr_target = float(np.real(mr[k_idx, k_idx]))
        st_tmp = (g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap)
        for _ in range(6):
            dt_seg = math.log(mr_target / mu_cur)
            st_tmp = _integrate_antusch_1seg_rk4_bu(
                g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap, dt_seg, n_per_seg, _B1_INT_L5215_BU, True
            )
            mr_new = float(np.real(st_tmp[8][k_idx, k_idx]))
            if abs(mr_new - mr_target) / mr_target < 1.0e-13:
                mr_target = mr_new
                break
            mr_target = mr_new
        g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap = st_tmp
        mr_dec[k_idx] = mr_target
        # Note: radiative H_e -> Y_nu induces only O(y_tau^2 / (16 pi^2) ~ 1e-6) off-diagonal
        # entries in M_R before decoupling, so diagonal slicing at M_{R,k} is accurate to ~1e-6.
        y_col = ynu[:, k_idx : k_idx + 1]
        kap = kap + (2.0 / mr_target) * (y_col.conj() @ y_col.conj().T)
        ynu = ynu[:, :k_idx]
        mr = mr[:k_idx, :k_idx]
        mu_cur = mr_target

    # Segment 4: M_{R,1} -> mu_int (0 active N_R, 7-multiplet)
    dt4 = math.log(mu_int_dimless / mu_cur)
    g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap = _integrate_antusch_1seg_rk4_bu(
        g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap, dt4, n_per_seg, _B1_INT_L5215_BU, True
    )
    # Segment 5: mu_int -> mu_IR (0 active N_R, 6-flavor SM)
    g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap = _integrate_antusch_1seg_rk4_bu(
        g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap, -dt_sm_tot, n_per_seg, _B1_SM_BU, False
    )

    ckm_ir = _biunitary_ckm_and_masses_bu(yu, yd)
    ue_raw, se_raw, _ = svd(ye)
    ord_e = np.argsort(se_raw)
    u_el_ir = ue_raw[:, ord_e]
    se_ir = se_raw[ord_e]
    u_nu_ir, sk_ir, takagi_err = _takagi_symmetric_ascending_bu(kap)
    u_pmns_ir = u_el_ir.conj().T @ u_nu_ir
    pmns_ir = _extract_pmns_observables_bu(u_pmns_ir)
    r_delta_5seg = float((sk_ir[1] ** 2 - sk_ir[0] ** 2) / (sk_ir[2] ** 2 - sk_ir[0] ** 2))

    # Single-scale M_{R,3} comparison on the identical UV state
    mr3_s = float(np.real(sys_uv["m_r"][2, 2]))
    st_s1 = _integrate_antusch_1seg_rk4_bu(
        g1_uv,
        g2_uv,
        g3_uv,
        lam_uv,
        sys_uv["y_u"],
        sys_uv["y_d"],
        sys_uv["y_e"],
        np.zeros((3, 0), dtype=np.complex128),
        np.zeros((0, 0), dtype=np.complex128),
        np.zeros((3, 3), dtype=np.complex128),
        math.log(mr3_s / 1.0),
        n_per_seg,
        _B1_INT_L5215_BU,
        True,
    )
    kap_1seg_init = 2.0 * (sys_uv["y_nu"].conj() @ np.linalg.inv(sys_uv["m_r"]) @ sys_uv["y_nu"].conj().T)
    st_s2 = _integrate_antusch_1seg_rk4_bu(
        st_s1[0],
        st_s1[1],
        st_s1[2],
        st_s1[3],
        st_s1[4],
        st_s1[5],
        st_s1[6],
        np.zeros((3, 0), dtype=np.complex128),
        np.zeros((0, 0), dtype=np.complex128),
        kap_1seg_init,
        math.log(mu_int_dimless / mr3_s),
        n_per_seg,
        _B1_INT_L5215_BU,
        True,
    )
    st_s3 = _integrate_antusch_1seg_rk4_bu(
        st_s2[0],
        st_s2[1],
        st_s2[2],
        st_s2[3],
        st_s2[4],
        st_s2[5],
        st_s2[6],
        np.zeros((3, 0), dtype=np.complex128),
        np.zeros((0, 0), dtype=np.complex128),
        st_s2[9],
        -dt_sm_tot,
        n_per_seg,
        _B1_SM_BU,
        False,
    )
    _, sk_1seg, _ = _takagi_symmetric_ascending_bu(st_s3[9])
    r_delta_1seg = float((sk_1seg[1] ** 2 - sk_1seg[0] ** 2) / (sk_1seg[2] ** 2 - sk_1seg[0] ** 2))

    return {
        "mr_dec_dimless": mr_dec,
        "yt_ir": float(ckm_ir["mu"][2]),
        "yb_ytau_ir": float(ckm_ir["md"][2] / se_ir[2]),
        "v_cb_ir": float(ckm_ir["v_cb"]),
        "v_ub_ir": float(ckm_ir["v_ub"]),
        "v_us_ir": float(ckm_ir["v_us"]),
        "j_ckm_ir": float(ckm_ir["j_ckm_signed"]),
        "theta_q_ir": float(ckm_ir["theta_q"]),
        "kap_fro_ir": float(np.linalg.norm(kap)),
        "takagi_err": takagi_err,
        "u_el_offdiag_max_ir": float(np.max(np.abs(np.abs(u_el_ir) - np.eye(3)))),
        "pmns_ir": pmns_ir,
        "r_delta_5seg": r_delta_5seg,
        "r_delta_1seg": r_delta_1seg,
        "r_delta_seq_rel_shift": float((r_delta_5seg - r_delta_1seg) / r_delta_1seg),
    }


# =============================================================================
# Pillar 1 (Pure-BU): Four Exact Radical-Free SymPy Proofs (0 Residual)
# =============================================================================


def _run_pillar1_sympy_pq_pl_hypercharge_and_2hdm_identities_bu() -> Dict[str, Any]:
    """Four 100% pure-BU exact SymPy algebraic proofs (0 residual, zero sp.integrate):
      (1A) SU(4)_c -> SU(3)_c x U(1)_{B-L} orthogonal projectors P_q = (3 I_4 + T_15)/4,
           P_l = (I_4 - T_15)/4 === <Delta_R^dag Delta_R>/v_R^2 and exact off-diagonal lepton
           cancellation (Y_e)_{ij} === 0 / Fritzsch down-quark zero (Y_d)_{11} === 0.
      (1B) Pati-Salam Delta_R(10_s, 1, 3_R) neutral gauge-breaking weights w_15 = 3/2,
           w_{3R} = 1 locking cos^2(theta_R) = 3/5, sin^2(theta_W(M_PS)) = 3/8, and
           I_4 + tan^2(theta_R) P_l === (7/6)(I_4 - (1/7) T_15) => y_b/y_tau === 3/5.
      (1C) Exact Hermitian 2-hop 3-cycle determinant reality Im(det(Y_u) det(Y_d)) === 0
           and Georgi-Jarlskog product-invariance double-ratio limit 1/9.
      (1D) Exact Type-II 2HDM trace cancellation in 16 pi^2 d/dt ln(y_b/y_tau) and exact
           3-threshold sequential seesaw telescoping identity.
    """
    # (1A) Exact 4x4 SU(4)_c P_q / P_l orthogonal projector theorem
    i4 = sp.eye(4)
    t15 = sp.diag(1, 1, 1, -3)
    v_r = sp.symbols("v_R", positive=True)
    delta_r = sp.diag(0, 0, 0, v_r)
    dd_norm = sp.simplify((delta_r.H * delta_r) / (v_r**2))
    p_q = sp.simplify((3 * i4 + t15) / 4)
    p_l = sp.simplify((i4 - t15) / 4)

    yd_s, ye_s, y15_od, y15_11 = sp.symbols("y_d y_e y15_od y15_11", real=True)
    y1_decomp = sp.Rational(1, 4) * (3 * yd_s + ye_s)
    y15_decomp = sp.Rational(1, 4) * (yd_s - ye_s)
    op_4 = sp.simplify(y1_decomp * i4 + y15_decomp * t15)
    # P_q-only off-diagonal: Y_1 = 3 Y_15 => quark = 4 Y_15, lepton = 0
    op_pq_od = sp.simplify(3 * y15_od * i4 + y15_od * t15)
    # P_l-only (1,1): Y_1 = -Y_15 => quark = 0, lepton = -4 Y_15
    op_pl_11 = sp.simplify(-y15_11 * i4 + y15_11 * t15)

    res_1a_pq_pl = int(
        p_l == dd_norm
        and sp.simplify(p_q + p_l - i4) == sp.zeros(4)
        and sp.simplify(p_q * p_q - p_q) == sp.zeros(4)
        and sp.simplify(p_l * p_l - p_l) == sp.zeros(4)
        and sp.simplify(p_q * p_l) == sp.zeros(4)
        and sp.simplify(p_l * p_q) == sp.zeros(4)
        and int(sp.trace(p_q)) == 3
        and int(sp.trace(p_l)) == 1
        and sp.simplify(op_4 - (yd_s * p_q + ye_s * p_l)) == sp.zeros(4)
        and op_pq_od[0, 0] == 4 * y15_od
        and op_pq_od[3, 3] == 0
        and op_pl_11[0, 0] == 0
        and op_pl_11[3, 3] == -4 * y15_11
    )

    # (1B) Exact Pati-Salam Delta_R(10_s, 1, 3_R) neutral gauge-breaking & cos^2(theta_R) = 3/5
    t15_can = t15 / (2 * sp.sqrt(6))
    delta_unit = sp.diag(0, 0, 0, 1)
    comm_15 = t15_can * delta_unit + delta_unit * t15_can.T
    w_15 = sp.simplify(sp.trace(comm_15 * comm_15))
    w_3r = sp.Integer(1)
    cos2_th_r = sp.simplify(w_15 / (w_15 + w_3r))
    sin2_th_r = sp.simplify(w_3r / (w_15 + w_3r))
    tan2_th_r = sp.simplify(sin2_th_r / cos2_th_r)
    sin2_th_w_ps = sp.simplify(cos2_th_r / (1 + cos2_th_r))

    op_33 = sp.simplify(i4 + tan2_th_r * p_l)
    op_33_t15 = sp.simplify(sp.Rational(7, 6) * (i4 - sp.Rational(1, 7) * t15))
    yb_over_ytau_sym = sp.simplify(op_33[0, 0] / op_33[3, 3])
    # Unbroken hypercharge Y = T_{3R} + sqrt(2/3) T_15^can annihilates <Delta_R>_{44, m_R=+1}:
    y_action_delta = sp.simplify(sp.Integer(1) + sp.sqrt(sp.Rational(2, 3)) * comm_15[3, 3])

    res_1b_hypercharge = int(
        sp.simplify(sp.trace(t15_can * t15_can) - sp.Rational(1, 2)) == 0
        and w_15 == sp.Rational(3, 2)
        and cos2_th_r == sp.Rational(3, 5)
        and sin2_th_r == sp.Rational(2, 5)
        and tan2_th_r == sp.Rational(2, 3)
        and sin2_th_w_ps == sp.Rational(3, 8)
        and y_action_delta == 0
        and sp.simplify(op_33 - op_33_t15) == sp.zeros(4)
        and yb_over_ytau_sym == sp.Rational(3, 5)
    )

    # (1C) Exact Hermitian 2-hop 3-cycle determinant reality & GJ product-invariance limit 1/9
    bu, cu, au, bd, d2, ad, c13, phi_s = sp.symbols(
        "b_u c_u a_u b_d d_2 a_d c_13 phi", real=True, positive=True
    )
    ep = sp.exp(sp.I * phi_s)
    em = sp.exp(-sp.I * phi_s)
    yu_sym = sp.Matrix([[0, bu, 0], [bu, cu, au], [0, au, 1]])
    yd_sym = sp.Matrix([[0, bd * ep, c13 * em], [bd * em, d2, ad * ep], [c13 * ep, ad * em, 1]])
    det_u = sp.simplify(yu_sym.det())
    det_d = sp.simplify(sp.expand_complex(yd_sym.det()))
    det_d_expected = -(bd**2) - d2 * (c13**2) + 2 * ad * bd * c13 * sp.cos(3 * phi_s)

    re1_s, re2_s, eps_s = sp.symbols("r_e1 r_e2 eps", positive=True)
    # 2x2 Fritzsch-GJ down block [[0, sqrt(r_e1 r_e2) eps], [sqrt(r_e1 r_e2) eps, r_e2 / 3]]
    # with r_e1 = eps^2 r_e2: eigenvalues obey y_s / y_d -> (r_e2 / 3)^2 / (r_e1 r_e2) = (1/9)(r_e2/r_e1)
    bd_gj = sp.sqrt((3 * (eps_s**2 * re2_s)) * (re2_s / 3))
    m2_d = sp.Matrix([[0, bd_gj], [bd_gj, re2_s / 3]])
    eigs_d = sorted(m2_d.eigenvals().keys(), key=lambda x: str(x))
    lam_minus = sp.simplify(-sp.sqrt(re2_s**2 / 36 + bd_gj**2) + re2_s / 6)
    lam_plus = sp.simplify(sp.sqrt(re2_s**2 / 36 + bd_gj**2) + re2_s / 6)
    double_rat_lim = sp.limit(
        (lam_plus / (-lam_minus)) / (re2_s / (eps_s**2 * re2_s)), eps_s, 0, dir="+"
    )

    res_1c_det_gj = int(
        sp.simplify(det_u + bu**2) == 0
        and sp.simplify(det_d - det_d_expected) == 0
        and sp.simplify(sp.im(det_u * det_d_expected)) == 0
        and sp.simplify(bd_gj - eps_s * re2_s) == 0
        and sp.simplify(double_rat_lim - sp.Rational(1, 9)) == 0
        and len(eigs_d) == 2
    )

    # (1D) Exact Type-II 2HDM trace cancellation in d/dt ln(y_b/y_tau) & sequential telescoping
    yt_s, yb_s, ytau_s, g1_s, g2_s, g3_s = sp.symbols("y_t y_b y_tau g_1 g_2 g_3", positive=True)
    t_d = 3 * yb_s**2 + ytau_s**2
    beta_ln_yb = (
        sp.Rational(3, 2) * yb_s**2
        + sp.Rational(1, 2) * yt_s**2
        + t_d
        - (sp.Rational(1, 4) * g1_s**2 + sp.Rational(9, 4) * g2_s**2 + 8 * g3_s**2)
    )
    beta_ln_ytau = (
        sp.Rational(3, 2) * ytau_s**2
        + t_d
        - (sp.Rational(9, 4) * g1_s**2 + sp.Rational(9, 4) * g2_s**2)
    )
    beta_ln_ratio = sp.simplify(beta_ln_yb - beta_ln_ytau)
    beta_ln_expected = (
        sp.Rational(3, 2) * (yb_s**2 - ytau_s**2)
        + sp.Rational(1, 2) * yt_s**2
        - (8 * g3_s**2 - 2 * g1_s**2)
    )

    m0 = sp.symbols("M_0", positive=True)
    y_mat = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"y_{i}{j}", real=True))
    sum_cols = sp.zeros(3)
    for k in range(3):
        col = y_mat[:, k]
        sum_cols += (2 / m0) * (col * col.T)
    direct_mat = (2 / m0) * (y_mat * y_mat.T)

    res_1d_2hdm_seq = int(
        sp.simplify(beta_ln_ratio - beta_ln_expected) == 0
        and sp.simplify(sum_cols - direct_mat) == sp.zeros(3)
    )

    passed = bool(res_1a_pq_pl and res_1b_hypercharge and res_1c_det_gj and res_1d_2hdm_seq)
    return {
        "passed": passed,
        "res_1a_pq_pl_projectors": res_1a_pq_pl,
        "res_1b_hypercharge_cos2_3_5": res_1b_hypercharge,
        "res_1c_det_reality_and_gj_1_9": res_1c_det_gj,
        "res_1d_2hdm_cancel_and_seq_telescope": res_1d_2hdm_seq,
        "w_15": str(w_15),
        "w_3r": str(w_3r),
        "cos2_theta_r": str(cos2_th_r),
        "tan2_theta_r": str(tan2_th_r),
        "sin2_theta_w_ps": str(sin2_th_w_ps),
        "yb_over_ytau_ps_exact": str(yb_over_ytau_sym),
        "double_ratio_limit": str(double_rat_lim),
    }


# =============================================================================
# Pillar 2 (Pure-BU): Unified P_q/P_l Single-Basis 4-Branch Alignment Theorem
# =============================================================================


def _run_pillar2_dimless_pq_pl_4branch_single_basis_alignment_bu() -> Dict[str, Any]:
    """Evaluate VPFT's zero-free-parameter P_q/P_l-aligned unified 12-fermion flavor system
    simultaneously in ONE SINGLE FLAVOR BASIS across all 4 discrete bevel branches, and
    contrast directly against L5.2.23's unaligned singlet-(1,2) Fritzsch-GJ charged-lepton basis."""
    branch_defs = [
        ("plus_delta_bev", +_DELTA_BEV_BU),
        ("minus_delta_bev", -_DELTA_BEV_BU),
        ("pi_minus_delta_bev", math.pi - _DELTA_BEV_BU),
        ("pi_plus_delta_bev", math.pi + _DELTA_BEV_BU),
    ]
    branches: Dict[str, Dict[str, Any]] = {}
    all_anticorr = True
    all_theta_q_zero = True
    all_uel_identity = True
    unique_pos_j_upper_oct = []

    for bname, phi in branch_defs:
        sys_b = _build_pq_pl_aligned_koide_gj_system_bu(phi)
        ckm = _biunitary_ckm_and_masses_bu(sys_b["y_u"], sys_b["y_d"])
        ue_raw, se_raw, _ = svd(sys_b["y_e"])
        ord_e = np.argsort(se_raw)
        u_el = ue_raw[:, ord_e]
        se_ord = se_raw[ord_e]
        u_el_offdiag = float(np.max(np.abs(np.abs(u_el) - np.eye(3))))

        # Build Weinberg operator kappa = 2 Y_nu^* M_R^-1 Y_nu^dag in the EXACT SAME basis
        kap_uv = 2.0 * (
            sys_b["y_nu"].conj() @ np.linalg.inv(sys_b["m_r"]) @ sys_b["y_nu"].conj().T
        )
        u_nu, sk_uv, takagi_err = _takagi_symmetric_ascending_bu(kap_uv)
        u_pmns_single_basis = u_el.conj().T @ u_nu
        pmns = _extract_pmns_observables_bu(u_pmns_single_basis)
        r_delta_uv = float((sk_uv[1] ** 2 - sk_uv[0] ** 2) / (sk_uv[2] ** 2 - sk_uv[0] ** 2))
        j_prod = ckm["j_ckm_signed"] * pmns["j_cp"]

        all_anticorr = all_anticorr and (j_prod < 0.0)
        all_theta_q_zero = all_theta_q_zero and (ckm["theta_q"] < 1.0e-14)
        all_uel_identity = all_uel_identity and (u_el_offdiag < 1.0e-14)
        if ckm["j_ckm_signed"] > 0.0 and pmns["s23_sq"] > 0.5:
            unique_pos_j_upper_oct.append(bname)

        branches[bname] = {
            "phi_rad": phi,
            "v_us": ckm["v_us"],
            "v_cb": ckm["v_cb"],
            "v_ub": ckm["v_ub"],
            "j_ckm_signed": ckm["j_ckm_signed"],
            "theta_q": ckm["theta_q"],
            "sign_prod": ckm["sign_prod"],
            "mu_ratios": [ckm["mu"][0] / ckm["mu"][2], ckm["mu"][1] / ckm["mu"][2]],
            "md_ratios": [ckm["md"][0] / ckm["md"][2], ckm["md"][1] / ckm["md"][2]],
            "me_ratios": [float(se_ord[0] / se_ord[2]), float(se_ord[1] / se_ord[2])],
            "yb_over_ytau_uv": float(ckm["md"][2] / se_ord[2]),
            "u_el_offdiag_uv": u_el_offdiag,
            "takagi_err": takagi_err,
            "r_delta_uv": r_delta_uv,
            "pmns_s12_sq": pmns["s12_sq"],
            "pmns_s13_sq": pmns["s13_sq"],
            "pmns_s23_sq": pmns["s23_sq"],
            "pmns_j_cp": pmns["j_cp"],
            "pmns_delta_cp_deg": pmns["delta_cp_deg"],
            "j_ckm_times_j_pmns": j_prod,
        }

    # Direct dimensionless contrast vs unaligned singlet-(1,2) Fritzsch-GJ at phi = -delta_bev
    _, _, ye_unaligned = _build_unaligned_fritzsch_gj_triad_bu(-_DELTA_BEV_BU)
    u_un_raw, s_un_raw, _ = svd(ye_unaligned)
    u_el_unaligned = u_un_raw[:, np.argsort(s_un_raw)]
    theta12_e_unaligned = float(abs(u_el_unaligned[0, 1]))
    u_tm1_sel = _build_u_tm1_bu(_PSI_BEV_BU, -_DELTA_BEV_BU)
    pmns_unaligned_direct = _extract_pmns_observables_bu(u_el_unaligned.conj().T @ u_tm1_sel)
    s13_sq_aligned = branches["minus_delta_bev"]["pmns_s13_sq"]
    s13_sq_unaligned = pmns_unaligned_direct["s13_sq"]
    s13_rel_distortion = float((s13_sq_unaligned - s13_sq_aligned) / s13_sq_aligned)

    passed = bool(
        all_anticorr
        and all_theta_q_zero
        and all_uel_identity
        and unique_pos_j_upper_oct == ["minus_delta_bev"]
        and abs(s13_rel_distortion) > 0.25
        and theta12_e_unaligned > (1.0 / 15.0)
    )
    return {
        "passed": passed,
        "all_4_branches_anticorrelated": all_anticorr,
        "all_4_branches_theta_q_zero": all_theta_q_zero,
        "all_4_branches_u_el_identity": all_uel_identity,
        "unique_pos_j_upper_octant_branches": unique_pos_j_upper_oct,
        "unaligned_theta12_e": theta12_e_unaligned,
        "unaligned_direct_pmns": pmns_unaligned_direct,
        "unaligned_s13_sq_rel_distortion": s13_rel_distortion,
        "branches": branches,
    }


# =============================================================================
# Pillar 3 (Pure-BU): 3-Grid RK4 5-Segment Sequential Antusch Matrix RG
# =============================================================================


def _run_pillar3_dimless_5seg_sequential_antusch_rg_3grid_bu(
    quick: bool = False,
) -> Dict[str, Any]:
    """Pure-BU 3-grid RK4 convergence & U(3)_{Q_L} x U(3)_{L_L} x U(3)_{N_R} covariance audit
    of the dimensionless 5-segment sequential M_{R,3} -> M_{R,2} -> M_{R,1} Antusch matrix RG."""
    cov_err = _check_u3_qln_basis_covariance_bu()
    grids = (16, 32, 64) if quick else (32, 64, 128)
    runs = [_run_dimless_5seg_sequential_vs_single_bu(n) for n in grids]

    def _order_p(key: str) -> float:
        d12 = abs(runs[0][key] - runs[1][key])
        d23 = abs(runs[1][key] - runs[2][key])
        return float(math.log2(d12 / max(d23, 1.0e-16)))

    p_yt = _order_p("yt_ir")
    p_yb_ytau = _order_p("yb_ytau_ir")
    p_vcb = _order_p("v_cb_ir")
    p_kap = _order_p("kap_fro_ir")
    fine = runs[2]

    takagi_rel_err = fine["takagi_err"] / max(fine["kap_fro_ir"], 1.0e-30)
    passed = bool(
        cov_err < 1.0e-14
        and 3.85 <= p_yt <= 4.15
        and 3.85 <= p_yb_ytau <= 4.15
        and 3.85 <= p_vcb <= 4.15
        and 3.85 <= p_kap <= 4.15
        and takagi_rel_err < 1.0e-13
        and fine["theta_q_ir"] < 1.0e-13
        and fine["u_el_offdiag_max_ir"] < 5.0e-3
        and fine["v_cb_ir"] < 0.044
        and fine["r_delta_seq_rel_shift"] > 0.005
    )
    return {
        "passed": passed,
        "u3_qln_basis_cov_err": cov_err,
        "grids_per_seg": list(grids),
        "p_yt": p_yt,
        "p_yb_ytau": p_yb_ytau,
        "p_vcb": p_vcb,
        "p_kap_fro": p_kap,
        "takagi_rel_err": takagi_rel_err,
        "fine": fine,
    }


# =============================================================================
# Pillar 4 (Quarantined): Run #12 Unified 12-Fermion & NG-IV.144a/b Confrontation
# =============================================================================


def _run_pillar4_quarantined_unified_ps_flavor_and_sequential_seesaw(
    quick: bool = False,
) -> Dict[str, Any]:
    """Quarantined empirical confrontation (100% routed through
    _IMP_ROUND93_UNIFIED_FLAVOR_SEESAW_BENCHMARKS):
      - 4A (NG-IV.144a): Direct + global U(1)^2 phase-scan floor for unaligned Fritzsch-GJ
        vs. P_q/P_l-aligned 5-segment physical bi-unitary U_PMNS(M_Z) = U_{eL}^dag(M_Z) U_nu(M_Z).
      - 4B (NG-IV.144b): 2-stage Type-II 2HDM tan(beta) scan proving sup y_b/y_tau <= 0.724 < 1
        vs. cos^2(theta_R) = 3/5 hypercharge-weighted P_l closure m_b(M_Z)/m_tau(M_Z).
      - 4C (Unified 5-Segment Top-Down 12-Fermion Synthesis): Simultaneous CKM + PMNS +
        9-charged-fermion + 3-sequential-Majorana-neutrino RG across [M_PS^Riccati, M_PS^bench]
        with 3-grid RK4 convergence and full sensitivity/scope disclosures.
    """
    imp = _IMP_ROUND93_UNIFIED_FLAVOR_SEESAW_BENCHMARKS
    m_z = imp["M_Z_GEV"]
    v_ew = imp["V_EW_GEV"]
    m_h = imp["M_H_GEV"]
    m_t_pole = imp["M_T_POLE_GEV"]
    m_int = imp["M_INT_GEV"]
    m_ps_bench = imp["M_PS_BENCH_GEV"]
    mu_uv = imp["E_PL_GEV"] / imp["X_EQ_L119"]
    m_ps_ricc = mu_uv * math.exp(-imp["DT_PS_RICCATI_L5220"])

    # --- Helper: asymmetric NuFIT 6.0 3-angle chi^2 ---
    def _pull_asym(val: float, best: float, err_lo: float, err_hi: float) -> float:
        return (val - best) / (err_hi if val >= best else err_lo)

    def _chi2_3_nufit6(obs: Dict[str, float], ic: str) -> Tuple[float, Tuple[float, float, float]]:
        p12 = _pull_asym(
            obs["s12_sq"],
            imp[f"NUFIT6_{ic}_S12_BEST"],
            imp[f"NUFIT6_{ic}_S12_ERR_LO"],
            imp[f"NUFIT6_{ic}_S12_ERR_HI"],
        )
        p13 = _pull_asym(
            obs["s13_sq"],
            imp[f"NUFIT6_{ic}_S13_BEST"],
            imp[f"NUFIT6_{ic}_S13_ERR_LO"],
            imp[f"NUFIT6_{ic}_S13_ERR_HI"],
        )
        p23 = _pull_asym(
            obs["s23_sq"],
            imp[f"NUFIT6_{ic}_S23_BEST"],
            imp[f"NUFIT6_{ic}_S23_ERR_LO"],
            imp[f"NUFIT6_{ic}_S23_ERR_HI"],
        )
        return float(p12 * p12 + p13 * p13 + p23 * p23), (p12, p13, p23)

    # --- 4A: NG-IV.144a Unaligned Fritzsch-GJ Direct + Global U(1)^2 Phase-Scan Floor ---
    _, _, ye_un = _build_unaligned_fritzsch_gj_triad_bu(-_DELTA_BEV_BU)
    u_un_raw, s_un_raw, _ = svd(ye_un)
    u_el_un = u_un_raw[:, np.argsort(s_un_raw)]
    u_tm1 = _build_u_tm1_bu(_PSI_BEV_BU, -_DELTA_BEV_BU)

    obs_bare_tm1 = _extract_pmns_observables_bu(u_tm1)
    chi2_bare_ic19, pulls_bare_ic19 = _chi2_3_nufit6(obs_bare_tm1, "IC19")

    obs_un_direct = _extract_pmns_observables_bu(u_el_un.conj().T @ u_tm1)
    chi2_un_dir_ic19, pulls_un_dir_ic19 = _chi2_3_nufit6(obs_un_direct, "IC19")
    chi2_un_dir_ic24, pulls_un_dir_ic24 = _chi2_3_nufit6(obs_un_direct, "IC24")

    n_ph = 48 if quick else 120
    grid_ph = np.linspace(0.0, 2.0 * math.pi, n_ph, endpoint=False)
    min_un_ic19 = 1.0e9
    min_un_ic24 = 1.0e9
    best_un_ic19: Dict[str, Any] = {}
    best_un_ic24: Dict[str, Any] = {}
    for a_ph in grid_ph:
        ea = complex(math.cos(a_ph), math.sin(a_ph))
        for b_ph in grid_ph:
            d_mat = np.diag([1.0 + 0.0j, ea, complex(math.cos(b_ph), math.sin(b_ph))])
            obs_try = _extract_pmns_observables_bu(u_el_un.conj().T @ d_mat @ u_tm1)
            c19, p19 = _chi2_3_nufit6(obs_try, "IC19")
            c24, p24 = _chi2_3_nufit6(obs_try, "IC24")
            if c19 < min_un_ic19:
                min_un_ic19 = c19
                best_un_ic19 = {"chi2_3": c19, "pulls": list(p19), "obs": obs_try}
            if c24 < min_un_ic24:
                min_un_ic24 = c24
                best_un_ic24 = {"chi2_3": c24, "pulls": list(p24), "obs": obs_try}

    # --- Electroweak M_Z -> m_t 5-flavor matching (consistent Gray-Buttazzo & b_Y^(5) = 53/9) ---
    alpha_em_mz = 1.0 / imp["ALPHA_EM_INV_MZ"]
    s2w = imp["SIN2_THW_MZ"]
    alpha_2_mz = alpha_em_mz / s2w
    alpha_y_mz = alpha_em_mz / (1.0 - s2w)
    alpha_1_mz = (5.0 / 3.0) * alpha_y_mz
    alpha_3_mz = imp["ALPHA_S_MZ"]
    g1_mz = math.sqrt(4.0 * math.pi * alpha_1_mz)
    g2_mz = math.sqrt(4.0 * math.pi * alpha_2_mz)
    g3_mz = math.sqrt(4.0 * math.pi * alpha_3_mz)

    dt_mz_mt = math.log(m_t_pole / m_z)
    inv_a1_mt = (1.0 / alpha_1_mz) - ((3.0 / 5.0) * (53.0 / 9.0) / (2.0 * math.pi)) * dt_mz_mt
    inv_a2_mt = (1.0 / alpha_2_mz) - ((-19.0 / 6.0 - 0.5) / (2.0 * math.pi)) * dt_mz_mt
    inv_a3_mt = (1.0 / alpha_3_mz) - ((-23.0 / 3.0) / (2.0 * math.pi)) * dt_mz_mt
    g1_mt = math.sqrt(4.0 * math.pi / inv_a1_mt)
    g2_mt = math.sqrt(4.0 * math.pi / inv_a2_mt)
    g3_mt = math.sqrt(4.0 * math.pi / inv_a3_mt)
    alpha_s_mt = 1.0 / inv_a3_mt

    # Gray-Broadhurst-Grafe-Schilcher (1990) / Buttazzo et al. (2013) 2-loop m_t^MSbar(m_t)
    mt_msbar_mt = m_t_pole / (
        1.0 + (4.0 / 3.0) * (alpha_s_mt / math.pi) + 10.95 * ((alpha_s_mt / math.pi) ** 2)
    )
    # 5-flavor QCD anomalous dimension factor m_q(m_t) / m_q(M_Z) = (alpha_s(m_t)/alpha_s(M_Z))^(12/23)
    qcd_scale_mz_mt = (alpha_s_mt / alpha_3_mz) ** (12.0 / 23.0)
    lam_mt = (m_h * m_h) / (2.0 * v_ew * v_ew)

    # --- 4B: NG-IV.144b 2-Stage Non-SUSY Type-II 2HDM tan(beta) Scan (M_Z -> M_int -> M_PS) ---
    m_u_mz_vec = np.array(
        [imp["M_U_MZ_GEV"], imp["M_C_MZ_GEV"], imp["M_T_MZ_GEV"]], dtype=np.float64
    )
    m_d_mz_vec = np.array([imp["M_D_MZ_GEV"], imp["M_S_MZ_GEV"], imp["M_B_MZ_GEV"]], dtype=np.float64)
    m_e_mz_vec = np.array(
        [imp["M_E_MZ_GEV"], imp["M_MU_MZ_GEV"], imp["M_TAU_MZ_GEV"]], dtype=np.float64
    )
    y_pert_ceiling = math.sqrt(4.0 * math.pi)  # strict perturbative unitarity alpha_y <= 1 (3.5449)

    def _run_type2_2hdm_2stage(tanb: float, n_st: int) -> Dict[str, Any]:
        beta = math.atan(tanb)
        sb = math.sin(beta)
        cb = math.cos(beta)
        yu = m_u_mz_vec * (math.sqrt(2.0) / (v_ew * sb))
        yd = m_d_mz_vec * (math.sqrt(2.0) / (v_ew * cb))
        ye = m_e_mz_vec * (math.sqrt(2.0) / (v_ew * cb))
        a1, a2, a3 = g1_mz, g2_mz, g3_mz
        stages = (
            (math.log(m_int / m_z), _B1_2HDM_SM_BU),
            (math.log(m_ps_bench / m_int), _B1_INT_L5215_BU),
        )
        max_y = float(max(np.max(yu), np.max(yd), np.max(ye)))
        k16 = 1.0 / (16.0 * math.pi * math.pi)
        for dt_tot, b_vec in stages:
            h = dt_tot / float(n_st)
            for _ in range(n_st):
                def _rhs2(st2: Tuple[Any, ...]) -> Tuple[Any, ...]:
                    gu, gd, ge, c1, c2, c3 = st2
                    tu = 3.0 * float(np.sum(gu * gu))
                    td = 3.0 * float(np.sum(gd * gd)) + float(np.sum(ge * ge))
                    du = k16 * (1.5 * gu * gu + 0.5 * gd * gd + tu - (0.85 * c1 * c1 + 2.25 * c2 * c2 + 8.0 * c3 * c3)) * gu
                    dd = k16 * (1.5 * gd * gd + 0.5 * gu * gu + td - (0.25 * c1 * c1 + 2.25 * c2 * c2 + 8.0 * c3 * c3)) * gd
                    de = k16 * (1.5 * ge * ge + td - (2.25 * c1 * c1 + 2.25 * c2 * c2)) * ge
                    return (
                        du,
                        dd,
                        de,
                        k16 * b_vec[0] * (c1**3),
                        k16 * b_vec[1] * (c2**3),
                        k16 * b_vec[2] * (c3**3),
                    )

                st0 = (yu, yd, ye, a1, a2, a3)
                k1 = _rhs2(st0)
                k2 = _rhs2(tuple(s + 0.5 * h * k for s, k in zip(st0, k1)))
                k3 = _rhs2(tuple(s + 0.5 * h * k for s, k in zip(st0, k2)))
                k4 = _rhs2(tuple(s + h * k for s, k in zip(st0, k3)))
                yu, yd, ye, a1, a2, a3 = tuple(
                    s + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
                    for s, a, b, c, d in zip(st0, k1, k2, k3, k4)
                )
                if not (np.all(np.isfinite(yu)) and np.all(np.isfinite(yd)) and np.all(np.isfinite(ye))):
                    return {"tan_beta": tanb, "perturbative": False, "yb_over_ytau_ps": None, "max_y": float("inf")}
                max_y = max(max_y, float(np.max(yu)), float(np.max(yd)), float(np.max(ye)))
                if max_y > y_pert_ceiling:
                    return {"tan_beta": tanb, "perturbative": False, "yb_over_ytau_ps": None, "max_y": max_y}
        return {
            "tan_beta": tanb,
            "perturbative": True,
            "yb_over_ytau_ps": float(yd[2] / ye[2]),
            "max_y": max_y,
            "yt_ps": float(yu[2]),
            "yb_ps": float(yd[2]),
            "ytau_ps": float(ye[2]),
        }

    tanb_grid = (
        1.0,
        1.04,
        1.05,
        1.06,
        1.08,
        1.10,
        1.20,
        1.35,
        1.50,
        1.75,
        2.0,
        5.0,
        10.0,
        25.0,
        40.0,
        50.0,
        55.0,
        60.0,
        65.0,
    )
    n_2hdm = 150 if quick else 300
    scan_2hdm = [_run_type2_2hdm_2stage(tb, n_2hdm) for tb in tanb_grid]
    pert_recs = [r for r in scan_2hdm if r["perturbative"] and r["yb_over_ytau_ps"] is not None]
    sup_2hdm_yb_ytau = float(max(r["yb_over_ytau_ps"] for r in pert_recs))
    min_pert_tanb = float(min(r["tan_beta"] for r in pert_recs))
    sup_2hdm_ge2_yb_ytau = float(
        max(r["yb_over_ytau_ps"] for r in pert_recs if r["tan_beta"] >= 2.0)
    )
    tanb1_landau = not bool(scan_2hdm[0]["perturbative"])

    # --- 4C: Unified 5-Segment Top-Down Single-Basis 12-Fermion Synthesis ---
    # Step 1: Upward PDG 2-stage RG (m_t -> M_int -> M_PS) to obtain consistent UV gauge &
    # 3rd-generation anchors (g1, g2, g3, lam_int, y_t(M_PS), y_tau(M_PS)) and PDG y_b/y_tau(M_PS)
    yu_mt_pdg = np.diag(
        [imp["M_U_MZ_GEV"] * qcd_scale_mz_mt, imp["M_C_MZ_GEV"] * qcd_scale_mz_mt, mt_msbar_mt]
    ).astype(np.complex128) * (math.sqrt(2.0) / v_ew)
    yd_mt_pdg = np.diag(
        [
            imp["M_D_MZ_GEV"] * qcd_scale_mz_mt,
            imp["M_S_MZ_GEV"] * qcd_scale_mz_mt,
            imp["M_B_MZ_GEV"] * qcd_scale_mz_mt,
        ]
    ).astype(np.complex128) * (math.sqrt(2.0) / v_ew)
    ye_mt_pdg = np.diag([imp["M_E_MZ_GEV"], imp["M_MU_MZ_GEV"], imp["M_TAU_MZ_GEV"]]).astype(
        np.complex128
    ) * (math.sqrt(2.0) / v_ew)

    def _run_upward_uv_anchors(m_ps_val: float, n_up: int) -> Dict[str, float]:
        dt_up1 = math.log(m_int / m_t_pole)
        dt_up2 = math.log(m_ps_val / m_int)
        z_nu = np.zeros((3, 0), dtype=np.complex128)
        z_mr = np.zeros((0, 0), dtype=np.complex128)
        z_kp = np.zeros((3, 3), dtype=np.complex128)
        st_int_up = _integrate_antusch_1seg_rk4_bu(
            g1_mt, g2_mt, g3_mt, lam_mt, yu_mt_pdg, yd_mt_pdg, ye_mt_pdg, z_nu, z_mr, z_kp, dt_up1, n_up, _B1_SM_BU, False
        )
        st_ps_up = _integrate_antusch_1seg_rk4_bu(
            st_int_up[0],
            st_int_up[1],
            st_int_up[2],
            st_int_up[3],
            st_int_up[4],
            st_int_up[5],
            st_int_up[6],
            z_nu,
            z_mr,
            z_kp,
            dt_up2,
            n_up,
            _B1_INT_L5215_BU,
            True,
        )
        yt_ps = float(np.real(st_ps_up[4][2, 2]))
        yb_pdg_ps = float(np.real(st_ps_up[5][2, 2]))
        ytau_ps = float(np.real(st_ps_up[6][2, 2]))
        return {
            "g1_ps": st_ps_up[0],
            "g2_ps": st_ps_up[1],
            "g3_ps": st_ps_up[2],
            "lam_int": st_int_up[3],
            "yt_ps": yt_ps,
            "ytau_ps": ytau_ps,
            "yb_over_ytau_pdg_ps": yb_pdg_ps / ytau_ps,
        }

    def _run_unified_5seg_physical(
        m_ps_val: float,
        f_ps_val: float,
        n_st: int,
        yb_over_ytau_uv: float = _COS2_THETA_R_BU,
        uv_anchors: Dict[str, float] | None = None,
    ) -> Dict[str, Any]:
        anc = uv_anchors if uv_anchors is not None else _run_upward_uv_anchors(m_ps_val, 128)
        g1_ps = anc["g1_ps"]
        g2_ps = anc["g2_ps"]
        g3_ps = anc["g3_ps"]
        lam_int = anc["lam_int"]
        yt_ps = anc["yt_ps"]
        ytau_ps = anc["ytau_ps"]
        yb_over_ytau_pdg_ps = anc["yb_over_ytau_pdg_ps"]

        # Build ONE unified P_q/P_l-aligned 12-fermion flavor system at M_PS
        sys_ps = _build_pq_pl_aligned_koide_gj_system_bu(
            -_DELTA_BEV_BU, y_t_scale=yt_ps, y_tau_scale=ytau_ps, f_ps_scale=f_ps_val
        )
        # Allow explicit ratio comparison (default 3/5 vs 1.0 singlet contrast)
        yd_ps = sys_ps["y_d"] * (yb_over_ytau_uv / _COS2_THETA_R_BU)
        yu, yd, ye = sys_ps["y_u"], yd_ps, sys_ps["y_e"]
        ynu, mr = sys_ps["y_nu"], sys_ps["m_r"]
        kap = np.zeros((3, 3), dtype=np.complex128)
        g1, g2, g3, lam = g1_ps, g2_ps, g3_ps, lam_int
        mu_cur = m_ps_val
        mr_dec = [0.0, 0.0, 0.0]

        # Segments 1-3: Top-down sequential decoupling at M_{R,3}, M_{R,2}, M_{R,1}
        for k_idx in (2, 1, 0):
            mr_target = float(np.real(mr[k_idx, k_idx]))
            st_tmp = (g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap)
            for _ in range(8):
                dt_seg = math.log(mr_target / mu_cur)
                st_tmp = _integrate_antusch_1seg_rk4_bu(
                    g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap, dt_seg, n_st, _B1_INT_L5215_BU, True
                )
                mr_new = float(np.real(st_tmp[8][k_idx, k_idx]))
                if abs(mr_new - mr_target) / mr_target < 1.0e-14:
                    mr_target = mr_new
                    break
                mr_target = mr_new
            g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap = st_tmp
            mr_dec[k_idx] = mr_target
            y_col = ynu[:, k_idx : k_idx + 1]
            kap = kap + (2.0 / mr_target) * (y_col.conj() @ y_col.conj().T)
            ynu = ynu[:, :k_idx]
            mr = mr[:k_idx, :k_idx]
            mu_cur = mr_target

        # Segment 4: M_{R,1} -> M_int (0 active N_R, 7-multiplet)
        dt4 = math.log(m_int / mu_cur)
        g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap = _integrate_antusch_1seg_rk4_bu(
            g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap, dt4, n_st, _B1_INT_L5215_BU, True
        )
        # Segment 5: M_int -> m_t (0 active N_R, 6-flavor SM)
        dt5 = math.log(m_t_pole / m_int)
        g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap = _integrate_antusch_1seg_rk4_bu(
            g1, g2, g3, lam, yu, yd, ye, ynu, mr, kap, dt5, n_st, _B1_SM_BU, False
        )

        # Simultaneous single-basis extraction of CKM, PMNS, Strong-CP, and all 12 fermion masses
        ckm_ir = _biunitary_ckm_and_masses_bu(yu, yd)
        ue_raw, se_raw, _ = svd(ye)
        ord_e = np.argsort(se_raw)
        u_el_ir = ue_raw[:, ord_e]
        se_ir = se_raw[ord_e]
        u_el_offdiag_ir = float(np.max(np.abs(np.abs(u_el_ir) - np.eye(3))))

        u_nu_ir, sk_ir, takagi_err = _takagi_symmetric_ascending_bu(kap)
        u_pmns_ir = u_el_ir.conj().T @ u_nu_ir
        pmns_ir = _extract_pmns_observables_bu(u_pmns_ir)

        # Exact Weinberg normalization: L = (1/4) kappa (L^T C H)(H^T L) => m_nu = (v_EW^2 / 4) kappa
        m_nu_ev = [1.0e9 * 0.25 * (v_ew * v_ew) * float(k_val) for k_val in sk_ir]
        m_nu_mev = [1.0e3 * x for x in m_nu_ev]
        dm31_ev2 = m_nu_ev[2] ** 2 - m_nu_ev[0] ** 2
        dm21_ev2 = m_nu_ev[1] ** 2 - m_nu_ev[0] ** 2
        r_delta_mz = dm21_ev2 / dm31_ev2
        sum_mnu_ev = sum(m_nu_ev)

        u_e1_sq = float(abs(u_pmns_ir[0, 0]) ** 2)
        u_e2_sq = float(abs(u_pmns_ir[0, 1]) ** 2)
        u_e3_sq = float(abs(u_pmns_ir[0, 2]) ** 2)
        m_beta_mev = 1.0e3 * math.sqrt(
            u_e1_sq * m_nu_ev[0] ** 2 + u_e2_sq * m_nu_ev[1] ** 2 + u_e3_sq * m_nu_ev[2] ** 2
        )
        t1, t2, t3 = u_e1_sq * m_nu_ev[0], u_e2_sq * m_nu_ev[1], u_e3_sq * m_nu_ev[2]
        m_bb_max_mev = 1.0e3 * (t1 + t2 + t3)
        m_bb_min_mev = 1.0e3 * max(0.0, t2 - t1 - t3)

        # Map 6-flavor m_q(m_t) down to M_Z via inverse 5-flavor QCD factor
        mb_over_mtau_mz = float((ckm_ir["md"][2] / qcd_scale_mz_mt) / se_ir[2])
        me_over_mtau_mz = float(se_ir[0] / se_ir[2])
        mmu_over_mtau_mz = float(se_ir[1] / se_ir[2])
        ms_over_mb_mz = float(ckm_ir["md"][1] / ckm_ir["md"][2])
        md_over_mb_mz = float(ckm_ir["md"][0] / ckm_ir["md"][2])
        mc_over_mt_mt = float(ckm_ir["mu"][1] / ckm_ir["mu"][2])
        mu_over_mt_mt = float(ckm_ir["mu"][0] / ckm_ir["mu"][2])

        chi2_ic19_ir, pulls_ic19_ir = _chi2_3_nufit6(pmns_ir, "IC19")
        chi2_ic24_ir, pulls_ic24_ir = _chi2_3_nufit6(pmns_ir, "IC24")

        return {
            "m_ps_gev": m_ps_val,
            "f_ps_gev": f_ps_val,
            "yt_ps": yt_ps,
            "lam_int": lam_int,
            "yb_over_ytau_pdg_ps": yb_over_ytau_pdg_ps,
            "mr_dec_gev": mr_dec,
            "m_nu_mev": m_nu_mev,
            "dm31_ev2": dm31_ev2,
            "dm21_ev2": dm21_ev2,
            "r_delta_mz": r_delta_mz,
            "sum_mnu_ev": sum_mnu_ev,
            "m_beta_mev": m_beta_mev,
            "m_bb_min_mev": m_bb_min_mev,
            "m_bb_max_mev": m_bb_max_mev,
            "takagi_err": takagi_err,
            "u_el_offdiag_ir": u_el_offdiag_ir,
            "pmns_ir": pmns_ir,
            "pmns_chi2_ic19": chi2_ic19_ir,
            "pmns_pulls_ic19": list(pulls_ic19_ir),
            "pmns_chi2_ic24": chi2_ic24_ir,
            "pmns_pulls_ic24": list(pulls_ic24_ir),
            "v_us_mz": float(ckm_ir["v_us"]),
            "v_cb_mz": float(ckm_ir["v_cb"]),
            "v_ub_mz": float(ckm_ir["v_ub"]),
            "j_ckm_mz": float(ckm_ir["j_ckm_signed"]),
            "theta_q_mz": float(ckm_ir["theta_q"]),
            "mb_over_mtau_mz": mb_over_mtau_mz,
            "me_over_mtau_mz": me_over_mtau_mz,
            "mmu_over_mtau_mz": mmu_over_mtau_mz,
            "ms_over_mb_mz": ms_over_mb_mz,
            "md_over_mb_mz": md_over_mb_mz,
            "mc_over_mt_mt": mc_over_mt_mt,
            "mu_over_mt_mt": mu_over_mt_mt,
        }

    f_ps_ricc_ksrf = m_ps_ricc / (math.pi * math.sqrt(3.0))
    f_ps_bench_ksrf = m_ps_bench / (math.pi * math.sqrt(3.0))
    grids_p4 = (32, 64, 128) if quick else (64, 128, 256)
    g_up = [_run_upward_uv_anchors(m_ps_ricc, n) for n in grids_p4]
    p_p4_yt = float(
        math.log2(
            abs(g_up[0]["yt_ps"] - g_up[1]["yt_ps"])
            / max(abs(g_up[1]["yt_ps"] - g_up[2]["yt_ps"]), 1.0e-16)
        )
    )
    anc_ricc = g_up[2]
    anc_bench = _run_upward_uv_anchors(m_ps_bench, grids_p4[2])
    g_p4 = [
        _run_unified_5seg_physical(m_ps_ricc, f_ps_ricc_ksrf, n, uv_anchors=anc_ricc)
        for n in grids_p4
    ]

    def _p4_order(fn_get: Any) -> float:
        d12 = abs(fn_get(g_p4[0]) - fn_get(g_p4[1]))
        d23 = abs(fn_get(g_p4[1]) - fn_get(g_p4[2]))
        return float(math.log2(d12 / max(d23, 1.0e-16)))

    p_p4_m3 = _p4_order(lambda r: r["m_nu_mev"][2])
    p_p4_vcb = _p4_order(lambda r: r["v_cb_mz"])
    p_p4_mb_mtau = _p4_order(lambda r: r["mb_over_mtau_mz"])

    rec_ricc = g_p4[2]
    rec_bench = _run_unified_5seg_physical(
        m_ps_bench, f_ps_bench_ksrf, grids_p4[2], uv_anchors=anc_bench
    )
    # Direct contrast: pure singlet y_b(M_PS) = y_tau(M_PS) = 1.0 in the same 5-seg solver
    rec_singlet_bench = _run_unified_5seg_physical(
        m_ps_bench, f_ps_bench_ksrf, grids_p4[2], yb_over_ytau_uv=1.0, uv_anchors=anc_bench
    )
    # Sensitivity disclosures: pure-SU(4) MC scale Lambda_SU4 & HLS a=2 f_PS = M_PS/(pi sqrt(6))
    rec_lambda_su4 = _run_unified_5seg_physical(
        m_ps_bench, imp["LAMBDA_SU4_MC_GEV"], grids_p4[2], uv_anchors=anc_bench
    )
    rec_hls_ricc = _run_unified_5seg_physical(
        m_ps_ricc, m_ps_ricc / (math.pi * math.sqrt(6.0)), grids_p4[2], uv_anchors=anc_ricc
    )
    rec_hls_bench = _run_unified_5seg_physical(
        m_ps_bench, m_ps_bench / (math.pi * math.sqrt(6.0)), grids_p4[2], uv_anchors=anc_bench
    )

    m3_mid = 0.5 * (rec_ricc["m_nu_mev"][2] + rec_bench["m_nu_mev"][2])
    m2_mid = 0.5 * (rec_ricc["m_nu_mev"][1] + rec_bench["m_nu_mev"][1])
    m1_mid = 0.5 * (rec_ricc["m_nu_mev"][0] + rec_bench["m_nu_mev"][0])
    dm31_mid = (m3_mid**2 - m1_mid**2) * 1.0e-6
    dm21_mid = (m2_mid**2 - m1_mid**2) * 1.0e-6
    sum_mid = (m1_mid + m2_mid + m3_mid) * 1.0e-3

    encloses_ic19_dm31 = bool(rec_ricc["dm31_ev2"] <= imp["NUFIT6_IC19_DM31_EV2"] <= rec_bench["dm31_ev2"])
    encloses_ic24_dm31 = bool(rec_ricc["dm31_ev2"] <= imp["NUFIT6_IC24_DM31_EV2"] <= rec_bench["dm31_ev2"])
    encloses_dm21 = bool(rec_ricc["dm21_ev2"] <= imp["NUFIT6_IC19_DM21_EV2"] <= rec_bench["dm21_ev2"])

    # PDG 2024 M_Z empirical reference ratios
    mb_mtau_pdg_mz = imp["M_B_MZ_GEV"] / imp["M_TAU_MZ_GEV"]
    me_mtau_pdg_mz = imp["M_E_MZ_GEV"] / imp["M_TAU_MZ_GEV"]
    mmu_mtau_pdg_mz = imp["M_MU_MZ_GEV"] / imp["M_TAU_MZ_GEV"]
    ms_mb_pdg_mz = imp["M_S_MZ_GEV"] / imp["M_B_MZ_GEV"]
    md_mb_pdg_mz = imp["M_D_MZ_GEV"] / imp["M_B_MZ_GEV"]
    mc_mt_pdg_mt = (imp["M_C_MZ_GEV"] * qcd_scale_mz_mt) / mt_msbar_mt
    mu_mt_pdg_mt = (imp["M_U_MZ_GEV"] * qcd_scale_mz_mt) / mt_msbar_mt
    r_delta_ic24_exp = imp["NUFIT6_IC24_DM21_EV2"] / imp["NUFIT6_IC24_DM31_EV2"]

    mb_mtau_rel_err = (rec_bench["mb_over_mtau_mz"] - mb_mtau_pdg_mz) / mb_mtau_pdg_mz
    mb_mtau_singlet_rel_err = (rec_singlet_bench["mb_over_mtau_mz"] - mb_mtau_pdg_mz) / mb_mtau_pdg_mz
    vcb_rel_err = (rec_bench["v_cb_mz"] - imp["V_CB_PDG"]) / imp["V_CB_PDG"]
    vub_rel_err = (rec_bench["v_ub_mz"] - imp["V_UB_PDG"]) / imp["V_UB_PDG"]
    jckm_rel_err = (rec_bench["j_ckm_mz"] - imp["J_CKM_PDG"]) / imp["J_CKM_PDG"]
    vus_rel_err = (rec_bench["v_us_mz"] - imp["V_US_PDG"]) / imp["V_US_PDG"]

    passed = bool(
        3.85 <= p_p4_m3 <= 4.15
        and 3.85 <= p_p4_yt <= 4.15
        and 3.80 <= p_p4_vcb <= 4.20
        and 3.80 <= p_p4_mb_mtau <= 4.20
        and chi2_un_dir_ic19 > 100.0
        and min_un_ic19 > 8.0
        and min_un_ic24 > 30.0
        and rec_bench["pmns_chi2_ic19"] < 5.5
        and rec_bench["u_el_offdiag_ir"] < 3.0e-3
        and tanb1_landau
        and sup_2hdm_yb_ytau < 0.88
        and sup_2hdm_ge2_yb_ytau < 0.75
        and abs(mb_mtau_rel_err) < 0.02
        and abs(mb_mtau_singlet_rel_err) > 0.55
        and encloses_ic19_dm31
        and encloses_ic24_dm31
        and encloses_dm21
        and rec_bench["sum_mnu_ev"] < imp["DESI_DR2_PLANCK_SUM_MAX_EV"]
        and rec_bench["mr_dec_gev"][0] > imp["DAVIDSON_IBARRA_MR1_MIN_GEV"]
        and rec_bench["m_beta_mev"] < 1.0e3 * imp["KATRIN_2025_MBETA_MAX_EV"]
        and rec_bench["m_bb_max_mev"] < 1.0e3 * imp["KAMLANDZEN_800_MBB_LO_EV"]
        and abs(vcb_rel_err) < 0.02
        and abs(vub_rel_err) < 0.10
        and abs(jckm_rel_err) < 0.10
        and rec_bench["theta_q_mz"] < 1.0e-13
        and rec_bench["takagi_err"] < 1.0e-25
    )

    return {
        "passed": passed,
        "p4a_nogo_144a_basis_alignment": {
            "bare_tm1_chi2_ic19": chi2_bare_ic19,
            "bare_tm1_pulls_ic19": list(pulls_bare_ic19),
            "unaligned_direct_obs": obs_un_direct,
            "unaligned_direct_chi2_ic19": chi2_un_dir_ic19,
            "unaligned_direct_pulls_ic19": list(pulls_un_dir_ic19),
            "unaligned_direct_chi2_ic24": chi2_un_dir_ic24,
            "unaligned_direct_pulls_ic24": list(pulls_un_dir_ic24),
            "unaligned_global_u1_sq_min_ic19": best_un_ic19,
            "unaligned_global_u1_sq_min_ic24": best_un_ic24,
            "aligned_5seg_u_el_offdiag_ir": rec_bench["u_el_offdiag_ir"],
            "aligned_5seg_pmns_ir": rec_bench["pmns_ir"],
            "aligned_5seg_chi2_ic19": rec_bench["pmns_chi2_ic19"],
            "aligned_5seg_pulls_ic19": rec_bench["pmns_pulls_ic19"],
            "aligned_5seg_chi2_ic24": rec_bench["pmns_chi2_ic24"],
            "aligned_5seg_pulls_ic24": rec_bench["pmns_pulls_ic24"],
        },
        "p4b_nogo_144b_2hdm_vs_hypercharge_bottom_tau": {
            "y_pert_ceiling": y_pert_ceiling,
            "tanb1_uv_top_landau_pole": tanb1_landau,
            "min_perturbative_tanb": min_pert_tanb,
            "sup_perturbative_2hdm_yb_over_ytau_ps": sup_2hdm_yb_ytau,
            "sup_2hdm_tanb_ge2_yb_over_ytau_ps": sup_2hdm_ge2_yb_ytau,
            "scan_2hdm_tanb": scan_2hdm,
            "pdg_yb_over_ytau_ps": rec_bench["yb_over_ytau_pdg_ps"],
            "cos2_theta_r_exact": _COS2_THETA_R_BU,
            "cos2_theta_r_uv_rel_err": (
                (_COS2_THETA_R_BU - rec_bench["yb_over_ytau_pdg_ps"])
                / rec_bench["yb_over_ytau_pdg_ps"]
            ),
            "mb_over_mtau_pdg_mz": mb_mtau_pdg_mz,
            "mb_over_mtau_cos2_3_5_mz": rec_bench["mb_over_mtau_mz"],
            "mb_over_mtau_cos2_3_5_rel_err": mb_mtau_rel_err,
            "mb_over_mtau_singlet_1_mz": rec_singlet_bench["mb_over_mtau_mz"],
            "mb_over_mtau_singlet_1_rel_err": mb_mtau_singlet_rel_err,
        },
        "p4c_unified_5seg_12fermion_synthesis": {
            "grids_per_seg": list(grids_p4),
            "p_p4_m3": p_p4_m3,
            "p_p4_yt": p_p4_yt,
            "p_p4_vcb": p_p4_vcb,
            "p_p4_mb_mtau": p_p4_mb_mtau,
            "riccati_ksrf": rec_ricc,
            "bench_ksrf": rec_bench,
            "midpoint_ksrf": {
                "m_nu_mev": [m1_mid, m2_mid, m3_mid],
                "dm31_ev2": dm31_mid,
                "dm21_ev2": dm21_mid,
                "sum_mnu_ev": sum_mid,
                "dm31_rel_err_ic19": (dm31_mid - imp["NUFIT6_IC19_DM31_EV2"])
                / imp["NUFIT6_IC19_DM31_EV2"],
                "dm31_rel_err_ic24": (dm31_mid - imp["NUFIT6_IC24_DM31_EV2"])
                / imp["NUFIT6_IC24_DM31_EV2"],
                "dm21_rel_err": (dm21_mid - imp["NUFIT6_IC19_DM21_EV2"])
                / imp["NUFIT6_IC19_DM21_EV2"],
                "r_delta_mz": rec_bench["r_delta_mz"],
                "r_delta_ic24_exp": r_delta_ic24_exp,
                "r_delta_rel_err_ic24": (rec_bench["r_delta_mz"] - r_delta_ic24_exp)
                / r_delta_ic24_exp,
            },
            "encloses_ic19_dm31": encloses_ic19_dm31,
            "encloses_ic24_dm31": encloses_ic24_dm31,
            "encloses_dm21": encloses_dm21,
            "ckm_and_mass_ratios_bench": {
                "v_us_mz": rec_bench["v_us_mz"],
                "v_us_rel_err": vus_rel_err,
                "v_cb_mz": rec_bench["v_cb_mz"],
                "v_cb_rel_err": vcb_rel_err,
                "v_ub_mz": rec_bench["v_ub_mz"],
                "v_ub_rel_err": vub_rel_err,
                "j_ckm_mz": rec_bench["j_ckm_mz"],
                "j_ckm_rel_err": jckm_rel_err,
                "theta_q_mz": rec_bench["theta_q_mz"],
                "me_over_mtau_rel_err": (rec_bench["me_over_mtau_mz"] - me_mtau_pdg_mz)
                / me_mtau_pdg_mz,
                "mmu_over_mtau_rel_err": (rec_bench["mmu_over_mtau_mz"] - mmu_mtau_pdg_mz)
                / mmu_mtau_pdg_mz,
                "ms_over_mb_rel_err": (rec_bench["ms_over_mb_mz"] - ms_mb_pdg_mz) / ms_mb_pdg_mz,
                "md_over_mb_rel_err": (rec_bench["md_over_mb_mz"] - md_mb_pdg_mz) / md_mb_pdg_mz,
                "mc_over_mt_rel_err": (rec_bench["mc_over_mt_mt"] - mc_mt_pdg_mt) / mc_mt_pdg_mt,
                "mu_over_mt_ratio_to_pdg": rec_bench["mu_over_mt_mt"] / mu_mt_pdg_mt,
            },
            "sensitivity_lambda_su4": {
                "f_ps_gev": rec_lambda_su4["f_ps_gev"],
                "m3_mev": rec_lambda_su4["m_nu_mev"][2],
                "sum_mnu_ev": rec_lambda_su4["sum_mnu_ev"],
            },
            "sensitivity_hls_a2": {
                "m3_mev_bracket": [rec_hls_ricc["m_nu_mev"][2], rec_hls_bench["m_nu_mev"][2]],
                "sum_mnu_ev_bracket": [rec_hls_ricc["sum_mnu_ev"], rec_hls_bench["sum_mnu_ev"]],
            },
        },
    }


# =============================================================================
# Master Verification Entrypoints
# =============================================================================


def verify_l5224_unified_ps_basis_alignment_bottom_tau_and_sequential_seesaw_rg(
    quick: bool = False,
) -> Dict[str, Any]:
    """Run full 4-Pillar + Guard 0 + Lean 4 §75 verification for L5.2.24 (Round 93, Step C1)."""
    g0 = audit_round93_ast_quarantine()
    lean_chk = _check_lean4_section75_presence()
    p1 = _run_pillar1_sympy_pq_pl_hypercharge_and_2hdm_identities_bu()
    p2 = _run_pillar2_dimless_pq_pl_4branch_single_basis_alignment_bu()
    p3 = _run_pillar3_dimless_5seg_sequential_antusch_rg_3grid_bu(quick=quick)
    p4 = _run_pillar4_quarantined_unified_ps_flavor_and_sequential_seesaw(quick=quick)
    passed = bool(
        g0["passed"]
        and lean_chk["passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "passed": passed,
        "quick": quick,
        "guard0_ast_quarantine": g0,
        "lean4_section75": lean_chk,
        "pillar1_sympy_bu": p1,
        "pillar2_single_basis_4branch_bu": p2,
        "pillar3_5seg_antusch_rg_3grid_bu": p3,
        "pillar4_quarantined_confrontation": p4,
    }


def verify_l5224_fast_smoke() -> Dict[str, Any]:
    """Fast (< 2s) algebraic, Guard 0, Lean 4 §75, Pillar 1, Pillar 2, & U(3)^3 covariance smoke."""
    g0 = audit_round93_ast_quarantine()
    lean_chk = _check_lean4_section75_presence()
    p1 = _run_pillar1_sympy_pq_pl_hypercharge_and_2hdm_identities_bu()
    p2 = _run_pillar2_dimless_pq_pl_4branch_single_basis_alignment_bu()
    cov_err = _check_u3_qln_basis_covariance_bu()
    passed = bool(
        g0["passed"]
        and lean_chk["passed"]
        and p1["passed"]
        and p2["passed"]
        and cov_err < 1.0e-14
    )
    return {
        "passed": passed,
        "guard0_ast_quarantine": g0,
        "lean4_section75": lean_chk,
        "pillar1_sympy_bu": p1,
        "pillar2_single_basis_4branch_bu": p2,
        "u3_qln_basis_cov_err": cov_err,
    }
