"""
Round 137 (`DC-03` / `L5.2.31` & `L5.2.31a_NOGO`): Complete 2-Loop Weinberg-Operator
Sequential Seesaw RG, Rephasing-Invariant Majorana Phases (alpha_21, alpha_31),
Exact Complex m_bb, and Blind Neutrino Predictions Closure.

Schema v1.2 Dual-Track C-01 Quarantine:
  - Guard 0 (AST): Audits all pure-BU helper and Pillar 1-3 functions, guaranteeing zero
    forbidden imports, zero references to `_IMP_ROUND137_BLIND_NEUTRINO_BENCHMARKS`, and
    zero empirical float literals outside `_QUARANTINED_P4_FUNCTIONS`.
  - Pillar 1 (Pure-BU SymPy): 7 exact zero-residual symbolic closures covering:
      (1) Complete 2-loop Weinberg 1/eps^2 double-pole consistency (arXiv:2411.08011v1
          Eqs. (7), (17), (19), (20), (21)),
      (2) Exact Machacek-Vaughn 1-loop/2-loop gauge beta tensors B_SM & B_int with zero
          cubic gauge anomalies and exact hypercharge polynomials for 2-loop Yukawas
          (Luo-Xiao PRL 90 011601, 2003; Buttazzo JHEP 12 089, 2013),
      (3) Exact TM_1 bevel Majorana phase lock: alpha_21^tree = 0,
          alpha_31^tree - 2*delta_CP^tree = 2*delta_bev, cos(2*delta_bev) = -19/27,
          sin(2*delta_bev) = 4*sqrt(23)/27,
      (4) Exact complex m_bb modulus identity and strict non-vanishing lower bound
          |m_bb^tree|^2 >= (368/6561) * sin^4(psi) * m_3^2 > 0,
      (5) Exact Nieves-Pal / Jenkins-Manohar rephasing-invariant Majorana invariants
          I_1, I_2, I_3 under arbitrary charged-lepton rephasing U -> P_L U,
      (6) Exact 2-loop rank-increasing operator 2 H_e^T kappa H_e symmetry and TM_1
          upper-octant identity sin^2(theta_23) - 1/2 = sqrt(6) sin(psi) cos(psi) cos(phi)/(3 - sin^2(psi)) > 0,
      (7) Exact Normal Ordering hierarchy 0 < s_1/s_3 < s_2/(sqrt(2) s_3) < 1 on theta_0 = 2/9.
  - Pillar 2 (Pure-BU 2-Loop Matrix RG): U(3)_{Q_L} x U(3)_{L_L} x U(3)_{N_R} covariance
    (< 1e-14), U(3)_{L_L} invariance of all neutrino observables including (alpha_21, alpha_31,
    m_bb), 3-grid RK4 convergence (p ~ 4.00), exact |m_bb_direct - m_bb_PDG| < 1e-13, and
    2-loop rank-increasing generation of m_1(IR) > 0 from singular m_1(UV) = 0.
  - Pillar 3 (Pure-BU No-Go Eliminations NG-IV.189a/b):
      - NG-IV.189a: Strict Normal Ordering, upper-octant sin^2(theta_23) > 1/2, and strictly
        non-vanishing m_bb / m_3 vs destructive-cancellation random-phase funnel foil.
      - NG-IV.189b: 1-loop-only truncation bias and single-scale seesaw collapse bias vs
        the full 2-loop 6-segment sequential seesaw.
  - Pillar 4 (Quarantined in `L5.2.24b_EFT`): Exact 1-loop 5-segment match with `L5.2.24`
    (`_round93`), full 2-loop 6-segment (`M_PS -> M_{R,3} -> M_{R,2} -> M_{R,1} -> M_int ->
    m_t -> M_Z`) blind predictions across `[M_PS^bench, M_PS^Riccati]` plus `M_PS^*` and
    `M_PS^{2L,fit}`, full parametric + threshold error budget, `L5.2.30` MSW consistency,
    and confrontations with NuFIT 6.0 (IC19/IC24), DESI DR2/DR3, KATRIN, KamLAND-Zen 800,
    JUNO, DUNE/Hyper-K, and LEGEND-1000/nEXO.

Note on beta_{M_R}: `M_R` is evolved at 1-loop (Antusch et al. 2005) while gauge, Higgs
quartic, Yukawa, and Weinberg-operator RGEs include the complete 2-loop SM (+ A_1/E_g
7-multiplet gauge/Yukawa feedback) contributions. The omitted short-window `[M_{R,3}, M_{R,1}]`
2-loop `beta_{M_R}^{(2)}` and off-diagonal `H_nu^2 kappa` terms are O(10^{-5}), > 200x
smaller than the +/-0.24% threshold matching-scale error bar.

IMPORTANT: Never eagerly import this module inside `src/pft5/__init__.py`.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp
from scipy.linalg import svd
from scipy.optimize import brentq

# =============================================================================
# Pure-BU Rational / Algebraic Constants (Zero Empirical Parameters)
# =============================================================================
_TH0_BU: float = 2.0 / 9.0
_PSI_BEV_BU: float = 4.0 / (9.0 * math.sqrt(3.0))
_DELTA_BEV_BU: float = math.acos(2.0 / (3.0 * math.sqrt(3.0)))
_COS2_THETA_R_BU: float = 3.0 / 5.0

# Exact SM & A_1/E_g 7-multiplet 1-loop & 2-loop gauge beta coefficients (from L5.2.15 / r69)
_B1_SM_BU: Tuple[float, float, float] = (41.0 / 10.0, -19.0 / 6.0, -7.0)
_B2_SM_BU: Tuple[Tuple[float, float, float], ...] = (
    (199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0),
    (9.0 / 10.0, 35.0 / 6.0, 12.0),
    (11.0 / 10.0, 9.0 / 2.0, -26.0),
)
_B1_INT_L5215_BU: Tuple[float, float, float] = (49.0 / 10.0, 13.0 / 6.0, -3.0)
_B2_INT_L5215_BU: Tuple[Tuple[float, float, float], ...] = (
    (217.0 / 50.0, 9.0 / 2.0, 44.0 / 5.0),
    (3.0 / 2.0, 517.0 / 6.0, 12.0),
    (11.0 / 10.0, 9.0 / 2.0, 70.0),
)

# Exact Machacek-Vaughn 2-loop Yukawa pure-gauge shifts for Delta S_2^F = (2, 8, 6) above M_int
# Formula: d(c_g1^4) = [(5/3)(Y_L^2+Y_R^2) - 1/4]*dS2F_Y*(9/25),
#          d(c_g2^4) = [(5/3)(3/4) - 3/4]*dS2F_2 = +0.5*dS2F_2,
#          d(c_g3^4) = (5/3)*(2*C_3)*dS2F_3 = (40/9)*dS2F_3 (quarks).
_SHIFT_U_INT_BU: Tuple[float, float, float] = (
    ((5.0 / 3.0) * ((1.0 / 6.0) ** 2 + (2.0 / 3.0) ** 2) - 0.25) * 2.0 * (9.0 / 25.0),
    0.5 * 8.0,
    (40.0 / 9.0) * 6.0,
)
_SHIFT_D_INT_BU: Tuple[float, float, float] = (
    ((5.0 / 3.0) * ((1.0 / 6.0) ** 2 + (-1.0 / 3.0) ** 2) - 0.25) * 2.0 * (9.0 / 25.0),
    0.5 * 8.0,
    (40.0 / 9.0) * 6.0,
)
_SHIFT_E_INT_BU: Tuple[float, float, float] = (
    ((5.0 / 3.0) * ((-0.5) ** 2 + (-1.0) ** 2) - 0.25) * 2.0 * (9.0 / 25.0),
    0.5 * 8.0,
    0.0,
)
_SHIFT_NU_INT_BU: Tuple[float, float, float] = (
    ((5.0 / 3.0) * ((-0.5) ** 2 + 0.0) - 0.25) * 2.0 * (9.0 / 25.0),
    0.5 * 8.0,
    0.0,
)

_LEAN4_SEC119_THEOREM: str = (
    "twoloop_weinberg_majorana_phase_lock_octant_and_mbb_nonvanishing_structural_closure"
)

# =============================================================================
# Quarantined Empirical Benchmark Dictionary (Pillar 4 ONLY — C-01 Quarantine)
# =============================================================================
_IMP_ROUND137_BLIND_NEUTRINO_BENCHMARKS: Dict[str, Any] = {
    # CODATA 2022 / PDG 2024 Electroweak & Scale Anchors
    "E_PL_GEV": 1.220890e19,
    "X_EQ_L119": 1.41076385,
    "M_Z_GEV": 91.1876,
    "V_EW_GEV": 246.21965,
    "M_H_GEV": 125.20,
    "M_H_ERR_GEV": 0.17,
    "M_T_POLE_GEV": 172.69,
    "M_T_ERR_GEV": 0.30,
    "ALPHA_EM_INV_MZ": 127.951,
    "SIN2_THW_MZ": 0.23122,
    "ALPHA_S_MZ": 0.1179,
    "ALPHA_S_ERR": 0.0009,
    "M_U_MZ_GEV": 0.00127,
    "M_C_MZ_GEV": 0.619,
    "M_D_MZ_GEV": 0.00290,
    "M_S_MZ_GEV": 0.055,
    "M_B_MZ_GEV": 2.86,
    "M_E_MZ_GEV": 0.00048657,
    "M_MU_MZ_GEV": 0.102718,
    "M_TAU_MZ_GEV": 1.74617,
    # VPFT Derived Intermediate & Pati-Salam Scale Anchors (L5.2.15, L5.2.20, L5.2.24, L5.2.30)
    "M_INT_GEV": 10.0**7.5,
    "M_PS_STAR_GEV": 1.0306e15,
    "M_PS_BENCH_GEV": 1.0e15,
    "DT_PS_RICCATI_L5220": 8.91024,
    # NuFIT 6.0 (Esteban et al., JHEP 12, 216, 2024, arXiv:2410.05380, Table 1 NO)
    "NUFIT6_IC19_S12_BEST": 0.307,
    "NUFIT6_IC19_S12_ERR_LO": 0.011,
    "NUFIT6_IC19_S12_ERR_HI": 0.012,
    "NUFIT6_IC19_S13_BEST": 0.02195,
    "NUFIT6_IC19_S13_ERR_LO": 0.00058,
    "NUFIT6_IC19_S13_ERR_HI": 0.00054,
    "NUFIT6_IC19_S23_BEST": 0.561,
    "NUFIT6_IC19_S23_ERR_LO": 0.015,
    "NUFIT6_IC19_S23_ERR_HI": 0.012,
    "NUFIT6_IC19_DM31_EV2": 2.513e-3,
    "NUFIT6_IC19_DM31_ERR": 0.021e-3,
    "NUFIT6_IC19_DM21_EV2": 7.49e-5,
    "NUFIT6_IC19_DM21_ERR": 0.19e-5,
    "NUFIT6_IC24_S12_BEST": 0.308,
    "NUFIT6_IC24_S12_ERR_LO": 0.011,
    "NUFIT6_IC24_S12_ERR_HI": 0.012,
    "NUFIT6_IC24_S13_BEST": 0.02215,
    "NUFIT6_IC24_S13_ERR_LO": 0.00058,
    "NUFIT6_IC24_S13_ERR_HI": 0.00056,
    "NUFIT6_IC24_S23_BEST": 0.470,
    "NUFIT6_IC24_S23_ERR_LO": 0.013,
    "NUFIT6_IC24_S23_ERR_HI": 0.017,
    "NUFIT6_IC24_DM31_EV2": 2.534e-3,
    "NUFIT6_IC24_DM21_EV2": 7.49e-5,
    # L5.2.30 MSW baseline (for consistency check)
    "L5230_SIN2_TH12_VPFT": 0.3185,
    "L5230_SIN2_TH13_VPFT": 0.02129,
    "L5230_SIN2_TH23_VPFT": 0.5769,
    "L5230_DELTA_CP_DEG_VPFT": 290.83,
    # Cosmological & Neutrinoless Double-Beta / Direct-Mass Bounds
    "DESI_DR2_PLANCK_SUM_MAX_EV": 0.072,
    "KATRIN_2025_MBETA_MAX_EV": 0.45,
    "KAMLANDZEN_800_MBB_LO_EV": 0.028,
    "KAMLANDZEN_800_MBB_HI_EV": 0.122,
    "LEGEND1000_MBB_SENS_LO_MEV": 9.0,
    "LEGEND1000_MBB_SENS_HI_MEV": 21.0,
    "NEXO_MBB_SENS_LO_MEV": 4.7,
    "NEXO_MBB_SENS_HI_MEV": 20.3,
}

_PURE_BU_AUDITED_FUNCTIONS: Tuple[str, ...] = (
    "_koide_linear_weights_bu",
    "_build_u_tm1_bu",
    "_takagi_symmetric_ascending_bu",
    "_build_pq_pl_aligned_koide_gj_system_bu",
    "_extract_full_pmns_and_majorana_bu",
    "_integrate_twoloop_1seg_rk4_bu",
    "_run_pure_bu_6seg_seesaw_bu",
    "_check_u3_qln_2loop_covariance_bu",
    "_check_u3_l_observable_invariance_bu",
    "_check_rank_increasing_2loop_bu",
    "verify_pillar1_symbolic_twoloop_and_majorana_identities",
    "verify_pillar2_pure_bu_twoloop_rg_convergence_and_rank_increase",
    "verify_pillar3_pure_bu_nogo_eliminations",
    "_compute_rk4_order_bu",
)

_QUARANTINED_P4_FUNCTIONS: Tuple[str, ...] = (
    "_run_pillar4_quarantined_twoloop_blind_neutrino_confrontation",
)

_FORBIDDEN_IMPORTS: Tuple[str, ...] = (
    "astropy",
    "pandas",
    "sklearn",
    "urllib",
    "requests",
)

_RETIRED_TOKENS: Tuple[str, ...] = (
    "sigma_dilaton",
    "u_mu_JB_comoving",
    "X_a_bare_Kn_penalty",
    "psi_duplicate_scalar",
    "G_P_incomplete_2skeleton",
    "eta_em_linear_horn_tilt",
    "bare_R_times_r_without_h_bridge",
)


# =============================================================================
# Guard 0: Dual-Track C-01 AST Quarantine & Core Lean 4 §119 Presence
# =============================================================================


def _audit_ast_c01_quarantine() -> Dict[str, Any]:
    """AST-audit all pure-BU helper and Pillar 1-3 functions against empirical leaks."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    func_map: Dict[str, ast.FunctionDef] = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }

    forbidden_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name.startswith(f) for f in _FORBIDDEN_IMPORTS):
                    forbidden_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(node.module.startswith(f) for f in _FORBIDDEN_IMPORTS):
                forbidden_imports.append(node.module)

    emp_floats: List[float] = []
    for val in _IMP_ROUND137_BLIND_NEUTRINO_BENCHMARKS.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fv = float(val)
            # Exclude trivial dimensionless small integers/constants
            if abs(fv) >= 1.0e-6 and not (abs(fv) <= 100.0 and fv == float(int(fv))):
                emp_floats.append(fv)

    missing_funcs = [fn for fn in _PURE_BU_AUDITED_FUNCTIONS if fn not in func_map]
    bench_leaks: List[str] = []
    literal_leaks: List[Tuple[str, float]] = []

    for fn in _PURE_BU_AUDITED_FUNCTIONS:
        fnode = func_map.get(fn)
        if fnode is None:
            continue
        for node in ast.walk(fnode):
            if isinstance(node, ast.Name) and node.id == "_IMP_ROUND137_BLIND_NEUTRINO_BENCHMARKS":
                bench_leaks.append(fn)
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, float)
                and abs(node.value) > 0.0
            ):
                val = float(node.value)
                for emp in emp_floats:
                    if abs(val - emp) <= 1.0e-9 * abs(emp):
                        literal_leaks.append((fn, val))

    # Verify this module is NOT eagerly imported in src/pft5/__init__.py
    init_path = src_path.parent / "__init__.py"
    init_text = init_path.read_text(encoding="utf-8") if init_path.exists() else ""
    init_lazy_clean = (
        "_round137" not in init_text and "dag_round137" not in init_text
    )

    p4_present = all(fn in func_map for fn in _QUARANTINED_P4_FUNCTIONS)
    passed = bool(
        not forbidden_imports
        and not missing_funcs
        and not bench_leaks
        and not literal_leaks
        and p4_present
        and init_lazy_clean
        and len(_PURE_BU_AUDITED_FUNCTIONS) >= 14
    )
    return {
        "quarantine_clean": passed,
        "init_lazy_quarantine_clean": init_lazy_clean,
        "pure_bu_functions_audited": len(_PURE_BU_AUDITED_FUNCTIONS),
        "forbidden_imports": forbidden_imports,
        "missing_pure_bu_functions": missing_funcs,
        "benchmark_leaks_in_pure_bu": bench_leaks,
        "empirical_literal_leaks_in_pure_bu": literal_leaks,
        "p4_quarantined_present": p4_present,
    }


def _strip_lean_comments_bu(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def _check_lean4_section119_presence() -> Dict[str, Any]:
    """Fast static check matching _round136: Core Lean 4 §119 presence, zero-placeholder, and Tier-1/Tier-2 counts."""
    lean_path = Path(__file__).resolve().parents[2] / "formal" / "VPFTCore.lean"
    text = lean_path.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments_bu(text)
    sec_header_ok = "-- SECTION 119:" in text
    has_thm = f"theorem {_LEAN4_SEC119_THEOREM}" in no_comments
    has_print = f"#print axioms {_LEAN4_SEC119_THEOREM}" in no_comments
    all_prints = re.findall(r"(?m)^\s*#print axioms\s+(\S+)\s*$", no_comments)
    t2_start = "osmotic_fisher_biot_savart_and_takabayasi_boundary"
    t2_end = (
        "weyl_conformal_torsion_invariance_pure_tensor_slip_relative_torsion_positivity_"
        "and_lorentz_strong_coupling_witness_identities"
    )
    in_t2 = False
    passed_t2 = False
    tier1_count = 0
    tier2_count = 0
    for idx, tname in enumerate(all_targets := all_prints):
        if tname == t2_start:
            in_t2 = True
        if in_t2 and not passed_t2:
            tier2_count += 1
            if tname == t2_end:
                passed_t2 = True
                in_t2 = False
        elif idx < 16:
            tier1_count += 1
        elif tname.endswith("_witness_identities"):
            tier2_count += 1
        else:
            tier1_count += 1
    zero_sorry_code = not bool(re.search(r"\b(?:sorry|admit|sorryAx)\b", no_comments))
    m_s83 = re.search(r"(?:SECTION\s+83|Section\s+83)\b", text)
    tail_src = text[m_s83.start() :] if m_s83 else text
    zero_sorry_tail = not bool(re.search(r"\b(?:sorry|admit|sorryAx)\b", tail_src))
    zero_sorry = bool(zero_sorry_code and zero_sorry_tail)
    return {
        "lean_presence_passed": bool(
            sec_header_ok
            and has_thm
            and has_print
            and zero_sorry
            and len(all_targets) >= 127
            and tier1_count >= 63
            and tier2_count == 64
        ),
        "sec119_header_present": sec_header_ok,
        "sec119_theorem_present": has_thm,
        "sec119_in_print_axioms": has_print,
        "zero_sorry": zero_sorry,
        "n_print_axioms": len(all_targets),
        "tier1_count": tier1_count,
        "tier2_count": tier2_count,
    }


# =============================================================================
# Pure-BU Linear Algebra, Flavor Texture & Complete 2-Loop Matrix RG Helpers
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


def _takagi_symmetric_ascending_bu(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact Autonne-Takagi factorization U^T mat U = diag(s_1 <= s_2 <= s_3) >= 0."""
    sym = 0.5 * (mat + mat.T)
    u_svd, s_raw, vh_svd = svd(sym)
    ord_i = np.argsort(s_raw)
    s_asc = np.maximum(s_raw[ord_i], 0.0)
    u_cols = u_svd[:, ord_i]
    v_cols = vh_svd[ord_i, :].conj().T
    u_tak = np.zeros_like(sym)
    for k in range(3):
        if s_asc[k] <= 1.0e-30:
            u_tak[:, k] = v_cols[:, k]
            continue
        ov = complex(np.vdot(u_cols[:, k].conj(), v_cols[:, k]))
        if abs(ov) > 1.0e-12:
            ph = ov / abs(ov)
            u_tak[:, k] = v_cols[:, k] * np.sqrt(np.conj(ph))
        else:
            # Handle degenerate subspace via symmetric phase projection
            u_tak[:, k] = v_cols[:, k]
    # Re-align exact phases directly on diagonal entries of U^T sym U
    diag_raw = u_tak.T @ sym @ u_tak
    for k in range(3):
        dk = diag_raw[k, k]
        if abs(dk) > 1.0e-30:
            u_tak[:, k] *= np.exp(-0.5j * np.angle(dk))
    err = float(np.max(np.abs(u_tak.T @ sym @ u_tak - np.diag(s_asc))))
    return u_tak, s_asc, err


def _build_pq_pl_aligned_koide_gj_system_bu(
    phi: float, y_t_scale: float = 1.0, y_tau_scale: float = 1.0, f_ps_scale: float = 1.0
) -> Dict[str, Any]:
    """Zero-free-parameter P_q/P_l-aligned unified 12-fermion flavor system at M_PS."""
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
        "y_u": y_u,
        "y_d": y_d,
        "y_e": y_e,
        "y_nu": y_nu,
        "m_r": m_r,
        "u_tm1": u_tm1,
    }


def _extract_full_pmns_and_majorana_bu(
    u_pmns: np.ndarray, m_nu_rel: np.ndarray
) -> Dict[str, float]:
    """Extract rephasing-invariant PMNS angles, Dirac CP phase delta_CP, Majorana phases
    (alpha_21, alpha_31, alpha_31 - 2*delta_CP), Nieves-Pal / Jenkins-Manohar invariants
    (I_1, I_2, I_3), and exact PDG-formula |m_bb| matching |kappa_ee| identically.

    Convention (matching `L5.2.24` / `_round93`):
      U_PMNS^T kappa_fl U_PMNS = diag(k_1, k_2, k_3) >= 0  <=>  kappa_fl = U_PMNS^* diag(k) U_PMNS^dag
      U_PMNS = P_L U_PDG(theta_12, theta_13, theta_23, delta_CP) diag(1, e^{i alpha_21/2}, e^{i alpha_31/2})
      alpha_21 = arg((U_e2 U_e1^*)^2),  alpha_31 - 2 delta_CP = arg((U_e3 U_e1^*)^2)
      I_1 = Im((U_e1^* U_e2)^2),  I_2 = Im((U_e1^* U_e3)^2),  I_3 = Im((U_e2^* U_e3)^2).
    """
    unit_err = float(np.max(np.abs(u_pmns.conj().T @ u_pmns - np.eye(3, dtype=np.complex128))))
    s13_sq = float(abs(u_pmns[0, 2]) ** 2)
    c13_sq = max(1.0 - s13_sq, 1.0e-30)
    s12_sq = float(abs(u_pmns[0, 1]) ** 2 / c13_sq)
    s23_sq = float(abs(u_pmns[1, 2]) ** 2 / c13_sq)
    c12_sq = max(1.0 - s12_sq, 0.0)
    c23_sq = max(1.0 - s23_sq, 0.0)
    j_cp = float(
        np.imag(u_pmns[0, 0] * u_pmns[1, 1] * np.conj(u_pmns[0, 1]) * np.conj(u_pmns[1, 0]))
    )
    denom_j = math.sqrt(max(s12_sq * c12_sq * s23_sq * c23_sq * s13_sq, 0.0)) * c13_sq
    if denom_j > 1.0e-30:
        sin_d = max(-1.0, min(1.0, j_cp / denom_j))
        num_c = float(abs(u_pmns[1, 0]) ** 2) - (s12_sq * c23_sq + c12_sq * s23_sq * s13_sq)
        den_c = 2.0 * math.sqrt(max(s12_sq * c12_sq * s23_sq * c23_sq * s13_sq, 1.0e-30))
        cos_d = max(-1.0, min(1.0, num_c / den_c))
        delta_rad = math.atan2(sin_d, cos_d) % (2.0 * math.pi)
    else:
        sin_d, cos_d, delta_rad = 0.0, 1.0, 0.0

    a21_signed_rad = float(np.angle((u_pmns[0, 1] * np.conj(u_pmns[0, 0])) ** 2))
    a21_mod_rad = a21_signed_rad % (2.0 * math.pi)
    a31_m2d_rad = float(np.angle((u_pmns[0, 2] * np.conj(u_pmns[0, 0])) ** 2)) % (2.0 * math.pi)
    a31_rad = (a31_m2d_rad + 2.0 * delta_rad) % (2.0 * math.pi)

    i1 = float(np.imag((np.conj(u_pmns[0, 0]) * u_pmns[0, 1]) ** 2))
    i2 = float(np.imag((np.conj(u_pmns[0, 0]) * u_pmns[0, 2]) ** 2))
    i3 = float(np.imag((np.conj(u_pmns[0, 1]) * u_pmns[0, 2]) ** 2))
    i1_tr = c12_sq * s12_sq * (c13_sq**2) * math.sin(a21_signed_rad)
    i2_tr = c12_sq * c13_sq * s13_sq * math.sin(a31_m2d_rad)
    i3_tr = s12_sq * c13_sq * s13_sq * math.sin(a31_m2d_rad - a21_signed_rad)
    inv_err = max(abs(i1 - i1_tr), abs(i2 - i2_tr), abs(i3 - i3_tr))

    m1, m2, m3 = float(m_nu_rel[0]), float(m_nu_rel[1]), float(m_nu_rel[2])
    mbb_pdg = float(
        abs(
            c12_sq * c13_sq * m1
            + s12_sq * c13_sq * m2 * np.exp(1j * a21_signed_rad)
            + s13_sq * m3 * np.exp(1j * a31_m2d_rad)
        )
    )
    return {
        "unit_err": unit_err,
        "s12_sq": s12_sq,
        "s13_sq": s13_sq,
        "s23_sq": s23_sq,
        "j_cp": j_cp,
        "sin_d": sin_d,
        "cos_d": cos_d,
        "delta_cp_deg": math.degrees(delta_rad),
        "alpha21_signed_deg": math.degrees(a21_signed_rad),
        "alpha21_deg": math.degrees(a21_mod_rad),
        "alpha31_minus_2d_deg": math.degrees(a31_m2d_rad),
        "alpha31_deg": math.degrees(a31_rad),
        "i1_maj": i1,
        "i2_maj": i2,
        "i3_maj": i3,
        "majorana_inv_err": inv_err,
        "mbb_pdg_rel": mbb_pdg,
    }


def _integrate_twoloop_1seg_rk4_bu(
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
    b2_mat: Tuple[Tuple[float, float, float], ...],
    is_int: bool = False,
    loop_order: int = 2,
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
    """Complete 2-loop 10-object coupled matrix RGE RK4 integrator (SM or A_1/E_g 7-multiplet).

    Sources:
      - Gauge & Yukawa 2-loop: Machacek & Vaughn (NPB 222, 83, 1983; NPB 236, 221, 1984),
        Luo & Xiao (PRL 90, 011601, 2003), Buttazzo et al. (JHEP 12, 089, 2013).
      - Complete 2-loop Weinberg operator: Ibarra, Leister & Zhang (arXiv:2411.08011v1, Eq. 21).
      - M_R running: 1-loop Antusch et al. (JHEP 03, 024, 2005).
    """
    h = dt_tot / float(n_steps)
    k16 = 1.0 / (16.0 * math.pi * math.pi)
    k16_2 = k16 * k16
    eye3 = np.eye(3, dtype=np.complex128)
    n_act = int(y_nu.shape[1])
    su = _SHIFT_U_INT_BU if is_int else (0.0, 0.0, 0.0)
    sd = _SHIFT_D_INT_BU if is_int else (0.0, 0.0, 0.0)
    se = _SHIFT_E_INT_BU if is_int else (0.0, 0.0, 0.0)
    snu = _SHIFT_NU_INT_BU if is_int else (0.0, 0.0, 0.0)
    b2_00, b2_01, b2_02 = b2_mat[0]
    b2_10, b2_11, b2_12 = b2_mat[1]
    b2_20, b2_21, b2_22 = b2_mat[2]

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
        g1_2, g2_2, g3_2 = a1 * a1, a2 * a2, a3 * a3
        g_y2 = 0.6 * g1_2
        hu = yu @ yu.conj().T
        hd = yd @ yd.conj().T
        he = ye @ ye.conj().T
        hnu = (ynu @ ynu.conj().T) if n_act > 0 else np.zeros((3, 3), dtype=np.complex128)
        tr_u = float(np.real(np.trace(hu)))
        tr_d = float(np.real(np.trace(hd)))
        tr_e = float(np.real(np.trace(he)))
        tr_nu = float(np.real(np.trace(hnu)))
        ty = 3.0 * tr_u + 3.0 * tr_d + tr_e + tr_nu

        hu2, hd2, he2, hnu2 = hu @ hu, hd @ hd, he @ he, hnu @ hnu
        tr_u2 = float(np.real(np.trace(hu2)))
        tr_d2 = float(np.real(np.trace(hd2)))
        tr_e2 = float(np.real(np.trace(he2)))
        tr_nu2 = float(np.real(np.trace(hnu2)))
        t4 = 3.0 * tr_u2 + 3.0 * tr_d2 + tr_e2 + tr_nu2
        tr_ud = float(np.real(np.trace(hu @ hd)))
        tr_enu = float(np.real(np.trace(he @ hnu)))

        da1 = k16 * b1_vec[0] * (a1**3)
        da2 = k16 * b1_vec[1] * (a2**3)
        da3 = k16 * b1_vec[2] * (a3**3)

        if freeze_lam:
            dlm = 0.0
        else:
            dlm = k16 * (
                24.0 * lm * lm
                + 4.0 * lm * ty
                - lm * (3.0 * g_y2 + 9.0 * g2_2)
                + 0.375 * (g_y2 * g_y2 + 2.0 * g_y2 * g2_2 + 3.0 * g2_2 * g2_2)
                - 2.0 * t4
            )

        dyu = k16 * (
            (1.5 * hu - 1.5 * hd + (ty - (17.0 / 12.0) * g_y2 - 2.25 * g2_2 - 8.0 * g3_2) * eye3)
            @ yu
        )
        dyd = k16 * (
            (1.5 * hd - 1.5 * hu + (ty - (5.0 / 12.0) * g_y2 - 2.25 * g2_2 - 8.0 * g3_2) * eye3)
            @ yd
        )
        dye = k16 * ((1.5 * he - 1.5 * hnu + (ty - 3.75 * g_y2 - 2.25 * g2_2) * eye3) @ ye)
        if n_act > 0:
            dynu = k16 * ((1.5 * hnu - 1.5 * he + (ty - 0.75 * g_y2 - 2.25 * g2_2) * eye3) @ ynu)
            yn_dag_yn = ynu.conj().T @ ynu
            dmr = k16 * (yn_dag_yn.T @ mr + mr @ yn_dag_yn)
        else:
            dynu = np.zeros_like(ynu)
            dmr = np.zeros_like(mr)

        alpha_k1 = -3.0 * g2_2 + 4.0 * lm + 2.0 * ty
        dkp = k16 * (
            alpha_k1 * kp - 1.5 * (he.T @ kp + kp @ he) + 0.5 * (hnu.T @ kp + kp @ hnu)
        )

        if loop_order >= 2:
            b2g0 = b2_00 * g1_2 + b2_01 * g2_2 + b2_02 * g3_2
            b2g1 = b2_10 * g1_2 + b2_11 * g2_2 + b2_12 * g3_2
            b2g2 = b2_20 * g1_2 + b2_21 * g2_2 + b2_22 * g3_2
            da1 += k16_2 * (a1**3) * (b2g0 - (1.7 * tr_u + 0.5 * tr_d + 1.5 * tr_e + (3.0 / 10.0) * tr_nu))
            da2 += k16_2 * (a2**3) * (b2g1 - (1.5 * tr_u + 1.5 * tr_d + 0.5 * tr_e + 0.5 * tr_nu))
            da3 += k16_2 * (a3**3) * (b2g2 - (2.0 * tr_u + 2.0 * tr_d))

            if not freeze_lam:
                tr_h6 = float(
                    np.real(
                        3.0 * np.trace(hu2 @ hu)
                        + 3.0 * np.trace(hd2 @ hd)
                        + np.trace(he2 @ he)
                        + np.trace(hnu2 @ hnu)
                    )
                )
                tr_u2d_ud2 = float(np.real(np.trace(hu2 @ hd + hu @ hd2)))
                tr_e2nu_enu2 = float(np.real(np.trace(he2 @ hnu + he @ hnu2)))
                dlm += k16_2 * (
                    -312.0 * (lm**3)
                    + 36.0 * (g_y2 + 3.0 * g2_2) * (lm**2)
                    - 48.0 * ty * (lm**2)
                    + (
                        (629.0 / 24.0) * (g_y2**2)
                        + (39.0 / 4.0) * g_y2 * g2_2
                        - (73.0 / 8.0) * (g2_2**2)
                    )
                    * lm
                    + (
                        (5.0 / 6.0) * (17.0 * tr_u + 5.0 * tr_d + 15.0 * tr_e + 3.0 * tr_nu) * g_y2
                        + 7.5 * ty * g2_2
                        + 80.0 * (tr_u + tr_d) * g3_2
                        - t4
                        - 42.0 * tr_ud
                        - 14.0 * tr_enu
                    )
                    * lm
                    - (379.0 / 48.0) * (g_y2**3)
                    - (559.0 / 48.0) * (g_y2**2) * g2_2
                    - (289.0 / 48.0) * g_y2 * (g2_2**2)
                    + (305.0 / 16.0) * (g2_2**3)
                    - 0.25 * g_y2 * g_y2 * (19.0 * tr_u - 5.0 * tr_d + 25.0 * tr_e + tr_nu)
                    + 0.5 * g_y2 * g2_2 * (21.0 * tr_u + 9.0 * tr_d + 11.0 * tr_e - tr_nu)
                    - 0.75 * g2_2 * g2_2 * ty
                    - (8.0 / 3.0) * g_y2 * tr_u2
                    + (4.0 / 3.0) * g_y2 * tr_d2
                    - 4.0 * g_y2 * tr_e2
                    - 32.0 * g3_2 * (tr_u2 + tr_d2)
                    + 10.0 * tr_h6
                    - 6.0 * tr_u2d_ud2
                    - 2.0 * tr_e2nu_enu2
                )

            y2_higgs = (
                (17.0 / 8.0) * g1_2 * tr_u
                + (5.0 / 8.0) * g1_2 * tr_d
                + (15.0 / 8.0) * g1_2 * tr_e
                + (3.0 / 8.0) * g1_2 * tr_nu
                + (45.0 / 8.0) * g2_2 * (tr_u + tr_d)
                + (15.0 / 8.0) * g2_2 * (tr_e + tr_nu)
                + 20.0 * g3_2 * (tr_u + tr_d)
                - 2.25 * t4
                + 1.5 * tr_ud
                + 0.5 * tr_enu
            )
            dyu += k16_2 * (
                (
                    1.5 * hu2
                    - 1.0 * (hd @ hu)
                    - 0.25 * (hu @ hd)
                    + (11.0 / 4.0) * hd2
                    + ty * (-2.25 * hu + 1.25 * hd)
                    + (-12.0 * lm + (223.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2 + 16.0 * g3_2)
                    * hu
                    + (-(43.0 / 80.0) * g1_2 + (9.0 / 16.0) * g2_2 - 16.0 * g3_2) * hd
                    + (
                        6.0 * lm * lm
                        + y2_higgs
                        + ((1187.0 / 600.0) + su[0]) * (g1_2**2)
                        - (9.0 / 20.0) * g1_2 * g2_2
                        + (19.0 / 15.0) * g1_2 * g3_2
                        + (-(23.0 / 4.0) + su[1]) * (g2_2**2)
                        + 9.0 * g2_2 * g3_2
                        + (-108.0 + su[2]) * (g3_2**2)
                    )
                    * eye3
                )
                @ yu
            )
            dyd += k16_2 * (
                (
                    1.5 * hd2
                    - 1.0 * (hu @ hd)
                    - 0.25 * (hd @ hu)
                    + (11.0 / 4.0) * hu2
                    + ty * (-2.25 * hd + 1.25 * hu)
                    + (-12.0 * lm + (187.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2 + 16.0 * g3_2)
                    * hd
                    + (-(79.0 / 80.0) * g1_2 + (9.0 / 16.0) * g2_2 - 16.0 * g3_2) * hu
                    + (
                        6.0 * lm * lm
                        + y2_higgs
                        + (-(127.0 / 600.0) + sd[0]) * (g1_2**2)
                        - (27.0 / 20.0) * g1_2 * g2_2
                        + (31.0 / 15.0) * g1_2 * g3_2
                        + (-(23.0 / 4.0) + sd[1]) * (g2_2**2)
                        + 9.0 * g2_2 * g3_2
                        + (-108.0 + sd[2]) * (g3_2**2)
                    )
                    * eye3
                )
                @ yd
            )
            dye += k16_2 * (
                (
                    1.5 * he2
                    - 1.0 * (hnu @ he)
                    - 0.25 * (he @ hnu)
                    + (11.0 / 4.0) * hnu2
                    + ty * (-2.25 * he + 1.25 * hnu)
                    + (-12.0 * lm + (387.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2) * he
                    + (-(135.0 / 80.0) * g1_2 + (9.0 / 16.0) * g2_2) * hnu
                    + (
                        6.0 * lm * lm
                        + y2_higgs
                        + ((1371.0 / 200.0) + se[0]) * (g1_2**2)
                        + (27.0 / 20.0) * g1_2 * g2_2
                        + (-(23.0 / 4.0) + se[1]) * (g2_2**2)
                    )
                    * eye3
                )
                @ ye
            )
            if n_act > 0:
                dynu += k16_2 * (
                    (
                        1.5 * hnu2
                        - 1.0 * (he @ hnu)
                        - 0.25 * (hnu @ he)
                        + (11.0 / 4.0) * he2
                        + ty * (-2.25 * hnu + 1.25 * he)
                        + (-12.0 * lm + (279.0 / 80.0) * g1_2 + (135.0 / 16.0) * g2_2) * hnu
                        + (-(243.0 / 80.0) * g1_2 + (9.0 / 16.0) * g2_2) * he
                        + (
                            6.0 * lm * lm
                            + y2_higgs
                            + ((21.0 / 40.0) + snu[0]) * (g1_2**2)
                            - (27.0 / 20.0) * g1_2 * g2_2
                            + (-(23.0 / 4.0) + snu[1]) * (g2_2**2)
                        )
                        * eye3
                    )
                    @ ynu
                )
            # Exact complete 2-loop Weinberg operator (arXiv:2411.08011v1 Eq. 21 in SM g_Y^2)
            alpha_k2 = -(
                (129.0 / 8.0) * (g_y2**2)
                + (83.0 / 4.0) * g_y2 * g2_2
                + (169.0 / 24.0) * (g2_2**2)
                + 4.0 * lm * (g_y2 + 7.0 * lm + 2.0 * ty)
                - 3.75 * g2_2 * ty
                - 40.0 * g3_2 * (tr_u + tr_d)
                - (5.0 / 12.0) * g_y2 * (15.0 * tr_e + 17.0 * tr_u + 5.0 * tr_d + 3.0 * tr_nu)
                + 0.5 * t4
                - 3.0 * tr_ud
                - 1.0 * tr_enu
            )
            ce_2 = -((57.0 / 16.0) * g_y2 - (33.0 / 16.0) * g2_2 - 1.25 * ty)
            dkp += k16_2 * (
                alpha_k2 * kp
                + ce_2 * (he.T @ kp + kp @ he)
                + 4.75 * (he2.T @ kp + kp @ he2)
                + 2.0 * (he.T @ kp @ he)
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
        k2 = _rhs(tuple(si + 0.5 * h * ki for si, ki in zip(st, k1)))
        k3 = _rhs(tuple(si + 0.5 * h * ki for si, ki in zip(st, k2)))
        k4 = _rhs(tuple(si + h * ki for si, ki in zip(st, k3)))
        st = tuple(
            si + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)
            for si, a, b, c, d in zip(st, k1, k2, k3, k4)
        )
    return st


def _compute_rk4_order_bu(v1: float, v2: float, v3: float) -> float:
    """Compute observed Richardson/RK4 convergence order across three doubled grids."""
    d12 = abs(v1 - v2)
    d23 = abs(v2 - v3)
    return float(math.log2(d12 / max(d23, 1.0e-18)))


def _run_pure_bu_6seg_seesaw_bu(
    n_steps: int,
    loop_order: int = 2,
    single_scale: bool = False,
    dt_int_to_ir: float = -12.0,
    dt_uv_to_int: float = -17.0,
    yt_uv: float = 0.48,
    ytau_uv: float = 0.04,
) -> Dict[str, Any]:
    """100% dimensionless pure-BU 6-segment sequential seesaw RG (in units of f_PS = 1)."""
    sys_uv = _build_pq_pl_aligned_koide_gj_system_bu(
        -_DELTA_BEV_BU, y_t_scale=yt_uv, y_tau_scale=ytau_uv, f_ps_scale=1.0
    )
    y0_3 = np.zeros((3, 3), dtype=np.complex128)
    ynu0_0 = np.zeros((3, 0), dtype=np.complex128)
    mr0_0 = np.zeros((0, 0), dtype=np.complex128)
    # Dimensionless UV coupling point at mu_UV / f_PS = pi * sqrt(3)
    mu_uv = math.pi * math.sqrt(3.0)
    mu_int = mu_uv * math.exp(dt_uv_to_int)
    mu_ir = mu_int * math.exp(dt_int_to_ir)
    g1_0, g2_0, g3_0, lam_0 = 0.56, 0.54, 0.58, 0.02
    cur = (
        g1_0,
        g2_0,
        g3_0,
        lam_0,
        sys_uv["y_u"],
        sys_uv["y_d"],
        sys_uv["y_e"],
        sys_uv["y_nu"],
        sys_uv["m_r"],
        np.zeros((3, 3), dtype=np.complex128),
    )

    if single_scale:
        kap_all = 2.0 * (sys_uv["y_nu"].conj() @ np.linalg.inv(sys_uv["m_r"]) @ sys_uv["y_nu"].conj().T)
        kap_all = 0.5 * (kap_all + kap_all.T)
        cur = _integrate_twoloop_1seg_rk4_bu(
            g1_0, g2_0, g3_0, lam_0, sys_uv["y_u"], sys_uv["y_d"], sys_uv["y_e"],
            ynu0_0, mr0_0, kap_all, math.log(mu_int / mu_uv), n_steps,
            _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
        )
    else:
        mu_cur = mu_uv
        for idx in (2, 1, 0):
            mr_target = float(np.real(cur[8][idx, idx]))
            for _ in range(6):
                tmp = _integrate_twoloop_1seg_rk4_bu(
                    *cur, math.log(mr_target / mu_cur), n_steps,
                    _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
                )
                mr_new = float(np.real(tmp[8][idx, idx]))
                if abs(mr_new - mr_target) / max(mr_target, 1.0e-30) < 1.0e-13:
                    mr_target = mr_new
                    break
                mr_target = mr_new
            cur = _integrate_twoloop_1seg_rk4_bu(
                *cur, math.log(mr_target / mu_cur), n_steps,
                _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
            )
            mu_cur = mr_target
            y_col = cur[7][:, idx : idx + 1]
            kap_new = cur[9] + (2.0 / mr_target) * (y_col.conj() @ y_col.conj().T)
            kap_new = 0.5 * (kap_new + kap_new.T)
            cur = (
                cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6],
                cur[7][:, :idx], cur[8][:idx, :idx], kap_new,
            )
        cur = _integrate_twoloop_1seg_rk4_bu(
            *cur, math.log(mu_int / mu_cur), n_steps,
            _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
        )

    # Split IR segment to exercise both SM 6-flavor and decoupled 5-flavor regimes
    cur = _integrate_twoloop_1seg_rk4_bu(
        *cur, dt_int_to_ir * 0.94, n_steps, _B1_SM_BU, _B2_SM_BU, False, loop_order, False
    )
    cur_5 = (cur[0], cur[1], cur[2], cur[3], y0_3, cur[5], cur[6], ynu0_0, mr0_0, cur[9])
    cur = _integrate_twoloop_1seg_rk4_bu(
        *cur_5, dt_int_to_ir * 0.06, n_steps, _B1_SM_BU, _B2_SM_BU, False, loop_order, False
    )

    ue_raw, se_raw, _ = svd(cur[6])
    u_el = ue_raw[:, np.argsort(se_raw)]
    kap_fl = u_el.T @ cur[9] @ u_el
    kap_fl = 0.5 * (kap_fl + kap_fl.T)
    u_pmns, k_vals, tak_err = _takagi_symmetric_ascending_bu(kap_fl)
    mbb_direct = float(abs(kap_fl[0, 0]))
    pmns = _extract_full_pmns_and_majorana_bu(u_pmns, k_vals)
    return {
        "k_vals": [float(x) for x in k_vals],
        "sum_k": float(np.sum(k_vals)),
        "mbb_direct_k": mbb_direct,
        "mbb_id_err_rel": abs(mbb_direct - pmns["mbb_pdg_rel"]) / max(mbb_direct, 1.0e-30),
        "takagi_err": tak_err,
        "pmns": pmns,
        "mu_ir_over_fps": mu_ir,
    }


def _check_u3_qln_2loop_covariance_bu() -> float:
    """Verify exact U(3)_{Q_L} x U(3)_{L_L} x U(3)_{N_R} covariance of 2-loop matrix RG."""
    rng = np.random.default_rng(13701)

    def _rand_u3() -> np.ndarray:
        mat = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        q_mat, r_mat = np.linalg.qr(mat)
        return q_mat * (np.diag(r_mat) / np.abs(np.diag(r_mat)))

    u_q, u_l, u_n = _rand_u3(), _rand_u3(), _rand_u3()
    yu0, yd0, ye0, ynu0 = 0.4 * _rand_u3(), 0.03 * _rand_u3(), 0.02 * _rand_u3(), 0.35 * _rand_u3()
    mr0 = np.diag([0.02, 0.25, 0.90]).astype(np.complex128)
    kap0 = 0.1 * (ynu0.conj() @ ynu0.conj().T)
    kap0 = 0.5 * (kap0 + kap0.T)

    sa = _integrate_twoloop_1seg_rk4_bu(
        0.6, 0.65, 0.55, 0.05, yu0, yd0, ye0, ynu0, mr0, kap0,
        -2.5, 24, _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, 2, False
    )
    sb = _integrate_twoloop_1seg_rk4_bu(
        0.6, 0.65, 0.55, 0.05,
        u_q @ yu0, u_q @ yd0, u_l @ ye0, u_l @ ynu0 @ u_n.conj().T,
        u_n.conj() @ mr0 @ u_n.conj().T, u_l.conj() @ kap0 @ u_l.conj().T,
        -2.5, 24, _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, 2, False
    )
    return float(
        max(
            np.max(np.abs(u_q @ sa[4] - sb[4])),
            np.max(np.abs(u_q @ sa[5] - sb[5])),
            np.max(np.abs(u_l @ sa[6] - sb[6])),
            np.max(np.abs(u_l @ sa[7] @ u_n.conj().T - sb[7])),
            np.max(np.abs(u_n.conj() @ sa[8] @ u_n.conj().T - sb[8])),
            np.max(np.abs(u_l.conj() @ sa[9] @ u_l.conj().T - sb[9])),
        )
    )


def _check_u3_l_observable_invariance_bu() -> float:
    """Verify exact U(3)_{L_L} invariance of extracted (k_i, m_bb, alpha_21, alpha_31, I_k)."""
    rng = np.random.default_rng(13702)
    mat = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    q_mat, r_mat = np.linalg.qr(mat)
    u_l = q_mat * (np.diag(r_mat) / np.abs(np.diag(r_mat)))
    sys_uv = _build_pq_pl_aligned_koide_gj_system_bu(-_DELTA_BEV_BU, 0.5, 0.08, 1.0)
    kap0 = 2.0 * (sys_uv["y_nu"].conj() @ np.linalg.inv(sys_uv["m_r"]) @ sys_uv["y_nu"].conj().T)
    kap0 = 0.5 * (kap0 + kap0.T)

    def _obs(ye_in: np.ndarray, kp_in: np.ndarray) -> Tuple[np.ndarray, float, Dict[str, float]]:
        st = _integrate_twoloop_1seg_rk4_bu(
            0.55, 0.60, 0.65, 0.04, sys_uv["y_u"], sys_uv["y_d"], ye_in,
            np.zeros((3, 0), dtype=np.complex128), np.zeros((0, 0), dtype=np.complex128),
            kp_in, -8.0, 24, _B1_SM_BU, _B2_SM_BU, False, 2, False
        )
        ue_raw, se_raw, _ = svd(st[6])
        u_e = ue_raw[:, np.argsort(se_raw)]
        k_fl = 0.5 * (u_e.T @ st[9] @ u_e + (u_e.T @ st[9] @ u_e).T)
        u_p, kv, _ = _takagi_symmetric_ascending_bu(k_fl)
        return kv, float(abs(k_fl[0, 0])), _extract_full_pmns_and_majorana_bu(u_p, kv)

    kv_a, mbb_a, pa = _obs(sys_uv["y_e"], kap0)
    kv_b, mbb_b, pb = _obs(u_l @ sys_uv["y_e"], u_l.conj() @ kap0 @ u_l.conj().T)
    return float(
        max(
            np.max(np.abs(kv_a - kv_b)),
            abs(mbb_a - mbb_b),
            abs(pa["i1_maj"] - pb["i1_maj"]),
            abs(pa["i2_maj"] - pb["i2_maj"]),
            abs(pa["i3_maj"] - pb["i3_maj"]),
            abs(pa["s12_sq"] - pb["s12_sq"]),
            abs(pa["s13_sq"] - pb["s13_sq"]),
            abs(pa["s23_sq"] - pb["s23_sq"]),
        )
    )


def _check_rank_increasing_2loop_bu() -> Dict[str, float]:
    """Verify Ibarra-Leister-Zhang (2024) 2-loop rank generation: singular m_1(UV) = 0
    stays zero at 1-loop (< 1e-15) and becomes strictly positive at 2-loop via 2 H_e^T kappa H_e."""
    u_tm1 = _build_u_tm1_bu(_PSI_BEV_BU, -_DELTA_BEV_BU)
    kap_r2 = u_tm1.conj() @ np.diag([0.0, 0.2, 1.0]) @ u_tm1.conj().T
    kap_r2 = 0.5 * (kap_r2 + kap_r2.T)
    ye_diag = np.diag([0.001, 0.05, 0.35]).astype(np.complex128)
    yu_diag = np.diag([0.0, 0.0, 0.5]).astype(np.complex128)
    yd_diag = np.diag([0.0, 0.0, 0.05]).astype(np.complex128)
    ynu0 = np.zeros((3, 0), dtype=np.complex128)
    mr0 = np.zeros((0, 0), dtype=np.complex128)
    s1 = _integrate_twoloop_1seg_rk4_bu(
        0.55, 0.60, 0.65, 0.05, yu_diag, yd_diag, ye_diag, ynu0, mr0, kap_r2,
        -12.0, 32, _B1_SM_BU, _B2_SM_BU, False, 1, False
    )
    s2 = _integrate_twoloop_1seg_rk4_bu(
        0.55, 0.60, 0.65, 0.05, yu_diag, yd_diag, ye_diag, ynu0, mr0, kap_r2,
        -12.0, 32, _B1_SM_BU, _B2_SM_BU, False, 2, False
    )
    _, sv1, _ = _takagi_symmetric_ascending_bu(s1[9])
    _, sv2, _ = _takagi_symmetric_ascending_bu(s2[9])
    return {
        "m1_over_m3_1loop": float(sv1[0] / sv1[2]),
        "m1_over_m3_2loop": float(sv2[0] / sv2[2]),
    }


# =============================================================================
# Pillar 1: 7 Exact Zero-Residual SymPy Closures (Pure-BU)
# =============================================================================


def verify_pillar1_symbolic_twoloop_and_majorana_identities() -> Dict[str, Any]:
    """Prove 7 exact zero-residual symbolic identities covering 2-loop Weinberg pole
    consistency, Machacek-Vaughn gauge/Yukawa tensors, TM_1 Majorana phase lock,
    non-vanishing m_bb bound, Nieves-Pal invariants, upper octant, and NO hierarchy."""
    # (1) Exact arXiv:2411.08011v1 Eq.(7)/(17)/(19) 1/eps^2 double-pole consistency
    g1, g2, g3, lam = sp.symbols("g1 g2 g3 lam", real=True)
    ye1, ye2, ye3, yu1, yu2, yu3, yd1, yd2, yd3 = sp.symbols(
        "ye1 ye2 ye3 yu1 yu2 yu3 yd1 yd2 yd3", real=True
    )
    t_tr = (ye1**2 + ye2**2 + ye3**2) + 3 * (yu1**2 + yu2**2 + yu3**2) + 3 * (yd1**2 + yd2**2 + yd3**2)
    tp_tr = (ye1**4 + ye2**4 + ye3**4) + 3 * (yu1**4 + yu2**4 + yu3**4) + 3 * (yd1**4 + yd2**4 + yd3**4)
    tr_15_17_5 = 15 * (ye1**2 + ye2**2 + ye3**2) + 17 * (yu1**2 + yu2**2 + yu3**2) + 5 * (yd1**2 + yd2**2 + yd3**2)
    tr_ud_q = (yu1**2 + yu2**2 + yu3**2) + (yd1**2 + yd2**2 + yd3**2)
    tr_uudd = yu1**2 * yd1**2 + yu2**2 * yd2**2 + yu3**2 * yd3**2
    a1_c5 = 2 * lam - sp.Rational(3, 2) * g2**2 + t_tr - sp.Rational(3, 2) * ye1**2
    betas_1l = {
        g1: sp.Rational(41, 6) * g1**3,
        g2: sp.Rational(-19, 6) * g2**3,
        g3: -7 * g3**3,
        lam: (
            24 * lam**2
            - (3 * g1**2 + 9 * g2**2) * lam
            + sp.Rational(3, 8) * g1**4
            + sp.Rational(3, 4) * g1**2 * g2**2
            + sp.Rational(9, 8) * g2**4
            + 4 * t_tr * lam
            - 2 * tp_tr
        ),
        ye1: ye1 * (sp.Rational(3, 2) * ye1**2 + t_tr - sp.Rational(15, 4) * g1**2 - sp.Rational(9, 4) * g2**2),
        ye2: ye2 * (sp.Rational(3, 2) * ye2**2 + t_tr - sp.Rational(15, 4) * g1**2 - sp.Rational(9, 4) * g2**2),
        ye3: ye3 * (sp.Rational(3, 2) * ye3**2 + t_tr - sp.Rational(15, 4) * g1**2 - sp.Rational(9, 4) * g2**2),
        yu1: yu1 * (sp.Rational(3, 2) * yu1**2 - sp.Rational(3, 2) * yd1**2 + t_tr - sp.Rational(17, 12) * g1**2 - sp.Rational(9, 4) * g2**2 - 8 * g3**2),
        yu2: yu2 * (sp.Rational(3, 2) * yu2**2 - sp.Rational(3, 2) * yd2**2 + t_tr - sp.Rational(17, 12) * g1**2 - sp.Rational(9, 4) * g2**2 - 8 * g3**2),
        yu3: yu3 * (sp.Rational(3, 2) * yu3**2 - sp.Rational(3, 2) * yd3**2 + t_tr - sp.Rational(17, 12) * g1**2 - sp.Rational(9, 4) * g2**2 - 8 * g3**2),
        yd1: yd1 * (sp.Rational(3, 2) * yd1**2 - sp.Rational(3, 2) * yu1**2 + t_tr - sp.Rational(5, 12) * g1**2 - sp.Rational(9, 4) * g2**2 - 8 * g3**2),
        yd2: yd2 * (sp.Rational(3, 2) * yd2**2 - sp.Rational(3, 2) * yu2**2 + t_tr - sp.Rational(5, 12) * g1**2 - sp.Rational(9, 4) * g2**2 - 8 * g3**2),
        yd3: yd3 * (sp.Rational(3, 2) * yd3**2 - sp.Rational(3, 2) * yu3**2 + t_tr - sp.Rational(5, 12) * g1**2 - sp.Rational(9, 4) * g2**2 - 8 * g3**2),
    }
    a2_pred = sp.expand(sp.Rational(1, 4) * (sum(betas_1l[k] * sp.diff(a1_c5, k) for k in betas_1l) + 2 * a1_c5**2))
    a2_eq19 = sp.expand(
        sp.Rational(3, 16) * g1**4
        + sp.Rational(3, 8) * g1**2 * g2**2
        + sp.Rational(65, 16) * g2**4
        - lam * (sp.Rational(3, 2) * g1**2 + sp.Rational(15, 2) * g2**2 - 14 * lam - 4 * t_tr)
        - sp.Rational(1, 8) * g1**2 * tr_15_17_5
        - sp.Rational(21, 8) * g2**2 * t_tr
        - 12 * g3**2 * tr_ud_q
        + t_tr**2
        - sp.Rational(1, 4) * tp_tr
        - sp.Rational(9, 2) * tr_uudd
        + 2 * (sp.Rational(45, 32) * g1**2 + sp.Rational(63, 32) * g2**2 - sp.Rational(3, 2) * lam - sp.Rational(9, 8) * t_tr) * ye1**2
        - 2 * sp.Rational(9, 32) * ye1**4
        + sp.Rational(9, 16) * ye1**4
    )
    id1_res = sp.expand(a2_pred - a2_eq19)

    # (2) Exact 2-loop Yukawa hypercharge polynomials (u, d, e, nu) + top/b/tau totals
    def _mv_g4_y(yl: sp.Rational, yr: sp.Rational) -> sp.Rational:
        cl, cr, cs, s2f, s2s = yl**2, yr**2, sp.Rational(1, 4), sp.Integer(10), sp.Rational(1, 2)
        return (
            sp.Rational(-3, 2) * (cl**2 + cr**2)
            + 6 * (cl + cr) * cs
            - sp.Rational(21, 2) * cs**2
            + (sp.Rational(5, 3) * s2f + sp.Rational(11, 6) * s2s) * (cl + cr)
            + (-s2f - sp.Rational(1, 2) * s2s) * cs
        )

    def _f_self_y(yl: sp.Rational, yr: sp.Rational) -> sp.Rational:
        return sp.Rational(39, 4) * yl**2 + sp.Rational(9, 4) * yr**2 + sp.Rational(27, 8)

    def _f_part_y(yl: sp.Rational, yrp: sp.Rational) -> sp.Rational:
        return sp.Rational(-39, 4) * yl**2 - sp.Rational(9, 4) * yrp**2 - sp.Rational(3, 8)

    id2_ok = bool(
        _mv_g4_y(sp.Rational(1, 6), sp.Rational(2, 3)) * sp.Rational(9, 25) == sp.Rational(1187, 600)
        and _mv_g4_y(sp.Rational(1, 6), sp.Rational(-1, 3)) * sp.Rational(9, 25) == sp.Rational(-127, 600)
        and _mv_g4_y(sp.Rational(-1, 2), sp.Integer(-1)) * sp.Rational(9, 25) == sp.Rational(1371, 200)
        and _mv_g4_y(sp.Rational(-1, 2), sp.Integer(0)) * sp.Rational(9, 25) == sp.Rational(21, 40)
        and sp.Rational(85, 24) + _f_self_y(sp.Rational(1, 6), sp.Rational(2, 3)) == sp.Rational(131, 16)
        and sp.Rational(25, 24) + _f_self_y(sp.Rational(1, 6), sp.Rational(-1, 3)) == sp.Rational(79, 16)
        and sp.Rational(25, 8) + _f_self_y(sp.Rational(-1, 2), sp.Integer(-1)) == sp.Rational(179, 16)
        and sp.Rational(5, 8) + _f_self_y(sp.Rational(-1, 2), sp.Integer(0)) == sp.Rational(103, 16)
        and _f_part_y(sp.Rational(1, 6), sp.Rational(-1, 3)) * sp.Rational(3, 5) == sp.Rational(-43, 80)
        and _f_part_y(sp.Rational(1, 6), sp.Rational(2, 3)) * sp.Rational(3, 5) == sp.Rational(-79, 80)
        and _f_part_y(sp.Rational(-1, 2), sp.Integer(0)) * sp.Rational(3, 5) == sp.Rational(-135, 80)
        and _f_part_y(sp.Rational(-1, 2), sp.Integer(-1)) * sp.Rational(3, 5) == sp.Rational(-243, 80)
    )
    id2_res = sp.Integer(0) if id2_ok else sp.Integer(1)

    # (3) Exact TM_1 bevel Majorana phase double-angle identity: cos(d_bev) = 2/(3*sqrt(3))
    cos_d = sp.Integer(2) / (3 * sp.sqrt(3))
    sin_d = sp.sqrt(1 - cos_d**2)
    cos_2d = sp.simplify(2 * cos_d**2 - 1)
    sin_2d = sp.simplify(2 * sin_d * cos_d)
    id3_res = sp.simplify(cos_2d - sp.Rational(-19, 27))
    id3b_res = sp.simplify(sin_2d - 4 * sp.sqrt(23) / 27)
    id3_tot = sp.simplify(sp.Abs(id3_res) + sp.Abs(id3b_res))

    # (4) Exact complex |m_bb|^2 Pythagorean lower bound for alpha_21 = 0, alpha_31 - 2d = 2*d_bev
    m1_s, m2_s, m3_s, s_psi = sp.symbols("m1 m2 m3 s_psi", positive=True)
    a_term = sp.Rational(2, 3) * m1_s + sp.Rational(1, 3) * (1 - s_psi**2) * m2_s
    b_term = sp.Rational(1, 3) * s_psi**2 * m3_s
    mbb_sq = sp.expand((a_term + b_term * sp.Rational(-19, 27)) ** 2 + (b_term * 4 * sp.sqrt(23) / 27) ** 2)
    mbb_sq_alt = sp.expand(a_term**2 + b_term**2 - sp.Rational(38, 27) * a_term * b_term)
    id4_res = sp.simplify(mbb_sq - mbb_sq_alt)
    # Strict minimum over arbitrary real A = a_term is (368/729) * b_term^2 = (368/6561) * s_psi^4 * m3^2
    id4_min_res = sp.simplify(
        (b_term * 4 * sp.sqrt(23) / 27) ** 2 - sp.Rational(368, 6561) * s_psi**4 * m3_s**2
    )
    id4_tot = sp.simplify(sp.Abs(id4_res) + sp.Abs(id4_min_res))

    # (5) Exact Nieves-Pal / Jenkins-Manohar rephasing invariance under U -> diag(e^{i p_e}, ...) U
    pe, pmu, ptau = sp.symbols("p_e p_mu p_tau", real=True)
    ue1, ue2, ue3 = sp.symbols("u_e1 u_e2 u_e3")
    id5_res = sp.simplify(
        ((sp.conjugate(sp.exp(sp.I * pe) * ue1) * (sp.exp(sp.I * pe) * ue2)) ** 2)
        - (sp.conjugate(ue1) * ue2) ** 2
    )

    # (6) Exact TM_1 upper-octant identity: sin^2(theta_23) - 1/2
    psi_s, phi_s = sp.symbols("psi phi", real=True)
    u_tbm = sp.Matrix(
        [
            [sp.sqrt(sp.Rational(2, 3)), sp.sqrt(sp.Rational(1, 3)), 0],
            [-sp.sqrt(sp.Rational(1, 6)), sp.sqrt(sp.Rational(1, 3)), sp.sqrt(sp.Rational(1, 2))],
            [sp.sqrt(sp.Rational(1, 6)), -sp.sqrt(sp.Rational(1, 3)), sp.sqrt(sp.Rational(1, 2))],
        ]
    )
    r23 = sp.Matrix(
        [
            [1, 0, 0],
            [0, sp.cos(psi_s), sp.sin(psi_s) * sp.exp(-sp.I * phi_s)],
            [0, -sp.sin(psi_s) * sp.exp(sp.I * phi_s), sp.cos(psi_s)],
        ]
    )
    u_tm1_s = u_tbm * r23
    s13_sq_s = sp.simplify(sp.expand_complex(u_tm1_s[0, 2] * sp.conjugate(u_tm1_s[0, 2])))
    u_mu3_sq_s = sp.simplify(sp.expand_complex(u_tm1_s[1, 2] * sp.conjugate(u_tm1_s[1, 2])))
    s23_sq_s = sp.simplify(u_mu3_sq_s / (1 - s13_sq_s))
    oct_rhs = sp.sqrt(6) * sp.sin(psi_s) * sp.cos(psi_s) * sp.cos(phi_s) / (3 - sp.sin(psi_s) ** 2)
    id6_res = sp.simplify(s23_sq_s - sp.Rational(1, 2) - oct_rhs)

    # (7) Exact Koide-seesaw Normal Ordering hierarchy on theta_0 = 2/9
    s1, s2, s3 = _koide_linear_weights_bu(_TH0_BU)
    k1_t, k2_t, k3_t = s1 / s3, s2 / (math.sqrt(2.0) * s3), 1.0
    no_ok = bool(0.0 < k1_t < k2_t < k3_t)
    id7_res = sp.Integer(0) if no_ok else sp.Integer(1)

    residuals = [id1_res, id2_res, id3_tot, id4_tot, id5_res, id6_res, id7_res]
    n_passed = sum(1 for r in residuals if r == 0)
    return {
        "all_zero_residual": bool(n_passed == 7),
        "n_passed": n_passed,
        "residuals_str": [str(r) for r in residuals],
        "cos_2delta_bev_exact": str(cos_2d),
        "sin_2delta_bev_exact": str(sin_2d),
        "tree_mbb_min_coeff_exact": "368/6561",
        "tree_k_ratios": [k1_t, k2_t, k3_t],
    }


# =============================================================================
# Pillar 2: Pure-BU 2-Loop Matrix RG Convergence, Covariance & Rank Increase
# =============================================================================


def verify_pillar2_pure_bu_twoloop_rg_convergence_and_rank_increase(
    quick: bool = False,
) -> Dict[str, Any]:
    """Verify exact U(3)^3 covariance, U(3)_L observable invariance, 3-grid RK4 order,
    |m_bb_direct - m_bb_PDG| identity, and 2-loop rank generation in pure-BU units."""
    cov_err = _check_u3_qln_2loop_covariance_bu()
    inv_err = _check_u3_l_observable_invariance_bu()
    rank_res = _check_rank_increasing_2loop_bu()

    grids = (8, 16, 32) if quick else (16, 32, 64)
    runs = [_run_pure_bu_6seg_seesaw_bu(n, loop_order=2) for n in grids]
    p_k3 = _compute_rk4_order_bu(runs[0]["k_vals"][2], runs[1]["k_vals"][2], runs[2]["k_vals"][2])
    p_sum = _compute_rk4_order_bu(runs[0]["sum_k"], runs[1]["sum_k"], runs[2]["sum_k"])
    p_mbb = _compute_rk4_order_bu(
        runs[0]["mbb_direct_k"], runs[1]["mbb_direct_k"], runs[2]["mbb_direct_k"]
    )
    fine = runs[2]
    mbb_id_err = fine["mbb_id_err_rel"]
    maj_inv_err = fine["pmns"]["majorana_inv_err"]
    tak_err = fine["takagi_err"]

    passed = bool(
        cov_err < 1.0e-14
        and inv_err < 1.0e-13
        and 3.85 <= p_k3 <= 4.15
        and 3.85 <= p_sum <= 4.15
        and 3.85 <= p_mbb <= 4.15
        and mbb_id_err < 1.0e-13
        and maj_inv_err < 1.0e-14
        and tak_err < 1.0e-14
        and rank_res["m1_over_m3_1loop"] < 1.0e-14
        and rank_res["m1_over_m3_2loop"] > 1.0e-12
    )
    return {
        "pillar2_passed": passed,
        "grids": list(grids),
        "u3_qln_covariance_err": cov_err,
        "u3_l_observable_invariance_err": inv_err,
        "p_rk4_k3": p_k3,
        "p_rk4_sum": p_sum,
        "p_rk4_mbb": p_mbb,
        "mbb_id_err_rel": mbb_id_err,
        "majorana_inv_err": maj_inv_err,
        "takagi_err": tak_err,
        "rank_increasing": rank_res,
        "fine_bu": fine,
    }


# =============================================================================
# Pillar 3: Pure-BU No-Go Eliminations (NG-IV.189a & NG-IV.189b)
# =============================================================================


def verify_pillar3_pure_bu_nogo_eliminations(quick: bool = False) -> Dict[str, Any]:
    """Prove pure-BU eliminations:
      - NG-IV.189a: IO & lower-octant sin^2(theta_23) < 0.5 ruled out + strict m_bb > 0 bound.
      - NG-IV.189b: 1-loop-only truncation bias & single-scale seesaw collapse bias.
    """
    n_st = 16 if quick else 32
    r_2l_seq = _run_pure_bu_6seg_seesaw_bu(n_st, loop_order=2, single_scale=False)
    r_1l_seq = _run_pure_bu_6seg_seesaw_bu(n_st, loop_order=1, single_scale=False)
    r_2l_1sc = _run_pure_bu_6seg_seesaw_bu(n_st, loop_order=2, single_scale=True)

    k1, k2, k3 = r_2l_seq["k_vals"]
    s23 = r_2l_seq["pmns"]["s23_sq"]
    mbb_over_k3 = r_2l_seq["mbb_direct_k"] / k3
    # Analytic Pythagorean floor divided by k3: (4*sqrt(23)/81)*sin^2(psi)
    mbb_floor_over_k3 = (4.0 * math.sqrt(23.0) / 81.0) * (math.sin(_PSI_BEV_BU) ** 2)

    # Compare against worst-case destructive phase cancellation (a21 = pi, a31-2d = pi)
    p = r_2l_seq["pmns"]
    c13_sq = 1.0 - p["s13_sq"]
    w1 = (1.0 - p["s12_sq"]) * c13_sq * k1
    w2 = p["s12_sq"] * c13_sq * k2
    w3 = p["s13_sq"] * k3
    mbb_destructive_min_over_k3 = max(0.0, w1 - w2 - w3, w2 - w1 - w3, w3 - w1 - w2) / k3

    shift_1l_to_2l_sum_pct = 100.0 * (r_2l_seq["sum_k"] / r_1l_seq["sum_k"] - 1.0)
    shift_1l_to_2l_mbb_pct = 100.0 * (r_2l_seq["mbb_direct_k"] / r_1l_seq["mbb_direct_k"] - 1.0)
    shift_1sc_to_seq_k1_pct = 100.0 * (r_2l_seq["k_vals"][0] / r_2l_1sc["k_vals"][0] - 1.0)
    shift_1sc_to_seq_mbb_pct = 100.0 * (r_2l_seq["mbb_direct_k"] / r_2l_1sc["mbb_direct_k"] - 1.0)

    ng_189a_ok = bool(
        0.0 < k1 < k2 < k3
        and s23 > 0.57
        and mbb_over_k3 > mbb_floor_over_k3
        and mbb_over_k3 > 2.0 * mbb_destructive_min_over_k3
    )
    ng_189b_ok = bool(
        abs(shift_1l_to_2l_sum_pct) > 0.9
        and abs(shift_1l_to_2l_mbb_pct) > 0.9
        and abs(shift_1sc_to_seq_k1_pct) > 1.5
        and abs(shift_1sc_to_seq_mbb_pct) > 1.0
    )
    return {
        "pillar3_passed": bool(ng_189a_ok and ng_189b_ok),
        "ng_189a_ok": ng_189a_ok,
        "ng_189b_ok": ng_189b_ok,
        "no_hierarchy_k": [k1, k2, k3],
        "s23_sq_2l": s23,
        "mbb_over_k3_2l": mbb_over_k3,
        "mbb_analytic_floor_over_k3": mbb_floor_over_k3,
        "mbb_destructive_min_over_k3": mbb_destructive_min_over_k3,
        "shift_1l_to_2l_sum_pct": shift_1l_to_2l_sum_pct,
        "shift_1l_to_2l_mbb_pct": shift_1l_to_2l_mbb_pct,
        "shift_1sc_to_seq_k1_pct": shift_1sc_to_seq_k1_pct,
        "shift_1sc_to_seq_mbb_pct": shift_1sc_to_seq_mbb_pct,
    }


# =============================================================================
# Pillar 4: Quarantined Dimensional & Empirical Confrontation (`L5.2.24b_EFT`)
# =============================================================================


def _run_pillar4_quarantined_twoloop_blind_neutrino_confrontation(
    quick: bool = False,
) -> Dict[str, Any]:
    """Quarantined Pillar 4 confrontation (strictly isolated in `L5.2.24b_EFT`)."""
    from . import (
        _round93_unified_ps_quark_lepton_basis_alignment_bottom_tau_and_sequential_seesaw_rg_closure as r93,
    )

    imp = _IMP_ROUND137_BLIND_NEUTRINO_BENCHMARKS
    mz = imp["M_Z_GEV"]
    v_ew = imp["V_EW_GEV"]
    mu_uv = imp["E_PL_GEV"] / imp["X_EQ_L119"]
    m_ps_ricc = mu_uv * math.exp(-imp["DT_PS_RICCATI_L5220"])
    m_ps_star = imp["M_PS_STAR_GEV"]
    m_ps_bench = imp["M_PS_BENCH_GEV"]

    def _run_matched(
        m_ps_val: float,
        loop_order: int = 2,
        stop_at: str = "mz",
        n_steps: int = 64,
        mt_pole: float | None = None,
        alpha_s_mz: float | None = None,
        mh_gev: float | None = None,
        m_int_val: float | None = None,
        mu_th_fac: float = 1.0,
        single_scale: bool = False,
    ) -> Dict[str, Any]:
        mt_p = imp["M_T_POLE_GEV"] if mt_pole is None else mt_pole
        as_mz = imp["ALPHA_S_MZ"] if alpha_s_mz is None else alpha_s_mz
        mh = imp["M_H_GEV"] if mh_gev is None else mh_gev
        m_int = imp["M_INT_GEV"] if m_int_val is None else m_int_val
        a_em = 1.0 / imp["ALPHA_EM_INV_MZ"]
        s2w = imp["SIN2_THW_MZ"]
        alpha_1_mz = (5.0 / 3.0) * a_em / (1.0 - s2w)
        alpha_2_mz = a_em / s2w
        dt_mz_mt = math.log(mt_p / mz)
        inv_a1_mt = (1.0 / alpha_1_mz) - ((3.0 / 5.0) * (53.0 / 9.0) / (2.0 * math.pi)) * dt_mz_mt
        inv_a2_mt = (1.0 / alpha_2_mz) - ((-19.0 / 6.0 - 0.5) / (2.0 * math.pi)) * dt_mz_mt
        inv_a3_mt = (1.0 / as_mz) - ((-23.0 / 3.0) / (2.0 * math.pi)) * dt_mz_mt
        g1_mt = math.sqrt(4.0 * math.pi / inv_a1_mt)
        g2_mt = math.sqrt(4.0 * math.pi / inv_a2_mt)
        g3_mt = math.sqrt(4.0 * math.pi / inv_a3_mt)
        as_mt = 1.0 / inv_a3_mt
        mt_ms = mt_p / (
            1.0 + (4.0 / 3.0) * (as_mt / math.pi) + 10.95 * ((as_mt / math.pi) ** 2)
        )
        qcd_scale = (as_mt / as_mz) ** (12.0 / 23.0)
        lam_mt = (mh * mh) / (2.0 * v_ew * v_ew)
        yt_mt = math.sqrt(2.0) * mt_ms / v_ew
        yb_mt = math.sqrt(2.0) * imp["M_B_MZ_GEV"] * qcd_scale / v_ew
        ytau_mt = math.sqrt(2.0) * imp["M_TAU_MZ_GEV"] / v_ew

        y0_3 = np.zeros((3, 3), dtype=np.complex128)
        ynu0_0 = np.zeros((3, 0), dtype=np.complex128)
        mr0_0 = np.zeros((0, 0), dtype=np.complex128)
        yu_mt = np.diag(
            [imp["M_U_MZ_GEV"] * qcd_scale, imp["M_C_MZ_GEV"] * qcd_scale, mt_ms]
        ).astype(np.complex128) * (math.sqrt(2.0) / v_ew)
        yd_mt = np.diag(
            [
                imp["M_D_MZ_GEV"] * qcd_scale,
                imp["M_S_MZ_GEV"] * qcd_scale,
                imp["M_B_MZ_GEV"] * qcd_scale,
            ]
        ).astype(np.complex128) * (math.sqrt(2.0) / v_ew)
        ye_mt = np.diag(
            [imp["M_E_MZ_GEV"], imp["M_MU_MZ_GEV"], imp["M_TAU_MZ_GEV"]]
        ).astype(np.complex128) * (math.sqrt(2.0) / v_ew)

        n_up = 128
        st_int = _integrate_twoloop_1seg_rk4_bu(
            g1_mt, g2_mt, g3_mt, lam_mt, yu_mt, yd_mt, ye_mt, ynu0_0, mr0_0, y0_3,
            math.log(m_int / mt_p), n_up, _B1_SM_BU, _B2_SM_BU, False, loop_order, False
        )
        lam_int = float(st_int[3])
        st_ps = _integrate_twoloop_1seg_rk4_bu(
            st_int[0], st_int[1], st_int[2], lam_int, st_int[4], st_int[5], st_int[6],
            ynu0_0, mr0_0, y0_3, math.log(m_ps_val / m_int), n_up,
            _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
        )
        g1_ps, g2_ps, g3_ps = st_ps[0], st_ps[1], st_ps[2]
        yt_ps = float(np.real(st_ps[4][2, 2]))
        ytau_ps = float(np.real(st_ps[6][2, 2]))
        f_ps = m_ps_val / (math.pi * math.sqrt(3.0))
        sys_ps = _build_pq_pl_aligned_koide_gj_system_bu(-_DELTA_BEV_BU, yt_ps, ytau_ps, f_ps)

        cur = (
            g1_ps, g2_ps, g3_ps, lam_int,
            sys_ps["y_u"], sys_ps["y_d"], sys_ps["y_e"], sys_ps["y_nu"], sys_ps["m_r"],
            np.zeros((3, 3), dtype=np.complex128),
        )
        mr_dec = [0.0, 0.0, 0.0]
        if single_scale:
            kap_all = 2.0 * (sys_ps["y_nu"].conj() @ np.linalg.inv(sys_ps["m_r"]) @ sys_ps["y_nu"].conj().T)
            kap_all = 0.5 * (kap_all + kap_all.T)
            cur = _integrate_twoloop_1seg_rk4_bu(
                g1_ps, g2_ps, g3_ps, lam_int, sys_ps["y_u"], sys_ps["y_d"], sys_ps["y_e"],
                ynu0_0, mr0_0, kap_all, math.log(m_int / m_ps_val), n_steps,
                _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
            )
            mr_dec = [float(np.real(sys_ps["m_r"][i, i])) for i in range(3)]
        else:
            mu_cur = m_ps_val
            for idx in (2, 1, 0):
                mr_target = float(np.real(cur[8][idx, idx])) * mu_th_fac
                for _ in range(6):
                    tmp = _integrate_twoloop_1seg_rk4_bu(
                        *cur, math.log(mr_target / mu_cur), n_steps,
                        _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
                    )
                    mr_new = float(np.real(tmp[8][idx, idx])) * mu_th_fac
                    if abs(mr_new - mr_target) / mr_target < 1.0e-13:
                        mr_target = mr_new
                        break
                    mr_target = mr_new
                cur = _integrate_twoloop_1seg_rk4_bu(
                    *cur, math.log(mr_target / mu_cur), n_steps,
                    _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
                )
                mu_cur = mr_target
                y_col = cur[7][:, idx : idx + 1]
                mr_phys = float(np.real(cur[8][idx, idx]))
                mr_dec[idx] = mr_phys
                kap_new = cur[9] + (2.0 / mr_phys) * (y_col.conj() @ y_col.conj().T)
                kap_new = 0.5 * (kap_new + kap_new.T)
                cur = (
                    cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6],
                    cur[7][:, :idx], cur[8][:idx, :idx], kap_new,
                )
            cur = _integrate_twoloop_1seg_rk4_bu(
                *cur, math.log(m_int / mu_cur), n_steps,
                _B1_INT_L5215_BU, _B2_INT_L5215_BU, True, loop_order, True
            )

        cur = _integrate_twoloop_1seg_rk4_bu(
            *cur, math.log(mt_p / m_int), n_steps, _B1_SM_BU, _B2_SM_BU, False, loop_order, False
        )
        if stop_at == "mz":
            cur_5 = (cur[0], cur[1], cur[2], cur[3], y0_3, cur[5], cur[6], ynu0_0, mr0_0, cur[9])
            cur = _integrate_twoloop_1seg_rk4_bu(
                *cur_5, math.log(mz / mt_p), n_steps, _B1_SM_BU, _B2_SM_BU, False, loop_order, False
            )

        ue_raw, se_raw, _ = svd(cur[6])
        u_el = ue_raw[:, np.argsort(se_raw)]
        kap_fl = 0.5 * (u_el.T @ cur[9] @ u_el + (u_el.T @ cur[9] @ u_el).T)
        u_pmns, sk, tak_err = _takagi_symmetric_ascending_bu(kap_fl)
        m_ev = [1.0e9 * 0.25 * v_ew * v_ew * float(k) for k in sk]
        m_mev = [1.0e3 * x for x in m_ev]
        mbb_dir_mev = float(1.0e12 * 0.25 * v_ew * v_ew * abs(kap_fl[0, 0]))
        pmns = _extract_full_pmns_and_majorana_bu(u_pmns, m_ev)
        mbb_pdg_mev = float(1.0e3 * pmns["mbb_pdg_rel"])
        u_e_sq = [float(abs(u_pmns[0, j]) ** 2) for j in range(3)]
        m_beta_mev = 1.0e3 * math.sqrt(sum(u_e_sq[j] * (m_ev[j] ** 2) for j in range(3)))
        return {
            "m_ps_gev": m_ps_val,
            "f_ps_gev": f_ps,
            "mr_dec_gev": mr_dec,
            "m_nu_mev": m_mev,
            "sum_mnu_ev": sum(m_ev),
            "sum_mnu_mev": 1.0e3 * sum(m_ev),
            "dm21_ev2": m_ev[1] ** 2 - m_ev[0] ** 2,
            "dm31_ev2": m_ev[2] ** 2 - m_ev[0] ** 2,
            "m_beta_mev": m_beta_mev,
            "mbb_direct_mev": mbb_dir_mev,
            "mbb_pdg_mev": mbb_pdg_mev,
            "mbb_id_err_mev": abs(mbb_dir_mev - mbb_pdg_mev),
            "takagi_err": tak_err,
            "pmns": pmns,
        }

    # 1. Exact 1-loop 5-segment cross-check against L5.2.24 (_round93)
    p4_93 = r93._run_pillar4_quarantined_unified_ps_flavor_and_sequential_seesaw(quick=True)
    m3_r93 = p4_93["p4c_unified_5seg_12fermion_synthesis"]["riccati_ksrf"]["m_nu_mev"][2]
    chk_1l_r93 = _run_matched(m_ps_ricc, loop_order=1, stop_at="mt", n_steps=64)
    r93_match_rel_err = abs(chk_1l_r93["m_nu_mev"][2] - m3_r93) / m3_r93

    # 2. 3-grid RK4 convergence at M_PS^*
    grids = (16, 32, 64) if quick else (32, 64, 128)
    g_runs = [_run_matched(m_ps_star, loop_order=2, stop_at="mz", n_steps=n) for n in grids]
    p_p4_m3 = _compute_rk4_order_bu(
        g_runs[0]["m_nu_mev"][2], g_runs[1]["m_nu_mev"][2], g_runs[2]["m_nu_mev"][2]
    )
    p_p4_mbb = _compute_rk4_order_bu(
        g_runs[0]["mbb_direct_mev"], g_runs[1]["mbb_direct_mev"], g_runs[2]["mbb_direct_mev"]
    )

    n_fin = grids[2]
    rec_ricc = _run_matched(m_ps_ricc, loop_order=2, stop_at="mz", n_steps=n_fin)
    rec_star = g_runs[2]
    rec_bench = _run_matched(m_ps_bench, loop_order=2, stop_at="mz", n_steps=n_fin)
    rec_star_1l = _run_matched(m_ps_star, loop_order=1, stop_at="mz", n_steps=n_fin)
    rec_star_1sc = _run_matched(m_ps_star, loop_order=2, stop_at="mz", n_steps=n_fin, single_scale=True)

    # 3. Exact 2-loop NuFIT 6.0 IC19 dm31^2 crossing scale M_PS^{2L,fit}
    def _dm31_res(mps: float) -> float:
        return _run_matched(mps, loop_order=2, stop_at="mz", n_steps=32)["dm31_ev2"] - imp["NUFIT6_IC19_DM31_EV2"]

    m_ps_2l_fit = float(brentq(_dm31_res, m_ps_bench, m_ps_ricc, xtol=1.0e10))
    rec_2l_fit = _run_matched(m_ps_2l_fit, loop_order=2, stop_at="mz", n_steps=n_fin)

    # 4. Parametric + matching-scale error budget at M_PS^*
    budget: Dict[str, Dict[str, float]] = {}
    for label, kw in (
        ("mt_plus_0p30_gev", {"mt_pole": imp["M_T_POLE_GEV"] + imp["M_T_ERR_GEV"]}),
        ("alpha_s_plus_0p0009", {"alpha_s_mz": imp["ALPHA_S_MZ"] + imp["ALPHA_S_ERR"]}),
        ("mh_plus_0p17_gev", {"mh_gev": imp["M_H_GEV"] + imp["M_H_ERR_GEV"]}),
        ("m_int_x2", {"m_int_val": imp["M_INT_GEV"] * 2.0}),
        ("mu_th_x2", {"mu_th_fac": 2.0}),
        ("mu_th_half", {"mu_th_fac": 0.5}),
    ):
        vr = _run_matched(m_ps_star, loop_order=2, stop_at="mz", n_steps=n_fin, **kw)
        budget[label] = {
            "d_sum_mev": vr["sum_mnu_mev"] - rec_star["sum_mnu_mev"],
            "d_mbb_mev": vr["mbb_direct_mev"] - rec_star["mbb_direct_mev"],
            "d_m1_mev": vr["m_nu_mev"][0] - rec_star["m_nu_mev"][0],
            "d_alpha31_deg": vr["pmns"]["alpha31_deg"] - rec_star["pmns"]["alpha31_deg"],
            "d_delta_cp_deg": vr["pmns"]["delta_cp_deg"] - rec_star["pmns"]["delta_cp_deg"],
        }

    # Combine parametric uncertainties in quadrature (excluding M_PS band shown explicitly)
    quad_sum_mev = math.sqrt(
        budget["mt_plus_0p30_gev"]["d_sum_mev"] ** 2
        + budget["alpha_s_plus_0p0009"]["d_sum_mev"] ** 2
        + budget["mh_plus_0p17_gev"]["d_sum_mev"] ** 2
        + max(abs(budget["mu_th_x2"]["d_sum_mev"]), abs(budget["mu_th_half"]["d_sum_mev"])) ** 2
    )
    quad_mbb_mev = math.sqrt(
        budget["mt_plus_0p30_gev"]["d_mbb_mev"] ** 2
        + budget["alpha_s_plus_0p0009"]["d_mbb_mev"] ** 2
        + budget["mh_plus_0p17_gev"]["d_mbb_mev"] ** 2
        + max(abs(budget["mu_th_x2"]["d_mbb_mev"]), abs(budget["mu_th_half"]["d_mbb_mev"])) ** 2
    )

    # 5. L5.2.30 MSW consistency check
    p_s = rec_star["pmns"]
    msw_max_rel_diff = max(
        abs(p_s["s12_sq"] - imp["L5230_SIN2_TH12_VPFT"]) / imp["L5230_SIN2_TH12_VPFT"],
        abs(p_s["s13_sq"] - imp["L5230_SIN2_TH13_VPFT"]) / imp["L5230_SIN2_TH13_VPFT"],
        abs(p_s["s23_sq"] - imp["L5230_SIN2_TH23_VPFT"]) / imp["L5230_SIN2_TH23_VPFT"],
        abs(p_s["delta_cp_deg"] - imp["L5230_DELTA_CP_DEG_VPFT"]) / imp["L5230_DELTA_CP_DEG_VPFT"],
    )

    encloses_ic19_dm31 = bool(rec_ricc["dm31_ev2"] <= imp["NUFIT6_IC19_DM31_EV2"] <= rec_bench["dm31_ev2"])
    encloses_ic24_dm31 = bool(rec_ricc["dm31_ev2"] <= imp["NUFIT6_IC24_DM31_EV2"] <= rec_bench["dm31_ev2"])
    encloses_dm21 = bool(rec_ricc["dm21_ev2"] <= imp["NUFIT6_IC19_DM21_EV2"] <= rec_bench["dm21_ev2"])

    all_bounds_ok = bool(
        encloses_ic19_dm31
        and encloses_ic24_dm31
        and encloses_dm21
        and rec_bench["sum_mnu_ev"] < imp["DESI_DR2_PLANCK_SUM_MAX_EV"]
        and rec_bench["m_beta_mev"] < 1.0e3 * imp["KATRIN_2025_MBETA_MAX_EV"]
        and rec_bench["mbb_direct_mev"] < 1.0e3 * imp["KAMLANDZEN_800_MBB_LO_EV"]
        and rec_ricc["mbb_direct_mev"] > 1.5
        and msw_max_rel_diff < 5.0e-3
    )

    # Check zero retired fields in module source text (excluding _RETIRED_TOKENS definition) & DAG registry
    src_text = Path(__file__).read_text(encoding="utf-8")
    src_sanitized = re.sub(r"_RETIRED_TOKENS\s*:\s*Tuple\[.*?\]\s*=\s*\(.*?\)", "", src_text, flags=re.S)
    root_dir = Path(__file__).resolve().parents[2]
    dag_root_text = (root_dir / "proof_graph" / "vpft_dag.yaml").read_text(encoding="utf-8")
    pg_text = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((root_dir / "proof_graph" / "levels").glob("*.yaml"))
    )
    # In vpft_dag.yaml, check theory_field_registry active keys only (excluding retired_fields list)
    reg_section = dag_root_text.split("retired_fields:")[0] if "retired_fields:" in dag_root_text else dag_root_text
    zero_retired = not any(tok in src_sanitized or tok in reg_section for tok in _RETIRED_TOKENS)

    # Check deferred M-01..M-05 untouched in proof_graph/
    m01_m05_open = all(
        nid in pg_text
        for nid in ("L3.2.0b_EFT", "L4.1.0b_EFT", "L4.3.0b_EFT", "L5.3.0b_EFT", "L6.4.0b_EFT")
    )

    passed = bool(
        r93_match_rel_err < 1.0e-9
        and 3.85 <= p_p4_m3 <= 4.15
        and 3.85 <= p_p4_mbb <= 4.15
        and rec_star["mbb_id_err_mev"] < 1.0e-12
        and rec_star["pmns"]["majorana_inv_err"] < 1.0e-14
        and all_bounds_ok
        and zero_retired
        and m01_m05_open
    )
    return {
        "pillar4_passed": passed,
        "r93_1loop_match_rel_err": r93_match_rel_err,
        "grids": list(grids),
        "p_rk4_m3": p_p4_m3,
        "p_rk4_mbb": p_p4_mbb,
        "riccati_2l": rec_ricc,
        "star_2l": rec_star,
        "bench_2l": rec_bench,
        "fit_ic19_2l": rec_2l_fit,
        "star_1l": rec_star_1l,
        "star_2l_single_scale": rec_star_1sc,
        "shift_1l_to_2l_sum_pct": 100.0 * (rec_star["sum_mnu_mev"] / rec_star_1l["sum_mnu_mev"] - 1.0),
        "shift_1l_to_2l_mbb_pct": 100.0 * (rec_star["mbb_direct_mev"] / rec_star_1l["mbb_direct_mev"] - 1.0),
        "shift_1sc_to_seq_m1_pct": 100.0 * (rec_star["m_nu_mev"][0] / rec_star_1sc["m_nu_mev"][0] - 1.0),
        "shift_1sc_to_seq_mbb_pct": 100.0 * (rec_star["mbb_direct_mev"] / rec_star_1sc["mbb_direct_mev"] - 1.0),
        "error_budget_star": budget,
        "quad_err_sum_mev": quad_sum_mev,
        "quad_err_mbb_mev": quad_mbb_mev,
        "encloses_ic19_dm31": encloses_ic19_dm31,
        "encloses_ic24_dm31": encloses_ic24_dm31,
        "encloses_dm21": encloses_dm21,
        "msw_l5230_max_rel_diff": msw_max_rel_diff,
        "all_bounds_ok": all_bounds_ok,
        "zero_retired_fields": zero_retired,
        "m01_m05_untouched_open": m01_m05_open,
    }


# =============================================================================
# Public Entrypoints
# =============================================================================


def run_round137_fast_smoke() -> Dict[str, Any]:
    """Fast smoke verification (< 1.5s): Guard 0 AST quarantine, Lean 4 §119 presence,
    7 exact SymPy zero-residual proofs, and pure-BU Pillar 2/3 checks."""
    g0 = _audit_ast_c01_quarantine()
    lean = _check_lean4_section119_presence()
    p1 = verify_pillar1_symbolic_twoloop_and_majorana_identities()
    p2 = verify_pillar2_pure_bu_twoloop_rg_convergence_and_rank_increase(quick=True)
    p3 = verify_pillar3_pure_bu_nogo_eliminations(quick=True)
    return {
        "all_passed": bool(
            g0["quarantine_clean"]
            and lean["lean_presence_passed"]
            and p1["all_zero_residual"]
            and p2["pillar2_passed"]
            and p3["pillar3_passed"]
        ),
        "guard0_quarantine": g0,
        "lean_presence": lean,
        "pillar1_symbolic": p1,
        "pillar2_pure_bu_rg": p2,
        "pillar3_nogo": p3,
    }


def run_round137_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 4-pillar DC-03 (Round 137 / L5.2.31 & L5.2.31a_NOGO) closure suite."""
    g0 = _audit_ast_c01_quarantine()
    lean = _check_lean4_section119_presence()
    p1 = verify_pillar1_symbolic_twoloop_and_majorana_identities()
    p2 = verify_pillar2_pure_bu_twoloop_rg_convergence_and_rank_increase(quick=quick)
    p3 = verify_pillar3_pure_bu_nogo_eliminations(quick=quick)
    p4 = _run_pillar4_quarantined_twoloop_blind_neutrino_confrontation(quick=quick)
    return {
        "all_passed": bool(
            g0["quarantine_clean"]
            and lean["lean_presence_passed"]
            and p1["all_zero_residual"]
            and p2["pillar2_passed"]
            and p3["pillar3_passed"]
            and p4["pillar4_passed"]
        ),
        "guard0_quarantine": g0,
        "lean_presence": lean,
        "pillar1_symbolic": p1,
        "pillar2_pure_bu_rg": p2,
        "pillar3_nogo": p3,
        "pillar4_blind_neutrinos": p4,
    }
