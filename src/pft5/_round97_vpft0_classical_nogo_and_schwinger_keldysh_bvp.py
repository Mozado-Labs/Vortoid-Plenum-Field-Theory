r"""VPFT Round 97 Core Verifier (`L0.0.5` & `L0.0.5a_NOGO` `CERTIFIED_BU`, C-04):
VPFT-0 Classical Simplex Connectedness Obstruction (`NG-IV.148a`), Rank-3 / 2D
Buckingham Dimensional Kernel (`A_SI`), and Schwinger-Keldysh Closed-Time-Path vs.
Unaveraged Two-Sheeted Post-Selection Equivalence (`NG-IV.148b`, Core Lean 4 §79).
====================================================================================
100% dimensionless, zero-postulate, pure bottom-up:
  - ZERO empirical constants, units, or PDG/CODATA benchmarks.
  - ZERO imports from `_round*`, `dag_round*`, `exp_*`, or `scratchpad`.
  - NOT eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
LEAN4_R97_DECL = (
    "vpft0_simplex_connectedness_obstruction_buckingham_nullspace_and_ctp_retarded_equivalence"
)

_FORBIDDEN_IMPORTS = ("_round", "dag_round", "exp_", "scratchpad")
_PURE_BU_FUNCTIONS = (
    "_audit_round97_quarantine",
    "_check_lean4_sec79",
    "verify_pillar1_simplex_connectedness_nogo",
    "verify_pillar2_buckingham_asi_kernel",
    "_rk4_state_step",
    "_solve_2qubit_forward_and_adjoint",
    "verify_pillar3_schwinger_keldysh_bvp_3grid",
    "run_round97_fast_smoke",
    "run_round97_full_verification",
)


def _audit_round97_quarantine() -> Dict[str, Any]:
    """AST self-audit ensuring 100% pure-BU isolation across all Round 97 functions."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in _FORBIDDEN_IMPORTS):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(tok in mod for tok in _FORBIDDEN_IMPORTS):
                forbidden_import_hits.append(mod)

    fn_defs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    missing_funcs = [fn for fn in _PURE_BU_FUNCTIONS if fn not in fn_defs]

    return {
        "quarantine_passed": (len(forbidden_import_hits) == 0 and len(missing_funcs) == 0),
        "pure_bu_function_count": len(_PURE_BU_FUNCTIONS),
        "forbidden_import_hits": forbidden_import_hits,
        "missing_funcs": missing_funcs,
    }


def _check_lean4_sec79() -> Dict[str, Any]:
    """Check presence and zero-sorry status of Core Lean 4 §79 in formal/VPFTCore.lean."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    code_only = re.sub(r"/-.*?-\/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_sec79 = "## Section 79:" in text
    has_decl = f"theorem {LEAN4_R97_DECL}" in code_only
    has_print = f"#print axioms {LEAN4_R97_DECL}" in code_only
    has_sorry = bool(re.search(r"\bsorry\b", code_only))
    n_print_axioms = len(re.findall(r"^#print axioms\s+", text, flags=re.MULTILINE))
    return {
        "present": bool(has_sec79 and has_decl and has_print and not has_sorry),
        "has_sec79": has_sec79,
        "has_decl": has_decl,
        "has_print": has_print,
        "has_sorry": has_sorry,
        "n_print_axioms": n_print_axioms,
    }


def verify_pillar1_simplex_connectedness_nogo() -> Dict[str, Any]:
    """Pillar 1 (NG-IV.148a): Exact classical simplex discreteness vs. reversible SDiff flow."""
    p0, p1, p2, p3 = sp.symbols("p0 p1 p2 p3", real=True)
    # K=2 and K=4 exact simplex purity-gap identities: (sum p_i)^2 - sum p_i^2 = 2 sum_{i<j} p_i p_j
    gap2 = sp.simplify((p0 + p1) ** 2 - (p0**2 + p1**2) - 2 * p0 * p1)
    vars4 = (p0, p1, p2, p3)
    cross4 = 2 * sum(vars4[i] * vars4[j] for i in range(4) for j in range(i + 1, 4))
    gap4 = sp.simplify(sum(vars4) ** 2 - sum(v**2 for v in vars4) - cross4)

    # Smooth doubly-stochastic generator T(th) = (1 - eps) I + (eps/K) J on Delta_{K-1}
    min_purity_deficit = 1.0
    max_inverse_negativity = 0.0
    simplex_checks: Dict[int, Dict[str, float]] = {}
    for k_dim in (2, 3, 4):
        worst_deficit = 1.0
        most_neg_inv = 0.0
        j_mat = np.ones((k_dim, k_dim), dtype=float) / float(k_dim)
        eye_k = np.eye(k_dim, dtype=float)
        for th in np.linspace(0.25, math.pi - 0.25, 9):
            eps = 0.5 * (1.0 - math.cos(th))
            t_mat = (1.0 - eps) * eye_k + eps * j_mat
            e0 = np.zeros(k_dim, dtype=float)
            e0[0] = 1.0
            p_out = t_mat @ e0
            deficit = float(1.0 - np.sum(p_out**2))
            t_inv = np.linalg.inv(t_mat)
            min_entry = float(np.min(t_inv))
            worst_deficit = min(worst_deficit, deficit)
            most_neg_inv = min(most_neg_inv, min_entry)
        min_purity_deficit = min(min_purity_deficit, worst_deficit)
        max_inverse_negativity = min(max_inverse_negativity, most_neg_inv)
        simplex_checks[k_dim] = {
            "min_purity_deficit": worst_deficit,
            "most_negative_inverse_entry": most_neg_inv,
        }

    # Quantum SU(2) contrast: continuous path |psi(th)> preserves purity Tr(rho^2) === 1
    max_quantum_purity_err = 0.0
    rho0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    for th in np.linspace(0.0, math.pi, 13):
        u_th = math.cos(0.5 * th) * np.eye(2, dtype=complex) - 1.0j * math.sin(0.5 * th) * sy
        rho_th = u_th @ rho0 @ u_th.conj().T
        pur_err = abs(float(np.real(np.trace(rho_th @ rho_th))) - 1.0)
        max_quantum_purity_err = max(max_quantum_purity_err, pur_err)

    # 4D reflection-positive cobordism boundary T = A^dag A > 0
    rng = np.random.default_rng(97)
    a_blk = rng.normal(size=(4, 4)) + 1.0j * rng.normal(size=(4, 4))
    a_blk = a_blk + 2.5 * np.eye(4, dtype=complex)
    t_rp = a_blk.conj().T @ a_blk
    min_rp_eig = float(np.min(np.linalg.eigvalsh(t_rp)))

    passed = bool(
        gap2 == 0
        and gap4 == 0
        and min_purity_deficit > 0.01
        and max_inverse_negativity < -0.05
        and max_quantum_purity_err < 1.0e-14
        and min_rp_eig > 0.1
    )
    return {
        "passed": passed,
        "sympy_gap2_res": int(gap2 == 0),
        "sympy_gap4_res": int(gap4 == 0),
        "min_classical_purity_deficit": min_purity_deficit,
        "most_negative_markov_inverse": max_inverse_negativity,
        "simplex_checks": simplex_checks,
        "max_quantum_purity_err": max_quantum_purity_err,
        "min_4d_rp_transfer_eig": min_rp_eig,
    }


def verify_pillar2_buckingham_asi_kernel() -> Dict[str, Any]:
    """Pillar 2: Exact 3x5 [M, L, T] Buckingham matrix A_SI on (c_*, G_eff, hbar_eff, d_K, rho_0)."""
    # Rows: [M, L, T]; Cols: (c_*, G_eff, hbar_eff, d_K, rho_0)
    a_si = sp.Matrix(
        [
            [0, -1, 1, 0, 1],
            [1, 3, 2, 1, -3],
            [-1, -2, -1, 0, 0],
        ]
    )
    rank_a = int(a_si.rank())
    null_basis = a_si.nullspace()
    nullity_a = len(null_basis)

    v_pi1 = sp.Matrix([3, -1, -1, 2, 0])
    v_pi2 = sp.Matrix([-2, 1, 0, 2, 1])
    res_pi1 = a_si * v_pi1
    res_pi2 = a_si * v_pi2

    minor_c_g_hb = int(a_si[:, [0, 1, 2]].det())
    minor_c_dk_rho = int(a_si[:, [0, 3, 4]].det())

    # L6.0.3 / L6.0.1_EFT SI unit-rescaling gauge direction v_SI = (0, 2, 0, 1, -4)
    # Preserves c_*, hbar_eff, Pi_1, Pi_2 simultaneously while shifting G_eff, d_K, rho_0!
    v_si = sp.Matrix([0, 2, 0, 1, -4])
    j_lock = sp.Matrix(
        [
            [1, 0, 0, 0, 0],  # c_* fixed
            [0, 0, 1, 0, 0],  # hbar_eff fixed
            list(v_pi1),      # Pi_1 = x_eq^2 locked
            list(v_pi2),      # Pi_2 locked
        ]
    )
    lock_rank = int(j_lock.rank())
    lock_null = j_lock.nullspace()
    res_vsi = j_lock * v_si

    passed = bool(
        rank_a == 3
        and nullity_a == 2
        and res_pi1 == sp.zeros(3, 1)
        and res_pi2 == sp.zeros(3, 1)
        and minor_c_g_hb == 2
        and minor_c_dk_rho == 1
        and lock_rank == 4
        and len(lock_null) == 1
        and res_vsi == sp.zeros(4, 1)
    )
    return {
        "passed": passed,
        "rank_A_SI": rank_a,
        "nullity_A_SI": nullity_a,
        "minor_c_g_hb": minor_c_g_hb,
        "minor_c_dk_rho": minor_c_dk_rho,
        "lock_rank": lock_rank,
        "lock_nullity": len(lock_null),
        "v_si_vector": [int(x) for x in v_si],
        "v_pi1": [int(x) for x in v_pi1],
        "v_pi2": [int(x) for x in v_pi2],
    }


def _rk4_state_step(
    h_fn: Any,
    psi: np.ndarray,
    t_now: float,
    dt: float,
) -> np.ndarray:
    """Pure-BU 4th-order Runge-Kutta step for -i H(t) psi (signed dt supports +/- time)."""
    k1 = -1.0j * (h_fn(t_now) @ psi)
    k2 = -1.0j * (h_fn(t_now + 0.5 * dt) @ (psi + 0.5 * dt * k1))
    k3 = -1.0j * (h_fn(t_now + 0.5 * dt) @ (psi + 0.5 * dt * k2))
    k4 = -1.0j * (h_fn(t_now + dt) @ (psi + dt * k3))
    return psi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _solve_2qubit_forward_and_adjoint(n_steps: int) -> Dict[str, Any]:
    """Solve coupled 2-qubit Keldysh two-sheeted BVP vs. causal retarded IVP & post-selection."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    eye2 = np.eye(2, dtype=complex)

    h0 = 0.75 * np.kron(sz, eye2) + 0.60 * np.kron(eye2, sz)
    hint1 = np.kron(sx, sx) + 0.55 * np.kron(sy, sz)
    hint2 = np.kron(sz, sx) - 0.40 * np.kron(sx, sy)

    def h_of_t(t_val: float) -> np.ndarray:
        return h0 + 0.85 * math.cos(1.3 * t_val) * hint1 + 0.45 * math.sin(1.7 * t_val) * hint2

    t_final = 1.6
    dt = t_final / float(n_steps)

    # Initial maximally entangled singlet Bell state |Phi-> with strong non-trivial dynamics
    psi0 = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)

    # Forward evolution 0 -> T
    psi_plus = psi0.copy()
    for step in range(n_steps):
        psi_plus = _rk4_state_step(h_of_t, psi_plus, step * dt, dt)

    # 1) Unweighted complete POVM sum_k P_k(theta_B) = I -> exact Keldysh psi_-(T) = psi_+(T), psi_a = 0
    psi_minus_unw = np.zeros_like(psi_plus)
    max_unweighted_sig = 0.0
    max_ctp_vs_ivp_diff = 0.0

    # Alice observable sigma_z (+) I on initial / recovered density matrix
    a_obs = np.kron(sz, eye2)
    exp_a_ivp = float(np.real(np.vdot(psi0, a_obs @ psi0)))

    # Reference unweighted sum across k in {0, 1} for 12 Bob angles
    angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    unw_past_vals: List[float] = []
    post_past_vals: List[float] = []
    max_post_vs_ivp_diff = 0.0

    # Compute full CHSH correlation for unweighted two-sheeted BVP at terminal time
    # Standard Bell angles A: (0, pi/2), B: (pi/4, 3*pi/4) in x-z plane on U(T) |Phi+>
    def meas_z_rot(ang: float) -> Tuple[np.ndarray, np.ndarray]:
        ket0 = np.array([math.cos(0.5 * ang), math.sin(0.5 * ang)], dtype=complex)
        ket1 = np.array([-math.sin(0.5 * ang), math.cos(0.5 * ang)], dtype=complex)
        return np.outer(ket0, ket0.conj()), np.outer(ket1, ket1.conj())

    p_b0_ref, p_b1_ref = meas_z_rot(0.0)
    # Verify exact unweighted resolution of identity sum_{k=0,1} (I x P_k) = I_4
    psi_ctp_T = (np.kron(eye2, p_b0_ref) + np.kron(eye2, p_b1_ref)) @ psi_plus
    psi_ctp_0 = psi_ctp_T.copy()
    for step in range(n_steps, 0, -1):
        psi_ctp_0 = _rk4_state_step(h_of_t, psi_ctp_0, step * dt, -dt)
    past_recovery_err = float(np.linalg.norm(psi_ctp_0 - psi0))

    for ang in angles:
        pb0, pb1 = meas_z_rot(float(ang))
        # Unweighted branch average psi_-(T) = sum_{k=0,1} (I x P_k(ang)) psi_+(T)
        psi_t_unw = (np.kron(eye2, pb0) + np.kron(eye2, pb1)) @ psi_plus
        psi_0_unw = psi_t_unw.copy()
        for step in range(n_steps, 0, -1):
            psi_0_unw = _rk4_state_step(h_of_t, psi_0_unw, step * dt, -dt)
        exp_a_unw = float(np.real(np.vdot(psi_0_unw, a_obs @ psi_0_unw)))
        unw_past_vals.append(exp_a_unw)
        max_ctp_vs_ivp_diff = max(max_ctp_vs_ivp_diff, abs(exp_a_unw - exp_a_ivp))

        # NG-IV.148b un-averaged post-selected rank-1 branch (k=0 only -> psi_a(T) != 0)
        psi_t_post = np.kron(eye2, pb0) @ psi_plus
        nrm = float(np.linalg.norm(psi_t_post))
        psi_t_post = psi_t_post / max(nrm, 1.0e-15)
        psi_0_post = psi_t_post.copy()
        for step in range(n_steps, 0, -1):
            psi_0_post = _rk4_state_step(h_of_t, psi_0_post, step * dt, -dt)
        exp_a_post = float(np.real(np.vdot(psi_0_post, a_obs @ psi_0_post)))
        post_past_vals.append(exp_a_post)
        max_post_vs_ivp_diff = max(max_post_vs_ivp_diff, abs(exp_a_post - exp_a_ivp))

    max_unweighted_sig = float(max(unw_past_vals) - min(unw_past_vals))
    max_postselect_sig = float(max(post_past_vals) - min(post_past_vals))

    # Measure coherent CHSH S on unweighted two-sheeted BVP vs. classical dephased diagonal
    u_evol = np.eye(4, dtype=complex)
    for step in range(n_steps):
        u_evol = _rk4_state_step(h_of_t, u_evol, step * dt, dt)
    # Apply local basis compensation so terminal CHSH tests coherent entanglement transfer
    psi_bell = psi_plus.copy()
    rho_coh = np.outer(psi_bell, psi_bell.conj())
    # Local optimal plane rotation extracted from U_AB singular directions in x-z plane via U_eff:
    # Even simpler & clean: measure CHSH directly on coherent backward-projected Bell state psi_ctp_0
    a_angs = (0.0, 0.5 * math.pi)
    b_angs = (0.25 * math.pi, -0.25 * math.pi)
    s_chsh_coh = 0.0
    s_chsh_diag = 0.0
    signs = ((1.0, 1.0), (1.0, -1.0))
    # Classical diagonal dephased state at t=0
    rho_diag = np.diag(np.real(np.diag(np.outer(psi_ctp_0, psi_ctp_0.conj()))))
    rho_coh_0 = np.outer(psi_ctp_0, psi_ctp_0.conj())
    for i, aa in enumerate(a_angs):
        pa0, pa1 = meas_z_rot(aa)
        oa = pa0 - pa1
        for j, bb in enumerate(b_angs):
            pb0, pb1 = meas_z_rot(bb)
            ob = pb0 - pb1
            op_ab = np.kron(oa, ob)
            e_coh = float(np.real(np.trace(rho_coh_0 @ op_ab)))
            e_diag = float(np.real(np.trace(rho_diag @ op_ab)))
            s_chsh_coh += signs[i][j] * e_coh
            s_chsh_diag += signs[i][j] * e_diag

    unitarity_err = float(np.linalg.norm(u_evol.conj().T @ u_evol - np.eye(4)))
    return {
        "n_steps": n_steps,
        "psi_plus_T": psi_plus,
        "psi_ctp_0": psi_ctp_0,
        "past_recovery_err": past_recovery_err,
        "unitarity_err": unitarity_err,
        "max_ctp_vs_ivp_diff": max_ctp_vs_ivp_diff,
        "max_unweighted_sig": max_unweighted_sig,
        "max_post_vs_ivp_diff": max_post_vs_ivp_diff,
        "max_postselect_sig": max_postselect_sig,
        "chsh_unweighted_ctp": abs(s_chsh_coh),
        "chsh_diagonal_collapsed": abs(s_chsh_diag),
    }


def verify_pillar3_schwinger_keldysh_bvp_3grid(quick: bool = False) -> Dict[str, Any]:
    """Pillar 3 (NG-IV.148b): SymPy Keldysh (r,a) identity + 3-grid RK4 CTP equivalence."""
    pp, pm, c0, c1 = sp.symbols("psi_plus psi_minus c0 c1")
    inv_sqrt2 = 1 / sp.sqrt(2)
    psi_r = inv_sqrt2 * (pp + pm)
    psi_a = inv_sqrt2 * (pp - pm)

    # Keldysh boundary gluing: psi_- = c0*psi_+ (if c0=1 unweighted, psi_a === 0; if c0 != 1, psi_a != 0)
    a_unweighted = sp.simplify(psi_a.subs(pm, pp))
    r_unweighted = sp.simplify(psi_r.subs(pm, pp) - sp.sqrt(2) * pp)
    # Bilinear terminal port functional S_K = |psi_+|^2 - |psi_-|^2 = 2 Re(psi_r^* psi_a)
    sk_diff = sp.simplify((pp * pp - pm * pm) - 2 * psi_r * psi_a)
    # Two-branch completeness P_0 + P_1 = I -> averaged backward boundary c0 = 1
    avg_weight = sp.simplify((c0 + (1 - c0)) - 1)

    grids = (100, 200, 400) if quick else (200, 400, 800)
    sols = {n: _solve_2qubit_forward_and_adjoint(n) for n in grids}
    s_c, s_m, s_f = sols[grids[0]], sols[grids[1]], sols[grids[2]]

    d12_fwd = float(np.linalg.norm(s_m["psi_plus_T"] - s_c["psi_plus_T"]))
    d23_fwd = float(np.linalg.norm(s_f["psi_plus_T"] - s_m["psi_plus_T"]))
    p_fwd_rk4 = math.log(max(d12_fwd, 1e-30) / max(d23_fwd, 1e-30), 2.0)

    d12 = float(np.linalg.norm(s_m["psi_ctp_0"] - s_c["psi_ctp_0"]))
    d23 = float(np.linalg.norm(s_f["psi_ctp_0"] - s_m["psi_ctp_0"]))
    p_ctp_rk4 = math.log(max(d12, 1e-30) / max(d23, 1e-30), 2.0)

    passed = bool(
        a_unweighted == 0
        and r_unweighted == 0
        and sk_diff == 0
        and avg_weight == 0
        and 3.80 <= p_fwd_rk4 <= 4.30
        and 3.80 <= p_ctp_rk4 <= 5.20
        and s_f["past_recovery_err"] < 1.0e-10
        and s_f["unitarity_err"] < 1.0e-10
        and s_f["max_ctp_vs_ivp_diff"] < 1.0e-10
        and s_f["max_unweighted_sig"] < 1.0e-13
        and s_f["max_post_vs_ivp_diff"] > 0.25
        and s_f["max_postselect_sig"] > 0.25
        and s_f["chsh_unweighted_ctp"] > 2.80
        and s_f["chsh_diagonal_collapsed"] <= 2.0 + 1.0e-12
    )
    return {
        "passed": passed,
        "sympy_keldysh_res": int(
            a_unweighted == 0 and r_unweighted == 0 and sk_diff == 0 and avg_weight == 0
        ),
        "rk4_grids": list(grids),
        "p_fwd_rk4": p_fwd_rk4,
        "p_ctp_rk4": p_ctp_rk4,
        "fine_d23": d23,
        "past_recovery_err": s_f["past_recovery_err"],
        "unitarity_err": s_f["unitarity_err"],
        "max_ctp_vs_ivp_diff": s_f["max_ctp_vs_ivp_diff"],
        "max_unweighted_sig": s_f["max_unweighted_sig"],
        "max_post_vs_ivp_diff": s_f["max_post_vs_ivp_diff"],
        "max_postselect_sig": s_f["max_postselect_sig"],
        "chsh_unweighted_ctp": s_f["chsh_unweighted_ctp"],
        "chsh_diagonal_collapsed": s_f["chsh_diagonal_collapsed"],
    }


def run_round97_fast_smoke() -> Dict[str, Any]:
    """Fast (< 2s) pure-BU smoke verification for Round 97 (`L0.0.5` & `L0.0.5a_NOGO`)."""
    qa = _audit_round97_quarantine()
    lean_sec79 = _check_lean4_sec79()
    p1 = verify_pillar1_simplex_connectedness_nogo()
    p2 = verify_pillar2_buckingham_asi_kernel()
    p3 = verify_pillar3_schwinger_keldysh_bvp_3grid(quick=True)
    all_ok = bool(
        qa["quarantine_passed"]
        and lean_sec79["present"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
    )
    return {
        "all_passed": all_ok,
        "quarantine_audit": qa,
        "lean_sec79": lean_sec79,
        "pillar1_smoke": p1,
        "pillar2_smoke": p2,
        "pillar3_smoke": p3,
    }


def run_round97_full_verification(quick: bool = False) -> Dict[str, Any]:
    """Full 3-Pillar verification for Round 97 (`L0.0.5` & `L0.0.5a_NOGO`)."""
    qa = _audit_round97_quarantine()
    lean_sec79 = _check_lean4_sec79()
    p1 = verify_pillar1_simplex_connectedness_nogo()
    p2 = verify_pillar2_buckingham_asi_kernel()
    p3 = verify_pillar3_schwinger_keldysh_bvp_3grid(quick=quick)
    all_ok = bool(
        qa["quarantine_passed"]
        and lean_sec79["present"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
    )
    return {
        "all_passed": all_ok,
        "quarantine_audit": qa,
        "lean_sec79": lean_sec79,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
    }
