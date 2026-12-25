r"""VPFT Wave 12 Stage 3A / Round 76 Core Verifier (`L4.4.15` `CERTIFIED_BU` Narrowing `L4.4.0b_EFT`:
Real-Time Dual-Unitary Light-Cone Obstruction (`NG-IV.129a`), Exact Creutz Cosine-Character
Transfer-Matrix Non-Perturbative Finite-$d_K$ $E \leftrightarrow B$ Symmetry vs. Gaussian
Kogut-Susskind Breaking (`NG-IV.129b`), & Choi-Jamiolkowski / OS Modular Continuation Bridge,
Core Lean 4 §58).
==================================================================================================
100% dimensionless, zero-postulate, pure bottom-up (ZERO empirical CODATA/PDG/GeV/SI constants;
NOT eagerly imported in `pft5/__init__.py`; AST-verified zero `exp_*`/`scratchpad` imports).
"""
from __future__ import annotations

import ast
import math
import re
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import sympy as sp
from scipy.linalg import expm
from scipy.special import iv as bessel_i

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
def _resolve_lean4_bin() -> Path:
    which_lean = shutil.which("lean")
    if which_lean:
        return Path(which_lean)
    exe_name = "lean.exe" if os.name == "nt" else "lean"
    elan_bin = Path.home() / ".elan" / "bin" / exe_name
    if elan_bin.is_file():
        return elan_bin
    toolchains = Path.home() / ".elan" / "toolchains"
    if toolchains.is_dir():
        matches = sorted(toolchains.glob(f"*/bin/{exe_name}"))
        if matches:
            return matches[-1]
    return Path.home() / ".elan/toolchains/leanprover--lean4---v4.28.0/bin/lean.exe"

LEAN4_BIN = _resolve_lean4_bin()
LEAN4_R76_DECL = (
    "creutz_z3_character_positivity_spacetime_plaquette_symmetry_and_dual_unitary_lightcone_witness_identities"
)


# =============================================================================
# 0. AST Exploratory-Import Guard & Lean 4 Section 58 Audit
# =============================================================================


def verify_zero_exploratory_imports() -> bool:
    """AST-verify zero imports from exp_* or scratchpad in this pure-BU module."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if "exp_" in low or "scratchpad" in low or low.startswith("exp."):
                    raise AssertionError(f"Forbidden exploratory import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if "exp_" in mod or "scratchpad" in mod or mod.startswith("exp."):
                raise AssertionError(f"Forbidden exploratory import-from: {node.module}")
            for alias in node.names:
                low = alias.name.lower()
                if low.startswith("exp_") or "scratchpad" in low:
                    raise AssertionError(f"Forbidden exploratory symbol import: {alias.name}")
    return True


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def audit_lean4_section58_creutz_eb_and_dual_unitary(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §58 presence, axiom count >= 60, zero sorry, and strictly [propext]."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R76_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R76_DECL}" in no_comments
    zero_sorry = not bool(re.search(r"\b(sorry|admit)\b", no_comments))
    axiom_print_count = len(re.findall(r"^\s*#print axioms\b", no_comments, flags=re.M))

    lean_compiled = False
    lean_propext_only = False
    lean_zero_warnings = False
    if check_lean_compile:
        proc = subprocess.run(
            [str(LEAN4_BIN), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        lean_compiled = proc.returncode == 0
        lean_zero_warnings = ("warning:" not in out.lower()) and ("error:" not in out.lower())
        m = re.search(
            rf"'{re.escape(LEAN4_R76_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})
        elif f"'{LEAN4_R76_DECL}' does not depend on any axioms" in out:
            lean_propext_only = True

    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and axiom_print_count >= 60
        and (
            not check_lean_compile
            or (lean_compiled and lean_propext_only and lean_zero_warnings)
        )
    )
    return {
        "passed": passed,
        "lean_decl_present": decl_present,
        "lean_print_present": print_present,
        "lean_zero_sorry": zero_sorry,
        "lean_axiom_print_count": axiom_print_count,
        "lean_compiled": lean_compiled,
        "lean_propext_only": lean_propext_only,
        "lean_zero_warnings": lean_zero_warnings,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): REAL-TIME DUAL-UNITARY LIGHT-CONE OBSTRUCTION
#    (NG-IV.129a) VS. CHOI-JAMIOLKOWSKI / OS MODULAR CONTINUATION BRIDGE
# =============================================================================


def _sympy_cartan_dual_unitary_and_z3_character_checks() -> Dict[str, Any]:
    """Exact SymPy symbolic verification (0 residual) of:
      (a) Cartan 2-qubit gate U = exp(-i (J_x XX + J_y YY + J_z ZZ)):
          dual-reshuffled U_tilde^dag U_tilde === I_4 identically at J_x = J_y = pi/4 for all J_z,
          while generic J_x = J_y = J != pi/4 gives non-unitary defect ||U_tilde^dag U_tilde - I||_F^2 > 0;
      (b) Z_3 Creutz cosine-link kernel K(0) = e^beta, K(+-1) = e^{-beta/2}:
          exact discrete Fourier characters lam_0 = e^beta + 2 e^{-beta/2} and lam_{+-1} = e^beta - e^{-beta/2}
          satisfy K(d) = (1/3) (lam_0 + 2 lam_1 cos(2 pi d / 3)) identically (0 residual)."""
    jz, j = sp.symbols("jz j", real=True)
    # In the Bell-diagonal / computational basis, exp(-i(Jx XX + Jy YY + Jz ZZ)) is block-diagonal:
    # {00, 11}: e^{-i Jz} [[cos(Jx-Jy), -i sin(Jx-Jy)], [-i sin(Jx-Jy), cos(Jx-Jy)]]
    # {01, 10}: e^{+i Jz} [[cos(Jx+Jy), -i sin(Jx+Jy)], [-i sin(Jx+Jy), cos(Jx+Jy)]]
    def _cartan_sym(jx_v, jy_v, jz_v):
        cm = sp.cos(jx_v - jy_v)
        sm = sp.sin(jx_v - jy_v)
        cp = sp.cos(jx_v + jy_v)
        sp_ = sp.sin(jx_v + jy_v)
        em = sp.exp(-sp.I * jz_v)
        ep = sp.exp(sp.I * jz_v)
        return sp.Matrix(
            [
                [em * cm, 0, 0, -sp.I * em * sm],
                [0, ep * cp, -sp.I * ep * sp_, 0],
                [0, -sp.I * ep * sp_, ep * cp, 0],
                [-sp.I * em * sm, 0, 0, em * cm],
            ]
        )

    def _reshuffle_sym(u4: sp.Matrix) -> sp.Matrix:
        ut = sp.zeros(4, 4)
        for i0 in range(2):
            for i1 in range(2):
                for j0 in range(2):
                    for j1 in range(2):
                        ut[2 * i0 + j0, 2 * i1 + j1] = u4[2 * i0 + i1, 2 * j0 + j1]
        return ut

    ut_du = _reshuffle_sym(_cartan_sym(sp.pi / 4, sp.pi / 4, jz))
    du_id_res = sp.simplify(ut_du.H * ut_du - sp.eye(4))
    sympy_du_exact = du_id_res == sp.zeros(4, 4)

    ut_gen = _reshuffle_sym(_cartan_sym(j, j, jz))
    gen_diff = sp.simplify(ut_gen.H * ut_gen - sp.eye(4))
    # Exact Frobenius norm squared of (U_tilde^dag U_tilde - I) at J_x = J_y = J:
    # Simplifies to 4 * cos^2(2*J) * (...) -> evaluate trace directly!
    frob_sq_gen = sp.simplify(sp.trigsimp((gen_diff.H * gen_diff).trace()))
    # Check at J = pi/4 -> 0 (for all J_z!), and at J = J_z = 0 (identity gate) -> 12
    frob_at_pi4 = sp.simplify(frob_sq_gen.subs(j, sp.pi / 4))
    frob_at_zero = sp.simplify(frob_sq_gen.subs({j: 0, jz: 0}))

    # (b) Z_3 Creutz link kernel character identity
    beta = sp.symbols("beta", positive=True, real=True)
    k0 = sp.exp(beta)
    k1 = sp.exp(-beta / 2)
    lam0 = k0 + 2 * k1
    lam1 = k0 - k1
    res_k0 = sp.simplify((lam0 + 2 * lam1) / 3 - k0)
    res_k1 = sp.simplify((lam0 - lam1) / 3 - k1)
    sympy_z3_char_exact = (res_k0 == 0) and (res_k1 == 0)

    return {
        "sympy_du_exact": bool(sympy_du_exact),
        "sympy_frob_at_pi4_zero": bool(frob_at_pi4 == 0),
        "sympy_frob_at_zero_val": int(frob_at_zero),
        "sympy_z3_char_exact": bool(sympy_z3_char_exact),
    }


def _su2_from_angles(rng: np.random.Generator) -> np.ndarray:
    a, b, c = rng.uniform(0.0, 2.0 * math.pi, size=3)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return expm(-0.5j * (a * sz + b * sy + c * sx))


def _cartan_gate(jx: float, jy: float, jz: float, rng: np.random.Generator) -> np.ndarray:
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    h_int = jx * np.kron(sx, sx) + jy * np.kron(sy, sy) + jz * np.kron(sz, sz)
    u_ent = expm(-1j * h_int)
    u_l = np.kron(_su2_from_angles(rng), _su2_from_angles(rng))
    u_r = np.kron(_su2_from_angles(rng), _su2_from_angles(rng))
    return u_l @ u_ent @ u_r


def _dual_reshuffle(u4: np.ndarray) -> np.ndarray:
    """Space-time reshuffling U_tilde_{(i,k),(j,l)} = U_{(i,j),(k,l)} (Bertini-Kos-Prosen 2019)."""
    return u4.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)


def _apply_2q_layer(op_mat: np.ndarray, u4: np.ndarray, n_q: int, parity: int) -> np.ndarray:
    dim = 1 << n_q
    u_full = np.eye(dim, dtype=complex)
    state = u_full.reshape([2] * n_q + [dim])
    pairs = [(i, (i + 1) % n_q) for i in range(parity, n_q, 2)]
    u_t = u4.reshape(2, 2, 2, 2)
    for q1, q2 in pairs:
        axes = [q1, q2] + [k for k in range(n_q) if k not in (q1, q2)] + [n_q]
        inv_axes = np.argsort(axes)
        st_perm = np.transpose(state, axes)
        st_new = np.tensordot(u_t, st_perm, axes=([2, 3], [0, 1]))
        state = np.transpose(st_new, inv_axes)
    u_layer = state.reshape(dim, dim)
    return u_layer @ op_mat @ u_layer.conj().T


def _single_qubit_op(pauli: np.ndarray, site: int, n_q: int) -> np.ndarray:
    ops = [np.eye(2, dtype=complex)] * n_q
    ops[site] = pauli
    res = ops[0]
    for k in range(1, n_q):
        res = np.kron(res, ops[k])
    return res


def _run_choi_jamiolkowski_check(rng: np.random.Generator) -> Dict[int, Dict[str, float]]:
    cj_results: Dict[int, Dict[str, float]] = {}
    for k_dim in (2, 4):
        a_mat = rng.normal(size=(k_dim, k_dim)) + 1j * rng.normal(size=(k_dim, k_dim))
        h_pos = a_mat.conj().T @ a_mat + 0.5 * np.eye(k_dim)
        a_t = 0.4
        u_rt = expm(-1j * a_t * h_pos)
        t_eu = expm(-a_t * h_pos)
        ket_u = u_rt.reshape(-1, 1)
        rho_u = (ket_u @ ket_u.conj().T) / float(k_dim)
        ev_rho = np.linalg.eigvalsh(0.5 * (rho_u + rho_u.conj().T))
        ptr_in = np.trace(rho_u.reshape(k_dim, k_dim, k_dim, k_dim), axis1=0, axis2=2)
        causal_err = float(np.max(np.abs(ptr_in - np.eye(k_dim) / float(k_dim))))
        ev_rho_t = np.linalg.eigvalsh(0.5 * (rho_u.T + rho_u.T.conj().T))
        u_abs = np.abs(np.linalg.eigvals(u_rt))
        t_ev = np.linalg.eigvalsh(t_eu)
        kms_norm_diff = abs(float(np.real(np.trace(t_eu @ t_eu))) - float(k_dim))
        cj_results[k_dim] = {
            "min_ev_rho": float(ev_rho[0]),
            "min_ev_rho_T": float(ev_rho_t[0]),
            "causal_err": causal_err,
            "u_mod_err": float(np.max(np.abs(u_abs - 1.0))),
            "t_min_ev": float(t_ev[0]),
            "t_max_ev": float(t_ev[-1]),
            "kms_norm_diff": kms_norm_diff,
        }
    return cj_results


def _run_pillar1_dual_unitary_and_cj() -> Dict[str, Any]:
    sym = _sympy_cartan_dual_unitary_and_z3_character_checks()
    rng = np.random.default_rng(7601)
    n_q = 8
    dim = 1 << n_q
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = (sx, sy, sz)

    u_du = _cartan_gate(0.25 * math.pi, 0.25 * math.pi, 0.37, rng)
    ut_du = _dual_reshuffle(u_du)
    du_unit_err = float(np.linalg.norm(u_du.conj().T @ u_du - np.eye(4), ord="fro"))
    du_dual_err = float(np.linalg.norm(ut_du.conj().T @ ut_du - np.eye(4), ord="fro"))

    u_sub = _cartan_gate(0.35, 0.35, 0.25, rng)
    ut_sub = _dual_reshuffle(u_sub)
    sub_unit_err = float(np.linalg.norm(u_sub.conj().T @ u_sub - np.eye(4), ord="fro"))
    sub_dual_err = float(np.linalg.norm(ut_sub.conj().T @ ut_sub - np.eye(4), ord="fro"))

    ops_all = [[_single_qubit_op(p, x, n_q) for p in paulis] for x in range(n_q)]

    def _measure(u4: np.ndarray) -> Dict[str, Any]:
        max_interior = 0.0
        max_lightray = 0.0
        auto_by_step = []
        cur = [ops_all[0][a].copy() for a in range(3)]
        for s in (1, 2, 3):
            parity = (s - 1) % 2
            cur = [_apply_2q_layer(m, u4, n_q, parity) for m in cur]
            auto_s = 0.0
            for x in range(n_q):
                c_max = 0.0
                for a in range(3):
                    for b in range(3):
                        val = abs(np.trace(cur[b] @ ops_all[x][a])) / float(dim)
                        if val > c_max:
                            c_max = float(val)
                if x == 0:
                    auto_s = c_max
                if x == (s % n_q):
                    max_lightray = max(max_lightray, c_max)
                else:
                    max_interior = max(max_interior, c_max)
            auto_by_step.append(auto_s)
        return {
            "max_interior": max_interior,
            "max_lightray": max_lightray,
            "auto_by_step": tuple(auto_by_step),
        }

    c_du = _measure(u_du)
    c_sub = _measure(u_sub)
    cj = _run_choi_jamiolkowski_check(rng)

    passed = bool(
        sym["sympy_du_exact"]
        and sym["sympy_frob_at_pi4_zero"]
        and sym["sympy_frob_at_zero_val"] == 12
        and sym["sympy_z3_char_exact"]
        and du_unit_err < 1e-14
        and du_dual_err < 1e-14
        and c_du["max_interior"] < 1e-13
        and max(c_du["auto_by_step"]) < 1e-13
        and c_du["max_lightray"] > 0.50
        and sub_unit_err < 1e-14
        and sub_dual_err > 1.5
        and c_sub["max_interior"] > 0.30
        and min(c_sub["auto_by_step"]) > 0.20
        and all(
            d["min_ev_rho"] > -1e-14
            and d["min_ev_rho_T"] > -1e-14
            and d["causal_err"] < 1e-14
            and d["u_mod_err"] < 1e-14
            and 0.0 < d["t_min_ev"] < d["t_max_ev"] < 1.0
            and d["kms_norm_diff"] > 1.0
            for d in cj.values()
        )
    )
    return {
        "passed": passed,
        "sym": sym,
        "du_unit_err": du_unit_err,
        "du_dual_err": du_dual_err,
        "du_max_interior": c_du["max_interior"],
        "du_max_lightray": c_du["max_lightray"],
        "du_auto_by_step": c_du["auto_by_step"],
        "sub_unit_err": sub_unit_err,
        "sub_dual_err": sub_dual_err,
        "sub_max_interior": c_sub["max_interior"],
        "sub_max_lightray": c_sub["max_lightray"],
        "sub_auto_by_step": c_sub["auto_by_step"],
        "cj": cj,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): EXACT CREUTZ COSINE-CHARACTER TRANSFER-MATRIX
#    NON-PERTURBATIVE E <-> B SYMMETRY VS. GAUSSIAN KS BREAKING (NG-IV.129b)
# =============================================================================


def _build_2x2_z3_gauge_geometry() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic 2x2 spatial torus (4 vertices, 8 links, 3-link spanning tree -> 3^5 = 243
    physical Gauss-invariant Z_3 gauge states, 27 non-constant gauge transforms)."""
    links = []
    for x in range(2):
        for y in range(2):
            u = 2 * x + y
            links.append((u, 2 * ((x + 1) % 2) + y))
    for x in range(2):
        for y in range(2):
            u = 2 * x + y
            links.append((u, 2 * x + ((y + 1) % 2)))
    tree_links = [0, 4, 6]
    free_links = [i for i in range(8) if i not in tree_links]

    plaqs = []
    for x in range(2):
        for y in range(2):
            lx0 = 2 * x + y
            ly1 = 4 + 2 * ((x + 1) % 2) + y
            lx1 = 2 * x + ((y + 1) % 2)
            ly0 = 4 + 2 * x + y
            plaqs.append((lx0, ly1, lx1, ly0))

    n_states = 3**5
    configs = np.zeros((n_states, 8), dtype=np.int8)
    for idx in range(n_states):
        val = idx
        for lid in free_links:
            configs[idx, lid] = val % 3
            val //= 3

    dg_list = []
    for g1 in range(3):
        for g2 in range(3):
            for g3 in range(3):
                g = (0, g1, g2, g3)
                dg_list.append([(g[u] - g[v]) % 3 for (u, v) in links])
    dg_arr = np.array(dg_list, dtype=np.int8)

    cos_lut = np.array([1.0, -0.5, -0.5], dtype=float)
    plaq_cos_sum = np.zeros(n_states, dtype=float)
    for lx0, ly1, lx1, ly0 in plaqs:
        th = (configs[:, lx0] + configs[:, ly1] - configs[:, lx1] - configs[:, ly0]) % 3
        plaq_cos_sum += cos_lut[th]

    return configs, dg_arr, plaq_cos_sum


def _eval_z3_transfer_beta(
    configs: np.ndarray,
    dg_arr: np.ndarray,
    plaq_cos_sum: np.ndarray,
    beta: float,
    compute_unitary: bool = True,
) -> Dict[str, float]:
    """Evaluate exact 243x243 Creutz cosine-character transfer matrix vs. naive Gaussian
    Kogut-Susskind electric kernel at coupling beta on the periodic 2x2x2 torus."""
    n_st = len(configs)
    cos_lut = np.array([1.0, -0.5, -0.5], dtype=float)

    # 1. Exact Creutz cosine-character kernel K_C(d) = exp(beta * cos(2 pi d / 3))
    k_c = np.exp(beta * cos_lut)
    dk_c = cos_lut * k_c

    # 2. Naive Gaussian Kogut-Susskind kernel K_G(d) = (1 + 2 exp(-1/(2 beta)) cos(2 pi d / 3)) / 3
    e1 = math.exp(-0.5 / beta)
    k_g = (1.0 + 2.0 * e1 * cos_lut) / 3.0

    t_ec = np.zeros((n_st, n_st), dtype=float)
    dt_ec = np.zeros((n_st, n_st), dtype=float)
    t_eg = np.zeros((n_st, n_st), dtype=float)
    t_cos_g = np.zeros((n_st, n_st), dtype=float)

    for g_idx in range(len(dg_arr)):
        u_shift = (configs + dg_arr[g_idx][None, :]) % 3
        diff = (configs[:, None, :] - u_shift[None, :, :]) % 3
        cos_sum = np.sum(cos_lut[diff], axis=2)

        kc_vals = k_c[diff]
        prod_kc = np.prod(kc_vals, axis=2)
        t_ec += prod_kc
        dt_ec += prod_kc * np.sum(dk_c[diff] / kc_vals, axis=2)

        kg_vals = k_g[diff]
        prod_kg = np.prod(kg_vals, axis=2)
        t_eg += prod_kg
        t_cos_g += prod_kg * cos_sum

    inv_g = 1.0 / float(len(dg_arr))
    t_ec *= inv_g
    dt_ec *= inv_g
    t_eg *= inv_g
    t_cos_g *= inv_g

    w_half = np.exp(0.5 * beta * plaq_cos_sum)
    t_c = (w_half[:, None] * t_ec) * w_half[None, :]
    dt_c_bt = (w_half[:, None] * dt_ec) * w_half[None, :]
    dt_c_bs = 0.5 * (plaq_cos_sum[:, None] + plaq_cos_sum[None, :]) * t_c

    herm_rel = float(np.max(np.abs(t_c - t_c.T)) / np.max(np.abs(t_c)))
    evals, evecs = np.linalg.eigh(0.5 * (t_c + t_c.T))
    lam_min = float(evals[0])
    unit_err = 0.0
    if compute_unitary:
        h_os = evecs @ np.diag(-np.log(evals)) @ evecs.T
        u_tick = expm(-1j * h_os)
        unit_err = float(np.max(np.abs(u_tick.conj().T @ u_tick - np.eye(n_st))))

    # Periodic L_t = 2 torus: Z = Tr(T^2); 8 spatial plaquettes, 16 temporal plaquettes
    z_c = float(np.sum(t_c * t_c))
    p_sp_c = float(2.0 * np.sum(t_c * dt_c_bs) / z_c) / 8.0
    p_tm_c = float(2.0 * np.sum(t_c * dt_c_bt) / z_c) / 16.0
    eb_diff_c = abs(p_tm_c - p_sp_c)

    # Naive Gaussian KS expectations
    t_g = (w_half[:, None] * t_eg) * w_half[None, :]
    dt_g_bs = 0.5 * (plaq_cos_sum[:, None] + plaq_cos_sum[None, :]) * t_g
    t_cos_op = (w_half[:, None] * t_cos_g) * w_half[None, :]
    z_g = float(np.sum(t_g * t_g))
    p_sp_g = float(2.0 * np.sum(t_g * dt_g_bs) / z_g) / 8.0
    p_tm_g = float(2.0 * np.sum(t_g * t_cos_op) / z_g) / 16.0
    eb_diff_g = abs(p_tm_g - p_sp_g)

    return {
        "herm_rel": herm_rel,
        "lam_min": lam_min,
        "unit_err": unit_err,
        "p_tm_creutz": p_tm_c,
        "p_sp_creutz": p_sp_c,
        "eb_diff_creutz": eb_diff_c,
        "p_tm_ks": p_tm_g,
        "p_sp_ks": p_sp_g,
        "eb_diff_ks": eb_diff_g,
    }


def _run_pillar2_creutz_character_vs_ks(
    betas: Tuple[float, ...] = (0.3, 0.6, 1.0, 1.5),
    compute_unitary: bool = True,
) -> Dict[str, Any]:
    min_bessel = min(
        float(bessel_i(m, b)) for b in (0.5, 1.0, 2.0) for m in range(9)
    )
    configs, dg_arr, plaq_cos_sum = _build_2x2_z3_gauge_geometry()
    by_beta: Dict[float, Dict[str, float]] = {}
    for beta in betas:
        by_beta[beta] = _eval_z3_transfer_beta(
            configs, dg_arr, plaq_cos_sum, beta, compute_unitary=compute_unitary
        )
    max_herm_rel = max(d["herm_rel"] for d in by_beta.values())
    min_lam = min(d["lam_min"] for d in by_beta.values())
    max_unit_err = max(d["unit_err"] for d in by_beta.values())
    max_eb_creutz = max(d["eb_diff_creutz"] for d in by_beta.values())
    min_eb_ks = min(d["eb_diff_ks"] for d in by_beta.values())
    max_eb_ks = max(d["eb_diff_ks"] for d in by_beta.values())

    passed = bool(
        min_bessel > 0.0
        and max_herm_rel < 1e-14
        and min_lam > 1e-5
        and (not compute_unitary or max_unit_err < 1e-12)
        and max_eb_creutz < 1e-13
        and min_eb_ks > 5e-4
        and max_eb_ks > 0.10
    )
    return {
        "passed": passed,
        "min_bessel_u1": min_bessel,
        "max_herm_rel": max_herm_rel,
        "min_lam": min_lam,
        "max_unit_err": max_unit_err,
        "max_eb_creutz": max_eb_creutz,
        "min_eb_ks": min_eb_ks,
        "max_eb_ks": max_eb_ks,
        "by_beta": by_beta,
    }


# =============================================================================
# 3. FAST SMOKE & FULL CORE RUNNERS
# =============================================================================


def run_round76_fast_smoke() -> Dict[str, Any]:
    """Fast (< 2s) algebraic, Lean 4 §58 static, Choi-Jamiolkowski, Bessel, & single-beta
    Creutz vs. Gaussian-KS E <-> B smoke test."""
    zexp = verify_zero_exploratory_imports()
    lean = audit_lean4_section58_creutz_eb_and_dual_unitary(check_lean_compile=False)
    sym = _sympy_cartan_dual_unitary_and_z3_character_checks()
    rng = np.random.default_rng(7602)
    cj = _run_choi_jamiolkowski_check(rng)
    p2_fast = _run_pillar2_creutz_character_vs_ks(betas=(0.6,), compute_unitary=False)

    passed = bool(
        zexp
        and lean["passed"]
        and sym["sympy_du_exact"]
        and sym["sympy_frob_at_pi4_zero"]
        and sym["sympy_frob_at_zero_val"] == 12
        and sym["sympy_z3_char_exact"]
        and all(
            d["min_ev_rho"] > -1e-14
            and d["min_ev_rho_T"] > -1e-14
            and d["causal_err"] < 1e-14
            and d["u_mod_err"] < 1e-14
            and 0.0 < d["t_min_ev"] < d["t_max_ev"] < 1.0
            and d["kms_norm_diff"] > 1.0
            for d in cj.values()
        )
        and p2_fast["passed"]
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zexp,
        "lean": lean,
        "sym": sym,
        "cj": cj,
        "p2_fast": p2_fast,
    }


def run_round76_full_core(check_lean_compile: bool = True) -> Dict[str, Any]:
    """Full pure-BU verification of L4.4.15 (NG-IV.129a/b, Lean 4 §58)."""
    zexp = verify_zero_exploratory_imports()
    lean = audit_lean4_section58_creutz_eb_and_dual_unitary(
        check_lean_compile=check_lean_compile
    )
    p1 = _run_pillar1_dual_unitary_and_cj()
    p2 = _run_pillar2_creutz_character_vs_ks(
        betas=(0.3, 0.6, 1.0, 1.5), compute_unitary=True
    )
    passed = bool(zexp and lean["passed"] and p1["passed"] and p2["passed"])
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zexp,
        "nogo_ids_closed": ("NG-IV.129a", "NG-IV.129b"),
        "lean": lean,
        "p1": p1,
        "p2": p2,
    }
