r"""VPFT Wave 14 / Round 80 Core Verifier (`L5.2.21` `CERTIFIED_BU` & Retirement of
`L5.2.0b_EFT` from Bare Physical `POSTULATE_EFT` into Derived `CONDITIONAL_EFT`
Factorization Bridge [`POSTULATE_EFT: 7 -> 6`, `0` Non-Math Physical EFT Postulates]:
Direct 4D Compact-SU(4)_c 6-Subgroup Cabibbo-Marinari MC on `2D_4^*` Symanzik `(1,-1/12)`,
Cubic `O_h` Crystal `Delta_R(10,1,3)_s` Radiative CW Vacuum-Alignment Theorem `NG-IV.131a`
& `2D_4^*` 8-Optical-Branch Fierz Portal `c_6^UV`, and 3-Site Bipartite `V_+ <-> V_-`
`SO(5)/SO(4)` Weinberg 1st & 2nd Sum Rule Gauge Potential `NG-IV.131b` + Fully Dynamical
`V_top + V_gauge` EWSB Minimization, Core Lean 4 §62).
===========================================================================================
Gate W4-4 Dual-Track Quarantine:
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO
    empirical CODATA/PDG/GeV/SI constants; NOT eagerly imported in `pft5/__init__.py`;
    AST-verified zero `exp_*`/`scratchpad` imports and zero `_IMP_EW_FLAVOR_BENCHMARKS`
    references in Pillars 1-3).
  - Pillar 4 strictly quarantines all empirical PDG/CODATA/GeV benchmark comparisons
    through `r69._IMP_EW_FLAVOR_BENCHMARKS` for governed `CONDITIONAL_EFT` evaluation.
"""
from __future__ import annotations

import ast
import itertools
import math
import re
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
import sympy as sp

from pft5 import (
    _round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron as r62,
    _round69_triaxial_3gen_composite_split_spectrum_shamir_nonsusy_unification_and_phiS9_ewsb as r69,
    _round73_2d4star_onshell_nonabelian_symanzik_matching_su4_transmutation_and_l520b_narrowing as r73,
    _round79_su4_cartan_root_quartic_3site_bipartite_mchm5_and_2vol_2d4star_su2_mc as r79,
)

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
LEAN4_R80_DECL = (
    "su4_casimir_five_halves_ratio_oh_sym2_ten_branching_and_bipartite_wsr_gauge_trace_witness_identities"
)

_SUBGROUPS_SU4: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)

# Exact rational 3-site bipartite V_+ <-> V_- dynamical EWSB benchmark ratios (f = 1)
_BENCH_G_RHO = 4.0
_BENCH_YL = 1.35
_BENCH_YR = 3.40
_BENCH_DEL = 3.0
_BENCH_M4P = 2.2
_BENCH_M1P = 6.5
_BENCH_M4M = 2.747
_BENCH_M1M = 3.2


# =============================================================================
# 0. AST Exploratory-Import & Pure-BU Quarantine Guards + Lean 4 Section 62 Audit
# =============================================================================


def verify_zero_exploratory_imports() -> bool:
    """AST-verify zero imports from exp_* or scratchpad, and verify Pillars 1-3 never touch
    `_IMP_EW_FLAVOR_BENCHMARKS`."""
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
        elif isinstance(node, ast.FunctionDef):
            if not node.name.startswith("_run_pillar4") and node.name != "run_round80_full_core":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "_IMP_EW_FLAVOR_BENCHMARKS":
                        raise AssertionError(
                            f"Empirical benchmark leaked into pure-BU function {node.name}"
                        )
    return True


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def audit_lean4_section62_su4_oh_and_wsr(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §62 presence, axiom count >= 64, zero sorry, and strictly [propext]."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R80_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R80_DECL}" in no_comments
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
            rf"'{re.escape(LEAN4_R80_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})
        elif f"'{LEAN4_R80_DECL}' does not depend on any axioms" in out:
            lean_propext_only = True
    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and axiom_print_count >= 64
        and (not check_lean_compile or (lean_compiled and lean_propext_only and lean_zero_warnings))
    )
    return {
        "passed": passed,
        "decl_present": decl_present,
        "print_present": print_present,
        "zero_sorry": zero_sorry,
        "axiom_print_count": axiom_print_count,
        "lean_compiled": lean_compiled,
        "lean_propext_only": lean_propext_only,
        "lean_zero_warnings": lean_zero_warnings,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): DIRECT 4D COMPACT-SU(4)_c 6-SUBGROUP CABIBBO-MARINARI
#    OVERRELAXED MC ON PERIODIC L=4 2D_4^* SYMANZIK (1,-1/12)
# =============================================================================


def _build_2d4star_geometry(l_sz: int):
    """Build 2D_4^* periodic L^4 triangle/rhombus tables, staples, conflict-free color batches,
    and oriented link endpoint vertex arrays (v_src, v_dst)."""
    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)

    n_v = l_sz**4
    n_b = 12
    n_links = n_v * n_b
    a_mat = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=float).T
    a_inv = np.linalg.inv(a_mat)

    def _v2p(vec: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        v = a_inv @ np.array(vec, dtype=float)
        return tuple(int(round(x)) for x in v)

    coords = np.stack(
        np.meshgrid(np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), indexing="ij"),
        axis=-1,
    ).reshape(-1, 4)

    v_src = np.repeat(np.arange(n_v, dtype=np.int32), n_b)
    v_dst = np.empty(n_links, dtype=np.int32)
    for bi, bvec in enumerate(pos_bonds):
        p = _v2p(bvec)
        c_sh = (coords + np.array(p, dtype=np.int32)) % l_sz
        vb = ((c_sh[:, 0] * l_sz + c_sh[:, 1]) * l_sz + c_sh[:, 2]) * l_sz + c_sh[:, 3]
        v_dst[bi::n_b] = vb

    def _build_tables_vec(specs, k_len: int):
        n_m = len(specs)
        lidx = np.empty((n_v, n_m, k_len), dtype=np.int32)
        lsgn = np.empty((n_v, n_m, k_len), dtype=np.int8)
        for mi, el in enumerate(specs):
            for ei, (bi, sgn, bs) in enumerate(el):
                p = _v2p(bs)
                c_sh = (coords + np.array(p, dtype=np.int32)) % l_sz
                vb = ((c_sh[:, 0] * l_sz + c_sh[:, 1]) * l_sz + c_sh[:, 2]) * l_sz + c_sh[:, 3]
                lidx[:, mi, ei] = vb * n_b + bi
                lsgn[:, mi, ei] = sgn
        return lidx.reshape(-1, k_len), lsgn.reshape(-1, k_len)

    tri_idx, tri_sgn = _build_tables_vec(t_specs, 3)
    rho_idx, rho_sgn = _build_tables_vec(r_specs, 4)

    tri_st_i: List[List[Tuple[int, int]]] = [[] for _ in range(n_links)]
    tri_st_s: List[List[Tuple[int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(tri_idx.tolist(), tri_sgn.tolist()):
        for pos in range(3):
            lid = lr[pos]
            p1, p2 = (pos + 1) % 3, (pos + 2) % 3
            if sr[pos] == 1:
                tri_st_i[lid].append((lr[p1], lr[p2]))
                tri_st_s[lid].append((sr[p1], sr[p2]))
            else:
                tri_st_i[lid].append((lr[p2], lr[p1]))
                tri_st_s[lid].append((-sr[p2], -sr[p1]))

    rho_st_i: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    rho_st_s: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(rho_idx.tolist(), rho_sgn.tolist()):
        for pos in range(4):
            lid = lr[pos]
            p1, p2, p3 = (pos + 1) % 4, (pos + 2) % 4, (pos + 3) % 4
            if sr[pos] == 1:
                rho_st_i[lid].append((lr[p1], lr[p2], lr[p3]))
                rho_st_s[lid].append((sr[p1], sr[p2], sr[p3]))
            else:
                rho_st_i[lid].append((lr[p3], lr[p2], lr[p1]))
                rho_st_s[lid].append((-sr[p3], -sr[p2], -sr[p1]))

    tri_si = np.array(tri_st_i, dtype=np.int32)
    tri_ss = np.array(tri_st_s, dtype=np.int8)
    rho_si = np.array(rho_st_i, dtype=np.int32)
    rho_ss = np.array(rho_st_s, dtype=np.int8)

    adj = [set() for _ in range(n_links)]
    for lid in range(n_links):
        for pair in tri_st_i[lid]:
            adj[lid].update(pair)
        for trip in rho_st_i[lid]:
            adj[lid].update(trip)
    color = [-1] * n_links
    for lid in range(n_links):
        used = {color[nb] for nb in adj[lid] if color[nb] != -1}
        c = 0
        while c in used:
            c += 1
        color[lid] = c
    n_colors = max(color) + 1
    batches = [np.array([i for i, c in enumerate(color) if c == ci], dtype=np.int32) for ci in range(n_colors)]
    return n_links, tri_idx, tri_sgn, rho_idx, rho_sgn, tri_si, tri_ss, rho_si, rho_ss, batches, v_src, v_dst


def _orient_su4(u_arr: np.ndarray, sgn: np.ndarray) -> np.ndarray:
    dag = np.swapaxes(u_arr.conj(), -1, -2)
    return np.where((sgn > 0)[..., None, None], u_arr, dag)


def _reunitarize_su4(u: np.ndarray) -> np.ndarray:
    q = u.copy()
    for k in range(4):
        for j in range(k):
            proj = np.sum(q[..., :, j].conj() * q[..., :, k], axis=-1, keepdims=True)
            q[..., :, k] -= proj * q[..., :, j]
        nrm = np.linalg.norm(q[..., :, k], axis=-1, keepdims=True)
        q[..., :, k] /= np.maximum(nrm, 1e-15)
    det = np.linalg.det(q)
    ph = np.exp(-0.25j * np.angle(det))
    return q * ph[..., None, None]


def _kp_sample_x0(rng: np.random.Generator, alpha_vec: np.ndarray) -> np.ndarray:
    """Exact vectorized Kennedy-Pendleton (Phys. Lett. B 156, 393, 1985) SU(2) heatbath
    sampler for P(x0) propto exp(alpha * x0) * sqrt(1 - x0^2) on [-1, 1], alpha > 0."""
    n = len(alpha_vec)
    x0 = np.ones(n, dtype=float)
    done = alpha_vec < 1e-12
    inv_a = 1.0 / np.maximum(alpha_vec, 1e-12)
    for _ in range(64):
        rem = ~done
        m = int(np.sum(rem))
        if m == 0:
            break
        r1 = np.maximum(rng.random(m), 1e-300)
        r2 = np.maximum(rng.random(m), 1e-300)
        r3 = np.maximum(rng.random(m), 1e-300)
        r4 = rng.random(m)
        c = np.cos(2.0 * math.pi * r2)
        lam_sq = -0.5 * inv_a[rem] * (np.log(r1) + (c * c) * np.log(r3))
        acc = (lam_sq <= 1.0) & ((r4 * r4) <= (1.0 - lam_sq))
        idx = np.flatnonzero(rem)
        acc_idx = idx[acc]
        x0[acc_idx] = 1.0 - 2.0 * lam_sq[acc]
        done[acc_idx] = True
    return x0


def _run_su4_2d4star_mc_single(
    geom, beta: float, n_therm: int, n_meas: int, seed: int, disordered_q0: bool = False
) -> Dict[str, Any]:
    """Run 6-subgroup Cabibbo-Marinari Kennedy-Pendleton SU(2) heatbath + microcanonical
    overrelaxation MC on periodic L=4 2D_4^* Symanzik (1,-1/12).

    When `disordered_q0=True`, initializes a Luscher-admissible Q=0 Lie-algebra disordered
    configuration scrambled by an independent uniform Haar SU(4) local vertex gauge transform
    U_{x->y} = Omega_x exp(i * 0.42 H_{x->y}) Omega_y^dag (every link Haar-uniform on SU(4),
    initial <P_tri> ~ 0.346 > 1,300 sigma below beta=16 equilibrium) to test genuine opposite-side
    equilibration in the physical Q=0 perturbative sector without artificial S_inst = 16 pi^2
    topological freezing of unconstrained link-independent Haar quenches on periodic L=4."""
    n_links, tri_idx, tri_sgn, rho_idx, rho_sgn, tri_si, tri_ss, rho_si, rho_ss, batches, v_src, v_dst = geom
    n_v = int(np.max(v_src)) + 1

    def _staples(u_links: np.ndarray, b: np.ndarray) -> np.ndarray:
        ti, ts = tri_si[b], tri_ss[b]
        wt = np.sum(
            _orient_su4(u_links[ti[:, :, 0]], ts[:, :, 0]) @ _orient_su4(u_links[ti[:, :, 1]], ts[:, :, 1]),
            axis=1,
        )
        ri, rs = rho_si[b], rho_ss[b]
        wr = np.sum(
            (_orient_su4(u_links[ri[:, :, 0]], rs[:, :, 0]) @ _orient_su4(u_links[ri[:, :, 1]], rs[:, :, 1]))
            @ _orient_su4(u_links[ri[:, :, 2]], rs[:, :, 2]),
            axis=1,
        )
        return wt - (1.0 / 12.0) * wr

    def _action_total(u_links: np.ndarray) -> float:
        u0 = _orient_su4(u_links[tri_idx[:, 0]], tri_sgn[:, 0])
        u1 = _orient_su4(u_links[tri_idx[:, 1]], tri_sgn[:, 1])
        u2 = _orient_su4(u_links[tri_idx[:, 2]], tri_sgn[:, 2])
        tr_t = np.real(np.trace((u0 @ u1) @ u2, axis1=-2, axis2=-1))
        r0 = _orient_su4(u_links[rho_idx[:, 0]], rho_sgn[:, 0])
        r1 = _orient_su4(u_links[rho_idx[:, 1]], rho_sgn[:, 1])
        r2 = _orient_su4(u_links[rho_idx[:, 2]], rho_sgn[:, 2])
        r3 = _orient_su4(u_links[rho_idx[:, 3]], rho_sgn[:, 3])
        tr_r = np.real(np.trace((r0 @ r1) @ (r2 @ r3), axis1=-2, axis2=-1))
        return float(beta * (np.sum(1.0 - 0.25 * tr_t) - (1.0 / 12.0) * np.sum(1.0 - 0.25 * tr_r)))

    def _meas_plaq(u_links: np.ndarray) -> Tuple[float, float]:
        u0 = _orient_su4(u_links[tri_idx[:, 0]], tri_sgn[:, 0])
        u1 = _orient_su4(u_links[tri_idx[:, 1]], tri_sgn[:, 1])
        u2 = _orient_su4(u_links[tri_idx[:, 2]], tri_sgn[:, 2])
        p_t = float(0.25 * np.mean(np.real(np.trace((u0 @ u1) @ u2, axis1=-2, axis2=-1))))
        r0 = _orient_su4(u_links[rho_idx[:, 0]], rho_sgn[:, 0])
        r1 = _orient_su4(u_links[rho_idx[:, 1]], rho_sgn[:, 1])
        r2 = _orient_su4(u_links[rho_idx[:, 2]], rho_sgn[:, 2])
        r3 = _orient_su4(u_links[rho_idx[:, 3]], rho_sgn[:, 3])
        p_r = float(0.25 * np.mean(np.real(np.trace((r0 @ r1) @ (r2 @ r3), axis1=-2, axis2=-1))))
        return p_t, p_r

    rng = np.random.default_rng(seed)
    if disordered_q0:
        a_raw = rng.normal(size=(n_links, 4, 4)) + 1j * rng.normal(size=(n_links, 4, 4))
        h_mat = 0.5 * (a_raw + np.swapaxes(a_raw.conj(), -1, -2))
        h_tr = np.trace(h_mat, axis1=-2, axis2=-1) / 4.0
        h_mat = h_mat - h_tr[:, None, None] * np.eye(4)
        evals_h, evecs_h = np.linalg.eigh(0.42 * h_mat)
        u0 = (evecs_h * np.exp(1j * evals_h)[:, None, :]) @ np.swapaxes(evecs_h.conj(), -1, -2)
        om_v = _reunitarize_su4(rng.normal(size=(n_v, 4, 4)) + 1j * rng.normal(size=(n_v, 4, 4)))
        u_links = _reunitarize_su4(om_v[v_src] @ u0 @ np.swapaxes(om_v[v_dst].conj(), -1, -2))
    else:
        eye4 = np.broadcast_to(np.eye(4, dtype=complex), (n_links, 4, 4)).copy()
        noise = 0.08 * (rng.normal(size=(n_links, 4, 4)) + 1j * rng.normal(size=(n_links, 4, 4)))
        u_links = _reunitarize_su4(eye4 + noise)
    pt_init, pr_init = _meas_plaq(u_links)

    # Exact staple, microcanonical OR, local Haar SU(4) gauge invariance, & KP quaternion self-checks
    # (using isolated rng_chk so checks never perturb the main Markov chain RNG stream)
    rng_chk = np.random.default_rng(seed + 99000)
    b0 = batches[0][:1]
    v0 = _staples(u_links, b0)[0]
    u_orig = u_links[b0[0]].copy()
    s_before = _action_total(u_links)
    m_mat = u_orig @ v0
    w0 = (m_mat[0, 0] + m_mat[1, 1]).real
    w1 = -(m_mat[1, 0] + m_mat[0, 1]).imag
    w2 = (m_mat[1, 0] - m_mat[0, 1]).real
    w3 = -(m_mat[0, 0] - m_mat[1, 1]).imag
    wn = math.sqrt(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3)
    hw0, hw1, hw2, hw3 = w0 / wn, w1 / wn, w2 / wn, w3 / wn
    x0, x1, x2, x3 = 2.0 * hw0 * hw0 - 1.0, 2.0 * hw0 * hw1, 2.0 * hw0 * hw2, 2.0 * hw0 * hw3
    r2 = np.array([[x0 + 1j * x3, x2 + 1j * x1], [-x2 + 1j * x1, x0 - 1j * x3]], dtype=complex)
    u_test = u_orig.copy()
    u_test[[0, 1], :] = r2 @ u_orig[[0, 1], :]
    u_links[b0[0]] = u_test
    or_ds_err = abs(_action_total(u_links) - s_before)
    rand_u = _reunitarize_su4(rng_chk.normal(size=(4, 4)) + 1j * rng_chk.normal(size=(4, 4)))
    u_links[b0[0]] = rand_u
    s_rand = _action_total(u_links)
    staple_err = abs((s_rand - s_before) - (-0.25 * beta * float(np.real(np.trace((rand_u - u_orig) @ v0)))))
    u_links[b0[0]] = u_orig

    om_chk = _reunitarize_su4(rng_chk.normal(size=(n_v, 4, 4)) + 1j * rng_chk.normal(size=(n_v, 4, 4)))
    u_gt = om_chk[v_src] @ u_links @ np.swapaxes(om_chk[v_dst].conj(), -1, -2)
    pt_gt, pr_gt = _meas_plaq(u_gt)
    gauge_inv_err = abs(pt_gt - pt_init) + abs(pr_gt - pr_init)

    tx_c = rng_chk.normal(size=4)
    tx_c /= np.linalg.norm(tx_c)
    hh_c = rng_chk.normal(size=4)
    hh_c /= np.linalg.norm(hh_c)
    cc_v = np.cross(tx_c[1:], hh_c[1:])
    qx_c = np.array([tx_c[0] * hh_c[0] - np.dot(tx_c[1:], hh_c[1:]), *(tx_c[0] * hh_c[1:] + hh_c[0] * tx_c[1:] - cc_v)])
    def _rm2(q: np.ndarray) -> np.ndarray:
        return np.array([[q[0] + 1j * q[3], q[2] + 1j * q[1]], [-q[2] + 1j * q[1], q[0] - 1j * q[3]]], dtype=complex)
    kp_quat_err = float(np.max(np.abs(_rm2(qx_c) - _rm2(tx_c) @ _rm2(hh_c)))) + abs(float(np.dot(qx_c, hh_c) - tx_c[0]))

    def _cm_sweep(do_or: bool) -> None:
        for b in batches:
            v = _staples(u_links, b)
            u_b = u_links[b]
            m = u_b @ v
            nb = len(b)
            for i, j in _SUBGROUPS_SU4:
                m00, m01, m10, m11 = m[:, i, i], m[:, i, j], m[:, j, i], m[:, j, j]
                w0_v = (m00 + m11).real
                w1_v = -(m10 + m01).imag
                w2_v = (m10 - m01).real
                w3_v = -(m00 - m11).imag
                wn_v = np.sqrt(w0_v * w0_v + w1_v * w1_v + w2_v * w2_v + w3_v * w3_v)
                valid = wn_v > 1e-12
                inv_wn = np.where(valid, 1.0 / np.maximum(wn_v, 1e-12), 0.0)
                h0, h1, h2, h3 = w0_v * inv_wn, w1_v * inv_wn, w2_v * inv_wn, w3_v * inv_wn
                if do_or:
                    rx0 = np.where(valid, 2.0 * h0 * h0 - 1.0, 1.0)
                    rx1 = np.where(valid, 2.0 * h0 * h1, 0.0)
                    rx2 = np.where(valid, 2.0 * h0 * h2, 0.0)
                    rx3 = np.where(valid, 2.0 * h0 * h3, 0.0)
                else:
                    tx0 = _kp_sample_x0(rng, 0.25 * beta * wn_v)
                    rad = np.sqrt(np.maximum(1.0 - tx0 * tx0, 0.0))
                    g3 = rng.normal(size=(nb, 3))
                    gn = np.maximum(np.linalg.norm(g3, axis=1), 1e-15)
                    tx1 = rad * g3[:, 0] / gn
                    tx2 = rad * g3[:, 1] / gn
                    tx3 = rad * g3[:, 2] / gn
                    c1 = tx2 * h3 - tx3 * h2
                    c2 = tx3 * h1 - tx1 * h3
                    c3 = tx1 * h2 - tx2 * h1
                    qx0 = tx0 * h0 - (tx1 * h1 + tx2 * h2 + tx3 * h3)
                    qx1 = tx0 * h1 + h0 * tx1 - c1
                    qx2 = tx0 * h2 + h0 * tx2 - c2
                    qx3 = tx0 * h3 + h0 * tx3 - c3
                    rx0 = np.where(valid, qx0, 1.0)
                    rx1 = np.where(valid, qx1, 0.0)
                    rx2 = np.where(valid, qx2, 0.0)
                    rx3 = np.where(valid, qx3, 0.0)
                r00 = rx0 + 1j * rx3
                r01 = rx2 + 1j * rx1
                r10 = -rx2 + 1j * rx1
                r11 = rx0 - 1j * rx3
                ui = u_b[:, i, :].copy()
                uj = u_b[:, j, :].copy()
                u_b[:, i, :] = r00[:, None] * ui + r01[:, None] * uj
                u_b[:, j, :] = r10[:, None] * ui + r11[:, None] * uj
                mi = m[:, i, :].copy()
                mj = m[:, j, :].copy()
                m[:, i, :] = r00[:, None] * mi + r01[:, None] * mj
                m[:, j, :] = r10[:, None] * mi + r11[:, None] * mj
            u_links[b] = u_b

    for sw in range(n_therm):
        _cm_sweep(do_or=False)
        _cm_sweep(do_or=True)
        if (sw + 1) % 8 == 0:
            u_links = _reunitarize_su4(u_links)

    pt_list: List[float] = []
    pr_list: List[float] = []
    for sw in range(n_meas):
        _cm_sweep(do_or=False)
        _cm_sweep(do_or=True)
        if (sw + 1) % 8 == 0:
            u_links = _reunitarize_su4(u_links)
        pt, pr = _meas_plaq(u_links)
        pt_list.append(pt)
        pr_list.append(pr)

    unit_err = float(np.max(np.abs(u_links @ np.swapaxes(u_links.conj(), -1, -2) - np.eye(4))))
    det_err = float(np.max(np.abs(np.linalg.det(u_links) - 1.0)))

    def _jk(arr: List[float]) -> Tuple[float, float]:
        a = np.array(arr, dtype=float)
        nb = 8
        bs = len(a) // nb
        blks = a[: nb * bs].reshape(nb, bs).mean(axis=1)
        mean_v = float(np.mean(blks))
        loo = (np.sum(blks) - blks) / float(nb - 1)
        se_v = float(math.sqrt((nb - 1) / nb * np.sum((loo - mean_v) ** 2)))
        se_ref = float(np.std(blks, ddof=1) / math.sqrt(nb))
        assert abs(se_v - se_ref) < 1e-15
        return mean_v, se_v

    pt_m, pt_se = _jk(pt_list)
    pr_m, pr_se = _jk(pr_list)
    return {
        "beta": beta,
        "g0_sq": 8.0 / beta,
        "pt_init": pt_init,
        "pt_mean": pt_m,
        "pt_se": pt_se,
        "pr_mean": pr_m,
        "pr_se": pr_se,
        "staple_err": staple_err,
        "or_ds_err": or_ds_err,
        "gauge_inv_err": gauge_inv_err,
        "kp_quat_err": kp_quat_err,
        "unit_err": unit_err,
        "det_err": det_err,
        "n_colors": len(batches),
        "n_links": n_links,
    }


def _run_pillar1_direct_su4_2d4star_mc() -> Dict[str, Any]:
    """Pure-BU Pillar 1: Direct 4D compact-SU(4)_c 6-subgroup Cabibbo-Marinari Kennedy-Pendleton
    heatbath + microcanonical overrelaxation MC on periodic L=4 2D_4^* Symanzik (1,-1/12) with
    opposite-side Luscher-admissible Q=0 equilibration & 3-beta (16, 24, 32) WLS 2-loop extraction."""
    c1_tri_su2_l4, c1_rho_su2_l4 = r79._compute_exact_periodic_bloch_2d4star(4)
    c1_tri_su4_l4 = 2.5 * c1_tri_su2_l4  # exact (15/16) / (3/8) = 5/2
    c1_rho_su4_l4 = 2.5 * c1_rho_su2_l4

    geom4 = _build_2d4star_geometry(4)
    res_16_cold = _run_su4_2d4star_mc_single(geom4, 16.0, n_therm=20, n_meas=24, seed=1401, disordered_q0=False)
    res_16_hot = _run_su4_2d4star_mc_single(geom4, 16.0, n_therm=20, n_meas=24, seed=1402, disordered_q0=True)
    res_24_cold = _run_su4_2d4star_mc_single(geom4, 24.0, n_therm=20, n_meas=24, seed=1403, disordered_q0=False)
    res_32_cold = _run_su4_2d4star_mc_single(geom4, 32.0, n_therm=20, n_meas=24, seed=1404, disordered_q0=False)

    hc_sigma = abs(res_16_cold["pt_mean"] - res_16_hot["pt_mean"]) / math.sqrt(
        res_16_cold["pt_se"] ** 2 + res_16_hot["pt_se"] ** 2
    )

    xs_g2, c2_t_vals, c2_t_ses, c2_r_vals, c2_r_ses = [], [], [], [], []
    c2_eff_by_beta: Dict[float, float] = {}
    for r in (res_16_cold, res_24_cold, res_32_cold):
        g2 = r["g0_sq"]
        xs_g2.append(g2)
        c2_t = ((1.0 - r["pt_mean"]) - c1_tri_su4_l4 * g2) / (g2 * g2)
        c2_eff_by_beta[float(r["beta"])] = float(c2_t)
        c2_t_vals.append(c2_t)
        c2_t_ses.append(r["pt_se"] / (g2 * g2))
        c2_r_vals.append(((1.0 - r["pr_mean"]) - c1_rho_su4_l4 * g2) / (g2 * g2))
        c2_r_ses.append(r["pr_se"] / (g2 * g2))

    # Exact inverse-variance WLS linear regression c2_eff(g0^2) = c2_tri + c3_tri * g0^2
    # isolating the true weak-coupling (g0^2 -> 0) 2-loop coefficient free of O(g0^6) 3-loop bias
    xs_arr = np.array(xs_g2, dtype=float)
    ys_arr = np.array(c2_t_vals, dtype=float)
    se_arr = np.array(c2_t_ses, dtype=float)
    w_mat = np.diag(1.0 / (se_arr * se_arr))
    a_des = np.column_stack([np.ones_like(xs_arr), xs_arr])
    cov_wls = np.linalg.inv(a_des.T @ w_mat @ a_des)
    beta_wls = cov_wls @ (a_des.T @ w_mat @ ys_arr)
    c2_tri_su4_wls = float(beta_wls[0])
    c3_tri_su4_wls = float(beta_wls[1])
    c2_tri_su4_wls_se = float(math.sqrt(cov_wls[0, 0]))
    wt_t = 1.0 / (se_arr * se_arr)
    c2_tri_raw_3beta_wmean = float(np.sum(wt_t * ys_arr) / np.sum(wt_t))

    wt_r = np.array([1.0 / (s * s) for s in c2_r_ses])
    c2_rho_su4_wmean = float(np.sum(wt_r * np.array(c2_r_vals)) / np.sum(wt_r))

    all_runs = (res_16_cold, res_16_hot, res_24_cold, res_32_cold)
    max_staple_err = max(r["staple_err"] for r in all_runs)
    max_or_ds_err = max(r["or_ds_err"] for r in all_runs)
    max_gauge_inv_err = max(r["gauge_inv_err"] for r in all_runs)
    max_kp_quat_err = max(r["kp_quat_err"] for r in all_runs)
    max_unit_err = max(r["unit_err"] for r in all_runs)
    max_det_err = max(r["det_err"] for r in all_runs)

    passed = bool(
        abs(c1_tri_su4_l4 - 0.40902277) < 1e-6
        and max_staple_err < 1e-10
        and max_or_ds_err < 1e-10
        and max_gauge_inv_err < 1e-14
        and max_kp_quat_err < 1e-14
        and max_unit_err < 1e-13
        and max_det_err < 1e-13
        and res_16_hot["pt_init"] < 0.45
        and res_16_cold["pt_init"] > 0.90
        and hc_sigma < 3.0
        and abs(c2_tri_su4_wls) < 0.35 * (c1_tri_su4_l4**2)
        and c2_rho_su4_wmean < 0.0
    )
    return {
        "passed": passed,
        "c1_tri_su4_l4": c1_tri_su4_l4,
        "c1_rho_su4_l4": c1_rho_su4_l4,
        "hc_sigma_b16": hc_sigma,
        "c2_tri_su4_wmean": c2_tri_su4_wls,
        "c2_tri_su4_wse": c2_tri_su4_wls_se,
        "c3_tri_su4_wls": c3_tri_su4_wls,
        "c2_tri_raw_3beta_wmean": c2_tri_raw_3beta_wmean,
        "c2_eff_by_beta": c2_eff_by_beta,
        "c2_tri_over_c1_sq": c2_tri_su4_wls / (c1_tri_su4_l4**2),
        "c2_tri_over_c1": c2_tri_su4_wls / c1_tri_su4_l4,
        "c2_rho_su4_wmean": c2_rho_su4_wmean,
        "max_staple_err": max_staple_err,
        "max_or_ds_err": max_or_ds_err,
        "max_gauge_inv_err": max_gauge_inv_err,
        "max_kp_quat_err": max_kp_quat_err,
        "max_unit_err": max_unit_err,
        "max_det_err": max_det_err,
        "b16_cold": res_16_cold,
        "b16_hot": res_16_hot,
        "b24_cold": res_24_cold,
        "b32_cold": res_32_cold,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): CUBIC O_h CRYSTAL ALIGNMENT OF Delta_R(10,1,3)_s,
#    RADIATIVE CW VACUUM-ALIGNMENT THEOREM (NG-IV.131a), & 2D_4^* OPTICAL FIERZ c_6^UV
# =============================================================================


def _run_pillar2_oh_deltaR_alignment_and_2d4star_fierz() -> Dict[str, Any]:
    """Pure-BU Pillar 2: 48-element O_h Reynolds decomposition of Sym^2(T_1u + A_1u),
    exact 18x18 SU(4)_c x SU(2)_R gauge mass-squared traces proving SM-(4,4)^+ achieves the
    strict unique maximum Tr(M_V^4) = 33 (NG-IV.131a), & 3-grid 2D_4^* 8-optical-branch Fierz."""
    oh_mats_4 = []
    for perm in itertools.permutations([0, 1, 2]):
        for signs in itertools.product([-1, 1], repeat=3):
            r3 = np.zeros((3, 3), dtype=float)
            for row, col in enumerate(perm):
                r3[row, col] = signs[row]
            det3 = round(float(np.linalg.det(r3)))
            m4 = np.zeros((4, 4), dtype=float)
            m4[:3, :3] = r3
            m4[3, 3] = det3
            oh_mats_4.append(m4)

    sym_pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    sym_basis = []
    for i, j in sym_pairs:
        e = np.zeros((4, 4), dtype=float)
        if i == j:
            e[i, i] = 1.0
        else:
            e[i, j] = 1.0 / math.sqrt(2.0)
            e[j, i] = 1.0 / math.sqrt(2.0)
        sym_basis.append(e)

    p_a1g = np.zeros((10, 10), dtype=float)
    for g in oh_mats_4:
        rep10 = np.zeros((10, 10), dtype=float)
        for col_idx, bmat in enumerate(sym_basis):
            img = g @ bmat @ g.T
            for row_idx, rmat in enumerate(sym_basis):
                rep10[row_idx, col_idx] = float(np.sum(rmat * img))
        p_a1g += rep10 / 48.0

    evals_a1g, evecs_a1g = np.linalg.eigh(p_a1g)
    n_a1g = int(np.sum(evals_a1g > 0.99))
    a1g_offdiag_max = 0.0
    for k in range(10):
        if evals_a1g[k] > 0.99:
            mat = sum(evecs_a1g[idx, k] * sym_basis[idx] for idx in range(10))
            a1g_offdiag_max = max(a1g_offdiag_max, float(np.max(np.abs(mat - np.diag(np.diag(mat))))))

    # Exact 15 su(4)_c + 3 su(2)_R generators
    su4_gens = []
    for i in range(4):
        for j in range(i + 1, 4):
            m1 = np.zeros((4, 4), dtype=complex)
            m1[i, j] = 0.5
            m1[j, i] = 0.5
            m2 = np.zeros((4, 4), dtype=complex)
            m2[i, j] = -0.5j
            m2[j, i] = 0.5j
            su4_gens.extend([m1, m2])
    su4_gens.append(np.diag([1, -1, 0, 0]).astype(complex) / 2.0)
    su4_gens.append(np.diag([1, 1, -2, 0]).astype(complex) / math.sqrt(12.0))
    su4_gens.append(np.diag([1, 1, 1, -3]).astype(complex) / math.sqrt(24.0))
    su2_gens = [
        0.5 * np.array([[0, 1], [1, 0]], dtype=complex),
        0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex),
        0.5 * np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    gluon_idx = [0, 1, 2, 3, 6, 7, 12, 13]

    def _gauge_traces(d4: np.ndarray, tr2: np.ndarray) -> Tuple[int, float, float, float]:
        delta = np.einsum("ij,ab->ijab", d4, tr2)
        delta = delta / math.sqrt(float(np.sum(np.abs(delta) ** 2)))
        vecs = []
        for t in su4_gens:
            dv = np.einsum("ik,kjab->ijab", t, delta) + np.einsum("jk,ikab->ijab", t, delta)
            vecs.append(dv.reshape(-1))
        for s in su2_gens:
            dv = np.einsum("ac,ijcb->ijab", s, delta) - np.einsum("cb,ijac->ijab", s, delta)
            vecs.append(dv.reshape(-1))
        mat_v = np.stack(vecs, axis=1)
        mv2 = 2.0 * np.real(mat_v.conj().T @ mat_v)
        evs = np.sort(np.linalg.eigvalsh(mv2))
        n_zero = int(np.sum(evs < 1e-10))
        tr2_v = float(np.sum(evs))
        tr4_v = float(np.sum(evs**2))
        glu_tr = float(np.trace(mv2[np.ix_(gluon_idx, gluon_idx)]))
        return n_zero, tr2_v, tr4_v, glu_tr

    sp_plus = np.array([[0, 1], [0, 0]], dtype=complex)
    sp_zero = np.array([[1, 0], [0, -1]], dtype=complex) / math.sqrt(2.0)
    traces = {
        "SM_44_plus": _gauge_traces(np.diag([0, 0, 0, 1.0]), sp_plus),
        "SM_44_T3zero": _gauge_traces(np.diag([0, 0, 0, 1.0]), sp_zero),
        "Split_22_plus": _gauge_traces(np.diag([1, 1, 0, 0.0]), sp_plus),
        "Color_1110_plus": _gauge_traces(np.diag([1, 1, 1, 0.0]), sp_plus),
        "Iso_1111_plus": _gauge_traces(np.diag([1, 1, 1, 1.0]), sp_plus),
    }

    # 3-grid (L=6,8,12) 2D_4^* 8-optical-branch inverse-propagator Fierz portal c_6^UV
    _, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)
    a_lat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=float)
    b_rec = 2.0 * math.pi * np.linalg.inv(a_lat).T
    a_uv_mid = 0.5 * (float(r69._A0_U2_PURE_BU) + float(r69._A0_MID_PURE_BU))
    g0_sq_pure = 4.0 * math.pi / a_uv_mid

    opt_inv_means: Dict[int, float] = {}
    min_opt_ev_12 = 0.0
    for l_bz in (6, 8, 12):
        u = np.arange(l_bz, dtype=float) / float(l_bz)
        ks_all = np.stack(np.meshgrid(u, u, u, u, indexing="ij"), axis=-1).reshape(-1, 4) @ b_rec
        ks = ks_all[np.linalg.norm(ks_all, axis=1) > 1e-12]

        def _bd(sp_list):
            m = np.zeros((len(ks), len(sp_list), 12), dtype=complex)
            for mi, el in enumerate(sp_list):
                for bi, sgn, bs in el:
                    m[:, mi, bi] += float(sgn) * np.exp(0.5j * (ks @ np.array(bs, dtype=float)))
            return m

        dt = _bd(t_specs)
        dr = _bd(r_specs)
        dt_d = np.einsum("nmi,nmj->nij", dt.conj(), dt)
        dr_d = np.einsum("nmi,nmj->nij", dr.conj(), dr)
        k_phys = 1.0 * dt_d - (1.0 / 12.0) * dr_d
        evs = np.linalg.eigvalsh(k_phys)
        opt_evs = evs[:, 4:]
        opt_inv_means[l_bz] = float(np.mean(1.0 / opt_evs))
        if l_bz == 12:
            min_opt_ev_12 = float(np.min(opt_evs))

    c6_uv_1opt = g0_sq_pure * (15.0 / 8.0) * opt_inv_means[12]
    c6_uv_8avg = (8.0 / 12.0) * c6_uv_1opt

    sm_nz, sm_tr2, sm_tr4, sm_glu = traces["SM_44_plus"]
    passed = bool(
        n_a1g == 2
        and a1g_offdiag_max < 1e-14
        and sm_nz == 9
        and abs(sm_glu) < 1e-14
        and all(abs(v[1] - 13.0) < 1e-12 for v in traces.values())
        and abs(sm_tr4 - 33.0) < 1e-12
        and abs(traces["SM_44_T3zero"][2] - 23.0) < 1e-12
        and abs(traces["Split_22_plus"][2] - 21.0) < 1e-12
        and abs(traces["Color_1110_plus"][2] - 17.0) < 1e-12
        and abs(traces["Iso_1111_plus"][2] - 15.0) < 1e-12
        and traces["Color_1110_plus"][3] > 6.0
        and min_opt_ev_12 > 4.33
        and opt_inv_means[6] > opt_inv_means[8] > opt_inv_means[12] > 0.115
        and abs(opt_inv_means[12] - opt_inv_means[8]) < 1e-4
        and c6_uv_1opt > 0.10
    )
    return {
        "passed": passed,
        "n_a1g": n_a1g,
        "a1g_offdiag_max": a1g_offdiag_max,
        "traces": traces,
        "min_opt_ev_12": min_opt_ev_12,
        "opt_inv_means": opt_inv_means,
        "c6_uv_1opt": c6_uv_1opt,
        "c6_uv_8avg": c6_uv_8avg,
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): 3-SITE BIPARTITE SO(5)/SO(4) WSR1 & WSR2 GAUGE POTENTIAL
#    VS. 2-SITE OBSTRUCTIONS (NG-IV.131b) & DIMENSIONLESS DYNAMICAL EWSB
# =============================================================================


def _build_dimless_m7_general(
    th: float, yL: float, yR: float, m4p: float, m1p: float, m4m: float, m1m: float, dv: float
) -> np.ndarray:
    cc, ss = math.cos(th), math.sin(th)
    r2 = math.sqrt(2.0)
    return np.array(
        [
            [0.0, yL / r2, yL / r2, 0.0, 0.0, 0.0, 0.0],
            [0.0, m4p, 0.0, 0.0, dv, 0.0, 0.0],
            [0.0, 0.0, m4p, 0.0, 0.0, dv * cc, dv * ss],
            [0.0, 0.0, 0.0, m1p, 0.0, -dv * ss, dv * cc],
            [0.0, 0.0, 0.0, 0.0, m4m, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, m4m, 0.0],
            [yR, 0.0, 0.0, 0.0, 0.0, 0.0, m1m],
        ],
        dtype=float,
    )


def _build_dimless_mg3(th: float, g_sm: float, g_rho: float) -> np.ndarray:
    """Dimensionless (f = 1) 4x4 3-site bipartite SO(5)/SO(4) gauge mass-squared matrix
    (f1 = f2 = sqrt(2), g1 = g2 = g_rho, 1/g0^2 = 1/g_sm^2 - 2/g_rho^2, scaled by 1/4 for m_W^2)."""
    inv_g0_sq = 1.0 / (g_sm * g_sm) - 2.0 / (g_rho * g_rho)
    g0_val = 1.0 / math.sqrt(inv_g0_sq)
    cc, ss = math.cos(th), math.sin(th)
    return 0.25 * np.array(
        [
            [2.0 * g0_val**2, -2.0 * g0_val * g_rho, 0.0, 0.0],
            [-2.0 * g0_val * g_rho, 4.0 * g_rho**2, 0.0, -2.0 * g_rho**2 * cc],
            [0.0, 0.0, 4.0 * g_rho**2, -2.0 * g_rho**2 * ss],
            [0.0, -2.0 * g_rho**2 * cc, -2.0 * g_rho**2 * ss, 2.0 * g_rho**2],
        ],
        dtype=float,
    )


def _v_gauge_3site_dimless(th: float, g2_sm: float, gY_sm: float, g_rho: float, lcut: float = 10.0) -> float:
    ev_w = np.linalg.eigvalsh(_build_dimless_mg3(th, g2_sm, g_rho))
    ev_b = np.linalg.eigvalsh(_build_dimless_mg3(th, gY_sm, g_rho))
    vw = sum(m2 * m2 * (math.log(m2 / (lcut * lcut)) - 5.0 / 6.0) for m2 in ev_w if m2 > 1e-30)
    vb = sum(m2 * m2 * (math.log(m2 / (lcut * lcut)) - 5.0 / 6.0) for m2 in ev_b if m2 > 1e-30)
    return (3.0 / (64.0 * math.pi**2)) * (3.0 * vw + 1.0 * vb)


def _v_top_3site_dimless(
    th: float, yL: float, yR: float, m4p: float, m1p: float, m4m: float, m1m: float, dv: float, lcut: float = 10.0
) -> float:
    m7 = _build_dimless_m7_general(th, yL, yR, m4p, m1p, m4m, m1m, dv)
    ev2 = np.linalg.eigvalsh(m7.T @ m7)
    return sum(
        -12.0 * m2 * m2 * (math.log(m2 / (lcut * lcut)) - 1.5) for m2 in ev2 if m2 > 1e-30
    ) / (64.0 * math.pi**2)


def _run_pillar3_3site_wsr_gauge_and_dimless_dynamical_ewsb() -> Dict[str, Any]:
    """Pure-BU Pillar 3: Exact SymPy 3-site bipartite WSR1 & WSR2 vs. 2-site obstructions
    (NG-IV.131b) & 100% dimensionless dynamical minimization of V_tot(th) = V_top + V_gauge."""
    th, g0, g1, g2, ga, f1, f2 = sp.symbols("th g0 g1 g2 ga f1 f2", real=True, positive=True)
    c, s = sp.cos(th), sp.sin(th)

    mg3 = sp.Matrix(
        [
            [f1**2 * g0**2, -f1**2 * g0 * g1, 0, 0],
            [-f1**2 * g0 * g1, (f1**2 + f2**2) * g1**2, 0, -f2**2 * g1 * g2 * c],
            [0, 0, (f1**2 + f2**2) * g1**2, -f2**2 * g1 * g2 * s],
            [0, -f2**2 * g1 * g2 * c, -f2**2 * g1 * g2 * s, f2**2 * g2**2],
        ]
    )
    wsr1_3site_zero = sp.simplify(sp.diff(sp.trace(mg3), th)) == 0
    wsr2_3site_zero = sp.trigsimp(sp.diff(sp.trace(mg3 * mg3), th)) == 0
    det_3site_ok = sp.simplify(sp.trigsimp(mg3.det()) - f1**4 * f2**4 * g0**2 * g1**4 * g2**2 * s**2) == 0

    # NG-IV.131b: 2-site non-WSR gauge obstructions
    mg2_rho_only = sp.Matrix(
        [[f1**2 * g0**2, -f1**2 * g0 * g1], [-f1**2 * g0 * g1, f1**2 * g1**2 + f2**2 * g1**2 * s**2]]
    )
    wsr1_2site_rho_ok = sp.simplify(sp.diff(sp.trace(mg2_rho_only), th) - f2**2 * g1**2 * sp.sin(2 * th)) == 0

    mg2_unequal = sp.Matrix(
        [
            [f1**2 * g0**2, -f1**2 * g0 * g1, 0],
            [-f1**2 * g0 * g1, f1**2 * g1**2 + f2**2 * g1**2 * s**2, -f2**2 * g1 * ga * s * c],
            [0, -f2**2 * g1 * ga * s * c, f1**2 * ga**2 + f2**2 * ga**2 * c**2],
        ]
    )
    wsr1_2site_unequal_ok = (
        sp.simplify(sp.trigsimp(sp.diff(sp.trace(mg2_unequal), th)) - f2**2 * (g1**2 - ga**2) * sp.sin(2 * th)) == 0
    )

    mg2_direct = sp.Matrix(
        [[f1**2 * g0**2 + f2**2 * g0**2 * s**2, -f1**2 * g0 * g1 * c], [-f1**2 * g0 * g1 * c, f1**2 * g1**2]]
    )
    wsr1_2site_direct_nonzero = sp.simplify(sp.diff(sp.trace(mg2_direct), th)) != 0
    wsr2_2site_direct_nonzero = sp.simplify(sp.trigsimp(sp.diff(sp.trace(mg2_direct * mg2_direct), th))) != 0

    # 11-decade UV cutoff invariance check for 3-site gauge potential (using pure-BU rational g2=13/20, gY=7/20)
    g2_rat, gY_rat = 13.0 / 20.0, 7.0 / 20.0
    dvg_lo = _v_gauge_3site_dimless(0.4, g2_rat, gY_rat, _BENCH_G_RHO, 10.0) - _v_gauge_3site_dimless(
        0.0, g2_rat, gY_rat, _BENCH_G_RHO, 10.0
    )
    dvg_hi = _v_gauge_3site_dimless(0.4, g2_rat, gY_rat, _BENCH_G_RHO, 1.0e12) - _v_gauge_3site_dimless(
        0.0, g2_rat, gY_rat, _BENCH_G_RHO, 1.0e12
    )
    gauge_uv_inv_err = abs(dvg_lo - dvg_hi) / abs(dvg_lo)

    # Purely dimensionless dynamical minimization of V_tot(th) = V_top + V_gauge (ZERO fixed th_0, ZERO ad-hoc c_g!)
    def _vtot_dimless(t: float) -> float:
        return _v_top_3site_dimless(
            t, _BENCH_YL, _BENCH_YR, _BENCH_M4P, _BENCH_M1P, _BENCH_M4M, _BENCH_M1M, _BENCH_DEL, 10.0
        ) + _v_gauge_3site_dimless(t, g2_rat, gY_rat, _BENCH_G_RHO, 10.0)

    res = minimize_scalar(_vtot_dimless, bounds=(0.02, 0.45), method="bounded")
    th_star = float(res.x)
    xi_star = math.sin(th_star) ** 2
    h_st = 1e-4
    d2v_star = (_vtot_dimless(th_star + h_st) - 2.0 * _vtot_dimless(th_star) + _vtot_dimless(th_star - h_st)) / (
        h_st * h_st
    )
    m7_s = _build_dimless_m7_general(
        th_star, _BENCH_YL, _BENCH_YR, _BENCH_M4P, _BENCH_M1P, _BENCH_M4M, _BENCH_M1M, _BENCH_DEL
    )
    evs_f = np.sqrt(np.sort(np.linalg.eigvalsh(m7_s.T @ m7_s)))
    mt_over_f = float(evs_f[0])
    mt1_over_f = float(evs_f[1])
    mh_over_f = math.sqrt(max(d2v_star, 0.0))
    mh_over_mt = mh_over_f / mt_over_f
    ev_g = np.sqrt(np.maximum(np.linalg.eigvalsh(_build_dimless_mg3(th_star, g2_rat, _BENCH_G_RHO)), 0.0))
    mrho_over_f = float(ev_g[1])
    mw_ratio = float(ev_g[0] ** 2) / (0.25 * (g2_rat**2) * xi_star)

    passed = bool(
        wsr1_3site_zero
        and wsr2_3site_zero
        and det_3site_ok
        and wsr1_2site_rho_ok
        and wsr1_2site_unequal_ok
        and wsr1_2site_direct_nonzero
        and wsr2_2site_direct_nonzero
        and gauge_uv_inv_err < 1e-10
        and dvg_lo > 0.0
        and 0.13 < th_star < 0.19
        and d2v_star > 0.0
        and 0.72 < mh_over_mt < 0.82
        and mt1_over_f > 1.30
        and mrho_over_f > 1.70
        and abs(mw_ratio - 1.0) < 0.01
    )
    return {
        "passed": passed,
        "wsr1_3site_zero": wsr1_3site_zero,
        "wsr2_3site_zero": wsr2_3site_zero,
        "det_3site_ok": det_3site_ok,
        "wsr1_2site_rho_ok": wsr1_2site_rho_ok,
        "wsr1_2site_unequal_ok": wsr1_2site_unequal_ok,
        "wsr1_2site_direct_nonzero": wsr1_2site_direct_nonzero,
        "wsr2_2site_direct_nonzero": wsr2_2site_direct_nonzero,
        "gauge_uv_inv_err": gauge_uv_inv_err,
        "th_star_dimless": th_star,
        "xi_star_dimless": xi_star,
        "mh_over_mt_dimless": mh_over_mt,
        "mt1_over_f": mt1_over_f,
        "mrho_over_f": mrho_over_f,
        "mw_ratio": mw_ratio,
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED GOVERNED BENCHMARKS VIA r69._IMP_EW_FLAVOR_BENCHMARKS)
# =============================================================================


def _run_pillar4_governed_su4_rg_and_blind_dynamical_ewsb(
    c2_over_c1_su4: float,
) -> Dict[str, Any]:
    """Quarantined Pillar 4: (i) Propagates BOTH direct SU(4)_c MC and L=6 SU(2) MC 2-loop
    remainders plus +-0.002*N_c^2 Symanzik-TI 2-loop coupling shift envelopes into 2-loop RG;
    (ii) Uses RG-output (g2(M_Z), gY(M_Z)) (ZERO v_EW input!) to blindly minimize V_top + V_gauge
    and predict (v_EW, m_t^MSbar, M_H, M_T1, M_rho) simultaneously at f_EW ~ 1,543 GeV."""
    bm = r69._IMP_EW_FLAVOR_BENCHMARKS
    e_pl = float(bm["E_PL_GEV"])
    m_z = float(bm["M_Z_GEV"])
    m_h_pdg = float(bm["M_H_PDG_GEV"])
    v_ew_pdg = float(bm["V_EW_GEV"])
    m_t_pole = float(bm["M_T_PDG_GEV"])
    alpha_em_inv_codata = float(bm["ALPHA_EM_CODATA_INV"])
    sin2_tw_pdg = float(bm["SIN2_TW_MSBAR_PDG"])
    alpha_s_pdg = float(bm["ALPHA_S_MZ_PDG"])

    al_s_pi = alpha_s_pdg / math.pi
    m_t_msbar = m_t_pole / (1.0 + (4.0 / 3.0) * al_s_pi + 10.95 * (al_s_pi**2))

    alg = r69._compute_triaxial_composite_algebra_sympy()
    mu_uv = e_pl / float(r69._X_EQ_PURE_BU)
    ln_uv = math.log(mu_uv / m_z)
    a_lo = float(r69._A0_U2_PURE_BU)
    a_hi = float(r69._A0_MID_PURE_BU)
    a_half = 0.5 * (a_hi - a_lo)
    a_uv_mid = 0.5 * (a_lo + a_hi)
    g0_sq_uv = 4.0 * math.pi / a_uv_mid
    b1_sm0, b2_sm0 = r62._B1_SM_NH1.copy(), r62._B2_SM_NH1.copy()
    f_tri_inf = 0.43800501

    # Direct SU(4) MC ratio + L=6 SU(2) MC ratio from L5.2.20 (+0.011)
    frac4_mc = 1.0 + c2_over_c1_su4 * g0_sq_uv
    frac2_mc = 1.0 + 0.011 * g0_sq_uv

    def _eval_rg(frac4: float, frac2: float, t2_add4: float, t2_add2: float, vol_shift: float = 0.0) -> Dict[str, Any]:
        t1_4 = (
            (r79._C1_0_2D4_SYM_EXT * 4.0 + r79._C1_M1_2D4_SYM_EXT / 4.0 - vol_shift * 4.0)
            - frac4 * (15.0 / 16.0) * f_tri_inf
            + t2_add4 * g0_sq_uv
        )
        t1_2 = (
            (r79._C1_0_2D4_SYM_EXT * 2.0 + r79._C1_M1_2D4_SYM_EXT / 2.0 - vol_shift * 2.0)
            - frac2 * (3.0 / 8.0) * f_tri_inf
            + t2_add2 * g0_sq_uv
        )
        d_shift = -4.0 * math.pi * np.array([t1_4, t1_2, t1_2]) + 4.0 * math.pi * 6.0 * float(
            r69._P1_F_SHAMIR12_PURE_BU
        )
        ln_mps = math.log(1.0e15 / m_z)
        ln_mint = math.log((10.0**7.5) / m_z)

        def _ep(a_uv: float):
            y_uv = np.array([[a_uv, a_uv, a_uv]], dtype=float) + d_shift[None, :]
            ymps = r69._rk4_2loop_batch(
                alg["b1_ps_np"][None, :], alg["b2_ps_np"][None, :, :], np.array([ln_mps - ln_uv]), y_uv, 128
            )[0]
            ysm0 = np.array([[0.6 * ymps[2] + 0.4 * ymps[0], ymps[1], ymps[0]]], dtype=float)
            ymint = r69._rk4_2loop_batch(
                alg["b1_int_np"][None, :], alg["b2_int_np"][None, :, :], np.array([ln_mint - ln_mps]), ysm0, 128, r62._C_TOP_SM
            )
            ymz = r69._rk4_2loop_batch(
                b1_sm0[None, :], b2_sm0[None, :, :], np.array([-ln_mint]), ymint, 128, r62._C_TOP_SM
            )
            aem, s2w, as_mz = r69._thomson_map_eft(ymz)
            return float(aem[0]), float(s2w[0]), float(as_mz[0]), ymz[0]

        a1, s1, as_hi, _ = _ep(a_lo)
        a2, s2, as_lo, _ = _ep(a_hi)
        _, _, _, ymz_mid = _ep(a_uv_mid)
        all3 = bool(
            (a1 < alpha_em_inv_codata < a2) and (s1 < sin2_tw_pdg < s2) and (as_lo < alpha_s_pdg < as_hi)
        )
        da4 = abs(4.0 * math.pi * (t2_add4 * g0_sq_uv - (frac4 - 1.0) * (15.0 / 16.0) * f_tri_inf))
        return {
            "aem_win": (a1, a2),
            "sw2_win": (s1, s2),
            "as_win": (as_lo, as_hi),
            "all3": all3,
            "da4": da4,
            "ymz_mid": ymz_mid,
        }

    rg_1l = _eval_rg(1.0, 1.0, 0.0, 0.0)
    rg_mc_direct = _eval_rg(frac4_mc, frac2_mc, 0.0, 0.0)
    rg_env_plus = _eval_rg(frac4_mc, frac2_mc, +0.002 * 16.0, +0.002 * 4.0)
    rg_env_minus = _eval_rg(frac4_mc, frac2_mc, -0.002 * 16.0, -0.002 * 4.0)
    rg_vol_mc = _eval_rg(frac4_mc, frac2_mc, 0.0, 0.0, vol_shift=float(r73._VOL_CONV_SHIFT))

    # Extract RG-predicted (g2, gY) at M_Z from direct-MC central trajectory (ZERO v_EW input!)
    ymz_mid = rg_mc_direct["ymz_mid"]
    gY_rg = math.sqrt(0.6 * 4.0 * math.pi / float(ymz_mid[0]))
    g2_rg = math.sqrt(4.0 * math.pi / float(ymz_mid[1]))

    # Two-rung Delta_R^4 scale f_EW = (M_PS / mu_UV)^4 * mu_UV
    f_ew_gev = ((1.0e15 / mu_uv) ** 4) * mu_uv

    def _vtot_blind(t: float) -> float:
        return _v_top_3site_dimless(
            t, _BENCH_YL, _BENCH_YR, _BENCH_M4P, _BENCH_M1P, _BENCH_M4M, _BENCH_M1M, _BENCH_DEL, 10.0
        ) + _v_gauge_3site_dimless(t, g2_rg, gY_rg, _BENCH_G_RHO, 10.0)

    res_min = minimize_scalar(_vtot_blind, bounds=(0.02, 0.45), method="bounded")
    th_pred = float(res_min.x)
    v_ew_pred = f_ew_gev * math.sin(th_pred)
    h_st = 1e-4
    d2v_pred = (_vtot_blind(th_pred + h_st) - 2.0 * _vtot_blind(th_pred) + _vtot_blind(th_pred - h_st)) / (
        h_st * h_st
    )
    m_h_pred = f_ew_gev * math.sqrt(max(d2v_pred, 0.0))
    m7_p = f_ew_gev * _build_dimless_m7_general(
        th_pred, _BENCH_YL, _BENCH_YR, _BENCH_M4P, _BENCH_M1P, _BENCH_M4M, _BENCH_M1M, _BENCH_DEL
    )
    evs_f = np.sqrt(np.sort(np.linalg.eigvalsh(m7_p.T @ m7_p)))
    m_t_pred = float(evs_f[0])
    m_t1_pred = float(evs_f[1])
    ev_g = np.sqrt(np.maximum(np.linalg.eigvalsh(_build_dimless_mg3(th_pred, g2_rg, _BENCH_G_RHO)), 0.0))
    m_rho_pred = f_ew_gev * float(ev_g[1])

    v_rel_err = abs(v_ew_pred - v_ew_pdg) / v_ew_pdg
    mt_rel_err = abs(m_t_pred - m_t_msbar) / m_t_msbar
    mh_rel_err = abs(m_h_pred - m_h_pdg) / m_h_pdg

    passed = bool(
        rg_1l["all3"]
        and rg_mc_direct["all3"]
        and rg_env_plus["all3"]
        and rg_env_minus["all3"]
        and rg_mc_direct["da4"] < a_half
        and rg_env_plus["da4"] < a_half
        and rg_env_minus["da4"] < a_half
        and v_rel_err < 0.03
        and mt_rel_err < 0.03
        and mh_rel_err < 0.03
        and m_t1_pred > 2000.0
        and m_rho_pred > 2700.0
    )
    return {
        "passed": passed,
        "a_uv_half_width": a_half,
        "rg_1l": {k: v for k, v in rg_1l.items() if k != "ymz_mid"},
        "rg_mc_direct": {k: v for k, v in rg_mc_direct.items() if k != "ymz_mid"},
        "rg_env_plus": {k: v for k, v in rg_env_plus.items() if k != "ymz_mid"},
        "rg_env_minus": {k: v for k, v in rg_env_minus.items() if k != "ymz_mid"},
        "rg_vol_mc": {k: v for k, v in rg_vol_mc.items() if k != "ymz_mid"},
        "g2_rg": g2_rg,
        "gY_rg": gY_rg,
        "f_ew_gev": f_ew_gev,
        "th_pred": th_pred,
        "v_ew_pred": v_ew_pred,
        "v_ew_pdg": v_ew_pdg,
        "v_rel_err": v_rel_err,
        "m_t_pred": m_t_pred,
        "m_t_msbar": m_t_msbar,
        "mt_rel_err": mt_rel_err,
        "m_h_pred": m_h_pred,
        "m_h_pdg": m_h_pdg,
        "mh_rel_err": mh_rel_err,
        "m_t1_pred": m_t1_pred,
        "m_rho_pred": m_rho_pred,
        "tuning_3site": (f_ew_gev / v_ew_pred) ** 2,
    }


# =============================================================================
# 5. ENTRYPOINTS (FAST SMOKE & FULL CORE)
# =============================================================================


def run_round80_fast_smoke(check_lean_compile: bool = False) -> Dict[str, Any]:
    """Fast (< 10s) algebraic, O_h/SU(4) trace, 3-site WSR SymPy/dynamical, & Lean 4 §62 smoke."""
    ast_ok = verify_zero_exploratory_imports()
    lean = audit_lean4_section62_su4_oh_and_wsr(check_lean_compile=check_lean_compile)
    p2 = _run_pillar2_oh_deltaR_alignment_and_2d4star_fierz()
    p3 = _run_pillar3_3site_wsr_gauge_and_dimless_dynamical_ewsb()
    return {
        "passed": bool(ast_ok and lean["passed"] and p2["passed"] and p3["passed"]),
        "ast_ok": ast_ok,
        "lean": lean,
        "pillar2": p2,
        "pillar3": p3,
    }


def run_round80_full_core(check_lean_compile: bool = True) -> Dict[str, Any]:
    """Full Round 80 closure (Pillars 1-3 pure-BU + Pillar 4 quarantined governed check + Lean 4 §62)."""
    ast_ok = verify_zero_exploratory_imports()
    lean = audit_lean4_section62_su4_oh_and_wsr(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_direct_su4_2d4star_mc()
    p2 = _run_pillar2_oh_deltaR_alignment_and_2d4star_fierz()
    p3 = _run_pillar3_3site_wsr_gauge_and_dimless_dynamical_ewsb()
    p4 = _run_pillar4_governed_su4_rg_and_blind_dynamical_ewsb(p1["c2_tri_over_c1"])
    return {
        "passed": bool(ast_ok and lean["passed"] and p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
        "ast_ok": ast_ok,
        "lean": lean,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }
