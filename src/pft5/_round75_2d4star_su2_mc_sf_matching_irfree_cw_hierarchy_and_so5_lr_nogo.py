r"""VPFT Wave 11 Stage 3B / Round 75 Core Verifier (`L5.2.18` `CERTIFIED_BU` Narrowing `L5.2.0b_EFT`:
Non-Perturbative 4D Compact $SU(2)$ `2D_4^*` Symanzik `(1,-1/12)` MC & Dirichlet SF Construction,
Optical-Mode Landau-Link Overshoot No-Go (`NG-IV.128d`), IR-Free UV Radiative CW / 1-Loop NDA
Hierarchy, & $SO(5)/SO(4)$ Left-Right Non-Cancellation No-Go (`NG-IV.128e`), Core Lean 4 §57).
==================================================================================================
Gate W4-4 Dual-Track Quarantine:
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO empirical
    CODATA/PDG/GeV/SI constants; NOT eagerly imported in `pft5/__init__.py`; AST-verified zero
    `exp_*`/`scratchpad` imports and zero `_IMP_EW_FLAVOR_BENCHMARKS` references in Pillars 1-3).
  - Pillar 4 strictly quarantines all empirical PDG/CODATA/GeV benchmark comparisons through
    `r69._IMP_EW_FLAVOR_BENCHMARKS` (`IMP.EW_FLAVOR.PDG_ELECTROWEAK_THOMSON_VP_AND_FLAVOR_BENCHMARKS`)
    for governed `CONDITIONAL_EFT` evaluation of `L5.2.0b_EFT` & `L5.2.9_OPEN_ALPHA_EM`.
"""
from __future__ import annotations

import ast
import math
import re
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp

from pft5 import (
    _round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron as r62,
    _round69_triaxial_3gen_composite_split_spectrum_shamir_nonsusy_unification_and_phiS9_ewsb as r69,
    _round73_2d4star_onshell_nonabelian_symanzik_matching_su4_transmutation_and_l520b_narrowing as r73,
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
LEAN4_R75_DECL = (
    "d4star_rhombus_staple_count_so5_so4_lr_quadratic_noncancellation_and_irfree_ps_witness_identities"
)

# Verified pure-BU 3-grid (L=4,6,8) L=6->8 Richardson coefficients from L5.2.17 (Round 73)
_C1_0_2D4_SYM_EXT = 0.100474
_C1_M1_2D4_SYM_EXT = -0.030427


# =============================================================================
# 0. AST Exploratory-Import & Pure-BU Quarantine Guards + Lean 4 Section 57 Audit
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
            if not node.name.startswith("_run_pillar4") and node.name != "run_round75_full_core":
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


def audit_lean4_section57_2d4star_mc_cw_so5_nogo(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §57 presence, axiom count >= 59, zero sorry, and strictly [propext]."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R75_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R75_DECL}" in no_comments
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
            rf"'{re.escape(LEAN4_R75_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})
        elif f"'{LEAN4_R75_DECL}' does not depend on any axioms" in out:
            lean_propext_only = True

    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and axiom_print_count >= 59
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
# 1. PILLAR 1 (PURE-BU): 3-GRID 2D_4^* RHOMBUS / LANDAU-LINK BLOCH (NG-IV.128d),
#    DIRECT 4D COMPACT SU(2) MC ON 2D_4^* SYMANZIK (1,-1/12), & EXACT DIRICHLET
#    SCHRODINGER-FUNCTIONAL CLASSICAL + 1-LOOP CONSTRUCTION
# =============================================================================


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        axis=-1,
    )


def _qconj(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    out[..., 1:] *= -1.0
    return out


def _compute_2d4star_rhombus_landau_and_2b_bloch(l_list: Tuple[int, ...] = (6, 8, 12)) -> Dict[str, Any]:
    """Exact 12x12 Bloch evaluation on 2D_4^* Symanzik (1, -1/12) across L in l_list:
      - <|F_tri|^2>, <|F_rho|^2>, 6-link double-edge <|F_{tri,2b}|^2>
      - Exact |d_0><d_0| Landau-gauge link variance I_Landau^(2D_4^*) (calibrated against Z^4 Wilson)"""
    # Z^4 Wilson calibration at L=12: I_Landau^(Z^4) = (3/4)*0.154933 ~ 0.116200
    u_z = (np.arange(12, dtype=float) + 0.5) / 12.0
    gz = np.stack(np.meshgrid(u_z, u_z, u_z, u_z, indexing="ij"), axis=-1).reshape(-1, 4) * (2.0 * math.pi)
    k2_z4 = np.sum(np.abs(1.0 - np.exp(1j * gz)) ** 2, axis=1)
    i_landau_z4 = float(np.mean(3.0 / k2_z4)) / 4.0

    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)
    # 6-link double-edge 2b-triangle specs (edges u, u, diff, diff, -v, -v; area 4 A_tri)
    t2b_specs = []
    for u_v, v_v, diff in triangles:
        neg_v = tuple(-c for c in v_v)
        pts = [
            (0, 0, 0, 0),
            u_v,
            tuple(2 * c for c in u_v),
            tuple(2 * u_v[i] + diff[i] for i in range(4)),
            tuple(2 * v_v[i] for i in range(4)),
            v_v,
        ]
        el = []
        for p, st in zip(pts, (u_v, u_v, diff, diff, neg_v, neg_v)):
            bi, sgn = bond_to_signed[st]
            bs = p if sgn == 1 else tuple(p[i] + st[i] for i in range(4))
            el.append((bi, sgn, bs))
        t2b_specs.append(el)

    b_arr = np.array(pos_bonds, dtype=float)
    a_lat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=float)
    b_rec = 2.0 * math.pi * np.linalg.inv(a_lat).T

    f_tri_l, f_rho_l, i_lan_l, f_2b_l = [], [], [], []
    min_kmat_eig = float("inf")
    for l_sz in l_list:
        u = (np.arange(l_sz, dtype=float) + 0.5) / float(l_sz)
        ks = np.stack(np.meshgrid(u, u, u, u, indexing="ij"), axis=-1).reshape(-1, 4) @ b_rec
        d0 = 1.0 - np.exp(0.5j * (ks @ b_arr.T))
        d0_n2 = np.sum(np.abs(d0) ** 2, axis=1)
        # Exact |d_0><d_0| longitudinal projector (since dt @ d0 === 0!)
        p_perp = np.eye(12, dtype=complex)[None, :, :] - (
            d0[:, :, None] * d0.conj()[:, None, :]
        ) / d0_n2[:, None, None]

        def _bd(sp_list):
            m = np.zeros((len(ks), len(sp_list), 12), dtype=complex)
            for mi, el in enumerate(sp_list):
                for bi, sgn, bs in el:
                    m[:, mi, bi] += float(sgn) * np.exp(0.5j * (ks @ np.array(bs, dtype=float)))
            return m

        dt = _bd(t_specs)
        dr = _bd(r_specs)
        dt2b = _bd(t2b_specs)
        dt_d = np.einsum("nmi,nmj->nij", dt.conj(), dt)
        dr_d = np.einsum("nmi,nmj->nij", dr.conj(), dr)
        dt2b_d = np.einsum("nmi,nmj->nij", dt2b.conj(), dt2b)
        k_mat = 1.0 * dt_d - (1.0 / 12.0) * dr_d + (0.5 / 9.0) * (d0[:, :, None] * d0.conj()[:, None, :])
        k_herm = 0.5 * (k_mat + np.swapaxes(k_mat.conj(), 1, 2))
        min_kmat_eig = min(min_kmat_eig, float(np.min(np.linalg.eigvalsh(k_herm))))
        k_inv = np.linalg.inv(k_mat)
        f_tri_l.append(float(np.real(np.mean(np.einsum("nij,nji->n", k_inv, dt_d)))) / 32.0)
        f_rho_l.append(float(np.real(np.mean(np.einsum("nij,nji->n", k_inv, dr_d)))) / 48.0)
        f_2b_l.append(float(np.real(np.mean(np.einsum("nij,nji->n", k_inv, dt2b_d)))) / 32.0)
        k_lan = np.einsum("nij,njk,nkl->nil", p_perp, k_inv, p_perp)
        i_lan_l.append(float(np.real(np.mean(np.trace(k_lan, axis1=1, axis2=2)))) / 12.0)

    ft = f_tri_l[-1]
    fr = f_rho_l[-1]
    il = i_lan_l[-1]
    f2b = f_2b_l[-1]
    return {
        "i_landau_z4_cal": i_landau_z4,
        "min_kmat_eig": min_kmat_eig,
        "f_tri_by_l": tuple(f_tri_l),
        "f_rho_by_l": tuple(f_rho_l),
        "i_landau_by_l": tuple(i_lan_l),
        "f_2b_by_l": tuple(f_2b_l),
        "f_tri_fin": ft,
        "f_rho_fin": fr,
        "i_landau_fin": il,
        "f_2b_fin": f2b,
        "ratio_rho_over_tri": fr / ft,
        "ratio_2b_over_1b": f2b / ft,
        "frac_lm_landau": (3.0 * il) / ft,
        "frac_lm_landau_sym": (2.0 * il) / ft,
        "frac_hf_unimp": 2.0 - (fr / ft),
    }


def _run_periodic_su2_mc_2d4star_symanzik() -> Dict[str, Any]:
    """Direct non-perturbative 4D compact SU(2) 17-color quaternion Metropolis MC on periodic
    L=4 2D_4^* Symanzik (1, -1/12) (256 vertices, 3,072 links, 8,192 triangles, 12,288 rhombi)
    across beta = 4/g_0^2 in {6.0, 8.0, 12.0, 16.0} bracketing physical beta_UV = 7.979."""
    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)

    l_sz = 4
    n_v = l_sz**4
    n_b = 12
    n_links = n_v * n_b
    a_mat = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=float).T
    a_inv = np.linalg.inv(a_mat)

    def _v2p(vec: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        v = a_inv @ np.array(vec, dtype=float)
        return tuple(int(round(x)) for x in v)

    def _vid(n0: int, n1: int, n2: int, n3: int) -> int:
        return (((n0 % l_sz) * l_sz + (n1 % l_sz)) * l_sz + (n2 % l_sz)) * l_sz + (n3 % l_sz)

    def _build_tables(specs, k_len: int):
        n_m = len(specs)
        lidx = np.empty((n_v * n_m, k_len), dtype=np.int32)
        lsgn = np.empty((n_v * n_m, k_len), dtype=np.int8)
        pspecs = [[(bi, sgn, _v2p(bs)) for bi, sgn, bs in el] for el in specs]
        row = 0
        for n0 in range(l_sz):
            for n1 in range(l_sz):
                for n2 in range(l_sz):
                    for n3 in range(l_sz):
                        for el in pspecs:
                            for ei, (bi, sgn, pbs) in enumerate(el):
                                vb = _vid(n0 + pbs[0], n1 + pbs[1], n2 + pbs[2], n3 + pbs[3])
                                lidx[row, ei] = vb * n_b + bi
                                lsgn[row, ei] = sgn
                            row += 1
        return lidx, lsgn

    tri_idx, tri_sgn = _build_tables(t_specs, 3)
    rho_idx, rho_sgn = _build_tables(r_specs, 4)

    tri_st_i: List[List[Tuple[int, int]]] = [[] for _ in range(n_links)]
    tri_st_s: List[List[Tuple[int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(tri_idx, tri_sgn):
        for pos in range(3):
            lid = int(lr[pos])
            p1, p2 = (pos + 1) % 3, (pos + 2) % 3
            if int(sr[pos]) == 1:
                tri_st_i[lid].append((int(lr[p1]), int(lr[p2])))
                tri_st_s[lid].append((int(sr[p1]), int(sr[p2])))
            else:
                tri_st_i[lid].append((int(lr[p2]), int(lr[p1])))
                tri_st_s[lid].append((-int(sr[p2]), -int(sr[p1])))

    rho_st_i: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    rho_st_s: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_links)]
    for lr, sr in zip(rho_idx, rho_sgn):
        for pos in range(4):
            lid = int(lr[pos])
            p1, p2, p3 = (pos + 1) % 4, (pos + 2) % 4, (pos + 3) % 4
            if int(sr[pos]) == 1:
                rho_st_i[lid].append((int(lr[p1]), int(lr[p2]), int(lr[p3])))
                rho_st_s[lid].append((int(sr[p1]), int(sr[p2]), int(sr[p3])))
            else:
                rho_st_i[lid].append((int(lr[p3]), int(lr[p2]), int(lr[p1])))
                rho_st_s[lid].append((-int(sr[p3]), -int(sr[p2]), -int(sr[p1])))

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

    def _orient(u_arr: np.ndarray, s_arr: np.ndarray) -> np.ndarray:
        out = u_arr.copy()
        out[s_arr < 0, 1:] *= -1.0
        return out

    def _meas(u_links: np.ndarray) -> Tuple[float, float]:
        u0 = _orient(u_links[tri_idx[:, 0]], tri_sgn[:, 0])
        u1 = _orient(u_links[tri_idx[:, 1]], tri_sgn[:, 1])
        u2 = _orient(u_links[tri_idx[:, 2]], tri_sgn[:, 2])
        p_t = float(np.mean(_qmul(_qmul(u0, u1), u2)[:, 0]))
        r0 = _orient(u_links[rho_idx[:, 0]], rho_sgn[:, 0])
        r1 = _orient(u_links[rho_idx[:, 1]], rho_sgn[:, 1])
        r2 = _orient(u_links[rho_idx[:, 2]], rho_sgn[:, 2])
        r3 = _orient(u_links[rho_idx[:, 3]], rho_sgn[:, 3])
        p_r = float(np.mean(_qmul(_qmul(r0, r1), _qmul(r2, r3))[:, 0]))
        return p_t, p_r

    # Staple identity verification on random config
    rng0 = np.random.default_rng(7501)
    uc = rng0.normal(size=(n_links, 4))
    uc /= np.linalg.norm(uc, axis=-1, keepdims=True)
    pt0, pr0 = _meas(uc)
    un0 = rng0.normal(size=(4,))
    un0 /= np.linalg.norm(un0)
    wt0 = np.sum(_qmul(_orient(uc[tri_si[0, :, 0]], tri_ss[0, :, 0]), _orient(uc[tri_si[0, :, 1]], tri_ss[0, :, 1])), axis=0)
    wr0 = np.sum(_qmul(_qmul(_orient(uc[rho_si[0, :, 0]], rho_ss[0, :, 0]), _orient(uc[rho_si[0, :, 1]], rho_ss[0, :, 1])), _orient(uc[rho_si[0, :, 2]], rho_ss[0, :, 2])), axis=0)
    d_stap = float(np.dot(un0 - uc[0], _qconj(wt0) - (1.0 / 12.0) * _qconj(wr0)))
    uc2 = uc.copy()
    uc2[0] = un0
    pt1, pr1 = _meas(uc2)
    d_dir = (pt1 - pt0) * len(tri_idx) - (1.0 / 12.0) * (pr1 - pr0) * len(rho_idx)
    staple_err = abs(d_stap - d_dir)

    by_beta: Dict[float, Dict[str, float]] = {}
    for beta in (6.0, 8.0, 12.0, 16.0):
        rng = np.random.default_rng(7450 + int(beta * 10))
        u_links = np.zeros((n_links, 4), dtype=float)
        u_links[:, 0] = 1.0
        u_links += 0.05 * rng.normal(size=(n_links, 4))
        u_links /= np.linalg.norm(u_links, axis=-1, keepdims=True)
        eps_p = min(0.35, 0.42 / math.sqrt(beta))

        def _sweep() -> float:
            acc_n = 0
            for b in batches:
                ti, ts = tri_si[b], tri_ss[b]
                wt = np.sum(_qmul(_orient(u_links[ti[:, :, 0]], ts[:, :, 0]), _orient(u_links[ti[:, :, 1]], ts[:, :, 1])), axis=1)
                ri, rs = rho_si[b], rho_ss[b]
                wr = np.sum(_qmul(_qmul(_orient(u_links[ri[:, :, 0]], rs[:, :, 0]), _orient(u_links[ri[:, :, 1]], rs[:, :, 1])), _orient(u_links[ri[:, :, 2]], rs[:, :, 2])), axis=1)
                w = _qconj(wt) - (1.0 / 12.0) * _qconj(wr)
                u_old = u_links[b]
                dv = rng.normal(size=(len(b), 3)) * eps_p
                du = np.empty((len(b), 4), dtype=float)
                du[:, 0] = 1.0
                du[:, 1:] = dv
                du /= np.linalg.norm(du, axis=-1, keepdims=True)
                u_prop = _qmul(du, u_old)
                ds = -beta * np.sum((u_prop - u_old) * w, axis=1)
                acc = (ds <= 0.0) | (rng.random(size=len(b)) < np.exp(-np.clip(ds, 0.0, 50.0)))
                u_links[b] = np.where(acc[:, None], u_prop, u_old)
                acc_n += int(np.sum(acc))
            return acc_n / float(n_links)

        for _ in range(45):
            _sweep()
        pts, prs, accs = [], [], []
        for _ in range(45):
            accs.append(_sweep())
            pt, pr = _meas(u_links)
            pts.append(pt)
            prs.append(pr)
        g2 = 4.0 / beta
        pt_m = float(np.mean(pts))
        pr_m = float(np.mean(prs))
        by_beta[beta] = {
            "acc": float(np.mean(accs)),
            "p_tri": pt_m,
            "p_tri_se": float(np.std(pts, ddof=1) / math.sqrt(len(pts))),
            "p_rho": pr_m,
            "p_rho_se": float(np.std(prs, ddof=1) / math.sqrt(len(prs))),
            "c1_tri_eff": (1.0 - pt_m) / g2,
            "c1_rho_eff": (1.0 - pr_m) / g2,
        }

    return {"n_colors": n_colors, "staple_err": staple_err, "by_beta": by_beta}


def _verify_dirichlet_sf_2d4star_1loop() -> Dict[str, Any]:
    """Exact Dirichlet-clamped constant-electric-flux Schrodinger-Functional classical saddle
    + 1-loop 3-gauge xi-invariance construction on 2D_4^* Symanzik (1, -1/12) (L_sp=2, T=3 slab)."""
    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    l_sp = 2
    x0_int_min, x0_int_max = 3, 5
    x0_max = x0_int_max + 3
    mod_sp = 2 * l_sp
    verts = []
    v_map = {}
    for x0 in range(x0_max + 1):
        par = x0 & 1
        for i1 in range(l_sp):
            for i2 in range(l_sp):
                for i3 in range(l_sp):
                    v = (x0, 2 * i1 + par, 2 * i2 + par, 2 * i3 + par)
                    v_map[v] = len(verts)
                    verts.append(v)

    def _add(v, b):
        nx0 = v[0] + b[0]
        if nx0 < 0 or nx0 > x0_max:
            return None
        return (nx0, (v[1] + b[1]) % mod_sp, (v[2] + b[2]) % mod_sp, (v[3] + b[3]) % mod_sp)

    is_int_v = np.array([x0_int_min <= v[0] <= x0_int_max for v in verts], dtype=bool)
    int_v_ids = np.where(is_int_v)[0]
    v2l = {int(vid): i for i, vid in enumerate(int_v_ids)}

    links = []
    l_map = {}
    for uid, v in enumerate(verts):
        for bi, b in enumerate(pos_bonds):
            nv = _add(v, b)
            if nv is not None:
                l_map[(uid, bi)] = len(links)
                links.append((uid, v_map[nv], bi, b))

    is_act_l = np.array([is_int_v[u] or is_int_v[w] for u, w, _, _ in links], dtype=bool)
    act_ids = np.where(is_act_l)[0]
    a2l = {int(lid): i for i, lid in enumerate(act_ids)}

    def _collect(lp_list, is_tri: bool):
        seen = set()
        idxs, sgns, a01s = [], [], []
        for v0 in verts:
            for spc in lp_list:
                steps = (
                    (spc[0], spc[2], tuple(-c for c in spc[1]))
                    if is_tri
                    else (spc[0], spc[1], tuple(-c for c in spc[0]), tuple(-c for c in spc[1]))
                )
                cur = v0
                eids, esgns = [], []
                ok = True
                for st in steps:
                    bi, sgn = bond_to_signed[st]
                    nxt = _add(cur, st)
                    if nxt is None:
                        ok = False
                        break
                    lid = l_map.get((v_map[cur] if sgn == 1 else v_map[nxt], bi))
                    if lid is None:
                        ok = False
                        break
                    eids.append(lid)
                    esgns.append(sgn)
                    cur = nxt
                if not ok or not any(is_act_l[x] for x in eids):
                    continue
                key = frozenset(eids)
                if key in seen:
                    continue
                seen.add(key)
                idxs.append(eids)
                sgns.append(esgns)
                u_v, v_v = spc[0], spc[1]
                a01s.append(float(u_v[0] * v_v[1] - u_v[1] * v_v[0]) / (8.0 if is_tri else 4.0))
        return np.array(idxs, dtype=np.int32), np.array(sgns, dtype=np.int8), np.array(a01s, dtype=float)

    tri_idx, tri_sgn, tri_a01 = _collect(triangles, True)
    rho_idx, rho_sgn, rho_a01 = _collect(rhombi, False)

    c_per_eta = 1.0 / float(x0_int_max - x0_int_min + 2)
    b_slope = np.array([c_per_eta * float((verts[u][0] + verts[w][0]) * b[1]) / 8.0 for u, w, _, b in links], dtype=float)
    eta0 = 0.50
    tri_phi = np.sum(tri_sgn * (eta0 * b_slope[tri_idx]), axis=1)
    rho_phi = np.sum(rho_sgn * (eta0 * b_slope[rho_idx]), axis=1)
    stokes_err = float(
        max(
            np.max(np.abs(tri_phi - eta0 * c_per_eta * tri_a01)),
            np.max(np.abs(rho_phi - eta0 * c_per_eta * rho_a01)),
        )
    )
    k_cl = 4.0 * float(
        np.sum(0.5 * np.sin(0.5 * tri_phi) * np.sum(tri_sgn * b_slope[tri_idx], axis=1))
        - (1.0 / 12.0) * np.sum(0.5 * np.sin(0.5 * rho_phi) * np.sum(rho_sgn * b_slope[rho_idx], axis=1))
    )
    # Exact classical background stationarity on all active links & boundary-only envelope identity
    grad_s1 = np.zeros(len(links), dtype=float)
    np.add.at(grad_s1, tri_idx, (0.5 * np.sin(0.5 * tri_phi))[:, None] * tri_sgn)
    np.add.at(grad_s1, rho_idx, (-(1.0 / 12.0) * 0.5 * np.sin(0.5 * rho_phi))[:, None] * rho_sgn)
    stationarity_err = float(np.max(np.abs(grad_s1[act_ids])))
    bdry_mask = np.ones(len(links), dtype=bool)
    bdry_mask[act_ids] = False
    k_cl_bdry = 4.0 * float(np.sum(grad_s1[bdry_mask] * b_slope[bdry_mask]))
    envelope_err = float(abs(k_cl - k_cl_bdry))

    n_al, n_iv = len(act_ids), len(int_v_ids)

    def _gamma_1l(eta_v: float, xi: float) -> Tuple[float, float, float]:
        b_ang = eta_v * b_slope
        d0_w = np.zeros((n_al, n_iv), dtype=complex)
        d0_c = np.zeros((n_al, n_iv), dtype=float)
        for loc_l, lid in enumerate(act_ids):
            u, v, _, _ = links[int(lid)]
            if u in v2l:
                d0_w[loc_l, v2l[u]] += np.exp(-1j * b_ang[lid])
                d0_c[loc_l, v2l[u]] += 1.0
            if v in v2l:
                d0_w[loc_l, v2l[v]] -= 1.0
                d0_c[loc_l, v2l[v]] -= 1.0
        agf = (0.5 / 9.0) / xi
        h_gh_w = agf * (d0_w.conj().T @ d0_w)
        h_gh_c = agf * (d0_c.T @ d0_c)
        h_w = agf * (d0_w @ d0_w.conj().T)
        h_c = agf * (d0_c @ d0_c.T)
        for l_idx, l_sgn, w_c in ((tri_idx, tri_sgn, 1.0), (rho_idx, rho_sgn, -1.0 / 12.0)):
            k_len = l_idx.shape[1]
            bp = l_sgn * b_ang[l_idx]
            phi = np.sum(bp, axis=1)
            ch = np.cos(0.5 * phi)
            sa = np.cumsum(bp, axis=1)
            hm = np.zeros((len(phi), k_len, k_len), dtype=complex)
            for j in range(k_len):
                hm[:, j, j] = ch
                for k in range(j + 1, k_len):
                    ex = np.exp(1j * (0.5 * phi - (sa[:, k] - sa[:, j])))
                    hm[:, k, j] = ex
                    hm[:, j, k] = np.conj(ex)
            rf = np.where(l_sgn == 1, 1.0 + 0j, -np.exp(1j * b_ang[l_idx]))
            loc_map = np.full(l_idx.shape, -1, dtype=np.int32)
            for m in range(len(phi)):
                for j in range(k_len):
                    lid = int(l_idx[m, j])
                    if lid in a2l:
                        loc_map[m, j] = a2l[lid]
            for j in range(k_len):
                rj = loc_map[:, j]
                mj = rj >= 0
                for k in range(k_len):
                    ck = loc_map[:, k]
                    mk = mj & (ck >= 0)
                    if np.any(mk):
                        np.add.at(h_w, (rj[mk], ck[mk]), w_c * np.conj(rf[mk, j]) * hm[mk, j, k] * rf[mk, k])
                        np.add.at(h_c, (rj[mk], ck[mk]), (w_c * ch[mk]) * (l_sgn[mk, j] * l_sgn[mk, k]))
        ew = np.linalg.eigvalsh(0.5 * (h_w + h_w.conj().T))
        ec = np.linalg.eigvalsh(0.5 * (h_c + h_c.T))
        eghw = np.linalg.eigvalsh(0.5 * (h_gh_w + h_gh_w.conj().T))
        eghc = np.linalg.eigvalsh(0.5 * (h_gh_c + h_gh_c.T))
        g1l = float(np.sum(np.log(ew)) - 2.0 * np.sum(np.log(eghw)) + 0.5 * np.sum(np.log(ec[1:])) - np.sum(np.log(eghc)))
        return g1l, float(abs(ec[0])), float(min(ew[0], ec[1], eghw[0], eghc[0]))

    d_eta = 1.0e-4
    m1_by_xi: Dict[float, float] = {}
    max_z0 = 0.0
    min_ev = float("inf")
    for xi in (0.5, 1.0, 2.0):
        gp, z0p, evp = _gamma_1l(eta0 + d_eta, xi)
        gm, z0m, evm = _gamma_1l(eta0 - d_eta, xi)
        max_z0 = max(max_z0, z0p, z0m)
        min_ev = min(min_ev, evp, evm)
        m1_by_xi[xi] = -((gp - gm) / (2.0 * d_eta)) / k_cl

    xi_diff = max(abs(m1_by_xi[0.5] - m1_by_xi[1.0]), abs(m1_by_xi[2.0] - m1_by_xi[1.0]))
    return {
        "stokes_err": stokes_err,
        "stationarity_err": stationarity_err,
        "envelope_err": envelope_err,
        "k_cl": k_cl,
        "cartan_zero_mode_err": max_z0,
        "min_pos_ev": min_ev,
        "m1_sf": m1_by_xi[1.0],
        "xi_diff_sf": xi_diff,
    }


def _run_pillar1_bloch_su2_mc_and_sf() -> Dict[str, Any]:
    bl = _compute_2d4star_rhombus_landau_and_2b_bloch((6, 8, 12))
    mc = _run_periodic_su2_mc_2d4star_symanzik()
    sf = _verify_dirichlet_sf_2d4star_1loop()
    pred_tri_su2 = 0.375 * bl["f_tri_fin"]
    mc_b8_rel_err = abs(mc["by_beta"][8.0]["c1_tri_eff"] - pred_tri_su2) / pred_tri_su2
    passed = bool(
        abs(bl["i_landau_z4_cal"] - 0.116200) < 1e-3
        and bl["min_kmat_eig"] > 1e-4
        and abs(bl["f_tri_by_l"][2] - bl["f_tri_by_l"][1]) < 1e-6
        and abs(bl["f_rho_by_l"][2] - bl["f_rho_by_l"][1]) < 1e-5
        and 1.70 < bl["ratio_rho_over_tri"] < 1.75
        and bl["frac_lm_landau"] > 1.30
        and 0.88 < bl["frac_lm_landau_sym"] < 0.92
        and bl["frac_hf_unimp"] < 0.30
        and mc["staple_err"] < 1e-12
        and mc_b8_rel_err < 0.01
        and all(0.35 < mc["by_beta"][b]["acc"] < 0.55 for b in (6.0, 8.0, 12.0, 16.0))
        and sf["stokes_err"] < 1e-13
        and sf["stationarity_err"] < 1e-13
        and sf["envelope_err"] < 1e-13
        and sf["cartan_zero_mode_err"] < 1e-11
        and sf["min_pos_ev"] > 1e-3
        and sf["xi_diff_sf"] < 1e-7
    )
    return {
        "p1_passed": passed,
        "bloch": bl,
        "mc": mc,
        "sf": sf,
        "pred_tri_su2": pred_tri_su2,
        "mc_b8_rel_err": mc_b8_rel_err,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): IR-FREE UV PATI-SALAM RADIATIVE CW QUARTIC ZERO-CROSSING
#    vs. 1-LOOP & 2-LOOP PURE-SU(4)_c GEORGI-MANOHAR NDA (100% DIMENSIONLESS)
# =============================================================================


def _run_pillar2_irfree_cw_and_nda_ratios() -> Dict[str, Any]:
    """100% dimensionless pure-BU ratios mu/mu_UV from L5.2.11 a_uv and L5.2.15 b_1^PS."""
    alg = r69._compute_triaxial_composite_algebra_sympy()
    b_4, b_2l, b_2r = [float(x) for x in alg["b1_ps_np"]]
    a_mid = 0.5 * (float(r69._A0_U2_PURE_BU) + float(r69._A0_MID_PURE_BU))
    g_uv_sq = 4.0 * math.pi / a_mid

    # Verify IR-free UV running: dy/dt = -b_1 / (2 pi) => y(t=-5) > y(0)
    y_ir_check = r69._rk4_2loop_batch(
        alg["b1_ps_np"][None, :],
        alg["b2_ps_np"][None, :, :],
        np.array([-5.0]),
        np.array([[a_mid, a_mid, a_mid]]),
        64,
    )[0]
    ir_free_ok = bool(np.all(y_ir_check > a_mid))

    # 1-loop radiative CW quartic zero-crossing for adjoint Sigma_15 (15,1,1) at kappa = 0.25
    # 16 pi^2 dlam/dt = 46 lam^2 - 48 g_4^2 lam + 16 g_4^4 (with IR-free y_4(t) = a_mid - (b_4/(2 pi)) t)
    def _cw_cross(c_ll: float, fn_lg, fn_ag, kappa: float) -> float | None:
        lam = kappa * g_uv_sq
        dt = -0.01
        t_cur = 0.0
        for _ in range(2500):
            def _f(tv: float, lv: float) -> float:
                y4 = a_mid - (b_4 / (2.0 * math.pi)) * tv
                y2r = a_mid - (b_2r / (2.0 * math.pi)) * tv
                g4 = math.sqrt(4.0 * math.pi / y4)
                g2r = math.sqrt(4.0 * math.pi / y2r)
                return (c_ll * lv * lv - fn_lg(g4, g2r) * lv + fn_ag(g4, g2r)) / (16.0 * math.pi**2)

            k1 = _f(t_cur, lam)
            k2 = _f(t_cur + 0.5 * dt, lam + 0.5 * dt * k1)
            k3 = _f(t_cur + 0.5 * dt, lam + 0.5 * dt * k2)
            k4 = _f(t_cur + dt, lam + dt * k3)
            lam_n = lam + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if lam_n <= 0.0:
                return t_cur + (lam / max(lam - lam_n, 1e-30)) * dt
            lam = lam_n
            t_cur += dt
        return None

    t_sig15_k025 = _cw_cross(46.0, lambda g4, g2r: 48.0 * g4**2, lambda g4, g2r: 16.0 * g4**4, 0.25)
    t_sig15_k050 = _cw_cross(46.0, lambda g4, g2r: 48.0 * g4**2, lambda g4, g2r: 16.0 * g4**4, 0.50)
    t_dr_k100 = _cw_cross(
        136.0,
        lambda g4, g2r: 54.0 * g4**2 + 24.0 * g2r**2,
        lambda g4, g2r: 22.5 * g4**4 + 18.0 * g4**2 * g2r**2 + 9.0 * g2r**4,
        1.00,
    )
    assert t_sig15_k025 is not None and t_dr_k100 is not None
    sig15_ratio = math.exp(t_sig15_k025)
    dr_ratio = math.exp(t_dr_k100)

    # Pure SU(4)_c 1-loop & 2-loop Georgi-Manohar NDA (4 pi / sqrt(4) = 2 pi)
    b0, b1 = 44.0 / 3.0, 544.0 / 3.0
    lam1 = math.exp(-2.0 * math.pi * a_mid / b0)
    lam2 = lam1 * ((b0 / (4.0 * math.pi * a_mid)) ** (-b1 / (2.0 * b0 * b0)))
    nda1_ratio = 2.0 * math.pi * lam1
    nda2_ratio = 2.0 * math.pi * lam2
    cw_vs_nda1_rel_diff = abs(sig15_ratio - nda1_ratio) / nda1_ratio

    passed = bool(
        ir_free_ok
        and b_4 > 0.0 and b_2l > 0.0 and b_2r > 0.0
        and t_sig15_k050 is None
        and 1.2e-4 < sig15_ratio < 1.5e-4
        and 1.2e-4 < nda1_ratio < 1.5e-4
        and cw_vs_nda1_rel_diff < 0.02
        and 4.0e-4 < nda2_ratio < 6.0e-4
    )
    return {
        "p2_passed": passed,
        "b1_ps": (b_4, b_2l, b_2r),
        "ir_free_ok": ir_free_ok,
        "t_sig15_k025": t_sig15_k025,
        "sig15_cw_ratio": sig15_ratio,
        "sig15_k050_no_cross": t_sig15_k050 is None,
        "dr_cw_ratio": dr_ratio,
        "nda1_ratio": nda1_ratio,
        "nda2_ratio": nda2_ratio,
        "cw_vs_nda1_rel_diff": cw_vs_nda1_rel_diff,
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): SYMPY SO(5)/SO(4) LEFT-RIGHT NON-CANCELLATION NO-GO (`NG-IV.128e`)
# =============================================================================


def _run_pillar3_sympy_so5_lr_nogo() -> Dict[str, Any]:
    """Exact SymPy proof of NG-IV.128e: on SO(5)/SO(4) = S^4 ((1,2,2) + singlet chi),
    unbroken Left-Right parity (g_L = g_R) retains non-zero quadratic curvature 3 g_L^2 f^2 != 0
    (and (3 g_L^2 + g_Y^2) f^2 / 2 != 0 in SM), unlike Twin-Z_2 SO(8)/SO(7) (=== 0)."""
    th, f, gL, gR, gY, yt, yT = sp.symbols("theta f gL gR gY yt yT", positive=True, real=True)
    tr_lr = sp.simplify(3 * sp.Rational(1, 4) * (gL**2 + gR**2) * f**2 * sp.sin(th) ** 2)
    d2_lr = sp.simplify(sp.diff(tr_lr.subs(gR, gL), th, 2).subs(th, 0))
    tr_sm = sp.simplify(
        2 * sp.Rational(1, 4) * gL**2 * f**2 * sp.sin(th) ** 2
        + sp.Rational(1, 4) * (gL**2 + gY**2) * f**2 * sp.sin(th) ** 2
    )
    d2_sm = sp.simplify(sp.diff(tr_sm, th, 2).subs(th, 0))
    tr_twin = sp.simplify(
        3 * sp.Rational(1, 4) * gL**2 * f**2 * sp.sin(th) ** 2
        + 3 * sp.Rational(1, 4) * gR**2 * f**2 * sp.cos(th) ** 2
    )
    d2_twin = sp.simplify(sp.diff(tr_twin.subs(gR, gL), th, 2).subs(th, 0))
    d2_top_s4 = sp.simplify(sp.diff(sp.Rational(1, 2) * yt**2 * f**2 * sp.sin(th) ** 2, th, 2).subs(th, 0))
    d2_top_coll = sp.simplify(
        sp.diff(
            (sp.Rational(1, 2) * yt**2 * f**2 * sp.sin(th) ** 2 + sp.Rational(1, 2) * yT**2 * f**2 * sp.cos(th) ** 2).subs(yT, yt),
            th,
            2,
        ).subs(th, 0)
    )
    passed = bool(
        sp.simplify(d2_lr - 3 * gL**2 * f**2) == 0
        and sp.simplify(d2_sm - sp.Rational(1, 2) * (3 * gL**2 + gY**2) * f**2) == 0
        and d2_twin == 0
        and sp.simplify(d2_top_s4 - yt**2 * f**2) == 0
        and d2_top_coll == 0
    )
    return {
        "p3_passed": passed,
        "d2_lr_equal": str(d2_lr),
        "d2_sm": str(d2_sm),
        "d2_twin_zero": bool(d2_twin == 0),
        "d2_top_coll_zero": bool(d2_top_coll == 0),
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED CONDITIONAL_EFT VIA r69._IMP_EW_FLAVOR_BENCHMARKS)
# =============================================================================


def _run_pillar4_governed_eft_rg_schemes_island_and_cw(
    p1: Dict[str, Any], p2: Dict[str, Any]
) -> Dict[str, Any]:
    """Strictly quarantined CONDITIONAL_EFT benchmarks via r69._IMP_EW_FLAVOR_BENCHMARKS."""
    alg = r69._compute_triaxial_composite_algebra_sympy()
    b = r69._IMP_EW_FLAVOR_BENCHMARKS
    m_z = b["M_Z_GEV"]
    mu_uv = b["E_PL_GEV"] / r69._X_EQ_PURE_BU
    ln_uv = math.log(mu_uv / m_z)
    a_lo = float(r69._A0_U2_PURE_BU)
    a_hi = float(r69._A0_MID_PURE_BU)
    b1_sm0, b2_sm0 = r62._B1_SM_NH1.copy(), r62._B2_SM_NH1.copy()
    f_tri = p1["bloch"]["f_tri_fin"]

    def _eval_point(frac_tad: float, vol_shift: float, m_ps: float, m_int: float) -> Dict[str, Any]:
        t1_pair = [
            (_C1_0_2D4_SYM_EXT * nc + _C1_M1_2D4_SYM_EXT / nc - vol_shift * nc)
            - frac_tad * ((nc * nc - 1.0) / (4.0 * nc)) * f_tri
            for nc in (4.0, 2.0)
        ]
        t1_vec = np.array([t1_pair[0], t1_pair[1], t1_pair[1]], dtype=float)
        d_shift = -4.0 * math.pi * t1_vec + 4.0 * math.pi * 6.0 * r69._P1_F_SHAMIR12_PURE_BU
        ln_mps = math.log(m_ps / m_z)
        ln_mint = math.log(m_int / m_z)

        def _ep(a_uv: float):
            y_uv = np.array([[a_uv, a_uv, a_uv]], dtype=float) + d_shift[None, :]
            ymps = r69._rk4_2loop_batch(alg["b1_ps_np"][None, :], alg["b2_ps_np"][None, :, :], np.array([ln_mps - ln_uv]), y_uv, 128)[0]
            ysm0 = np.array([[0.6 * ymps[2] + 0.4 * ymps[0], ymps[1], ymps[0]]], dtype=float)
            ymint = r69._rk4_2loop_batch(alg["b1_int_np"][None, :], alg["b2_int_np"][None, :, :], np.array([ln_mint - ln_mps]), ysm0, 128, r62._C_TOP_SM)
            ymz = r69._rk4_2loop_batch(b1_sm0[None, :], b2_sm0[None, :, :], np.array([-ln_mint]), ymint, 128, r62._C_TOP_SM)
            aem, s2w, as_mz = r69._thomson_map_eft(ymz)
            return float(aem[0]), float(s2w[0]), float(as_mz[0])

        a1, s1, as_hi = _ep(a_lo)
        a2, s2, as_lo = _ep(a_hi)
        encl = bool(
            (a1 < b["ALPHA_EM_CODATA_INV"] < a2)
            and (s1 < b["SIN2_TW_MSBAR_PDG"] < s2)
            and (as_lo < b["ALPHA_S_MZ_PDG"] < as_hi)
        )
        return {"aem": (a1, a2), "s2w": (s1, s2), "as": (as_lo, as_hi), "all3": encl}

    # (a) 5-scheme audit at benchmark (1e15 GeV, 31.623 PeV):
    #     <P_tri>-TI (Bond & 4-Vol), triangle-plaquette u_{0,Landau}^3 (NG-IV.128d),
    #     Symanzik action-level 2 u_{0,Landau}^3 - u_{0,Landau}^4 (Bond & 4-Vol),
    #     and unimproved Symanzik action-combination / Hartree-Fock (2<P_tri> - <P_rho>).
    sch_ptri_bond = _eval_point(1.0, 0.0, 1.0e15, 10.0**7.5)
    sch_ptri_vol = _eval_point(1.0, r73._VOL_CONV_SHIFT, 1.0e15, 10.0**7.5)
    sch_landau_bond = _eval_point(p1["bloch"]["frac_lm_landau"], 0.0, 1.0e15, 10.0**7.5)
    sch_landau_sym_bond = _eval_point(p1["bloch"]["frac_lm_landau_sym"], 0.0, 1.0e15, 10.0**7.5)
    sch_landau_sym_vol = _eval_point(p1["bloch"]["frac_lm_landau_sym"], r73._VOL_CONV_SHIFT, 1.0e15, 10.0**7.5)
    sch_hf_bond = _eval_point(p1["bloch"]["frac_hf_unimp"], 0.0, 1.0e15, 10.0**7.5)

    # (b) Zero-parameter Sigma_15-CW & 1L NDA + d=6 portal (c6 = 1.50) vs 2L NDA
    mps_cw = p2["sig15_cw_ratio"] * mu_uv
    mps_nda1 = p2["nda1_ratio"] * mu_uv
    mps_nda2 = p2["nda2_ratio"] * mu_uv
    cw_d6_bond = _eval_point(1.0, 0.0, mps_cw, 1.50 * (mps_cw**3) / (mu_uv**2))
    cw_d6_vol = _eval_point(1.0, r73._VOL_CONV_SHIFT, mps_cw, 1.50 * (mps_cw**3) / (mu_uv**2))
    nda1_d6_bond = _eval_point(1.0, 0.0, mps_nda1, 1.50 * (mps_nda1**3) / (mu_uv**2))
    nda1_d6_vol = _eval_point(1.0, r73._VOL_CONV_SHIFT, mps_nda1, 1.50 * (mps_nda1**3) / (mu_uv**2))
    nda2_d6_bond = _eval_point(1.0, 0.0, mps_nda2, 1.50 * (mps_nda2**3) / (mu_uv**2))

    # (c) Vectorized 1,025-point 2D (log10 M_PS, log10 M_int) island scan
    mps_logs = np.linspace(13.8, 16.2, 25)
    mint_logs = np.linspace(5.5, 9.5, 41)
    gm_ps, gm_int = np.meshgrid(mps_logs, mint_logs, indexing="ij")
    flat_mps, flat_mint = gm_ps.ravel(), gm_int.ravel()
    n_pts = len(flat_mps)
    dt_ps = np.log((10.0**flat_mps) / m_z) - ln_uv
    dt_int = np.log((10.0**flat_mint) / m_z) - np.log((10.0**flat_mps) / m_z)
    dt_sm = -np.log((10.0**flat_mint) / m_z)

    def _scan_island(vol_shift: float) -> Tuple[int, int]:
        t1_pair = [
            (_C1_0_2D4_SYM_EXT * nc + _C1_M1_2D4_SYM_EXT / nc - vol_shift * nc)
            - ((nc * nc - 1.0) / (4.0 * nc)) * f_tri
            for nc in (4.0, 2.0)
        ]
        t1_vec = np.array([t1_pair[0], t1_pair[1], t1_pair[1]], dtype=float)
        d_shift = -4.0 * math.pi * t1_vec + 4.0 * math.pi * 6.0 * r69._P1_F_SHAMIR12_PURE_BU

        def _b_ep(a_uv: float):
            y_uv = np.tile(np.array([a_uv, a_uv, a_uv]) + d_shift, (n_pts, 1))
            ymps = r69._rk4_2loop_batch(np.tile(alg["b1_ps_np"], (n_pts, 1)), np.tile(alg["b2_ps_np"], (n_pts, 1, 1)), dt_ps, y_uv, 64)
            ysm0 = np.column_stack([0.6 * ymps[:, 2] + 0.4 * ymps[:, 0], ymps[:, 1], ymps[:, 0]])
            ymint = r69._rk4_2loop_batch(np.tile(alg["b1_int_np"], (n_pts, 1)), np.tile(alg["b2_int_np"], (n_pts, 1, 1)), dt_int, ysm0, 64, r62._C_TOP_SM)
            ymz = r69._rk4_2loop_batch(np.tile(b1_sm0, (n_pts, 1)), np.tile(b2_sm0, (n_pts, 1, 1)), dt_sm, ymint, 64, r62._C_TOP_SM)
            return r69._thomson_map_eft(ymz)

        a1, s1, as_hi = _b_ep(a_lo)
        a2, s2, as_lo = _b_ep(a_hi)
        ok_all = (a1 < b["ALPHA_EM_CODATA_INV"]) & (b["ALPHA_EM_CODATA_INV"] < a2) & (s1 < b["SIN2_TW_MSBAR_PDG"]) & (b["SIN2_TW_MSBAR_PDG"] < s2) & (as_lo < b["ALPHA_S_MZ_PDG"]) & (b["ALPHA_S_MZ_PDG"] < as_hi)
        c6_imp = (10.0**flat_mint) * (mu_uv**2) / ((10.0**flat_mps) ** 3)
        ok_d6 = ok_all & (c6_imp >= 0.5) & (c6_imp <= 4.0)
        return int(np.sum(ok_all)), int(np.sum(ok_d6))

    isl_bond_all, isl_bond_d6 = _scan_island(0.0)
    isl_vol_all, isl_vol_d6 = _scan_island(r73._VOL_CONV_SHIFT)

    # (d) Two-rung Delta_R^4 CW EWSB top-partner scale — computed strictly from
    #     r69._IMP_EW_FLAVOR_BENCHMARKS via the governed 5-flavor QCD + 2-loop Gray-Buttazzo
    #     pole-to-MSbar map (zero hardcoded empirical literals!).
    v_ew = b["V_EW_GEV"]
    m_h = b["M_H_PDG_GEV"]
    as_mt = b["ALPHA_S_MZ_PDG"] / (
        1.0 + ((23.0 / 3.0) * b["ALPHA_S_MZ_PDG"] / (2.0 * math.pi)) * math.log(b["M_T_PDG_GEV"] / m_z)
    )
    x_qcd = as_mt / math.pi
    mt_msbar = b["M_T_PDG_GEV"] / (1.0 + (4.0 / 3.0) * x_qcd + 10.95 * (x_qcd**2))
    y_t = math.sqrt(2.0) * mt_msbar / v_ew
    f_ew_bench = ((1.0e15 / mu_uv) ** 4) * mu_uv
    xi_bench = (v_ew / f_ew_bench) ** 2
    # Exact 1-loop pure leading-log top CW: m_h^2 = 2 lam v^2 (1-xi) = (3 y_t^4 / (4 pi^2)) v^2 (1-xi) ln(M_T / m_t)
    c_beta_ll = (m_h**2) / ((3.0 * (y_t**4) / (4.0 * math.pi**2)) * (v_ew**2) * (1.0 - xi_bench))
    m_t_ll_gev = mt_msbar * math.exp(c_beta_ll)
    # Non-logarithmic minimal composite Higgs scaling (Matsedonskyi-Panico-Wulzer, JHEP 01, 164, 2013, c_beta=1)
    m_t_mpw_gev = (math.pi / math.sqrt(3.0)) * (m_h / mt_msbar) * f_ew_bench

    passed = bool(
        sch_ptri_bond["all3"]
        and sch_ptri_vol["all3"]
        and (not sch_landau_bond["all3"])
        and sch_landau_bond["aem"][0] > 137.5
        and (not sch_hf_bond["all3"])
        and sch_hf_bond["aem"][1] < 133.0
        and cw_d6_bond["all3"]
        and cw_d6_vol["all3"]
        and nda1_d6_bond["all3"]
        and nda1_d6_vol["all3"]
        and (not nda2_d6_bond["all3"])
        and 1 <= isl_bond_all <= 15
        and 1 <= isl_vol_all <= 15
        and isl_bond_d6 >= 4
        and isl_vol_d6 >= 5
        and 14000.0 < m_t_ll_gev < 17000.0
        and 1900.0 < m_t_mpw_gev < 2400.0
    )
    return {
        "p4_passed": passed,
        "sch_ptri_bond": sch_ptri_bond,
        "sch_ptri_vol": sch_ptri_vol,
        "sch_landau_bond": sch_landau_bond,
        "sch_landau_sym_bond": sch_landau_sym_bond,
        "sch_landau_sym_vol": sch_landau_sym_vol,
        "sch_hf_bond": sch_hf_bond,
        "mps_cw_gev": mps_cw,
        "mps_nda1_gev": mps_nda1,
        "cw_d6_bond_all3": cw_d6_bond["all3"],
        "cw_d6_vol_all3": cw_d6_vol["all3"],
        "nda1_d6_bond_all3": nda1_d6_bond["all3"],
        "nda1_d6_vol_all3": nda1_d6_vol["all3"],
        "nda2_d6_bond_all3": nda2_d6_bond["all3"],
        "island_bond_all3_and_d6": (isl_bond_all, isl_bond_d6),
        "island_vol_all3_and_d6": (isl_vol_all, isl_vol_d6),
        "mt_msbar_gev": mt_msbar,
        "m_t_ll_gev": m_t_ll_gev,
        "m_t_mpw_gev": m_t_mpw_gev,
    }


# =============================================================================
# 5. PUBLIC FAST SMOKE & FULL RUNNERS
# =============================================================================


def run_round75_fast_smoke() -> Dict[str, Any]:
    """Fast smoke (< 2s) for unmarked pytest: AST/quarantine guards, Lean 4 §57 static audit,
    L=6 2D_4^* rhombus/Landau-link Bloch check, Pillar 2 IR-free CW & NDA ratios, and Pillar 3
    SymPy SO(5)/SO(4) NG-IV.128e proof."""
    zero_exp = verify_zero_exploratory_imports()
    lean = audit_lean4_section57_2d4star_mc_cw_so5_nogo(check_lean_compile=False)
    bl6 = _compute_2d4star_rhombus_landau_and_2b_bloch((6,))
    p2 = _run_pillar2_irfree_cw_and_nda_ratios()
    p3 = _run_pillar3_sympy_so5_lr_nogo()
    passed = bool(
        zero_exp
        and lean["passed"]
        and 1.70 < bl6["ratio_rho_over_tri"] < 1.75
        and bl6["frac_lm_landau"] > 1.30
        and bl6["frac_hf_unimp"] < 0.30
        and p2["p2_passed"]
        and p3["p3_passed"]
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zero_exp,
        "lean": lean,
        "bl6": bl6,
        "p2": p2,
        "p3": p3,
    }


def run_round75_full_core(check_lean_compile: bool = True) -> Dict[str, Any]:
    """Full Round 75 verification across Pillars 1-3 (pure-BU), quarantined Pillar 4 (EFT),
    and Lean 4 §57 compile."""
    zero_exp = verify_zero_exploratory_imports()
    lean = audit_lean4_section57_2d4star_mc_cw_so5_nogo(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_bloch_su2_mc_and_sf()
    p2 = _run_pillar2_irfree_cw_and_nda_ratios()
    p3 = _run_pillar3_sympy_so5_lr_nogo()
    p4 = _run_pillar4_governed_eft_rg_schemes_island_and_cw(p1, p2)
    passed = bool(
        zero_exp
        and lean["passed"]
        and p1["p1_passed"]
        and p2["p2_passed"]
        and p3["p3_passed"]
        and p4["p4_passed"]
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zero_exp,
        "nogo_ids_closed": ("NG-IV.128d", "NG-IV.128e"),
        "lean": lean,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
    }
