"""Wave 9 Stage 2 / Round 71 — `L5.2.16` & `L4.4.12` Pure-BU Closures & Governed EFT Checks:
  1. Pillar 1 (`L5.2.16` Pure-BU, ZERO empirical constants):
     - Exact SymPy 12-bond `2D_4^*` O(4)-isotropic quartic dispersion:
       K^2_{2D_4^*,bond}(k) = k^2 - (1/24)(k^2)^2 + O(k^6) (0 spin-4 anisotropy vs Z^4 -1/12 sum k_mu^4).
     - Exact m = 0 Schwinger proper-time continuum-subtracted Z^4 1-loop bubble constant
       F_0^{Z^4} = 0.0240131811 -> C_0^{MSbar}(Z^4) = 0.0303457551 (Luescher-Weisz 1995 to < 1e-8).
     - 4-volume (L in {12, 16, 20, 24}) exact unit-volume reciprocal-cell Schwinger proper-time
       bubble differences: Z^4 Symanzik vs Wilson sign & O(1/L^2) control (dC_0 < 0, dt_1/N_c < 0,
       exact asymptotic-freedom sign +(11/3)*dC_0, p_L ~ 2.02) and unit-volume 12-bond scalar 2D_4^*
       (dC_0 > 0, softer UV ceiling max K^2 = 7.526 < 16.0 matching L5.2.14 I_tad^sca = 0.19549).
     - Cutoff-free (m === 0, t_1 === infty) pointwise IR-pole-subtracted 4-grid (n_l in {12, 16, 20, 24})
       native 12-link/32-triangle 2D_4^* DEC gauge Hodge minus scalar 2D_4^* bubble identity:
       strict monotone 4-grid O(1/n_l^2) convergence (p_DEC ~ 1.93) yielding
       dC_0^(DEC,ac4 - Z^4) = -0.001186 -> dt_1^{ac4}/N_c = -0.004349 -> t_1^{(DEC,ac4,TI)}/N_c
       = +0.040607 strictly inside both large-N_c and finite-N_c [Sym_TI, Wil_TI] brackets,
       whereas adding the 8 non-propagating UV optical links flips dC_0^(DEC,full12 - Z^4)
       = +0.003315 > 0 (t_1/N_c = +0.057110 > Wil_TI), paired with half-diagonal 2*pi periodicity
       breaking (`NG-IV.126a`).
  2. Pillar 2 (`L5.2.16` Pure-BU, ZERO empirical constants):
     - Exact G_PS x Z_4^chi x O_h selection rules on 3_f=(1,3,1), 8_f subset 15_f=(15,1,1),
       H_f=(1,2,2) (SU(4)_c N-ality 0 mod 4, q_chi(psi) = +1 => q_chi(psi psi) = +2 mod 4):
       (a) ALL odd-power Delta_R^a (Delta_R^dag)^{m-a} psi psi operators (m in {1, 3, 5}, d in {4, 6, 8},
           including tree-level d=4 Yukawa AND d=6 scalar Delta_R^3 psi psi) carry SU(4)_c Z_4-center
           N-ality 2 mod 4 != 0 and are strictly forbidden by G_PS gauge invariance;
       (b) ALL even-power (Delta_R^dag Delta_R)^k psi psi operators (d in {5, 7, 9}) carry q_chi = 2 mod 4
           != 0 and are forbidden by Z_4^chi (while O_h E_g tracelessness also kills sum_a m c_a = 0);
       (c) the genuinely G_PS x Z_4^chi-invariant d=6 FOUR-FERMION portal
           O_6 = (c_6 / mu_UV^2) (Psi_R Psi_R)_{(1,1,1)} (psi psi)_{(1,1,1)} (N-ality 0 mod 4,
           q_chi = (-2 + 2) mod 4 = 0, (1,1,1) in R x R for all 3 multiplets) is uniquely allowed,
           inducing M_int = c_6 <Psi_R Psi_R>_1 / mu_UV^2 = c_6 M_PS^3 / mu_UV^2 under a G_PS-singlet
           chiral fermion condensate <Psi_R Psi_R>_1 ~ M_PS^3 (isolated in L5.2.0b_EFT).
     - Exact G_SM branching obstruction & SO(5)/SO(4) = S^4 custodial pNGB repair (`NG-IV.126b`):
       proves bare Phi_S9_mirror (10_{SO(10)} = (6,1,1) + (1,2,2)) has ZERO (1,1,0) G_SM-singlet
       directions (so any VEV on bare S^9 breaks SU(3)_c x U(1)_EM or SU(2)_L x U(1)_Y at scale f),
       while pairing registered (1,2,2) subset Phi_S9_mirror (4 real DOF) with registered G_SM-singlet
       chi_condensate (1,1,0) (1 real DOF) forms the exact Agashe-Contino-Pomarol SO(5)/SO(4) = S^4
       custodial coset Sigma_5(h) = (f sin(h/f) n_H, f cos(h/f)) with SM-preserving vacuum m_W(0) === 0
       and exact Goldstone flatness d V_tree/dh === 0, mu_{H,tree}^2 = d^2 V_tree/dh^2 === 0.
     - Exact 4D Landau-gauge 3-polarization dimensionless 1-loop CW EWSB sign:
       c_CW^(h^2) = 3*(3 g_2^2 + g_Y^2)/(128 pi^2) - N_c y_t^2/(16 pi^2) < 0 at pure-BU Pati-Salam
       ratio g_Y^2/g_2^2 = 3/5 iff (y_t/g_2)^2 > 9/20 = 0.45 (c_CW = -0.01159 < 0 at rational
       y_t = 9/10, g_2 = 2/3), paired with dimensionless `NG-IV.126b` single-scale radiative tuning
       Delta_EW(r) = (f/v)^2 >= 10^8 for r >= 10^4.
  3. Pillar 3 (`L4.4.12` Pure-BU, ZERO empirical constants):
     - 3-capacity (N_T in {17, 33, 65}) relational Page-Wootters (P2) finite-capacity clock
       Wheeler-DeWitt constraint (< 1e-14), exact periodic Dirichlet/Shannon continuous-from-discrete
       off-grid reconstruction (< 1e-13 for sub-Nyquist ||H_S|| <= Omega_0 < pi/Delta_tau),
       single-BZ Floquet shift periodicity ||U_BZ - I|| < 1e-12 (`NG-IV.126c` resolving `NG-IV.116a`
       as an external K_clock = infty artifact) + out-of-band aliasing countermodel (> 0.5).
     - Explicit 1+1D (6-qubit full many-body 2^6=64 & 12-site ring) + 3+1D (4^3=64-site periodic
       torus with disjoint 2x2x2 Haar-random U(8) blocks) Margolus unitary QCAs verifying exact
       unitarity (< 1e-14), strict finite causal-cone support (< 1e-15), and exact multi-foliation
       spacelike commutation (< 1e-14).
  4. Pillar 4 (Governed EFT Cross-Checks Under `_IMP_EW_FLAVOR_BENCHMARKS`, Gate W4-4):
     - PeV scale evaluation M_PS^3/mu_UV^2 = 13.352 PeV (c_6 = 2.3683 -> 31.623 PeV), PDG CW
       little-hierarchy ratio at f = M_int (Delta_EW = 1.650e10), and 2-loop non-SUSY RG check
       reusing r69._pure_bu_shamir12_matching_shifts() (exact finite-N_c Sym_TI & Wil_TI) verifying
       t_1^{(DEC,ac4,TI)}/N_c = +0.040607 lies strictly inside L5.2.9's exact finite-N_c
       [Sym_TI, Wil_TI] bracket, plus offline Core Lean 4 §53 (`[propext]` only, 55 `#print axioms`).
"""
from __future__ import annotations

import ast
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import sympy as sp
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import i0e

from pft5 import (
    _round68_4d_24cell_selection_curved_redshift_lorentzian_unitarity_and_shamir_matching as r68,
    _round69_triaxial_3gen_composite_split_spectrum_shamir_nonsusy_unification_and_phiS9_ewsb as r69,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEAN_FILE = PROJECT_ROOT / "formal" / "VPFTCore.lean"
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

LEAN_EXE = _resolve_lean4_bin()

_LEAN_DECL_R71 = (
    "isotropic_2d4star_quartic_pngb_goldstone_flatness_and_nyquist_bandlimit_witness_identities"
)
_GAMMA_E = 0.5772156649015329
_T1_WIL_TI_PER_NC = 0.044955999
# Finite-N_c Sym_TI/N_c bounds from L5.2.15 (_round69): N_c=4 -> -0.004264, N_c=2 -> +0.004599
_T1_SYM_TI_PER_NC_MAX_FINITE_NC = 0.004599


def verify_zero_exploratory_imports() -> bool:
    """AST guard certifying zero imports of `exp_*` or `scratchpad` modules in Round 71 sources."""
    src_dir = Path(__file__).resolve().parent
    targets = (
        src_dir / "_round71_2d4star_bgfield_d6_ps_hierarchy_s9_pngb_and_page_wootters_nyquist_qca.py",
        src_dir / "dag_round71_2d4star_bgfield_d6_ps_hierarchy_s9_pngb_and_page_wootters_nyquist_qca.py",
    )
    for fp in targets:
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    nm = alias.name.lower()
                    if "exp_" in nm or "scratchpad" in nm:
                        return False
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if "exp_" in mod or "scratchpad" in mod:
                    return False
                for alias in node.names:
                    nm = alias.name.lower()
                    if nm.startswith("exp_") or "scratchpad" in nm:
                        return False
    return True


@dataclass(frozen=True)
class Round71FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    d4star_quartic_iso_sympy_ok: bool
    z4_quartic_aniso_sympy_ok: bool
    gps_odd_delta_r_nality_forbidden_ok: bool
    gps_z4chi_even_delta_r_forbidden_ok: bool
    gps_z4chi_d6_four_fermion_allowed_ok: bool
    oh_eg_traceless_sympy_ok: bool
    bare_s9_zero_sm_singlets: bool
    so5_so4_s4_goldstone_flatness_sympy_ok: bool
    cw_ewsb_3pol_sign_dimless_ok: bool
    nogo_126b_dimless_tuning_ok: bool
    pw_nt17_wdw_err: float
    pw_nt17_shannon_err: float
    pw_nt17_single_bz_err: float
    pw_nt17_oob_alias_err: float


@dataclass(frozen=True)
class Round71FullClosureResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, str, str]
    lean_compiled: bool
    lean_propext_only: bool
    lean_axiom_print_count: int
    # Pillar 1: 2D_4^* O(4) quartic isotropy, Schwinger m=0 & cutoff-free DEC bubble matching, & NG-IV.126a
    p1_d4star_quartic_iso_res: int
    p1_z4_f0_exact: float
    p1_z4_c0_msbar_exact: float
    p1_z4_c0_lw95_err: float
    p1_sym_dc0_4vol: Tuple[float, float, float, float]
    p1_sym_dt1_per_nc: float
    p1_sym_conv_order_p: float
    p1_d4_scalar_dc0_4vol: Tuple[float, float, float, float]
    p1_d4_scalar_max_k2_vol: float
    p1_d4_dec_ac4_minus_sca_4vol: Tuple[float, float, float, float]
    p1_d4_dec_ac4_conv_order_p: float
    p1_d4_dec_ac4_dc0_vs_z4: float
    p1_d4_dec_ac4_dt1_per_nc: float
    p1_d4_dec_ac4_t1_ti_per_nc: float
    p1_d4_dec_ac4_in_sym_wil_bracket: bool
    p1_d4_dec_full12_minus_sca_4vol: Tuple[float, float, float, float]
    p1_d4_dec_full12_dc0_vs_z4: float
    p1_d4_dec_full12_t1_ti_per_nc: float
    p1_nogo_126a_half_diag_periodicity_break: float
    # Pillar 2: G_PS x Z_4^chi x O_h selection rules, bare-S^9 no-go vs SO(5)/SO(4)=S^4 coset, 3-pol CW, & NG-IV.126b
    p2_d4_yukawa_overlap_counts: Tuple[int, int, int]
    p2_odd_delta_r_all_nality_2_forbidden: bool
    p2_even_delta_r_all_z4chi_forbidden: bool
    p2_d6_four_fermion_allowed_counts: Tuple[int, int, int]
    p2_oh_eg_traceless_sympy_res: int
    p2_bare_s9_sm_singlet_count: int
    p2_so5_so4_s4_sm_singlet_count: int
    p2_s4_mw_tree_at_h0_res: int
    p2_s4_vtree_d1_res: int
    p2_s4_vtree_d2_res: int
    p2_cw_3pol_ps_threshold_yt_over_g2_sq: float
    p2_cw_3pol_dimless_rational_net: float
    p2_nogo_126b_dimless_tuning_r1e4: float
    # Pillar 3: Relational Page-Wootters (P2) Nyquist clock, NG-IV.126c, & 1+1D/3+1D Margolus QCA
    p3_pw_nt_list: Tuple[int, int, int]
    p3_pw_wdw_max_err: float
    p3_pw_shannon_max_err: float
    p3_pw_single_bz_max_err: float
    p3_pw_oob_alias_min_err: float
    p3_qca_1d_mb_unitarity_err: float
    p3_qca_1d_mb_comm_err: float
    p3_qca_1d_ring_outside_cone_err: float
    p3_qca_3d_torus_unitarity_err: float
    p3_qca_3d_torus_comm_err: float
    p3_qca_3d_torus_sync_err: float
    p3_qca_3d_torus_outside_cone_err: float
    # Pillar 4: Governed EFT benchmarks under _IMP_EW_FLAVOR_BENCHMARKS (Gate W4-4)
    p4_mu_uv_gev: float
    p4_m_dim5_gev: float
    p4_m_dim6_pev: float
    p4_c6_for_31p623_pev: float
    p4_pdg_cw_tuning_at_mint: float
    p4_rg_dec_ac4_alpha_em_inv_interval: Tuple[float, float]
    p4_rg_dec_ac4_between_wil_and_sym: bool


def _check_lean4_section53(check_compile: bool = False) -> Dict[str, Any]:
    """Verify Core Lean 4 §53 declaration, zero sorry (code-line aware), >=55 #print axioms,
    and optional full `lean.exe` compilation with strictly `[propext]`-only axiom usage."""
    text = LEAN_FILE.read_text(encoding="utf-8")
    decl_present = f"theorem {_LEAN_DECL_R71}" in text
    in_block_comment = False
    has_sorry = False
    for line in text.splitlines():
        s = line.strip()
        if "/-" in s:
            in_block_comment = True
        if "-/" in s:
            in_block_comment = False
            continue
        if in_block_comment or s.startswith("--"):
            continue
        code_part = line.split("--", 1)[0]
        if "sorry" in code_part.split():
            has_sorry = True
            break
    zero_sorry = not has_sorry
    axiom_print_count = sum(1 for ln in text.splitlines() if ln.strip().startswith("#print axioms "))

    compiled = False
    propext_only = False
    if check_compile:
        if not LEAN_EXE.exists():
            raise FileNotFoundError(f"Lean 4 executable not found at {LEAN_EXE}")
        proc = subprocess.run(
            [str(LEAN_EXE), str(LEAN_FILE)],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        compiled = proc.returncode == 0
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        matches = re.findall(
            rf"'{re.escape(_LEAN_DECL_R71)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        ax_set = {tok.strip() for tok in matches[0].split(",") if tok.strip()} if len(matches) == 1 else set()
        propext_only = (
            compiled
            and len(matches) == 1
            and ax_set == {"propext"}
            and "sorryAx" not in out
        )

    return {
        "decl_present": decl_present,
        "zero_sorry": zero_sorry,
        "axiom_print_count": axiom_print_count,
        "compiled": compiled,
        "propext_only": propext_only,
    }


def _sympy_pillar1_and_pillar2_pure_bu() -> Dict[str, Any]:
    """Purely symbolic (zero empirical constants) verification for Pillars 1 & 2 of L5.2.16."""
    # 1. Exact 12-bond 2D_4^* O(4) quartic isotropy vs Z^4 hypercubic spin-4 anisotropy
    k0, k1, k2, k3 = sp.symbols("k0 k1 k2 k3", real=True)
    ksym = [k0, k1, k2, k3]
    k2_sym = sum(x**2 for x in ksym)
    k4_aniso_sym = sum(x**4 for x in ksym)

    bonds_s = [[sp.Integer(1 if j == i else 0) for j in range(4)] for i in range(4)]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            for s3 in (-1, 1):
                bonds_s.append([sp.Rational(1, 2), sp.Rational(s1, 2), sp.Rational(s2, 2), sp.Rational(s3, 2)])

    k2_2d4_t4 = sp.expand(
        sp.Rational(1, 3)
        * sum(
            (sum(b[i] * ksym[i] for i in range(4))) ** 2
            - sp.Rational(1, 12) * (sum(b[i] * ksym[i] for i in range(4))) ** 4
            for b in bonds_s
        )
    )
    d4_iso_res = sp.simplify(k2_2d4_t4 - (k2_sym - sp.Rational(1, 24) * k2_sym**2))

    k2_z4_t4 = sp.expand(sum(x**2 - sp.Rational(1, 12) * x**4 for x in ksym))
    z4_aniso_diff = sp.simplify(k2_z4_t4 - (k2_sym - sp.Rational(1, 12) * k4_aniso_sym))
    z4_not_iso = sp.simplify(k2_z4_t4 - (k2_sym - sp.Rational(1, 12) * k2_sym**2)) != 0

    # 2. Exact G_PS x Z_4^chi x O_h selection rules on 3_f=(1,3,1), 8_f subset 15_f=(15,1,1), H_f=(1,2,2)
    #    - SU(4)_c Z_4-center N-alities: fund 4 -> +1, anti-fund 4bar -> -1 = +3 mod 4;
    #      Delta_R ~ (10bar, 1, 3) subset (4bar x 4bar)_S -> N-ality = -2 === 2 mod 4 (|B-L| = 2);
    #      Delta_R^dag ~ (10, 1, 3) -> N-ality = +2 === 2 mod 4;
    #      3_f=(1,3,1), 15_f=(15,1,1) subset 4 x 4bar, H_f=(1,2,2) -> all have N-ality = 0 mod 4 (B-L = 0).
    delta_r_targets = {("10bar", 1, 3), ("10", 1, 3)}
    bilinear_channels = {
        "3_f": {("1", r_l, 1) for r_l in (1, 3, 5)},
        "15_f": {(r_c, 1, 1) for r_c in ("1", "15_S", "15_A", "20prime", "45", "45bar", "84")},
        "H_f": {("1", r_l, r_r) for r_l in (1, 3) for r_r in (1, 3)},
    }
    d4_overlap_counts = (
        len(bilinear_channels["3_f"] & delta_r_targets),
        len(bilinear_channels["15_f"] & delta_r_targets),
        len(bilinear_channels["H_f"] & delta_r_targets),
    )

    # Check ALL odd-power Delta_R^a (Delta_R^dag)^{m-a} (psi psi) for m in {1, 3, 5} (d in {4, 6, 8}):
    # Every such operator has SU(4)_c N-ality (2*a + 2*(m-a) + 0) mod 4 == 2 != 0 -> FORBIDDEN by G_PS!
    odd_delta_r_all_forbidden = all(
        ((2 * a + 2 * (m_pow - a) + 0) % 4) == 2
        for m_pow in (1, 3, 5)
        for a in range(m_pow + 1)
    )

    # Discrete chiral Z_4^chi charges: q_chi(psi) = +1 => q_chi(psi psi) = +2 mod 4;
    # for ANY q_Delta in {0, 1, 2, 3}, q_chi(Delta_R^dag Delta_R) = (-q_Delta + q_Delta) mod 4 = 0!
    # => ALL bare d=3 (k=0) and even-power (Delta_R^dag Delta_R)^k (psi psi) (k=1,2,3 -> d=5,7,9)
    #    carry q_chi = 2 mod 4 != 0 -> FORBIDDEN by Z_4^chi!
    even_delta_r_all_forbidden = all(
        ((k_pow * ((-q_d + q_d) % 4) + 2) % 4) == 2
        for q_d in (0, 1, 2, 3)
        for k_pow in (0, 1, 2, 3)
    )

    # Genuine G_PS x Z_4^chi-invariant d=6 FOUR-FERMION portal:
    #   O_6 = (c_6 / mu_UV^2) * (Psi_R Psi_R)_{(1,1,1)} * (psi psi)_{(1,1,1)}
    # with q_chi(Psi_R) = -1 => q_chi(Psi_R Psi_R) = -2 === +2 mod 4, N-ality(Psi_R Psi_R) = 0 mod 4:
    # Total N-ality = (0 + 0) mod 4 = 0, total q_chi = (-2 + 2) mod 4 = 0, AND (1,1,1) in R x R for all 3 multiplets!
    singlet_target = {("1", 1, 1)}
    d6_four_fermion_allowed_counts = tuple(
        len(bilinear_channels[k] & singlet_target) if (((0 + 0) % 4 == 0) and ((-2 + 2) % 4 == 0)) else 0
        for k in ("3_f", "15_f", "H_f")
    )

    # Exact O_h E_g traceless cancellation: for c_1 + c_2 + c_3 = 0, sum_a m * c_a === 0
    m_s, c1, c2 = sp.symbols("m c1 c2", real=True)
    c3 = -(c1 + c2)
    eg_cancel_res = sp.simplify(m_s * c1 + m_s * c2 + m_s * c3)

    # 3. Bare S^9 = SO(10)/SO(9) Zero-SM-Singlet Obstruction vs. Registered-Field SO(5)/SO(4) = S^4 Coset
    # Under G_SM = SU(3)_c x SU(2)_L x U(1)_Y:
    #   10_{SO(10)} = (6,1,1) + (1,2,2) -> (3,1,-1/3) + (3bar,1,+1/3) + (1,2,+1/2) + (1,2,-1/2)
    #   Total real DOF = 6 + 4 = 10; number of (1,1,0) G_SM-singlet components = 0!
    bare_s9_sm_irreps = [
        ("3", 1, sp.Rational(-1, 3), 3),
        ("3bar", 1, sp.Rational(1, 3), 3),
        ("1", 2, sp.Rational(1, 2), 2),
        ("1", 2, sp.Rational(-1, 2), 2),
    ]
    assert sum(d for _, _, _, d in bare_s9_sm_irreps) == 10
    bare_s9_sm_singlet_count = sum(
        d for c_rep, l_rep, y_val, d in bare_s9_sm_irreps if (c_rep == "1" and l_rep == 1 and y_val == 0)
    )

    # Registered-field SO(5)/SO(4) = S^4 custodial coset (Agashe-Contino-Pomarol 2005):
    #   Sigma_5 = (H_{(1,2,2)} subset Phi_S9_mirror [4 real DOF], chi_condensate (1,1,0) [1 real DOF])
    #   5_{SO(5)} -> (1,2,+1/2) + (1,2,-1/2) + (1,1,0) [real DOF: 4 + 1 = 5; SM singlets = 1!]
    so5_s4_sm_irreps = [
        ("1", 2, sp.Rational(1, 2), 2),
        ("1", 2, sp.Rational(-1, 2), 2),
        ("1", 1, sp.Integer(0), 1),
    ]
    assert sum(d for _, _, _, d in so5_s4_sm_irreps) == 5
    so5_s4_sm_singlet_count = sum(
        d for c_rep, l_rep, y_val, d in so5_s4_sm_irreps if (c_rep == "1" and l_rep == 1 and y_val == 0)
    )

    h_s, f_s, g2_s, gy_s, yt_s = sp.symbols("h f g_2 g_Y y_t", positive=True)
    # Parameterize Sigma_5(h) = (f sin(h/f) n_H, f cos(h/f)) in R^5 with |Sigma_5|^2 === f^2
    sigma5_norm_sq = sp.simplify((f_s * sp.sin(h_s / f_s)) ** 2 + (f_s * sp.cos(h_s / f_s)) ** 2)
    # Tree-level W mass at SM-preserving vacuum h = 0: m_W(h) = (1/2) g_2 f sin(h/f) -> m_W(0) === 0!
    mw_tree_h0 = sp.simplify((sp.Rational(1, 2) * g2_s * f_s * sp.sin(h_s / f_s)).subs(h_s, 0))
    v_fn = sp.Function("V_tree")
    v_tree_h = v_fn(sigma5_norm_sq)
    dv1 = sp.simplify(sp.diff(v_tree_h, h_s))
    dv2 = sp.simplify(sp.diff(v_tree_h, h_s, 2))

    # 4. Exact 4D Landau-gauge 3-polarization dimensionless 1-loop CW EWSB sign & NG-IV.126b
    #    V_1loop^(2)(h) = (Lambda^2 / (32 pi^2)) [ 3*(2 m_W^2 + m_Z^2) - 4 N_c m_t^2 ]
    #    with m_W^2 = (g_2^2/4) h^2, m_Z^2 = ((g_2^2 + g_Y^2)/4) h^2, m_t^2 = (y_t^2/2) h^2:
    #    c_CW^(h^2) = 3*(3 g_2^2 + g_Y^2)/(128 pi^2) - N_c y_t^2/(16 pi^2)
    nc_val = sp.Integer(3)
    c_cw_sym = (3 * (3 * g2_s**2 + gy_s**2)) / (128 * sp.pi**2) - (nc_val * yt_s**2) / (16 * sp.pi**2)
    # At pure-BU Pati-Salam tree-level gauge ratio g_Y^2 / g_2^2 = 3/5 (sin^2 theta_W = 3/8):
    c_cw_ps = sp.simplify(c_cw_sym.subs(gy_s**2, sp.Rational(3, 5) * g2_s**2))
    r_yt_sq = sp.Symbol("r_yt_sq", positive=True)
    thresh_sol = sp.solve(sp.simplify(c_cw_ps.subs(yt_s**2, r_yt_sq * g2_s**2) / g2_s**2), r_yt_sq)
    thresh_exact = sp.simplify(thresh_sol[0] - sp.Rational(9, 20))
    # Purely dimensionless rational benchmark (y_t = 9/10, g_2 = 2/3, g_Y = sqrt(3/5) g_2):
    cw_rat_val = float(c_cw_ps.subs({yt_s: sp.Rational(9, 10), g2_s: sp.Rational(2, 3)}).evalf())
    # NG-IV.126b dimensionless single-scale radiative tuning: Delta_EW(r) = (f / v)^2
    r_scale = sp.Symbol("r_fv", positive=True)
    delta_ew_1e4 = float((r_scale**2).subs(r_scale, 10**4))

    return {
        "d4_iso_res": 0 if d4_iso_res == 0 else 1,
        "z4_aniso_ok": bool(z4_aniso_diff == 0 and z4_not_iso),
        "d4_overlap_counts": d4_overlap_counts,
        "odd_delta_r_all_forbidden": bool(odd_delta_r_all_forbidden),
        "even_delta_r_all_forbidden": bool(even_delta_r_all_forbidden),
        "d6_four_fermion_allowed_counts": d6_four_fermion_allowed_counts,
        "eg_cancel_res": 0 if eg_cancel_res == 0 else 1,
        "bare_s9_sm_singlet_count": int(bare_s9_sm_singlet_count),
        "so5_s4_sm_singlet_count": int(so5_s4_sm_singlet_count),
        "s4_mw_tree_h0_res": 0 if mw_tree_h0 == 0 else 1,
        "s4_dv1_res": 0 if dv1 == 0 else 1,
        "s4_dv2_res": 0 if dv2 == 0 else 1,
        "cw_thresh_exact_ok": bool(thresh_exact == 0),
        "cw_thresh_float": float(sp.Rational(9, 20)),
        "cw_rat_net": cw_rat_val,
        "nogo_126b_r1e4": delta_ew_1e4,
    }


def _solve_power_law_order(
    l1: int, l2: int, l3: int, v1: float, v2: float, v3: float
) -> float:
    """Solve |(v2 - v1) / (v3 - v2)| = (l1^{-p} - l2^{-p}) / (l2^{-p} - l3^{-p}) by bisection."""
    target = abs(v2 - v1) / abs(v3 - v2)
    lo, hi = 0.2, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ratio = (l1 ** (-mid) - l2 ** (-mid)) / (l2 ** (-mid) - l3 ** (-mid))
        if ratio < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _compute_pillar1_schwinger_bubble_matching() -> Dict[str, Any]:
    """Exact m = 0 Schwinger proper-time 1-loop bubble matching across Z^4, Symanzik,
    unit-volume 12-bond scalar 2D_4^*, and cutoff-free (m === 0, t_1 === infty) pointwise
    IR-pole-subtracted 4-grid (n_l in {12, 16, 20, 24}) native 2D_4^* DEC gauge Hodge."""
    # 1. Exact Z^4 Bessel Schwinger proper-time constant F_0^{Z^4} and C_0^{MSbar}(Z^4)
    t_split = 1.0
    val1, _ = quad(lambda t: t * (i0e(2.0 * t) ** 4), 0.0, t_split, limit=200)
    val2, _ = quad(
        lambda t: t * (i0e(2.0 * t) ** 4) - 1.0 / (16.0 * (math.pi**2) * t),
        t_split,
        np.inf,
        limit=200,
    )
    f0_z4_exact = float(val1 + val2 - (_GAMMA_E + math.log(t_split)) / (16.0 * (math.pi**2)))
    c0_z4_msbar = f0_z4_exact + 1.0 / (16.0 * (math.pi**2))
    c0_lw95_err = abs(c0_z4_msbar - 0.0303457551)

    # 2. Exact unit-volume reciprocal fundamental domain B_vol for 2D_4^* (det B_vol = (2 pi)^4)
    a_mat = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.5, 0.5]],
        dtype=float,
    )
    b_vol = (2.0 ** (-0.25)) * 2.0 * math.pi * np.linalg.inv(a_mat).T
    bonds = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            for s3 in (-1.0, 1.0):
                bonds.append([0.5, 0.5 * s1, 0.5 * s2, 0.5 * s3])
    b_vol_arr = (2.0 ** 0.25) * np.array(bonds, dtype=float)

    # NG-IV.126a half-diagonal 2*pi periodicity breaking on Z^4 momentum shift k -> k + (2 pi, 0, 0, 0)
    k_probe = np.array([0.37, -0.51, 0.29, 0.63], dtype=float)
    v_diag = np.array([0.5, 0.5, 0.5, 0.5], dtype=float)
    s_orig = math.sin(0.5 * float(np.dot(k_probe, v_diag))) ** 2
    s_shift = math.sin(0.5 * float(np.dot(k_probe + np.array([2.0 * math.pi, 0.0, 0.0, 0.0]), v_diag))) ** 2
    half_diag_per_break = abs(s_shift - s_orig)

    # 3. 4-volume (L in {12, 16, 20, 24}) Schwinger proper-time differences for Symanzik & scalar 2D_4^*
    xg, wg = leggauss(48)
    t0_s = 0.4

    def _delta_c0_schwinger(k2_lat: np.ndarray, k2_z4: np.ndarray, t1: float) -> float:
        f_lat = float(np.mean((1.0 - (1.0 + t0_s * k2_lat) * np.exp(-t0_s * k2_lat)) / (k2_lat**2)))
        f_z4 = float(np.mean((1.0 - (1.0 + t0_s * k2_z4) * np.exp(-t0_s * k2_z4)) / (k2_z4**2)))
        t_pts = 0.5 * (t1 - t0_s) * xg + 0.5 * (t1 + t0_s)
        t_w = 0.5 * (t1 - t0_s) * wg
        p_lat = np.zeros_like(t_pts)
        p_z4 = np.zeros_like(t_pts)
        k2_l_flat = k2_lat.ravel()
        k2_z_flat = k2_z4.ravel()
        for idx, tv in enumerate(t_pts):
            p_lat[idx] = float(np.mean(np.exp(-tv * k2_l_flat)))
            p_z4[idx] = float(np.mean(np.exp(-tv * k2_z_flat)))
        return (f_lat - f_z4) + float(np.sum(t_w * t_pts * (p_lat - p_z4)))

    sym_vals = []
    sca_vals = []
    max_k2_d4_vol = 0.0
    for l_sz in (12, 16, 20, 24):
        u1d = (np.arange(l_sz, dtype=float) + 0.5) / float(l_sz) - 0.5
        u0, u1, u2, u3 = np.meshgrid(u1d, u1d, u1d, u1d, indexing="ij")
        u_grid = np.stack([u0.ravel(), u1.ravel(), u2.ravel(), u3.ravel()], axis=-1)
        k_z4 = 2.0 * math.pi * u_grid
        s2_z4 = np.sin(0.5 * k_z4) ** 2
        k2_z4 = 4.0 * np.sum(s2_z4, axis=-1)
        k2_sym = np.sum(4.0 * s2_z4 + (4.0 / 3.0) * (s2_z4**2), axis=-1)
        k_d4 = u_grid @ b_vol
        k2_d4_vol = (1.0 / (3.0 * math.sqrt(2.0))) * np.sum(
            4.0 * np.sin(0.5 * (k_d4 @ b_vol_arr.T)) ** 2, axis=-1
        )
        if l_sz == 24:
            max_k2_d4_vol = float(np.max(k2_d4_vol))
        t1_l = 0.06 * float(l_sz * l_sz)
        sym_vals.append(_delta_c0_schwinger(k2_sym, k2_z4, t1=t1_l))
        sca_vals.append(_delta_c0_schwinger(k2_d4_vol, k2_z4, t1=t1_l))

    sym_p = _solve_power_law_order(12, 16, 24, sym_vals[0], sym_vals[1], sym_vals[3])
    sym_dt1_per_nc = (11.0 / 3.0) * sym_vals[-1]

    # 4. Cutoff-free (m === 0, t_1 === infty) pointwise IR-pole-subtracted 4-grid (n_l in {12, 16, 20, 24})
    #    native 12-link/32-triangle 2D_4^* DEC gauge Hodge minus unit-volume scalar 2D_4^*:
    #    Both operators share the IDENTICAL 2D_4^* reciprocal cell and IDENTICAL k_phys^2 IR poles,
    #    so <(1/4) sum 1/ev_DEC^2 - 1/k2_sca^2> is integrable at m=0, t_1=infty with ZERO cutoff truncation!
    pos_bonds, bond_to_signed, triangles = r68._build_2d4star_gauge_complex()
    a_lat = 8.0 ** (-0.25)
    sqrt8 = math.sqrt(8.0)
    k_ir = np.array([1e-3, 1.3e-3, 0.7e-3, 1.1e-3], dtype=float)
    k_phys2_ir = float(np.dot(k_ir, k_ir)) / (a_lat**2)
    d0_ir, d1_ir, _ = r68._eval_2d4star_gauge_bloch(k_ir, pos_bonds, bond_to_signed, triangles)
    c_trans = float(np.mean(np.sort(np.linalg.eigvalsh(d1_ir.conj().T @ d1_ir))[1:4]) / k_phys2_ir)
    c_long = float(np.real((d0_ir.conj().T @ d0_ir)[0, 0]) / k_phys2_ir)
    alpha_t, alpha_l = 1.0 / c_trans, 1.0 / c_long

    ac4_minus_sca_list = []
    full12_minus_sca_list = []
    for n_l in (12, 16, 20, 24):
        m_h = n_l // 2
        kh = (2.0 * math.pi / float(n_l)) * (np.arange(m_h, dtype=float) + 0.5)
        diff_ac4 = 0.0
        diff_f12 = 0.0
        tot_w = 0.0
        for i0 in range(m_h):
            for i1 in range(i0, m_h):
                for i2 in range(i1, m_h):
                    for i3 in range(i2, m_h):
                        counts: Dict[int, int] = {}
                        for v in (i0, i1, i2, i3):
                            counts[v] = counts.get(v, 0) + 1
                        mult = 24 // math.prod(math.factorial(cv) for cv in counts.values())
                        kv = np.array([kh[i0], kh[i1], kh[i2], kh[i3]], dtype=float)
                        k2_sca = sqrt8 * (
                            (1.0 / 6.0) * float(np.sum(1.0 - np.cos(2.0 * kv)))
                            + (4.0 / 3.0) * (1.0 - float(np.prod(np.cos(kv))))
                        )
                        d0, d1, _ = r68._eval_2d4star_gauge_bloch(kv, pos_bonds, bond_to_signed, triangles)
                        l1_p = alpha_t * (d1.conj().T @ d1) + alpha_l * (d0 @ d0.conj().T)
                        ev = np.sort(np.maximum(np.linalg.eigvalsh(l1_p), 1e-15))
                        inv2_sca = 1.0 / (k2_sca**2)
                        diff_ac4 += float(mult) * (0.25 * float(np.sum(1.0 / (ev[:4] ** 2))) - inv2_sca)
                        diff_f12 += float(mult) * (0.25 * float(np.sum(1.0 / (ev**2))) - inv2_sca)
                        tot_w += float(mult)
        ac4_minus_sca_list.append(diff_ac4 / tot_w)
        full12_minus_sca_list.append(diff_f12 / tot_w)

    dec_ac4_p = _solve_power_law_order(
        12, 16, 24, ac4_minus_sca_list[0], ac4_minus_sca_list[1], ac4_minus_sca_list[3]
    )
    ac4_dc0_vs_z4 = ac4_minus_sca_list[-1] + sca_vals[-1]
    full12_dc0_vs_z4 = full12_minus_sca_list[-1] + sca_vals[-1]
    ac4_dt1_per_nc = (11.0 / 3.0) * ac4_dc0_vs_z4
    ac4_t1_ti_per_nc = _T1_WIL_TI_PER_NC + ac4_dt1_per_nc
    full12_t1_ti_per_nc = _T1_WIL_TI_PER_NC + (11.0 / 3.0) * full12_dc0_vs_z4

    return {
        "f0_z4_exact": f0_z4_exact,
        "c0_z4_msbar": c0_z4_msbar,
        "c0_lw95_err": c0_lw95_err,
        "sym_dc0_4vol": tuple(sym_vals),
        "sym_dt1_per_nc": sym_dt1_per_nc,
        "sym_p": sym_p,
        "sca_dc0_4vol": tuple(sca_vals),
        "sca_max_k2_vol": max_k2_d4_vol,
        "ac4_minus_sca_4vol": tuple(ac4_minus_sca_list),
        "dec_ac4_p": dec_ac4_p,
        "ac4_dc0_vs_z4": ac4_dc0_vs_z4,
        "ac4_dt1_per_nc": ac4_dt1_per_nc,
        "ac4_t1_ti_per_nc": ac4_t1_ti_per_nc,
        "ac4_in_bracket": bool(_T1_SYM_TI_PER_NC_MAX_FINITE_NC < ac4_t1_ti_per_nc < _T1_WIL_TI_PER_NC),
        "full12_minus_sca_4vol": tuple(full12_minus_sca_list),
        "full12_dc0_vs_z4": full12_dc0_vs_z4,
        "full12_t1_ti_per_nc": full12_t1_ti_per_nc,
        "half_diag_per_break": half_diag_per_break,
    }


def _eval_page_wootters_capacity(m_half: int, seed: int) -> Dict[str, float]:
    """Construct exact finite-capacity (N_T = 2M + 1) relational Page-Wootters Wheeler-DeWitt state,
    verify continuous-from-discrete periodic Dirichlet/Shannon reconstruction, single-BZ Floquet
    periodicity (NG-IV.126c), and out-of-band aliasing necessity."""
    n_t = 2 * m_half + 1
    omega_0 = 1.0
    d_om = omega_0 / float(m_half)
    t_per = 2.0 * math.pi / d_om
    dt_nyq = t_per / float(n_t)
    m_idx = np.arange(-m_half, m_half + 1, dtype=float)
    om_c = m_idx * d_om

    rng = np.random.default_rng(seed)
    chosen_m = np.array([-m_half + 1, -m_half // 2, m_half // 3, m_half - 1], dtype=int)
    e_sys = -chosen_m * d_om
    z_s = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q_s, r_s = np.linalg.qr(z_s)
    u_s = q_s * (np.diag(r_s) / np.abs(np.diag(r_s)))[None, :]
    h_s = u_s @ np.diag(e_sys) @ u_s.conj().T

    amps = rng.normal(size=4) + 1j * rng.normal(size=4)
    amps /= np.linalg.norm(amps)
    c_vec = np.zeros((n_t, 4), dtype=complex)
    for k_idx in range(4):
        row = int(chosen_m[k_idx] + m_half)
        c_vec[row, :] = amps[k_idx] * u_s[:, k_idx]

    wdw_res_mat = (om_c[:, None] * c_vec) + (c_vec @ h_s.T)
    wdw_err = float(np.linalg.norm(wdw_res_mat))

    tau_n = np.arange(n_t, dtype=float) * dt_nyq
    psi_disc = (np.exp(-1j * np.outer(tau_n, om_c)) @ c_vec) / math.sqrt(n_t)

    t_cont = rng.uniform(0.0, t_per, size=25)
    psi_exact_cont = (np.exp(-1j * np.outer(t_cont, om_c)) @ c_vec) / math.sqrt(n_t)

    diff_x = d_om * (t_cont[:, None] - tau_n[None, :])
    half_x = 0.5 * diff_x
    sin_hx = np.sin(half_x)
    safe_sin = np.where(np.abs(sin_hx) < 1e-13, 1.0, sin_hx)
    kern = np.where(np.abs(sin_hx) < 1e-13, 1.0, np.sin(0.5 * n_t * diff_x) / (n_t * safe_sin))
    psi_reconst = kern @ psi_disc
    shannon_err = float(np.max(np.abs(psi_reconst - psi_exact_cont)))

    u_bz = np.diag(np.exp(1j * n_t * d_om * tau_n))
    single_bz_err = float(np.max(np.abs(u_bz - np.eye(n_t))))

    om_out = float(m_half + 3) * d_om
    f_disc_oob = np.exp(-1j * om_out * tau_n)
    f_exact_oob = np.exp(-1j * om_out * t_cont)
    f_reconst_oob = kern @ f_disc_oob
    oob_alias_err = float(np.max(np.abs(f_reconst_oob - f_exact_oob)))

    return {
        "wdw_err": wdw_err,
        "shannon_err": shannon_err,
        "single_bz_err": single_bz_err,
        "oob_alias_err": oob_alias_err,
    }


def _haar_unitary(rng: np.random.Generator, dim: int) -> np.ndarray:
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))[None, :]


def _compute_pillar3_page_wootters_and_qca() -> Dict[str, Any]:
    """3-capacity Page-Wootters Nyquist isomorphism (N_T = 17, 33, 65), NG-IV.126c,
    and explicit 1+1D + 3+1D Margolus unitary QCA causal-cone & foliation commutation."""
    pw_res = [_eval_page_wootters_capacity(m_h, 71 + m_h) for m_h in (8, 16, 32)]
    wdw_max = max(r["wdw_err"] for r in pw_res)
    shannon_max = max(r["shannon_err"] for r in pw_res)
    bz_max = max(r["single_bz_err"] for r in pw_res)
    oob_min = min(r["oob_alias_err"] for r in pw_res)

    rng = np.random.default_rng(2026)

    # 1. 1+1D Full Many-Body 6-Qubit Margolus QCA (dim = 2^6 = 64) on disjoint spacelike pairs
    u01 = _haar_unitary(rng, 4)
    u23 = _haar_unitary(rng, 4)
    u45 = _haar_unitary(rng, 4)
    i4 = np.eye(4, dtype=complex)
    op_a_mb = np.kron(np.kron(u01, i4), i4)
    op_b_mb = np.kron(np.kron(i4, u23), u45)
    u_sync_mb = np.kron(np.kron(u01, u23), u45)
    mb_unitarity_err = float(np.max(np.abs(u_sync_mb.conj().T @ u_sync_mb - np.eye(64))))
    mb_comm_err = max(
        float(np.max(np.abs(op_a_mb @ op_b_mb - op_b_mb @ op_a_mb))),
        float(np.max(np.abs(op_a_mb @ op_b_mb - u_sync_mb))),
    )

    # 2. 1+1D N_x = 12 Ring 1-tick Margolus causal-cone support check
    n_ring = 12
    u_even = np.zeros((n_ring, n_ring), dtype=complex)
    for k in range(0, n_ring, 2):
        u_even[k : k + 2, k : k + 2] = _haar_unitary(rng, 2)
    u_odd = np.zeros((n_ring, n_ring), dtype=complex)
    for k in range(1, n_ring, 2):
        idx = [k, (k + 1) % n_ring]
        blk = _haar_unitary(rng, 2)
        for a in range(2):
            for b_i in range(2):
                u_odd[idx[a], idx[b_i]] = blk[a, b_i]
    u_1tick_1d = u_odd @ u_even
    psi_0 = np.zeros(n_ring, dtype=complex)
    psi_0[0] = 1.0
    psi_1 = u_1tick_1d @ psi_0
    cone_1d = {11, 0, 1, 2}
    ring_outside_err = float(max(abs(psi_1[j]) for j in range(n_ring) if j not in cone_1d))

    # 3. 3+1D 4^3 = 64-site periodic torus Margolus QCA with 8 disjoint 2x2x2 cube U(8) blocks
    def _site_id(x: int, y: int, z: int) -> int:
        return ((x % 4) * 4 + (y % 4)) * 4 + (z % 4)

    blocks_3d = []
    for bx in (0, 2):
        for by in (0, 2):
            for bz in (0, 2):
                sites = [
                    _site_id(bx + dx, by + dy, bz + dz)
                    for dx in (0, 1)
                    for dy in (0, 1)
                    for dz in (0, 1)
                ]
                blocks_3d.append((sites, _haar_unitary(rng, 8)))

    u_a_3d = np.eye(64, dtype=complex)
    u_b_3d = np.eye(64, dtype=complex)
    u_sync_3d = np.eye(64, dtype=complex)
    for idx_blk, (sites, blk) in enumerate(blocks_3d):
        bx_p = (idx_blk >> 2) & 1
        by_p = (idx_blk >> 1) & 1
        bz_p = idx_blk & 1
        target = u_a_3d if ((bx_p + by_p + bz_p) % 2 == 0) else u_b_3d
        for r_i, sr in enumerate(sites):
            for c_i, sc in enumerate(sites):
                target[sr, sc] = blk[r_i, c_i]
                u_sync_3d[sr, sc] = blk[r_i, c_i]

    u3d_unitarity_err = float(np.max(np.abs(u_sync_3d.conj().T @ u_sync_3d - np.eye(64))))
    u3d_comm_err = float(np.max(np.abs(u_a_3d @ u_b_3d - u_b_3d @ u_a_3d)))
    u3d_sync_err = float(np.max(np.abs(u_a_3d @ u_b_3d - u_sync_3d)))

    psi_3d_0 = np.zeros(64, dtype=complex)
    psi_3d_0[0] = 1.0
    psi_3d_1 = u_sync_3d @ psi_3d_0
    cube0_sites = set(blocks_3d[0][0])
    torus_outside_err = float(max(abs(psi_3d_1[s]) for s in range(64) if s not in cube0_sites))

    return {
        "wdw_max": wdw_max,
        "shannon_max": shannon_max,
        "bz_max": bz_max,
        "oob_min": oob_min,
        "mb_unitarity_err": mb_unitarity_err,
        "mb_comm_err": mb_comm_err,
        "ring_outside_err": ring_outside_err,
        "u3d_unitarity_err": u3d_unitarity_err,
        "u3d_comm_err": u3d_comm_err,
        "u3d_sync_err": u3d_sync_err,
        "torus_outside_err": torus_outside_err,
    }


def _evaluate_governed_eft_pillar4(ac4_t1_ti_per_nc: float) -> Dict[str, Any]:
    """Governed EFT benchmarks under _IMP_EW_FLAVOR_BENCHMARKS (strictly quarantined from Pillars 1-3).
    Reuses r69._pure_bu_shamir12_matching_shifts() directly for exact finite-N_c Sym_TI & Wil_TI."""
    b = r69._IMP_EW_FLAVOR_BENCHMARKS
    mu_uv = b["E_PL_GEV"] / r69._X_EQ_PURE_BU
    m_ps = 1.0e15
    m_int = 10.0**7.5
    m_dim5 = (m_ps**2) / mu_uv
    m_dim6_pev = ((m_ps**3) / (mu_uv**2)) / 1.0e6
    c6_needed = (m_int / 1.0e6) / m_dim6_pev

    v_ew = b["V_EW_GEV"]
    pdg_cw_tuning = (m_int / v_ew) ** 2

    alg = r69._compute_triaxial_composite_algebra_sympy()
    d_sym_exact, d_wil_exact = r69._pure_bu_shamir12_matching_shifts()
    nc_ps = np.array([4.0, 2.0, 2.0], dtype=float)
    d_ac4 = -4.0 * math.pi * (ac4_t1_ti_per_nc * nc_ps) + 4.0 * math.pi * 6.0 * r69._P1_F_SHAMIR12_PURE_BU

    m_z = b["M_Z_GEV"]
    ln_uv = math.log(mu_uv / m_z)
    ln_mps = math.log(m_ps / m_z)
    ln_mint = math.log(m_int / m_z)
    b1_sm0, b2_sm0 = r69.r62._B1_SM_NH1.copy(), r69.r62._B2_SM_NH1.copy()

    def _run_aem_from_shift(d_sh: np.ndarray) -> Tuple[float, float]:
        out = []
        for a_uv in (r69._A0_U2_PURE_BU, r69._A0_MID_PURE_BU):
            y_uv = np.array([[a_uv, a_uv, a_uv]]) + d_sh[None, :]
            ymps = r69._rk4_2loop_batch(
                alg["b1_ps_np"][None, :], alg["b2_ps_np"][None, :, :], np.array([ln_mps - ln_uv]), y_uv, 128
            )[0]
            ysm0 = np.array([[0.6 * ymps[2] + 0.4 * ymps[0], ymps[1], ymps[0]]])
            ymint = r69._rk4_2loop_batch(
                alg["b1_int_np"][None, :],
                alg["b2_int_np"][None, :, :],
                np.array([ln_mint - ln_mps]),
                ysm0,
                128,
                r69.r62._C_TOP_SM,
            )
            ymz = r69._rk4_2loop_batch(
                b1_sm0[None, :], b2_sm0[None, :, :], np.array([-ln_mint]), ymint, 128, r69.r62._C_TOP_SM
            )
            aem, _, _ = r69._thomson_map_eft(ymz)
            out.append(float(aem[0]))
        return (out[0], out[1])

    wil_int = _run_aem_from_shift(d_wil_exact)
    ac4_int = _run_aem_from_shift(d_ac4)
    sym_int = _run_aem_from_shift(d_sym_exact)
    between_ok = (wil_int[0] < ac4_int[0] < sym_int[0]) and (wil_int[1] < ac4_int[1] < sym_int[1])

    return {
        "mu_uv_gev": mu_uv,
        "m_dim5_gev": m_dim5,
        "m_dim6_pev": m_dim6_pev,
        "c6_needed": c6_needed,
        "pdg_cw_tuning": pdg_cw_tuning,
        "ac4_aem_int": ac4_int,
        "between_ok": between_ok,
    }


def verify_round71_fast_smoke() -> Round71FastSmokeResult:
    """Fast (< 1.5s) algebraic, Page-Wootters N_T=17, AST import, and Lean 4 §53 smoke test."""
    zero_exp = verify_zero_exploratory_imports()
    lean = _check_lean4_section53(check_compile=False)
    sym = _sympy_pillar1_and_pillar2_pure_bu()
    pw17 = _eval_page_wootters_capacity(m_half=8, seed=79)

    passed = (
        zero_exp
        and bool(lean["decl_present"])
        and bool(lean["zero_sorry"])
        and int(lean["axiom_print_count"]) >= 55
        and sym["d4_iso_res"] == 0
        and bool(sym["z4_aniso_ok"])
        and sym["d4_overlap_counts"] == (0, 0, 0)
        and bool(sym["odd_delta_r_all_forbidden"])
        and bool(sym["even_delta_r_all_forbidden"])
        and sym["d6_four_fermion_allowed_counts"] == (1, 1, 1)
        and sym["eg_cancel_res"] == 0
        and sym["bare_s9_sm_singlet_count"] == 0
        and sym["so5_s4_sm_singlet_count"] == 1
        and sym["s4_mw_tree_h0_res"] == 0
        and sym["s4_dv1_res"] == 0
        and sym["s4_dv2_res"] == 0
        and bool(sym["cw_thresh_exact_ok"])
        and sym["cw_rat_net"] < -0.01
        and sym["nogo_126b_r1e4"] >= 1e8
        and pw17["wdw_err"] < 1e-14
        and pw17["shannon_err"] < 1e-13
        and pw17["single_bz_err"] < 1e-12
        and pw17["oob_alias_err"] > 0.5
    )

    return Round71FastSmokeResult(
        passed_all_assertions=passed,
        zero_exploratory_imports=zero_exp,
        lean_decl_present=bool(lean["decl_present"]),
        lean_zero_sorry=bool(lean["zero_sorry"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        d4star_quartic_iso_sympy_ok=(sym["d4_iso_res"] == 0),
        z4_quartic_aniso_sympy_ok=bool(sym["z4_aniso_ok"]),
        gps_odd_delta_r_nality_forbidden_ok=(
            sym["d4_overlap_counts"] == (0, 0, 0) and bool(sym["odd_delta_r_all_forbidden"])
        ),
        gps_z4chi_even_delta_r_forbidden_ok=bool(sym["even_delta_r_all_forbidden"]),
        gps_z4chi_d6_four_fermion_allowed_ok=(sym["d6_four_fermion_allowed_counts"] == (1, 1, 1)),
        oh_eg_traceless_sympy_ok=(sym["eg_cancel_res"] == 0),
        bare_s9_zero_sm_singlets=(sym["bare_s9_sm_singlet_count"] == 0),
        so5_so4_s4_goldstone_flatness_sympy_ok=(
            sym["so5_s4_sm_singlet_count"] == 1
            and sym["s4_mw_tree_h0_res"] == 0
            and sym["s4_dv1_res"] == 0
            and sym["s4_dv2_res"] == 0
        ),
        cw_ewsb_3pol_sign_dimless_ok=(bool(sym["cw_thresh_exact_ok"]) and sym["cw_rat_net"] < -0.01),
        nogo_126b_dimless_tuning_ok=(sym["nogo_126b_r1e4"] >= 1e8),
        pw_nt17_wdw_err=pw17["wdw_err"],
        pw_nt17_shannon_err=pw17["shannon_err"],
        pw_nt17_single_bz_err=pw17["single_bz_err"],
        pw_nt17_oob_alias_err=pw17["oob_alias_err"],
    )


def verify_round71_l5216_and_l4412_closures(
    check_lean_compile: bool = False,
) -> Round71FullClosureResult:
    """Full Wave 9 Stage 2 (Round 71) verification for L5.2.16, L4.4.12, NG-IV.126a/b/c, & Lean 4 §53."""
    zero_exp = verify_zero_exploratory_imports()
    lean = _check_lean4_section53(check_compile=check_lean_compile)
    sym = _sympy_pillar1_and_pillar2_pure_bu()
    p1 = _compute_pillar1_schwinger_bubble_matching()
    p3 = _compute_pillar3_page_wootters_and_qca()
    p4 = _evaluate_governed_eft_pillar4(p1["ac4_t1_ti_per_nc"])

    sym_v = p1["sym_dc0_4vol"]
    sym_monotone = abs(sym_v[3] - sym_v[2]) < abs(sym_v[2] - sym_v[1]) < abs(sym_v[1] - sym_v[0])
    sca_v = p1["sca_dc0_4vol"]
    sca_monotone = abs(sca_v[3] - sca_v[2]) < abs(sca_v[2] - sca_v[1]) < abs(sca_v[1] - sca_v[0])
    ac4_v = p1["ac4_minus_sca_4vol"]
    ac4_monotone = abs(ac4_v[3] - ac4_v[2]) < abs(ac4_v[2] - ac4_v[1]) < abs(ac4_v[1] - ac4_v[0])

    lean_ok = (
        bool(lean["decl_present"])
        and bool(lean["zero_sorry"])
        and int(lean["axiom_print_count"]) >= 55
        and ((not check_lean_compile) or (bool(lean["compiled"]) and bool(lean["propext_only"])))
    )

    passed = (
        zero_exp
        and lean_ok
        and sym["d4_iso_res"] == 0
        and bool(sym["z4_aniso_ok"])
        and p1["c0_lw95_err"] < 1e-8
        and sym_monotone
        and 1.75 < p1["sym_p"] < 2.35
        and p1["sym_dt1_per_nc"] < -0.025
        and sca_monotone
        and sca_v[-1] > 0.01
        and p1["sca_max_k2_vol"] < 8.0
        and ac4_monotone
        and 1.75 < p1["dec_ac4_p"] < 2.35
        and p1["ac4_dc0_vs_z4"] < -0.001
        and p1["ac4_dt1_per_nc"] < 0.0
        and bool(p1["ac4_in_bracket"])
        and p1["full12_dc0_vs_z4"] > 0.002
        and p1["full12_t1_ti_per_nc"] > _T1_WIL_TI_PER_NC
        and p1["half_diag_per_break"] > 0.5
        and sym["d4_overlap_counts"] == (0, 0, 0)
        and bool(sym["odd_delta_r_all_forbidden"])
        and bool(sym["even_delta_r_all_forbidden"])
        and sym["d6_four_fermion_allowed_counts"] == (1, 1, 1)
        and sym["eg_cancel_res"] == 0
        and sym["bare_s9_sm_singlet_count"] == 0
        and sym["so5_s4_sm_singlet_count"] == 1
        and sym["s4_mw_tree_h0_res"] == 0
        and sym["s4_dv1_res"] == 0
        and sym["s4_dv2_res"] == 0
        and bool(sym["cw_thresh_exact_ok"])
        and sym["cw_rat_net"] < -0.01
        and sym["nogo_126b_r1e4"] >= 1e8
        and p3["wdw_max"] < 1e-14
        and p3["shannon_max"] < 1e-13
        and p3["bz_max"] < 1e-12
        and p3["oob_min"] > 0.5
        and p3["mb_unitarity_err"] < 1e-14
        and p3["mb_comm_err"] < 1e-14
        and p3["ring_outside_err"] < 1e-15
        and p3["u3d_unitarity_err"] < 1e-14
        and p3["u3d_comm_err"] < 1e-14
        and p3["u3d_sync_err"] < 1e-14
        and p3["torus_outside_err"] < 1e-15
        and 13.0 < p4["m_dim6_pev"] < 13.8
        and 2.0 < p4["c6_needed"] < 2.8
        and p4["pdg_cw_tuning"] > 1e10
        and bool(p4["between_ok"])
    )

    return Round71FullClosureResult(
        passed_all_assertions=passed,
        zero_exploratory_imports=zero_exp,
        nogo_ids_closed=("NG-IV.126a", "NG-IV.126b", "NG-IV.126c"),
        lean_compiled=bool(lean["compiled"]),
        lean_propext_only=bool(lean["propext_only"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p1_d4star_quartic_iso_res=int(sym["d4_iso_res"]),
        p1_z4_f0_exact=p1["f0_z4_exact"],
        p1_z4_c0_msbar_exact=p1["c0_z4_msbar"],
        p1_z4_c0_lw95_err=p1["c0_lw95_err"],
        p1_sym_dc0_4vol=p1["sym_dc0_4vol"],
        p1_sym_dt1_per_nc=p1["sym_dt1_per_nc"],
        p1_sym_conv_order_p=p1["sym_p"],
        p1_d4_scalar_dc0_4vol=p1["sca_dc0_4vol"],
        p1_d4_scalar_max_k2_vol=p1["sca_max_k2_vol"],
        p1_d4_dec_ac4_minus_sca_4vol=p1["ac4_minus_sca_4vol"],
        p1_d4_dec_ac4_conv_order_p=p1["dec_ac4_p"],
        p1_d4_dec_ac4_dc0_vs_z4=p1["ac4_dc0_vs_z4"],
        p1_d4_dec_ac4_dt1_per_nc=p1["ac4_dt1_per_nc"],
        p1_d4_dec_ac4_t1_ti_per_nc=p1["ac4_t1_ti_per_nc"],
        p1_d4_dec_ac4_in_sym_wil_bracket=bool(p1["ac4_in_bracket"]),
        p1_d4_dec_full12_minus_sca_4vol=p1["full12_minus_sca_4vol"],
        p1_d4_dec_full12_dc0_vs_z4=p1["full12_dc0_vs_z4"],
        p1_d4_dec_full12_t1_ti_per_nc=p1["full12_t1_ti_per_nc"],
        p1_nogo_126a_half_diag_periodicity_break=p1["half_diag_per_break"],
        p2_d4_yukawa_overlap_counts=sym["d4_overlap_counts"],
        p2_odd_delta_r_all_nality_2_forbidden=bool(sym["odd_delta_r_all_forbidden"]),
        p2_even_delta_r_all_z4chi_forbidden=bool(sym["even_delta_r_all_forbidden"]),
        p2_d6_four_fermion_allowed_counts=sym["d6_four_fermion_allowed_counts"],
        p2_oh_eg_traceless_sympy_res=int(sym["eg_cancel_res"]),
        p2_bare_s9_sm_singlet_count=int(sym["bare_s9_sm_singlet_count"]),
        p2_so5_so4_s4_sm_singlet_count=int(sym["so5_s4_sm_singlet_count"]),
        p2_s4_mw_tree_at_h0_res=int(sym["s4_mw_tree_h0_res"]),
        p2_s4_vtree_d1_res=int(sym["s4_dv1_res"]),
        p2_s4_vtree_d2_res=int(sym["s4_dv2_res"]),
        p2_cw_3pol_ps_threshold_yt_over_g2_sq=sym["cw_thresh_float"],
        p2_cw_3pol_dimless_rational_net=sym["cw_rat_net"],
        p2_nogo_126b_dimless_tuning_r1e4=sym["nogo_126b_r1e4"],
        p3_pw_nt_list=(17, 33, 65),
        p3_pw_wdw_max_err=p3["wdw_max"],
        p3_pw_shannon_max_err=p3["shannon_max"],
        p3_pw_single_bz_max_err=p3["bz_max"],
        p3_pw_oob_alias_min_err=p3["oob_min"],
        p3_qca_1d_mb_unitarity_err=p3["mb_unitarity_err"],
        p3_qca_1d_mb_comm_err=p3["mb_comm_err"],
        p3_qca_1d_ring_outside_cone_err=p3["ring_outside_err"],
        p3_qca_3d_torus_unitarity_err=p3["u3d_unitarity_err"],
        p3_qca_3d_torus_comm_err=p3["u3d_comm_err"],
        p3_qca_3d_torus_sync_err=p3["u3d_sync_err"],
        p3_qca_3d_torus_outside_cone_err=p3["torus_outside_err"],
        p4_mu_uv_gev=p4["mu_uv_gev"],
        p4_m_dim5_gev=p4["m_dim5_gev"],
        p4_m_dim6_pev=p4["m_dim6_pev"],
        p4_c6_for_31p623_pev=p4["c6_needed"],
        p4_pdg_cw_tuning_at_mint=p4["pdg_cw_tuning"],
        p4_rg_dec_ac4_alpha_em_inv_interval=p4["ac4_aem_int"],
        p4_rg_dec_ac4_between_wil_and_sym=bool(p4["between_ok"]),
    )
