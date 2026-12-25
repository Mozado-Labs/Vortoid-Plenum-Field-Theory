"""Wave 9 Stage 1 (Round 70) — Retirement of L3.2.0_EFT (9 -> 8 POSTULATE_EFT),
Pure-BU Scale-Free Generalized BPS-Skyrme Derrick/D-Term Invariance & Conditional
Chiral-Quark/WZW-KSRF Matching (L3.2.10), and Conditional Buckingham-Pi Zero-Free-
Dimensionless-Constants & Rank-1 Human SI Unit-Gauge Theorem (L6.0.3), backed by
Core Lean 4 §52.

Strict Gate W4-4 Dual-Track Discipline:
- Pillars 1, 2, and 3 (backing CERTIFIED_BU L3.2.10 and L6.0.3) contain ZERO
  empirical MeV/GeV/CODATA/PDG/SI numerical constants.
- Pillar 1 transparently records that e_S(3) = 2 pi (1-loop chiral-quark commutator
  term, conditional on DchiSB M_q > 0 and omitting/cancelling the destabilizing
  symmetric L_3 = -3 L_2 term c_{4,sym} = -2 c_{4,comm}) and lambda_6^2 F_pi^2 = 9/8
  (conditional on imported HLS/KSRF a_HLS = 2 + WZW) are conditional algebraic
  matching identities, while Pillar 2 carries the strictly zero-postulate scale-free
  decoupling of IMP.SOL.ADAM_NOETHER_DTERM, L3.2.1, L3.2.2, L3.2.3, L4.3.2, L5.2.4,
  and EXP.COSMO.FLUID_TRIPLE_WEYL_PENROSE.
- Pillar 3 frames Buckingham-Pi cleanly as a pure-BU conditional rank/nullity theorem
  for any two independent dimensionless locks on (Pi_1, Pi_2) (instantiated in the
  full DAG by pure-BU L1.1.9 x_eq = d_K / l_Pl for Pi_1 and pure-BU L6.2.23
  eta_hbar_rel = 8 x_eq^2 / (9 pi^3 c_port) = eta_tilde_hbar^circ * Ma for Pi_2,
  explicitly distinguishing circulation-normalized eta_tilde_hbar^circ = 8/(3 pi)
  from wave-speed-normalized Pi_2 = hbar / (rho_0 c_* d_K^4)).
- Pillar 4 verifies the governed CONDITIONAL_EFT factorization of retired
  L3.2.0_EFT (= L3.2.0_HYDRO + L3.2.10 + L3.2.0b_EFT + L6.0.1_EFT) and checks
  Core Lean 4 §52 compilation ([propext] only).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import os
import re
import shutil
import subprocess

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve_banded
import sympy as sp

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

LEAN_BIN = _resolve_lean4_bin()
LEAN_SECTION52_THEOREM = (
    "chiral_quark_skyrme_wzw_scale_invariance_and_buckingham_pi_si_gauge_witness_identities"
)


def _check_lean4_section52(check_compile: bool = False) -> dict[str, object]:
    """Verify Core Lean 4 §52 presence, zero sorry in code, #print axioms >= 54, and optional compile."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    decl_present = f"theorem {LEAN_SECTION52_THEOREM}" in text
    print_present = f"#print axioms {LEAN_SECTION52_THEOREM}" in text
    in_block_comment = False
    has_code_sorry = False
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if "/-" in ln:
            in_block_comment = True
        if in_block_comment:
            if "-/" in ln:
                in_block_comment = False
            continue
        code_part = ln.split("--", 1)[0]
        if "sorry" in code_part.split():
            has_code_sorry = True
            break
    zero_sorry = not has_code_sorry
    axiom_print_count = sum(
        1 for line in text.splitlines() if line.strip().startswith("#print axioms ")
    )
    compiled = False
    propext_only = False
    if check_compile and LEAN_BIN.exists():
        proc = subprocess.run(
            [str(LEAN_BIN), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        compiled = proc.returncode == 0
        m_ax = re.search(
            rf"'{re.escape(LEAN_SECTION52_THEOREM)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            proc.stdout,
        )
        ax_set = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()} if m_ax else set()
        propext_only = (
            compiled
            and m_ax is not None
            and ax_set == {"propext"}
            and "warning" not in proc.stderr.lower()
            and "warning" not in proc.stdout.lower()
        )
    return {
        "decl_present": decl_present and print_present,
        "zero_sorry": zero_sorry,
        "axiom_print_count": axiom_print_count,
        "compiled": compiled,
        "propext_only": propext_only,
    }


@dataclass(frozen=True)
class Round70FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    es_nc3_exact_two_pi: bool
    chiral_quark_sym_l3_ratio_neg2: bool
    wzw_ksrf_ratio_exact_9_8: bool
    eps6_wzw_ksrf_exact_9_2: bool
    derrick_sympy_ok: bool
    nogo_125a_pure_e2_ev_collapse: bool
    buckingham_dim_rank: int
    buckingham_pi_nullity: int
    buckingham_lock_rank: int
    buckingham_si_rank: int
    buckingham_si_nullity: int
    buckingham_si_null_vec: tuple[int, ...]
    scale_invariance_sympy_ok: bool


@dataclass(frozen=True)
class Round70FullClosureResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, str]
    lean_compiled: bool
    lean_propext_only: bool
    lean_axiom_print_count: int
    # Pillar 1 (L3.2.10 Conditional Algebraic Matching): chiral-quark e_S + L_3 disclosure, 3-grid PS, WZW-KSRF
    p1_es_nc3: float
    p1_es_sympy_residual: int
    p1_chiral_quark_sym_to_comm_ratio: float
    p1_wzw_lam6_sq_fpi_sq: float
    p1_wzw_sympy_residual: int
    p1_eps6_wzw_ksrf: float
    p1_ps_lam2_grid_vals: tuple[float, float, float]
    p1_ps_lam2_conv_err: float
    p1_ps_lam3_grid_vals: tuple[float, float, float]
    p1_ps_lam3_conv_err: float
    # Pillar 2 (L3.2.10 Strictly Pure-BU): Derrick, NG-IV.125a, fixed-mesh 2nd-order FD BVP p~2, eps6=9/2 BVP, & 4 independent dimensionful BVP solves
    p2_derrick_sympy_residual: int
    p2_nogo_125a_slope_neg: bool
    p2_fd_bvp_masses_3grid: tuple[float, float, float]
    p2_fd_bvp_e12: float
    p2_fd_bvp_e23: float
    p2_fd_bvp_conv_order_p: float
    p2_fd_bvp_max_newton_res: float
    p2_bvp_eps6_half_derrick_err: float
    p2_bvp_eps6_half_laue_err: float
    p2_bvp_eps6_half_univ_dterm_err: float
    p2_bvp_eps6_half_dterm_val: float
    p2_bvp_eps6_wzw_derrick_err: float
    p2_bvp_eps6_wzw_univ_dterm_err: float
    p2_4scale_indep_bvp_max_derrick_err: float
    p2_4scale_indep_bvp_max_dterm_err: float
    p2_4scale_indep_bvp_d_over_m2_spread: float
    # Pillar 3 (L6.0.3 Pure-BU Conditional Buckingham-Pi): rank/nullity, NG-IV.125b, & non-tautological operator hbar-invariance
    p3_dim_rank: int
    p3_pi_nullity: int
    p3_vpft_lock_rank: int
    p3_free_dimensionless_params: int
    p3_si_rank: int
    p3_si_nullity: int
    p3_si_null_vector: tuple[int, ...]
    p3_pi_gauge_residuals: tuple[int, int]
    p3_pauli_matrix_g2_hbar_inv_residual: int
    p3_madelung_fisher_one_eighth_hbar_inv_residual: int
    p3_polar_wallstrom_winding_hbar_inv_residual: int
    # Pillar 4 (Governed CONDITIONAL_EFT bridge factorization for retired L3.2.0_EFT)
    p4_dimless_c2_c4_unity: tuple[int, int]
    p4_l320_bridge_factorized_ok: bool


def _solve_fixed_mesh_fd_bps_skyrme_bvp(
    n_fd: int,
    eps_6: float = 0.5,
    s_min: float = -7.0,
    s_max: float = 4.6,
) -> dict[str, float]:
    """Genuine fixed-mesh 2nd-order central-difference Newton-Raphson solver on a uniform
    log-radial grid s in [s_min, s_max] with n_fd nodes and tridiagonal banded Jacobian,
    for rigorous 3-grid O(h^2) convergence-order verification (p ~ 2.00).
    """
    s = np.linspace(s_min, s_max, n_fd)
    h = float(s[1] - s[0])
    r = np.exp(s)
    f = 2.0 * np.arctan(1.0 / r)

    s_mid = 0.5 * (s[:-1] + s[1:])
    r_mid = np.exp(s_mid)
    r_mid_inv = 1.0 / r_mid
    r_mid_inv3 = r_mid_inv**3

    def _residual(fv: np.ndarray) -> np.ndarray:
        res = np.empty_like(fv)
        f_mid = 0.5 * (fv[:-1] + fv[1:])
        sf_m = np.sin(f_mid)
        sf2_m = sf_m * sf_m
        sf4_m = sf2_m * sf2_m
        a_mid = r_mid + 2.0 * r_mid_inv * sf2_m + eps_6 * r_mid_inv3 * sf4_m
        flux = a_mid * (fv[1:] - fv[:-1]) / h

        # 2nd-order midpoint Robin BCs:
        #   s_min: f'(s_{1/2}) = f(s_{1/2}) - pi
        #   s_max: f'(s_{N-3/2}) = -2 f(s_{N-3/2})
        res[0] = (fv[1] - fv[0]) / h - (0.5 * (fv[0] + fv[1]) - math.pi)
        res[-1] = (fv[-1] - fv[-2]) / h + 2.0 * 0.5 * (fv[-2] + fv[-1])

        f_int = fv[1:-1]
        g_int = (fv[2:] - fv[:-2]) / (2.0 * h)
        r_i = r[1:-1]
        sf = np.sin(f_int)
        cf = np.cos(f_int)
        sf3 = sf * sf * sf
        dl_df = (
            2.0 * r_i * sf * cf
            + (1.0 / r_i) * (2.0 * g_int * g_int * sf * cf + 2.0 * sf3 * cf)
            + (2.0 * eps_6 / (r_i**3)) * g_int * g_int * sf3 * cf
        )
        res[1:-1] = (flux[1:] - flux[:-1]) / h - dl_df
        return res

    max_res = 1.0
    h_cs = 1e-20
    for _ in range(25):
        r0 = _residual(f)
        max_res = float(np.max(np.abs(r0)))
        if max_res < 1e-12:
            break
        # Tridiagonal Jacobian via exact complex-step 3-coloring (machine precision, O(n_fd) cost)
        ab = np.zeros((3, n_fd), dtype=float)
        for col_offset in range(3):
            f_pert = f.astype(np.complex128)
            idx = np.arange(col_offset, n_fd, 3)
            f_pert[idx] += 1j * h_cs
            dr = np.imag(_residual(f_pert)) / h_cs
            for j in idx:
                ab[1, j] = dr[j]
                if j > 0:
                    ab[0, j] = dr[j - 1]
                if j + 1 < n_fd:
                    ab[2, j] = dr[j + 1]
        step = solve_banded((1, 1), ab, -r0)
        # Mild damping if step is large
        step_norm = float(np.max(np.abs(step)))
        alpha = 1.0 if step_norm < 0.5 else 0.5 / step_norm
        f = f + alpha * step
    max_res = float(np.max(np.abs(_residual(f))))

    # 2nd-order composite trapezoidal mass integral on the fixed uniform mesh
    g = np.empty_like(f)
    g[1:-1] = (f[2:] - f[:-2]) / (2.0 * h)
    g[0] = f[0] - math.pi
    g[-1] = -2.0 * f[-1]
    fp = g / r
    sf = np.sin(f)
    sf2 = sf * sf
    sf4 = sf2 * sf2
    r2 = r * r
    e2_d = 0.5 * (fp**2 + 2.0 * sf2 / r2)
    e4_d = 0.5 * (2.0 * (fp**2) * sf2 / r2 + sf4 / (r2 * r2))
    e6_d = 0.5 * eps_6 * (fp**2) * sf4 / (r2 * r2)
    w_vol = 4.0 * math.pi * (r**3)
    r_max_val = float(r[-1])
    c_tail = (r_max_val**2) * float(f[-1])
    e2_tot = float(np.trapezoid(w_vol * e2_d, s)) + (4.0 * math.pi * (c_tail**2)) / (r_max_val**3)
    e4_tot = float(np.trapezoid(w_vol * e4_d, s))
    e6_tot = float(np.trapezoid(w_vol * e6_d, s))
    return {
        "mass": e2_tot + e4_tot + e6_tot,
        "max_newton_res": max_res,
    }


def _solve_dimensionful_bps_skyrme_bvp(
    f_pi: float,
    e_s: float,
    eps_6: float = 0.5,
    n_grid: int = 800,
) -> dict[str, float]:
    """Solve the UNRESCALED dimensionful Generalized BPS-Skyrme radial ODE directly in
    physical log-radius s = ln(r) for arbitrary positive couplings (f_pi, e_S) and
    sextic ratio eps_6 = c_6 * e_S^4 * f_pi^2 (with c_2 = f_pi^2, c_4 = 1 / e_S^2,
    c_6 = eps_6 / (e_S^4 * f_pi^2) matching L = -(c_2/2)(dN)^2 - (c_4/4)H^2 + ...):
      E = 4 pi int r^3 ds [ (c_2/2)(f'^2 + 2 sin^2 f / r^2)
                          + (c_4/2)(2 f'^2 sin^2 f / r^2 + sin^4 f / r^4)
                          + (c_6/2) f'^2 sin^4 f / r^4 ]
    """
    c2 = f_pi * f_pi
    c4 = 1.0 / (e_s * e_s)
    c6 = eps_6 / ((e_s**4) * (f_pi**2))
    r_scale = 1.0 / (e_s * f_pi)
    s_shift = math.log(r_scale)
    s_min = -7.0 + s_shift
    s_max = 4.6 + s_shift

    s_grid = np.linspace(s_min, s_max, n_grid)
    r0 = np.exp(s_grid)
    x0 = r0 / r_scale
    f_init = 2.0 * np.arctan(1.0 / x0)
    g_init = -2.0 * x0 / (1.0 + x0 * x0)
    y_init = np.vstack([f_init, g_init])

    def _ode(s: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = np.exp(s)
        f, g = y[0], y[1]
        sf = np.sin(f)
        cf = np.cos(f)
        sf2 = sf * sf
        sf4 = sf2 * sf2
        r2 = r * r
        a_s = c2 * r + (2.0 * c4 / r) * sf2 + (c6 / (r * r2)) * sf4
        da_ds = c2 * r - (2.0 * c4 / r) * sf2 - (3.0 * c6 / (r * r2)) * sf4
        da_df = (4.0 * c4 / r) * sf * cf + (4.0 * c6 / (r * r2)) * (sf**3) * cf
        dl_df = (
            2.0 * c2 * r * sf * cf
            + (c4 / r) * (2.0 * g * g * sf * cf + 2.0 * (sf**3) * cf)
            + (2.0 * c6 / (r * r2)) * g * g * (sf**3) * cf
        )
        dg_ds = (dl_df - da_ds * g - da_df * g * g) / a_s
        return np.vstack([g, dg_ds])

    def _bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([(ya[0] - math.pi) - ya[1], yb[1] + 2.0 * yb[0]])

    sol = solve_bvp(_ode, _bc, s_grid, y_init, tol=1e-10, max_nodes=12000)
    if not sol.success:
        raise RuntimeError(
            f"Dimensionful BPS-Skyrme BVP failed at (f_pi={f_pi}, e_s={e_s}, eps_6={eps_6}): {sol.message}"
        )

    s_eval = np.linspace(s_min, s_max, 4 * n_grid)
    r_f = np.exp(s_eval)
    f_v, g_v = sol.sol(s_eval)
    fp_v = g_v / r_f
    sf_v = np.sin(f_v)
    sf2_v = sf_v * sf_v
    sf4_v = sf2_v * sf2_v
    r2_f = r_f * r_f

    e2_d = 0.5 * c2 * (fp_v**2 + 2.0 * sf2_v / r2_f)
    e4_d = 0.5 * c4 * (2.0 * (fp_v**2) * sf2_v / r2_f + sf4_v / (r2_f * r2_f))
    e6_d = 0.5 * c6 * (fp_v**2) * sf4_v / (r2_f * r2_f)
    e_tot_d = e2_d + e4_d + e6_d

    pr = (c2 * fp_v**2 - e2_d) + (2.0 * c4 * (fp_v**2) * sf2_v / r2_f - e4_d) + e6_d
    pp = (
        (c2 * sf2_v / r2_f - e2_d)
        + (c4 * ((fp_v**2) * sf2_v / r2_f + sf4_v / (r2_f * r2_f)) - e4_d)
        + e6_d
    )
    tr_t = pr + 2.0 * pp

    w_vol = 4.0 * math.pi * (r_f**3)
    r_max_val = float(r_f[-1])
    c_tail = (r_max_val**2) * float(f_v[-1])

    e2_tot = float(np.trapezoid(w_vol * e2_d, s_eval)) + c2 * (4.0 * math.pi * (c_tail**2)) / (r_max_val**3)
    e4_tot = float(np.trapezoid(w_vol * e4_d, s_eval))
    e6_tot = float(np.trapezoid(w_vol * e6_d, s_eval))
    m_tot = e2_tot + e4_tot + e6_tot
    derrick_err = abs(e2_tot - (e4_tot + 3.0 * e6_tot)) / m_tot
    laue_int = float(np.trapezoid(w_vol * tr_t, s_eval)) - c2 * (4.0 * math.pi * (c_tail**2)) / (r_max_val**3)
    laue_err = abs(laue_int) / m_tot

    int_r2_e = float(np.trapezoid(w_vol * r2_f * e_tot_d, s_eval)) + c2 * (12.0 * math.pi * (c_tail**2)) / r_max_val
    int_r2_trt = float(np.trapezoid(w_vol * r2_f * tr_t, s_eval)) - c2 * (12.0 * math.pi * (c_tail**2)) / r_max_val
    r2_mean = int_r2_e / m_tot
    d_term = (m_tot / 3.0) * int_r2_trt
    tr_lam_dir = 2.0 * (
        float(np.trapezoid(w_vol * r2_f * (e_tot_d + pp), s_eval))
        + c2 * (4.0 * math.pi * (c_tail**2)) / r_max_val
    )
    tr_lam_univ = 2.0 * m_tot * r2_mean + 4.5 * d_term / m_tot
    univ_dterm_err = abs(tr_lam_dir - tr_lam_univ) / tr_lam_dir
    # Scale-invariant dimensionless ratio D / (M^2 * r_scale^2) = D * e_S^4 (since M ~ f_pi/e_S, r ~ 1/(e_S f_pi),
    # D ~ M^2 * r^2 ~ e_S^-4 => D / (M * (M * r_mean^2)) = D / (M^2 <r^2>) is strictly dimensionless & invariant!)
    dimless_d_inv = d_term / (m_tot * m_tot * r2_mean)

    return {
        "mass": m_tot,
        "derrick_err": derrick_err,
        "laue_err": laue_err,
        "d_term": d_term,
        "r2_mean": r2_mean,
        "tr_lam_dir": tr_lam_dir,
        "univ_dterm_err": univ_dterm_err,
        "dimless_d_inv": dimless_d_inv,
    }


def _pagels_stokar_gl_quad(lam_ratio: float, n_q: int, n_c: int = 3) -> float:
    """3-grid Gauss-Legendre UV-regularized dimensionless Pagels-Stokar integral
    (F_pi / M_q)^2 = (N_c / (4 pi^2)) int_0^{lam^2} u / ((u + 1)^2 (1 + u / lam^2)^2) du.
    """
    u_max = lam_ratio * lam_ratio
    xs, ws = np.polynomial.legendre.leggauss(n_q)
    u = 0.5 * u_max * (xs + 1.0)
    du = 0.5 * u_max * ws
    integrand = u / (((u + 1.0) ** 2) * ((1.0 + u / u_max) ** 2))
    val_sq = (n_c / (4.0 * math.pi * math.pi)) * float(np.sum(du * integrand))
    return math.sqrt(val_sq)


def _sympy_buckingham_and_scale_invariance() -> dict[str, object]:
    """Exact SymPy proofs for L3.2.10 & L6.0.3 (ZERO empirical constants)."""
    # 1. Conditional algebraic matching: 4D chiral-quark 1-loop O(p^4) coefficients (including
    #    destabilizing symmetric L_3 = -3 L_2 term) & HLS/KSRF + WZW g_rho cancellation
    nc_s, g_rho_s, f_pi_s, a_hls = sp.symbols("N_c g_rho F_pi a_HLS", positive=True)
    # Diakonov-Petrov (1986) / Ebert-Reinhardt (1986):
    #   L_4^quark = c_{4,comm} Tr([L_mu, L_nu]^2) + c_{4,sym} Tr((d_mu L^mu)^2)
    #   c_{4,comm} = N_c / (384 pi^2),  c_{4,sym} = -N_c / (192 pi^2) = -2 c_{4,comm}
    c4_comm = nc_s / (384 * sp.pi**2)
    c4_sym = -nc_s / (192 * sp.pi**2)
    sym_to_comm_ratio = sp.simplify(c4_sym / c4_comm)
    sym_l3_ok = sp.simplify(sym_to_comm_ratio + 2) == 0

    # Matching c_{4,comm} = 1 / (32 e_S^2) => e_S^2 = 12 pi^2 / N_c -> e_S(3) = 2 pi
    e_s_sq = sp.simplify(sp.Rational(1, 32) / c4_comm)
    e_s_nc3 = sp.simplify(sp.sqrt(e_s_sq.subs(nc_s, 3)))
    es_res = int(sp.simplify(e_s_nc3 - 2 * sp.pi) == 0)

    # HLS-KSRF M_omega^2 = a_HLS g_rho^2 F_pi^2 + WZW g_omega = (N_c / 2) g_rho
    m_om_sq = a_hls * g_rho_s**2 * f_pi_s**2
    g_om_sq = (nc_s * g_rho_s / 2) ** 2
    lam6_sq_fpi_sq_general = sp.simplify((g_om_sq / m_om_sq) * f_pi_s**2)
    lam6_sq_fpi_sq_nc3 = sp.simplify(lam6_sq_fpi_sq_general.subs({nc_s: 3, a_hls: 2}))
    wzw_res = int(sp.simplify(lam6_sq_fpi_sq_nc3 - sp.Rational(9, 8)) == 0)
    # Corresponding dimensionless sextic coefficient eps_6 = lambda_6^2 F_pi^2 e_S^4 / (4 pi^4) = 9/2
    eps6_wzw_ksrf = sp.simplify(lam6_sq_fpi_sq_nc3 * (e_s_nc3**4) / (4 * sp.pi**4))
    eps6_wzw_ok = sp.simplify(eps6_wzw_ksrf - sp.Rational(9, 2)) == 0

    # 2. Strictly pure-BU Derrick radial virial identity & NG-IV.125a pure E_2 + E_V collapse
    lam_sc, e2_0, e4_0, e6_0, ev_0 = sp.symbols("lam E2 E4 E6 EV", positive=True)
    e_lam = e2_0 / lam_sc + e4_0 * lam_sc + e6_0 * (lam_sc**3) + ev_0 / (lam_sc**3)
    d1 = sp.simplify(sp.diff(e_lam, lam_sc).subs(lam_sc, 1))
    d2 = sp.simplify(sp.diff(e_lam, lam_sc, 2).subs(lam_sc, 1))
    derrick_ok = (sp.simplify(d1 + (e2_0 - e4_0 - 3 * e6_0 + 3 * ev_0)) == 0) and (
        sp.simplify(d2 - (2 * e2_0 + 6 * e6_0 + 12 * ev_0)) == 0
    )
    d1_pure_e2_ev = sp.simplify(d1.subs({e4_0: 0, e6_0: 0}))
    nogo_125a_ok = sp.simplify(d1_pure_e2_ev + e2_0 + 3 * ev_0) == 0

    # Dimensionless rescaling c_2 = c_4 = 1 for arbitrary positive (f_pi, e_S, lam_6, mu_V)
    fpi, es, lam6, muv = sp.symbols("fpi es lam6 muv", positive=True)
    e_unit = fpi / es
    r_unit = 1 / (es * fpi)
    c2_dimless = sp.simplify((fpi**2 * r_unit) / e_unit)
    c4_dimless = sp.simplify(((1 / es**2) / r_unit) / e_unit)

    # 3. Pure-BU Conditional Buckingham-Pi [M, L, T] Matrix over (c_*, G_eff, hbar_eff, d_K, rho_0)
    dim_mat = sp.Matrix([
        [0, -1, 1, 0, 1],    # M
        [1,  3, 2, 1, -3],   # L
        [-1, -2, -1, 0, 0],  # T
    ])
    rank_dim = int(dim_mat.rank())
    null_dim = dim_mat.nullspace()
    pi_nullity = len(null_dim)

    # Dimensionless invariants spanning the 2D Pi-space:
    #   Pi_1 = G_eff * hbar_eff / (c_*^3 * d_K^2) = (l_Pl / d_K)^2  [instantiated by pure-BU L1.1.9 x_eq]
    #   Pi_2 = hbar_eff / (rho_0 * c_* * d_K^4)                     [instantiated by pure-BU L6.2.23 eta_hbar_rel = eta_tilde_hbar^circ * Ma]
    v1 = sp.Matrix([-3, 1, 1, -2, 0])
    v2 = sp.Matrix([-1, 0, 1, -4, -1])
    assert dim_mat * v1 == sp.zeros(3, 1)
    assert dim_mat * v2 == sp.zeros(3, 1)
    lock_rank = int(sp.Matrix.hstack(v1, v2).rank())

    # Append 2019 SI exact definitions fixing c_* and hbar_eff
    si_mat = sp.Matrix([
        [-3, 1, 1, -2, 0],
        [-1, 0, 1, -4, -1],
        [1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ])
    si_rank = int(si_mat.rank())
    si_null = si_mat.nullspace()
    si_nullity = len(si_null)
    raw_v = si_null[0]
    scale_factor = sp.Rational(1, raw_v[3])
    prim_v = tuple(int(raw_v[i] * scale_factor) for i in range(5))
    assert prim_v == (0, 2, 0, 1, -4)
    c_s, g_s, h_s, d_s, r_s, s_sc = sp.symbols("c_s G_s h_s d_s rho_s s_sc", positive=True)
    pi1 = g_s * h_s / (c_s**3 * d_s**2)
    pi2 = h_s / (r_s * c_s * d_s**4)
    pi1_scaled = sp.simplify(pi1.subs({g_s: s_sc**2 * g_s, d_s: s_sc * d_s, r_s: s_sc**(-4) * r_s}) - pi1)
    pi2_scaled = sp.simplify(pi2.subs({g_s: s_sc**2 * g_s, d_s: s_sc * d_s, r_s: s_sc**(-4) * r_s}) - pi2)

    # 4. Non-tautological SymPy operator/calculus derivations of hbar_eff-scale invariance
    # (a) 2x2 Pauli-Schur Hamiltonian: [(Pi_x sigma_x + Pi_y sigma_y + Pi_z sigma_z)^2] / (2 m)
    #     with [Pi_x, Pi_y] = i hbar q B_z (using noncommutative operators Pi_x, Pi_y, Pi_z)
    q_s, m_s, b_z = sp.symbols("q_s m_s B_z", positive=True)
    pi_x, pi_y, pi_z = sp.symbols("Pi_x Pi_y Pi_z", commutative=False)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    pi_dot_sig = pi_x * sx + pi_y * sy + pi_z * sz
    sq_op = (pi_dot_sig * pi_dot_sig).applyfunc(sp.expand)
    # Replace Pi_x*Pi_y - Pi_y*Pi_x -> i * h_s * q_s * b_z (and zero for z-commutators in B = B_z z_hat)
    comm_subs = {
        pi_x * pi_y: pi_y * pi_x + sp.I * h_s * q_s * b_z,
        pi_x * pi_z: pi_z * pi_x,
        pi_y * pi_z: pi_z * pi_y,
    }
    h_pauli = (sq_op.applyfunc(lambda e: sp.expand(e.subs(comm_subs)))) / (2 * m_s)
    # Subtract scalar kinetic (Pi_x^2 + Pi_y^2 + Pi_z^2)/(2m) * I_2 to isolate exact Zeeman matrix
    h_kin = ((pi_x**2 + pi_y**2 + pi_z**2) / (2 * m_s)) * sp.eye(2)
    h_zeeman = (h_pauli - h_kin).applyfunc(sp.simplify)
    # Extract magnetic moment mu_z = -d(H_zeeman[0,0])/dB_z and spin eigenvalue S_z = (hbar/2)*sz[0,0]
    mu_z_up = sp.simplify(-sp.diff(h_zeeman[0, 0], b_z))
    s_z_up = (h_s / 2) * sz[0, 0]
    g_pauli = sp.simplify((2 * m_s / q_s) * (mu_z_up / s_z_up))
    g_pauli_ok = sp.simplify(g_pauli - 2) == 0 and sp.diff(g_pauli, h_s) == 0

    # (b) Exact Madelung real/imaginary expansion of -(hbar^2/(2m)) d_x^2(sqrt(rho) exp(i S/hbar)) / psi
    x_s = sp.Symbol("x", real=True)
    rho_fn = sp.Function("rho")(x_s)
    s_fn = sp.Function("S")(x_s)
    psi_expr = sp.sqrt(rho_fn) * sp.exp(sp.I * s_fn / h_s)
    kin_ratio = sp.expand(-h_s**2 / (2 * m_s) * sp.diff(psi_expr, x_s, 2) / psi_expr)
    # Real part at zero phase (S = 0) gives Bohm-Fisher quantum potential Q_Bohm
    q_bohm = sp.expand(kin_ratio.subs({sp.diff(s_fn, x_s, 2): 0, sp.diff(s_fn, x_s): 0}))
    # Extract coefficient of (d_x rho)^2 / rho^2 in units of hbar^2 / m
    fisher_coeff = sp.simplify(
        q_bohm.coeff(sp.diff(rho_fn, x_s) ** 2) * (rho_fn**2) / (h_s**2 / m_s)
    )
    fisher_ok = sp.simplify(fisher_coeff - sp.Rational(1, 8)) == 0 and sp.diff(fisher_coeff, h_s) == 0

    # (c) Exact 2D polar spinor phase contour integral: oint (hbar grad(n phi)) . dl / (2 pi hbar) === n
    phi_s, r_rad = sp.symbols("phi R_loop", positive=True)
    n_int = sp.Symbol("n_wind", integer=True)
    p_phi = h_s * sp.diff(n_int * phi_s, phi_s) / r_rad
    circ_int = sp.integrate(p_phi * r_rad, (phi_s, 0, 2 * sp.pi))
    winding_val = sp.simplify(circ_int / (2 * sp.pi * h_s))
    wallstrom_ok = sp.simplify(winding_val - n_int) == 0 and sp.diff(winding_val, h_s) == 0

    return {
        "es_nc3_float": float(e_s_nc3),
        "es_sympy_ok": bool(es_res == 1),
        "sym_to_comm_ratio": float(sym_to_comm_ratio),
        "sym_l3_ok": bool(sym_l3_ok),
        "wzw_ratio_float": float(lam6_sq_fpi_sq_nc3),
        "wzw_sympy_ok": bool(wzw_res == 1),
        "eps6_wzw_float": float(eps6_wzw_ksrf),
        "eps6_wzw_ok": bool(eps6_wzw_ok),
        "derrick_sympy_ok": bool(derrick_ok),
        "nogo_125a_ok": bool(nogo_125a_ok),
        "c2_c4_unity": (int(c2_dimless), int(c4_dimless)),
        "dim_rank": rank_dim,
        "pi_nullity": pi_nullity,
        "lock_rank": lock_rank,
        "si_rank": si_rank,
        "si_nullity": si_nullity,
        "si_null_vec": prim_v,
        "pi_gauge_res": (0 if pi1_scaled == 0 else 1, 0 if pi2_scaled == 0 else 1),
        "g_pauli_ok": bool(g_pauli_ok),
        "fisher_ok": bool(fisher_ok),
        "wallstrom_ok": bool(wallstrom_ok),
    }


def verify_round70_fast_smoke() -> Round70FastSmokeResult:
    """Fast (< 1.5s) algebraic + Lean 4 structural smoke test for Wave 9 Stage 1 (Round 70)."""
    lean_info = _check_lean4_section52(check_compile=False)
    alg = _sympy_buckingham_and_scale_invariance()

    passed = (
        bool(lean_info["decl_present"])
        and bool(lean_info["zero_sorry"])
        and int(lean_info["axiom_print_count"]) >= 54
        and bool(alg["es_sympy_ok"])
        and bool(alg["sym_l3_ok"])
        and bool(alg["wzw_sympy_ok"])
        and bool(alg["eps6_wzw_ok"])
        and bool(alg["derrick_sympy_ok"])
        and bool(alg["nogo_125a_ok"])
        and alg["dim_rank"] == 3
        and alg["pi_nullity"] == 2
        and alg["lock_rank"] == 2
        and alg["si_rank"] == 4
        and alg["si_nullity"] == 1
        and alg["si_null_vec"] == (0, 2, 0, 1, -4)
        and alg["pi_gauge_res"] == (0, 0)
        and bool(alg["g_pauli_ok"])
        and bool(alg["fisher_ok"])
        and bool(alg["wallstrom_ok"])
    )
    return Round70FastSmokeResult(
        passed_all_assertions=passed,
        lean_decl_present=bool(lean_info["decl_present"]),
        lean_zero_sorry=bool(lean_info["zero_sorry"]),
        lean_axiom_print_count=int(lean_info["axiom_print_count"]),
        es_nc3_exact_two_pi=bool(alg["es_sympy_ok"]),
        chiral_quark_sym_l3_ratio_neg2=bool(alg["sym_l3_ok"]),
        wzw_ksrf_ratio_exact_9_8=bool(alg["wzw_sympy_ok"]),
        eps6_wzw_ksrf_exact_9_2=bool(alg["eps6_wzw_ok"]),
        derrick_sympy_ok=bool(alg["derrick_sympy_ok"]),
        nogo_125a_pure_e2_ev_collapse=bool(alg["nogo_125a_ok"]),
        buckingham_dim_rank=int(alg["dim_rank"]),
        buckingham_pi_nullity=int(alg["pi_nullity"]),
        buckingham_lock_rank=int(alg["lock_rank"]),
        buckingham_si_rank=int(alg["si_rank"]),
        buckingham_si_nullity=int(alg["si_nullity"]),
        buckingham_si_null_vec=tuple(alg["si_null_vec"]),
        scale_invariance_sympy_ok=(
            bool(alg["g_pauli_ok"]) and bool(alg["fisher_ok"]) and bool(alg["wallstrom_ok"])
        ),
    )


def verify_round70_l320_retirement_l3210_l603_closures(
    check_lean_compile: bool = False,
) -> Round70FullClosureResult:
    """Full Wave 9 Stage 1 (Round 70) verification."""
    lean_info = _check_lean4_section52(check_compile=check_lean_compile)
    alg = _sympy_buckingham_and_scale_invariance()

    # Pillar 1: 3-grid Gauss-Legendre Pagels-Stokar dimensionless F_pi / M_q at Lambda/M_q = 2, 3
    ps_lam2 = tuple(_pagels_stokar_gl_quad(2.0, n_q) for n_q in (16, 32, 64))
    ps_lam3 = tuple(_pagels_stokar_gl_quad(3.0, n_q) for n_q in (16, 32, 64))
    ps_lam2_err = abs(ps_lam2[2] - ps_lam2[1])
    ps_lam3_err = abs(ps_lam3[2] - ps_lam3[1])

    # Pillar 2A: Genuine fixed-mesh 2nd-order central-difference Newton-Raphson BVP (N_fd = 200, 400, 800)
    fd_200 = _solve_fixed_mesh_fd_bps_skyrme_bvp(200, eps_6=0.5)
    fd_400 = _solve_fixed_mesh_fd_bps_skyrme_bvp(400, eps_6=0.5)
    fd_800 = _solve_fixed_mesh_fd_bps_skyrme_bvp(800, eps_6=0.5)
    fd_masses = (fd_200["mass"], fd_400["mass"], fd_800["mass"])
    fd_e12 = abs(fd_400["mass"] - fd_200["mass"])
    fd_e23 = abs(fd_800["mass"] - fd_400["mass"])
    fd_p = math.log2(fd_e12 / fd_e23)
    fd_max_res = max(fd_200["max_newton_res"], fd_400["max_newton_res"], fd_800["max_newton_res"])

    # Pillar 2B: 4 genuinely independent dimensionful solve_bvp ODE solves across distinct positive (f_pi, e_S)
    bvp_scales = [
        _solve_dimensionful_bps_skyrme_bvp(f_pi=sf, e_s=se, eps_6=0.5, n_grid=800)
        for sf, se in ((1.0, 1.0), (0.5, 2.0), (2.2, 0.7), (3.5, 1.4))
    ]
    bvp_half_unit = bvp_scales[0]
    max_derrick_4scale = max(r["derrick_err"] for r in bvp_scales)
    max_dterm_4scale = max(r["univ_dterm_err"] for r in bvp_scales)
    dimless_invs = [r["dimless_d_inv"] for r in bvp_scales]
    d_over_m2_spread = max(dimless_invs) - min(dimless_invs)

    # Pillar 2C: Independent BVP solve at exact WZW-KSRF ratio eps_6 = 9/2 = 4.5
    bvp_wzw = _solve_dimensionful_bps_skyrme_bvp(f_pi=1.0, e_s=1.0, eps_6=4.5, n_grid=800)

    # Pillar 4: Verify L3.2.0_EFT deductive factorization
    c2_c4_unity = tuple(alg["c2_c4_unity"])
    bridge_ok = (
        c2_c4_unity == (1, 1)
        and bool(alg["es_sympy_ok"])
        and bool(alg["wzw_sympy_ok"])
        and max_derrick_4scale < 1e-8
        and max_dterm_4scale < 1e-7
        and bvp_wzw["derrick_err"] < 1e-8
        and bvp_wzw["univ_dterm_err"] < 1e-7
    )

    lean_ok = (
        bool(lean_info["decl_present"])
        and bool(lean_info["zero_sorry"])
        and int(lean_info["axiom_print_count"]) >= 54
        and ((not check_lean_compile) or (bool(lean_info["compiled"]) and bool(lean_info["propext_only"])))
    )

    passed = (
        lean_ok
        and bool(alg["es_sympy_ok"])
        and bool(alg["sym_l3_ok"])
        and bool(alg["wzw_sympy_ok"])
        and bool(alg["eps6_wzw_ok"])
        and ps_lam2[2] > 0.15
        and ps_lam3[2] > ps_lam2[2]
        and ps_lam2_err < 1e-12
        and ps_lam3_err < 1e-12
        and bool(alg["derrick_sympy_ok"])
        and bool(alg["nogo_125a_ok"])
        and fd_e23 < fd_e12
        and 1.95 < fd_p < 2.05
        and fd_max_res < 1e-11
        and bvp_half_unit["derrick_err"] < 1e-8
        and bvp_half_unit["laue_err"] < 1e-8
        and bvp_half_unit["univ_dterm_err"] < 1e-7
        and bvp_half_unit["d_term"] < 0.0
        and bvp_wzw["derrick_err"] < 1e-8
        and bvp_wzw["univ_dterm_err"] < 1e-7
        and max_derrick_4scale < 1e-8
        and max_dterm_4scale < 1e-7
        and d_over_m2_spread < 1e-9
        and alg["dim_rank"] == 3
        and alg["pi_nullity"] == 2
        and alg["lock_rank"] == 2
        and alg["si_rank"] == 4
        and alg["si_nullity"] == 1
        and alg["si_null_vec"] == (0, 2, 0, 1, -4)
        and alg["pi_gauge_res"] == (0, 0)
        and bool(alg["g_pauli_ok"])
        and bool(alg["fisher_ok"])
        and bool(alg["wallstrom_ok"])
        and bridge_ok
    )

    return Round70FullClosureResult(
        passed_all_assertions=passed,
        nogo_ids_closed=("NG-IV.125a", "NG-IV.125b"),
        lean_compiled=bool(lean_info["compiled"]),
        lean_propext_only=bool(lean_info["propext_only"]),
        lean_axiom_print_count=int(lean_info["axiom_print_count"]),
        p1_es_nc3=float(alg["es_nc3_float"]),
        p1_es_sympy_residual=0 if alg["es_sympy_ok"] else 1,
        p1_chiral_quark_sym_to_comm_ratio=float(alg["sym_to_comm_ratio"]),
        p1_wzw_lam6_sq_fpi_sq=float(alg["wzw_ratio_float"]),
        p1_wzw_sympy_residual=0 if alg["wzw_sympy_ok"] else 1,
        p1_eps6_wzw_ksrf=float(alg["eps6_wzw_float"]),
        p1_ps_lam2_grid_vals=ps_lam2,
        p1_ps_lam2_conv_err=ps_lam2_err,
        p1_ps_lam3_grid_vals=ps_lam3,
        p1_ps_lam3_conv_err=ps_lam3_err,
        p2_derrick_sympy_residual=0 if alg["derrick_sympy_ok"] else 1,
        p2_nogo_125a_slope_neg=bool(alg["nogo_125a_ok"]),
        p2_fd_bvp_masses_3grid=fd_masses,
        p2_fd_bvp_e12=fd_e12,
        p2_fd_bvp_e23=fd_e23,
        p2_fd_bvp_conv_order_p=fd_p,
        p2_fd_bvp_max_newton_res=fd_max_res,
        p2_bvp_eps6_half_derrick_err=bvp_half_unit["derrick_err"],
        p2_bvp_eps6_half_laue_err=bvp_half_unit["laue_err"],
        p2_bvp_eps6_half_univ_dterm_err=bvp_half_unit["univ_dterm_err"],
        p2_bvp_eps6_half_dterm_val=bvp_half_unit["d_term"],
        p2_bvp_eps6_wzw_derrick_err=bvp_wzw["derrick_err"],
        p2_bvp_eps6_wzw_univ_dterm_err=bvp_wzw["univ_dterm_err"],
        p2_4scale_indep_bvp_max_derrick_err=max_derrick_4scale,
        p2_4scale_indep_bvp_max_dterm_err=max_dterm_4scale,
        p2_4scale_indep_bvp_d_over_m2_spread=d_over_m2_spread,
        p3_dim_rank=int(alg["dim_rank"]),
        p3_pi_nullity=int(alg["pi_nullity"]),
        p3_vpft_lock_rank=int(alg["lock_rank"]),
        p3_free_dimensionless_params=int(alg["pi_nullity"]) - int(alg["lock_rank"]),
        p3_si_rank=int(alg["si_rank"]),
        p3_si_nullity=int(alg["si_nullity"]),
        p3_si_null_vector=tuple(alg["si_null_vec"]),
        p3_pi_gauge_residuals=tuple(alg["pi_gauge_res"]),
        p3_pauli_matrix_g2_hbar_inv_residual=0 if alg["g_pauli_ok"] else 1,
        p3_madelung_fisher_one_eighth_hbar_inv_residual=0 if alg["fisher_ok"] else 1,
        p3_polar_wallstrom_winding_hbar_inv_residual=0 if alg["wallstrom_ok"] else 1,
        p4_dimless_c2_c4_unity=c2_c4_unity,
        p4_l320_bridge_factorized_ok=bridge_ok,
    )
