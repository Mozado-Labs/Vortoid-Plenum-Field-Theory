"""DAG-facing wrapper for Wave 8 Stage 1 / Round 68 Pure-BU Closures
(`L4.4.11` `CERTIFIED_BU` & `L5.2.14` `CERTIFIED_BU`, `NG-IV.123a/b/c`, Core Lean 4 §50).

Standalone wrapper (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from pft5._round68_4d_24cell_selection_curved_redshift_lorentzian_unitarity_and_shamir_matching import (
    run_round68_fast_smoke_core,
    run_round68_full_core,
)


@dataclass(frozen=True)
class Round68FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    ordering_exact: bool
    ratio_24cell: str
    ratio_a4: str
    ratio_bcc3d: str
    ratio_prism: str
    ratio_z4: str
    tr16_equal_222: bool
    sin2_tw_exact: str
    desert_ratio_sm: str
    desert_ratio_k_invariant: bool
    phi_s9_branching_exact: bool
    ml_first_zero: str


@dataclass(frozen=True)
class Round68FullClosureResult:
    passed_all_assertions: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_axiom_print_count: int
    p1_ratio_24cell: str
    p1_p_dt: float
    p1_bragg_24cell_frac: float
    p1_n_active_24: int
    p1_lyapunov_monotone: bool
    p2_os_sca_16nn_viol: int
    p2_os_sca_24nn_min_eig: float
    p2_os_wil_24nn_min_eig: float
    p2_os_wil_16nn_r05_min_eig: float
    p2_os_sh4_24nn_min_eig: float
    p2_ctau_2d4_l8_df: float
    p2_ctau_2d4_l8_d2f: float
    p2_d2f_l4410_base: float
    p2_d2f_plus_phi_s9: float
    p2_compact_peierls_ze_zb_err: float
    p3_rf_star_l12: float
    p3_rf_err_l12: float
    p3_rf_rich_err: float
    p3_delta_f_rigid_minus_rs_l12: float
    p3_p_conv_rf_8_to_12: float
    p3_dirac_rf1_parity_err: float
    p3_dirac_delta_f_abs: float
    p3_max_unitarity_err_shamir_48: float
    p3_max_symplectic_err_em_gw: float
    p3_max_wick_pole_err: float
    p3_p_conv_by_axis: Dict[str, Tuple[float, float, float]]
    p4_nilp_err: float
    p4_ze_zb_l1_err: float
    p4_ir_res_ac4: float
    p4_c_plaq_err: float
    p4_i_tad_2d4_scalar: float
    p4_i_tad_2d4_ac4: float
    p4_i_tad_2d4_full12: float
    p4_ward_sh: float
    p4_ze_zb_sh: float
    p4_trace_12_vs_48_err: float
    p4_p1_sh12_lin: float
    p4_p1_sh12_lin_quad_diff: float
    p4_delta_a_sym_sh12: Dict[str, float]
    p4_delta_a_wil_sh12: Dict[str, float]
    p4_phi_s9_branching_exact: bool


def verify_round68_fast_smoke() -> Round68FastSmokeResult:
    d = run_round68_fast_smoke_core()
    return Round68FastSmokeResult(**d)


def verify_round68_l4411_and_l5214_closures(
    check_lean_compile: bool = False,
) -> Round68FullClosureResult:
    d = run_round68_full_core(check_lean_compile=check_lean_compile)
    p1, p2, p3, p4, lean = d["p1"], d["p2"], d["p3"], d["p4"], d["lean"]
    return Round68FullClosureResult(
        passed_all_assertions=bool(d["passed_all_assertions"]),
        nogo_ids_closed=tuple(d["nogo_ids_closed"]),
        lean_compiled=bool(lean["lean_compiled"]),
        lean_propext_only=bool(lean["lean_propext_only"]),
        lean_axiom_print_count=int(lean["lean_axiom_print_count"]),
        p1_ratio_24cell=str(p1["stars"]["4D_2D4star_24cell_F4_24star"]["c3_sq_over_c4"]),
        p1_p_dt=float(p1["p_dt"]),
        p1_bragg_24cell_frac=float(p1["bragg_24cell_frac"]),
        p1_n_active_24=int(p1["n_active_24"]),
        p1_lyapunov_monotone=bool(p1["lyapunov_monotone"]),
        p2_os_sca_16nn_viol=int(p2["os_sca_16nn"]["n_viol"]),
        p2_os_sca_24nn_min_eig=float(p2["os_sca_24nn"]["min_eig"]),
        p2_os_wil_24nn_min_eig=float(p2["os_wil_24nn_r1"]["min_eig"]),
        p2_os_wil_16nn_r05_min_eig=float(p2["os_wil_16nn_r05"]["min_eig"]),
        p2_os_sh4_24nn_min_eig=float(p2["os_sh4_24nn"]["min_eig"]),
        p2_ctau_2d4_l8_df=float(p2["ctau_2d4"][8]["df_tot"]),
        p2_ctau_2d4_l8_d2f=float(p2["ctau_2d4"][8]["d2f_tot"]),
        p2_d2f_l4410_base=float(p2["d2f_l4410_base"]),
        p2_d2f_plus_phi_s9=float(p2["d2f_plus_phi_s9"]),
        p2_compact_peierls_ze_zb_err=float(p2["compact_peierls_ze_zb_err"]),
        p3_rf_star_l12=float(p3["schwarzschild_by_L"][12]["rf_star"]),
        p3_rf_err_l12=float(p3["schwarzschild_by_L"][12]["abs_err"]),
        p3_rf_rich_err=float(p3["rf_rich_err"]),
        p3_delta_f_rigid_minus_rs_l12=float(p3["schwarzschild_by_L"][12]["delta_f_rigid_minus_rs"]),
        p3_p_conv_rf_8_to_12=float(p3["p_conv_rf_8_to_12"]),
        p3_dirac_rf1_parity_err=float(p3["dirac_rf1_parity_err"]),
        p3_dirac_delta_f_abs=float(p3["dirac_delta_f_abs"]),
        p3_max_unitarity_err_shamir_48=float(p3["max_unitarity_err_shamir_48"]),
        p3_max_symplectic_err_em_gw=float(p3["max_symplectic_err_em_gw"]),
        p3_max_wick_pole_err=float(p3["max_wick_pole_err"]),
        p3_p_conv_by_axis=dict(p3["p_conv_by_axis"]),
        p4_nilp_err=float(p4["nilp_err"]),
        p4_ze_zb_l1_err=float(p4["ze_zb_l1_err"]),
        p4_ir_res_ac4=float(p4["ir_res_ac4"]),
        p4_c_plaq_err=float(p4["c_plaq_err"]),
        p4_i_tad_2d4_scalar=float(p4["i_tad_2d4_scalar"]),
        p4_i_tad_2d4_ac4=float(p4["i_tad_2d4_ac4"]),
        p4_i_tad_2d4_full12=float(p4["i_tad_2d4_full12"]),
        p4_ward_sh=float(p4["ward_sh"]),
        p4_ze_zb_sh=float(p4["ze_zb_sh"]),
        p4_trace_12_vs_48_err=float(p4["trace_12_vs_48_err"]),
        p4_p1_sh12_lin=float(p4["p1_sh12_lin"]),
        p4_p1_sh12_lin_quad_diff=float(p4["p1_sh12_lin_quad_diff"]),
        p4_delta_a_sym_sh12=dict(p4["delta_a_sym_sh12"]),
        p4_delta_a_wil_sh12=dict(p4["delta_a_wil_sh12"]),
        p4_phi_s9_branching_exact=bool(p4["phi_s9_branching_exact"]),
    )
