"""Thin DAG Dataclass Wrapper for Wave 11 Stage 3A / Round 74 (`L4.4.14` `CERTIFIED_BU`
Narrowing `L4.4.0b_EFT`, `NG-IV.128a/b/c`, Core Lean 4 §56).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round74_sagnac_clock_vortex_confinement_interacting_creutz_transfer_and_local_nyquist import (
    run_round74_fast_smoke,
    run_round74_full_core,
    verify_zero_exploratory_imports,
)


@dataclass(frozen=True)
class Round74FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sympy_quad_zero: bool
    sympy_det_euc: int
    sympy_det_neg_lor: int
    sympy_lor_inv_ok: bool
    creutz_m2_max_gauss_err: float
    creutz_m2_min_lam: float
    creutz_m2_max_unit_err: float
    trotter_m2_order_range: Tuple[float, float]
    global_clock_inband_max_err: float
    global_clock_oob_min_err: float
    qca_rdm_diff_n6_n8_max: float
    dist_clock_max_err: float


@dataclass(frozen=True)
class Round74FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    # Pillar 1
    p1_sympy_quad_zero: bool
    p1_max_df_curl_free: float
    p1_df_gravitomagnetic_l6_l8: Tuple[float, float]
    p1_z4_dis_l6_r_clock: float
    p1_z4_dis_l6_rho_vortex: float
    p1_z4_ord_l6_r_clock: float
    p1_z4_ord_l6_rho_vortex: float
    p1_d4_dis_l4_r_clock: float
    p1_d4_dis_l4_rho_vortex: float
    p1_d4_dis_l6_r_clock: float
    p1_d4_dis_l6_rho_vortex: float
    p1_d4_ord_l4_r_clock: float
    p1_d4_ord_l4_rho_vortex: float
    p1_d4_ord_l6_r_clock: float
    p1_d4_ord_l6_rho_vortex: float
    # Pillar 2
    p2_max_herm_err: float
    p2_max_gauss_err: float
    p2_min_lam_int: float
    p2_max_unit_err: float
    p2_eb_asym_min: float
    p2_eb_asym_max: float
    p2_trotter_order_range: Tuple[float, float]
    p2_os_1tri_viol: int
    p2_os_1tri_min_eval: float
    p2_os_1tri_min_k_weight: float
    p2_os_sym_viol: int
    p2_os_sym_min_eval: float
    # Pillar 3
    p3_global_clock_inband_max_err: float
    p3_global_clock_oob_min_err: float
    p3_qca_rdm_diff_n4: float
    p3_qca_rdm_diff_n6_n8_max: float
    p3_dist_clock_max_err: float
    p3_dist_clock_exact_ising_max_err: float


def verify_round74_fast_smoke() -> Round74FastSmokeResult:
    d = run_round74_fast_smoke()
    return Round74FastSmokeResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        lean_decl_present=d["lean"]["lean_decl_present"],
        lean_zero_sorry=d["lean"]["lean_zero_sorry"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        sympy_quad_zero=d["sym"]["sympy_quad_zero"],
        sympy_det_euc=d["sym"]["sympy_det_euc"],
        sympy_det_neg_lor=d["sym"]["sympy_det_neg_lor"],
        sympy_lor_inv_ok=d["sym"]["sympy_lor_inv_ok"],
        creutz_m2_max_gauss_err=d["ct_m2"]["max_gauss_err"],
        creutz_m2_min_lam=d["ct_m2"]["min_lam_int"],
        creutz_m2_max_unit_err=d["ct_m2"]["max_unit_err"],
        trotter_m2_order_range=d["ct_m2"]["trotter_order_range"],
        global_clock_inband_max_err=d["p3"]["global_clock_inband_max_err"],
        global_clock_oob_min_err=d["p3"]["global_clock_oob_min_err"],
        qca_rdm_diff_n6_n8_max=d["p3"]["qca_rdm_diff_n6_n8_max"],
        dist_clock_max_err=d["p3"]["dist_clock_max_err"],
    )


def verify_round74_l4414_closures(check_lean_compile: bool = True) -> Round74FullResult:
    d = run_round74_full_core(check_lean_compile=check_lean_compile)
    p1, p2, p3 = d["p1"], d["p2"], d["p3"]
    return Round74FullResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        nogo_ids_closed=d["nogo_ids_closed"],
        lean_compiled=d["lean"]["lean_compiled"],
        lean_propext_only=d["lean"]["lean_propext_only"],
        lean_zero_warnings=d["lean"]["lean_zero_warnings"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        p1_sympy_quad_zero=p1["sympy_quad_zero"],
        p1_max_df_curl_free=p1["max_df_curl_free"],
        p1_df_gravitomagnetic_l6_l8=p1["df_gravitomagnetic_l6_l8"],
        p1_z4_dis_l6_r_clock=p1["z4_dis_l6"]["r_clock"],
        p1_z4_dis_l6_rho_vortex=p1["z4_dis_l6"]["rho_vortex"],
        p1_z4_ord_l6_r_clock=p1["z4_ord_l6"]["r_clock"],
        p1_z4_ord_l6_rho_vortex=p1["z4_ord_l6"]["rho_vortex"],
        p1_d4_dis_l4_r_clock=p1["d4_dis_l4"]["r_clock"],
        p1_d4_dis_l4_rho_vortex=p1["d4_dis_l4"]["rho_vortex"],
        p1_d4_dis_l6_r_clock=p1["d4_dis_l6"]["r_clock"],
        p1_d4_dis_l6_rho_vortex=p1["d4_dis_l6"]["rho_vortex"],
        p1_d4_ord_l4_r_clock=p1["d4_ord_l4"]["r_clock"],
        p1_d4_ord_l4_rho_vortex=p1["d4_ord_l4"]["rho_vortex"],
        p1_d4_ord_l6_r_clock=p1["d4_ord_l6"]["r_clock"],
        p1_d4_ord_l6_rho_vortex=p1["d4_ord_l6"]["rho_vortex"],
        p2_max_herm_err=p2["max_herm_err"],
        p2_max_gauss_err=p2["max_gauss_err"],
        p2_min_lam_int=p2["min_lam_int"],
        p2_max_unit_err=p2["max_unit_err"],
        p2_eb_asym_min=p2["eb_asym_min"],
        p2_eb_asym_max=p2["eb_asym_max"],
        p2_trotter_order_range=p2["trotter_order_range"],
        p2_os_1tri_viol=p2["os_1tri_viol"],
        p2_os_1tri_min_eval=p2["os_1tri_min_eval"],
        p2_os_1tri_min_k_weight=p2["os_1tri_min_k_weight"],
        p2_os_sym_viol=p2["os_sym_viol"],
        p2_os_sym_min_eval=p2["os_sym_min_eval"],
        p3_global_clock_inband_max_err=p3["global_clock_inband_max_err"],
        p3_global_clock_oob_min_err=p3["global_clock_oob_min_err"],
        p3_qca_rdm_diff_n4=p3["qca_rdm_diff_n4"],
        p3_qca_rdm_diff_n6_n8_max=p3["qca_rdm_diff_n6_n8_max"],
        p3_dist_clock_max_err=p3["dist_clock_max_err"],
        p3_dist_clock_exact_ising_max_err=p3["dist_clock_exact_ising_max_err"],
    )
