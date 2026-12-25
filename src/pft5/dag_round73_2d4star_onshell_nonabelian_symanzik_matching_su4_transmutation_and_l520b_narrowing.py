"""Thin DAG Dataclass Wrapper for Wave 10 Stage 3B / Round 73 (`L5.2.17` `CERTIFIED_BU`
Narrowing `L5.2.0b_EFT`, `NG-IV.127b/c/d`, Core Lean 4 §55).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round73_2d4star_onshell_nonabelian_symanzik_matching_su4_transmutation_and_l520b_narrowing import (
    run_round73_fast_smoke,
    run_round73_full_core,
    verify_zero_exploratory_imports,
)


@dataclass(frozen=True)
class Round73FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    n_bonds: int
    n_triangles: int
    n_rhombi: int
    symanzik_unique_ok: bool
    sunc_4sector_ok: bool
    expm_fd_err: float
    max_hol_l4: float
    max_xi_diff_l4: float
    f_tri_cal_err: float
    nogo_127c_ok: bool
    w_njl: float
    njl_tuning_eps1e4: float
    lambda_su4_over_mu_uv_mid: float


@dataclass(frozen=True)
class Round73FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    # Pillar 1
    p1_n_bonds: int
    p1_n_triangles: int
    p1_n_rhombi: int
    p1_area_iso_ok: bool
    p1_symanzik_unique_ok: bool
    p1_sunc_4sector_ok: bool
    # Pillar 2
    p2_expm_fd_err: float
    p2_max_hol_err: float
    p2_max_xi_diff_l4: float
    p2_f_tri_1tri_cal_err: float
    p2_f_tri_sym_l6_l8_l12: Tuple[float, float, float]
    p2_f_tri_sym_drift_8_12: float
    p2_c1_0_sym_l4_l6_l8: Tuple[float, float, float]
    p2_c1_m1_sym_l4_l6_l8: Tuple[float, float, float]
    p2_conv_order_p: float
    p2_c1_0_sym_ext: float
    p2_c1_m1_sym_ext: float
    p2_t1_sym_ptri_bond_su4_su2: Tuple[float, float]
    p2_t1_sym_ptri_vol_su4_su2: Tuple[float, float]
    p2_t1_sym_u0_bond_su4_su2: Tuple[float, float]
    p2_t1_1tri_ptri_bond_su4_su2: Tuple[float, float]
    p2_t1_1tri_ptri_vol_su4_su2: Tuple[float, float]
    # Pillar 3
    p3_nogo_127c_ok: bool
    p3_alpha4_uv: float
    p3_alpha_crit_su4: float
    p3_w_njl: float
    p3_g_crit_njl: float
    p3_njl_tuning_eps1e4: float
    p3_lambda_su4_over_mu_uv_mid: float
    p3_lambda_su4_over_mu_uv_window: Tuple[float, float]
    # Pillar 4 (quarantined EFT)
    p4_bond_encloses_all_3: bool
    p4_bond_aem_window: Tuple[float, float]
    p4_bond_s2w_window: Tuple[float, float]
    p4_bond_as_window: Tuple[float, float]
    p4_vol_encloses_all_3: bool
    p4_vol_aem_window: Tuple[float, float]
    p4_vol_s2w_window: Tuple[float, float]
    p4_vol_as_window: Tuple[float, float]
    p4_u0_encloses_all_3: bool
    p4_1tri_encloses_all_3: bool
    p4_lambda_su4_gev: float
    p4_f_ew_gev: float
    p4_kappa_v: float
    p4_delta_s: float


def verify_round73_fast_smoke() -> Round73FastSmokeResult:
    d = run_round73_fast_smoke()
    return Round73FastSmokeResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        lean_decl_present=d["lean"]["lean_decl_present"],
        lean_zero_sorry=d["lean"]["lean_zero_sorry"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        n_bonds=d["p1"]["n_bonds"],
        n_triangles=d["p1"]["n_triangles"],
        n_rhombi=d["p1"]["n_rhombi"],
        symanzik_unique_ok=d["p1"]["symanzik_unique_ok"],
        sunc_4sector_ok=d["p1"]["sunc_4sector_ok"],
        expm_fd_err=d["expm_fd_err"],
        max_hol_l4=d["max_hol_l4"],
        max_xi_diff_l4=d["max_xi_diff_l4"],
        f_tri_cal_err=d["f_tri_cal_err"],
        nogo_127c_ok=d["p3"]["nogo_127c_hermitian_neutral_ok"],
        w_njl=d["p3"]["w_njl"],
        njl_tuning_eps1e4=d["p3"]["njl_tuning_eps1e4"],
        lambda_su4_over_mu_uv_mid=d["p3"]["lambda_su4_over_mu_uv_mid"],
    )


def verify_round73_l5217_closures(check_lean_compile: bool = False) -> Round73FullResult:
    d = run_round73_full_core(check_lean_compile=check_lean_compile)
    p1, p2, p3, p4 = d["p1"], d["p2"], d["p3"], d["p4"]
    return Round73FullResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        nogo_ids_closed=tuple(d["nogo_ids_closed"]),
        lean_compiled=d["lean"]["lean_compiled"],
        lean_propext_only=d["lean"]["lean_propext_only"],
        lean_zero_warnings=d["lean"]["lean_zero_warnings"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        p1_n_bonds=p1["n_bonds"],
        p1_n_triangles=p1["n_triangles"],
        p1_n_rhombi=p1["n_rhombi"],
        p1_area_iso_ok=p1["area_iso_ok"],
        p1_symanzik_unique_ok=p1["symanzik_unique_ok"],
        p1_sunc_4sector_ok=p1["sunc_4sector_ok"],
        p2_expm_fd_err=p2["expm_fd_err"],
        p2_max_hol_err=p2["max_hol_err"],
        p2_max_xi_diff_l4=p2["max_xi_diff_l4"],
        p2_f_tri_1tri_cal_err=p2["f_tri_1tri_cal_err"],
        p2_f_tri_sym_l6_l8_l12=p2["f_tri_sym_l6_l8_l12"],
        p2_f_tri_sym_drift_8_12=p2["f_tri_sym_drift_8_12"],
        p2_c1_0_sym_l4_l6_l8=p2["c1_0_sym_l4_l6_l8"],
        p2_c1_m1_sym_l4_l6_l8=p2["c1_m1_sym_l4_l6_l8"],
        p2_conv_order_p=p2["conv_order_p"],
        p2_c1_0_sym_ext=p2["c1_0_sym_ext"],
        p2_c1_m1_sym_ext=p2["c1_m1_sym_ext"],
        p2_t1_sym_ptri_bond_su4_su2=p2["t1_sym_ptri_bond_su4_su2"],
        p2_t1_sym_ptri_vol_su4_su2=p2["t1_sym_ptri_vol_su4_su2"],
        p2_t1_sym_u0_bond_su4_su2=p2["t1_sym_u0_bond_su4_su2"],
        p2_t1_1tri_ptri_bond_su4_su2=p2["t1_1tri_ptri_bond_su4_su2"],
        p2_t1_1tri_ptri_vol_su4_su2=p2["t1_1tri_ptri_vol_su4_su2"],
        p3_nogo_127c_ok=p3["nogo_127c_hermitian_neutral_ok"],
        p3_alpha4_uv=p3["alpha4_uv"],
        p3_alpha_crit_su4=p3["alpha_crit_su4"],
        p3_w_njl=p3["w_njl"],
        p3_g_crit_njl=p3["g_crit_njl"],
        p3_njl_tuning_eps1e4=p3["njl_tuning_eps1e4"],
        p3_lambda_su4_over_mu_uv_mid=p3["lambda_su4_over_mu_uv_mid"],
        p3_lambda_su4_over_mu_uv_window=p3["lambda_su4_over_mu_uv_window"],
        p4_bond_encloses_all_3=p4["rg_bond"]["encloses_all_3"],
        p4_bond_aem_window=p4["rg_bond"]["aem_window"],
        p4_bond_s2w_window=p4["rg_bond"]["s2w_window"],
        p4_bond_as_window=p4["rg_bond"]["as_window"],
        p4_vol_encloses_all_3=p4["rg_vol"]["encloses_all_3"],
        p4_vol_aem_window=p4["rg_vol"]["aem_window"],
        p4_vol_s2w_window=p4["rg_vol"]["s2w_window"],
        p4_vol_as_window=p4["rg_vol"]["as_window"],
        p4_u0_encloses_all_3=p4["rg_u0_disclosed"]["encloses_all_3"],
        p4_1tri_encloses_all_3=p4["rg_1tri_nogo"]["encloses_all_3"],
        p4_lambda_su4_gev=p4["lambda_su4_gev"],
        p4_f_ew_gev=p4["f_ew_gev"],
        p4_kappa_v=p4["kappa_v"],
        p4_delta_s=p4["delta_s"],
    )


__all__ = [
    "Round73FastSmokeResult",
    "Round73FullResult",
    "verify_round73_fast_smoke",
    "verify_round73_l5217_closures",
    "verify_zero_exploratory_imports",
]
