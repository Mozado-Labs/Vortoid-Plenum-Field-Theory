"""VPFT Round 82 DAG Wrapper (`L8.1.11` `CERTIFIED_BU`, Run #1 Cosmology 2025-2026
Confrontation: Kalb-Ramond Stiff-Kination Inflation vs. ACT DR6, Non-SUSY 4-Form Scale &
NEC Thawing vs. DESI DR2 Table IV, and Polycrystalline Birefringence vs. SPT-3G,
`NG-IV.133a/b`, Core Lean 4 §64).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round82_kr_kination_starobinsky_ns_nonsusy_4form_desi_dr2_and_birefringence import (
    run_round82_fast_smoke,
    run_round82_full_core,
)


@dataclass(frozen=True)
class Round82FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    p1_staro_pot_ok: bool
    p1_dn_sympy_ok: bool
    p1_ns_ode_51: float
    p1_ns_ode_68p5: float
    p2_twofluid_sympy_ok: bool
    p2_z_ph_ok: bool
    p2_min_weff_fine: float
    p2_nec_h_ceiling_ok: bool
    p3_parity_even_ok: bool
    p3_haar_mean_ok: bool
    p3_rw_slope: float


@dataclass(frozen=True)
class Round82FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, str]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    p1_dn_sympy_ok: bool
    p1_p_kg_rk4: float
    p1_ns_ode_51: float
    p1_ns_ode_65: float
    p1_ns_ode_68p5: float
    p1_r_ode_68p5: float
    p2_twofluid_sympy_ok: bool
    p2_z_ph_ok: bool
    p2_p_4f_rk4: float
    p2_min_weff_fine: float
    p2_wall_early_fine: float
    p2_nec_h_ceiling_ok: bool
    p3_parity_even_ok: bool
    p3_haar_mean_ok: bool
    p3_rw_slope: float
    p3_mean_consistent_zero: bool
    p4_pull_w0: float
    p4_t_dom_pgw_floor_gev: float
    p4_ns_kr_1e8: float
    p4_pull_kr_1e8: float
    p4_dneff_pgw_1e8: float
    p4_ns_kr_pgw: float
    p4_pull_kr_pgw: float
    p4_r_kr_pgw: float
    p4_dneff_pgw_floor: float
    p4_dneff_pgw_few: float
    p4_dneff_pgw_50mev: float
    p4_dneff_kr_50mev: float
    p4_nonsusy_de_enclosed: bool
    p4_th100_planck_err: float
    p4_lcdm_tot_06: float
    p4_grain4f_bao_06: float
    p4_grain4f_cmb_06: float
    p4_grain4f_tot_06: float
    p4_grain4f_chi2_dof_06: float
    p4_grain4f_tot_10: float
    p4_grain4f_tot_14: float
    p4_grain4f_w0_06: float
    p4_grain4f_wa_06: float
    p4_cpl_w_z1_06: float
    p4_c2_casimir: float
    p4_dphi_1dom_rad: float
    p4_a_cb_vpft_rad2: float


def verify_round82_fast_smoke() -> Round82FastSmokeResult:
    d = run_round82_fast_smoke(check_lean_compile=False)
    lean, p1, p2, p3 = d["lean"], d["pillar1"], d["pillar2"], d["pillar3"]
    return Round82FastSmokeResult(
        passed_all_assertions=bool(d["passed"]),
        zero_exploratory_imports=bool(d["ast_ok"]),
        lean_decl_present=bool(lean["decl_present"]),
        lean_zero_sorry=bool(lean["zero_sorry"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p1_staro_pot_ok=bool(p1["staro_pot_ok"]),
        p1_dn_sympy_ok=bool(p1["dn_sympy_ok"]),
        p1_ns_ode_51=float(p1["ns_ode_51"]),
        p1_ns_ode_68p5=float(p1["ns_ode_68p5"]),
        p2_twofluid_sympy_ok=bool(p2["twofluid_sympy_ok"]),
        p2_z_ph_ok=bool(p2["z_ph_ok"]),
        p2_min_weff_fine=float(p2["min_weff_fine"]),
        p2_nec_h_ceiling_ok=bool(p2["nec_h_ceiling_ok"]),
        p3_parity_even_ok=bool(p3["parity_even_ok"]),
        p3_haar_mean_ok=bool(p3["haar_mean_ok"]),
        p3_rw_slope=float(p3["rw_slope"]),
    )


def verify_round82_l8111_cosmo_2025_confrontation(
    check_lean_compile: bool = True,
) -> Round82FullResult:
    d = run_round82_full_core(check_lean_compile=check_lean_compile)
    lean, p1, p2, p3, p4 = d["lean"], d["pillar1"], d["pillar2"], d["pillar3"], d["pillar4"]
    f06 = p4["fits_by_mnu"][0.06]
    f10 = p4["fits_by_mnu"][0.10]
    f14 = p4["fits_by_mnu"][0.14]
    return Round82FullResult(
        passed_all_assertions=bool(d["passed"]),
        zero_exploratory_imports=bool(d["ast_ok"]),
        nogo_ids_closed=("NG-IV.133a", "NG-IV.133b"),
        lean_compiled=bool(lean["lean_compiled"]),
        lean_propext_only=bool(lean["lean_propext_only"]),
        lean_zero_warnings=bool(lean["lean_zero_warnings"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p1_dn_sympy_ok=bool(p1["dn_sympy_ok"]),
        p1_p_kg_rk4=float(p1["p_kg_rk4"]),
        p1_ns_ode_51=float(p1["ns_ode_51"]),
        p1_ns_ode_65=float(p1["ns_ode_65"]),
        p1_ns_ode_68p5=float(p1["ns_ode_68p5"]),
        p1_r_ode_68p5=float(p1["r_ode_68p5"]),
        p2_twofluid_sympy_ok=bool(p2["twofluid_sympy_ok"]),
        p2_z_ph_ok=bool(p2["z_ph_ok"]),
        p2_p_4f_rk4=float(p2["p_4f_rk4"]),
        p2_min_weff_fine=float(p2["min_weff_fine"]),
        p2_wall_early_fine=float(p2["wall_early_fine"]),
        p2_nec_h_ceiling_ok=bool(p2["nec_h_ceiling_ok"]),
        p3_parity_even_ok=bool(p3["parity_even_ok"]),
        p3_haar_mean_ok=bool(p3["haar_mean_ok"]),
        p3_rw_slope=float(p3["rw_slope"]),
        p3_mean_consistent_zero=bool(p3["mean_consistent_zero"]),
        p4_pull_w0=float(p4["pull_w0"]),
        p4_t_dom_pgw_floor_gev=float(p4["t_dom_pgw_floor_gev"]),
        p4_ns_kr_1e8=float(p4["ns_kr_1e8"]),
        p4_pull_kr_1e8=float(p4["pull_kr_1e8"]),
        p4_dneff_pgw_1e8=float(p4["dneff_pgw_1e8"]),
        p4_ns_kr_pgw=float(p4["ns_kr_pgw"]),
        p4_pull_kr_pgw=float(p4["pull_kr_pgw"]),
        p4_r_kr_pgw=float(p4["r_kr_pgw"]),
        p4_dneff_pgw_floor=float(p4["dneff_pgw_floor"]),
        p4_dneff_pgw_few=float(p4["dneff_pgw_few"]),
        p4_dneff_pgw_50mev=float(p4["dneff_pgw_50mev"]),
        p4_dneff_kr_50mev=float(p4["dneff_kr_50mev"]),
        p4_nonsusy_de_enclosed=bool(p4["nonsusy_de_enclosed"]),
        p4_th100_planck_err=float(p4["th100_planck_err"]),
        p4_lcdm_tot_06=float(f06["lcdm"]["tot"]),
        p4_grain4f_bao_06=float(f06["grain4f"]["bao"]),
        p4_grain4f_cmb_06=float(f06["grain4f"]["cmb"]),
        p4_grain4f_tot_06=float(f06["grain4f"]["tot"]),
        p4_grain4f_chi2_dof_06=float(f06["grain4f"]["chi2_per_dof"]),
        p4_grain4f_tot_10=float(f10["grain4f"]["tot"]),
        p4_grain4f_tot_14=float(f14["grain4f"]["tot"]),
        p4_grain4f_w0_06=float(f06["grain4f"]["w0"]),
        p4_grain4f_wa_06=float(f06["grain4f"]["wa"]),
        p4_cpl_w_z1_06=float(f06["cpl"]["w_z1"]),
        p4_c2_casimir=float(p4["c2_casimir"]),
        p4_dphi_1dom_rad=float(p4["dphi_1dom_rad"]),
        p4_a_cb_vpft_rad2=float(p4["a_cb_vpft_rad2"]),
    )
