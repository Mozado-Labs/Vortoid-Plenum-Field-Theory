r"""Cached Dataclass Wrapper for Round 61 Campaign Z6 (`L4.4.10` `CERTIFIED_BU`,
`L4.4.0b_EFT` `ACTIVE_EFT`, & Graduated `L4.4.9_OPEN_BOOST_CPS` `CONDITIONAL_EFT`).

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round61FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    sym_aether_inv_ok: bool
    sym_hexadecapole_ok: bool
    aether_iso_l4_max: float
    aether_aniso_l4_min: float


@dataclass(frozen=True)
class Round61BoostAndFourAetherResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    # Pillar 1 (NG-IV.116a)
    p1_sym_ok: bool
    p1_div_sl_at_lc: int
    p1_p_yoshida: float
    p1_disord_max_dh_l8: float
    p1_disord_r_l4: float
    p1_disord_r_l6: float
    p1_disord_r_l8: float
    p1_ord_r_l8: float
    p1_ord_vol_neut_l8: float
    p1_sambe_mod_norm: float
    p1_sambe_drift_12: float
    p1_sambe_drift_23: float
    p1_sambe_m3_abs_liv: float
    # Pillar 2 (NG-IV.116b)
    p2_octant_sym_err_l4: float
    p2_vec_xi_inv_err_l4: float
    p2_max_dewitt_err: float
    p2_df_tot_l4: float
    p2_df_tot_l6: float
    p2_df_tot_l8: float
    p2_d2f_tot_l4: float
    p2_d2f_tot_l6: float
    p2_d2f_tot_l8: float
    p2_d2f_dw48_l6: float
    p2_d2f_dw48_l8: float
    p2_d2f_s2_xi05_l6: float
    p2_d2f_s2_xi20_l6: float
    p2_p_l_tot: float
    p2_min_margin_l4: float
    p2_min_margin_l6: float
    p2_min_margin_l8: float
    p2_d2f_naive_l8: float
    p2_prism_bank_err: float
    p2_prism_df_dec1_l2: float
    p2_prism_df_ecr_l2: float
    p2_prism_df_dec1_l4: float
    p2_prism_df_ecr_l4: float
    # Pillar 3 (NG-IV.116c)
    p3_max_fourier_err: float
    p3_max_g5_herm_err: float
    p3_shamir_r01_conj_err: float
    p3_shamir_r01_ld_err: float
    p3_mc_l2_pe_z: float
    p3_mc_l2_kf_z: float
    p3_mc_l3_pe_z: float
    p3_mc_l3_kf_z: float
    p3_mc_l4_pe_z: float
    p3_mc_l4_kf_z: float
    p3_mc_l4_backreaction_std: float
    p3_mc_l2_shamir_pe_z: float
    p3_aniso_l3_pe_z: float
    p3_aniso_l3_kf_z: float
    # Pillar 4 (4-Aether + Multi-Species RG)
    p4_sym_ok: bool
    p4_qcd_shift_nullity_ok: bool
    p4_aether_realspace_bloch_err: float
    p4_aether_iso_max_l8: float
    p4_aether_aniso_c1_l8: float
    p4_aether_aniso_c2_l8: float
    p4_aether_aniso_c3_l8: float
    p4_aether_aniso_c4_l8: float
    p4_p_rk4_rg: float
    p4_delta_ir_b4_max: float
    p4_ir_sambe_e: float
    p4_ir_ng58_e: float
    p4_ir_ng34_e: float
    p4_dim6_l119_me: float
    p4_dim6_l119_1pev: float
    p4_dim6_l5211_me: float
    p4_dim6_l5211_1pev: float


@lru_cache(maxsize=1)
def run_round61_fast_smoke() -> Round61FastSmokeResult:
    from . import (
        _round61_conservative_floquet_nogo_zeroproxy_offunity_ctau_unquenched_b4_mc_and_4aether as r61,
    )

    out = r61.run_round61_fast_smoke_core()
    return Round61FastSmokeResult(
        passed_all_assertions=bool(out["passed_all_assertions"]),
        lean_decl_present=bool(out["lean_decl_present"]),
        lean_zero_sorry=bool(out["lean_zero_sorry"]),
        lean_axioms_print_count=int(out["lean_axioms_print_count"]),
        sym_aether_inv_ok=bool(out["sym_aether_inv_ok"]),
        sym_hexadecapole_ok=bool(out["sym_hexadecapole_ok"]),
        aether_iso_l4_max=float(out["aether_iso_l4_max"]),
        aether_aniso_l4_min=float(out["aether_aniso_l4_min"]),
    )


@lru_cache(maxsize=1)
def verify_l4410_and_l449_closures() -> Round61BoostAndFourAetherResult:
    from . import (
        _round61_conservative_floquet_nogo_zeroproxy_offunity_ctau_unquenched_b4_mc_and_4aether as r61,
    )

    out = r61.verify_round61_conservative_floquet_zeroproxy_ctau_unquenched_mc_and_4aether()
    lean = out["lean"]
    p1 = out["pillar1_conservative_bcc_and_sambe_nogo116a"]
    p2 = out["pillar2_zeroproxy_offunity_ctau_and_nogo116b"]
    p3 = out["pillar3_unquenched_3vol_mc_and_nogo116c"]
    p4 = out["pillar4_four_aether_and_multispecies_rg"]
    return Round61BoostAndFourAetherResult(
        passed_all_assertions=bool(out["passed_all_assertions"]),
        lean_decl_present=bool(lean["lean_decl_present"]),
        lean_zero_sorry=bool(lean["lean_zero_sorry"]),
        lean_axioms_print_count=int(lean["lean_axioms_print_count"]),
        p1_sym_ok=bool(p1["sym_p1_ok"]),
        p1_div_sl_at_lc=int(p1["div_sl_at_lc"]),
        p1_p_yoshida=float(p1["p_yoshida"]),
        p1_disord_max_dh_l8=float(p1["disord_vols"][8]["max_rel_dh"]),
        p1_disord_r_l4=float(p1["disord_vols"][4]["r_stag_tail_mean"]),
        p1_disord_r_l6=float(p1["disord_vols"][6]["r_stag_tail_mean"]),
        p1_disord_r_l8=float(p1["disord_vols"][8]["r_stag_tail_mean"]),
        p1_ord_r_l8=float(p1["ord_vols"][8]["r_stag_tail_mean"]),
        p1_ord_vol_neut_l8=float(p1["ord_vols"][8]["vol_neutrality_ratio"]),
        p1_sambe_mod_norm=float(p1["sambe_mod_norm"]),
        p1_sambe_drift_12=float(p1["sambe_drift_12"]),
        p1_sambe_drift_23=float(p1["sambe_drift_23"]),
        p1_sambe_m3_abs_liv=float(p1["sambe_m3_abs_liv"]),
        p2_octant_sym_err_l4=float(p2["octant_sym_err_l4"]),
        p2_vec_xi_inv_err_l4=float(p2["vec_xi_inv_err_l4"]),
        p2_max_dewitt_err=float(p2["max_dewitt_err"]),
        p2_df_tot_l4=float(p2["per_l"][4]["df_tot"]),
        p2_df_tot_l6=float(p2["per_l"][6]["df_tot"]),
        p2_df_tot_l8=float(p2["per_l"][8]["df_tot"]),
        p2_d2f_tot_l4=float(p2["per_l"][4]["d2f_tot"]),
        p2_d2f_tot_l6=float(p2["per_l"][6]["d2f_tot"]),
        p2_d2f_tot_l8=float(p2["per_l"][8]["d2f_tot"]),
        p2_d2f_dw48_l6=float(p2["per_l"][6]["d2f_dw48"]),
        p2_d2f_dw48_l8=float(p2["per_l"][8]["d2f_dw48"]),
        p2_d2f_s2_xi05_l6=float(p2["d2f_s2_xi05_l6"]),
        p2_d2f_s2_xi20_l6=float(p2["d2f_s2_xi20_l6"]),
        p2_p_l_tot=float(p2["p_l_tot"]),
        p2_min_margin_l4=float(p2["per_l"][4]["min_off_unity_margin"]),
        p2_min_margin_l6=float(p2["per_l"][6]["min_off_unity_margin"]),
        p2_min_margin_l8=float(p2["per_l"][8]["min_off_unity_margin"]),
        p2_d2f_naive_l8=float(p2["per_l"][8]["d2f_naive"]),
        p2_prism_bank_err=max(
            float(p2["nogo116b_prism_l2"]["max_dec_bank_err"]),
            float(p2["nogo116b_prism_l2"]["prism_bank_err"]),
            float(p2["nogo116b_prism_l4"]["max_dec_bank_err"]),
            float(p2["nogo116b_prism_l4"]["prism_bank_err"]),
        ),
        p2_prism_df_dec1_l2=float(p2["nogo116b_prism_l2"]["df_prism_dec1"]),
        p2_prism_df_ecr_l2=float(p2["nogo116b_prism_l2"]["df_prism_ecr"]),
        p2_prism_df_dec1_l4=float(p2["nogo116b_prism_l4"]["df_prism_dec1"]),
        p2_prism_df_ecr_l4=float(p2["nogo116b_prism_l4"]["df_prism_ecr"]),
        p3_max_fourier_err=max(float(v) for v in p3["fourier_errs"].values()),
        p3_max_g5_herm_err=max(float(v) for v in p3["g5_herm_errs"].values()),
        p3_shamir_r01_conj_err=float(p3["shamir_r01_conj_err"]),
        p3_shamir_r01_ld_err=float(p3["shamir_r01_ld_err"]),
        p3_mc_l2_pe_z=float(p3["mc_l2_iso"]["pe_minus_pb_z"]),
        p3_mc_l2_kf_z=float(p3["mc_l2_iso"]["kf_aniso_z"]),
        p3_mc_l3_pe_z=float(p3["mc_l3_iso"]["pe_minus_pb_z"]),
        p3_mc_l3_kf_z=float(p3["mc_l3_iso"]["kf_aniso_z"]),
        p3_mc_l4_pe_z=float(p3["mc_l4_iso"]["pe_minus_pb_z"]),
        p3_mc_l4_kf_z=float(p3["mc_l4_iso"]["kf_aniso_z"]),
        p3_mc_l4_backreaction_std=float(p3["mc_l4_iso"]["det_backreaction_std"]),
        p3_mc_l2_shamir_pe_z=float(p3["mc_l2_shamir_iso"]["pe_minus_pb_z"]),
        p3_aniso_l3_pe_z=float(p3["nogo116c_mc_l3_aniso"]["pe_minus_pb_z"]),
        p3_aniso_l3_kf_z=float(p3["nogo116c_mc_l3_aniso"]["kf_aniso_z"]),
        p4_sym_ok=bool(p4["sym_p4_ok"]),
        p4_qcd_shift_nullity_ok=bool(p4["qcd_shift_nullity_ok"]),
        p4_aether_realspace_bloch_err=float(p4["aether_realspace_bloch_err"]),
        p4_aether_iso_max_l8=float(p4["aether_per_l"][8]["iso"]["max_abs"]),
        p4_aether_aniso_c1_l8=float(p4["aether_per_l"][8]["aniso_115"]["c1"]),
        p4_aether_aniso_c2_l8=float(p4["aether_per_l"][8]["aniso_115"]["c2"]),
        p4_aether_aniso_c3_l8=float(p4["aether_per_l"][8]["aniso_115"]["c3"]),
        p4_aether_aniso_c4_l8=float(p4["aether_per_l"][8]["aniso_115"]["c4"]),
        p4_p_rk4_rg=float(p4["p_rk4_rg"]),
        p4_delta_ir_b4_max=float(p4["delta_ir_b4_max"]),
        p4_ir_sambe_e=float(p4["ir_sambe_e"]),
        p4_ir_ng58_e=float(p4["ir_ng58_e"]),
        p4_ir_ng34_e=float(p4["ir_ng34_e"]),
        p4_dim6_l119_me=float(p4["dim6_l119_me"]),
        p4_dim6_l119_1pev=float(p4["dim6_l119_1pev"]),
        p4_dim6_l5211_me=float(p4["dim6_l5211_me"]),
        p4_dim6_l5211_1pev=float(p4["dim6_l5211_1pev"]),
    )
