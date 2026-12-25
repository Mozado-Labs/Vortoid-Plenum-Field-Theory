r"""Round 50 DAG Production Wrapper (`dag_round50_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures.py`).

Typed dataclass entrypoints backing:
  - `L5.2.11_AB_INITIO_CELLULAR_ALPHA_EM_CHIRAL_SINGLE_TASTE_PATI_SALAM_SPHALERON_AND_PROTON_STABILITY_CLOSURE` (`CERTIFIED_BU`)
  - `L5.2.9_OPEN_ALPHA_EM` (`CONDITIONAL_EFT`, graduated Campaign `Z7`, closing 100% of `L5_Maxwell`)

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._round50_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures import (
    run_round50_fast_smoke_core,
    verify_round50_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures,
)


@dataclass(frozen=True)
class Round50CampaignZ7ClosureResult:
    passed_all_assertions: bool
    elapsed_s: float
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    a_em_0_pred: float
    a_em_0_rel_err: float
    sin2_tw_pred: float
    mw_pred_gev: float
    nogo_nt2_a_em_0: float
    nogo_su5_sin2_tw: float
    b_km_zero_n600: float
    b_km_sm_n600: float
    p_km_sm: float
    e_sph_ew_gev: float
    log10_tau_3p_ew_yr: float
    tau_p_planck_yr: float
    nogo_tau_p_su5_yr: float
    mh_pred_gev: float
    lambda_h_eff: float
    flavor_22_count: int
    de_vpft_ecm: float
    nogo_de_anarchic_ecm: float
    br_meg_vpft: float
    nogo_br_meg_anarchic: float
    max_fcnc_bsm_over_sm: float
    nogo_eps_k_anarchic: float
    raw: dict[str, Any]


def run_round50_fast_smoke() -> dict[str, Any]:
    return run_round50_fast_smoke_core()


def verify_l5211_and_l529_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures() -> (
    Round50CampaignZ7ClosureResult
):
    raw = verify_round50_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures()
    sm = raw["smoke"]
    p1 = raw["pillar1_alpha_em_and_chiral"]
    p2 = raw["pillar2_sphaleron_and_proton"]
    p3 = raw["pillar3_higgs_and_22param_flavor"]
    p4 = raw["pillar4_edm_clfv_and_fcnc"]
    return Round50CampaignZ7ClosureResult(
        passed_all_assertions=bool(raw["passed_all_assertions"]),
        elapsed_s=float(raw["elapsed_s"]),
        lean_decl_present=bool(sm["lean_decl_present"]),
        lean_zero_sorry=bool(sm["lean_zero_sorry"]),
        lean_axioms_print_count=int(sm["lean_axioms_print_count"]),
        a_em_0_pred=float(p1["a_em_0_pred"]),
        a_em_0_rel_err=float(p1["a_em_0_rel_err"]),
        sin2_tw_pred=float(p1["sin2_tw_pred"]),
        mw_pred_gev=float(p1["mw_pred_gev"]),
        nogo_nt2_a_em_0=float(p1["nogo_nt2_a_em_0"]),
        nogo_su5_sin2_tw=float(p1["nogo_su5_sin2_tw"]),
        b_km_zero_n600=float(p2["b_km_zero_grids"][2]),
        b_km_sm_n600=float(p2["b_km_sm_grids"][2]),
        p_km_sm=float(p2["p_km_sm"]),
        e_sph_ew_gev=float(p2["e_sph_ew_gev"]),
        log10_tau_3p_ew_yr=float(p2["log10_tau_3p_ew_yr"]),
        tau_p_planck_yr=float(p2["tau_p_planck_yr"]),
        nogo_tau_p_su5_yr=float(p2["nogo_tau_p_su5_yr"]),
        mh_pred_gev=float(p3["mh_pred_gev"]),
        lambda_h_eff=float(p3["lambda_h_eff"]),
        flavor_22_count=int(p3["flavor_22_count"]),
        de_vpft_ecm=float(p4["de_vpft_ecm"]),
        nogo_de_anarchic_ecm=float(p4["nogo_de_anarchic_ecm"]),
        br_meg_vpft=float(p4["br_meg_vpft"]),
        nogo_br_meg_anarchic=float(p4["nogo_br_meg_anarchic"]),
        max_fcnc_bsm_over_sm=float(max(p4["fcnc_bsm_over_sm_shifts"].values())),
        nogo_eps_k_anarchic=float(p4["nogo_eps_k_anarchic"]),
        raw=raw,
    )
