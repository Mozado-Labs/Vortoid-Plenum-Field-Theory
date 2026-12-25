r"""VPFT Round 33 Closures: Cramér-Rao / Biot-Savart Osmotic Fisher Lock, Single-Substrate
BCC Madelung Bijection (Promoting R27-2), & Takabayasi-Liouville Classical Boundary
(`L6.2.17`, `NG-IV.85`, Lean 4 §15)
(`dag_round33_cramer_rao_osmotic_fisher_and_takabayasi_closures.py`)
=========================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for pure `CERTIFIED_BU` DAG node
`L6.2.17_CRAMER_RAO_BIOT_SAVART_OSMOTIC_FISHER_LOCK_AND_TAKABAYASI_LIOUVILLE_BOUNDARY`
(zero exploratory imports; not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round33FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    dof_psi_128: int
    dof_madelung_128: int
    n2_unit_defect: int
    tak_eig_eps1: float
    tak_eig_eps01: float


@dataclass(frozen=True)
class CramerRaoOsmoticFisherTakabayasiResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    diagnostic_models_used: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    sym_part1_zero: bool
    n2_unit_defect: int
    n_sites: int
    n_edges: int
    n_chords: int
    dof_psi: int
    dof_madelung: int
    bcc_split_err: float
    bcc_chord_err: float
    bcc_recon_err: float
    E_fisher_cont: float
    p_fisher_bcc: float
    fisher_err_256: float
    sym_part2_zero: bool
    ng85a_d12_p2_shift: float
    ng85a_d12_var_shift: float
    ng85a_d0_p2_shift: float
    ng85a_d0_var_shift: float
    ng85b_uv_growth_k16: float
    tak_eig_eps1: float
    tak_eig_eps01: float
    cl_jeans_min_eig: float
    p_collision: float
    collision_e2: float
    unitarity_err: float
    purity_0: float
    wing_curv_0: float
    purity_T: float
    entanglement_1_minus_purity: float
    wing_curv_T: float
    post_sep_nosig_err: float


@lru_cache(maxsize=1)
def run_round33_fast_smoke() -> Round33FastSmokeResult:
    from . import _round33_cramer_rao_osmotic_fisher_and_takabayasi_closures as core

    return Round33FastSmokeResult(**core.run_round33_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l6217_cramer_rao_osmotic_fisher_and_takabayasi_closure() -> (
    CramerRaoOsmoticFisherTakabayasiResult
):
    from . import _round33_cramer_rao_osmotic_fisher_and_takabayasi_closures as core

    return CramerRaoOsmoticFisherTakabayasiResult(**core.verify_l6217_core())
