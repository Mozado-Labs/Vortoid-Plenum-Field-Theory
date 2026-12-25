"""Thin DAG bridge for VPFT Round 140 (`FP-01` / `L6.1.9` & `L6.1.9a_NOGO`, Core Lean 4 §122).

STANDALONE BRIDGE: Never import in `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def audit_round140_c01_quarantine_and_lean4() -> Dict[str, Any]:
    from pft5._round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import audit_round140_c01_quarantine_and_lean4 as _impl
    return _impl()


def run_pillar1_exact_sympy_spin_statistics_proofs() -> Dict[str, Any]:
    from pft5._round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import run_pillar1_exact_sympy_spin_statistics_proofs as _impl
    return _impl()


def run_pillar2_3grid_spin_statistics_numerical_verifications() -> Dict[str, Any]:
    from pft5._round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import run_pillar2_3grid_spin_statistics_numerical_verifications as _impl
    return _impl()


def run_pillar3_sharp_nogo_milestones() -> Dict[str, Any]:
    from pft5._round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import run_pillar3_sharp_nogo_milestones as _impl
    return _impl()


def run_pillar4_quarantined_empirical_confrontation() -> Dict[str, Any]:
    from pft5._round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import run_pillar4_quarantined_empirical_confrontation as _impl
    return _impl()


def run_round140_fp01_full_closure() -> Dict[str, Any]:
    from pft5._round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import run_round140_fp01_full_closure as _impl
    return _impl()


def verify_fp01_fast_smoke() -> Dict[str, Any]:
    from pft5._round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import run_round140_fast_smoke
    return run_round140_fast_smoke()


def verify_fp01_full() -> Dict[str, Any]:
    from pft5._round140_fp01_unified_native_spin_statistics_4drp_cpt_microcausality_and_fr_closure import run_round140_fp01_full_closure
    return run_round140_fp01_full_closure()


__all__ = [
    "audit_round140_c01_quarantine_and_lean4",
    "run_pillar1_exact_sympy_spin_statistics_proofs",
    "run_pillar2_3grid_spin_statistics_numerical_verifications",
    "run_pillar3_sharp_nogo_milestones",
    "run_pillar4_quarantined_empirical_confrontation",
    "run_round140_fp01_full_closure",
    "verify_fp01_fast_smoke",
    "verify_fp01_full",
]
