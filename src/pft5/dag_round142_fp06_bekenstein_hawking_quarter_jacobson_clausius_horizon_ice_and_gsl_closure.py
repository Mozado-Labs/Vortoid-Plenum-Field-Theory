"""Thin DAG bridge for VPFT Round 142 (`FP-06` / `L7.3.23` & `L7.3.23a_NOGO`, Core Lean 4 §124).

STANDALONE BRIDGE: Never import in `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def audit_round142_c01_quarantine_and_lean4() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import audit_round142_c01_quarantine_and_lean4 as _impl
    return _impl()


def run_pillar1_exact_sympy_bh_quarter_jacobson_gsl_proofs() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import run_pillar1_exact_sympy_bh_quarter_jacobson_gsl_proofs as _impl
    return _impl()


def run_pillar2_deterministic_bh_quarter_gsl_verifications() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import run_pillar2_deterministic_bh_quarter_gsl_verifications as _impl
    return _impl()


def run_pillar3_sharp_nogo_milestones() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import run_pillar3_sharp_nogo_milestones as _impl
    return _impl()


def run_pillar4_quarantined_empirical_confrontation() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import run_pillar4_quarantined_empirical_confrontation as _impl
    return _impl()


def run_round142_fast_smoke() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import run_round142_fast_smoke as _impl
    return _impl()


def run_round142_fp06_full_closure() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import run_round142_fp06_full_closure as _impl
    return _impl()


def verify_fp06_fast_smoke() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import run_round142_fast_smoke
    return run_round142_fast_smoke()


def verify_fp06_full() -> Dict[str, Any]:
    from pft5._round142_fp06_bekenstein_hawking_quarter_jacobson_clausius_horizon_ice_and_gsl_closure import run_round142_fp06_full_closure
    return run_round142_fp06_full_closure()


__all__ = [
    "audit_round142_c01_quarantine_and_lean4",
    "run_pillar1_exact_sympy_bh_quarter_jacobson_gsl_proofs",
    "run_pillar2_deterministic_bh_quarter_gsl_verifications",
    "run_pillar3_sharp_nogo_milestones",
    "run_pillar4_quarantined_empirical_confrontation",
    "run_round142_fast_smoke",
    "run_round142_fp06_full_closure",
    "verify_fp06_fast_smoke",
    "verify_fp06_full",
]
