"""Thin DAG bridge for VPFT Round 144 (`FP-03` / `L6.2.26` & `L6.2.26a_NOGO`, Core Lean 4 §126).

STANDALONE BRIDGE: Never import in `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def audit_round144_c01_quarantine_and_lean4() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import audit_round144_c01_quarantine_and_lean4 as _impl
    return _impl()


def run_pillar1_exact_sympy_zt_pi_ctp_and_sd_proofs() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import run_pillar1_exact_sympy_zt_pi_ctp_and_sd_proofs as _impl
    return _impl()


def run_pillar2_deterministic_zt_pi_ctp_and_sd_verifications() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import run_pillar2_deterministic_zt_pi_ctp_and_sd_verifications as _impl
    return _impl()


def run_pillar3_sharp_nogo_milestones() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import run_pillar3_sharp_nogo_milestones as _impl
    return _impl()


def run_pillar4_quarantined_empirical_confrontation() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import run_pillar4_quarantined_empirical_confrontation as _impl
    return _impl()


def run_round144_fast_smoke() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import run_round144_fast_smoke as _impl
    return _impl()


def run_round144_fp03_full_closure() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import run_round144_fp03_full_closure as _impl
    return _impl()


def verify_fp03_fast_smoke() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import run_round144_fast_smoke
    return run_round144_fast_smoke()


def verify_fp03_full() -> Dict[str, Any]:
    from pft5._round144_fp03_discrete_zt_feynman_path_integral_and_schwinger_dyson_closure import run_round144_fp03_full_closure
    return run_round144_fp03_full_closure()


__all__ = [
    "audit_round144_c01_quarantine_and_lean4",
    "run_pillar1_exact_sympy_zt_pi_ctp_and_sd_proofs",
    "run_pillar2_deterministic_zt_pi_ctp_and_sd_verifications",
    "run_pillar3_sharp_nogo_milestones",
    "run_pillar4_quarantined_empirical_confrontation",
    "run_round144_fast_smoke",
    "run_round144_fp03_full_closure",
    "verify_fp03_fast_smoke",
    "verify_fp03_full",
]
