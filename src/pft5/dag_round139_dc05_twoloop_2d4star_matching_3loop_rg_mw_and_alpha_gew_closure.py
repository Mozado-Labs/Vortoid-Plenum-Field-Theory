"""Thin DAG bridge for VPFT Round 139 (`DC-05` / `L5.2.33` & `L5.2.33a_NOGO`, Core Lean 4 §121).

STANDALONE BRIDGE: Never import in `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def audit_round139_dual_track_quarantine() -> Dict[str, Any]:
    from pft5._round139_dc05_twoloop_2d4star_matching_3loop_rg_mw_and_alpha_gew_closure import audit_round139_dual_track_quarantine as _impl
    return _impl()


def verify_dc05_fast_smoke() -> Dict[str, Any]:
    from pft5._round139_dc05_twoloop_2d4star_matching_3loop_rg_mw_and_alpha_gew_closure import run_round139_fast_smoke
    return run_round139_fast_smoke()


def verify_dc05_full() -> Dict[str, Any]:
    from pft5._round139_dc05_twoloop_2d4star_matching_3loop_rg_mw_and_alpha_gew_closure import run_round139_full_verification
    return run_round139_full_verification()


__all__ = [
    "audit_round139_dual_track_quarantine",
    "verify_dc05_fast_smoke",
    "verify_dc05_full",
]
