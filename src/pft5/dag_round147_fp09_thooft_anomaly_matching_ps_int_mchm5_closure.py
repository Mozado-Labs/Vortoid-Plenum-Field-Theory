"""Thin DAG bridge for VPFT Round 147 (`FP-09` / `L5.2.34` & `L5.2.34a_NOGO`).

Never imported eagerly from `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def verify_fp09_fast_smoke() -> Dict[str, Any]:
    from pft5._round147_fp09_thooft_anomaly_matching_ps_int_mchm5_closure import run_round147_fast_smoke
    return run_round147_fast_smoke()


def verify_fp09_full() -> Dict[str, Any]:
    from pft5._round147_fp09_thooft_anomaly_matching_ps_int_mchm5_closure import run_round147_fp09_full_closure
    return run_round147_fp09_full_closure()
