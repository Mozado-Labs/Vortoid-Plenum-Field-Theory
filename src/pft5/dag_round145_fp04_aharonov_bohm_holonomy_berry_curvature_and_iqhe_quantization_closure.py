"""Thin standalone DAG bridge for VPFT Round 145 (`FP-04` / `L6.2.27` & `L6.2.27a_NOGO`).

Never imported eagerly in `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def verify_fp04_fast_smoke() -> Dict[str, Any]:
    from pft5._round145_fp04_aharonov_bohm_holonomy_berry_curvature_and_iqhe_quantization_closure import run_round145_fp04_fast_smoke
    return run_round145_fp04_fast_smoke()


def verify_fp04_full() -> Dict[str, Any]:
    from pft5._round145_fp04_aharonov_bohm_holonomy_berry_curvature_and_iqhe_quantization_closure import run_round145_fp04_full_closure
    return run_round145_fp04_full_closure()
