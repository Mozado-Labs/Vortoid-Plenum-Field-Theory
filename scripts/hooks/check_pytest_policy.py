#!/usr/bin/env python3
"""
Antigravity PreToolUse Hook: Enforce VPFT 4-Tier Pytest Policy
=================================================================
Reads Antigravity PreToolUse JSON payload from stdin and returns a JSON
decision (`{"decision": "allow"}` or `{"decision": "deny", "reason": ...}`).

Blocks:
  1. Combining `--testmon` with `-n` / `--numprocesses` (xdist conflict).
  2. Bare full-suite `pytest` runs mid-task lacking targeted file paths,
     `-k`, `-m`, `--lf`/`--last-failed`, `--testmon`, diagnostic flags
     (`--durations`, `--collect-only`, `--co`), or explicit full-suite
     override (`VPFT_FULL_SUITE=1` / `$env:VPFT_FULL_SUITE='1'`).
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional


FULL_SUITE_OVERRIDE_RE = re.compile(
    r"(?:^|[;\s&|])(?:\$env:)?VPFT_FULL_SUITE\s*=\s*['\"]?1['\"]?(?:$|[;\s&|])",
    re.IGNORECASE,
)
TEST_FILE_TOKEN_RE = re.compile(r"(?:^|[\\/])test_[A-Za-z0-9_]+\.py(?:::|$)")
XDIST_N_RE = re.compile(r"^-n(?:=|\d+|auto)?$")


def _extract_command(payload: Dict[str, Any]) -> str:
    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        args = tool_call.get("args")
        if isinstance(args, dict):
            cmd = args.get("CommandLine") or args.get("command")
            if isinstance(cmd, str):
                return cmd
    tool_input = payload.get("tool_input")
    if isinstance(tool_input, dict):
        cmd = tool_input.get("CommandLine") or tool_input.get("command")
        if isinstance(cmd, str):
            return cmd
    cmd = payload.get("command")
    return cmd if isinstance(cmd, str) else ""


def _split_segments(cmd: str) -> List[str]:
    """Split a command line on top-level separators outside quotes."""
    segments: List[str] = []
    buf: List[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if ch == "\\" and in_double and i + 1 < n and cmd[i + 1] in {'"', "\\"}:
            buf.append(ch)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue

        if not in_single and not in_double:
            two = cmd[i : i + 2]
            if two in {"&&", "||"}:
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                i += 2
                continue
            if ch in {";", "|", "\n", "\r"}:
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                i += 1
                continue
        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _tokenize_segment(seg: str) -> List[str]:
    """Windows/PowerShell-safe quote-aware argument tokenizer (preserves backslashes)."""
    tokens: List[str] = []
    buf: List[str] = []
    in_single = False
    in_double = False
    have_token = False
    i = 0
    n = len(seg)

    while i < n:
        ch = seg[i]
        if ch == "\\" and in_double and i + 1 < n and cmd_char_is_escapable(seg[i + 1]):
            buf.append(seg[i + 1])
            have_token = True
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            have_token = True
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            have_token = True
            i += 1
            continue
        if ch.isspace() and not in_single and not in_double:
            if have_token:
                tokens.append("".join(buf))
                buf.clear()
                have_token = False
            i += 1
            continue
        buf.append(ch)
        have_token = True
        i += 1

    if have_token:
        tokens.append("".join(buf))
    return tokens


def cmd_char_is_escapable(ch: str) -> bool:
    return ch in {'"', "\\"}


def _extract_pytest_args(tokens: List[str]) -> Optional[List[str]]:
    """
    Return the pytest argument slice if this segment invokes pytest, else None.
    Handles direct `pytest`, `python -m pytest`, PowerShell `& "path/pytest.exe"`,
    and `uv run pytest`, while ignoring `python -c "...pytest..."`.
    """
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "&":
            idx += 1
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=.*", tok):
            idx += 1
            continue
        if tok.lower().startswith("$env:"):
            if "=" in tok:
                idx += 1
                continue
            if idx + 2 < len(tokens) and tokens[idx + 1] == "=":
                idx += 3
                continue
        break

    if idx >= len(tokens):
        return None

    exe = tokens[idx].replace("\\", "/").rsplit("/", 1)[-1].lower()
    if exe in {"pytest", "pytest.exe"}:
        return tokens[idx + 1 :]

    if exe.startswith("python") or exe in {"py", "py.exe"}:
        j = idx + 1
        while j < len(tokens):
            t = tokens[j]
            if t in {"-c", "-"}:
                return None
            if t == "-m" and j + 1 < len(tokens) and tokens[j + 1].lower() == "pytest":
                return tokens[j + 2 :]
            if t.startswith("-m") and t[2:].lower() == "pytest":
                return tokens[j + 1 :]
            j += 1
        return None

    if exe in {"uv", "uv.exe"} and idx + 2 < len(tokens) and tokens[idx + 1] == "run":
        sub = tokens[idx + 2].replace("\\", "/").rsplit("/", 1)[-1].lower()
        if sub in {"pytest", "pytest.exe"}:
            return tokens[idx + 3 :]

    return None


def evaluate_command(command: str, env_override: Optional[bool] = None) -> Dict[str, Any]:
    """Evaluate a shell command string against VPFT's 4-tier pytest policy."""
    if not command.strip():
        return {"decision": "allow"}

    full_override = (
        bool(FULL_SUITE_OVERRIDE_RE.search(command))
        or (env_override if env_override is not None else os.environ.get("VPFT_FULL_SUITE") == "1")
    )

    for seg in _split_segments(command):
        tokens = _tokenize_segment(seg)
        pytest_args = _extract_pytest_args(tokens)
        if pytest_args is None:
            continue

        has_testmon = any(t == "--testmon" or t.startswith("--testmon=") for t in pytest_args)
        has_xdist = any(
            XDIST_N_RE.match(t) or t.startswith("--numprocesses")
            for t in pytest_args
        )
        if has_testmon and has_xdist:
            return {
                "decision": "deny",
                "reason": (
                    "Never combine --testmon with -n (pytest-xdist); run --testmon alone "
                    "for Tier 1 incremental checks, or use $env:VPFT_FULL_SUITE='1' with "
                    "pytest -n auto -q for Tier 3 sign-off."
                ),
            }

        if full_override:
            continue

        is_diagnostic = any(
            t.startswith("--durations")
            or t in {"--collect-only", "--co", "--version", "-V", "--help", "-h"}
            for t in pytest_args
        )
        if is_diagnostic:
            continue

        is_targeted = any(
            TEST_FILE_TOKEN_RE.search(t)
            or t in {"-k", "-m", "--lf", "--last-failed", "--ff", "--failed-first", "--testmon"}
            or t.startswith(("-k=", "-m=", "--testmon="))
            or (t.startswith("-k") and len(t) > 2)
            or (t.startswith("-m") and len(t) > 2 and t != "-mpytest")
            for t in pytest_args
        )
        if is_targeted:
            continue

        return {
            "decision": "deny",
            "reason": (
                "Bare full-suite pytest blocked mid-task by VPFT Testing Policy. "
                "Use Tier 1 targeted execution via "
                "'.venv/bin/python src/pft5/proof_dag_engine.py --tests-for <NODE_ID>' "
                "(or pft5_venv Python on Windows), "
                "pass a specific tests/test_XX.py file, or filter with '-m \"not slow\"' / "
                "'--lf' / '--testmon'. For Mandatory Full-Suite Triggers, set "
                "VPFT_FULL_SUITE=1 (or $env:VPFT_FULL_SUITE='1' in PowerShell)."
            ),
        }

    return {"decision": "allow"}


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        print(json.dumps({"decision": "allow"}))
        return 0

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        print(json.dumps({"decision": "allow"}))
        return 0

    command = _extract_command(payload if isinstance(payload, dict) else {})
    result = evaluate_command(command)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
