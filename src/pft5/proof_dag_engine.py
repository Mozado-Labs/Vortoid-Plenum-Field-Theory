#!/usr/bin/env python3
"""
Vortoid Plenum Field Theory (VPFT) — Proof Dependency DAG Engine & Audit Suite
==============================================================================
Implements Schema v1.0 (WBS + Logical DAG, local vs. effective status algebra,
non-blocking retired_by/extended_by/pivots_from edges, critical-path leverage,
narrative planking, certified-BU slicing) and Addendum v1.1 (import interface
contracts, credit-laundering & rewriting guards, Master Action field inventory,
canonical symbol locks, regime/cutoff compatibility, and numerical rigor checks),
plus workspace AST pytest_refs and LaTeX theorem-label cross-auditing and a
zero-dependency YAML 1.2 loader/emitter.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
import copy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# Optional PyYAML acceleration; the pure-stdlib YAML 1.2 engine below ensures
# deterministic operation even in offline / minimal environments without PyYAML.
try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


# =============================================================================
# 1. SCHEMA v1.0 + v1.1 + v1.2 CONSTANTS & ENUMERATIONS
# =============================================================================

SCHEMA_VERSION = "1.2"
SUPPORTED_SCHEMA_VERSIONS: Set[str] = {"1.1", "1.2"}

VALID_ROADMAP_TIERS: Set[str] = {
    "TIER_S_READY",
    "TIER_M_EFT",
    "TIER_Z_HORIZON",
}

ROADMAP_TIER_PRIORITY: Dict[str, int] = {
    "TIER_S_READY": 0,
    "TIER_M_EFT": 1,
    "TIER_Z_HORIZON": 2,
}

VALID_LOCAL_STATUSES: Set[str] = {
    "AXIOM_BU",
    "PASS_ANALYTIC",
    "PASS_NUMERIC",
    "PASS_ANALYTIC_AND_NUMERIC",
    "PASS_FORMAL",
    "POSTULATE_EFT",
    "EXPLORATORY_FIT",
    "NOGO_PROVED",
    "IMPORTED_THEOREM",
    "REWRITING_IDENTITY",
    "INCOMPLETE",
    "FAIL_REGRESSION",
}

VALID_CLAIM_CLASSES: Set[str] = {
    "NATIVE_DERIVATION",
    "NON_CONTAMINATION_CHECK",
    "INHERITED_CONSEQUENCE",
    "REWRITING_EQUIVALENCE",
    "ANALOG_DICTIONARY",
    "ELIMINATION_NOGO",
}

PASS_LOCAL_STATUSES: Set[str] = {
    "AXIOM_BU",
    "PASS_ANALYTIC",
    "PASS_NUMERIC",
    "PASS_ANALYTIC_AND_NUMERIC",
    "PASS_FORMAL",
}

BAD_HYPOTHESIS_EFFECTIVE_STATUSES: Set[str] = {
    "INVALIDATED",
    "IMPORT_BREACHED",
    "OPEN_READY",
    "OPEN_BLOCKED",
    "CONDITIONAL_BLOCKED",
    "NOGO_MILESTONE",
}

STRICT_NO_EXPLORATORY_PAPERS: Set[str] = {"Paper1", "Paper2", "Paper3", "PaperI_EFT"}
STANDALONE_CLOSURE_PAPERS: Set[str] = {"Paper1", "Paper3", "PaperI_EFT"}
CERTIFIED_BU_STATUSES: Set[str] = {"CERTIFIED_BU", "IMPORT_VALID_BU"}


# =============================================================================
# 2. ZERO-DEPENDENCY YAML 1.2 SUBSET LOADER & EMITTER
# =============================================================================

class YAMLParseError(ValueError):
    """Raised when the stdlib YAML 1.2 parser encounters malformed input."""


def _strip_yaml_comment(line: str) -> str:
    """Strip an unquoted `#` comment from a single YAML line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def _find_unquoted_colon(text: str) -> int:
    """Return index of first YAML mapping separator `:` (followed by space or EOL)."""
    in_single = False
    in_double = False
    escaped = False
    brace_depth = 0
    bracket_depth = 0
    n = len(text)
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == ":" and brace_depth == 0 and bracket_depth == 0:
            if idx + 1 == n or text[idx + 1].isspace():
                return idx
    return -1


def _parse_yaml_scalar(token: str) -> Any:
    """Parse a YAML scalar (quoted string, bool, null, int, float, or plain string)."""
    s = token.strip()
    if not s or s in {"null", "Null", "NULL", "~"}:
        return None
    if s in {"true", "True", "TRUE"}:
        return True
    if s in {"false", "False", "FALSE"}:
        return False
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return json.loads(s)
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    # Integer check (avoid leading-zero octal ambiguity except bare "0")
    if re.fullmatch(r"[+-]?(?:0|[1-9][0-9]*)", s):
        return int(s)
    # Float check (including scientific notation)
    if re.fullmatch(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?", s):
        if "." in s or "e" in s or "E" in s:
            return float(s)
    return s


def _flow_delimiters_balanced(text: str) -> bool:
    """Return True if `{}` / `[]` and quotes are balanced in `text`."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for ch in text:
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return not in_single and not in_double and depth <= 0


def _parse_flow_collection(text: str) -> Any:
    """Recursive-descent parser for YAML flow lists `[...]` and flow dicts `{...}`."""
    s = text.strip()
    pos = 0
    n = len(s)

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and s[pos].isspace():
            pos += 1

    def parse_val() -> Any:
        skip_ws()
        if pos >= n:
            return None
        ch = s[pos]
        if ch == "[":
            return parse_list()
        if ch == "{":
            return parse_dict()
        if ch in {'"', "'"}:
            return parse_quoted()
        return parse_plain_flow_scalar()

    def parse_quoted() -> str:
        nonlocal pos
        quote = s[pos]
        start = pos
        pos += 1
        escaped = False
        while pos < n:
            ch = s[pos]
            if quote == '"':
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    pos += 1
                    return json.loads(s[start:pos])
            else:
                if ch == "'":
                    if pos + 1 < n and s[pos + 1] == "'":
                        pos += 2
                        continue
                    pos += 1
                    return s[start + 1 : pos - 1].replace("''", "'")
            pos += 1
        raise YAMLParseError(f"Unterminated string in flow expression: {s[start:]}")

    def parse_plain_flow_scalar() -> Any:
        nonlocal pos
        start = pos
        while pos < n and s[pos] not in ",]}":
            pos += 1
        return _parse_yaml_scalar(s[start:pos])

    def parse_key() -> str:
        nonlocal pos
        skip_ws()
        if pos < n and s[pos] in {'"', "'"}:
            return str(parse_quoted())
        start = pos
        while pos < n:
            if s[pos] == ":" and (pos + 1 == n or s[pos + 1].isspace() or s[pos + 1] in ",]}"):
                break
            pos += 1
        return s[start:pos].strip()

    def parse_list() -> List[Any]:
        nonlocal pos
        pos += 1  # consume '['
        out: List[Any] = []
        while True:
            skip_ws()
            if pos >= n:
                raise YAMLParseError("Unterminated '[' in flow list.")
            if s[pos] == "]":
                pos += 1
                return out
            out.append(parse_val())
            skip_ws()
            if pos < n and s[pos] == ",":
                pos += 1
                continue
            if pos < n and s[pos] == "]":
                pos += 1
                return out
            raise YAMLParseError(f"Expected ',' or ']' at position {pos} in: {s}")

    def parse_dict() -> Dict[str, Any]:
        nonlocal pos
        pos += 1  # consume '{'
        out: Dict[str, Any] = {}
        while True:
            skip_ws()
            if pos >= n:
                raise YAMLParseError("Unterminated '{' in flow dict.")
            if s[pos] == "}":
                pos += 1
                return out
            key = parse_key()
            skip_ws()
            if pos >= n or s[pos] != ":":
                raise YAMLParseError(f"Expected ':' after key '{key}' in flow dict: {s}")
            pos += 1
            skip_ws()
            if pos < n and s[pos] in ",}":
                val = None
            else:
                val = parse_val()
            out[key] = val
            skip_ws()
            if pos < n and s[pos] == ",":
                pos += 1
                continue
            if pos < n and s[pos] == "}":
                pos += 1
                return out
            raise YAMLParseError(f"Expected ',' or '}}' at position {pos} in: {s}")

    result = parse_val()
    skip_ws()
    if pos != n:
        raise YAMLParseError(f"Trailing characters in flow expression: {s[pos:]}")
    return result


def _stdlib_load_yaml(text: str) -> Any:
    """
    Pure-stdlib YAML 1.2 loader supporting JSON, comments, nested block dicts &
    lists, `- key: val` compact items, flow `{...}` / `[...]`, `>` / `|`
    multiline blocks, quoted strings, numbers, booleans, and null.
    """
    cleaned_text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    stripped = cleaned_text.strip()
    if not stripped:
        return None
    if stripped[0] in "{[":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

    raw_lines = cleaned_text.split("\n")
    # Preserve raw lines for block scalars while computing stripped content for structure
    n_lines = len(raw_lines)

    def _line_info(idx: int) -> Tuple[int, str]:
        raw = raw_lines[idx]
        no_cmt = _strip_yaml_comment(raw)
        if not no_cmt.strip():
            return 0, ""
        indent = len(no_cmt) - len(no_cmt.lstrip(" "))
        if "\t" in no_cmt[:indent]:
            raise YAMLParseError(f"Tab indentation not allowed in YAML (line {idx + 1}).")
        return indent, no_cmt.strip()

    def _skip_empty(idx: int) -> int:
        while idx < n_lines:
            _ind, content = _line_info(idx)
            if content in {"", "---"}:
                idx += 1
                continue
            if content == "...":
                return n_lines
            break
        return idx

    def _collect_block_scalar(idx: int, parent_indent: int, style: str) -> Tuple[str, int]:
        fold = style.startswith(">")
        chomp = "strip" if style.endswith("-") else ("keep" if style.endswith("+") else "clip")
        collected: List[Optional[str]] = []
        block_indent: Optional[int] = None

        while idx < n_lines:
            raw = raw_lines[idx]
            if not raw.strip():
                collected.append(None)
                idx += 1
                continue
            ind = len(raw) - len(raw.lstrip(" "))
            if ind <= parent_indent:
                break
            if block_indent is None:
                block_indent = ind
            elif ind < block_indent:
                raise YAMLParseError(f"Inconsistent block scalar indentation on line {idx + 1}.")
            collected.append(raw[block_indent:].rstrip())
            idx += 1

        # Trim trailing empty lines according to chomping mode
        trailing_blanks = 0
        while collected and collected[-1] is None:
            collected.pop()
            trailing_blanks += 1

        if not collected:
            return ("\n" * trailing_blanks if chomp == "keep" else ""), idx

        if not fold:
            body = "\n".join("" if line is None else line for line in collected)
        else:
            paragraphs: List[str] = []
            cur: List[str] = []
            for line in collected:
                if line is None:
                    if cur:
                        paragraphs.append(" ".join(cur))
                        cur = []
                    paragraphs.append("")
                else:
                    cur.append(line.strip())
            if cur:
                paragraphs.append(" ".join(cur))
            body = "\n".join(paragraphs)

        if chomp == "strip":
            return body, idx
        if chomp == "clip":
            return body + "\n", idx
        return body + ("\n" * (trailing_blanks + 1)), idx

    def _collect_inline_value(val_str: str, idx: int, parent_indent: int) -> Tuple[Any, int]:
        if val_str in {"|", "|-", "|+", ">", ">-", ">+"}:
            return _collect_block_scalar(idx + 1, parent_indent, val_str)

        if val_str and val_str[0] in "{[":
            buf = val_str
            cur_idx = idx
            while not _flow_delimiters_balanced(buf):
                cur_idx += 1
                if cur_idx >= n_lines:
                    raise YAMLParseError(f"Unterminated flow expression starting at line {idx + 1}.")
                _, cont = _line_info(cur_idx)
                if cont:
                    buf += " " + cont
            return _parse_flow_collection(buf), cur_idx + 1

        return _parse_yaml_scalar(val_str), idx + 1

    def _parse_mapping_at(idx: int, map_indent: int, initial_kv: Optional[Tuple[str, Any, int]] = None) -> Tuple[Dict[str, Any], int]:
        out: Dict[str, Any] = {}
        if initial_kv is not None:
            k0, v0, idx = initial_kv
            out[k0] = v0

        while idx < n_lines:
            idx = _skip_empty(idx)
            if idx >= n_lines:
                break
            ind, content = _line_info(idx)
            if ind < map_indent:
                break
            if ind > map_indent:
                raise YAMLParseError(f"Unexpected indentation at line {idx + 1}: {content}")
            if content == "-" or content.startswith("- "):
                break

            colon_pos = _find_unquoted_colon(content)
            if colon_pos < 0:
                raise YAMLParseError(f"Expected mapping 'key: value' at line {idx + 1}: {content}")

            raw_key = content[:colon_pos].strip()
            key = str(_parse_yaml_scalar(raw_key))
            val_str = content[colon_pos + 1 :].strip()

            if val_str == "":
                next_idx = _skip_empty(idx + 1)
                if next_idx < n_lines:
                    n_ind, n_cont = _line_info(next_idx)
                    if n_ind > map_indent or (
                        n_ind == map_indent and (n_cont == "-" or n_cont.startswith("- "))
                    ):
                        val, idx = _parse_node(next_idx)
                        out[key] = val
                        continue
                out[key] = None
                idx += 1
            else:
                val, idx = _collect_inline_value(val_str, idx, map_indent)
                out[key] = val
        return out, idx

    def _parse_sequence_at(idx: int, seq_indent: int) -> Tuple[List[Any], int]:
        out: List[Any] = []
        while idx < n_lines:
            idx = _skip_empty(idx)
            if idx >= n_lines:
                break
            ind, content = _line_info(idx)
            if ind < seq_indent:
                break
            if ind > seq_indent:
                raise YAMLParseError(f"Unexpected indentation inside sequence at line {idx + 1}: {content}")
            if not (content == "-" or content.startswith("- ")):
                break

            if content == "-":
                next_idx = _skip_empty(idx + 1)
                if next_idx < n_lines:
                    n_ind, _ = _line_info(next_idx)
                    if n_ind > seq_indent:
                        item, idx = _parse_node(next_idx)
                        out.append(item)
                        continue
                out.append(None)
                idx += 1
                continue

            raw_line = _strip_yaml_comment(raw_lines[idx])
            dash_pos = raw_line.index("-")
            after_dash = raw_line[dash_pos + 1 :]
            leading_spaces = len(after_dash) - len(after_dash.lstrip(" "))
            rest = content[1:].strip()
            item_indent = dash_pos + 1 + max(1, leading_spaces)

            colon_pos = _find_unquoted_colon(rest)
            if colon_pos >= 0 and not rest.startswith("{") and not rest.startswith("["):
                raw_k0 = rest[:colon_pos].strip()
                k0 = str(_parse_yaml_scalar(raw_k0))
                v0_str = rest[colon_pos + 1 :].strip()
                if v0_str == "":
                    next_idx = _skip_empty(idx + 1)
                    if next_idx < n_lines:
                        n_ind, n_cont = _line_info(next_idx)
                        if n_ind > item_indent or (
                            n_ind == item_indent and (n_cont == "-" or n_cont.startswith("- "))
                        ):
                            v0, next_after = _parse_node(next_idx)
                        else:
                            v0, next_after = None, idx + 1
                    else:
                        v0, next_after = None, idx + 1
                else:
                    v0, next_after = _collect_inline_value(v0_str, idx, item_indent)
                item_map, idx = _parse_mapping_at(next_after, item_indent, initial_kv=(k0, v0, next_after))
                out.append(item_map)
            else:
                val, idx = _collect_inline_value(rest, idx, seq_indent)
                out.append(val)
        return out, idx

    def _parse_node(idx: int) -> Tuple[Any, int]:
        idx = _skip_empty(idx)
        if idx >= n_lines:
            return None, idx
        ind, content = _line_info(idx)
        if content == "-" or content.startswith("- "):
            return _parse_sequence_at(idx, ind)
        colon_pos = _find_unquoted_colon(content)
        if colon_pos >= 0 and not content.startswith("{") and not content.startswith("["):
            return _parse_mapping_at(idx, ind)
        return _collect_inline_value(content, idx, max(0, ind - 1))

    result, _ = _parse_node(0)
    return result


def _yaml_needs_quotes(s: str) -> bool:
    if s == "" or s != s.strip():
        return True
    if s in {"null", "Null", "NULL", "~", "true", "True", "TRUE", "false", "False", "FALSE"}:
        return True
    if s[0] in "-?:,[]{}#&*!|>%@`'\"":
        return True
    if ": " in s or s.endswith(":") or " #" in s or "\n" in s:
        return True
    if re.fullmatch(r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?", s):
        return True
    if re.fullmatch(r"[+-]?\.[0-9]+(?:[eE][+-]?[0-9]+)?", s):
        return True
    return False


def _format_yaml_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    s = str(val)
    if _yaml_needs_quotes(s):
        return json.dumps(s, ensure_ascii=False)
    return s


def _stdlib_dump_yaml(data: Any, indent: int = 0) -> str:
    """Serialize Python dicts/lists/scalars into clean YAML 1.2."""
    pad = "  " * indent
    if isinstance(data, dict):
        if not data:
            return "{}"
        lines: List[str] = []
        for k, v in data.items():
            key_str = _format_yaml_scalar(str(k))
            if isinstance(v, dict):
                if not v:
                    lines.append(f"{pad}{key_str}: {{}}")
                else:
                    lines.append(f"{pad}{key_str}:")
                    lines.append(_stdlib_dump_yaml(v, indent + 1))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{pad}{key_str}: []")
                else:
                    lines.append(f"{pad}{key_str}:")
                    lines.append(_stdlib_dump_yaml(v, indent + 1))
            else:
                lines.append(f"{pad}{key_str}: {_format_yaml_scalar(v)}")
        return "\n".join(lines) + ("\n" if indent == 0 else "")

    if isinstance(data, list):
        if not data:
            return "[]"
        lines = []
        for item in data:
            if isinstance(item, dict) and item:
                sub = _stdlib_dump_yaml(item, indent + 1).splitlines()
                first = sub[0].lstrip()
                lines.append(f"{pad}- {first}")
                lines.extend(sub[1:])
            elif isinstance(item, list) and item:
                lines.append(f"{pad}-")
                lines.append(_stdlib_dump_yaml(item, indent + 1))
            else:
                lines.append(f"{pad}- {_format_yaml_scalar(item)}")
        return "\n".join(lines) + ("\n" if indent == 0 else "")

    return _format_yaml_scalar(data) + ("\n" if indent == 0 else "")


def safe_load_yaml(text: str) -> Any:
    """Load YAML using PyYAML if available, otherwise the built-in stdlib YAML 1.2 parser."""
    if yaml is not None:
        return yaml.safe_load(text)
    return _stdlib_load_yaml(text)


def safe_dump_yaml(data: Any) -> str:
    """Dump YAML using PyYAML if available, otherwise the built-in stdlib YAML 1.2 emitter."""
    if yaml is not None:
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=False)
    return _stdlib_dump_yaml(data)


# =============================================================================
# 3. DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class ComputedNode:
    """Machine-computed epistemic evaluation for one atomic DAG node."""

    id: str
    local_status: str
    effective_status: str
    claim_class: Optional[str]
    is_rewriting: bool
    eft_ancestors: Tuple[str, ...] = field(default_factory=tuple)
    open_ancestors: Tuple[str, ...] = field(default_factory=tuple)
    exploratory_ancestors: Tuple[str, ...] = field(default_factory=tuple)
    invalid_ancestors: Tuple[str, ...] = field(default_factory=tuple)
    imported_ancestors: Tuple[str, ...] = field(default_factory=tuple)
    rewriting_ancestors: Tuple[str, ...] = field(default_factory=tuple)


# =============================================================================
# 4. CORE PROOF DAG ENGINE (v1.0 + v1.1 + WORKSPACE COUPLING)
# =============================================================================

class ProofDAGError(Exception):
    """Raised when registry structure or topological invariants are violated."""


def _load_registry_dict(path: Path, _seen: Optional[Set[Path]] = None) -> Dict[str, Any]:
    """Load a `.json` or `.yaml`/`.yml` registry and resolve recursive `include_files`."""
    resolved = path.resolve()
    seen = set() if _seen is None else set(_seen)
    if resolved in seen:
        raise ProofDAGError(f"Circular include_files reference detected: {resolved}")
    seen.add(resolved)

    text = resolved.read_text(encoding="utf-8")
    suffix = resolved.suffix.lower()
    if suffix == ".json":
        raw = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        raw = safe_load_yaml(text)
    else:
        raise ValueError(f"Unsupported registry format: '{suffix}'")

    if not isinstance(raw, dict):
        raise ProofDAGError(f"Registry root must be a mapping: {resolved}")

    merged: Dict[str, Any] = copy.deepcopy(raw)
    nodes: List[Dict[str, Any]] = list(merged.get("nodes") or [])

    for rel_inc in merged.get("include_files") or []:
        inc_path = (resolved.parent / str(rel_inc)).resolve()
        if not inc_path.exists():
            raise FileNotFoundError(f"Included registry file not found: {inc_path}")
        sub = _load_registry_dict(inc_path, _seen=seen)
        nodes.extend(sub.get("nodes") or [])
        for key in ("theory_field_registry", "master_action_inventory", "symbol_registry", "regime_rules"):
            if key in sub and isinstance(sub[key], dict):
                dst = merged.setdefault(key, {})
                for sub_k, sub_v in sub[key].items():
                    if sub_k not in dst:
                        dst[sub_k] = sub_v

    merged["nodes"] = nodes
    return merged


def _strip_tex_comments(text: str) -> str:
    """Strip unescaped `%` LaTeX comments line-by-line."""
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def _read_tex_with_includes(tex_path: Path, visited: Optional[Set[Path]] = None) -> str:
    """Read a `.tex` file, strip `%` comments, and recursively expand local `\\input`/`\\include`."""
    resolved = tex_path.resolve()
    if visited is None:
        visited = set()
    if resolved in visited:
        return ""
    visited.add(resolved)

    clean = _strip_tex_comments(resolved.read_text(encoding="utf-8"))

    def _expand(match: re.Match[str]) -> str:
        rel = match.group(1).strip()
        for candidate in (resolved.parent / rel, resolved.parent / f"{rel}.tex"):
            if candidate.is_file():
                return _read_tex_with_includes(candidate, visited)
        return match.group(0)

    return re.sub(r"\\(?:input|include)\{([^}]+)\}", _expand, clean)


def _extract_tex_theorem_labels(tex_text: str) -> Set[str]:
    """
    Extract the formal environment label from every labeled
    theorem / proposition / corollary / lemma block in a `.tex` document.
    """
    clean = _strip_tex_comments(tex_text)
    labels: Set[str] = set()
    env_pat = re.compile(
        r"\\begin\{(theorem|proposition|corollary|lemma)\}(.*?)"
        r"\\end\{\1\}",
        flags=re.DOTALL,
    )
    for match in env_pat.finditer(clean):
        body = match.group(2)
        lbl_match = re.search(r"\\label\{((?:thm|prop|cor|lem):[^}]+)\}", body)
        if lbl_match:
            labels.add(lbl_match.group(1).strip())
    return labels


def _extract_tex_numbered_labels(tex_text: str) -> Dict[str, str]:
    """
    Compute compiled LaTeX `sec.num` or `ch.num` counter strings (e.g. `7.6`, `1.2`, `A.1`) for
    labeled theorem/proposition/corollary/lemma/definition/remark environments.
    """
    clean = _strip_tex_comments(tex_text)
    use_chapters = bool(re.search(r"\\chapter(?!\*)(?:\s*\[[^\]]*\])?\s*\{", clean))
    unit_pat = (
        r"\\chapter(?!\*)(?:\s*\[[^\]]*\])?\s*\{"
        if use_chapters
        else r"\\section(?!\*)(?:\s*\[[^\]]*\])?\s*\{"
    )
    token_pat = re.compile(
        r"\\appendix\b"
        + f"|{unit_pat}"
        + r"|\\begin\{(theorem|proposition|corollary|lemma|definition|remark)\}(.*?)\\end\{\1\}",
        flags=re.DOTALL,
    )
    in_appendix = False
    sec_num = 0
    thm_num = 0
    numbered: Dict[str, str] = {}
    for m in token_pat.finditer(clean):
        tok = m.group(0)
        if tok.startswith(r"\appendix"):
            in_appendix = True
            sec_num = 0
            thm_num = 0
        elif tok.startswith(r"\chapter") or tok.startswith(r"\section"):
            sec_num += 1
            thm_num = 0
        else:
            thm_num += 1
            sec_str = chr(64 + sec_num) if in_appendix and sec_num > 0 else str(sec_num)
            lbl_match = re.search(r"\\label\{((?:thm|prop|cor|lem|rem|def):[^}]+)\}", m.group(2))
            if lbl_match:
                numbered[lbl_match.group(1).strip()] = f"{sec_str}.{thm_num}"
    return numbered


def _collect_pytest_functions(test_file: Path) -> Set[str]:
    """Parse a pytest `.py` file via AST and return all `test_*` function names."""
    tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            found.add(node.name)
    return found


class ProofDAG:
    """
    Single-source-of-truth Proof Dependency DAG with transitive status
    propagation, v1.0 + v1.1 governance auditing, workspace coupling audits,
    critical-path ranking, certified-BU slicing, and multi-view exporters.
    """

    def __init__(
        self,
        registry: Dict[str, Any],
        source_path: Optional[Path] = None,
        publication_slices: Optional[Dict[str, Any]] = None,
    ) -> None:
        if "nodes" not in registry or not isinstance(registry["nodes"], list):
            raise ProofDAGError("Registry must contain a top-level 'nodes' list.")

        self.registry: Dict[str, Any] = registry
        self.source_path: Optional[Path] = source_path
        self.publication_slices: Dict[str, Any] = (
            copy.deepcopy(publication_slices) if publication_slices else {}
        )
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.children: Dict[str, List[str]] = defaultdict(list)

        for item in registry["nodes"]:
            nid = item.get("id")
            if not nid or not isinstance(nid, str):
                raise ProofDAGError(f"Node missing string 'id': {item}")
            if nid in self.nodes:
                raise ProofDAGError(f"Duplicate node id detected: '{nid}'")
            loc = item.get("local_status")
            if loc not in VALID_LOCAL_STATUSES:
                raise ProofDAGError(f"{nid}: invalid local_status '{loc}'")
            self.nodes[nid] = item

        for nid, node in self.nodes.items():
            for dep in node.get("depends_on") or []:
                if dep not in self.nodes:
                    raise ProofDAGError(f"{nid}: unknown depends_on target '{dep}'")
                self.children[dep].append(nid)

    def _is_v1_2(self) -> bool:
        return (
            str(self.registry.get("schema_version") or "") == "1.2"
            or "theory_field_registry" in self.registry
        )

    def _manuscript_ref_for(self, nid: str, paper_scope: Optional[str] = None) -> Optional[str]:
        if paper_scope is not None and paper_scope in self.publication_slices:
            entry = (self.publication_slices[paper_scope].get("node_tex_map") or {}).get(nid)
            if isinstance(entry, dict) and entry.get("manuscript_ref"):
                return str(entry["manuscript_ref"])
        node_mref = self.nodes[nid].get("manuscript_ref")
        if node_mref:
            return str(node_mref)
        if paper_scope is None and self.publication_slices:
            for preferred in ("PaperI_EFT", "Paper1", "PaperII_EXP"):
                scfg = self.publication_slices.get(preferred) or {}
                entry = (scfg.get("node_tex_map") or {}).get(nid)
                if isinstance(entry, dict) and entry.get("manuscript_ref"):
                    return str(entry["manuscript_ref"])
        return None

    # -------------------------------------------------------------------------
    # Loaders
    # -------------------------------------------------------------------------

    @classmethod
    def from_file(cls, path: Path) -> "ProofDAG":
        """Load a registry from `.json`, `.yaml`, or `.yml` (resolving `include_files` and Layer-2 publication slices)."""
        resolved = path.resolve()
        merged = _load_registry_dict(resolved)
        pub_slices: Dict[str, Any] = {}
        slices_path = resolved.parent / "publications" / "publication_slices.yaml"
        if slices_path.exists():
            raw_pub = safe_load_yaml(slices_path.read_text(encoding="utf-8"))
            if isinstance(raw_pub, dict):
                pub_slices = raw_pub.get("slices") if isinstance(raw_pub.get("slices"), dict) else raw_pub
        return cls(merged, source_path=resolved, publication_slices=pub_slices)

    @classmethod
    def load_workspace_dag(cls, project_root: Optional[Path] = None) -> "ProofDAG":
        """Load the canonical workspace registry from `PFT_5.0/proof_graph/vpft_dag.yaml`."""
        root = project_root or Path(__file__).resolve().parents[2]
        return cls.from_file(root / "proof_graph" / "vpft_dag.yaml")

    # -------------------------------------------------------------------------
    # Graph Traversal & Acyclicity
    # -------------------------------------------------------------------------

    def topological_order(self) -> List[str]:
        """
        Return a deterministic topological ordering via Kahn's algorithm.
        Raises ProofDAGError listing cycle participants if any cycle exists.
        """
        indeg: Dict[str, int] = {
            nid: len(node.get("depends_on") or []) for nid, node in self.nodes.items()
        }
        queue: deque[str] = deque(sorted(nid for nid, deg in indeg.items() if deg == 0))
        order: List[str] = []

        while queue:
            u = queue.popleft()
            order.append(u)
            for v in sorted(self.children[u]):
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)

        if len(order) != len(self.nodes):
            cyclic = sorted(set(self.nodes) - set(order))
            raise ProofDAGError(f"Logical cycle detected in depends_on: {cyclic}")
        return order

    def ancestors(self, nid: str) -> Set[str]:
        """Return all strict transitive ancestors of `nid` along `depends_on`."""
        seen: Set[str] = set()
        stack: List[str] = list(self.nodes[nid].get("depends_on") or [])
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(self.nodes[cur].get("depends_on") or [])
        return seen

    def descendants(self, nid: str) -> Set[str]:
        """Return all strict transitive descendants of `nid` along `depends_on`."""
        seen: Set[str] = set()
        stack: List[str] = list(self.children[nid])
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(self.children[cur])
        return seen

    # -------------------------------------------------------------------------
    # Transitive Effective-Status Propagation (v1.0 + v1.1 Algebra)
    # -------------------------------------------------------------------------

    def _import_contract_breached(
        self, nid: str, evaluated: Dict[str, ComputedNode]
    ) -> bool:
        """
        Verify an IMPORTED_THEOREM has required hypotheses all in `depends_on`,
        every hypothesis satisfied cleanly, and all used fields in inventory.
        """
        node = self.nodes[nid]
        contract = node.get("interface_contract")
        if not contract or not contract.get("required_hypotheses"):
            return True

        deps = set(node.get("depends_on") or [])
        for hyp in contract["required_hypotheses"]:
            target = hyp.get("satisfied_by")
            if target not in evaluated or target not in deps:
                return True
            if evaluated[target].effective_status in BAD_HYPOTHESIS_EFFECTIVE_STATUSES:
                return True

        tfr = self.registry.get("theory_field_registry")
        if isinstance(tfr, dict):
            allowed = set((tfr.get("fields") or {}).keys())
            retired = set(tfr.get("explicitly_retired_fields") or [])
            for fld in node.get("action_fields_used") or []:
                if fld in retired or (allowed and fld not in allowed):
                    return True
            return False

        inventories = self.registry.get("master_action_inventory") or {}
        for paper in node.get("target_papers") or []:
            inv = inventories.get(paper)
            if not inv:
                continue
            allowed = set((inv.get("fields") or {}).keys())
            retired = set(inv.get("explicitly_retired_fields") or [])
            for fld in node.get("action_fields_used") or []:
                if fld in retired or (allowed and fld not in allowed):
                    return True
        return False

    def evaluate_all(self) -> Dict[str, ComputedNode]:
        """
        Evaluate every node in topological order, propagating transitive
        epistemic tiers and import-contract states bottom-up.
        """
        order = self.topological_order()
        out: Dict[str, ComputedNode] = {}

        for nid in order:
            node = self.nodes[nid]
            loc = node["local_status"]
            cclass = node.get("claim_class")
            anc = self.ancestors(nid)

            inv = tuple(
                sorted(
                    a
                    for a in anc
                    if self.nodes[a]["local_status"] in {"FAIL_REGRESSION", "NOGO_PROVED"}
                    or out[a].effective_status in {"INVALIDATED", "IMPORT_BREACHED"}
                )
            )
            opn = tuple(
                sorted(a for a in anc if self.nodes[a]["local_status"] == "INCOMPLETE")
            )
            exp = tuple(
                sorted(
                    a for a in anc if self.nodes[a]["local_status"] == "EXPLORATORY_FIT"
                )
            )
            # Pure EFT postulate ancestors (do not duplicate IMPORTED_THEOREM intermediaries)
            eft = tuple(
                sorted(
                    a for a in anc if self.nodes[a]["local_status"] == "POSTULATE_EFT"
                )
            )
            imp = tuple(
                sorted(
                    a for a in anc if self.nodes[a]["local_status"] == "IMPORTED_THEOREM"
                )
            )
            rew = tuple(
                sorted(
                    a for a in anc if self.nodes[a]["local_status"] == "REWRITING_IDENTITY"
                )
            )

            is_rewriting = loc == "REWRITING_IDENTITY"

            if loc == "NOGO_PROVED":
                has_broken_anc = any(
                    self.nodes[a]["local_status"] == "FAIL_REGRESSION"
                    or out[a].effective_status in {"INVALIDATED", "IMPORT_BREACHED"}
                    for a in anc
                )
                if has_broken_anc:
                    eff = "INVALIDATED"
                elif opn:
                    eff = "CONDITIONAL_BLOCKED"
                else:
                    eff = "NOGO_MILESTONE"
            elif loc == "IMPORTED_THEOREM":
                if inv or self._import_contract_breached(nid, out):
                    eff = "IMPORT_BREACHED"
                elif opn:
                    eff = "IMPORT_BREACHED"
                elif exp:
                    eff = "EXPLORATORY"
                elif eft:
                    eff = "IMPORT_VALID_EFT"
                else:
                    eff = "IMPORT_VALID_BU"
            elif loc == "FAIL_REGRESSION" or inv:
                eff = "INVALIDATED"
            elif loc == "INCOMPLETE":
                eff = "OPEN_BLOCKED" if opn else "OPEN_READY"
            elif opn:
                eff = "CONDITIONAL_BLOCKED"
            elif loc == "EXPLORATORY_FIT" or exp:
                eff = "EXPLORATORY"
            elif loc == "POSTULATE_EFT" or eft:
                eff = "CONDITIONAL_EFT"
            else:
                eff = "CERTIFIED_BU"

            out[nid] = ComputedNode(
                id=nid,
                local_status=loc,
                effective_status=eff,
                claim_class=cclass,
                is_rewriting=is_rewriting,
                eft_ancestors=eft,
                open_ancestors=opn,
                exploratory_ancestors=exp,
                invalid_ancestors=inv,
                imported_ancestors=imp,
                rewriting_ancestors=rew,
            )
        return out

    # -------------------------------------------------------------------------
    # Comprehensive v1.0 + v1.1 CI Governance Gates
    # -------------------------------------------------------------------------

    def audit_all_gates(
        self,
        paper_scope: Optional[str] = None,
        check_scope_closure: bool = False,
    ) -> List[str]:
        """
        Run every v1.0 structural gate (0A-0E) and every v1.1/v1.2 governance gate (1-7).
        If `check_scope_closure=True` and `paper_scope` is set, also asserts that
        every `depends_on` parent of a scoped node is included in `paper_scope`.
        """
        errors: List[str] = []

        sv = self.registry.get("schema_version")
        if sv is not None and str(sv) not in SUPPORTED_SCHEMA_VERSIONS:
            errors.append(
                f"[GATE0A] Unsupported schema_version '{sv}' (expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)})."
            )

        # GATE 0A: Strict Acyclicity
        try:
            results = self.evaluate_all()
        except ProofDAGError as exc:
            return [f"[GATE0A] {exc}"]

        tfr: Optional[Dict[str, Any]] = self.registry.get("theory_field_registry")
        inventories: Dict[str, dict] = self.registry.get("master_action_inventory") or {}
        sym_reg: Dict[str, dict] = self.registry.get("symbol_registry") or {}
        regime_rules: Dict[str, Any] = self.registry.get("regime_rules") or {}
        mutex_cutoffs: List[List[str]] = regime_rules.get(
            "mutually_exclusive_cutoffs", []
        )
        dim_slot_locks: Dict[str, Any] = regime_rules.get("dimension_slot_locks", {})

        # Validate symbol registry defining_node pointers globally
        all_deprecated_aliases: List[Tuple[str, str]] = []
        for sym, meta in sym_reg.items():
            def_node = meta.get("defining_node")
            if def_node not in self.nodes:
                errors.append(
                    f"[GATE5] symbol_registry['{sym}'] points to unknown defining_node '{def_node}'."
                )
            for alias in meta.get("deprecated_aliases") or []:
                all_deprecated_aliases.append((sym, alias))

        if paper_scope is None and isinstance(tfr, dict):
            fields_map = tfr.get("fields") or {}
            if isinstance(fields_map, dict) and any(
                isinstance(meta, dict) and "ontology_class" in meta
                for meta in fields_map.values()
            ):
                valid_ontology_classes = {
                    "uv_generating",
                    "ir_projection",
                    "auxiliary_constraint",
                    "composite_collective",
                }
                uv_gen_set = {
                    fld
                    for fld, meta in fields_map.items()
                    if isinstance(meta, dict) and meta.get("ontology_class") == "uv_generating"
                }
                for fld, meta in fields_map.items():
                    if not isinstance(meta, dict):
                        errors.append(
                            f"[GATE4] theory_field_registry['{fld}']: field metadata must be a mapping."
                        )
                        continue
                    oclass = meta.get("ontology_class")
                    if oclass not in valid_ontology_classes:
                        errors.append(
                            f"[GATE4] theory_field_registry['{fld}']: invalid or missing "
                            f"ontology_class '{oclass}' (expected one of {sorted(valid_ontology_classes)})."
                        )
                        continue
                    rfrom = meta.get("reduced_from")
                    if oclass == "uv_generating":
                        if (rfrom or []) != []:
                            errors.append(
                                f"[GATE4] theory_field_registry['{fld}']: uv_generating field must have "
                                f"empty reduced_from (got {rfrom!r})."
                            )
                    else:
                        if not isinstance(rfrom, list) or not rfrom:
                            errors.append(
                                f"[GATE4] theory_field_registry['{fld}']: non-generating class '{oclass}' "
                                "must specify a non-empty list 'reduced_from'."
                            )
                        elif not set(rfrom).issubset(uv_gen_set):
                            errors.append(
                                f"[GATE4] theory_field_registry['{fld}']: reduced_from {rfrom!r} "
                                f"must map strictly into uv_generating fields {sorted(uv_gen_set)}."
                            )

        if paper_scope is not None and paper_scope in self.publication_slices:
            raw_slice_ids = self.publication_slices[paper_scope].get("node_ids") or []
            for snid in raw_slice_ids:
                if snid not in self.nodes:
                    errors.append(
                        f"[GATE0E] Publication slice '{paper_scope}' references unknown node '{snid}'."
                    )

        scoped_ids = self._scope_nodes(paper_scope)
        scoped_set = set(scoped_ids)

        for nid in sorted(scoped_ids):
            node = self.nodes[nid]
            comp = results[nid]
            loc = node["local_status"]
            cclass = node.get("claim_class")
            anc = self.ancestors(nid)

            if check_scope_closure and paper_scope is not None:
                for dep in node.get("depends_on") or []:
                    if dep not in scoped_set:
                        errors.append(
                            f"[GATE0E] {nid}: depends_on parent '{dep}' is missing from "
                            f"standalone paper scope '{paper_scope}'."
                        )

            # GATE 0B: Zero INVALIDATED or IMPORT_BREACHED live nodes
            if comp.effective_status in {"INVALIDATED", "IMPORT_BREACHED"}:
                errors.append(
                    f"[GATE0B] {nid}: effective_status is {comp.effective_status} "
                    f"(invalid_ancestors={list(comp.invalid_ancestors)})."
                )

            # GATE 0C: Verification evidence, PASS_FORMAL certificate, incomplete criteria & roadmap_tier
            ver = node.get("verification") or {}
            pytest_refs = ver.get("pytest_refs") or []
            lean_ref = ver.get("lean_ref")
            manuscript_ref = node.get("manuscript_ref")

            if loc == "PASS_FORMAL":
                if not lean_ref or str(lean_ref).startswith("planned:"):
                    errors.append(
                        f"[GATE0C] {nid}: PASS_FORMAL requires a verified non-planned lean_ref."
                    )
            elif loc in {"PASS_ANALYTIC", "PASS_NUMERIC", "PASS_ANALYTIC_AND_NUMERIC", "NOGO_PROVED"}:
                has_non_planned_lean = bool(lean_ref and not str(lean_ref).startswith("planned:"))
                if not (pytest_refs or has_non_planned_lean or manuscript_ref):
                    errors.append(
                        f"[GATE0C] {nid}: status '{loc}' missing verification evidence."
                    )
            if loc == "INCOMPLETE" and not node.get("acceptance_criteria"):
                errors.append(
                    f"[GATE0C] {nid}: INCOMPLETE node must specify acceptance_criteria."
                )

            rtier = node.get("roadmap_tier")
            if rtier is not None and rtier not in VALID_ROADMAP_TIERS:
                errors.append(
                    f"[GATE0C] {nid}: invalid roadmap_tier '{rtier}' "
                    f"(expected one of {sorted(VALID_ROADMAP_TIERS)})."
                )
            elif self._is_v1_2() and loc == "INCOMPLETE" and rtier not in VALID_ROADMAP_TIERS:
                errors.append(
                    f"[GATE0C] {nid}: Schema v1.2 INCOMPLETE node must declare roadmap_tier."
                )

            # GATE 0D: EFT / Exploratory retirement targets & valid pivots_from / extended_by
            if loc in {"POSTULATE_EFT", "EXPLORATORY_FIT"}:
                ret = node.get("retired_by")
                if not ret:
                    errors.append(
                        f"[GATE0D] {nid}: '{loc}' must declare non-empty retired_by "
                        "(open/roadmap node IDs or ['EXTERNAL_CALIBRATION'] / ['SUPERSEDED_ARCHIVE'] / ['DEFERRED_UNSOLVED_MATH'])."
                    )
                else:
                    for r_id in ret:
                        if r_id in {"EXTERNAL_CALIBRATION", "SUPERSEDED_ARCHIVE", "DEFERRED_UNSOLVED_MATH"}:
                            continue
                        if r_id not in self.nodes:
                            errors.append(
                                f"[GATE0D] {nid}: unknown retired_by target '{r_id}'."
                            )
                        else:
                            r_node = self.nodes[r_id]
                            r_loc = r_node["local_status"]
                            is_graduated_v12_campaign = (
                                self._is_v1_2()
                                and r_node.get("roadmap_tier") in VALID_ROADMAP_TIERS
                                and r_loc in {
                                    "PASS_FORMAL",
                                    "PASS_ANALYTIC",
                                    "PASS_NUMERIC",
                                    "PASS_ANALYTIC_AND_NUMERIC",
                                }
                            )
                            if r_loc != "INCOMPLETE" and not is_graduated_v12_campaign:
                                errors.append(
                                    f"[GATE0D] {nid}: retired_by target '{r_id}' has status "
                                    f"'{r_loc}' (expected INCOMPLETE)."
                                )

            for piv in node.get("pivots_from") or []:
                if piv not in self.nodes:
                    errors.append(f"[GATE0D] {nid}: unknown pivots_from target '{piv}'.")
                elif self.nodes[piv]["local_status"] != "NOGO_PROVED":
                    errors.append(
                        f"[GATE0D] {nid}: pivots_from '{piv}' must be a NOGO_PROVED node."
                    )

            for ext in node.get("extended_by") or []:
                if ext not in self.nodes:
                    errors.append(f"[GATE0D] {nid}: unknown extended_by target '{ext}'.")

            # GATE 0E: Strict paper-scope isolation (Layer 2 / legacy v1.1 only)
            active_papers = (
                [paper_scope]
                if paper_scope is not None
                else ([] if isinstance(tfr, dict) else list(node.get("target_papers") or []))
            )
            for p_tag in active_papers:
                if p_tag in self.publication_slices:
                    is_strict_scope = bool(
                        self.publication_slices[p_tag].get("strict_no_exploratory")
                    )
                else:
                    is_strict_scope = p_tag in STRICT_NO_EXPLORATORY_PAPERS
                if is_strict_scope and comp.effective_status in {
                    "EXPLORATORY",
                    "OPEN_BLOCKED",
                }:
                    errors.append(
                        f"[GATE0E] {nid}: status '{comp.effective_status}' is barred from "
                        f"strict paper scope '{p_tag}'."
                    )

            # GATE 1: Valid claim_class + semantic alignment
            if cclass not in VALID_CLAIM_CLASSES:
                errors.append(
                    f"[GATE1] {nid}: missing or invalid claim_class '{cclass}'."
                )
            elif loc == "NOGO_PROVED" and cclass != "ELIMINATION_NOGO":
                errors.append(
                    f"[GATE1] {nid}: NOGO_PROVED must have claim_class='ELIMINATION_NOGO'."
                )
            elif loc in {"POSTULATE_EFT", "EXPLORATORY_FIT"} and cclass == "NATIVE_DERIVATION":
                errors.append(
                    f"[GATE1] {nid}: '{loc}' cannot carry claim_class='NATIVE_DERIVATION'."
                )

            # GATE 2: IMPORTED_THEOREM Interface Contract & Permission Verification
            if loc == "IMPORTED_THEOREM":
                contract = node.get("interface_contract")
                if not contract or not contract.get("required_hypotheses"):
                    errors.append(
                        f"[GATE2] {nid}: IMPORTED_THEOREM missing interface_contract.required_hypotheses."
                    )
                else:
                    if not contract.get("source_citation"):
                        errors.append(
                            f"[GATE2] {nid}: interface_contract missing source_citation."
                        )
                    if not contract.get("prose_permission_block"):
                        errors.append(
                            f"[GATE2] {nid}: interface_contract missing prose_permission_block."
                        )
                    for hyp in contract["required_hypotheses"]:
                        target = hyp.get("satisfied_by")
                        if target not in self.nodes:
                            errors.append(
                                f"[GATE2] {nid} ({hyp.get('h_id')}): unknown satisfied_by '{target}'."
                            )
                        elif target not in (node.get("depends_on") or []):
                            errors.append(
                                f"[GATE2] {nid}: hypothesis target '{target}' must appear in depends_on."
                            )
                        else:
                            eff_t = results[target].effective_status
                            if eff_t in BAD_HYPOTHESIS_EFFECTIVE_STATUSES:
                                errors.append(
                                    f"[GATE2] {nid}: IMPORT_BREACHED — hypothesis {hyp.get('h_id')} "
                                    f"points to '{target}' ({eff_t})."
                                )
                    for nc in contract.get("non_contamination_checks") or []:
                        if nc not in self.nodes:
                            errors.append(
                                f"[GATE2] {nid}: unknown non_contamination_check '{nc}'."
                            )
                        elif (
                            results[nc].effective_status
                            in BAD_HYPOTHESIS_EFFECTIVE_STATUSES
                        ):
                            errors.append(
                                f"[GATE2] {nid}: non_contamination_check '{nc}' is not closed "
                                f"({results[nc].effective_status})."
                            )

            # GATE 3: Credit-Laundering & Rewriting Guard
            if loc == "REWRITING_IDENTITY":
                if cclass != "REWRITING_EQUIVALENCE":
                    errors.append(
                        f"[GATE3] {nid}: REWRITING_IDENTITY must have "
                        "claim_class='REWRITING_EQUIVALENCE'."
                    )
                eq_target = node.get("equivalent_to")
                if eq_target not in self.nodes:
                    errors.append(
                        f"[GATE3] {nid}: REWRITING_IDENTITY missing valid equivalent_to target."
                    )
                elif eq_target not in (node.get("depends_on") or []):
                    errors.append(
                        f"[GATE3] {nid}: equivalent_to target '{eq_target}' must be in depends_on."
                    )
                if not node.get("invertibility_domain"):
                    errors.append(
                        f"[GATE3] {nid}: REWRITING_IDENTITY must declare invertibility_domain."
                    )

            if cclass == "NATIVE_DERIVATION" and loc != "INCOMPLETE":
                imp_or_rew = sorted(
                    a
                    for a in anc
                    if self.nodes[a]["local_status"]
                    in {"IMPORTED_THEOREM", "REWRITING_IDENTITY"}
                )
                if (imp_or_rew or loc == "IMPORTED_THEOREM") and not node.get(
                    "novelty_delta"
                ):
                    errors.append(
                        f"[GATE3] {nid}: claims NATIVE_DERIVATION while involving "
                        f"imported/rewritten node(s) {imp_or_rew or [nid]} without novelty_delta."
                    )

            # GATE 4: Field-Inventory & Retired-Field Lock (Unified v1.2 or Per-Paper Slice)
            if paper_scope is None and isinstance(tfr, dict):
                allowed_fields = set((tfr.get("fields") or {}).keys())
                retired_fields = set(tfr.get("explicitly_retired_fields") or [])
                for fld in node.get("action_fields_used") or []:
                    if fld in retired_fields:
                        errors.append(
                            f"[GATE4] {nid}: references explicitly retired field "
                            f"'{fld}' in theory_field_registry!"
                        )
                    elif allowed_fields and fld not in allowed_fields:
                        errors.append(
                            f"[GATE4] {nid}: uses field '{fld}' absent from "
                            f"theory_field_registry!"
                        )
            elif paper_scope is not None and paper_scope in self.publication_slices:
                inv_cfg = self.publication_slices[paper_scope].get("action_inventory")
                if isinstance(inv_cfg, dict):
                    allowed_fields = set((inv_cfg.get("fields") or {}).keys())
                    retired_fields = set(inv_cfg.get("explicitly_retired_fields") or [])
                    if isinstance(tfr, dict):
                        retired_fields |= set(tfr.get("explicitly_retired_fields") or [])
                    for fld in node.get("action_fields_used") or []:
                        if fld in retired_fields:
                            errors.append(
                                f"[GATE4] {nid}: references explicitly retired field "
                                f"'{fld}' in slice '{paper_scope}'!"
                            )
                        elif allowed_fields and fld not in allowed_fields:
                            errors.append(
                                f"[GATE4] {nid}: uses field '{fld}' absent from "
                                f"publication slice '{paper_scope}' action_inventory!"
                            )
            else:
                for p_tag in active_papers:
                    inv_cfg = inventories.get(p_tag)
                    if not inv_cfg:
                        continue
                    allowed_fields = set((inv_cfg.get("fields") or {}).keys())
                    retired_fields = set(inv_cfg.get("explicitly_retired_fields") or [])
                    for fld in node.get("action_fields_used") or []:
                        if fld in retired_fields:
                            errors.append(
                                f"[GATE4] {nid}: references explicitly retired field "
                                f"'{fld}' in scope '{p_tag}'!"
                            )
                        elif allowed_fields and fld not in allowed_fields:
                            errors.append(
                                f"[GATE4] {nid}: uses field '{fld}' absent from "
                                f"master_action_inventory['{p_tag}']!"
                            )

            # GATE 5: Canonical Symbol-Registry & Global Deprecated-Alias Lock
            stmt_text = node.get("statement", "")
            for sym in node.get("symbols_bound") or []:
                if sym not in sym_reg:
                    errors.append(
                        f"[GATE5] {nid}: binds unregistered physical symbol '{sym}'."
                    )
            if loc != "NOGO_PROVED":
                for sym, bad_alias in all_deprecated_aliases:
                    if bad_alias in stmt_text:
                        errors.append(
                            f"[GATE5] {nid}: statement uses deprecated alias '{bad_alias}' "
                            f"for symbol '{sym}'."
                        )

            # GATE 6: Regime Compatibility (Cutoff Double-Counting & 3D/4D Slot Locks)
            cone_cutoffs: Set[str] = set()
            for u in {nid} | anc:
                cmode = (self.nodes[u].get("validity_regime") or {}).get("cutoff_mode")
                if cmode:
                    cone_cutoffs.add(cmode)
            for pair in mutex_cutoffs:
                if set(pair).issubset(cone_cutoffs):
                    errors.append(
                        f"[GATE6] {nid}: CUTOFF DOUBLE-COUNTING — ancestor cone mixes "
                        f"mutually exclusive cutoff modes {pair}."
                    )

            vreg = node.get("validity_regime") or {}
            for req in vreg.get("slot_requirements") or []:
                req_node = req.get("node")
                slot = req.get("slot")
                if req_node not in self.nodes:
                    errors.append(
                        f"[GATE6] {nid}: slot_requirement references unknown node '{req_node}'."
                    )
                elif slot not in dim_slot_locks:
                    errors.append(
                        f"[GATE6] {nid}: unknown dimension slot '{slot}' in regime_rules."
                    )
                else:
                    actual_dim = (
                        self.nodes[req_node].get("validity_regime") or {}
                    ).get("spacetime_dim")
                    lock_spec = dim_slot_locks[slot]
                    allowed_dims = (
                        [lock_spec]
                        if isinstance(lock_spec, str)
                        else list(lock_spec)
                    )
                    if actual_dim not in allowed_dims:
                        errors.append(
                            f"[GATE6] {nid}: DIMENSIONAL MISMATCH — node '{req_node}' has "
                            f"spacetime_dim='{actual_dim}', incompatible with slot '{slot}' "
                            f"(requires one of {allowed_dims})."
                        )

            # GATE 7: Numerical Convergence & Red-Team Metadata Guard
            if loc in {"PASS_NUMERIC", "PASS_ANALYTIC_AND_NUMERIC"}:
                nrig = node.get("numeric_rigor") or {}
                if not nrig.get("mesh_or_tol"):
                    errors.append(
                        f"[GATE7] {nid}: {loc} missing numeric_rigor.mesh_or_tol."
                    )
                if nrig.get("continuum_claim") and not nrig.get(
                    "convergence_order_verified"
                ):
                    errors.append(
                        f"[GATE7] {nid}: continuum numeric claim requires "
                        "convergence_order_verified=True."
                    )

        is_standalone_scope = bool(
            paper_scope is not None
            and (
                paper_scope in STANDALONE_CLOSURE_PAPERS
                or (self.publication_slices.get(paper_scope) or {}).get("standalone_closure")
            )
        )
        if is_standalone_scope:
            scope_cutoffs: Set[str] = set()
            for nid in scoped_ids:
                cmode = (self.nodes[nid].get("validity_regime") or {}).get("cutoff_mode")
                if cmode:
                    scope_cutoffs.add(cmode)
            for pair in mutex_cutoffs:
                if set(pair).issubset(scope_cutoffs):
                    errors.append(
                        f"[GATE6] Scope '{paper_scope}': CUTOFF DOUBLE-COUNTING — "
                        f"paper mixes mutually exclusive cutoff modes {pair}."
                    )

        # GATE 0J: Hardware-Tiered Compute Frontier Registry Check (Optional Metadata)
        if paper_scope is None and "hardware_frontiers" in self.registry:
            hw_list = self.registry.get("hardware_frontiers")
            if not isinstance(hw_list, list):
                errors.append("[GATE0J] 'hardware_frontiers' in vpft_dag.yaml must be a list.")
            else:
                seen_hw_ids: Set[str] = set()
                valid_hw_tiers = {"COLAB_SINGLE_GPU", "SUPERCOMPUTER_HPC"}
                for idx, entry in enumerate(hw_list):
                    if not isinstance(entry, dict):
                        errors.append(f"[GATE0J] hardware_frontiers[{idx}] must be a mapping.")
                        continue
                    fid = str(entry.get("id") or "").strip()
                    ftier = str(entry.get("tier") or "").strip()
                    fsummary = str(entry.get("summary") or "").strip()
                    anchors = entry.get("anchor_nodes")
                    if not fid or fid in seen_hw_ids:
                        errors.append(f"[GATE0J] hardware_frontiers[{idx}] missing or duplicate id '{fid}'.")
                    else:
                        seen_hw_ids.add(fid)
                    if ftier not in valid_hw_tiers:
                        errors.append(
                            f"[GATE0J] {fid or idx}: invalid tier '{ftier}' "
                            f"(expected one of {sorted(valid_hw_tiers)})."
                        )
                    if not fsummary:
                        errors.append(f"[GATE0J] {fid or idx}: missing non-empty 'summary'.")
                    if not isinstance(anchors, list) or not anchors:
                        errors.append(f"[GATE0J] {fid or idx}: 'anchor_nodes' must be a non-empty list.")
                    else:
                        for anc_id in anchors:
                            if anc_id not in self.nodes:
                                errors.append(
                                    f"[GATE0J] {fid or idx}: unknown anchor_node '{anc_id}'."
                                )

        return errors

    # -------------------------------------------------------------------------
    # Real Workspace AST & LaTeX Coupling Gates (Gates 0F & 0G)
    # -------------------------------------------------------------------------

    def audit_workspace_coupling(
        self,
        project_root: Optional[Path] = None,
        require_full_test_coverage: bool = True,
        require_full_tex_theorem_coverage: bool = True,
        check_tex: Optional[bool] = None,
    ) -> List[str]:
        """
        Enforce zero-drift coupling against real files in `PFT_5.0/`:
          - GATE 0F: Every `pytest_refs` resolves via AST to an existing test file
            (and `::func` if given), and 100% of `tests/test_*.py` suites are mapped.
          - GATE 0G (v1.1 default / opt-in via `check_tex=True`; v1.2 uses on-demand
            `audit_publication_slice`): LaTeX theorem-label coverage.
          - GATE 0H: Verified Lean 4 source, declaration, and zero-sorry lock.
          - GATE 0I: Zero unpromoted `PROMOTE_READY` rows left in `VPFT_SCRATCHPAD_DISCOVERY_LEDGER.md`.
        """
        root = (
            project_root
            if project_root is not None
            else (
                self.source_path.parents[1]
                if self.source_path is not None
                else Path(__file__).resolve().parents[2]
            )
        )
        if check_tex is None:
            check_tex = not self._is_v1_2()
        errors: List[str] = []

        # --- GATE 0F: Pytest AST & 100% suite coverage ----------------------
        tests_dir = root / "tests"
        test_files = sorted(tests_dir.glob("test_*.py"))
        ast_cache: Dict[Path, Set[str]] = {}
        referenced_test_files: Set[Path] = set()

        for nid, node in sorted(self.nodes.items()):
            ver = node.get("verification") or {}
            for ref in ver.get("pytest_refs") or []:
                if "::" in ref:
                    rel_file, fn_name = ref.split("::", 1)
                else:
                    rel_file, fn_name = ref, None
                rel_path = Path(rel_file)
                if rel_path.parts and rel_path.parts[0] != "tests":
                    rel_path = Path("tests") / rel_path
                abs_path = (root / rel_path).resolve()
                if not abs_path.exists():
                    errors.append(
                        f"[GATE0F] {nid}: pytest_ref '{ref}' points to missing file {abs_path}."
                    )
                    continue
                referenced_test_files.add(abs_path)
                if fn_name:
                    if abs_path not in ast_cache:
                        ast_cache[abs_path] = _collect_pytest_functions(abs_path)
                    if fn_name not in ast_cache[abs_path]:
                        errors.append(
                            f"[GATE0F] {nid}: pytest_ref '{ref}' missing function '{fn_name}' in {abs_path.name}."
                        )

        if require_full_test_coverage:
            for tf in test_files:
                if tf.resolve() not in referenced_test_files:
                    errors.append(
                        f"[GATE0F] Orphaned test suite '{tf.name}' is not referenced by any DAG node."
                    )

        # --- GATE 0G: LaTeX label resolution & formal theorem coverage (v1.1 / opt-in) ---
        if check_tex:
            theory_dir = root / "theory"
            tex_all_labels: Dict[str, Set[str]] = {}
            tex_formal_labels: Dict[str, Set[str]] = {}
            tex_numbered_labels: Dict[str, Dict[str, str]] = {}
            main_clean_tex = ""
            for tex_name in ("main.tex", "exploratory_horizons.tex", "bottom_up_proof_tracker.tex"):
                tp = theory_dir / tex_name
                if tp.exists():
                    raw_tex = tp.read_text(encoding="utf-8")
                    clean_tex = _strip_tex_comments(raw_tex)
                    tex_all_labels[tex_name] = set(re.findall(r"\\label\{([^}]+)\}", clean_tex))
                    if tex_name == "main.tex":
                        main_clean_tex = clean_tex
                    if tex_name in {"main.tex", "exploratory_horizons.tex"}:
                        tex_formal_labels[tex_name] = _extract_tex_theorem_labels(raw_tex)
                        tex_numbered_labels[tex_name] = _extract_tex_numbered_labels(raw_tex)

            if main_clean_tex:
                m_act = re.search(
                    r"\\begin\{equation\}.*?\\label\{eq:master-action\}.*?\\end\{equation\}",
                    main_clean_tex,
                    flags=re.DOTALL,
                )
                if not m_act or r"\Psi_D" not in m_act.group(0):
                    errors.append(
                        "[COUPLE-ACTION] main.tex eq:master-action must include \\Psi_D explicitly."
                    )

            mapped_labels: Dict[str, Set[str]] = defaultdict(set)
            all_labels_flat = set().union(*tex_all_labels.values()) if tex_all_labels else set()

            expected_scope_for_tex = {
                "main.tex": "PaperI_EFT",
                "exploratory_horizons.tex": "PaperII_EXP",
            }
            prefix_for_tex = {
                "main.tex": "Paper I ",
                "exploratory_horizons.tex": "Paper II ",
            }

            for nid, node in sorted(self.nodes.items()):
                ll = node.get("latex_labels")
                if not ll:
                    continue
                target_papers = set(node.get("target_papers") or [])
                if isinstance(ll, dict):
                    for tex_name, lbl_list in ll.items():
                        if tex_name not in tex_all_labels:
                            errors.append(
                                f"[GATE0G] {nid}: unknown LaTeX file '{tex_name}' in latex_labels."
                            )
                            continue
                        items = [lbl_list] if isinstance(lbl_list, str) else list(lbl_list or [])
                        req_scope = expected_scope_for_tex.get(tex_name)
                        if req_scope and items and req_scope not in target_papers:
                            errors.append(
                                f"[COUPLE-SCOPE] {nid}: maps labels in {tex_name} but omits '{req_scope}' from target_papers."
                            )
                        valid_mapped_items: List[str] = []
                        for lbl in items:
                            if lbl not in tex_all_labels[tex_name]:
                                errors.append(
                                    f"[GATE0G] {nid}: latex_label '{lbl}' not found in {tex_name}."
                                )
                            else:
                                mapped_labels[tex_name].add(lbl)
                                valid_mapped_items.append(lbl)
                        prefix = prefix_for_tex.get(tex_name)
                        if prefix and valid_mapped_items:
                            num_map = tex_numbered_labels.get(tex_name, {})
                            actual_nums = {num_map[lbl] for lbl in valid_mapped_items if lbl in num_map}
                            if actual_nums:
                                mref = str(node.get("manuscript_ref") or "")
                                segs = [s.strip() for s in mref.split("/") if s.strip().startswith(prefix)]
                                cited_nums: List[str] = []
                                for seg in segs:
                                    for span_m in re.finditer(
                                        r"\b(?:Thms?|Props?|Cors?|Lems?|Rems?)\.(.+?)(?=(?:\bTable\b|\bTab\.|\bSecs?\.|\bEqs?\.|\bFigs?\.|\bApp\.|\bTier\b|;|$))",
                                        seg,
                                    ):
                                        cited_nums.extend(
                                            re.findall(r"\b(?:[A-Z]\.\d+|\d+\.\d+)\b", span_m.group(1))
                                        )
                                for cnum in cited_nums:
                                    if cnum not in actual_nums:
                                        errors.append(
                                            f"[COUPLE-COUNTER] {nid}: manuscript_ref cites '{cnum}' in {tex_name}, "
                                            f"but mapped labels {valid_mapped_items} compile as {sorted(actual_nums)}."
                                        )
                elif isinstance(ll, list):
                    for entry in ll:
                        if "::" in str(entry):
                            tex_name, lbl = str(entry).split("::", 1)
                            if tex_name not in tex_all_labels or lbl not in tex_all_labels[tex_name]:
                                errors.append(
                                    f"[GATE0G] {nid}: latex_label '{entry}' not found."
                                )
                            else:
                                mapped_labels[tex_name].add(lbl)
                        else:
                            lbl = str(entry)
                            if lbl not in all_labels_flat:
                                errors.append(
                                    f"[GATE0G] {nid}: latex_label '{lbl}' not found in theory/*.tex."
                                )
                            for tex_name, lbls in tex_all_labels.items():
                                if lbl in lbls:
                                    mapped_labels[tex_name].add(lbl)

            if require_full_tex_theorem_coverage:
                for tex_name, expected_lbls in sorted(tex_formal_labels.items()):
                    missing = sorted(expected_lbls - mapped_labels[tex_name])
                    if missing:
                        errors.append(
                            f"[GATE0G] Unmapped formal theorem/proposition labels in {tex_name}: {missing}"
                        )

        # --- GATE 0H: Verified Lean 4 source, declaration & zero-sorry lock ---
        def _strip_lean_comments(src: str) -> str:
            out_chars: List[str] = []
            idx = 0
            n_len = len(src)
            depth = 0
            in_str = False
            while idx < n_len:
                ch = src[idx]
                nxt = src[idx + 1] if idx + 1 < n_len else ""
                if depth == 0:
                    if in_str:
                        out_chars.append(ch)
                        if ch == "\\" and idx + 1 < n_len:
                            out_chars.append(nxt)
                            idx += 2
                            continue
                        if ch == '"':
                            in_str = False
                        idx += 1
                        continue
                    if ch == '"':
                        in_str = True
                        out_chars.append(ch)
                        idx += 1
                        continue
                    if ch == "-" and nxt == "-":
                        while idx < n_len and src[idx] != "\n":
                            idx += 1
                        continue
                    if ch == "/" and nxt == "-":
                        depth = 1
                        idx += 2
                        continue
                    out_chars.append(ch)
                    idx += 1
                else:
                    if ch == "/" and nxt == "-":
                        depth += 1
                        idx += 2
                    elif ch == "-" and nxt == "/":
                        depth -= 1
                        idx += 2
                    else:
                        if ch == "\n":
                            out_chars.append(ch)
                        idx += 1
            return "".join(out_chars)

        lean_cache: Dict[Path, str] = {}
        lean_forbidden_cache: Dict[Path, bool] = {}
        for nid, node in sorted(self.nodes.items()):
            ver = node.get("verification") or {}
            lean_ref = ver.get("lean_ref")
            if not lean_ref or str(lean_ref).startswith("planned:"):
                continue
            ref_str = str(lean_ref)
            if "::" in ref_str:
                rel_file, decl_name = ref_str.split("::", 1)
            else:
                rel_file, decl_name = ref_str, None
            abs_lean = (root / Path(rel_file)).resolve()
            if not abs_lean.exists():
                errors.append(
                    f"[GATE0H] {nid}: lean_ref '{ref_str}' points to missing file {abs_lean}."
                )
                continue
            if abs_lean not in lean_cache:
                clean_lean = _strip_lean_comments(abs_lean.read_text(encoding="utf-8"))
                lean_cache[abs_lean] = clean_lean
                has_bad = bool(
                    re.search(r"\b(?:sorry|admit|sorryAx)\b", clean_lean)
                    or re.search(r"(?m)^\s*axiom\b", clean_lean)
                )
                lean_forbidden_cache[abs_lean] = has_bad
            if lean_forbidden_cache[abs_lean]:
                errors.append(
                    f"[GATE0H] {nid}: lean_ref '{ref_str}' contains forbidden sorry/admit/axiom."
                )
            if decl_name and not re.search(
                rf"\b(?:theorem|lemma|def|abbrev)\s+{re.escape(decl_name)}\b",
                lean_cache[abs_lean],
            ):
                errors.append(
                    f"[GATE0H] {nid}: lean_ref '{ref_str}' missing declaration '{decl_name}' in {abs_lean.name}."
                )

        # --- GATE 0I: Zero unpromoted PROMOTE_READY rows in Discovery Ledger ---
        if self.source_path is not None:
            ledger_path = root / "docs" / "VPFT_SCRATCHPAD_DISCOVERY_LEDGER.md"
            if ledger_path.exists():
                for lineno, line in enumerate(
                    ledger_path.read_text(encoding="utf-8").splitlines(), 1
                ):
                    if not line.startswith("|"):
                        continue
                    cells = [c.strip() for c in line.strip().strip("|").split("|")]
                    if len(cells) >= 3 and re.match(r"^\*\*`R\d+-\d+`\*\*$", cells[0]):
                        if "PROMOTE_READY" in cells[2]:
                            errors.append(
                                f"[GATE0I] Unpromoted PROMOTE_READY item {cells[0]} at "
                                f"docs/VPFT_SCRATCHPAD_DISCOVERY_LEDGER.md:{lineno}."
                            )

        return errors

    def audit_publication_slice(
        self,
        slice_name: str,
        project_root: Optional[Path] = None,
    ) -> List[str]:
        """
        On-demand Layer-2 audit for a publication slice in `publications/publication_slices.yaml`:
          - Runs scoped `audit_all_gates` with standalone closure & slice action_inventory.
          - When `tex_file` is configured (and slice is not `planned: true`), validates
            every `node_tex_map` label, `eq:master-action` `\\Psi_D` lock (`main.tex`),
            `[COUPLE-COUNTER]` theorem numbers, and 100% formal theorem coverage.
        """
        if slice_name not in self.publication_slices:
            return [f"[SLICE] Unknown publication slice '{slice_name}'."]

        slice_cfg = self.publication_slices[slice_name]
        if slice_cfg.get("planned"):
            return []

        root = (
            project_root
            if project_root is not None
            else (
                self.source_path.parents[1]
                if self.source_path is not None
                else Path(__file__).resolve().parents[2]
            )
        )
        errors: List[str] = []
        # Note: `ancestor_closed: true` enforces [GATE0E] ancestor closure for multi-chapter
        # volumes (e.g., Treatise_Master) while keeping `standalone_closure: false` so global
        # single-paper [GATE6] `scope_cutoffs` does not falsely reject disjoint chapters covering
        # both continuum EFT (`dK_to_0_covariant_EFT`) and lattice UV (`finite_dK_physical_UV_cutoff`)
        # regimes. Per-node ancestor-cone [GATE6] still runs unconditionally, and Ch. 7 / Ch. 9 carry
        # explicit section-level cutoff fences.
        errors.extend(
            self.audit_all_gates(
                paper_scope=slice_name,
                check_scope_closure=bool(
                    slice_cfg.get("standalone_closure") or slice_cfg.get("ancestor_closed")
                ),
            )
        )

        scoped_set = set(self._scope_nodes(slice_name))
        chap_part = slice_cfg.get("chapter_partition")
        if chap_part is not None:
            expected_keys = [f"Ch. {k}" for k in range(1, 15)]
            if not isinstance(chap_part, dict):
                errors.append(
                    f"[COUPLE-CHAPTERS] Slice '{slice_name}': chapter_partition must be a mapping."
                )
            else:
                actual_keys = list(chap_part.keys())
                if set(actual_keys) != set(expected_keys) or len(actual_keys) != 14:
                    errors.append(
                        f"[COUPLE-CHAPTERS] Slice '{slice_name}': chapter_partition keys must be "
                        f"exactly {expected_keys}, got {actual_keys}."
                    )
                seen_ch: Dict[str, str] = {}
                for ckey in expected_keys:
                    cvals = chap_part.get(ckey)
                    if not isinstance(cvals, list) or not cvals:
                        errors.append(
                            f"[COUPLE-CHAPTERS] Slice '{slice_name}': '{ckey}' must be a non-empty list."
                        )
                        continue
                    for cnid in cvals:
                        cnid_s = str(cnid)
                        if cnid_s in seen_ch:
                            errors.append(
                                f"[COUPLE-CHAPTERS] Slice '{slice_name}': duplicate node '{cnid_s}' "
                                f"in '{seen_ch[cnid_s]}' and '{ckey}'."
                            )
                        else:
                            seen_ch[cnid_s] = ckey
                        if cnid_s not in scoped_set:
                            errors.append(
                                f"[COUPLE-CHAPTERS] Slice '{slice_name}': '{ckey}' lists node '{cnid_s}' "
                                f"not in slice node_ids."
                            )
                unassigned = sorted(scoped_set - set(seen_ch.keys()))
                if unassigned:
                    errors.append(
                        f"[COUPLE-CHAPTERS] Slice '{slice_name}': {len(unassigned)} slice node(s) "
                        f"missing from chapter_partition (first 10): {unassigned[:10]}."
                    )

        tex_file = slice_cfg.get("tex_file")
        if not tex_file:
            return errors

        tp = root / "theory" / str(tex_file)
        if not tp.exists():
            errors.append(f"[GATE0G] Slice '{slice_name}': missing LaTeX file theory/{tex_file}.")
            return errors

        clean_tex = _read_tex_with_includes(tp)
        raw_tex = clean_tex
        tex_all_labels = set(re.findall(r"\\label\{([^}]+)\}", clean_tex))
        tex_formal_labels = _extract_tex_theorem_labels(raw_tex)
        tex_numbered_labels = _extract_tex_numbered_labels(raw_tex)

        if tex_file == "main.tex":
            m_act = re.search(
                r"\\begin\{equation\}.*?\\label\{eq:master-action\}.*?\\end\{equation\}",
                clean_tex,
                flags=re.DOTALL,
            )
            if not m_act or r"\Psi_D" not in m_act.group(0):
                errors.append(
                    "[COUPLE-ACTION] main.tex eq:master-action must include \\Psi_D explicitly."
                )

        node_tex_map = slice_cfg.get("node_tex_map") or {}
        prefix = slice_cfg.get("tex_prefix")
        mapped_labels: Set[str] = set()

        for nid, entry in sorted(node_tex_map.items()):
            if nid not in self.nodes:
                errors.append(
                    f"[GATE0G] Slice '{slice_name}': node_tex_map references unknown node '{nid}'."
                )
                continue
            if nid not in scoped_set:
                errors.append(
                    f"[COUPLE-SCOPE] Slice '{slice_name}': node_tex_map entry '{nid}' is not in slice node_ids."
                )
                continue
            if not isinstance(entry, dict):
                continue
            ll = entry.get("latex_labels")
            if not ll:
                continue
            items: List[str] = []
            if isinstance(ll, dict):
                raw_items = ll.get(tex_file)
                if raw_items:
                    items = [raw_items] if isinstance(raw_items, str) else list(raw_items)
            elif isinstance(ll, list):
                for item in ll:
                    s_item = str(item)
                    if "::" in s_item:
                        tname, lbl = s_item.split("::", 1)
                        if tname == tex_file:
                            items.append(lbl)
                    else:
                        items.append(s_item)

            valid_mapped_items: List[str] = []
            for lbl in items:
                if lbl not in tex_all_labels:
                    errors.append(
                        f"[GATE0G] Slice '{slice_name}' ({nid}): latex_label '{lbl}' not found in {tex_file}."
                    )
                else:
                    mapped_labels.add(lbl)
                    valid_mapped_items.append(lbl)

            if prefix and valid_mapped_items:
                actual_nums = {
                    tex_numbered_labels[lbl]
                    for lbl in valid_mapped_items
                    if lbl in tex_numbered_labels
                }
                if actual_nums:
                    mref = str(entry.get("manuscript_ref") or "")
                    segs = [s.strip() for s in mref.split("/") if s.strip().startswith(str(prefix))]
                    cited_nums: List[str] = []
                    for seg in segs:
                        for span_m in re.finditer(
                            r"\b(?:Thms?|Props?|Cors?|Lems?|Rems?)\.(.+?)(?=(?:\bTable\b|\bTab\.|\bSecs?\.|\bEqs?\.|\bFigs?\.|\bApp\.|\bTier\b|;|$))",
                            seg,
                        ):
                            cited_nums.extend(
                                re.findall(r"\b(?:[A-Z]\.\d+|\d+\.\d+)\b", span_m.group(1))
                            )
                    for cnum in cited_nums:
                        if cnum not in actual_nums:
                            errors.append(
                                f"[COUPLE-COUNTER] Slice '{slice_name}' ({nid}): manuscript_ref cites '{cnum}' in {tex_file}, "
                                f"but mapped labels {valid_mapped_items} compile as {sorted(actual_nums)}."
                            )

        missing = sorted(tex_formal_labels - mapped_labels)
        if missing:
            errors.append(
                f"[GATE0G] Slice '{slice_name}': unmapped formal theorem/proposition labels in {tex_file}: {missing}"
            )
        return errors

    # -------------------------------------------------------------------------
    # Critical-Path Leverage, Certified-BU Slicing & Referee Objections
    # -------------------------------------------------------------------------

    def critical_path_leverage(
        self, include_transitive_retirements: bool = False
    ) -> List[Tuple[str, int, List[str]]]:
        """
        Rank INCOMPLETE nodes by downstream leverage:
          - Direct mode (default): downstream `depends_on` descendants PLUS any
            EFT/Exploratory nodes in `retired_by` and their descendants.
          - Transitive mode: also includes EFT cones retired by any open node
            that this node unblocks downstream.
        """
        results = self.evaluate_all()
        retires_map: Dict[str, Set[str]] = defaultdict(set)
        for nid, node in self.nodes.items():
            for r_id in node.get("retired_by") or []:
                if r_id in self.nodes:
                    retires_map[r_id].add(nid)

        ranked: List[Tuple[str, int, List[str]]] = []
        for nid, comp in results.items():
            if comp.local_status != "INCOMPLETE":
                continue
            impacted: Set[str] = set(self.descendants(nid))
            retired_seeds = set(retires_map[nid])
            if include_transitive_retirements:
                for desc in list(impacted):
                    if results[desc].local_status == "INCOMPLETE":
                        retired_seeds.update(retires_map[desc])
            for eft_node in retired_seeds:
                impacted.add(eft_node)
                impacted.update(self.descendants(eft_node))
            ranked.append((nid, len(impacted), sorted(impacted)))

        return sorted(ranked, key=lambda row: (-row[1], row[0]))

    def impacted_pytest_targets(self, node_ids: Iterable[str]) -> List[str]:
        """
        Return the sorted deduplicated list of pytest refs for the given DAG
        node(s) PLUS all transitive downstream `depends_on` descendants and any
        `POSTULATE_EFT` / `EXPLORATORY_FIT` nodes retired by them (plus their
        descendants). Always includes `tests/test_44_proof_dag_audit.py`.
        """
        impacted_nodes: Set[str] = set()
        for nid in node_ids:
            if nid not in self.nodes:
                raise ProofDAGError(f"Unknown node id for --tests-for: '{nid}'")
            impacted_nodes.add(nid)
            impacted_nodes.update(self.descendants(nid))

        # Transitively expand any EFT / exploratory nodes retired by impacted nodes
        changed = True
        while changed:
            changed = False
            for other_id, node in self.nodes.items():
                if other_id in impacted_nodes:
                    continue
                if impacted_nodes.intersection(node.get("retired_by") or []):
                    impacted_nodes.add(other_id)
                    impacted_nodes.update(self.descendants(other_id))
                    changed = True

        refs: Set[str] = {"tests/test_44_proof_dag_audit.py"}
        for nid in impacted_nodes:
            ver = self.nodes[nid].get("verification") or {}
            for ref in ver.get("pytest_refs") or []:
                if not ref or ref == "synthetic":
                    continue
                norm = str(ref).replace("\\", "/")
                if not norm.startswith("tests/"):
                    norm = f"tests/{norm}"
                refs.add(norm)
        return sorted(refs)

    def slice_certified_bu_subgraph(
        self, paper_scope: Optional[str] = None, include_nogo_walls: bool = True
    ) -> Dict[str, Any]:
        """
        Extract the maximal ancestor-closed subgraph whose live claims are 100%
        CERTIFIED_BU or IMPORT_VALID_BU (plus optional NOGO_MILESTONE pivot walls).
        """
        results = self.evaluate_all()
        order = self._scope_nodes(paper_scope)
        scoped_set = set(order)

        allowed = set(CERTIFIED_BU_STATUSES)
        if include_nogo_walls:
            allowed.add("NOGO_MILESTONE")

        kept: List[str] = []
        kept_set: Set[str] = set()
        for nid in order:
            comp = results[nid]
            if comp.effective_status not in allowed:
                continue
            deps = self.nodes[nid].get("depends_on") or []
            if all(d in kept_set and d in scoped_set for d in deps):
                kept.append(nid)
                kept_set.add(nid)

        return {
            "paper_scope": paper_scope or "ALL",
            "node_count": len(kept),
            "certified_bu_count": sum(
                1 for nid in kept if results[nid].effective_status == "CERTIFIED_BU"
            ),
            "import_valid_bu_count": sum(
                1 for nid in kept if results[nid].effective_status == "IMPORT_VALID_BU"
            ),
            "nogo_milestone_count": sum(
                1 for nid in kept if results[nid].effective_status == "NOGO_MILESTONE"
            ),
            "node_ids": kept,
        }

    def open_referee_objections(
        self, paper_scope: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Collect all `referee_objections_logged` entries across the selected scope."""
        out: List[Dict[str, Any]] = []
        for nid in self._scope_nodes(paper_scope):
            node = self.nodes[nid]
            objs = list(node.get("referee_objections_logged") or [])
            nrig = node.get("numeric_rigor") or {}
            objs.extend(nrig.get("referee_objections_logged") or [])
            if objs:
                out.append({"id": nid, "title": node["title"], "objections": objs})
        return out

    def list_staged_nodes(
        self, paper_scope: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Return DAG-certified theorem/no-go nodes not yet bound to a finalized
        publication slice (Schema v1.2) or without formal LaTeX labels (v1.1),
        supporting DAG-first theoretical progress decoupled from manuscript/PDF rebuilds.
        """
        results = self.evaluate_all()
        eligible_local = {
            "PASS_ANALYTIC",
            "PASS_NUMERIC",
            "PASS_ANALYTIC_AND_NUMERIC",
            "PASS_FORMAL",
            "NOGO_PROVED",
        }
        use_v1_2_slices = self._is_v1_2() and bool(self.publication_slices)
        finalized_ids: Set[str] = set()
        if use_v1_2_slices:
            for scfg in self.publication_slices.values():
                if isinstance(scfg, dict) and scfg.get("finalized"):
                    finalized_ids.update(scfg.get("node_ids") or [])

        staged: List[Dict[str, Any]] = []
        for nid in self._scope_nodes(paper_scope):
            node = self.nodes[nid]
            if node.get("local_status") not in eligible_local:
                continue
            if use_v1_2_slices:
                is_staged = nid not in finalized_ids
                mref = self._manuscript_ref_for(nid, paper_scope=paper_scope) or ""
            else:
                has_labels = bool(node.get("latex_labels"))
                mref = str(node.get("manuscript_ref") or "")
                is_staged = (not has_labels) or ("Staged" in mref)
            if is_staged:
                wbs = node.get("wbs_path") or [""]
                staged.append(
                    {
                        "id": nid,
                        "effective_status": results[nid].effective_status,
                        "claim_class": node.get("claim_class"),
                        "wbs_sector": wbs[0] if wbs else "",
                        "manuscript_ref": mref or None,
                        "title": node["title"],
                    }
                )
        return staged

    def recommend_radar_pairs(self, limit: int = 12) -> Dict[str, Any]:
        """
        Analyze the Maximal Closed CERTIFIED_BU Subgraph to identify frontier BU
        nodes (zero downstream BU consumers) and rank unbridged cross-sector BU
        pairs for Phase 1 Radar scratchpad sweeps.
        """
        bu = self.slice_certified_bu_subgraph(include_nogo_walls=False)
        bu_ids = list(bu["node_ids"])
        bu_set = set(bu_ids)

        bu_children: Dict[str, Set[str]] = {nid: set() for nid in bu_ids}
        undir_adj: Dict[str, Set[str]] = {nid: set() for nid in bu_ids}
        for nid in bu_ids:
            for dep in self.nodes[nid].get("depends_on") or []:
                if dep in bu_set:
                    bu_children[dep].add(nid)
                    undir_adj[nid].add(dep)
                    undir_adj[dep].add(nid)

        frontier_bu = sorted(nid for nid in bu_ids if not bu_children[nid])
        frontier_set = set(frontier_bu)

        eft_sectors: Set[str] = set()
        eft_deps: Set[str] = set()
        for nid, node in self.nodes.items():
            if node.get("local_status") == "POSTULATE_EFT":
                wbs = node.get("wbs_path") or []
                if wbs:
                    eft_sectors.add(wbs[0])
                for dep in node.get("depends_on") or []:
                    eft_deps.add(dep)
        eft_neighbors = {
            nid
            for nid in bu_ids
            if nid in eft_deps
            or ((self.nodes[nid].get("wbs_path") or [""])[0] in eft_sectors)
        }

        two_hop: Dict[str, Set[str]] = {}
        for nid in bu_ids:
            reach = set(undir_adj[nid])
            for nb in undir_adj[nid]:
                reach.update(undir_adj[nb])
            reach.add(nid)
            two_hop[nid] = reach

        scored_pairs: List[Tuple[int, str, str, Dict[str, Any]]] = []
        sorted_bu = sorted(bu_ids)
        for i, a in enumerate(sorted_bu):
            sec_a = (self.nodes[a].get("wbs_path") or [""])[0]
            fields_a = set(self.nodes[a].get("action_fields_used") or [])
            for b in sorted_bu[i + 1 :]:
                sec_b = (self.nodes[b].get("wbs_path") or [""])[0]
                if sec_a == sec_b or b in two_hop[a]:
                    continue
                fields_b = set(self.nodes[b].get("action_fields_used") or [])
                shared = sorted(fields_a & fields_b)
                score = (
                    3 * len(shared)
                    + 3 * int(a in frontier_set)
                    + 3 * int(b in frontier_set)
                    + 2 * int(a in eft_neighbors or b in eft_neighbors)
                )
                scored_pairs.append(
                    (
                        score,
                        a,
                        b,
                        {
                            "node_a": a,
                            "sector_a": sec_a,
                            "node_b": b,
                            "sector_b": sec_b,
                            "score": score,
                            "shared_fields": shared,
                            "frontier_flags": [a in frontier_set, b in frontier_set],
                        },
                    )
                )

        scored_pairs.sort(key=lambda row: (-row[0], row[1], row[2]))
        return {
            "certified_bu_count": len(bu_ids),
            "frontier_bu_count": len(frontier_bu),
            "frontier_bu_nodes": frontier_bu,
            "top_pairs": [row[3] for row in scored_pairs[: max(0, int(limit))]],
        }

    # -------------------------------------------------------------------------
    # Multi-View Exporters
    # -------------------------------------------------------------------------

    def _scope_nodes(
        self,
        paper_scope: Optional[str] = None,
        only_bu: bool = False,
        sector: Optional[str] = None,
    ) -> List[str]:
        order = self.topological_order()
        results = self.evaluate_all() if only_bu else None
        slice_set: Optional[Set[str]] = None
        if paper_scope is not None and paper_scope in self.publication_slices:
            slice_set = set(self.publication_slices[paper_scope].get("node_ids") or [])
        out: List[str] = []
        for nid in order:
            node = self.nodes[nid]
            if paper_scope is not None:
                if slice_set is not None:
                    if nid not in slice_set:
                        continue
                elif paper_scope not in (node.get("target_papers") or []):
                    continue
            if sector is not None:
                wbs = node.get("wbs_path") or []
                if not wbs or wbs[0] != sector:
                    continue
            if only_bu and results is not None:
                if results[nid].effective_status not in (
                    CERTIFIED_BU_STATUSES | {"NOGO_MILESTONE"}
                ):
                    continue
            out.append(nid)
        return out

    def export_mermaid(
        self,
        paper_scope: Optional[str] = None,
        include_retired_by: bool = True,
        only_bu: bool = False,
        sector: Optional[str] = None,
    ) -> str:
        """Export a color-coded Mermaid flowchart of the proof DAG."""
        results = self.evaluate_all()
        nodes_in_view = self._scope_nodes(paper_scope, only_bu=only_bu, sector=sector)
        scoped = set(nodes_in_view)

        style_map = {
            "CERTIFIED_BU": "bu",
            "IMPORT_VALID_BU": "impbu",
            "CONDITIONAL_EFT": "eft",
            "IMPORT_VALID_EFT": "impeft",
            "EXPLORATORY": "exp",
            "NOGO_MILESTONE": "nogo",
            "OPEN_READY": "open",
            "OPEN_BLOCKED": "open",
            "CONDITIONAL_BLOCKED": "open",
            "INVALIDATED": "bad",
            "IMPORT_BREACHED": "bad",
        }

        def safe_id(nid: str) -> str:
            return nid.replace(".", "_").replace("-", "_")

        lines = [
            "flowchart TD",
            "    classDef bu fill:#d4edda,stroke:#1e7e34,stroke-width:2px,color:#155724",
            "    classDef impbu fill:#c3e6cb,stroke:#155724,stroke-width:2px,stroke-dasharray:3 2,color:#155724",
            "    classDef eft fill:#fff3cd,stroke:#d39e00,stroke-width:2px,color:#856404",
            "    classDef impeft fill:#ffeeba,stroke:#856404,stroke-width:2px,stroke-dasharray:3 2,color:#856404",
            "    classDef exp fill:#e2d9f3,stroke:#6f42c1,stroke-width:2px,color:#3d1f70",
            "    classDef nogo fill:#f8d7da,stroke:#bd2130,stroke-width:2px,color:#721c24",
            "    classDef open fill:#d1ecf1,stroke:#0c5460,stroke-width:2px,stroke-dasharray:5 5,color:#0c5460",
            "    classDef bad fill:#dc3545,stroke:#721c24,stroke-width:3px,color:#ffffff",
        ]

        for nid in nodes_in_view:
            node = self.nodes[nid]
            comp = results[nid]
            cls = style_map.get(comp.effective_status, "eft")
            short_title = node["title"].replace('"', "'")
            if len(short_title) > 52:
                short_title = short_title[:49] + "..."
            label = f"{nid}: {short_title}<br/>[{comp.effective_status}]"
            lines.append(f'    {safe_id(nid)}["{label}"]:::{cls}')

        for nid in nodes_in_view:
            node = self.nodes[nid]
            for dep in node.get("depends_on") or []:
                if dep in scoped:
                    lines.append(f"    {safe_id(dep)} --> {safe_id(nid)}")
            for piv in node.get("pivots_from") or []:
                if piv in scoped:
                    lines.append(
                        f'    {safe_id(piv)} -. "pivots_from" .-> {safe_id(nid)}'
                    )
            if include_retired_by:
                for ret in node.get("retired_by") or []:
                    if ret in scoped:
                        lines.append(
                            f'    {safe_id(ret)} -. "retires" .-> {safe_id(nid)}'
                        )

        return "\n".join(lines)

    def export_dot(
        self,
        paper_scope: Optional[str] = None,
        include_retired_by: bool = True,
        only_bu: bool = False,
        sector: Optional[str] = None,
    ) -> str:
        """Export a Graphviz DOT graph color-coded by `effective_status`."""
        results = self.evaluate_all()
        nodes_in_view = self._scope_nodes(paper_scope, only_bu=only_bu, sector=sector)
        scoped = set(nodes_in_view)

        fill_map = {
            "CERTIFIED_BU": "#d4edda",
            "IMPORT_VALID_BU": "#c3e6cb",
            "CONDITIONAL_EFT": "#fff3cd",
            "IMPORT_VALID_EFT": "#ffeeba",
            "EXPLORATORY": "#e2d9f3",
            "NOGO_MILESTONE": "#f8d7da",
            "OPEN_READY": "#d1ecf1",
            "OPEN_BLOCKED": "#d1ecf1",
            "CONDITIONAL_BLOCKED": "#d1ecf1",
            "INVALIDATED": "#dc3545",
            "IMPORT_BREACHED": "#dc3545",
        }

        lines = [
            "digraph VPFT_Proof_DAG {",
            '    rankdir=TB;',
            '    node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
        ]
        for nid in nodes_in_view:
            comp = results[nid]
            color = fill_map.get(comp.effective_status, "#eeeeee")
            title = self.nodes[nid]["title"].replace('"', "'")
            if len(title) > 54:
                title = title[:51] + "..."
            lines.append(
                f'    "{nid}" [label="{nid}\\n{title}\\n[{comp.effective_status}]", fillcolor="{color}"];'
            )
        for nid in nodes_in_view:
            node = self.nodes[nid]
            for dep in node.get("depends_on") or []:
                if dep in scoped:
                    lines.append(f'    "{dep}" -> "{nid}";')
            for piv in node.get("pivots_from") or []:
                if piv in scoped:
                    lines.append(f'    "{piv}" -> "{nid}" [style=dashed, label="pivots_from"];')
            if include_retired_by:
                for ret in node.get("retired_by") or []:
                    if ret in scoped:
                        lines.append(f'    "{ret}" -> "{nid}" [style=dotted, label="retires"];')
        lines.append("}")
        return "\n".join(lines)

    def export_split_scorecard_markdown(
        self, paper_scope: Optional[str] = None
    ) -> str:
        """
        Export strictly separated scorecard tables by `claim_class` so inherited
        GR/QED baselines never mix with native VPFT derivations.
        """
        results = self.evaluate_all()
        buckets: Dict[str, List[str]] = defaultdict(list)
        for nid in self._scope_nodes(paper_scope):
            comp = results[nid]
            if comp.local_status in {"INCOMPLETE", "NOGO_PROVED"}:
                continue
            buckets[comp.claim_class or "UNCLASSIFIED"].append(nid)

        sections = [
            ("Table A — Native VPFT Derivations & Predictions", "NATIVE_DERIVATION"),
            ("Table B — EFT Non-Contamination Checks", "NON_CONTAMINATION_CHECK"),
            (
                "Table C — Inherited Continuum Baselines (External / Postulated)",
                "INHERITED_CONSEQUENCE",
            ),
            (
                "Table D — Invertible Rewritings & Analog Dictionaries",
                "REWRITING_AND_ANALOG",
            ),
        ]

        out: List[str] = [
            f"# VPFT Split Empirical & Proof Scorecard (Scope: {paper_scope or 'ALL'})\n"
        ]
        for heading, key in sections:
            out.append(f"## {heading}\n")
            ids = (
                buckets["REWRITING_EQUIVALENCE"] + buckets["ANALOG_DICTIONARY"]
                if key == "REWRITING_AND_ANALOG"
                else buckets[key]
            )
            if not ids:
                out.append("_No entries in this scope._\n")
                continue
            out.append(
                "| Node ID | Title | Effective Status | Manuscript Ref | Novelty / EFT Ancestors |"
            )
            out.append("| :--- | :--- | :--- | :--- | :--- |")
            for nid in ids:
                node = self.nodes[nid]
                comp = results[nid]
                if node.get("novelty_delta"):
                    extra = node["novelty_delta"]
                elif comp.eft_ancestors:
                    extra = f"EFT inputs: {', '.join(comp.eft_ancestors)}"
                elif comp.effective_status in {"CERTIFIED_BU", "IMPORT_VALID_BU"}:
                    extra = "Pure BU"
                else:
                    extra = comp.effective_status
                out.append(
                    f"| `{nid}` | {node['title']} | `{comp.effective_status}` | "
                    f"{self._manuscript_ref_for(nid, paper_scope=paper_scope) or '—'} | {extra} |"
                )
            out.append("")
        return "\n".join(out)

    def export_narrative_planks(self, paper_scope: str) -> List[Dict[str, Any]]:
        """
        Generate a strictly cycle-free deductive storyline outline inserting
        NOGO_PROVED walls right before pivots, upfront EFT badges, and the
        mandatory 3-step prose permission block on every IMPORTED_THEOREM.
        """
        order = self._scope_nodes(paper_scope)
        scoped_set = set(order)
        results = self.evaluate_all()
        emitted: Set[str] = set()
        planks: List[Dict[str, Any]] = []

        for nid in order:
            node = self.nodes[nid]
            for nogo_id in node.get("pivots_from") or []:
                if nogo_id in scoped_set and nogo_id not in emitted:
                    planks.append(
                        {
                            "step_type": "ELIMINATE_NOGO",
                            "id": nogo_id,
                            "title": self.nodes[nogo_id]["title"],
                            "effective_status": results[nogo_id].effective_status,
                            "claim_class": self.nodes[nogo_id].get("claim_class"),
                            "manuscript_ref": self._manuscript_ref_for(nogo_id, paper_scope=paper_scope),
                        }
                    )
                    emitted.add(nogo_id)

            if nid in emitted or node["local_status"] == "NOGO_PROVED":
                continue

            comp = results[nid]
            plank: Dict[str, Any] = {
                "step_type": node.get("narrative_role", "core_theorem").upper(),
                "id": nid,
                "title": node["title"],
                "effective_status": comp.effective_status,
                "claim_class": comp.claim_class,
                "manuscript_ref": self._manuscript_ref_for(nid, paper_scope=paper_scope),
                "eft_assumptions": list(comp.eft_ancestors),
                "depends_on_in_scope": [
                    d for d in (node.get("depends_on") or []) if d in scoped_set
                ],
            }
            if node["local_status"] == "IMPORTED_THEOREM":
                plank["permission_prose"] = (
                    (node.get("interface_contract") or {}).get("prose_permission_block", "")
                )
            if node["local_status"] == "POSTULATE_EFT":
                plank["disclosure_badge"] = (
                    f"UPFRONT EFT POSTULATE (retired_by: {node.get('retired_by')})"
                )
            if node["local_status"] == "EXPLORATORY_FIT":
                plank["disclosure_badge"] = (
                    f"UPFRONT EXPLORATORY CLOSURE (retired_by: {node.get('retired_by')})"
                )
            planks.append(plank)
            emitted.add(nid)

        # Include any standalone NOGO_PROVED nodes in scope not referenced by pivots_from
        for nid in order:
            if nid not in emitted and self.nodes[nid]["local_status"] == "NOGO_PROVED":
                planks.append(
                    {
                        "step_type": "ELIMINATE_NOGO",
                        "id": nid,
                        "title": self.nodes[nid]["title"],
                        "effective_status": results[nid].effective_status,
                        "claim_class": self.nodes[nid].get("claim_class"),
                        "manuscript_ref": self._manuscript_ref_for(nid, paper_scope=paper_scope),
                    }
                )
                emitted.add(nid)
        return planks

    def export_narrative_markdown(self, paper_scope: str) -> str:
        """
        Render a human-readable Markdown narrative plank outline with an
        automated zero-forward-reference verification banner.
        """
        planks = self.export_narrative_planks(paper_scope)
        seen: Set[str] = set()
        forward_violations: List[str] = []
        for p in planks:
            for dep in p.get("depends_on_in_scope") or []:
                if dep not in seen:
                    forward_violations.append(f"{p['id']} -> {dep}")
            seen.add(p["id"])

        lines = [
            f"# Deductive Narrative Planks — `{paper_scope}`\n",
            f"- **Total Planks:** {len(planks)}",
            f"- **Forward-Reference Check:** {'PASS (0 forward references)' if not forward_violations else 'FAIL: ' + ', '.join(forward_violations)}\n",
        ]
        for idx, p in enumerate(planks, 1):
            badge = f" — `{p['disclosure_badge']}`" if p.get("disclosure_badge") else ""
            lines.append(
                f"{idx}. **[{p['step_type']}] `{p['id']}`** — {p['title']} "
                f"(`{p['effective_status']}`, `{p.get('claim_class')}`){badge}"
            )
            if p.get("manuscript_ref"):
                lines.append(f"   - *Ref:* {p['manuscript_ref']}")
            if p.get("eft_assumptions"):
                lines.append(f"   - *EFT Ancestors:* `{', '.join(p['eft_assumptions'])}`")
            if p.get("permission_prose"):
                lines.append(f"   - *Import Permission Block:* {p['permission_prose'].strip()}")
        lines.append("")
        return "\n".join(lines)

    def export_wbs_dashboard(self, paper_scope: Optional[str] = None) -> str:
        """Roll up completion metrics by WBS Sector and rank critical-path bottlenecks."""
        results = self.evaluate_all()
        sector_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for nid in self._scope_nodes(paper_scope):
            wbs = self.nodes[nid].get("wbs_path") or ["Uncategorized"]
            sector = wbs[0]
            eff = results[nid].effective_status
            sector_counts[sector][eff] += 1
            sector_counts[sector]["TOTAL"] += 1

        bu_slice = self.slice_certified_bu_subgraph(paper_scope=paper_scope)

        lines = [
            f"# VPFT WBS Rollup & Critical-Path Dashboard (Scope: {paper_scope or 'ALL'})\n",
            f"- **Maximal Closed Certified-BU Subgraph:** `{bu_slice['node_count']}` nodes "
            f"(`{bu_slice['certified_bu_count']}` `CERTIFIED_BU`, "
            f"`{bu_slice['import_valid_bu_count']}` `IMPORT_VALID_BU`, "
            f"`{bu_slice['nogo_milestone_count']}` `NOGO_MILESTONE`)\n",
            "| WBS Sector | Total | BU / Imp-BU | EFT / Imp-EFT | Exploratory | No-Go | Open (Ready/Blocked) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for sec in sorted(sector_counts):
            c = sector_counts[sec]
            bu = c["CERTIFIED_BU"] + c["IMPORT_VALID_BU"]
            eft = c["CONDITIONAL_EFT"] + c["IMPORT_VALID_EFT"]
            exp = c["EXPLORATORY"]
            nogo = c["NOGO_MILESTONE"]
            opn = f"{c['OPEN_READY']}/{c['OPEN_BLOCKED']}"
            lines.append(f"| `{sec}` | {c['TOTAL']} | {bu} | {eft} | {exp} | {nogo} | {opn} |")

        direct_rank = {
            nid: count for nid, count, _ in self.critical_path_leverage(include_transitive_retirements=False)
        }
        trans_rank = self.critical_path_leverage(include_transitive_retirements=True)
        scoped_set = set(self._scope_nodes(paper_scope))
        trans_rank_tiered = sorted(
            [row for row in trans_rank if row[0] in scoped_set],
            key=lambda row: (
                ROADMAP_TIER_PRIORITY.get(str(self.nodes[row[0]].get("roadmap_tier") or ""), 99),
                -row[1],
                row[0],
            ),
        )

        lines.append("\n## Top Critical-Path Bottlenecks (Tier-Prioritized: Tier S -> Tier M -> Tier Z)\n")
        lines.append("| Rank | Tier | Open Node ID | Status | Direct / Transitive Leverage | Unblocks / Upgrades |")
        lines.append("| :---: | :--- | :--- | :--- | :---: | :--- |")
        for idx, (nid, t_count, impacted) in enumerate(trans_rank_tiered[:20], 1):
            eff = results[nid].effective_status
            d_count = direct_rank.get(nid, t_count)
            tier = self.nodes[nid].get("roadmap_tier") or "—"
            preview = ", ".join(impacted[:5]) + (" ..." if len(impacted) > 5 else "")
            lines.append(f"| {idx} | `{tier}` | `{nid}` | `{eff}` | {d_count} / {t_count} | {preview or '—'} |")

        objs = self.open_referee_objections(paper_scope=paper_scope)
        if objs:
            lines.append("\n## Logged Adversarial Referee Objections\n")
            for item in objs:
                lines.append(f"- **`{item['id']}`** ({item['title']}): {'; '.join(item['objections'])}")

        return "\n".join(lines)

    def export_theory_roadmap_markdown(self) -> str:
        """
        Auto-generate the live Complete-Theory Roadmap (`docs/VPFT_THEORY_ROADMAP.md`)
        directly from Layer-1 Proof DAG state, grouped into Tier S (OPEN_READY),
        Tier M (EFT-to-BU retirements), Tier Z (Horizon / Exploratory), plus the
        live POSTULATE_EFT & EXPLORATORY_FIT upgrade registry.
        """
        results = self.evaluate_all()
        sv = str(self.registry.get("schema_version") or SCHEMA_VERSION)
        rel = str(self.registry.get("release") or "5.32.0")
        bu_slice = self.slice_certified_bu_subgraph(paper_scope=None)

        counts: Dict[str, int] = defaultdict(int)
        sector_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for nid, comp in results.items():
            counts[comp.effective_status] += 1
            sec = (self.nodes[nid].get("wbs_path") or ["Uncategorized"])[0]
            sector_counts[sec][comp.effective_status] += 1
            sector_counts[sec]["TOTAL"] += 1

        direct_rank = {
            nid: cnt for nid, cnt, _ in self.critical_path_leverage(include_transitive_retirements=False)
        }
        trans_map = {
            nid: (cnt, impacted)
            for nid, cnt, impacted in self.critical_path_leverage(include_transitive_retirements=True)
        }

        retires_map: Dict[str, List[str]] = defaultdict(list)
        for nid, node in sorted(self.nodes.items()):
            for r_id in node.get("retired_by") or []:
                if r_id in self.nodes:
                    retires_map[r_id].append(nid)

        deferred_math_ids = sorted(
            nid
            for nid, node in self.nodes.items()
            if "DEFERRED_UNSOLVED_MATH" in (node.get("retired_by") or [])
        )

        lines: List[str] = [
            f"# VPFT Complete-Theory Roadmap — Auto-Generated from Proof DAG (`Schema v{sv}`, Release `{rel}`)",
            "",
            "> **Single Source of Truth:** This document is auto-generated from `PFT_5.0/proof_graph/vpft_dag.yaml` (`levels/00..07`) via `proof_dag_engine.py --roadmap` / `export_proof_views.py --all` and auto-refreshed by the Stop hook whenever the DAG changes. Do **not** hand-edit; update the Proof DAG YAML nodes instead.",
            "> **Publication Decoupling:** Manuscript slices and paper submission order live separately in `PFT_5.0/docs/VPFT_PUBLICATION_ROADMAP.md` and `PFT_5.0/proof_graph/publications/publication_slices.yaml` (audited on demand via `--audit-paper <SLICE>`).",
            "",
            "---",
            "",
            "## 1. Live Complete-Theory Snapshot",
            "",
            "| Metric | Live Count |",
            "| :--- | :---: |",
            f"| **Total Complete-Theory DAG Nodes** | `{len(self.nodes)}` |",
            f"| **Pure Bottom-Up (`CERTIFIED_BU` + `IMPORT_VALID_BU`)** | `{counts['CERTIFIED_BU'] + counts['IMPORT_VALID_BU']}` (`{counts['CERTIFIED_BU']}` + `{counts['IMPORT_VALID_BU']}`) |",
            f"| **Maximal Ancestor-Closed BU Subgraph (incl. No-Go Walls)** | `{bu_slice['node_count']}` (`{bu_slice['nogo_milestone_count']}` no-go) |",
            f"| **Effective Field Theory (`CONDITIONAL_EFT` + `IMPORT_VALID_EFT`)** | `{counts['CONDITIONAL_EFT'] + counts['IMPORT_VALID_EFT']}` |",
            f"| **Quarantined Exploratory (`EXPLORATORY`)** | `{counts['EXPLORATORY']}` |",
            f"| **Proved No-Go Walls (`NOGO_MILESTONE`)** | `{counts['NOGO_MILESTONE']}` |",
            f"| **Open Frontier (`OPEN_READY` / `OPEN_BLOCKED`)** | `{counts['OPEN_READY']}` ready / `{counts['OPEN_BLOCKED']}` blocked |",
            f"| **Deferred Unsolved-Math Postulates (`OPEN (MATH)`)** | `{len(deferred_math_ids)}` (`[DEFERRED_UNSOLVED_MATH]`) |",
            "",
            "## 2. Pure-Physics Sector Matrix (`L0`–`L8`)",
            "",
            "| Physical Sector | Total | BU / Imp-BU | EFT / Imp-EFT | Exploratory | No-Go | Open (Ready/Blocked) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for sec in sorted(sector_counts):
            c = sector_counts[sec]
            bu = c["CERTIFIED_BU"] + c["IMPORT_VALID_BU"]
            eft = c["CONDITIONAL_EFT"] + c["IMPORT_VALID_EFT"]
            lines.append(
                f"| `{sec}` | {c['TOTAL']} | {bu} | {eft} | {c['EXPLORATORY']} | "
                f"{c['NOGO_MILESTONE']} | {c['OPEN_READY']}/{c['OPEN_BLOCKED']} |"
            )

        def _render_open_tier(tier_key: str, heading: str, blurb: str) -> None:
            tier_nodes = [
                nid
                for nid, comp in results.items()
                if comp.local_status == "INCOMPLETE" and self.nodes[nid].get("roadmap_tier") == tier_key
            ]
            tier_nodes.sort(key=lambda nid: (-trans_map.get(nid, (0, []))[0], nid))
            graduated_nodes = [
                nid
                for nid, comp in results.items()
                if comp.local_status != "INCOMPLETE" and self.nodes[nid].get("roadmap_tier") == tier_key
            ]
            lines.extend(["", f"## {heading}", "", blurb, ""])
            if not tier_nodes:
                lines.append("_All campaigns in this tier are closed!_")
            else:
                lines.append(
                    "| Node ID | Status | Sector | Leverage (Dir/Trans) | Retires / Unblocks | Acceptance Criteria |"
                )
                lines.append("| :--- | :--- | :--- | :---: | :--- | :--- |")
                for nid in tier_nodes:
                    node = self.nodes[nid]
                    eff = results[nid].effective_status
                    sec = (node.get("wbs_path") or ["—"])[0]
                    d_cnt = direct_rank.get(nid, 0)
                    t_cnt, impacted = trans_map.get(nid, (0, []))
                    ret_list = retires_map.get(nid) or impacted[:4]
                    ret_str = ", ".join(f"`{r}`" for r in ret_list[:4]) + (" ..." if len(ret_list) > 4 else "")
                    acc = str(node.get("acceptance_criteria") or "—").replace("\n", " ").replace("|", "/")
                    if len(acc) > 140:
                        acc = acc[:137] + "..."
                    lines.append(
                        f"| `{nid}` | `{eff}` | `{sec}` | {d_cnt}/{t_cnt} | {ret_str or '—'} | {acc} |"
                    )
            if graduated_nodes:
                lines.extend(["", "### Graduated / Closed Campaigns in This Tier", ""])
                for nid in sorted(graduated_nodes):
                    lines.append(
                        f"- **`{nid}`** (`{results[nid].effective_status}`): {self.nodes[nid]['title']}"
                    )

        _render_open_tier(
            "TIER_S_READY",
            "3. Tier S — Active Unblocked Frontier Campaigns (`OPEN_READY`)",
            "Immediate postulate-free / bottom-up theory campaigns whose `depends_on` parents are 100% closed (`CERTIFIED_BU`). Closing these directly advances VPFT toward full Standard-Model + 4D quantum-gravity maturity.",
        )
        _render_open_tier(
            "TIER_M_EFT",
            "4. Tier M — EFT-to-BU Retirement Campaigns",
            "Microscopic derivations and relativistic solvers that retire remaining `POSTULATE_EFT` closures in the core action.",
        )
        _render_open_tier(
            "TIER_Z_HORIZON",
            "5. Tier Z — Quarantined Exploratory & Horizon Campaigns",
            "Long-horizon flavor, cosmological, and phenomenological closures quarantined from the foundational BU spine until prerequisites close.",
        )

        # Section 6: Complete POSTULATE_EFT Inventory (OPEN (MATH) vs. OPEN vs. CLOSED) + Upgrade Registry
        postulate_nodes = [
            nid
            for nid, node in sorted(self.nodes.items())
            if node.get("local_status") == "POSTULATE_EFT"
        ]

        def _classify_postulate_tag(node: dict) -> str:
            ret_list = list(node.get("retired_by") or [])
            if "DEFERRED_UNSOLVED_MATH" in ret_list:
                return "OPEN (MATH)"
            if "EXTERNAL_CALIBRATION" in ret_list:
                return "EXTERNAL_CALIBRATION (SI Unit Ruler)"
            if any(
                r_id in self.nodes and self.nodes[r_id].get("local_status") == "INCOMPLETE"
                for r_id in ret_list
            ):
                return "OPEN"
            return "ACTIVE_EFT (EFT-Scoped / Campaign Graduated)"

        lines.extend(
            [
                "",
                "## 6. Remaining `POSTULATE_EFT` & `EXPLORATORY_FIT` Upgrade Registry",
                "",
                "### 6.1 Complete `POSTULATE_EFT` Inventory (`OPEN (MATH)` vs. `OPEN` vs. `ACTIVE_EFT` / `EXTERNAL_CALIBRATION`)",
                "",
                "| Sector | Node ID | Frontier / Math Status | Retired By | Title |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        postulate_nodes.sort(
            key=lambda nid: (
                0
                if "DEFERRED_UNSOLVED_MATH" in (self.nodes[nid].get("retired_by") or [])
                else (
                    1
                    if any(
                        r in self.nodes and self.nodes[r].get("local_status") == "INCOMPLETE"
                        for r in (self.nodes[nid].get("retired_by") or [])
                    )
                    else (2 if "EXTERNAL_CALIBRATION" not in (self.nodes[nid].get("retired_by") or []) else 3)
                ),
                nid,
            )
        )
        for nid in postulate_nodes:
            node = self.nodes[nid]
            sec = (node.get("wbs_path") or ["—"])[0]
            tag = _classify_postulate_tag(node)
            ret_by = ", ".join(f"`{r}`" for r in (node.get("retired_by") or []))
            title = str(node.get("title") or "").replace("|", "/")
            lines.append(f"| `{sec}` | `{nid}` | `{tag}` | {ret_by or '—'} | {title} |")

        eft_and_exp = [
            nid
            for nid, node in sorted(self.nodes.items())
            if node.get("local_status") in {"POSTULATE_EFT", "EXPLORATORY_FIT"}
        ]
        lines.extend(
            [
                "",
                "### 6.2 Full `POSTULATE_EFT` & `EXPLORATORY_FIT` Upgrade Registry",
                "",
                "| Sector | Node ID | Local Status | Retired By | Title |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        eft_and_exp.sort(
            key=lambda nid: (
                (self.nodes[nid].get("wbs_path") or [""])[0],
                self.nodes[nid]["local_status"],
                nid,
            )
        )
        for nid in eft_and_exp:
            node = self.nodes[nid]
            sec = (node.get("wbs_path") or ["—"])[0]
            ret_by = ", ".join(f"`{r}`" for r in (node.get("retired_by") or []))
            title = str(node.get("title") or "").replace("|", "/")
            lines.append(f"| `{sec}` | `{nid}` | `{node['local_status']}` | {ret_by or '—'} | {title} |")

        # Section 7: Proved NOGO_MILESTONE Walls & pivots_from Summary
        pivoted_by: Dict[str, List[str]] = defaultdict(list)
        for pnid, pnode in sorted(self.nodes.items()):
            for ng in pnode.get("pivots_from") or []:
                if ng in self.nodes:
                    pivoted_by[ng].append(pnid)
        nogo_nodes = sorted(
            nid for nid, node in self.nodes.items() if node.get("local_status") == "NOGO_MILESTONE"
        )
        if not nogo_nodes:
            nogo_nodes = sorted(
                nid for nid, comp in results.items() if comp.effective_status == "NOGO_MILESTONE"
            )
        lines.extend(
            [
                "",
                "## 7. Proved `NOGO_MILESTONE` Walls & `pivots_from` Summary",
                "",
                "See [vpft_nogo_ledger.md](vpft_nogo_ledger.md) for the complete cross-DAG `NG-*` obstruction index.",
                "",
                "| Sector | No-Go Node ID | NG Tags | Resolved / Pivoted By | Title |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        _ng_re = re.compile(r"NG-(?:I|II|III|IV)\.\d+[a-z]?")
        for nid in nogo_nodes:
            node = self.nodes[nid]
            sec = (node.get("wbs_path") or ["—"])[0]
            txt_blob = " ".join(
                [
                    str(node.get("title") or ""),
                    str(node.get("statement") or ""),
                    str((node.get("numeric_rigor") or {}).get("mesh_or_tol") or ""),
                ]
            )
            tags = sorted(set(_ng_re.findall(txt_blob)))
            tags_str = ", ".join(f"`{t}`" for t in tags) or "—"
            piv_list = pivoted_by.get(nid) or []
            piv_str = ", ".join(f"`{p}`" for p in piv_list) or "—"
            title = str(node.get("title") or "").replace("|", "/")
            lines.append(f"| `{sec}` | `{nid}` | {tags_str} | {piv_str} | {title} |")

        # Section 8: Hardware-Tiered Compute Frontiers (COLAB_SINGLE_GPU & SUPERCOMPUTER_HPC)
        hw_frontiers = self.registry.get("hardware_frontiers") or []
        if hw_frontiers:
            lines.extend(
                [
                    "",
                    "## 8. Hardware-Tiered Compute Frontiers (`COLAB_SINGLE_GPU` & `SUPERCOMPUTER_HPC`)",
                    "",
                    "| ID | Tier | Sector | Budget / Hardware | Target Script / Spec | Anchor Nodes | Summary |",
                    "| :---: | :--- | :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for entry in hw_frontiers:
                fid = str(entry.get("id") or "")
                ftier = str(entry.get("tier") or "")
                fsec = str(entry.get("sector") or "—")
                fbud = str(entry.get("budget") or "—").replace("|", "/")
                ftarg = str(entry.get("target") or "—").replace("|", "/")
                fanclist = [str(a) for a in (entry.get("anchor_nodes") or [])]
                fanc_str = ", ".join(f"`{a}`" for a in fanclist[:3]) + (
                    f" (+{len(fanclist) - 3} more)" if len(fanclist) > 3 else ""
                )
                fsum = str(entry.get("summary") or "").replace("\n", " ").replace("|", "/")
                lines.append(
                    f"| **`{fid}`** | `{ftier}` | `{fsec}` | {fbud} | `{ftarg}` | {fanc_str or '—'} | {fsum} |"
                )

        lines.append("")
        return "\n".join(lines)

    def export_nogo_ledger_markdown(self) -> str:
        """
        Auto-generate `docs/vpft_nogo_ledger.md` directly from Layer-1 Proof DAG
        `NOGO_MILESTONE` nodes, `pivots_from` edges, and cross-DAG `NG-*` tags.
        """
        results = self.evaluate_all()
        sv = str(self.registry.get("schema_version") or SCHEMA_VERSION)
        rel = str(self.registry.get("release") or "5.32.0")

        pivoted_by: Dict[str, List[str]] = defaultdict(list)
        for pnid, pnode in sorted(self.nodes.items()):
            for ng in pnode.get("pivots_from") or []:
                if ng in self.nodes:
                    pivoted_by[ng].append(pnid)

        _ng_re = re.compile(r"NG-(?:I|II|III|IV)\.\d+[a-z]?")
        _roman_rank = {"I": 1, "II": 2, "III": 3, "IV": 4}

        def _ng_sort_key(tag: str) -> Tuple[int, int, str, str]:
            m = re.match(r"NG-(I|II|III|IV)\.(\d+)([a-z]?)", tag)
            if not m:
                return (99, 0, "", tag)
            return (_roman_rank.get(m.group(1), 99), int(m.group(2)), m.group(3), tag)

        tag_to_nodes: Dict[str, List[str]] = defaultdict(list)
        nogo_ids: List[str] = []
        for nid, comp in sorted(results.items()):
            node = self.nodes[nid]
            if comp.effective_status == "NOGO_MILESTONE":
                nogo_ids.append(nid)
            blob = " ".join(
                [
                    str(node.get("title") or ""),
                    str(node.get("statement") or ""),
                    str((node.get("numeric_rigor") or {}).get("mesh_or_tol") or ""),
                ]
            )
            for tag in set(_ng_re.findall(blob)):
                tag_to_nodes[tag].append(nid)

        lines: List[str] = [
            f"# VPFT Master No-Go Ledger — Auto-Generated from Proof DAG (`Schema v{sv}`, Release `{rel}`)",
            "",
            "> **Single Source of Truth:** Auto-generated directly from `proof_graph/vpft_dag.yaml` (`levels/00..07`) via `scripts/export_proof_views.py --all`. Do **not** hand-edit; add `NOGO_PROVED` nodes (`NOGO_MILESTONE`) and `pivots_from` links to `proof_graph/levels/*.yaml` instead.",
            "> **Historical Narrative Archive:** Pre-Round-97 exploratory prose tables (Rounds 1–96) are preserved on Google Drive inside `VPFT_Drive_Data/archive/superseded_historical_docs_2026_12_15.zip`.",
            "",
            f"- **First-Class `NOGO_MILESTONE` DAG Nodes:** `{len(nogo_ids)}`",
            f"- **Indexed Cross-DAG `NG-*` Obstruction Tags:** `{len(tag_to_nodes)}`",
            "",
            f"## 1. First-Class `NOGO_MILESTONE` DAG Nodes & `pivots_from` Resolutions (`{len(nogo_ids)}`)",
            "",
            "| Sector | No-Go Node ID | `NG-*` Tags | Pivoted / Resolved By | Title | Verification |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for nid in sorted(nogo_ids):
            node = self.nodes[nid]
            sec = (node.get("wbs_path") or ["—"])[0]
            blob = " ".join(
                [
                    str(node.get("title") or ""),
                    str(node.get("statement") or ""),
                    str((node.get("numeric_rigor") or {}).get("mesh_or_tol") or ""),
                ]
            )
            tags = sorted(set(_ng_re.findall(blob)), key=_ng_sort_key)
            tags_str = ", ".join(f"`{t}`" for t in tags) or "—"
            piv_str = ", ".join(f"`{p}`" for p in pivoted_by.get(nid) or []) or "—"
            title = str(node.get("title") or "").replace("|", "/")
            ver = node.get("verification") or {}
            ver_parts: List[str] = []
            if ver.get("lean_ref"):
                ver_parts.append(f"`{ver['lean_ref']}`")
            pyrefs = ver.get("pytest_refs") or []
            if pyrefs:
                ver_parts.append(f"`{pyrefs[0].split('::')[0]}`")
            ver_str = "; ".join(ver_parts) or "—"
            lines.append(f"| `{sec}` | `{nid}` | {tags_str} | {piv_str} | {title} | {ver_str} |")

        lines.extend(
            [
                "",
                f"## 2. Complete Cross-DAG `NG-*` Obstruction Tag Index (`{len(tag_to_nodes)}`)",
                "",
                "| `NG` Tag | Anchor DAG Node(s) | Effective Status |",
                "| :--- | :--- | :--- |",
            ]
        )
        for tag in sorted(tag_to_nodes, key=_ng_sort_key):
            anchors = sorted(set(tag_to_nodes[tag]))
            anc_str = ", ".join(f"`{a}`" for a in anchors)
            eff_str = ", ".join(f"`{results[a].effective_status}`" for a in anchors)
            lines.append(f"| **`{tag}`** | {anc_str} | {eff_str} |")

        lines.append("")
        return "\n".join(lines)

    def export_latex_paper3_table(self, paper_scope: Optional[str] = None) -> str:
        """Export an auto-generated LaTeX dependency table for Paper III."""
        results = self.evaluate_all()

        _latex_escapes = {
            "\\": r"\textbackslash{}",
            "_": r"\_",
            "%": r"\%",
            "&": r"\&",
            "#": r"\#",
            "$": r"\$",
            "^": r"\textasciicircum{}",
            "~": r"\textasciitilde{}",
            "<": r"\textless{}",
            ">": r"\textgreater{}",
            "|": r"\textbar{}",
        }
        _esc_re = re.compile("|".join(re.escape(k) for k in _latex_escapes))

        def esc(s: str) -> str:
            return _esc_re.sub(lambda m: _latex_escapes[m.group(0)], s)

        lines = [
            r"% Auto-generated by proof_dag_engine.py (Schema v1.1) — DO NOT HAND-EDIT",
            r"{\scriptsize",
            r"\setlength{\tabcolsep}{2.8pt}",
            r"\renewcommand{\arraystretch}{0.78}",
            r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{3.3cm}>{\raggedright\arraybackslash}p{2.7cm}>{\raggedright\arraybackslash}p{2.9cm}>{\raggedright\arraybackslash}p{5.8cm}@{}}",
            r"\caption{Machine-computed VPFT Proof Dependency DAG Ledger (Schema v1.1).}\label{tab:generated-dag-ledger}\\",
            r"\toprule",
            r"\textbf{Node ID} & \textbf{Effective Status} & \textbf{Claim Class} & \textbf{Title} \\",
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{4}{@{}l}{\emph{(Continued from previous page)}}\\",
            r"\toprule",
            r"\textbf{Node ID} & \textbf{Effective Status} & \textbf{Claim Class} & \textbf{Title} \\",
            r"\midrule",
            r"\endhead",
            r"\bottomrule",
            r"\endfoot",
        ]
        for nid in self._scope_nodes(paper_scope):
            comp = results[nid]
            title = self.nodes[nid]["title"]
            lines.append(
                f"\\texttt{{{esc(nid)}}} & \\texttt{{{esc(comp.effective_status)}}} & "
                f"\\texttt{{{esc(comp.claim_class or 'NONE')}}} & {esc(title)} \\\\"
            )
        lines.extend([r"\end{longtable}", r"}"])
        return "\n".join(lines)

    def export_freeze_manifest(self, paper_scope: str) -> Dict[str, Any]:
        """Generate a deterministic SHA-256 freeze manifest for archival/Zenodo release."""
        results = self.evaluate_all()
        scoped_ids = self._scope_nodes(paper_scope)
        sv = str(self.registry.get("schema_version") or SCHEMA_VERSION)
        canonical_payload = json.dumps(
            {
                "schema_version": sv,
                "paper_scope": paper_scope,
                "nodes": [self.nodes[nid] for nid in scoped_ids],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(canonical_payload).hexdigest()
        slice_cfg = self.publication_slices.get(paper_scope) or {}
        is_standalone = (paper_scope in STANDALONE_CLOSURE_PAPERS) or bool(
            slice_cfg.get("standalone_closure")
        )
        check_closure = is_standalone or bool(slice_cfg.get("ancestor_closed"))
        gate_errors = self.audit_all_gates(
            paper_scope=paper_scope,
            check_scope_closure=check_closure,
        )
        return {
            "schema_version": sv,
            "paper_scope": paper_scope,
            "sha256": digest,
            "node_count": len(scoped_ids),
            "gates_passed": len(gate_errors) == 0,
            "gate_errors": gate_errors,
            "nodes": [
                {
                    "id": nid,
                    "local_status": results[nid].local_status,
                    "effective_status": results[nid].effective_status,
                    "claim_class": results[nid].claim_class,
                }
                for nid in scoped_ids
            ],
        }


# =============================================================================
# 5. EMBEDDED REPAIRED VPFT STARTER REGISTRY (SCHEMA v1.1)
# =============================================================================

STARTER_REGISTRY: Dict[str, Any] = {
    "schema_version": "1.1",
    "release": "5.22.0",
    "master_action_inventory": {
        "Paper1": {
            "action_ref": "Paper 1 Discrete Disphenoid Complex T_Vor",
            "fields": {
                "A_mu": {"kind": "1-cochain", "rep": "U(1)_em", "role": "DEC Maxwell"}
            },
            "explicitly_retired_fields": ["G_P_incomplete_2skeleton"],
        },
        "Paper3": {
            "action_ref": "Paper 3 TEGR + Generalized BPS-Skyrme Action",
            "fields": {
                "e_A_mu": {"kind": "1-form coframe", "rep": "SO+(1,3)", "role": "TEGR"},
                "B_munu": {"kind": "2-form", "rep": "U(1)_KR", "role": "KR-Hopf vorticity"},
                "C_nurhosig": {"kind": "3-form", "rep": "U(1)_4F", "role": "4-form vacuum"},
                "N_S3": {"kind": "0-form S^3 map", "rep": "SU(2)", "role": "BPS-Skyrme hadrons"},
            },
            "explicitly_retired_fields": ["sigma_dilaton", "u_mu_JB_comoving"],
        },
        "PaperI_EFT": {
            "action_ref": "Paper I Eq. (2.10) [Repaired Covariant EFT]",
            "fields": {
                "e_A_mu": {"kind": "1-form coframe", "rep": "SO+(1,3)", "role": "TEGR gravity"},
                "B_munu": {"kind": "2-form potential", "rep": "U(1)_KR", "role": "KR-Hopf vorticity"},
                "C_nurhosig": {"kind": "3-form potential", "rep": "U(1)_4F", "role": "4-form vacuum & DE"},
                "N_S3": {"kind": "0-form map to S^3", "rep": "SU(2)", "role": "E2+E4+E6 Skyrme hadrons"},
                "A_mu": {"kind": "1-form connection", "rep": "U(1)_em", "role": "Maxwell EM"},
                "Psi_D": {"kind": "4-component spinor", "rep": "SL(2,C)", "role": "Lepton doublet (nu_e, e^-)"},
            },
            "explicitly_retired_fields": [
                "X_a_bare_Kn_penalty",
                "sigma_dilaton",
                "u_mu_JB_comoving",
                "psi_duplicate_scalar",
            ],
        },
        "Paper4": {
            "action_ref": "Paper 4 Unified Exterior-Form EFT & Open Frontier",
            "fields": {
                "e_A_mu": {"kind": "1-form coframe", "rep": "SO+(1,3)", "role": "TEGR / Cartan-Regge"},
                "B_munu": {"kind": "2-form potential", "rep": "U(1)_KR", "role": "KR-Hopf vorticity"},
                "C_nurhosig": {"kind": "3-form potential", "rep": "U(1)_4F", "role": "4-form vacuum & DE"},
                "N_S3": {"kind": "0-form map to S^3", "rep": "SU(2)", "role": "E2+E4+E6 Skyrme hadrons"},
                "A_mu": {"kind": "1-form connection", "rep": "U(1)_em", "role": "Maxwell EM"},
                "Psi_D": {"kind": "4-component spinor", "rep": "SL(2,C)", "role": "Lepton doublet"},
            },
            "explicitly_retired_fields": [
                "X_a_bare_Kn_penalty",
                "sigma_dilaton",
                "u_mu_JB_comoving",
                "psi_duplicate_scalar",
            ],
        },
    },
    "symbol_registry": {
        "q_em": {
            "canonical_definition": "Universal U(1)_em gauge charge on T_Vor / A_mu (n_q for Hopf hadrons, Q_em = 1/2 - T_3 for leptons).",
            "defining_node": "L5.1.1",
            "deprecated_aliases": ["eta_em_linear_horn_tilt"],
        },
        "k_eff": {
            "canonical_definition": "sigma_eff * (A_prim / d_prim) with constitutive closure sigma_eff ~ R_prop r_prop / h_prop^2.",
            "defining_node": "L4.1.0_EFT",
            "deprecated_aliases": ["bare_R_times_r_without_h_bridge"],
        },
    },
    "regime_rules": {
        "mutually_exclusive_cutoffs": [
            ["dK_to_0_covariant_EFT", "finite_dK_physical_UV_cutoff"]
        ],
        "dimension_slot_locks": {
            "4D_loop_regulator": ["4D_Lorentzian", "4D_Euclidean"],
        },
    },
    "nodes": [
        {
            "id": "L0.0.1",
            "wbs_path": ["L0_Plenum", "Axioms", "Fluid_Kinematics"],
            "title": "Volume-preserving SDiff(R^3) fluid parcel kinematics",
            "statement": "Plenum flows are represented by smooth volume-preserving diffeomorphisms X^a(t,x) with conserved current J_X^mu.",
            "local_status": "AXIOM_BU",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": [],
            "narrative_role": "axiom",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Sec. 2.1",
            "verification": {"pytest_refs": ["tests/test_01_base_action.py"], "lean_ref": None},
        },
        {
            "id": "L0.1.0_NOGO",
            "wbs_path": ["L0_Plenum", "Eliminations", "Elastic_Solid_NoGo"],
            "title": "Elastic-label solid no-go (prestress and t^2 vortex wind-up)",
            "statement": "Inverse-label elastic solids suffer rho_e + p_e = sigma_e l^2 > 0 prestress and t^2 shear wind-up.",
            "local_status": "NOGO_PROVED",
            "claim_class": "ELIMINATION_NOGO",
            "depends_on": ["L0.0.1"],
            "narrative_role": "nogo_wall",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Prop. 2.1",
            "verification": {"pytest_refs": ["tests/test_01_base_action.py"], "lean_ref": None},
        },
        {
            "id": "L0.2.0_NOGO",
            "wbs_path": ["L0_Plenum", "Eliminations", "Degenerate_Parcel_Penalty"],
            "title": "m_pl -> 0+ bare K_n(n_op - 1)^2 penalty pathology",
            "statement": "Taking m_pl -> 0+ at fixed K_n > 0 drives sound speed c_s -> infinity and yields FRW negative dust -K_n C_0 a^-3.",
            "local_status": "NOGO_PROVED",
            "claim_class": "ELIMINATION_NOGO",
            "depends_on": ["L0.0.1"],
            "narrative_role": "nogo_wall",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Sec. 2.3 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L0.2.1",
            "wbs_path": ["L0_Plenum", "Parcel_Current", "Kinematic_SDiff_Invariance"],
            "title": "Off-shell parcel current conservation and zero vortex wind-up",
            "statement": "On any background operational metric g_op, d_mu J_X^mu = 0 identically and n_op has zero t^2 shear wind-up.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L0.0.1"],
            "pivots_from": ["L0.1.0_NOGO", "L0.2.0_NOGO"],
            "narrative_role": "core_theorem",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 2.2 (kinematic part)",
            "verification": {"pytest_refs": ["tests/test_01_base_action.py"], "lean_ref": None},
        },
        {
            "id": "L0.3.1",
            "wbs_path": ["L0_Plenum", "Vorticity", "KR_Hopf_Coupling"],
            "title": "Gauge-invariant Kalb-Ramond-Hopf rotational vorticity & zero 1/r monopole",
            "statement": "Coupling B_munu to Sigma_Hopf^munu yields ghost-free rho_0 > 0, curl(v_circ) = Gamma_0 B_Hopf != 0, I_vort = 4 pi^2 / 3, and dipolar O(r^-3) tail (zero 1/r fifth force).",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NON_CONTAMINATION_CHECK",
            "depends_on": ["L0.0.1"],
            "extended_by": ["L0.3.2_EXT"],
            "action_fields_used": ["B_munu", "N_S3"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "nonlinear_classical",
                "scale_window": "E << M_Pl",
            },
            "narrative_role": "core_theorem",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 2.3 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_42_sakharov_hopf_vorticity_and_proof_audit.py"], "lean_ref": None},
        },
        {
            "id": "L0.3.2_EXT",
            "wbs_path": ["L0_Plenum", "Vorticity", "Multi_Soliton_Vorticity"],
            "title": "Extend analytic Kalb-Ramond-Hopf I_vort to coupled Q >= 2 multi-solitons",
            "statement": "Compute exact Coulomb-gauge rotational vorticity and multipole decay for interacting Q >= 2 configurations.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L0.3.1"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper III Table 2 (L0.3 ext)",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "Analytic or <1e-8 numeric verification of zero monopole 1/r coupling for Q=2,3.",
        },
        {
            "id": "L0.4.0_EFT",
            "wbs_path": ["L0_Plenum", "Vacuum_4Form", "Mu_q_Selection"],
            "title": "4-form integration constant mu_q selection",
            "statement": "Selecting cosmological integration constant mu_q = eps'_vac(q_*) fixes q = q_* = const across FRW expansion.",
            "local_status": "POSTULATE_EFT",
            "claim_class": "INHERITED_CONSEQUENCE",
            "depends_on": [],
            "retired_by": ["L0.4.9_OPEN"],
            "action_fields_used": ["C_nurhosig"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "nonlinear_classical",
                "scale_window": "cosmological",
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Sec. 2.4",
            "verification": {"pytest_refs": ["tests/test_35_unified_cross_sector_closures.py"], "lean_ref": None},
        },
        {
            "id": "L0.4.1",
            "wbs_path": ["L0_Plenum", "Vacuum_4Form", "Gibbs_Duhem_Compressibility"],
            "title": "4-form vacuum compressibility & zero FRW negative-dust contamination",
            "statement": "Varying C_nurhosig locks q(t,x) = q_* = const across cosmic expansion, eliminating -K_n C_0 a^-3 negative dust and preserving G_dot = 0.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NON_CONTAMINATION_CHECK",
            "depends_on": ["L0.4.0_EFT"],
            "pivots_from": ["L0.2.0_NOGO"],
            "action_fields_used": ["C_nurhosig"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "nonlinear_classical",
                "scale_window": "cosmological",
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 2.3(2) & Sec. 11.4",
            "verification": {"pytest_refs": ["tests/test_40_static_plenum_weyl_and_reformation.py"], "lean_ref": None},
        },
        {
            "id": "L0.4.9_OPEN",
            "wbs_path": ["L0_Plenum", "Vacuum_4Form", "Ab_Initio_Vacuum_Selection"],
            "title": "Ab initio origin of mu_q naturalness and standing-vortex NEC",
            "statement": "Derive dynamically why |delta_mu_q / mu_0| ~ 10^-120 and resolve standing-lattice NEC microphysics.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": [],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper I Open Prob. 4",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "First-principles relaxation mechanism bypassing Weinberg's no-go theorem.",
        },
        {
            "id": "L1.1.1",
            "wbs_path": ["L1_Crystal", "Geometry", "G_V_12Center_Graph"],
            "title": "Periodic 12-center 4-regular orthogonal graph G_V on T_4^3",
            "statement": "Signed-permutation orbit O(0,1,2) mod 4Z^3 yields |V|=12, |E|=24, bipartite (6+6), isotropic sum(delta delta^T) = 16 I_3.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": [],
            "extended_by": ["L1.1.9_OPEN_NUCLEATION"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Prop. 2.1 / Paper I Prop. 3.1",
            "verification": {"pytest_refs": ["tests/test_02_spinar_kelvin_foam.py"], "lean_ref": "planned:VPFT.Crystal.G_V"},
        },
        {
            "id": "L1.1.2",
            "wbs_path": ["L1_Crystal", "Geometry", "Clash_Free_Torus_Packing"],
            "title": "Clash-free 45-degree bevel torus packing at h = R + sqrt(2) r",
            "statement": "Nearest-neighbor tori meet externally at unique 45-deg bevel ports; all non-neighbors maintain gap >= 2(sqrt(2)-1)r > 0.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.1"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Thm. 2.2 / Paper I Thm. 3.2",
            "verification": {"pytest_refs": ["tests/test_02_spinar_kelvin_foam.py"], "lean_ref": "planned:VPFT.Crystal.ClashFree"},
        },
        {
            "id": "L1.1.3",
            "wbs_path": ["L1_Crystal", "Geometry", "Voronoi_Disphenoid_TVor"],
            "title": "Space-filling 4-facet Voronoi disphenoid & complete complex T_Vor (chi=0)",
            "statement": "Voronoi partition of d_K V_K gives 12 congruent 4-facet disphenoids (V=16/3 d_K^3, A=4 sqrt(2) d_K^2) forming T_Vor = (2,14,24,12), chi=0.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.1"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Prop. 2.3 / Paper I Prop. 3.3",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": "planned:VPFT.Crystal.Disphenoid"},
        },
        {
            "id": "L1.1.9_OPEN_NUCLEATION",
            "wbs_path": ["L1_Crystal", "Dynamics", "Dynamic_Period_Nucleation"],
            "title": "Dynamical nucleation of period scale d_K from continuum fluid",
            "statement": "Derive why vortex cells spontaneously crystallize at period d_K.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L0.0.1", "L1.1.3"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper III Table 2 (L1.1)",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "Nonlinear fluid or superfluid free-energy minimum dynamically selecting d_K.",
        },
        {
            "id": "L1.2.0_NOGO",
            "wbs_path": ["L1_Crystal", "Eliminations", "SC_BCC_FCC_Parallel_Slip"],
            "title": "SC, BCC, FCC (K_4), and parallel-axis bevel-slip obstructions",
            "statement": "SC/BCC/parallel crystals admit 0% coplanar 45-deg bevel ports; FCC K_4 clique caps bevel contacts at <= 50% (BCC isotropy=Yes).",
            "local_status": "NOGO_PROVED",
            "claim_class": "ELIMINATION_NOGO",
            "depends_on": [],
            "narrative_role": "nogo_wall",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Thm. 3.1 / Paper I Thm. 3.5",
            "verification": {"pytest_refs": ["tests/test_14_lattice_selection.py"], "lean_ref": "planned:VPFT.Crystal.NoGoLattices"},
        },
        {
            "id": "L1.2.1",
            "wbs_path": ["L1_Crystal", "Chirality", "Zero_Slip_Alternating_Handedness"],
            "title": "Closed-form zero-slip eigenstates, H(v) = -H(w), and (2,2,2) Stokes balance",
            "statement": "s_T(v) = eta_T chi(v) o(v), s_P(v) = eta_P o(v) achieve 0/24 slip with exact (2,2,2) axis equipartition on V_+ and V_-.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.1", "L1.1.2"],
            "pivots_from": ["L1.2.0_NOGO"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Cor. 3.2 / Paper I Cor. 3.6",
            "verification": {"pytest_refs": ["tests/test_14_lattice_selection.py", "tests/test_34_audit_closures_and_photon_uv.py"], "lean_ref": "planned:VPFT.Crystal.ZeroSlip"},
        },
        {
            "id": "L2.1.1",
            "wbs_path": ["L2_Cell_Waves", "Horn_Mechanics", "Smooth_Horn_And_Isoenergetic_Rect"],
            "title": "C^3 Horn stationarity (r_H = sqrt(10)/7), K_crit, and isoenergetic Hill rectification",
            "statement": "Smooth constant-core-volume Horn equilibrium requires K_cell > K_crit; orthogonal energy-normalized rotation preserves E^+ = E^- while rectifying pairs by +(96/343) sin^2(theta).",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.2"],
            "extended_by": ["L2.1.2_EXT"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Thm. 5.2 / Paper I Thm. 4.1 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L2.1.2_EXT",
            "wbs_path": ["L2_Cell_Waves", "Horn_Mechanics", "Genus0_Hill_Envelope"],
            "title": "Couple full genus-0 Hill-vortex envelope beyond s_D = 1 (r > R)",
            "statement": "Replace rigid-torus leading surrogate with exact axisymmetric Fraenkel-Norbury-Hill profiles for s_D < 1.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L2.1.1"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper III Table 2 (L2.1)",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "Converged 2D axisymmetric Euler solver matching I_T(s), I_P(s) smoothly across s_D = 1.",
        },
        {
            "id": "L2.2.1",
            "wbs_path": ["L2_Cell_Waves", "Homogenization", "Voronoi_Hodge_Wave_Bridge"],
            "title": "Intrinsic Voronoi Hodge bridge (c_macro = c_micro, gap > 0.6068, zeta_4 = 1/9)",
            "statement": "Exact facet ratio A_prim/d_prim = 4 d_K and V_cell = 16/3 d_K^3 close c_macro^2 = c_micro^2, certify gap > 0.6068, and prove spherical quartic isotropy zeta_4 = 1/9.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.3"],
            "extended_by": ["L2.2.9_OPEN_KPORT"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Thm. 4.1 / Paper I Thm. 4.2",
            "verification": {"pytest_refs": ["tests/test_05_hyperbolicity_and_homogenization.py", "tests/test_15_observational_bounds_and_uv.py"], "lean_ref": "planned:VPFT.Hodge.WaveBridge"},
        },
        {
            "id": "L2.2.9_OPEN_KPORT",
            "wbs_path": ["L2_Cell_Waves", "Homogenization", "Microscopic_Kport_NS"],
            "title": "Derive microscopic port stiffness K_port from cellular Navier-Stokes flow",
            "statement": "Evaluate dimensionless constant eta_K = K_port / (rho_0 Gamma_0^2 d_K) from 3D warped disphenoid fluid flow.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L0.0.1", "L1.1.3"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper III Sec. 4 Priority 2",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "3D nonlinear cellular flow simulation converging eta_K to <1% mesh error.",
        },
        {
            "id": "L3.2.0_EFT",
            "wbs_path": ["L3_Solitons", "Generalized_BPS_Skyrme", "Gradient_Couplings"],
            "title": "Generalized BPS-Skyrme couplings (lambda_6, e_S, f_pi, mu_V = 0)",
            "statement": "Effective gradient-expansion couplings of the smooth E_2 + E_4 + E_6 Skyrme action at fixed hadronic scale.",
            "local_status": "POSTULATE_EFT",
            "claim_class": "INHERITED_CONSEQUENCE",
            "depends_on": ["L0.0.1"],
            "retired_by": ["L3.2.9_OPEN_NS_SKYRME"],
            "action_fields_used": ["N_S3"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "nonlinear_classical",
                "scale_window": "E << 4 pi f_pi",
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Sec. 5.3 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L3.2.2_NO_FIFTH_FORCE",
            "wbs_path": ["L3_Solitons", "Generalized_BPS_Skyrme", "Zero_Dilaton_Fifth_Force"],
            "title": "Derrick stabilization (E_2 = E_4 + 3 E_6) with zero massless dilaton fifth force",
            "statement": "Deleting dynamical sigma(t,x) in favor of smooth E_2 + E_4 + E_6 yields finite-radius hadronic solitons with zero long-range scalar fifth force.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NON_CONTAMINATION_CHECK",
            "depends_on": ["L3.2.0_EFT"],
            "action_fields_used": ["N_S3", "e_A_mu"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "nonlinear_classical",
                "scale_window": "E << 4 pi f_pi",
            },
            "narrative_role": "core_theorem",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Sec. 5.3 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L3.2.9_OPEN_NS_SKYRME",
            "wbs_path": ["L3_Solitons", "Generalized_BPS_Skyrme", "Derive_Couplings_NS"],
            "title": "Derive (lambda_6, e_S, f_pi) ratios from cellular Navier-Stokes / V_+- modes",
            "statement": "Compute continuum Skyrme gradient couplings directly from collective disphenoid vortex dynamics.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.2.1", "L2.2.9_OPEN_KPORT"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper III Sec. 4 Priority 2 (L3.2)",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "Explicit coarse-graining derivation yielding positive (lambda_6, e_S, f_pi).",
        },
        {
            "id": "L4.1.0_EFT",
            "wbs_path": ["L4_Gravity", "4.1_Kinematic_Clocks", "Collar_Constitutive_Closure"],
            "title": "Constitutive collar closures sigma_eff ~ R_prop r_prop / h_prop^2",
            "statement": "Dimensionless bevel-collar conductance k_eff and poloidal inertia scale as R_prop r_prop / h_prop^2 and r_prop^2 / h_prop^2 inside an incompressible disphenoid cell.",
            "local_status": "POSTULATE_EFT",
            "claim_class": "ANALOG_DICTIONARY",
            "depends_on": ["L1.1.3"],
            "retired_by": ["L4.1.9_OPEN_NS_COLLAR"],
            "symbols_bound": ["k_eff"],
            "narrative_role": "eft_bridge",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Sec. 5.2 / Paper I Sec. 6.2",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L4.1.1",
            "wbs_path": ["L4_Gravity", "4.1_Kinematic_Clocks", "Incompressible_Cell_Time_Dilation"],
            "title": "Incompressible cell strain (h_prop = const) & analog clock law dtau/dt = sqrt(R/r) = e^(alpha+beta)",
            "statement": "Under h_prop = R_prop + sqrt(2) r_prop = const and coordinate cell step h_coord = e^{-alpha} h_0, c_op/c_* = e^{-alpha} sqrt(R/r) = e^beta and dtau/dt = sqrt(R/r) = e^(alpha+beta).",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "ANALOG_DICTIONARY",
            "depends_on": ["L2.2.1", "L4.1.0_EFT"],
            "symbols_bound": ["k_eff"],
            "narrative_role": "eft_bridge",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Prop. 5.1 / Paper I Thm. 6.1",
            "verification": {"pytest_refs": ["tests/test_09_spinar_time_dilation.py", "tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L4.1.9_OPEN_NS_COLLAR",
            "wbs_path": ["L4_Gravity", "4.1_Kinematic_Clocks", "Derive_Collar_From_NS"],
            "title": "Derive sigma_eff ~ Rr/h^2 directly from Navier-Stokes facet flow",
            "statement": "Eliminate constitutive postulate L4.1.0_EFT by solving incompressible facet momentum transfer.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L0.0.1", "L1.1.3"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper III Sec. 4 Priority 2 (L4.1)",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "3D cellular flow solution verifying c_op^2 / c_*^2 = R_prop / r_prop to O(phi^2).",
        },
        {
            "id": "L4.2.1",
            "wbs_path": ["L4_Gravity", "4.2_BottomUp_Newton", "Disphenoid_Poisson_20736"],
            "title": "Bottom-up disphenoid Poisson equation & 20,736-node 1/r^2 CG verification",
            "statement": "Minimizing bevel-port strain plus clock energy homogenizes to nabla^2 Phi_N = 4 pi G_eff rho_mass (0.15% isotropy, 0.24% 1/r^2 match).",
            "local_status": "PASS_NUMERIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.1", "L2.2.1"],
            "numeric_rigor": {
                "continuum_claim": True,
                "convergence_order_verified": True,
                "mesh_or_tol": "20,736-node 12^3 CG residual 7.92e-13; 0.15% cubic isotropy",
                "referee_objections_logged": [],
            },
            "narrative_role": "core_theorem",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 7.1",
            "verification": {"pytest_refs": ["tests/test_20_bottom_up_gravity.py"], "lean_ref": None},
        },
        {
            "id": "L4.2.2",
            "wbs_path": ["L4_Gravity", "4.2_BottomUp_Newton", "3D_Fluid_SO3_Selection"],
            "title": "Pure 3D SDiff(R^3) fluid SO(3) frame-indifference selects (1,2,-4) torsion ray",
            "statement": "Annihilating all 3 antisymmetric 3D spatial rotations in the 9x9 Fourier Hessian uniquely fixes (c_1,c_2,c_3) = c_1(1,2,-4).",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L0.0.1"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 7.6(1)",
            "verification": {"pytest_refs": ["tests/test_20_bottom_up_gravity.py"], "lean_ref": None},
        },
        {
            "id": "L4.3.0_NOGO_SCALAR",
            "wbs_path": ["L4_Gravity", "4.3_Relativistic_TEGR", "Pure_Scalar_Ceiling_NoGo"],
            "title": "Pure-scalar gravity no-go (2PN_ij = 2 ceiling, zero TT spin-2 modes)",
            "statement": "Any two-scalar (alpha, beta) gravity model fails solar lensing or locks at 2PN_ij = 2 != 3/2 with zero tensor gravitons.",
            "local_status": "NOGO_PROVED",
            "claim_class": "ELIMINATION_NOGO",
            "depends_on": [],
            "narrative_role": "nogo_wall",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Prop. A.1",
            "verification": {"pytest_refs": ["tests/test_04_gravity_ppn.py", "tests/test_07_coframe_spin2_gate.py"], "lean_ref": None},
        },
        {
            "id": "L4.3.0_NOGO_COSSERAT",
            "wbs_path": ["L4_Gravity", "4.3_Relativistic_TEGR", "Cosserat_Schur_Sylvester_NoGo"],
            "title": "Passive spring & Cosserat Schur-complement no-go (Sylvester inertia law)",
            "statement": "T_TEGR carries -2/3 v^2 vector weight; Sylvester's inertia law forbids generating a negative eigenvalue from a positive-definite quadratic form.",
            "local_status": "NOGO_PROVED",
            "claim_class": "ELIMINATION_NOGO",
            "depends_on": [],
            "narrative_role": "nogo_wall",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Props. 7.3 & 7.4 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_42_sakharov_hopf_vorticity_and_proof_audit.py"], "lean_ref": None},
        },
        {
            "id": "L4.3.0_NOGO_STUECKELBERG",
            "wbs_path": ["L4_Gravity", "4.3_Relativistic_TEGR", "FD_Stueckelberg_Ghost_NoGo"],
            "title": "Finite-difference Stueckelberg dressing ghost no-go at O(d_K^2)",
            "statement": "Discrete finite-difference Leibniz breakdown traps site-local Lorentz dressings as 6 O(d_K^2) Boulware-Deser ghosts.",
            "local_status": "NOGO_PROVED",
            "claim_class": "ELIMINATION_NOGO",
            "depends_on": [],
            "narrative_role": "nogo_wall",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 7.10(1)",
            "verification": {"pytest_refs": ["tests/test_35_unified_cross_sector_closures.py"], "lean_ref": None},
        },
        {
            "id": "L4.3.1_EFT",
            "wbs_path": ["L4_Gravity", "4.3_Relativistic_TEGR", "4D_Local_Lorentz_Postulate"],
            "title": "Postulate 4D local SO^+(1,3) coframe boost invariance & fundamental kappa_G",
            "statement": "Impose 4D local Lorentz invariance on coframe e^A_mu with gravitational coupling kappa_G = 8 pi G / c_*^4.",
            "local_status": "POSTULATE_EFT",
            "claim_class": "INHERITED_CONSEQUENCE",
            "depends_on": [],
            "retired_by": ["L4.4.9_OPEN_BOOST_CPS"],
            "action_fields_used": ["e_A_mu"],
            "narrative_role": "eft_bridge",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Rem. 7.9 & Thm. 7.7",
            "verification": {"pytest_refs": ["tests/test_07_coframe_spin2_gate.py"], "lean_ref": None},
        },
        {
            "id": "IMP.GR.LOVELOCK_WEITZENBOCK",
            "wbs_path": ["L4_Gravity", "Imports", "Lovelock_Weitzenbock_TEGR"],
            "title": "Imported Lovelock-Weitzenbock uniqueness of (1,2,-4) TEGR = General Relativity",
            "statement": "Any 4D second-order coframe action obeying diffeomorphism and local SO^+(1,3) invariance with no extra light fifth-force fields reduces to TEGR = GR.",
            "local_status": "IMPORTED_THEOREM",
            "claim_class": "INHERITED_CONSEQUENCE",
            "depends_on": [
                "L4.2.2",
                "L4.3.1_EFT",
                "L3.2.2_NO_FIFTH_FORCE",
                "L0.4.1",
                "L0.3.1",
            ],
            "pivots_from": ["L4.3.0_NOGO_SCALAR"],
            "action_fields_used": ["e_A_mu", "B_munu", "C_nurhosig", "N_S3"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "nonlinear_classical",
                "scale_window": "E << M_Pl",
            },
            "interface_contract": {
                "source_citation": "Aldrovandi & Pereira (2013) [10]; Lovelock (1971)",
                "imported_equation": "det(e) R_LC = -det(e) T_TEGR + 2 d_mu(det(e) v^mu) => exact Einstein equations",
                "required_hypotheses": [
                    {
                        "h_id": "H1_3D_SO3",
                        "description": "3D fluid rotational indifference selects (1,2,-4) spatial torsion ray.",
                        "satisfied_by": "L4.2.2",
                    },
                    {
                        "h_id": "H2_4D_BOOST",
                        "description": "4D local SO^+(1,3) boost invariance and fundamental kappa_G.",
                        "satisfied_by": "L4.3.1_EFT",
                    },
                ],
                "non_contamination_checks": [
                    "L3.2.2_NO_FIFTH_FORCE",
                    "L0.4.1",
                    "L0.3.1",
                ],
                "prose_permission_block": (
                    "By Weitzenbock equivalence [10], a coframe action obeying 4D diffeomorphism "
                    "and local SO^+(1,3) symmetry (H2, adopted as an EFT postulate lifting our "
                    "bottom-up 3D SO(3) ray H1) is dynamically identical to General Relativity. "
                    "We verify via three non-contamination checks (L3.2.2, L0.4.1, L0.3.1) that "
                    "VPFT's Skyrmion, 4-form, and Kalb-Ramond-Hopf sectors add zero fifth forces "
                    "and zero FRW negative dust."
                ),
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 7.7 & Table 8",
            "verification": {"pytest_refs": ["tests/test_07_coframe_spin2_gate.py", "tests/test_42_sakharov_hopf_vorticity_and_proof_audit.py"], "lean_ref": None},
        },
        {
            "id": "L4.3.2",
            "wbs_path": ["L4_Gravity", "4.3_Relativistic_TEGR", "TEGR_GR_NonContamination"],
            "title": "PPN (gamma=beta=1, eta_N=0, alpha_1..3=0) & Peters-Mathews GW non-contamination",
            "statement": "Coupled VPFT-TEGR preserves exact Schwarzschild/RN limits, two massless TT gravitons, and Peters-Mathews binary inspiral luminosity.",
            "local_status": "PASS_ANALYTIC_AND_NUMERIC",
            "claim_class": "NON_CONTAMINATION_CHECK",
            "depends_on": ["IMP.GR.LOVELOCK_WEITZENBOCK"],
            "action_fields_used": ["e_A_mu"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "weak_field_1PN",
                "scale_window": "E << M_Pl",
            },
            "numeric_rigor": {
                "continuum_claim": False,
                "convergence_order_verified": False,
                "mesh_or_tol": "SymPy exact + BVP solve_bvp tol=1e-10",
                "referee_objections_logged": [],
            },
            "narrative_role": "core_theorem",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thms. 7.7 & 9.4",
            "verification": {"pytest_refs": ["tests/test_07_coframe_spin2_gate.py", "tests/test_13_frame_dragging_and_gw_gate.py"], "lean_ref": None},
        },
        {
            "id": "L4.3.3",
            "wbs_path": ["L4_Gravity", "4.3_Relativistic_TEGR", "Simplicial_Cartan_Regge_Nullity"],
            "title": "Stueckelberg-free simplicial Cartan-Regge 6|Delta_4| SO(1,3) gauge nullity",
            "statement": "Piecewise-flat simplicial Cartan-Regge preserves exact SO^+(1,3)^Delta_4 gauge invariance with 6|Delta_4| zero modes at finite d_K > 0.",
            "local_status": "PASS_NUMERIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L4.3.1_EFT"],
            "pivots_from": ["L4.3.0_NOGO_STUECKELBERG"],
            "extended_by": ["L4.3.9_OPEN_4D_CONVERGENCE"],
            "action_fields_used": ["e_A_mu"],
            "numeric_rigor": {
                "continuum_claim": False,
                "convergence_order_verified": False,
                "mesh_or_tol": "Curved N_4=3 48-DOF complex; 18 zero modes <1e-12",
                "referee_objections_logged": ["Requires non-perturbative 4D dynamical convergence as d_K -> 0."],
            },
            "narrative_role": "core_theorem",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Prop. 7.8, Thm. 7.10(2) & Prop. 7.11",
            "verification": {"pytest_refs": ["tests/test_35_unified_cross_sector_closures.py", "tests/test_36_loop_tidal_and_sublattice_milestones.py"], "lean_ref": None},
        },
        {
            "id": "L4.3.9_OPEN_4D_CONVERGENCE",
            "wbs_path": ["L4_Gravity", "4.3_Relativistic_TEGR", "Simplicial_4D_Dynamical_Convergence"],
            "title": "Non-perturbative (3+1)D simplicial Cartan-Regge continuum evolution convergence",
            "statement": "Prove smooth continuum convergence of dynamical 4D Lorentzian simplicial Cartan-Regge evolution without crumpled phases.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L4.3.3"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper I Table 9 Tier II",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "Convergent 4D simplicial IVP matching continuum Schwarzschild/GW waveforms as d_K -> 0.",
        },
        {
            "id": "L4.4.0_EFT",
            "wbs_path": ["L4_Gravity", "4.4_Induced_Gravity", "Covariant_Heat_Kernel_Cutoff"],
            "title": "Covariant UV cutoff scheme Lambda_UV = pi / d_K (Induced-Gravity Track)",
            "statement": "Assume a 4D Lorentz-invariant Schwinger-DeWitt heat-kernel cutoff at Lambda_UV = pi / d_K.",
            "local_status": "POSTULATE_EFT",
            "claim_class": "INHERITED_CONSEQUENCE",
            "depends_on": ["L1.1.3"],
            "retired_by": ["L4.4.9_OPEN_BOOST_CPS"],
            "validity_regime": {
                "spacetime_dim": "4D_Euclidean",
                "cutoff_mode": "finite_dK_physical_UV_cutoff",
                "field_strength": "1_loop",
                "scale_window": "E ~ M_Pl",
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["PaperII_EXP", "Paper4"],
            "manuscript_ref": "Paper II Sec. 2.3 / Paper 4",
            "verification": {"pytest_refs": ["tests/test_42_sakharov_hopf_vorticity_and_proof_audit.py"], "lean_ref": None},
        },
        {
            "id": "L4.4.1",
            "wbs_path": ["L4_Gravity", "4.4_Induced_Gravity", "Sakharov_Volovik_Positive_TEGR"],
            "title": "Positive-energy Sakharov-Volovik 1-loop induced TEGR (c_ind > 0, d_K ~ l_Pl)",
            "statement": "Integrating out strictly positive-energy lattice fields gives c_ind = +1/3 (3D T_Vor) or +2/3 (4D) > 0 without negative bare springs.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L4.2.2", "L4.4.0_EFT"],
            "pivots_from": ["L4.3.0_NOGO_COSSERAT"],
            "validity_regime": {
                "spacetime_dim": "4D_Euclidean",
                "cutoff_mode": "finite_dK_physical_UV_cutoff",
                "field_strength": "1_loop",
                "scale_window": "E ~ M_Pl",
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["PaperII_EXP", "Paper4"],
            "manuscript_ref": "Paper II Prop. 2.2 / Paper 4",
            "verification": {"pytest_refs": ["tests/test_42_sakharov_hopf_vorticity_and_proof_audit.py"], "lean_ref": None},
        },
        {
            "id": "L4.4.9_OPEN_BOOST_CPS",
            "wbs_path": ["L4_Gravity", "4.4_Induced_Gravity", "Aether_And_CPS_Protection"],
            "title": "Suppress O(Lambda_UV^2) Einstein-Aether & 1-loop CPS c_f = c_gamma to < 10^-22",
            "statement": "Prove dynamical IR suppression or 4D covariant UV protection keeping c_1..c_4 < 10^-15 and |c_f - c_gamma|/c < 10^-22.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L4.3.3"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper4"],
            "manuscript_ref": "Paper III Sec. 4 Priority 1 (Open Prob. 5)",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "Exact-symmetry or non-perturbative RG proof bounding Einstein-Aether & CPS below experimental limits.",
        },
        {
            "id": "L5.1.1",
            "wbs_path": ["L5_Maxwell", "Charge_Polarity", "Chiral_Vpm_And_Hopf_U1"],
            "title": "Exact 50/50 chiral V_+- polarity & compact-U(1) port charge quantization",
            "statement": "Anchoring q_em to the chiral V_+- sublattice and compact U(1)_em 1-cochain A_mu yields exact E(+1) = E(-1) CPT equality and q = n_q e_0.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.2.1"],
            "action_fields_used": ["A_mu"],
            "symbols_bound": ["q_em"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Secs. 8.2-8.3 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L5.2.0_NOGO_GP_FLAT",
            "wbs_path": ["L5_Maxwell", "Eliminations", "G_P_FlatBand_NoGo"],
            "title": "Incomplete 24-port complex G_P (chi = -12) traps 12 spurious flat bands",
            "statement": "Because chi(G_P) = 24 - 48 + 12 = -12, discrete Maxwell on G_P harbors 12 unphysical zero-frequency flat bands across the Brillouin zone.",
            "local_status": "NOGO_PROVED",
            "claim_class": "ELIMINATION_NOGO",
            "depends_on": ["L1.1.2"],
            "narrative_role": "nogo_wall",
            "target_papers": ["Paper1", "PaperI_EFT"],
            "manuscript_ref": "Paper 1 Thm. 6.1(1)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L5.2.1_TVOR_NILPOTENCY",
            "wbs_path": ["L5_Maxwell", "T_Vor_DEC", "Coboundary_Nilpotency"],
            "title": "Exact discrete U(1) coboundary nilpotency d_1(k) d_0(k) = 0 on T_Vor",
            "statement": "Discrete 1-cochain gauge complex on T_Vor satisfies d_1(k) d_0(k) = 0 identically across the Brillouin zone.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.3"],
            "action_fields_used": ["A_mu"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Thm. 6.1(2) / Paper I Sec. 9.2",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L5.2.2_TVOR_HODGE_ISO",
            "wbs_path": ["L5_Maxwell", "T_Vor_DEC", "Isotropic_Hodge_Stars"],
            "title": "Isotropic positive-definite Voronoi-Delaunay Hodge stars on T_Vor",
            "statement": "Exact dual-to-primal Voronoi metric ratios on T_Vor yield isotropic positive-definite 1-form and 2-form Hodge stars locking c_EM = c_op.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.3", "L2.2.1"],
            "action_fields_used": ["A_mu"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 9.1 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L5.2.3_TVOR_CHI_ZERO",
            "wbs_path": ["L5_Maxwell", "T_Vor_DEC", "Zero_Flat_Bands"],
            "title": "Exact vanishing twisted cohomology b_1(k != 0) = 0 on complete T_Vor (chi = 0)",
            "statement": "Completeness of T_Vor = (2,14,24,12) on T^3 enforces chi = 0 and dim(ker d_1(k)/im d_0(k)) = 0 for all k != 0.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L1.1.3"],
            "pivots_from": ["L5.2.0_NOGO_GP_FLAT"],
            "action_fields_used": ["A_mu"],
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Thm. 6.1(2)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "IMP.DEC.MAXWELL",
            "wbs_path": ["L5_Maxwell", "Imports", "DEC_Maxwell_Homogenization"],
            "title": "Imported DEC 1-cochain Maxwell homogenization theorem on T_Vor",
            "statement": "Any periodic 3-complex obeying (H1) d_1 d_0 = 0, (H2) isotropic positive-definite Hodge stars, and (H3) b_1(k != 0) = 0 homogenizes to flat-band-free Maxwell electrodynamics.",
            "local_status": "IMPORTED_THEOREM",
            "claim_class": "NATIVE_DERIVATION",
            "novelty_delta": "Proves bottom-up that the dual Kelvin disphenoid complex T_Vor satisfies all three DEC Maxwell homogenization hypotheses (H1-H3) directly from cell geometry.",
            "depends_on": [
                "L5.2.1_TVOR_NILPOTENCY",
                "L5.2.2_TVOR_HODGE_ISO",
                "L5.2.3_TVOR_CHI_ZERO",
            ],
            "action_fields_used": ["A_mu"],
            "validity_regime": {
                "spacetime_dim": "3D_spatial",
                "cutoff_mode": "finite_dK_analog_mesh",
                "field_strength": "linear",
                "scale_window": "k d_K << 1",
            },
            "interface_contract": {
                "source_citation": "Desbrun, Hirani, Leok & Marsden (2005); Braune et al. (IMRN 2025)",
                "imported_equation": "L_EM = (eps_eff/2)|E|^2 - (1/(2 mu_eff))|B|^2, 2 transverse photons, 0 flat bands",
                "required_hypotheses": [
                    {
                        "h_id": "H1_NILPOTENT",
                        "description": "Exact discrete coboundary identity d_1(k) d_0(k) = 0.",
                        "satisfied_by": "L5.2.1_TVOR_NILPOTENCY",
                    },
                    {
                        "h_id": "H2_ISO_HODGE",
                        "description": "Isotropic positive-definite Voronoi-Delaunay Hodge stars.",
                        "satisfied_by": "L5.2.2_TVOR_HODGE_ISO",
                    },
                    {
                        "h_id": "H3_NO_FLAT_BANDS",
                        "description": "Complete 2-skeleton with chi = 0 and b_1(k != 0) = 0.",
                        "satisfied_by": "L5.2.3_TVOR_CHI_ZERO",
                    },
                ],
                "non_contamination_checks": [],
                "prose_permission_block": (
                    "By DEC homogenization theorems [Desbrun et al. 2005], any periodic 3-complex "
                    "satisfying H1 (nilpotency), H2 (isotropic positive-definite Hodge stars), and "
                    "H3 (b_1(k != 0) = 0) reduces in the k d_K << 1 limit to flat-band-free Maxwell "
                    "electrodynamics. Because H1-H3 are all proved bottom-up on T_Vor, continuum "
                    "Maxwell propagation follows directly from disphenoid geometry."
                ),
            },
            "narrative_role": "core_theorem",
            "target_papers": ["Paper1", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper 1 Thm. 6.1 / Paper I Thm. 9.1 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_41_audit_remediation_and_bps_skyrme_repairs.py"], "lean_ref": None},
        },
        {
            "id": "L6.1.1_DIRAC_IN_ACTION",
            "wbs_path": ["L6_Quantum_QED", "Dirac_Leptons", "Covariant_Dirac_Action"],
            "title": "Manifestly 4D covariant spin-1/2 Dirac lepton doublet Psi_D in Master Action",
            "statement": "Include spin-1/2 Dirac doublet Psi_D coupled via torsion-free Levi-Civita spin connection Omega_mu (b_mu^torsion = 0) in Eq. (2.10).",
            "local_status": "POSTULATE_EFT",
            "claim_class": "INHERITED_CONSEQUENCE",
            "depends_on": [],
            "retired_by": ["EXTERNAL_CALIBRATION"],
            "action_fields_used": ["Psi_D", "e_A_mu", "A_mu"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "perturbative_O_alpha",
                "scale_window": "E << M_Pl",
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thms. 10.3 & 10.13 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_27_dirac_spinor_and_gyromagnetic.py", "tests/test_39_foldy_lamb_liv_and_spin_gravity_closures.py"], "lean_ref": None},
        },
        {
            "id": "L6.2.1_DIRAC_HOPF_REWRITE",
            "wbs_path": ["L6_Quantum_QED", "Rewritings", "Bipartite_Hopf_Takabayasi"],
            "title": "Invertible Hopf-Takabayasi rewriting of Dirac action & 1/8 Fisher Schur reduction",
            "statement": "Rewriting the 4-component Dirac Lagrangian in Hopf variables (rho_+-, N_+-) gives Eq. (10.23), whose Schur complement reproduces the 1/8 Fisher potential.",
            "local_status": "REWRITING_IDENTITY",
            "claim_class": "REWRITING_EQUIVALENCE",
            "equivalent_to": "L6.1.1_DIRAC_IN_ACTION",
            "invertibility_domain": "rho_+ > 0 and rho_- > 0",
            "depends_on": ["L6.1.1_DIRAC_IN_ACTION"],
            "action_fields_used": ["Psi_D", "A_mu"],
            "narrative_role": "eft_bridge",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thm. 10.11 (Reframed)",
            "verification": {"pytest_refs": ["tests/test_38_bipartite_dirac_and_frontier_closures.py"], "lean_ref": None},
        },
        {
            "id": "L6.1.2_CORE_REGULAR_DARWIN",
            "wbs_path": ["L6_Quantum_QED", "Core_Softening", "Nonsingular_Darwin_And_Z137"],
            "title": "Core-regularized hadronic Coulomb potential, finite Darwin peak, and Z > 137 regularity",
            "statement": "Inverting -nabla^2 V_sol / (4 pi) = B_0(r) softens point-Coulomb singularities into finite V_sol(0) = 4/(pi l_d) and finite Darwin core.",
            "local_status": "PASS_ANALYTIC_AND_NUMERIC",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L3.2.0_EFT", "L6.1.1_DIRAC_IN_ACTION"],
            "action_fields_used": ["A_mu", "Psi_D"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "perturbative_O_alpha",
                "scale_window": "l_d << a_0",
            },
            "numeric_rigor": {
                "continuum_claim": False,
                "convergence_order_verified": False,
                "mesh_or_tol": "SymPy exact + 75x75 Sturmian eigh & quad epsabs=1e-11",
                "referee_objections_logged": [],
            },
            "narrative_role": "core_theorem",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Prop. 10.5 & Thm. 10.6(1)",
            "verification": {"pytest_refs": ["tests/test_31_nucleon_observables_and_dirac_hydrogen.py", "tests/test_39_foldy_lamb_liv_and_spin_gravity_closures.py"], "lean_ref": None},
        },
        {
            "id": "L6.4.0_EFT_COV_RENORM",
            "wbs_path": ["L6_Quantum_QED", "Renormalization", "Covariant_Continuum_Renorm"],
            "title": "4D Lorentz-covariant continuum UV renormalization scheme (d_K -> 0 EFT limit)",
            "statement": "Adopt standard covariant continuum renormalization for 1-loop QED in the d_K -> 0 EFT regime, preventing O(alpha/pi) CPS speed shifts.",
            "local_status": "POSTULATE_EFT",
            "claim_class": "INHERITED_CONSEQUENCE",
            "depends_on": [],
            "retired_by": ["L4.4.9_OPEN_BOOST_CPS"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "perturbative_O_alpha",
                "scale_window": "E << M_Pl",
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Sec. 12.1 (EFT Disclosure)",
            "verification": {"pytest_refs": ["tests/test_39_foldy_lamb_liv_and_spin_gravity_closures.py"], "lean_ref": None},
        },
        {
            "id": "IMP.QED.1LOOP",
            "wbs_path": ["L6_Quantum_QED", "Imports", "Perturbative_1Loop_QED"],
            "title": "Imported 1-loop QED kernels (Schwinger a_l^(1), Uehling Pi_R, 1057.69 MHz Lamb shift)",
            "statement": "Minimal U(1)_em coupling of quantized 4D Dirac electron Psi_D yields a_l^(1) = alpha/(2 pi) and 1057.685 MHz 2S-2P Lamb shift.",
            "local_status": "IMPORTED_THEOREM",
            "claim_class": "INHERITED_CONSEQUENCE",
            "depends_on": [
                "L6.1.1_DIRAC_IN_ACTION",
                "L6.4.0_EFT_COV_RENORM",
                "IMP.DEC.MAXWELL",
            ],
            "action_fields_used": ["e_A_mu", "A_mu", "Psi_D"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "perturbative_O_alpha",
                "scale_window": "E << M_Pl",
                "slot_requirements": [
                    {"node": "L6.4.0_EFT_COV_RENORM", "slot": "4D_loop_regulator"}
                ],
            },
            "interface_contract": {
                "source_citation": "Schwinger (1948) [20]; Bethe (1947), Baranger-Bethe-Feynman (1953) [28]",
                "imported_equation": "F_2(0) = alpha/(2 pi); Delta_nu_Lamb = 1057.685 MHz",
                "required_hypotheses": [
                    {
                        "h_id": "H1_DIRAC_FIELD",
                        "description": "Dynamical spin-1/2 Dirac field Psi_D exists in the Master Action for Uehling loops.",
                        "satisfied_by": "L6.1.1_DIRAC_IN_ACTION",
                    },
                    {
                        "h_id": "H2_COV_UV_REG",
                        "description": "4D covariant UV renormalization prevents O(alpha/pi) CPS speed shifts.",
                        "satisfied_by": "L6.4.0_EFT_COV_RENORM",
                    },
                    {
                        "h_id": "H3_MAXWELL_GAUGE",
                        "description": "Flat-band-free U(1)_em Maxwell photon limit from T_Vor.",
                        "satisfied_by": "IMP.DEC.MAXWELL",
                    },
                ],
                "non_contamination_checks": ["L6.4.2_CORE_BOUND_CHECK"],
                "prose_permission_block": (
                    "By Schwinger [20] and Baranger-Bethe-Feynman [28], any covariant U(1)_em "
                    "gauge theory with a minimally coupled spin-1/2 Dirac electron obeys "
                    "a_l^(1) = alpha/(2 pi) and Delta_nu_Lamb = 1057.685 MHz. In VPFT's repaired "
                    "EFT action, H1 and H2 are adopted as explicit EFT inputs while H3 is proved "
                    "bottom-up on T_Vor. We import 1-loop QED as a baseline and verify finite-core "
                    "non-contamination in L6.4.2."
                ),
            },
            "narrative_role": "eft_bridge",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thms. 10.4 & 10.6 (Reframed)",
            "verification": {"pytest_refs": ["tests/test_36_loop_tidal_and_sublattice_milestones.py", "tests/test_39_foldy_lamb_liv_and_spin_gravity_closures.py"], "lean_ref": None},
        },
        {
            "id": "L6.4.2_CORE_BOUND_CHECK",
            "wbs_path": ["L6_Quantum_QED", "Non_Contamination", "Core_Regularization_Bounds"],
            "title": "Soliton-core non-contamination of 1-loop g-2 and Hydrogen Lamb shift",
            "statement": "Core-regularized shifts stay <= 2e-18 (a_e) and <= 2.3e-4 Hz (2S Lamb), preserving NIST precision.",
            "local_status": "PASS_ANALYTIC_AND_NUMERIC",
            "claim_class": "NON_CONTAMINATION_CHECK",
            "depends_on": ["IMP.QED.1LOOP", "L6.1.2_CORE_REGULAR_DARWIN"],
            "action_fields_used": ["A_mu", "Psi_D"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "perturbative_O_alpha",
                "scale_window": "l_d << lambda_C",
                "slot_requirements": [
                    {"node": "L6.4.0_EFT_COV_RENORM", "slot": "4D_loop_regulator"}
                ],
            },
            "numeric_rigor": {
                "continuum_claim": False,
                "convergence_order_verified": False,
                "mesh_or_tol": "SymPy + quad epsabs=1e-12 & Sturmian eigh",
                "referee_objections_logged": [],
            },
            "narrative_role": "core_theorem",
            "target_papers": ["PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Thms. 10.4(2) & 10.6(1)",
            "verification": {"pytest_refs": ["tests/test_39_foldy_lamb_liv_and_spin_gravity_closures.py"], "lean_ref": None},
        },
        {
            "id": "L7.3.1",
            "wbs_path": ["L7_StrongField", "Soliton_Stars", "SEC_Monotonic_BVP"],
            "title": "SEC-compliant mu_V = 0 gravitating soliton BVP (0 < N(0) < 1, Lambda_tidal > 0)",
            "statement": "Coupling E_2 + E_4 + E_6 (mu_V = 0) to TEGR enforces rho + 3p > 0, giving strictly monotonic clock slowdown N(0) = 0.8703 < 1 and positive tidal Love bound.",
            "local_status": "PASS_NUMERIC",
            "claim_class": "NATIVE_DERIVATION",
            "novelty_delta": "Establishes strictly monotonic SEC-compliant gravitating generalized BPS-Skyrme soliton stars in TEGR and strictly positive tidal Love bounds.",
            "depends_on": ["L3.2.0_EFT", "L4.3.2"],
            "extended_by": ["L7.3.9_OPEN_LOVE_3D"],
            "action_fields_used": ["e_A_mu", "N_S3"],
            "validity_regime": {
                "spacetime_dim": "4D_Lorentzian",
                "cutoff_mode": "dK_to_0_covariant_EFT",
                "field_strength": "strong_field_eps_le_0.08",
                "scale_window": "M <= M_max",
            },
            "numeric_rigor": {
                "continuum_claim": True,
                "convergence_order_verified": True,
                "mesh_or_tol": "Log-radial collocation tol=1e-10, 3-grid refinement",
                "referee_objections_logged": [
                    "Upgrade static ADM Hessian to time-dependent radial pulsation omega_0^2 > 0 (tracked in L7.3.9_OPEN_LOVE_3D)."
                ],
            },
            "narrative_role": "core_theorem",
            "target_papers": ["Paper3", "PaperI_EFT", "Paper4"],
            "manuscript_ref": "Paper I Sec. 11.3 (Repaired)",
            "verification": {"pytest_refs": ["tests/test_42_sakharov_hopf_vorticity_and_proof_audit.py"], "lean_ref": None},
        },
        {
            "id": "L7.3.9_OPEN_LOVE_3D",
            "wbs_path": ["L7_StrongField", "Soliton_Stars", "Relativistic_L2_Love_And_3D_Stability"],
            "title": "Full 3D dynamical stability and 6-state relativistic l=2 tidal Love solver up to M_max",
            "statement": "Solve linearized even-parity l=2 Regge-Wheeler-Zerilli / Einstein-Skyrme ODE and pulsation eigenvalues omega_0^2 > 0.",
            "local_status": "INCOMPLETE",
            "claim_class": "NATIVE_DERIVATION",
            "depends_on": ["L7.3.1"],
            "narrative_role": "open_frontier",
            "target_papers": ["Paper3", "Paper4"],
            "manuscript_ref": "Paper III Sec. 4 Priority 4",
            "verification": {"pytest_refs": [], "lean_ref": None},
            "acceptance_criteria": "Converged relativistic Lambda_tidal(eps_G) curve to M_max with Komar-ADM residuals < 1e-9.",
        },
    ],
}


# =============================================================================
# 5. STANDALONE SELF-TESTS (14/14, NO PYTEST DEPENDENCY)
# =============================================================================

def _make_starter_dag() -> ProofDAG:
    return ProofDAG(copy.deepcopy(STARTER_REGISTRY))


def _selftest_01_stdlib_yaml_roundtrip() -> None:
    dumped = _stdlib_dump_yaml(STARTER_REGISTRY)
    loaded = _stdlib_load_yaml(dumped)
    assert loaded == STARTER_REGISTRY


def _selftest_02_starter_passes_all_gates() -> None:
    dag = _make_starter_dag()
    assert dag.audit_all_gates() == []
    for scope in ("Paper1", "Paper3", "PaperI_EFT", "Paper4"):
        assert (
            dag.audit_all_gates(
                paper_scope=scope,
                check_scope_closure=(scope in STANDALONE_CLOSURE_PAPERS),
            )
            == []
        )


def _selftest_03_status_propagation() -> None:
    res = _make_starter_dag().evaluate_all()
    assert res["L0.2.1"].effective_status == "CERTIFIED_BU"
    assert res["IMP.DEC.MAXWELL"].effective_status == "IMPORT_VALID_BU"
    assert res["IMP.GR.LOVELOCK_WEITZENBOCK"].effective_status == "IMPORT_VALID_EFT"
    assert res["IMP.QED.1LOOP"].effective_status == "IMPORT_VALID_EFT"
    assert res["L7.3.1"].effective_status == "CONDITIONAL_EFT"
    assert res["L4.4.9_OPEN_BOOST_CPS"].effective_status == "OPEN_READY"
    assert res["L3.2.9_OPEN_NS_SKYRME"].effective_status == "OPEN_BLOCKED"


def _selftest_04_critical_path_leverage() -> None:
    ranked = _make_starter_dag().critical_path_leverage()
    assert len(ranked) > 0
    assert ranked[0][0] == "L4.4.9_OPEN_BOOST_CPS"
    assert ranked[0][1] >= 8


def _selftest_05_exporters_and_freeze_hash() -> None:
    dag = _make_starter_dag()
    assert "flowchart TD" in dag.export_mermaid(paper_scope="Paper1")
    assert "digraph VPFT_Proof_DAG" in dag.export_dot(paper_scope="Paper1")
    assert "Table A" in dag.export_split_scorecard_markdown(paper_scope="PaperI_EFT")
    assert "PASS (0 forward references)" in dag.export_narrative_markdown(paper_scope="PaperI_EFT")
    m1 = dag.export_freeze_manifest("Paper1")
    m2 = dag.export_freeze_manifest("Paper1")
    assert m1["gates_passed"] is True and m1["sha256"] == m2["sha256"]


def _selftest_06_impacted_pytest_targets() -> None:
    dag = _make_starter_dag()
    targets = dag.impacted_pytest_targets(["L0.4.1"])
    assert "tests/test_40_static_plenum_weyl_and_reformation.py" in targets
    assert "tests/test_07_coframe_spin2_gate.py" in targets
    assert "tests/test_44_proof_dag_audit.py" in targets
    assert "tests/test_02_spinar_kelvin_foam.py" not in targets
    assert "tests/test_14_lattice_selection.py" not in targets
    retired_targets = dag.impacted_pytest_targets(["L0.4.9_OPEN"])
    assert "tests/test_35_unified_cross_sector_closures.py" in retired_targets


def _selftest_07_gate0a_cycle() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    next(n for n in reg["nodes"] if n["id"] == "L0.2.1")["depends_on"].append("L4.1.1")
    next(n for n in reg["nodes"] if n["id"] == "L1.1.1")["depends_on"].append("L0.2.1")
    errs = ProofDAG(reg).audit_all_gates()
    assert any("[GATE0A]" in e and "Logical cycle" in e for e in errs)


def _selftest_08_gate0d_and_gate1_semantic() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    eft_node = next(n for n in reg["nodes"] if n["id"] == "L0.4.0_EFT")
    eft_node["retired_by"] = ["L0.2.1"]
    eft_node["claim_class"] = "NATIVE_DERIVATION"
    hybrid = next(n for n in reg["nodes"] if n["id"] == "L0.2.1")
    hybrid["local_status"] = "PASS_ANALYTIC_AND_NUMERIC"
    errs = ProofDAG(reg).audit_all_gates()
    assert any("[GATE0D]" in e for e in errs)
    assert any("[GATE1]" in e for e in errs)
    assert any("[GATE7]" in e and "PASS_ANALYTIC_AND_NUMERIC" in e for e in errs)


def _selftest_09_gate2_and_gate4_missing_psi_d() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    del reg["master_action_inventory"]["PaperI_EFT"]["fields"]["Psi_D"]
    dag = ProofDAG(reg)
    assert dag.evaluate_all()["IMP.QED.1LOOP"].effective_status == "IMPORT_BREACHED"
    errs = dag.audit_all_gates(paper_scope="PaperI_EFT")
    assert any("[GATE4]" in e and "Psi_D" in e for e in errs)


def _selftest_10_gate2_gp_flat_band_breach() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    h3 = next(n for n in reg["nodes"] if n["id"] == "L5.2.3_TVOR_CHI_ZERO")
    h3["local_status"] = "INCOMPLETE"
    h3["acceptance_criteria"] = "Eliminate 12 spurious flat bands on G_P."
    errs = ProofDAG(reg).audit_all_gates(paper_scope="Paper1")
    assert any("[GATE2]" in e and "IMPORT_BREACHED" in e for e in errs)


def _selftest_11_gate3_credit_laundering() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    lamb = next(n for n in reg["nodes"] if n["id"] == "L6.4.2_CORE_BOUND_CHECK")
    lamb["claim_class"] = "NATIVE_DERIVATION"
    lamb.pop("novelty_delta", None)
    errs = ProofDAG(reg).audit_all_gates(paper_scope="PaperI_EFT")
    assert any("[GATE3]" in e and "L6.4.2_CORE_BOUND_CHECK" in e for e in errs)


def _selftest_12_gate3_rewriting_disguise() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    rew = next(n for n in reg["nodes"] if n["id"] == "L6.2.1_DIRAC_HOPF_REWRITE")
    rew["claim_class"] = "NATIVE_DERIVATION"
    errs = ProofDAG(reg).audit_all_gates(paper_scope="PaperI_EFT")
    assert any("[GATE3]" in e and "REWRITING_EQUIVALENCE" in e for e in errs)


def _selftest_13_gate4_and_gate5_retired_field_and_symbol_drift() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    sol = next(n for n in reg["nodes"] if n["id"] == "L3.2.2_NO_FIFTH_FORCE")
    sol["action_fields_used"].append("sigma_dilaton")
    qnode = next(n for n in reg["nodes"] if n["id"] == "L5.1.1")
    qnode["statement"] += " Computed via eta_em_linear_horn_tilt."
    errs = ProofDAG(reg).audit_all_gates(paper_scope="PaperI_EFT")
    assert any("[GATE4]" in e and "sigma_dilaton" in e for e in errs)
    assert any("[GATE5]" in e and "eta_em_linear_horn_tilt" in e for e in errs)


def _selftest_14_gate6_cutoff_and_dimension_locks() -> None:
    reg = copy.deepcopy(STARTER_REGISTRY)
    reg["nodes"].append(
        {
            "id": "L9.9.9_BAD_DOUBLE_CUTOFF",
            "wbs_path": ["L9_Test", "Bad_Cutoff"],
            "title": "Illegal mix of d_K -> 0 and finite d_K cutoff",
            "statement": "Synthetic cutoff double-counting check.",
            "local_status": "PASS_ANALYTIC",
            "claim_class": "NON_CONTAMINATION_CHECK",
            "depends_on": ["L6.4.0_EFT_COV_RENORM", "L4.4.0_EFT"],
            "target_papers": ["Paper4"],
            "manuscript_ref": "Synthetic Test",
            "verification": {"pytest_refs": ["synthetic"], "lean_ref": None},
        }
    )
    errs = ProofDAG(reg).audit_all_gates(paper_scope="Paper4")
    assert any("[GATE6]" in e and "CUTOFF DOUBLE-COUNTING" in e for e in errs)


def _run_all_self_tests() -> Tuple[int, int]:
    """Execute embedded _selftest_* checks without importing pytest."""
    tests = sorted(
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("_selftest_") and callable(obj)
    )
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except AssertionError as exc:
            print(f"  [FAIL] {name}: {exc}")
        except Exception as exc:
            print(f"  [ERR ] {name}: {type(exc).__name__}: {exc}")
    return passed, len(tests)


# =============================================================================
# 6. CLI ENTRYPOINT
# =============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="VPFT Proof Dependency DAG Engine & Workspace Audit Runner (Schema v1.1)"
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Path to .json or .yaml registry (defaults to workspace proof_graph/vpft_dag.yaml if present, else starter).",
    )
    parser.add_argument("--starter", action="store_true", help="Force use of embedded STARTER_REGISTRY.")
    parser.add_argument("--mermaid", metavar="PAPER", nargs="?", const="ALL")
    parser.add_argument("--dot", metavar="PAPER", nargs="?", const="ALL")
    parser.add_argument("--only-bu", action="store_true", help="Filter Mermaid/DOT to CERTIFIED_BU + IMPORT_VALID_BU + NOGO_MILESTONE.")
    parser.add_argument("--sector", metavar="WBS_SECTOR", default=None, help="Filter Mermaid/DOT to one WBS root sector.")
    parser.add_argument("--no-retired-by", action="store_true", help="Omit retired_by dashed edges from Mermaid/DOT.")
    parser.add_argument("--slice-certified-bu", metavar="PAPER", nargs="?", const="ALL")
    parser.add_argument("--scorecard", metavar="PAPER", nargs="?", const="PaperI_EFT")
    parser.add_argument("--narrative", metavar="PAPER", nargs="?", const="PaperI_EFT")
    parser.add_argument("--narrative-md", metavar="PAPER", nargs="?", const="PaperI_EFT")
    parser.add_argument("--latex", metavar="PAPER", nargs="?", const="PaperI_EFT")
    parser.add_argument("--dashboard", metavar="PAPER", nargs="?", const="ALL")
    parser.add_argument(
        "--roadmap",
        action="store_true",
        help="Export the auto-generated Complete-Theory Roadmap Markdown from the live Proof DAG.",
    )
    parser.add_argument("--manifest", metavar="PAPER", nargs="?", const="Paper1")
    parser.add_argument(
        "--staged",
        metavar="PAPER",
        nargs="?",
        const="ALL",
        help="List DAG-certified nodes not yet bound to a finalized publication slice.",
    )
    parser.add_argument(
        "--radar",
        metavar="LIMIT",
        nargs="?",
        const=12,
        type=int,
        help="Recommend frontier CERTIFIED_BU nodes and unbridged cross-sector Radar pairs.",
    )
    parser.add_argument(
        "--tests-for",
        nargs="+",
        metavar="NODE_ID",
        help="Print the targeted pytest command for NODE_ID(s), descendants, and retired EFT cones.",
    )
    parser.add_argument(
        "--audit-json",
        metavar="PAPER",
        nargs="?",
        const="ALL",
        help="Run all pure-theory DAG gates + code/Lean/ledger coupling and output JSON.",
    )
    parser.add_argument(
        "--audit-paper",
        metavar="SLICE",
        nargs="?",
        const="ALL",
        help="On-demand Layer-2 publication slice & LaTeX theorem-label audit (SLICE name or ALL).",
    )
    parser.add_argument("--audit-workspace", action="store_true", help="Run all pure-theory gates + AST pytest + Lean + discovery-ledger coupling.")
    parser.add_argument("--dump-starter-json", type=Path, default=None)
    parser.add_argument("--dump-starter-yaml", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dump_starter_json:
        args.dump_starter_json.write_text(
            json.dumps(STARTER_REGISTRY, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Wrote starter registry JSON -> {args.dump_starter_json}")
        return 0

    if args.dump_starter_yaml:
        args.dump_starter_yaml.write_text(
            safe_dump_yaml(STARTER_REGISTRY), encoding="utf-8"
        )
        print(f"Wrote starter registry YAML -> {args.dump_starter_yaml}")
        return 0

    if args.starter:
        dag = ProofDAG(copy.deepcopy(STARTER_REGISTRY))
    elif args.registry is not None:
        dag = ProofDAG.from_file(args.registry)
    else:
        default_yaml = Path(__file__).resolve().parents[2] / "proof_graph" / "vpft_dag.yaml"
        if default_yaml.exists():
            dag = ProofDAG.from_file(default_yaml)
        else:
            dag = ProofDAG(copy.deepcopy(STARTER_REGISTRY))

    def _norm(scope: Optional[str]) -> Optional[str]:
        return None if scope in {None, "ALL"} else scope

    if args.mermaid is not None:
        print(
            dag.export_mermaid(
                paper_scope=_norm(args.mermaid),
                include_retired_by=not args.no_retired_by,
                only_bu=args.only_bu,
                sector=args.sector,
            )
        )
        return 0
    if args.dot is not None:
        print(
            dag.export_dot(
                paper_scope=_norm(args.dot),
                include_retired_by=not args.no_retired_by,
                only_bu=args.only_bu,
                sector=args.sector,
            )
        )
        return 0
    if args.slice_certified_bu is not None:
        print(json.dumps(dag.slice_certified_bu_subgraph(_norm(args.slice_certified_bu)), indent=2))
        return 0
    if args.scorecard is not None:
        print(dag.export_split_scorecard_markdown(paper_scope=_norm(args.scorecard)))
        return 0
    if args.narrative is not None:
        print(json.dumps(dag.export_narrative_planks(paper_scope=args.narrative), indent=2))
        return 0
    if args.narrative_md is not None:
        print(dag.export_narrative_markdown(paper_scope=args.narrative_md))
        return 0
    if args.latex is not None:
        print(dag.export_latex_paper3_table(paper_scope=_norm(args.latex)))
        return 0
    if args.dashboard is not None:
        print(dag.export_wbs_dashboard(paper_scope=_norm(args.dashboard)))
        return 0
    if args.roadmap:
        print(dag.export_theory_roadmap_markdown())
        return 0
    if args.manifest is not None:
        print(json.dumps(dag.export_freeze_manifest(paper_scope=args.manifest), indent=2))
        return 0
    if args.staged is not None:
        scope = _norm(args.staged)
        staged_nodes = dag.list_staged_nodes(paper_scope=scope)
        print(
            json.dumps(
                {
                    "paper_scope": scope or "ALL",
                    "staged_count": len(staged_nodes),
                    "nodes": staged_nodes,
                },
                indent=2,
            )
        )
        return 0
    if args.radar is not None:
        print(json.dumps(dag.recommend_radar_pairs(limit=args.radar), indent=2))
        return 0
    if args.tests_for:
        try:
            targets = dag.impacted_pytest_targets(args.tests_for)
        except ProofDAGError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print("pytest " + " ".join(targets) + " -x -q --tb=short")
        return 0
    if args.audit_paper is not None:
        target_slice = args.audit_paper
        if target_slice == "ALL":
            slice_names = [
                name
                for name, cfg in dag.publication_slices.items()
                if isinstance(cfg, dict) and not cfg.get("planned")
            ]
        else:
            slice_names = [target_slice]
        per_slice: Dict[str, Any] = {}
        total_errors = 0
        for sname in slice_names:
            serrs = dag.audit_publication_slice(sname)
            total_errors += len(serrs)
            per_slice[sname] = {
                "node_count": len(dag._scope_nodes(sname)) if sname in dag.publication_slices else 0,
                "gates_passed": len(serrs) == 0,
                "error_count": len(serrs),
                "errors": serrs,
            }
        payload = {
            "schema_version": str(dag.registry.get("schema_version") or SCHEMA_VERSION),
            "audited_slices": slice_names,
            "gates_passed": total_errors == 0,
            "error_count": total_errors,
            "slices": per_slice,
        }
        print(json.dumps(payload, indent=2))
        return 0 if total_errors == 0 else 1
    if args.audit_json is not None:
        scope = _norm(args.audit_json)
        slice_cfg = (dag.publication_slices.get(scope) or {}) if scope else {}
        is_standalone = bool(
            scope
            and (
                scope in STANDALONE_CLOSURE_PAPERS
                or slice_cfg.get("standalone_closure")
            )
        )
        check_closure = bool(is_standalone or slice_cfg.get("ancestor_closed"))
        gate_errs = dag.audit_all_gates(
            paper_scope=scope,
            check_scope_closure=check_closure,
        )
        if (not args.starter and args.registry is None and scope is None and dag.source_path is not None) or args.audit_workspace:
            gate_errs.extend(dag.audit_workspace_coupling())
        payload = {
            "schema_version": str(dag.registry.get("schema_version") or SCHEMA_VERSION),
            "paper_scope": scope or "ALL",
            "node_count": len(dag._scope_nodes(scope)),
            "gates_passed": len(gate_errs) == 0,
            "error_count": len(gate_errs),
            "errors": gate_errs,
        }
        print(json.dumps(payload, indent=2))
        return 0 if not gate_errs else 1

    # Default / --audit-workspace mode
    print("=" * 74)
    print(f"VPFT Proof Dependency DAG Engine (Schema {SCHEMA_VERSION}) — Self-Test & Audit Runner")
    print("=" * 74)
    passed, total = _run_all_self_tests()
    print(f"\nSelf-Test Result: {passed}/{total} passed.")
    if passed != total:
        return 1

    gate_errs = dag.audit_all_gates()
    ws_errs = (
        dag.audit_workspace_coupling()
        if (args.audit_workspace or (not args.starter and args.registry is None and dag.source_path is not None))
        else []
    )
    all_errs = gate_errs + ws_errs
    if all_errs:
        for err in all_errs:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"Workspace Audit Passed ({len(dag.nodes)} nodes, 0 gate/coupling errors)\n")
    print(dag.export_wbs_dashboard())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
