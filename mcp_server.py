"""Native Model Context Protocol (MCP) server for Prahari AI."""

from __future__ import annotations

import ast
import asyncio
import gc
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Iterator

import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field

from ast_graph import build_call_graph, get_blast_radius, get_blast_radius_details, get_top_critical_nodes
from nim_agent import generate_surgical_pytest
from risk_engine import (
    BRANCH_NODE_TYPES,
    build_feature_dataset,
    compute_recent_file_churn,
    train_and_score,
)

REMOTE_URL_PREFIXES = ("http://", "https://")
BLOCKED_URL_PREFIXES = ("ssh://", "git@", "file://", "ext::")
DIFF_FILE_HEADER_RE = re.compile(r"^\+\+\+\s+(?:b/)?(.+\.py)$", re.MULTILINE)
DEFAULT_MCP_NIM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


def log_peak_memory(label: str) -> None:
    """Log peak RSS memory in MB on Linux/Render using stdlib resource."""
    if os.name == "posix":
        import resource  # noqa: PLC0415 - POSIX only

        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    else:
        peak_mb = 0.0
    print(f"[MEM] {label}: peak={peak_mb:.1f} MB", flush=True)

mcp = FastMCP(
    "Prahari AI",
    instructions=(
        "Prahari AI is a deterministic-first Python PR blast-radius and regression-risk "
        "analyzer. Call analyze_pr_regression_risk first to map AST call-graph callers and "
        "compute LightGBM + SHAP risk scores; only call generate_regression_pytests when "
        "regression risk is >= 70%."
    ),
    streamable_http_path="/mcp",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@contextmanager
def _resolve_repo_path(repo_url: str) -> Iterator[Path]:
    """Resolve a local path or shallow-clone a remote Git URL into a temporary directory."""
    raw = (repo_url or ".").strip()
    if raw.startswith(BLOCKED_URL_PREFIXES):
        raise ValueError(f"Unsupported repository URL scheme: {raw}")
    if raw.startswith("-"):
        raise ValueError("Invalid repository path or URL.")
    if raw.startswith(REMOTE_URL_PREFIXES):
        with tempfile.TemporaryDirectory(prefix="prahari_mcp_repo_") as tmp_dir:
            clone_target = Path(tmp_dir) / "repo"
            proc = subprocess.run(
                ["git", "clone", "--depth", "10", "--", raw, str(clone_target)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if proc.returncode != 0:
                raise ValueError(
                    f"Failed to clone repository '{raw}': {proc.stderr.strip() or proc.stdout.strip()}"
                )
            yield clone_target
        return

    local_path = Path(raw).resolve()
    if not local_path.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {local_path}")
    yield local_path


def _parse_diff_stats(diff_text: str | None) -> tuple[int, int, list[str]]:
    """Extract added lines, deleted lines, and changed .py file paths from a unified diff."""
    if not diff_text:
        return 0, 0, []

    added = 0
    deleted = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            deleted += 1

    files = [
        match.group(1).strip().replace("\\", "/")
        for match in DIFF_FILE_HEADER_RE.finditer(diff_text)
    ]
    return added, deleted, sorted(set(files))


def _analyze_pr_regression_risk_sync(
    repo_url: str = ".",
    changed_files: list[str] | None = None,
    diff_text: str | None = None,
    target_function: str | None = None,
) -> dict[str, Any]:
    """Synchronous implementation of PR regression risk analysis."""
    t_start = time.perf_counter()

    with _resolve_repo_path(repo_url) as repo_dir:
        t_ast = time.perf_counter()
        graph, files_scanned = build_call_graph(repo_dir, max_files=300)
        top_critical = get_top_critical_nodes(graph, top_n=10)

        added_lines, deleted_lines, diff_files = _parse_diff_stats(diff_text)
        explicit_files = [
            f.strip().replace("\\", "/")
            for f in (changed_files or [])
            if f.strip().endswith(".py")
        ]
        effective_changed_files = sorted(set(explicit_files or diff_files))

        selected_target: str | None = None
        impacted_set: set[str] = set()

        if target_function:
            target = target_function.strip()
            if target not in graph:
                raise ValueError(f"Target function '{target}' not found in repository call graph.")
            selected_target = target
            impacted_set = get_blast_radius(graph, target)
        elif effective_changed_files:
            changed_set = set(effective_changed_files)
            changed_nodes = [
                node_id for node_id in graph.nodes if node_id.split("::", 1)[0] in changed_set
            ]
            for node_id in changed_nodes:
                impacted_set.update(get_blast_radius(graph, node_id))
            selected_target = (
                changed_nodes[0] if changed_nodes else (top_critical[0][0] if top_critical else None)
            )
        elif top_critical:
            selected_target = top_critical[0][0]
            impacted_set = get_blast_radius(graph, selected_target)

        impacted_functions = sorted(impacted_set)
        ast_ms = round((time.perf_counter() - t_ast) * 1000.0, 2)

        t_ml = time.perf_counter()
        df, real_commits = build_feature_dataset(repo_dir, precomputed_graph=graph)
        real_rows = df[~df["is_synthetic"]] if "is_synthetic" in df else df
        sample_row = (real_rows.iloc[[-1]] if not real_rows.empty else df.iloc[[0]]).copy()

        sample_row.iloc[0, sample_row.columns.get_loc("ast_blast_radius")] = len(impacted_functions)
        if effective_changed_files:
            branch_count = 0
            func_count = 0
            for rel_file in effective_changed_files:
                fp = repo_dir / rel_file
                if fp.is_file():
                    try:
                        tree = ast.parse(fp.read_text(encoding="utf-8"))
                        branch_count += sum(
                            1 for node in ast.walk(tree) if isinstance(node, BRANCH_NODE_TYPES)
                        )
                    except (OSError, UnicodeDecodeError, SyntaxError):
                        pass
                func_count += sum(1 for n in graph.nodes if n.split("::", 1)[0] == rel_file)

            sample_row.iloc[0, sample_row.columns.get_loc("files_touched")] = len(effective_changed_files)
            sample_row.iloc[0, sample_row.columns.get_loc("function_count")] = max(func_count, 1)
            sample_row.iloc[0, sample_row.columns.get_loc("cyclomatic_branches")] = branch_count

        if added_lines or deleted_lines:
            sample_row.iloc[0, sample_row.columns.get_loc("lines_added")] = max(added_lines, 1)
            sample_row.iloc[0, sample_row.columns.get_loc("lines_deleted")] = deleted_lines

        ml_results = train_and_score(df, sample_row=sample_row)
        risk_score = round(float(ml_results["risk_score"]), 1)
        shap_reasons: list[str] = ml_results["reasons"]
        ml_ms = round((time.perf_counter() - t_ml) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    risk_level = "high" if risk_score >= 70.0 else ("moderate" if risk_score >= 40.0 else "low")
    roc_auc = ml_results["roc_auc"]
    log_peak_memory("mcp_analyze_pre_gc")
    gc.collect()
    log_peak_memory("mcp_analyze_post_gc")

    return {
        "repo": repo_url,
        "files_scanned": files_scanned,
        "real_commits": real_commits,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "should_generate_tests": risk_score >= 70.0,
        "validation_accuracy": round(float(ml_results["accuracy"]), 4),
        "validation_roc_auc": None if np.isnan(roc_auc) else round(float(roc_auc), 4),
        "shap_reasons": shap_reasons,
        "selected_target": selected_target,
        "impacted_functions": impacted_functions,
        "blast_radius_count": len(impacted_functions),
        "total_functions": graph.number_of_nodes(),
        "total_call_edges": graph.number_of_edges(),
        "latencies_ms": {
            "ast_ms": ast_ms,
            "ml_ms": ml_ms,
            "total_ms": total_ms,
        },
    }


@mcp.tool(
    annotations=ToolAnnotations(
        title="Analyze PR Regression Risk",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    )
)
async def analyze_pr_regression_risk(
    repo_url: Annotated[
        str,
        Field(
            description=(
                "Local filesystem path to a Python Git repository (default '.') or a remote "
                "HTTPS/HTTP Git repository URL (e.g. 'https://github.com/owner/repo.git'). "
                "Constraints: only 'http://', 'https://', or local directories are allowed "
                "('ssh://', 'git@', 'file://', 'ext::', and leading '-' flags are rejected). "
                "Remote clones use --depth 10 with a 30s timeout and scan up to 300 .py files."
            )
        ),
    ] = ".",
    changed_files: Annotated[
        list[str] | None,
        Field(
            description=(
                "Optional list of changed Python file paths relative to the repository root "
                "(e.g. ['src/auth.py', 'src/db.py']). Format: forward-slash relative paths ending in '.py'; "
                "default None (auto-extracts from diff_text or auto-selects the #1 critical function)."
            )
        ),
    ] = None,
    diff_text: Annotated[
        str | None,
        Field(
            description=(
                "Optional unified git diff text for the pull request (e.g. '+++ b/app.py\\n+def f():...'). "
                "Used to count added/deleted lines and extract changed '.py' paths when changed_files is None. "
                "Default None."
            )
        ),
    ] = None,
    target_function: Annotated[
        str | None,
        Field(
            description=(
                "Optional function node ID to analyze, formatted strictly as 'relative_file.py::function_name' "
                "(e.g. 'ast_graph.py::_resolve_target'). Default None (auto-selects the highest-blast-radius "
                "function, or aggregates all functions in changed_files)."
            )
        ),
    ] = None,
) -> dict[str, Any]:
    """Analyze Python PR regression risk, AST call-graph blast radius, and SHAP drivers.

    Use this read-only analysis tool FIRST to inspect a repository or PR diff before deciding
    whether to generate tests with `generate_regression_pytests`. Does not call any LLM.

    Returns:
        dict with keys:
        - `repo` (str): Resolved repo_url or path.
        - `files_scanned` (int): Number of .py files parsed (capped at 300; skips venv/.venv/site-packages/.git/__pycache__/node_modules).
        - `real_commits` (int): Real .py commits mined from git history (augmented to 80 rows if < 30).
        - `risk_score` (float): Predicted regression risk percentage in [0.0, 100.0].
        - `risk_level` (str): 'low' (<40), 'moderate' (40-69.9), or 'high' (>=70).
        - `should_generate_tests` (bool): True when risk_score >= 70.0.
        - `validation_accuracy` (float) & `validation_roc_auc` (float | None): Model validation metrics.
        - `shap_reasons` (list[str]): Top 3 human-readable feature attribution drivers.
        - `selected_target` (str | None): Primary analyzed node ID ('file.py::func').
        - `impacted_functions` (list[str]): Sorted transitive upstream caller node IDs.
        - `blast_radius_count` (int), `total_functions` (int), `total_call_edges` (int).
        - `latencies_ms` (dict): {'ast_ms', 'ml_ms', 'total_ms'}.

    Errors & Timeouts:
        - ValueError: Unsupported URL scheme ('ssh://', 'git@', 'file://', 'ext::'), leading '-',
          git clone failure/30s timeout, or `target_function` not found in the AST call graph.
        - FileNotFoundError: Local `repo_url` directory does not exist.
        - subprocess.TimeoutExpired: Git history mining exceeds 30s.
    """
    return await asyncio.to_thread(
        _analyze_pr_regression_risk_sync,
        repo_url,
        changed_files,
        diff_text,
        target_function,
    )


@mcp.tool(
    annotations=ToolAnnotations(
        title="Generate Regression Pytests",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=True,
    )
)
async def generate_regression_pytests(
    risk_score: Annotated[
        float,
        Field(
            description=(
                "Predicted regression risk percentage in [0.0, 100.0] returned by `analyze_pr_regression_risk` "
                "(e.g. 84.5). Required."
            )
        ),
    ],
    diff_snippet: Annotated[
        str,
        Field(
            description=(
                "Unified git diff snippet or concise code summary of the modified Python code to cover with "
                "edge-case tests (e.g. '--- a/db.py\\n+++ b/db.py\\n...'). Required."
            )
        ),
    ],
    impacted_callers: Annotated[
        list[str],
        Field(
            description=(
                "List of impacted upstream caller node IDs formatted as 'file.py::function_name' "
                "(e.g. ['service.py::process_order']) from `analyze_pr_regression_risk`. Required; may be empty []."
            )
        ),
    ],
    shap_reasons: Annotated[
        list[str],
        Field(
            description=(
                "Top feature attribution risk drivers from `analyze_pr_regression_risk` "
                "(e.g. ['+28.5% risk: high AST blast radius']). Required; may be empty []."
            )
        ),
    ],
    threshold: Annotated[
        float,
        Field(
            description=(
                "Minimum risk percentage in [0.0, 100.0] required to invoke NVIDIA NIM (default 70.0). "
                "When `risk_score < threshold`, returns immediately in <1ms with `invoked=False` and 0 LLM tokens spent."
            )
        ),
    ] = 70.0,
    nvidia_api_key: Annotated[
        str | None,
        Field(
            description=(
                "Optional NVIDIA NIM API key (e.g. 'nvapi-...'). Default None (falls back to `NVIDIA_API_KEY` env var, "
                "or deterministic offline fallback if missing/unauthorized)."
            )
        ),
    ] = None,
    model: Annotated[
        str,
        Field(
            description=(
                "NVIDIA NIM model identifier for surgical pytest synthesis "
                "(default 'nvidia/nemotron-3.5-lightning-30b-a3b')."
            )
        ),
    ] = DEFAULT_MCP_NIM_MODEL,
) -> dict[str, Any]:
    """Generate targeted pytest edge-case tests via threshold-gated NVIDIA NIM for high-risk PRs.

    Use this tool ONLY after `analyze_pr_regression_risk` when `risk_score >= threshold` (default 70.0).
    In hosted MCP mode, generated code is syntax-checked via `ast.parse` without executing untrusted code.

    Returns:
        dict with keys:
        - `invoked` (bool): False if `risk_score < threshold` (0 tokens spent); True otherwise.
        - `reason` (str): Gate decision, live NIM status, or fallback/validation explanation.
        - `pytest_code` (str | None): Validated Python pytest source code, or None if skipped/discarded.
        - `model` (str, when invoked): Model identifier used.
        - `fallback` (bool, when invoked): True if offline fallback was used (missing/rejected key or API error).
        - `validated` (bool, when invoked): True if syntax/execution validation passed.
        - `validation_status` (str, when invoked): 'syntax_valid', 'passed', 'assertion_failure', or 'discarded'.
        - `self_healed` (bool, when invoked): True if 1 automatic NIM retry fixed a syntax/collection crash.
        - `raw_response` (str, when invoked): 2-sentence blast-radius warning + generated test block.

    Errors & Timeouts:
        - Never raises on missing/invalid `nvidia_api_key`, HTTP 401/403/410, or 30s NVIDIA NIM API timeout:
          gracefully falls back to deterministic offline pytest synthesis (`fallback=True`).
        - If generated code fails `ast.parse` even after 1 self-heal retry, `pytest_code` is discarded (`None`).
    """
    result = await asyncio.to_thread(
        generate_surgical_pytest,
        risk_score=risk_score,
        diff_snippet=diff_snippet,
        impacted_callers=impacted_callers,
        shap_reasons=shap_reasons,
        threshold=threshold,
        api_key=nvidia_api_key,
        model=model,
    )
    log_peak_memory("mcp_generate_pytests")
    return result


def _get_function_blast_radius_sync(
    repo_url: str = ".",
    target_function: str | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Synchronous pure-AST blast-radius lookup without Git mining or LightGBM."""
    t_start = time.perf_counter()
    clamped_top_n = max(1, min(int(top_n), 25))

    with _resolve_repo_path(repo_url) as repo_dir:
        graph, files_scanned = build_call_graph(repo_dir, max_files=300)
        top_critical = get_top_critical_nodes(graph, top_n=clamped_top_n)

        selected = (target_function or "").strip() or (top_critical[0][0] if top_critical else None)
        if target_function and selected not in graph:
            raise ValueError(f"Target function '{selected}' not found in repository call graph.")

        details = get_blast_radius_details(graph, selected) if selected else {
            "target": None,
            "direct_callers": [],
            "transitive_callers": [],
            "all_callers": [],
            "high_confidence_callers": [],
            "uncertain_callers": [],
            "max_depth": 0,
            "edge_details": [],
        }

    gc.collect()
    return {
        "repo": repo_url,
        "files_scanned": files_scanned,
        "total_functions": graph.number_of_nodes(),
        "total_call_edges": graph.number_of_edges(),
        "selected_target": selected,
        "top_critical_functions": [
            {"function_id": fn, "blast_radius": br} for fn, br in top_critical
        ],
        "direct_callers": details["direct_callers"],
        "transitive_callers": details["transitive_callers"],
        "high_confidence_callers": details["high_confidence_callers"],
        "uncertain_callers": details["uncertain_callers"],
        "max_depth": details["max_depth"],
        "edge_details": details["edge_details"][:30],
        "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
    }


@mcp.tool(
    annotations=ToolAnnotations(
        title="Get Function Blast Radius",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    )
)
async def get_function_blast_radius(
    repo_url: Annotated[
        str,
        Field(
            description=(
                "Local filesystem path to a Python repository (default '.') or a remote HTTPS/HTTP Git URL "
                "(e.g. 'https://github.com/owner/repo.git'). Constraints: 'ssh://', 'git@', 'file://', 'ext::', "
                "and leading '-' flags are rejected; remote clones use --depth 10 with a 30s timeout and scan up to 300 .py files."
            )
        ),
    ] = ".",
    target_function: Annotated[
        str | None,
        Field(
            description=(
                "Optional function node ID formatted strictly as 'relative_file.py::function_name' "
                "(e.g. 'ast_graph.py::_resolve_target'). Default None (auto-selects the #1 highest-impact function)."
            )
        ),
    ] = None,
    top_n: Annotated[
        int,
        Field(
            description="Number of top critical functions to rank by upstream caller count, clamped to [1, 25] (default 5)."
        ),
    ] = 5,
) -> dict[str, Any]:
    """Inspect hop-by-hop AST call-graph callers and edge confidence without running ML scoring.

    Use this lightweight structural tool instead of `analyze_pr_regression_risk` when you only need
    call-graph topology (direct 1-hop vs. transitive callers, edge confidence, or top critical functions)
    without Git churn mining or LightGBM risk scoring.

    Returns:
        dict with keys:
        - `repo` (str), `files_scanned` (int), `total_functions` (int), `total_call_edges` (int).
        - `selected_target` (str | None): Inspected function node ID.
        - `top_critical_functions` (list[dict]): Top-N functions with `function_id` and `blast_radius`.
        - `direct_callers` (list[str]) & `transitive_callers` (list[str]).
        - `high_confidence_callers` (list[str]) & `uncertain_callers` (list[str]).
        - `max_depth` (int), `edge_details` (list[dict], capped at 30), `latency_ms` (float).

    Errors & Timeouts:
        - ValueError: Unsupported URL scheme, leading '-', 30s git clone failure/timeout, or `target_function` not found.
        - FileNotFoundError: Local `repo_url` directory does not exist.
    """
    return await asyncio.to_thread(_get_function_blast_radius_sync, repo_url, target_function, top_n)


def _get_file_churn_metrics_sync(
    repo_url: str = ".",
    file_paths: list[str] | None = None,
    max_commits: int = 30,
) -> dict[str, Any]:
    """Synchronous pure-git recent file churn lookup without AST or LightGBM."""
    t_start = time.perf_counter()
    clamped_commits = max(1, min(int(max_commits), 200))
    clean_paths = [p.strip().replace("\\", "/") for p in (file_paths or []) if p.strip()]

    with _resolve_repo_path(repo_url) as repo_dir:
        churn = compute_recent_file_churn(repo_dir, clean_paths, max_commits=clamped_commits)

    return {
        "repo": repo_url,
        "max_commits": clamped_commits,
        "files_requested": clean_paths,
        "total_commit_touches": churn["total_commit_touches"],
        "total_lines_modified": churn["total_lines_modified"],
        "per_file": churn["per_file"],
        "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
    }


@mcp.tool(
    annotations=ToolAnnotations(
        title="Get File Churn Metrics",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    )
)
async def get_file_churn_metrics(
    file_paths: Annotated[
        list[str],
        Field(
            description=(
                "List of repository-relative file paths using forward slashes (e.g. ['ast_graph.py', 'risk_engine.py']). "
                "Required; non-empty list."
            )
        ),
    ],
    repo_url: Annotated[
        str,
        Field(
            description=(
                "Local filesystem path to a Git repository (default '.') or a remote HTTPS/HTTP Git URL. "
                "Constraints: 'ssh://', 'git@', 'file://', 'ext::', and leading '-' flags are rejected; "
                "remote clones use --depth 10 with a 30s timeout."
            )
        ),
    ] = ".",
    max_commits: Annotated[
        int,
        Field(
            description="Number of recent commits to inspect via `git log`, clamped to [1, 200] (default 30)."
        ),
    ] = 30,
) -> dict[str, Any]:
    """Retrieve recent Git commit frequency and line-modification churn for specific files.

    Use this lightweight Git-history tool to spot high-churn hotspots before running full AST + ML scoring.
    Skips AST parsing and LightGBM completely.

    Returns:
        dict with keys:
        - `repo` (str), `max_commits` (int), `files_requested` (list[str]).
        - `total_commit_touches` (int): Total commits touching the requested files.
        - `total_lines_modified` (int): Total added + deleted lines across those commits.
        - `per_file` (dict[str, dict]): Per-file `{'commits': int, 'lines_modified': int}`.
        - `latency_ms` (float).

    Errors & Timeouts:
        - ValueError: Unsupported URL scheme, leading '-', or 30s git clone failure/timeout.
        - FileNotFoundError: Local `repo_url` directory does not exist.
        - subprocess.TimeoutExpired: `git log` subprocess exceeds 30s.
    """
    return await asyncio.to_thread(_get_file_churn_metrics_sync, repo_url, file_paths, max_commits)


@mcp.resource("prahari://docs/architecture")
def get_architecture_docs() -> str:
    """Return Prahari AI's deterministic-first 3-stage MCP architecture documentation."""
    return (
        "# Prahari AI Architecture\n\n"
        "Prahari AI follows a **Deterministic-First, Surgical LLM Fallback** pipeline:\n\n"
        "1. **Stage 1 — Static AST + NetworkX Call Graph (`ast_graph.py`)**:\n"
        "   Parses Python ASTs (`FunctionDef`, `AsyncFunctionDef`, `Call`) and computes\n"
        "   transitive upstream callers via `nx.ancestors`.\n"
        "2. **Stage 2 — Git Churn + LightGBM & SHAP (`risk_engine.py`)**:\n"
        "   Mines `git log --numstat`, fuses churn with AST blast radius and cyclomatic\n"
        "   branches (`if`, `for`, `while`, `try`, `except`), and scores regression risk (0-100%)\n"
        "   with `shap.TreeExplainer` attributions.\n"
        "3. **Stage 3 — Threshold-Gated NVIDIA NIM (`nim_agent.py`)**:\n"
        "   Skips LLM calls in <1ms when risk < 70%. When risk >= 70%, invokes NVIDIA NIM\n"
        "   to generate a 2-sentence blast-radius root-cause warning and runnable `pytest` tests.\n"
    )


@mcp.prompt()
def pr_risk_review_prompt(repo_url: str = ".", changed_files: str = "") -> str:
    """Generate a structured PR blast-radius and regression-risk review prompt."""
    files_note = f" focusing on changed files: {changed_files}" if changed_files.strip() else ""
    return (
        f"Review the Python repository at `{repo_url}`{files_note}.\n"
        "1. Call `analyze_pr_regression_risk` to compute the AST call-graph blast radius, "
        "impacted upstream callers, LightGBM regression risk score, and top SHAP drivers.\n"
        "2. If `risk_score >= 70.0`, call `generate_regression_pytests` with the impacted "
        "callers and SHAP reasons to produce targeted edge-case pytest coverage.\n"
        "3. Summarize the blast radius, key risk drivers, and any generated tests concisely."
    )


if __name__ == "__main__":
    mcp.run()
