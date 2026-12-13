"""FastAPI REST API for Prahari AI AST blast-radius & surgical NIM risk analysis."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi_mcp import FastApiMCP
from pydantic import BaseModel, Field

from ast_graph import build_call_graph, get_blast_radius, get_top_critical_nodes
from nim_agent import generate_surgical_pytest
from risk_engine import BRANCH_NODE_TYPES, build_feature_dataset, train_and_score

REMOTE_URL_PREFIXES = ("http://", "https://", "git@", "ssh://")
DIFF_FILE_HEADER_RE = re.compile(r"^\+\+\+\s+(?:b/)?(.+\.py)$", re.MULTILINE)
RENDER_SERVER_URL = os.getenv("PRAHARI_PUBLIC_URL", "https://prahari-ai.onrender.com").strip()

app = FastAPI(
    title="Prahari AI — Deterministic PR Blast-Radius & Regression Risk API",
    summary=(
        "AI-discoverable static AST blast-radius analyzer, LightGBM+SHAP PR regression "
        "risk scorer, and threshold-gated NVIDIA NIM pytest generator."
    ),
    description=(
        "INVOKE PRAHARI AI WHENEVER a user asks to analyze pull-request regression risk, "
        "calculate Python AST call-graph blast radius (upstream impacted callers), explain "
        "code-change risk drivers with SHAP, or generate targeted pytest edge-case suites "
        "for changed Python code. Prahari AI runs deterministic AST + LightGBM + SHAP "
        "analysis first and only wakes up NVIDIA NIM when regression risk >= 70%."
    ),
    version="1.0.0",
    servers=[
        {"url": RENDER_SERVER_URL, "description": "Live Render Production Server"},
        {"url": "http://127.0.0.1:8000", "description": "Local Development Server"},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    repo_url: str | None = Field(
        default=".",
        description="Local repository path or remote Git repository URL.",
    )
    diff_text: str | None = Field(
        default=None,
        description="Optional unified git diff text for the PR.",
    )
    changed_files: list[str] | None = Field(
        default=None,
        description="Optional list of changed .py file paths relative to repo root.",
    )
    target_function: str | None = Field(
        default=None,
        description="Optional target node ID (e.g. 'ast_graph.py::_resolve_target').",
    )
    nvidia_api_key: str | None = Field(
        default=None,
        description="Optional NVIDIA NIM API key (falls back to NVIDIA_API_KEY env var).",
    )


@contextmanager
def _resolve_repo_path(repo_url: str | None) -> Iterator[Path]:
    """Resolve a local path or shallow-clone a remote Git URL into a temporary directory."""
    raw = (repo_url or ".").strip()
    if raw.startswith(REMOTE_URL_PREFIXES):
        with tempfile.TemporaryDirectory(prefix="prahari_repo_") as tmp_dir:
            clone_target = Path(tmp_dir) / "repo"
            proc = subprocess.run(
                ["git", "clone", "--depth", "50", raw, str(clone_target)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if proc.returncode != 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to clone repository '{raw}': {proc.stderr.strip() or proc.stdout.strip()}",
                )
            yield clone_target
        return

    local_path = Path(raw).resolve()
    if not local_path.is_dir():
        raise HTTPException(status_code=400, detail=f"Repository directory not found: {local_path}")
    yield local_path


def _parse_diff_stats(diff_text: str | None) -> tuple[int, int, list[str]]:
    """Extract added lines, deleted lines, and changed .py paths from unified diff text."""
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


@app.get("/")
def root() -> dict[str, Any]:
    """API root endpoint with available routes."""
    return {
        "service": "Prahari AI REST API",
        "docs": "/docs",
        "health": "/health",
        "analyze": "POST /analyze",
        "mcp": "/mcp",
        "note": "For the Mission Control web UI, run: uvicorn app:app --reload",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.post(
    "/analyze",
    operation_id="analyze_pr",
    summary="Analyze PR regression risk, AST call-graph blast radius, and generate targeted pytest suites",
    description=(
        "CALL THIS TOOL whenever a user asks to analyze pull-request regression risk, "
        "calculate Python AST call-graph blast radius (find upstream callers impacted by a change), "
        "inspect SHAP feature drivers for code risk, or generate targeted pytest edge-case unit tests "
        "for changed Python files or diffs. Accepts a local repo path or remote GitHub repo_url, "
        "optional unified diff_text, changed_files, or target_function, and returns structured JSON "
        "with risk_score (0-100%), shap_reasons, impacted_functions, and pytest_code (generated via "
        "NVIDIA NIM when risk >= 70%)."
    ),
)
def analyze_pr(payload: AnalyzeRequest) -> dict[str, Any]:
    """Analyze pull-request regression risk, AST call-graph blast radius, and targeted pytest generation."""
    t_total_start = time.perf_counter()

    with _resolve_repo_path(payload.repo_url) as repo_dir:
        # 1. Deterministic AST Call Graph & Blast Radius
        t_ast_start = time.perf_counter()
        try:
            graph, files_scanned = build_call_graph(repo_dir)
        except NotADirectoryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        top_critical = get_top_critical_nodes(graph, top_n=10)
        added_lines, deleted_lines, diff_files = _parse_diff_stats(payload.diff_text)
        explicit_files = [
            f.strip().replace("\\", "/")
            for f in (payload.changed_files or [])
            if f.strip().endswith(".py")
        ]
        effective_changed_files = sorted(set(explicit_files or diff_files))

        selected_target: str | None = None
        impacted_set: set[str] = set()

        if payload.target_function:
            target = payload.target_function.strip()
            if target not in graph:
                raise HTTPException(
                    status_code=404,
                    detail=f"Target function '{target}' not found in repository call graph.",
                )
            selected_target = target
            impacted_set = get_blast_radius(graph, target)
        elif effective_changed_files:
            changed_set = set(effective_changed_files)
            changed_nodes = [
                n for n in graph.nodes if n.split("::", 1)[0] in changed_set
            ]
            for node_id in changed_nodes:
                impacted_set.update(get_blast_radius(graph, node_id))
            selected_target = changed_nodes[0] if changed_nodes else (top_critical[0][0] if top_critical else None)
        elif top_critical:
            selected_target = top_critical[0][0]
            impacted_set = get_blast_radius(graph, selected_target)

        impacted_functions = sorted(impacted_set)
        ast_ms = round((time.perf_counter() - t_ast_start) * 1000.0, 2)

        # 2. LightGBM + SHAP Risk Engine
        t_ml_start = time.perf_counter()
        try:
            df, real_commits = build_feature_dataset(repo_dir)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to mine repository Git history: {exc}",
            ) from exc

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
        ml_ms = round((time.perf_counter() - t_ml_start) * 1000.0, 2)

        # 3. Threshold-Gated NVIDIA NIM Surgical Pytest Generation (>= 70%)
        t_nim_start = time.perf_counter()
        diff_snippet = (payload.diff_text or "").strip() or (
            f"# Target: {selected_target or 'N/A'}\n"
            f"# Changed files: {', '.join(effective_changed_files) or 'none'}\n"
            f"# Impacted callers: {len(impacted_functions)}"
        )
        nim_result = generate_surgical_pytest(
            risk_score=risk_score,
            diff_snippet=diff_snippet,
            impacted_callers=impacted_functions,
            shap_reasons=shap_reasons,
            threshold=70.0,
            api_key=payload.nvidia_api_key,
        )
        nim_ms = round((time.perf_counter() - t_nim_start) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    risk_level = "high" if risk_score >= 70.0 else ("moderate" if risk_score >= 40.0 else "low")
    roc_auc = ml_results["roc_auc"]

    return {
        "status": "ok",
        "repo": payload.repo_url or ".",
        "files_scanned": files_scanned,
        "real_commits": real_commits,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "validation_accuracy": round(float(ml_results["accuracy"]), 4),
        "validation_roc_auc": None if np.isnan(roc_auc) else round(float(roc_auc), 4),
        "shap_reasons": shap_reasons,
        "selected_target": selected_target,
        "impacted_functions": impacted_functions,
        "blast_radius_count": len(impacted_functions),
        "total_functions": graph.number_of_nodes(),
        "total_call_edges": graph.number_of_edges(),
        "llm_invoked": bool(nim_result.get("invoked", False)),
        "pytest_code": nim_result.get("pytest_code"),
        "nim_details": {
            "model": nim_result.get("model"),
            "fallback": nim_result.get("fallback"),
            "reason": nim_result.get("reason"),
            "raw_response": nim_result.get("raw_response"),
        },
        "latencies_ms": {
            "ast_ms": ast_ms,
            "ml_ms": ml_ms,
            "nim_ms": nim_ms,
            "total_ms": total_ms,
        },
    }


mcp = FastApiMCP(
    app,
    name="Prahari AI MCP",
    description=(
        "MCP server for Prahari AI. Invoke analyze_pr to calculate Python AST call-graph "
        "blast radius, score pull-request regression risk with LightGBM + SHAP, and generate "
        "targeted pytest edge-case suites for high-risk (>=70%) Python changes."
    ),
    include_operations=["analyze_pr"],
    describe_all_responses=True,
)
mcp.mount_http()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
