"""FastAPI Mission Control backend for Prahari AI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ast_graph import build_call_graph, get_blast_radius, get_top_critical_nodes
from nim_agent import generate_surgical_pytest
from risk_engine import (
    FEATURE_COLUMNS,
    build_feature_dataset,
    explain_commit_risk,
    train_and_score,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Prahari AI — Mission Control", version="1.0.0")
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AnalyzeRequest(BaseModel):
    repo_path: str = Field(default=".", description="Path to target Python repository.")
    target_function: str | None = Field(
        default=None,
        description="Optional node ID (e.g. 'ast_graph.py::_resolve_target'). Auto-selects #1 critical if omitted.",
    )
    diff_snippet: str | None = Field(
        default=None,
        description="Optional git diff snippet to simulate PR risk and guide surgical pytest generation.",
    )


def _parse_diff_counts(diff_snippet: str | None) -> tuple[int, int]:
    """Count added and deleted lines in a unified diff snippet."""
    if not diff_snippet:
        return 0, 0
    added = 0
    deleted = 0
    for line in diff_snippet.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            deleted += 1
    return added, deleted


def _build_structured_shap_drivers(
    ml_results: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return structured SHAP driver objects from LightGBM pred_contrib output."""
    return ml_results.get("score_breakdown", {}).get("factors", [])


@app.get("/", response_class=FileResponse)
def serve_index() -> FileResponse:
    """Serve the Mission Control single-page dashboard."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze")
def analyze_repository(payload: AnalyzeRequest) -> dict[str, Any]:
    """Run deterministic AST + LightGBM/SHAP analysis and threshold-gated NVIDIA NIM fallback."""
    repo = Path(payload.repo_path.strip() or ".").resolve()
    if not repo.is_dir():
        raise HTTPException(status_code=400, detail=f"Repository directory not found: {repo}")

    # 1. Deterministic AST Call Graph & Blast Radius
    t_ast_start = time.perf_counter()
    graph, files_scanned = build_call_graph(repo)
    top_critical = get_top_critical_nodes(graph, top_n=10)

    requested_target = (payload.target_function or "").strip() or None
    if requested_target:
        if requested_target not in graph:
            raise HTTPException(
                status_code=404,
                detail=f"Target function '{requested_target}' not found in repository call graph.",
            )
        selected_target = requested_target
    else:
        selected_target = top_critical[0][0] if top_critical else None

    impacted_callers = sorted(get_blast_radius(graph, selected_target)) if selected_target else []
    impacted_set = set(impacted_callers)
    ast_ms = round((time.perf_counter() - t_ast_start) * 1000.0, 2)

    # 2. LightGBM + SHAP Risk Engine
    t_ml_start = time.perf_counter()
    try:
        df, real_commits = build_feature_dataset(repo)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to mine repository history: {exc}") from exc

    real_rows = df[~df["is_synthetic"]] if "is_synthetic" in df else df
    base_sample = (real_rows.iloc[[-1]] if not real_rows.empty else df.iloc[[0]]).copy()

    # Reflect the selected target's blast radius and any provided diff snippet in the scored sample.
    if selected_target is not None:
        base_sample.iloc[0, base_sample.columns.get_loc("ast_blast_radius")] = len(impacted_callers)
    if payload.diff_snippet:
        added_lines, deleted_lines = _parse_diff_counts(payload.diff_snippet)
        base_sample.iloc[0, base_sample.columns.get_loc("lines_added")] = max(added_lines, 1)
        base_sample.iloc[0, base_sample.columns.get_loc("lines_deleted")] = deleted_lines

    ml_results = train_and_score(df, sample_row=base_sample)
    risk_score = round(float(ml_results["risk_score"]), 1)
    shap_reasons: list[str] = ml_results["reasons"]
    shap_drivers = ml_results.get("score_breakdown", {}).get("factors", [])
    ml_ms = round((time.perf_counter() - t_ml_start) * 1000.0, 2)

    # 3. Threshold-Gated NVIDIA NIM Agent (>= 70%)
    t_nim_start = time.perf_counter()
    effective_diff = (payload.diff_snippet or "").strip() or (
        f"# Target function: {selected_target or 'N/A'}\n"
        f"# Impacted upstream callers: {len(impacted_callers)}"
    )
    nim_result = generate_surgical_pytest(
        risk_score=risk_score,
        diff_snippet=effective_diff,
        impacted_callers=impacted_callers,
        shap_reasons=shap_reasons,
        threshold=70.0,
    )
    nim_ms = round((time.perf_counter() - t_nim_start) * 1000.0, 2)
    total_ms = round(ast_ms + ml_ms + nim_ms, 2)

    # Build graph payload for frontend visualization (cap at 150 nodes for large repos)
    nodes_to_render = set(graph.nodes)
    if len(nodes_to_render) > 150:
        priority_nodes = set(impacted_callers)
        if selected_target:
            priority_nodes.add(selected_target)
        for fn, _ in top_critical:
            priority_nodes.add(fn)
        remaining = [n for n in graph.nodes if n not in priority_nodes]
        nodes_to_render = priority_nodes | set(remaining[: max(0, 150 - len(priority_nodes))])

    graph_nodes = [
        {
            "id": node_id,
            "label": node_id.split("::", 1)[-1],
            "file": node_id.split("::", 1)[0],
            "role": (
                "target"
                if node_id == selected_target
                else ("impacted" if node_id in impacted_set else "normal")
            ),
        }
        for node_id in sorted(nodes_to_render)
    ]
    graph_edges = [
        {
            "id": f"{u}->{v}",
            "source": u,
            "target": v,
            "impacted": (u in impacted_set and (v == selected_target or v in impacted_set)),
        }
        for u, v in graph.edges
        if u in nodes_to_render and v in nodes_to_render
    ]

    roc_auc = ml_results["roc_auc"]
    return {
        "repo_path": str(repo),
        "files_scanned": files_scanned,
        "real_commits": real_commits,
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "selected_target": selected_target,
        "top_critical_nodes": [
            {"id": fn, "blast_radius": br} for fn, br in top_critical
        ],
        "impacted_callers": impacted_callers,
        "risk_score": risk_score,
        "validation_accuracy": round(float(ml_results["accuracy"]), 4),
        "validation_roc_auc": None if np.isnan(roc_auc) else round(float(roc_auc), 4),
        "shap_reasons": shap_reasons,
        "shap_drivers": shap_drivers,
        "llm_invoked": bool(nim_result.get("invoked", False)),
        "nim_result": nim_result,
        "ast_ms": ast_ms,
        "ml_ms": ml_ms,
        "nim_ms": nim_ms,
        "total_ms": total_ms,
        "graph": {
            "nodes": graph_nodes,
            "edges": graph_edges,
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
