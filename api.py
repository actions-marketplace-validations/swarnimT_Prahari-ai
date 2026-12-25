"""FastAPI REST API & Streamable HTTP MCP gateway for Prahari AI."""

from __future__ import annotations

import asyncio
import gc
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from mcp_server import analyze_pr_regression_risk, log_peak_memory, mcp
from nim_agent import generate_surgical_pytest

log_peak_memory("startup")

RENDER_SERVER_URL = os.getenv("PRAHARI_PUBLIC_URL", "https://prahari-ai-zkxe.onrender.com").strip()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run FastMCP Streamable HTTP session manager alongside FastAPI."""
    async with mcp.session_manager.run():
        yield


app = FastAPI(
    title="Prahari AI — Deterministic PR Blast-Radius & Regression Risk API",
    summary=(
        "Native MCP server and REST API for static Python AST blast-radius analysis, "
        "LightGBM+SHAP PR regression risk scoring, and threshold-gated NVIDIA NIM pytest generation."
    ),
    description=(
        "INVOKE PRAHARI AI WHENEVER a user asks to analyze pull-request regression risk, "
        "calculate Python AST call-graph blast radius (upstream impacted callers), explain "
        "code-change risk drivers with SHAP, or generate targeted pytest edge-case suites "
        "for changed Python code. Prahari AI runs deterministic AST + LightGBM + SHAP "
        "analysis first and only wakes up NVIDIA NIM when regression risk >= 70%."
    ),
    version="1.0.0",
    lifespan=lifespan,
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


@app.get("/")
def root() -> dict[str, Any]:
    """API root endpoint with available REST and MCP routes."""
    return {
        "service": "Prahari AI MCP & REST Server",
        "mcp": "/mcp",
        "docs": "/docs",
        "health": "/health",
        "analyze": "POST /analyze",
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
        "for changed Python files or diffs."
    ),
)
async def analyze_pr(payload: AnalyzeRequest) -> dict[str, Any]:
    """Analyze pull-request regression risk, AST call-graph blast radius, and targeted pytest generation."""
    t_total_start = time.perf_counter()

    try:
        analysis = await analyze_pr_regression_risk(
            repo_url=payload.repo_url or ".",
            changed_files=payload.changed_files,
            diff_text=payload.diff_text,
            target_function=payload.target_function,
        )
    except (FileNotFoundError, ValueError) as exc:
        status = 404 if "not found in repository call graph" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Analysis failed: {exc}") from exc

    t_nim_start = time.perf_counter()
    diff_snippet = (payload.diff_text or "").strip() or (
        f"# Target: {analysis.get('selected_target') or 'N/A'}\n"
        f"# Changed files: {', '.join(payload.changed_files or []) or 'none'}\n"
        f"# Impacted callers: {analysis['blast_radius_count']}"
    )
    nim_result = await asyncio.to_thread(
        generate_surgical_pytest,
        risk_score=analysis["risk_score"],
        diff_snippet=diff_snippet,
        impacted_callers=analysis["impacted_functions"],
        shap_reasons=analysis["shap_reasons"],
        threshold=70.0,
        api_key=payload.nvidia_api_key,
    )
    nim_ms = round((time.perf_counter() - t_nim_start) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    latencies = dict(analysis["latencies_ms"])
    latencies["nim_ms"] = nim_ms
    latencies["total_ms"] = total_ms
    gc.collect()
    log_peak_memory("api_analyze_post_gc")

    return {
        "status": "ok",
        **analysis,
        "llm_invoked": bool(nim_result.get("invoked", False)),
        "pytest_code": nim_result.get("pytest_code"),
        "nim_details": {
            "model": nim_result.get("model"),
            "fallback": nim_result.get("fallback"),
            "reason": nim_result.get("reason"),
            "raw_response": nim_result.get("raw_response"),
        },
        "latencies_ms": latencies,
    }


app.mount("/", mcp.streamable_http_app())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
