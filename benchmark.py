"""Historical regression benchmark suite for Prahari AI."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from ast_graph import build_call_graph, get_blast_radius_details
from risk_engine import (
    BRANCH_NODE_TYPES,
    FEATURE_COLUMNS,
    build_feature_dataset,
    compute_recent_file_churn,
    train_and_score,
)


def _git(cwd: Path, args: list[str]) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _create_benchmark_repo(root: Path) -> None:
    """Create a realistic multi-module Python repository with multi-commit Git history."""
    _git(root, ["init"])
    _git(root, ["config", "user.email", "bench@prahari.ai"])
    _git(root, ["config", "user.name", "Prahari Benchmark"])

    (root / "tests").mkdir(exist_ok=True)
    files = {
        "db.py": (
            "def execute_query(sql, params=None):\n"
            "    if not sql:\n"
            "        raise ValueError('empty sql')\n"
            "    return {'sql': sql, 'params': params}\n"
        ),
        "auth.py": (
            "from db import execute_query\n\n"
            "def verify_token(token):\n"
            "    if not token:\n"
            "        return False\n"
            "    return bool(execute_query('SELECT 1', [token]))\n"
        ),
        "parser.py": (
            "def parse_payload(raw):\n"
            "    if not raw:\n"
            "        return {}\n"
            "    out = {}\n"
            "    for item in raw.split(','):\n"
            "        if '=' in item:\n"
            "            k, v = item.split('=', 1)\n"
            "            out[k.strip()] = v.strip()\n"
            "    return out\n"
        ),
        "service.py": (
            "from auth import verify_token\n"
            "from db import execute_query\n"
            "from parser import parse_payload\n\n"
            "def process_order(token, raw_body):\n"
            "    if not verify_token(token):\n"
            "        raise PermissionError('unauthorized')\n"
            "    data = parse_payload(raw_body)\n"
            "    return execute_query('INSERT', data)\n"
        ),
        "worker.py": (
            "from db import execute_query\n\n"
            "def sync_inventory(items):\n"
            "    for item in items:\n"
            "        execute_query('UPDATE', item)\n"
        ),
        "api.py": (
            "from service import process_order\n\n"
            "def handle_request(token, body):\n"
            "    return process_order(token, body)\n"
        ),
        "cli.py": (
            "from service import process_order\n"
            "from worker import sync_inventory\n\n"
            "def run_batch(token, items):\n"
            "    sync_inventory(items)\n"
            "    return process_order(token, 'a=1')\n"
        ),
        "utils.py": (
            "def format_timestamp(ts):\n"
            "    return str(ts).strip()\n\n"
            "def build_help_banner():\n"
            "    return 'Prahari CLI v2'\n"
        ),
        "tests/test_app.py": (
            "def test_format_timestamp():\n"
            "    assert True\n"
        ),
    }

    for rel, content in files.items():
        (root / rel).write_text(content, encoding="utf-8")
    _git(root, ["add", "."])
    _git(root, ["commit", "-m", "feat: initial multi-module service architecture"])

    # Simulate realistic bug-fix churn on core/parser/auth vs safe feature commits on utils/tests.
    history_commits = [
        ("db.py", "fix: handle null SQL params in execute_query", "# fix null params\n"),
        ("parser.py", "fix: guard malformed '=' split in parse_payload", "# fix split\n"),
        ("auth.py", "hotfix: reject empty bearer token in verify_token", "# fix token\n"),
        ("db.py", "bug: retry transient connection error in execute_query", "# retry\n"),
        ("parser.py", "patch: strip whitespace keys in parse_payload", "# strip keys\n"),
        ("service.py", "fix: propagate PermissionError in process_order", "# perm\n"),
        ("utils.py", "docs: clarify format_timestamp docstring", "# docs\n"),
        ("tests/test_app.py", "test: add unit test for format_timestamp", "# test\n"),
        ("db.py", "fix: prevent SQL injection in execute_query", "# sanitize\n"),
        ("parser.py", "error: fix crash on trailing comma in parse_payload", "# comma\n"),
    ]
    for rel, msg, extra in history_commits:
        fp = root / rel
        fp.write_text(fp.read_text(encoding="utf-8") + extra, encoding="utf-8")
        _git(root, ["add", rel])
        _git(root, ["commit", "-m", msg])


def _compute_metrics(
    y_true: list[int],
    y_probs: list[float],
    latencies_ms: list[float],
    threshold: float = 50.0,
) -> dict[str, Any]:
    y_pred = [1 if p >= threshold else 0 for p in y_probs]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    auc = float(roc_auc_score(y_true, y_probs)) if len(set(y_true)) > 1 else float("nan")

    return {
        "threshold_pct": threshold,
        "total_scenarios": len(y_true),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": None if np.isnan(auc) else round(auc, 4),
        "false_positive_rate": round(fpr, 4),
        "avg_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        },
    }


def run_curated_benchmark() -> dict[str, Any]:
    """Run the curated 10-scenario regression benchmark in an isolated temporary Git repo."""
    scenarios = [
        # Regression-inducing PRs (expected=1)
        {
            "name": "Core DB signature edit (execute_query)",
            "files": ["db.py"],
            "target": "db.py::execute_query",
            "lines_added": 42,
            "lines_deleted": 18,
            "expected": 1,
        },
        {
            "name": "High-churn parser refactor (parse_payload)",
            "files": ["parser.py"],
            "target": "parser.py::parse_payload",
            "lines_added": 65,
            "lines_deleted": 28,
            "expected": 1,
        },
        {
            "name": "Auth token validator change (verify_token)",
            "files": ["auth.py"],
            "target": "auth.py::verify_token",
            "lines_added": 30,
            "lines_deleted": 12,
            "expected": 1,
        },
        {
            "name": "Core service orchestrator edit (process_order)",
            "files": ["service.py"],
            "target": "service.py::process_order",
            "lines_added": 48,
            "lines_deleted": 20,
            "expected": 1,
        },
        {
            "name": "Multi-file DB + Auth schema change",
            "files": ["db.py", "auth.py"],
            "target": "db.py::execute_query",
            "lines_added": 80,
            "lines_deleted": 35,
            "expected": 1,
        },
        # Safe PRs (expected=0)
        {
            "name": "Leaf helper formatting tweak (format_timestamp)",
            "files": ["utils.py"],
            "target": "utils.py::format_timestamp",
            "lines_added": 4,
            "lines_deleted": 2,
            "expected": 0,
        },
        {
            "name": "Docstring-only update in utils.py",
            "files": ["utils.py"],
            "target": "utils.py::build_help_banner",
            "lines_added": 3,
            "lines_deleted": 1,
            "expected": 0,
        },
        {
            "name": "Test-only addition in tests/test_app.py",
            "files": ["tests/test_app.py"],
            "target": "tests/test_app.py::test_format_timestamp",
            "lines_added": 12,
            "lines_deleted": 0,
            "expected": 0,
        },
        {
            "name": "Isolated CLI banner string tweak",
            "files": ["utils.py"],
            "target": "utils.py::build_help_banner",
            "lines_added": 2,
            "lines_deleted": 2,
            "expected": 0,
        },
        {
            "name": "Leaf worker batch log tweak",
            "files": ["tests/test_app.py"],
            "target": "tests/test_app.py::test_format_timestamp",
            "lines_added": 6,
            "lines_deleted": 1,
            "expected": 0,
        },
    ]

    with tempfile.TemporaryDirectory(prefix="prahari_bench_") as tmp:
        repo = Path(tmp)
        _create_benchmark_repo(repo)
        df, _ = build_feature_dataset(repo)
        base_model = train_and_score(df)["model"]

        y_true: list[int] = []
        y_probs: list[float] = []
        latencies_ms: list[float] = []
        scenario_results: list[dict[str, Any]] = []

        for sc in scenarios:
            t0 = time.perf_counter()
            graph, _ = build_call_graph(repo)
            details = get_blast_radius_details(graph, sc["target"])
            churn = compute_recent_file_churn(repo, sc["files"], max_commits=30)

            branch_count = 0
            func_count = 0
            for rel in sc["files"]:
                fp = repo / rel
                if fp.is_file():
                    tree = ast.parse(fp.read_text(encoding="utf-8"))
                    branch_count += sum(
                        1 for n in ast.walk(tree) if isinstance(n, BRANCH_NODE_TYPES)
                    )
                func_count += sum(1 for n in graph.nodes if n.split("::", 1)[0] == rel)

            row_df = pd.DataFrame(
                [
                    {
                        "lines_added": sc["lines_added"],
                        "lines_deleted": sc["lines_deleted"],
                        "files_touched": len(sc["files"]),
                        "historical_file_churn": churn["total_commit_touches"],
                        "ast_blast_radius": len(details["all_callers"]),
                        "function_count": max(func_count, 1),
                        "cyclomatic_branches": branch_count,
                    }
                ]
            )[FEATURE_COLUMNS]

            prob = float(base_model.predict_proba(row_df)[0, 1]) * 100.0
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            y_true.append(sc["expected"])
            y_probs.append(prob)
            latencies_ms.append(elapsed_ms)
            scenario_results.append(
                {
                    "scenario": sc["name"],
                    "expected_regression": bool(sc["expected"]),
                    "predicted_risk_pct": round(prob, 1),
                    "blast_radius": len(details["all_callers"]),
                    "recent_churn": churn["total_commit_touches"],
                    "latency_ms": elapsed_ms,
                }
            )

    metrics = _compute_metrics(y_true, y_probs, latencies_ms, threshold=50.0)
    return {
        "mode": "curated_suite",
        **metrics,
        "scenarios": scenario_results,
    }


def run_repo_benchmark(repo_path: str | Path, max_commits: int = 50) -> dict[str, Any]:
    """Evaluate LightGBM + AST + churn pipeline via stratified CV on a real Git repository."""
    df, real_count = build_feature_dataset(repo_path)
    real_df = df[~df["is_synthetic"]] if "is_synthetic" in df else df
    eval_df = real_df.tail(max_commits) if len(real_df) >= 10 else df.tail(max_commits)

    X = eval_df[FEATURE_COLUMNS].reset_index(drop=True)
    y = eval_df["is_bug_fix"].astype(int).reset_index(drop=True)

    n_splits = min(5, int(y.value_counts().min())) if y.nunique() > 1 else 2
    n_splits = max(n_splits, 2)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    y_true: list[int] = []
    y_probs: list[float] = []
    latencies_ms: list[float] = []

    for train_idx, test_idx in skf.split(X, y):
        train_sub = eval_df.iloc[train_idx]
        model = train_and_score(train_sub)["model"]
        for idx in test_idx:
            t0 = time.perf_counter()
            prob = float(model.predict_proba(X.iloc[[idx]])[0, 1]) * 100.0
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            y_true.append(int(y.iloc[idx]))
            y_probs.append(prob)

    metrics = _compute_metrics(y_true, y_probs, latencies_ms, threshold=50.0)
    return {
        "mode": "repo_history_cv",
        "repo_path": str(Path(repo_path).resolve()),
        "real_commits_mined": real_count,
        **metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Prahari AI regression risk accuracy & latency.")
    parser.add_argument("--repo", type=str, default=None, help="Optional path to a real Git repository.")
    parser.add_argument("--commits", type=int, default=50, help="Max commits to evaluate in --repo mode.")
    parser.add_argument("--output", type=str, default="benchmark_results.json", help="Output JSON path.")
    args = parser.parse_args()

    results = (
        run_repo_benchmark(args.repo, max_commits=args.commits)
        if args.repo
        else run_curated_benchmark()
    )

    out_path = Path(args.output)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== Prahari AI Benchmark Results ===")
    print(f"Mode               : {results['mode']}")
    print(f"Scenarios          : {results['total_scenarios']}")
    print(f"Precision          : {results['precision']:.4f}")
    print(f"Recall             : {results['recall']:.4f}")
    print(f"F1-Score           : {results['f1_score']:.4f}")
    print(f"ROC-AUC            : {results['roc_auc']}")
    print(f"False Positive Rate: {results['false_positive_rate']:.4f}")
    print(f"Avg Latency        : {results['avg_latency_ms']:.2f} ms")
    print(f"Saved              : {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
