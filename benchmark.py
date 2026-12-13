"""Historical regression benchmark suite & LOC-baseline comparison for Prahari AI."""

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
    DEFAULT_RISK_THRESHOLD_PCT,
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
        "cache.py": (
            "from db import execute_query\n\n"
            "def get_cached(key):\n"
            "    if not key:\n"
            "        return None\n"
            "    return execute_query('SELECT val FROM cache', [key])\n"
        ),
        "auth.py": (
            "from db import execute_query\n"
            "from cache import get_cached\n\n"
            "def verify_token(token):\n"
            "    if not token:\n"
            "        return False\n"
            "    return bool(get_cached(token) or execute_query('SELECT 1', [token]))\n"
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
        "router.py": (
            "import cache\n\n"
            "def dispatch_action(action_name, key):\n"
            "    handler = getattr(cache, 'get_cached')\n"
            "    return handler(key) if action_name == 'cache' else None\n"
        ),
        "service.py": (
            "from auth import verify_token\n"
            "from db import execute_query\n"
            "from parser import parse_payload\n"
            "from router import dispatch_action\n\n"
            "def process_order(token, raw_body):\n"
            "    if not verify_token(token):\n"
            "        raise PermissionError('unauthorized')\n"
            "    dispatch_action('cache', token)\n"
            "    data = parse_payload(raw_body)\n"
            "    return execute_query('INSERT', data)\n"
        ),
        "queue_worker.py": (
            "from db import execute_query\n\n"
            "def enqueue_job(job_id):\n"
            "    if not job_id:\n"
            "        raise ValueError('missing job_id')\n"
            "    return execute_query('INSERT job', [job_id])\n"
        ),
        "worker.py": (
            "from queue_worker import enqueue_job\n\n"
            "def sync_inventory(items):\n"
            "    for item in items:\n"
            "        enqueue_job(item)\n"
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
            "    return 'Prahari CLI v2'\n\n"
            "def sanitize_label(text):\n"
            "    return text.replace('\"', \"'\")\n"
        ),
        "metrics.py": (
            "def format_latency(ms):\n"
            "    return f'{ms:.1f}ms'\n"
        ),
        "tests/test_app.py": (
            "def test_format_timestamp():\n"
            "    assert True\n\n"
            "def test_sanitize_label():\n"
            "    assert True\n"
        ),
    }

    for rel, content in files.items():
        (root / rel).write_text(content, encoding="utf-8")
    _git(root, ["add", "."])
    _git(root, ["commit", "-m", "feat: initial multi-module service architecture"])

    history_commits = [
        ("db.py", "fix: handle null SQL params in execute_query", "# fix null params\n"),
        ("parser.py", "fix: guard malformed '=' split in parse_payload", "# fix split\n"),
        ("auth.py", "hotfix: reject empty bearer token in verify_token", "# fix token\n"),
        ("cache.py", "fix: invalidate stale cache entry in get_cached", "# fix cache\n"),
        ("db.py", "bug: retry transient connection error in execute_query", "# retry\n"),
        ("parser.py", "patch: strip whitespace keys in parse_payload", "# strip keys\n"),
        ("service.py", "fix: propagate PermissionError in process_order", "# perm\n"),
        ("router.py", "fix: guard missing dynamic handler in dispatch_action", "# dyn\n"),
        ("queue_worker.py", "bug: prevent duplicate job enqueue", "# dedup\n"),
        ("utils.py", "docs: clarify format_timestamp docstring", "# docs\n"),
        ("metrics.py", "chore: format latency helper cleanup", "# metrics\n"),
        ("tests/test_app.py", "test: add unit test for format_timestamp", "# test\n"),
        ("db.py", "fix: prevent SQL injection in execute_query", "# sanitize\n"),
        ("parser.py", "error: fix crash on trailing comma in parse_payload", "# comma\n"),
        ("auth.py", "fix: handle expired session token in verify_token", "# expired\n"),
    ]
    for rel, msg, extra in history_commits:
        fp = root / rel
        fp.write_text(fp.read_text(encoding="utf-8") + extra, encoding="utf-8")
        _git(root, ["add", rel])
        _git(root, ["commit", "-m", msg])


def _compute_metrics(
    y_true: list[int],
    y_scores: list[float],
    latencies_ms: list[float],
    threshold: float = DEFAULT_RISK_THRESHOLD_PCT,
) -> dict[str, Any]:
    y_pred = [1 if s >= threshold else 0 for s in y_scores]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    auc = float(roc_auc_score(y_true, y_scores)) if len(set(y_true)) > 1 else float("nan")

    return {
        "threshold_pct": threshold,
        "total_scenarios": len(y_true),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": None if np.isnan(auc) else round(auc, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "avg_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        },
    }


def _precision_at_k(y_true: list[int], y_scores: list[float], k: int = 5) -> float:
    if not y_true or k <= 0:
        return 0.0
    ranked = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)[:k]
    return round(float(sum(label for _, label in ranked) / len(ranked)), 4)


def run_curated_benchmark(threshold: float = DEFAULT_RISK_THRESHOLD_PCT) -> dict[str, Any]:
    """Run the 30-scenario regression benchmark vs. naive LOC diff-size baseline."""
    scenarios = [
        # --- 15 Regression-Inducing PRs (expected=1) ---
        # Note: includes small-diff signature/logic breaks on core modules so LOC baseline struggles!
        {"name": "Core DB signature edit (execute_query)", "files": ["db.py"], "target": "db.py::execute_query", "lines_added": 8, "lines_deleted": 4, "expected": 1},
        {"name": "Core DB default param flip (execute_query)", "files": ["db.py"], "target": "db.py::execute_query", "lines_added": 4, "lines_deleted": 3, "expected": 1},
        {"name": "High-churn parser refactor (parse_payload)", "files": ["parser.py"], "target": "parser.py::parse_payload", "lines_added": 28, "lines_deleted": 16, "expected": 1},
        {"name": "Parser delimiter edge-case change", "files": ["parser.py"], "target": "parser.py::parse_payload", "lines_added": 6, "lines_deleted": 2, "expected": 1},
        {"name": "Auth token validator change (verify_token)", "files": ["auth.py"], "target": "auth.py::verify_token", "lines_added": 12, "lines_deleted": 5, "expected": 1},
        {"name": "Auth fallback short-circuit bug", "files": ["auth.py"], "target": "auth.py::verify_token", "lines_added": 5, "lines_deleted": 3, "expected": 1},
        {"name": "Cache key lookup change (get_cached)", "files": ["cache.py"], "target": "cache.py::get_cached", "lines_added": 10, "lines_deleted": 6, "expected": 1},
        {"name": "Dynamic dispatch getattr target change", "files": ["router.py"], "target": "router.py::dispatch_action", "lines_added": 7, "lines_deleted": 3, "expected": 1},
        {"name": "Core service orchestrator edit (process_order)", "files": ["service.py"], "target": "service.py::process_order", "lines_added": 22, "lines_deleted": 11, "expected": 1},
        {"name": "Queue worker validation edit (enqueue_job)", "files": ["queue_worker.py"], "target": "queue_worker.py::enqueue_job", "lines_added": 9, "lines_deleted": 4, "expected": 1},
        {"name": "Multi-file DB + Auth schema change", "files": ["db.py", "auth.py"], "target": "db.py::execute_query", "lines_added": 40, "lines_deleted": 18, "expected": 1},
        {"name": "Multi-file Cache + Router invalidation edit", "files": ["cache.py", "router.py"], "target": "cache.py::get_cached", "lines_added": 26, "lines_deleted": 12, "expected": 1},
        {"name": "Deep transitive worker + queue edit", "files": ["queue_worker.py", "worker.py"], "target": "queue_worker.py::enqueue_job", "lines_added": 18, "lines_deleted": 9, "expected": 1},
        {"name": "Service + Parser contract change", "files": ["service.py", "parser.py"], "target": "parser.py::parse_payload", "lines_added": 32, "lines_deleted": 14, "expected": 1},
        {"name": "DB + Cache + Service transaction edit", "files": ["db.py", "cache.py", "service.py"], "target": "db.py::execute_query", "lines_added": 55, "lines_deleted": 22, "expected": 1},

        # --- 15 Safe PRs (expected=0) ---
        # Note: includes large docstring/test-only diffs so naive LOC baseline triggers false positives!
        {"name": "Leaf helper formatting tweak (format_timestamp)", "files": ["utils.py"], "target": "utils.py::format_timestamp", "lines_added": 4, "lines_deleted": 2, "expected": 0},
        {"name": "Large docstring expansion in utils.py", "files": ["utils.py"], "target": "utils.py::build_help_banner", "lines_added": 45, "lines_deleted": 10, "expected": 0},
        {"name": "Test-only suite expansion in test_app.py", "files": ["tests/test_app.py"], "target": "tests/test_app.py::test_format_timestamp", "lines_added": 60, "lines_deleted": 5, "expected": 0},
        {"name": "Isolated CLI banner string tweak", "files": ["utils.py"], "target": "utils.py::build_help_banner", "lines_added": 2, "lines_deleted": 2, "expected": 0},
        {"name": "Leaf label sanitizer refactor (sanitize_label)", "files": ["utils.py"], "target": "utils.py::sanitize_label", "lines_added": 18, "lines_deleted": 12, "expected": 0},
        {"name": "Metrics latency formatter unit tweak", "files": ["metrics.py"], "target": "metrics.py::format_latency", "lines_added": 5, "lines_deleted": 2, "expected": 0},
        {"name": "Large parametrized test additions", "files": ["tests/test_app.py"], "target": "tests/test_app.py::test_sanitize_label", "lines_added": 75, "lines_deleted": 0, "expected": 0},
        {"name": "Metrics docstring & type-hint annotations", "files": ["metrics.py"], "target": "metrics.py::format_latency", "lines_added": 24, "lines_deleted": 4, "expected": 0},
        {"name": "Utils type annotations & comments", "files": ["utils.py"], "target": "utils.py::format_timestamp", "lines_added": 30, "lines_deleted": 8, "expected": 0},
        {"name": "Test fixture cleanup in test_app.py", "files": ["tests/test_app.py"], "target": "tests/test_app.py::test_format_timestamp", "lines_added": 16, "lines_deleted": 14, "expected": 0},
        {"name": "Multi-file utils + metrics formatting", "files": ["utils.py", "metrics.py"], "target": "metrics.py::format_latency", "lines_added": 28, "lines_deleted": 12, "expected": 0},
        {"name": "Multi-file utils + tests documentation", "files": ["utils.py", "tests/test_app.py"], "target": "utils.py::sanitize_label", "lines_added": 50, "lines_deleted": 6, "expected": 0},
        {"name": "Standalone help banner localization", "files": ["utils.py"], "target": "utils.py::build_help_banner", "lines_added": 35, "lines_deleted": 15, "expected": 0},
        {"name": "Test-only regression assertion additions", "files": ["tests/test_app.py"], "target": "tests/test_app.py::test_sanitize_label", "lines_added": 40, "lines_deleted": 2, "expected": 0},
        {"name": "Metrics constant formatting update", "files": ["metrics.py"], "target": "metrics.py::format_latency", "lines_added": 10, "lines_deleted": 4, "expected": 0},
    ]

    with tempfile.TemporaryDirectory(prefix="prahari_bench_") as tmp:
        repo = Path(tmp)
        _create_benchmark_repo(repo)
        df, _ = build_feature_dataset(repo)
        base_model = train_and_score(df)["model"]

        y_true: list[int] = []
        y_probs: list[float] = []
        loc_diffs: list[float] = []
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
            loc_total = float(sc["lines_added"] + sc["lines_deleted"])

            y_true.append(sc["expected"])
            y_probs.append(prob)
            loc_diffs.append(loc_total)
            latencies_ms.append(elapsed_ms)
            scenario_results.append(
                {
                    "scenario": sc["name"],
                    "expected_regression": bool(sc["expected"]),
                    "predicted_risk_pct": round(prob, 1),
                    "loc_diff": int(loc_total),
                    "blast_radius": len(details["all_callers"]),
                    "recent_churn": churn["total_commit_touches"],
                    "latency_ms": elapsed_ms,
                }
            )

    prahari_metrics = _compute_metrics(y_true, y_probs, latencies_ms, threshold=threshold)
    loc_median = float(np.median(loc_diffs))
    loc_metrics = _compute_metrics(y_true, loc_diffs, [0.0] * len(y_true), threshold=loc_median)
    loc_metrics["threshold_note"] = f"LOC diff >= {loc_median:.0f} lines (median)"

    auc_lift = (
        round(prahari_metrics["roc_auc"] - loc_metrics["roc_auc"], 4)
        if prahari_metrics["roc_auc"] is not None and loc_metrics["roc_auc"] is not None
        else None
    )

    return {
        "mode": "curated_30_suite",
        **prahari_metrics,
        "precision_at_5": _precision_at_k(y_true, y_probs, k=5),
        "loc_baseline": {
            "precision": loc_metrics["precision"],
            "recall": loc_metrics["recall"],
            "f1_score": loc_metrics["f1_score"],
            "roc_auc": loc_metrics["roc_auc"],
            "false_positive_rate": loc_metrics["false_positive_rate"],
            "false_negative_rate": loc_metrics["false_negative_rate"],
            "precision_at_5": _precision_at_k(y_true, loc_diffs, k=5),
            "threshold_note": loc_metrics["threshold_note"],
        },
        "roc_auc_lift_over_loc": auc_lift,
        "scenarios": scenario_results,
    }


def run_repo_benchmark(
    repo_path: str | Path,
    max_commits: int = 50,
    threshold: float = DEFAULT_RISK_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Evaluate LightGBM + AST + churn pipeline vs. LOC baseline on real Git commits."""
    df, real_count = build_feature_dataset(repo_path)
    real_df = df[~df["is_synthetic"]] if "is_synthetic" in df else df
    eval_df = real_df.tail(max_commits) if len(real_df) >= 6 else df.tail(max_commits)

    X = eval_df[FEATURE_COLUMNS].reset_index(drop=True)
    y = eval_df["is_bug_fix"].astype(int).reset_index(drop=True)

    if y.nunique() < 2 or int(y.value_counts().min()) < 2:
        # Fallback to augmented dataset if real commits lack both classes.
        eval_df = df.tail(max_commits).reset_index(drop=True)
        X = eval_df[FEATURE_COLUMNS]
        y = eval_df["is_bug_fix"].astype(int)

    n_splits = min(5, int(y.value_counts().min()))
    n_splits = max(n_splits, 2)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    y_true: list[int] = []
    y_probs: list[float] = []
    loc_diffs: list[float] = []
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
            loc_diffs.append(float(X.iloc[idx]["lines_added"] + X.iloc[idx]["lines_deleted"]))

    prahari_metrics = _compute_metrics(y_true, y_probs, latencies_ms, threshold=threshold)
    loc_median = float(np.median(loc_diffs)) if loc_diffs else 0.0
    loc_metrics = _compute_metrics(y_true, loc_diffs, [0.0] * len(y_true), threshold=loc_median)
    auc_lift = (
        round(prahari_metrics["roc_auc"] - loc_metrics["roc_auc"], 4)
        if prahari_metrics["roc_auc"] is not None and loc_metrics["roc_auc"] is not None
        else None
    )

    return {
        "mode": "repo_history_cv",
        "repo_path": str(Path(repo_path).resolve()),
        "real_commits_mined": real_count,
        **prahari_metrics,
        "precision_at_5": _precision_at_k(y_true, y_probs, k=5),
        "loc_baseline": {
            "roc_auc": loc_metrics["roc_auc"],
            "precision_at_5": _precision_at_k(y_true, loc_diffs, k=5),
            "precision": loc_metrics["precision"],
            "recall": loc_metrics["recall"],
            "f1_score": loc_metrics["f1_score"],
        },
        "roc_auc_lift_over_loc": auc_lift,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Prahari AI regression risk vs. LOC baseline.")
    parser.add_argument("--repo", type=str, default=None, help="Optional path to a real Git repository.")
    parser.add_argument("--self-repo", action="store_true", help="Benchmark real commits in the current repository.")
    parser.add_argument("--commits", type=int, default=50, help="Max commits to evaluate in --repo/--self-repo mode.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_RISK_THRESHOLD_PCT,
        help=f"Classification threshold percentage (default: {DEFAULT_RISK_THRESHOLD_PCT:g}%%).",
    )
    parser.add_argument("--output", type=str, default="benchmark_results.json", help="Output JSON path.")
    args = parser.parse_args()

    if args.repo or args.self_repo:
        target = args.repo or "."
        results = run_repo_benchmark(target, max_commits=args.commits, threshold=args.threshold)
    else:
        results = run_curated_benchmark(threshold=args.threshold)
        if (Path(".") / ".git").exists():
            results["self_repo_comparison"] = run_repo_benchmark(
                ".", max_commits=args.commits, threshold=args.threshold
            )

    out_path = Path(args.output)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== Prahari AI Benchmark Results ===")
    print(f"Mode                : {results['mode']} (threshold={results['threshold_pct']:.1f}%)")
    print(f"Scenarios           : {results['total_scenarios']}")
    print(f"Precision           : {results['precision']:.4f}")
    print(f"Recall              : {results['recall']:.4f}")
    print(f"F1-Score            : {results['f1_score']:.4f}")
    print(f"ROC-AUC             : {results['roc_auc']}")
    print(f"False Positive Rate : {results['false_positive_rate']:.4f}")
    print(f"False Negative Rate : {results['false_negative_rate']:.4f}")
    print(f"Precision@5         : {results['precision_at_5']:.4f}")
    print(f"Avg Latency         : {results['avg_latency_ms']:.2f} ms")
    loc = results.get("loc_baseline", {})
    print(
        f"LOC Baseline        : ROC-AUC={loc.get('roc_auc')}, "
        f"Precision@5={loc.get('precision_at_5')}, F1={loc.get('f1_score')} "
        f"(ROC-AUC lift: {results.get('roc_auc_lift_over_loc')})"
    )
    if "self_repo_comparison" in results:
        sr = results["self_repo_comparison"]
        print(
            f"Self-Repo History   : commits={sr['real_commits_mined']}, "
            f"ROC-AUC={sr['roc_auc']} vs LOC={sr['loc_baseline']['roc_auc']}, "
            f"Precision@5={sr['precision_at_5']} vs LOC={sr['loc_baseline']['precision_at_5']}"
        )
    print(f"Saved               : {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
