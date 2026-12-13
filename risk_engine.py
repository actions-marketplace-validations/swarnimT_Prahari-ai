"""Deterministic AST + Git history feature fusion and LightGBM/SHAP PR risk predictor."""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from ast_graph import build_call_graph, get_blast_radius

BUG_FIX_PATTERN = re.compile(
    r"\b(fix(?:es|ed)?|bug(?:fix)?|hotfix|patch|error)\b",
    re.IGNORECASE,
)

BRANCH_NODE_TYPES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.ExceptHandler,
)

FEATURE_COLUMNS = [
    "lines_added",
    "lines_deleted",
    "files_touched",
    "historical_file_churn",
    "ast_blast_radius",
    "function_count",
    "cyclomatic_branches",
]

MIN_REAL_COMMITS = 30
SYNTHETIC_TARGET_ROWS = 80
DEFAULT_MODEL_PATH = Path("prahari_lgbm.joblib")
DEFAULT_RISK_THRESHOLD = 0.50
DEFAULT_RISK_THRESHOLD_PCT = DEFAULT_RISK_THRESHOLD * 100.0


def mine_git_history(repo_path: str | Path) -> list[dict[str, Any]]:
    """Run git log --numstat on repo_path and extract commit-level .py metrics."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {root}")

    result = subprocess.run(
        ["git", "log", "--numstat", "--pretty=format:COMMIT|%H|%s"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )

    raw_commits: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for line in result.stdout.splitlines():
        if line.startswith("COMMIT|"):
            if current is not None:
                raw_commits.append(current)
            _, commit_hash, subject = line.split("|", 2)
            current = {
                "commit_hash": commit_hash,
                "subject": subject,
                "lines_added": 0,
                "lines_deleted": 0,
                "touched_py_files": [],
                "is_bug_fix": int(bool(BUG_FIX_PATTERN.search(subject))),
            }
        elif current is not None and "\t" in line:
            parts = line.split("\t", 2)
            if len(parts) != 3:
                continue
            added_str, deleted_str, file_path = parts
            if not file_path.endswith(".py"):
                continue
            added = int(added_str) if added_str.isdigit() else 0
            deleted = int(deleted_str) if deleted_str.isdigit() else 0
            current["lines_added"] += added
            current["lines_deleted"] += deleted
            current["touched_py_files"].append(file_path.replace("\\", "/"))

    if current is not None:
        raw_commits.append(current)

    # Process oldest-first so historical_file_churn only counts prior commits.
    churn_counter: dict[str, int] = defaultdict(int)
    commits: list[dict[str, Any]] = []
    for commit in reversed(raw_commits):
        py_files = commit["touched_py_files"]
        if not py_files:
            continue
        historical_churn = sum(churn_counter[f] for f in py_files)
        for f in py_files:
            churn_counter[f] += 1

        commits.append(
            {
                "commit_hash": commit["commit_hash"],
                "subject": commit["subject"],
                "lines_added": commit["lines_added"],
                "lines_deleted": commit["lines_deleted"],
                "files_touched": len(set(py_files)),
                "historical_file_churn": historical_churn,
                "touched_py_files": sorted(set(py_files)),
                "is_bug_fix": commit["is_bug_fix"],
            }
        )

    return commits


def compute_recent_file_churn(
    repo_path: str | Path,
    file_paths: list[str],
    max_commits: int = 30,
) -> dict[str, Any]:
    """Compute recent commit touches and lines modified over the last max_commits commits."""
    target_set = {f.strip().replace("\\", "/") for f in file_paths if f.strip()}
    per_file: dict[str, dict[str, int]] = {
        f: {"commits": 0, "lines_modified": 0} for f in sorted(target_set)
    }
    if not target_set:
        return {"total_commit_touches": 0, "total_lines_modified": 0, "per_file": per_file}

    root = Path(repo_path).resolve()
    result = subprocess.run(
        ["git", "log", f"-n{max_commits}", "--numstat", "--pretty=format:COMMIT|%H"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        return {"total_commit_touches": 0, "total_lines_modified": 0, "per_file": per_file}

    for line in result.stdout.splitlines():
        if line.startswith("COMMIT|") or "\t" not in line:
            continue
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        added_str, deleted_str, file_path = parts
        norm_path = file_path.strip().replace("\\", "/")
        if norm_path not in target_set:
            continue
        added = int(added_str) if added_str.isdigit() else 0
        deleted = int(deleted_str) if deleted_str.isdigit() else 0
        per_file[norm_path]["commits"] += 1
        per_file[norm_path]["lines_modified"] += added + deleted

    total_touches = sum(v["commits"] for v in per_file.values())
    total_lines = sum(v["lines_modified"] for v in per_file.values())
    return {
        "total_commit_touches": total_touches,
        "total_lines_modified": total_lines,
        "per_file": per_file,
    }


def _compute_file_ast_metrics(repo_path: Path) -> dict[str, dict[str, Any]]:
    """Compute per-file AST blast radius, function count, and branch count."""
    graph, _ = build_call_graph(repo_path)

    file_nodes: dict[str, list[str]] = defaultdict(list)
    for node_id in graph.nodes:
        rel_file = node_id.split("::", 1)[0]
        file_nodes[rel_file].append(node_id)

    metrics: dict[str, dict[str, Any]] = {}
    for rel_file, nodes in file_nodes.items():
        upstream_callers: set[str] = set()
        for node_id in nodes:
            upstream_callers.update(get_blast_radius(graph, node_id))

        branch_count = 0
        file_path = repo_path / rel_file
        if file_path.is_file():
            try:
                tree = ast.parse(file_path.read_text(encoding="utf-8"))
                branch_count = sum(
                    1 for node in ast.walk(tree) if isinstance(node, BRANCH_NODE_TYPES)
                )
            except (OSError, UnicodeDecodeError, SyntaxError):
                branch_count = 0

        metrics[rel_file] = {
            "upstream_callers": upstream_callers,
            "function_count": len(nodes),
            "cyclomatic_branches": branch_count,
        }

    return metrics


def _augment_synthetic_commits(df: pd.DataFrame, target_rows: int = SYNTHETIC_TARGET_ROWS) -> pd.DataFrame:
    """Augment small commit histories with synthetic rows modeled on observed distributions."""
    rng = np.random.default_rng(42)
    n_needed = max(0, target_rows - len(df))
    if n_needed == 0:
        return df

    def _sample_count(col: str, default_mean: float, low: int = 0) -> np.ndarray:
        if df.empty or col not in df:
            mean = default_mean
        else:
            mean = max(float(df[col].mean()), default_mean * 0.5)
        samples = rng.poisson(lam=max(mean, 0.5), size=n_needed)
        return np.clip(samples, low, None)

    lines_added = _sample_count("lines_added", default_mean=45.0, low=1)
    lines_deleted = _sample_count("lines_deleted", default_mean=18.0, low=0)
    files_touched = _sample_count("files_touched", default_mean=2.0, low=1)
    historical_churn = _sample_count("historical_file_churn", default_mean=4.0, low=0)
    ast_blast_radius = _sample_count("ast_blast_radius", default_mean=5.0, low=0)
    function_count = _sample_count("function_count", default_mean=6.0, low=1)
    cyclomatic_branches = _sample_count("cyclomatic_branches", default_mean=8.0, low=0)

    # Center logit around observed medians/means so both classes (0 and 1) are well represented.
    z_blast = (ast_blast_radius - np.mean(ast_blast_radius)) / (np.std(ast_blast_radius) + 1e-6)
    z_churn = (historical_churn - np.mean(historical_churn)) / (np.std(historical_churn) + 1e-6)
    z_branch = (cyclomatic_branches - np.mean(cyclomatic_branches)) / (np.std(cyclomatic_branches) + 1e-6)
    z_diff = ((lines_added + lines_deleted) - np.mean(lines_added + lines_deleted)) / (
        np.std(lines_added + lines_deleted) + 1e-6
    )
    z_files = (files_touched - np.mean(files_touched)) / (np.std(files_touched) + 1e-6)

    risk_logit = (
        -0.4
        + 1.1 * z_blast
        + 0.9 * z_churn
        + 0.7 * z_branch
        + 0.6 * z_diff
        + 0.4 * z_files
    )
    probs = 1.0 / (1.0 + np.exp(-np.clip(risk_logit, -10.0, 10.0)))
    is_bug_fix = (rng.random(n_needed) < probs).astype(int)

    synthetic_df = pd.DataFrame(
        {
            "commit_hash": [f"synthetic_{i:04d}" for i in range(n_needed)],
            "subject": [
                "fix: synthetic regression patch" if y == 1 else "feat: synthetic module update"
                for y in is_bug_fix
            ],
            "lines_added": lines_added,
            "lines_deleted": lines_deleted,
            "files_touched": files_touched,
            "historical_file_churn": historical_churn,
            "ast_blast_radius": ast_blast_radius,
            "function_count": function_count,
            "cyclomatic_branches": cyclomatic_branches,
            "is_bug_fix": is_bug_fix,
            "is_synthetic": True,
        }
    )

    if df.empty:
        return synthetic_df

    real_df = df.copy()
    real_df["is_synthetic"] = False
    return pd.concat([real_df, synthetic_df], ignore_index=True)


def build_feature_dataset(repo_path: str | Path) -> tuple[pd.DataFrame, int]:
    """Fuse mined Git history with AST blast-radius and complexity metrics."""
    root = Path(repo_path).resolve()
    commits = mine_git_history(root)
    file_metrics = _compute_file_ast_metrics(root)

    rows: list[dict[str, Any]] = []
    for commit in commits:
        combined_callers: set[str] = set()
        func_count = 0
        branch_count = 0

        for rel_file in commit["touched_py_files"]:
            meta = file_metrics.get(rel_file)
            if meta:
                combined_callers.update(meta["upstream_callers"])
                func_count += meta["function_count"]
                branch_count += meta["cyclomatic_branches"]

        rows.append(
            {
                "commit_hash": commit["commit_hash"],
                "subject": commit["subject"],
                "lines_added": commit["lines_added"],
                "lines_deleted": commit["lines_deleted"],
                "files_touched": commit["files_touched"],
                "historical_file_churn": commit["historical_file_churn"],
                "ast_blast_radius": len(combined_callers),
                "function_count": func_count,
                "cyclomatic_branches": branch_count,
                "is_bug_fix": commit["is_bug_fix"],
                "is_synthetic": False,
            }
        )

    df = pd.DataFrame(rows)
    real_commit_count = len(df)
    if real_commit_count < MIN_REAL_COMMITS:
        df = _augment_synthetic_commits(df, target_rows=SYNTHETIC_TARGET_ROWS)

    return df, real_commit_count


def _extract_positive_shap_row(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions to a 1D array for class 1 (risk)."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
        return arr[0] if arr.ndim > 1 else arr

    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[0, :, 1]
    if arr.ndim == 2:
        return arr[0]
    return arr


def _format_shap_reason(feature: str, value: float, pct_delta: float) -> str:
    """Format a single SHAP feature contribution into a human-readable explanation."""
    sign = "+" if pct_delta >= 0 else "-"
    magnitude = abs(pct_delta)
    level = "high" if pct_delta >= 0 else "low"
    int_val = int(round(value))

    descriptions = {
        "ast_blast_radius": f"{level} AST blast radius ({int_val} upstream callers)",
        "historical_file_churn": f"{level} historical file churn ({int_val} past changes)",
        "cyclomatic_branches": f"{level} cyclomatic complexity ({int_val} control branches)",
        "lines_added": f"{level} lines added ({int_val} lines)",
        "lines_deleted": f"{level} lines deleted ({int_val} lines)",
        "files_touched": f"{level} files touched ({int_val} .py files)",
        "function_count": f"{level} function density ({int_val} functions)",
    }
    detail = descriptions.get(feature, f"{feature}={int_val}")
    return f"{sign}{magnitude:.1f}% risk: {detail}"


def explain_commit_risk_detailed(
    model: lgb.LGBMClassifier,
    sample_features: pd.DataFrame,
    top_k: int = 3,
) -> dict[str, Any]:
    """Score a single commit row (0-100%) and return full SHAP score breakdown."""
    row_df = sample_features[FEATURE_COLUMNS].iloc[[0]]
    risk_prob = float(model.predict_proba(row_df)[0, 1]) * 100.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(row_df)
    shap_row = _extract_positive_shap_row(raw_shap)

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        base_log_odds = float(expected[1] if len(expected) > 1 else expected[0])
    else:
        base_log_odds = float(expected)

    base_prob = (1.0 / (1.0 + np.exp(-base_log_odds))) * 100.0
    total_shap = float(np.sum(shap_row))
    prob_shift = risk_prob - base_prob

    # Scale log-odds SHAP values proportionally so factors sum to the probability shift.
    if abs(total_shap) > 1e-9:
        scale = prob_shift / total_shap
        pct_contributions = shap_row * scale
    else:
        pct_contributions = shap_row * 10.0

    labels = {
        "ast_blast_radius": "AST Blast Radius",
        "historical_file_churn": "Historical File Churn",
        "cyclomatic_branches": "Cyclomatic Complexity",
        "lines_added": "Lines Added",
        "lines_deleted": "Lines Deleted",
        "files_touched": "Files Touched",
        "function_count": "Function Density",
    }

    ranked_indices = np.argsort(np.abs(pct_contributions))[::-1]
    factors = [
        {
            "feature": FEATURE_COLUMNS[idx],
            "label": labels.get(FEATURE_COLUMNS[idx], FEATURE_COLUMNS[idx]),
            "value": int(round(float(row_df.iloc[0, idx]))),
            "impact_pct": round(float(pct_contributions[idx]), 1),
        }
        for idx in ranked_indices
    ]

    reasons = [
        _format_shap_reason(
            FEATURE_COLUMNS[idx],
            float(row_df.iloc[0, idx]),
            float(pct_contributions[idx]),
        )
        for idx in ranked_indices[:top_k]
    ]

    return {
        "base_risk_pct": round(base_prob, 1),
        "final_risk_pct": round(risk_prob, 1),
        "reasons": reasons,
        "factors": factors,
    }


def explain_commit_risk(
    model: lgb.LGBMClassifier,
    sample_features: pd.DataFrame,
    top_k: int = 3,
) -> tuple[float, list[str]]:
    """Score a single commit row (0-100%) and return its top_k SHAP-based reasons."""
    detailed = explain_commit_risk_detailed(model, sample_features, top_k=top_k)
    return detailed["final_risk_pct"], detailed["reasons"]


def train_and_score(
    df: pd.DataFrame,
    sample_row: pd.DataFrame | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Train LGBMClassifier, evaluate metrics, save model, and score a sample commit."""
    X = df[FEATURE_COLUMNS]
    y = df["is_bug_fix"].astype(int)

    stratify_target = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target,
    )

    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=5,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    val_preds = model.predict(X_val)
    val_probs = model.predict_proba(X_val)[:, 1]
    accuracy = float(accuracy_score(y_val, val_preds))
    roc_auc = float(roc_auc_score(y_val, val_probs)) if y_val.nunique() > 1 else float("nan")

    saved_path = Path(model_path)
    joblib.dump(model, saved_path)

    target_sample = sample_row if sample_row is not None else X_val.iloc[[0]]
    detailed = explain_commit_risk_detailed(model, target_sample, top_k=3)

    return {
        "model": model,
        "model_path": str(saved_path.resolve()),
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "risk_score": detailed["final_risk_pct"],
        "reasons": detailed["reasons"],
        "score_breakdown": detailed,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mine Git + AST features, train LightGBM PR risk model, and explain predictions with SHAP."
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Path to the target Git repository (default: current directory).",
    )
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    repo_path = Path(args.repo).resolve()

    try:
        df, real_count = build_feature_dataset(repo_path)
    except (NotADirectoryError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    real_rows = df[~df["is_synthetic"]] if "is_synthetic" in df else df
    sample_row = real_rows.iloc[[-1]] if not real_rows.empty else df.iloc[[0]]
    sample_subject = str(sample_row.iloc[0].get("subject", "N/A"))
    sample_hash = str(sample_row.iloc[0].get("commit_hash", "N/A"))[:7]

    results = train_and_score(df, sample_row=sample_row)

    print(f"Repository       : {repo_path}")
    print(f"Real .py commits : {real_count}")
    if real_count < MIN_REAL_COMMITS:
        print(
            f"Augmented rows   : {len(df) - real_count} synthetic commits added "
            f"(total: {len(df)} rows)"
        )
    print(f"Validation Acc   : {results['accuracy']:.4f}")
    auc_str = f"{results['roc_auc']:.4f}" if not np.isnan(results["roc_auc"]) else "N/A"
    print(f"Validation AUC   : {auc_str}")
    print(f"Saved model      : {results['model_path']}")

    print(f"\nSample Risk Prediction (commit {sample_hash}: {sample_subject})")
    print(f"Predicted Bug/Regression Risk: {results['risk_score']:.1f}%")
    print("Top 3 SHAP Risk Drivers:")
    for rank, reason in enumerate(results["reasons"], start=1):
        print(f"  {rank}. {reason}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
