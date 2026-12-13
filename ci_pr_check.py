"""GitHub Actions CI/CD PR reviewer CLI for Prahari AI."""

from __future__ import annotations

import argparse
import ast
import subprocess
import time
from pathlib import Path

from ast_graph import build_call_graph, get_blast_radius
from nim_agent import generate_surgical_pytest
from risk_engine import BRANCH_NODE_TYPES, build_feature_dataset, train_and_score


def _run_git(repo: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def detect_changed_py_files(repo: Path, base_ref: str) -> tuple[list[str], str]:
    """Detect changed .py files and diff snippet against base_ref, with fallbacks."""
    diff_range = f"{base_ref}...HEAD"
    res = _run_git(repo, ["diff", "--name-only", diff_range])
    if res.returncode != 0:
        diff_range = "HEAD~1"
        res = _run_git(repo, ["diff", "--name-only", diff_range])

    if res.returncode == 0:
        changed = [
            line.strip().replace("\\", "/")
            for line in res.stdout.splitlines()
            if line.strip().endswith(".py")
        ]
        diff_res = _run_git(repo, ["diff", diff_range, "--", *changed]) if changed else None
        diff_text = diff_res.stdout[:4000] if diff_res and diff_res.returncode == 0 else ""
        return sorted(set(changed)), diff_text

    # Single-commit fallback
    show_res = _run_git(repo, ["show", "--name-only", "--pretty=format:", "HEAD"])
    changed = [
        line.strip().replace("\\", "/")
        for line in show_res.stdout.splitlines()
        if line.strip().endswith(".py")
    ]
    return sorted(set(changed)), ""


def _count_diff_lines(diff_text: str) -> tuple[int, int]:
    added = 0
    deleted = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            deleted += 1
    return added, deleted


def _status_badge(risk_score: float, llm_invoked: bool) -> str:
    if risk_score >= 70.0:
        return "🔴 HIGH RISK — SURGICAL TESTS GENERATED" if llm_invoked else "🔴 HIGH RISK"
    if risk_score >= 40.0:
        return "🟡 MODERATE RISK"
    return "🟢 LOW RISK"


def build_markdown_report(
    risk_score: float,
    changed_files: list[str],
    impacted_callers: list[str],
    shap_reasons: list[str],
    total_ms: float,
    nim_result: dict,
) -> str:
    """Render a GitHub-flavored Markdown PR review report."""
    llm_invoked = bool(nim_result.get("invoked", False))
    badge = _status_badge(risk_score, llm_invoked)

    if llm_invoked:
        mode = "fallback" if nim_result.get("fallback") else "live"
        llm_status = f"Invoked `{nim_result.get('model', 'NVIDIA NIM')}` ({mode})"
    else:
        llm_status = "0 tokens (NVIDIA NIM sleeping)"

    lines = [
        "## 🛡️ Prahari AI — Deterministic PR Blast-Radius Report",
        "",
        f"**Status:** {badge}",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Regression Risk Score** | **{risk_score:.1f}%** |",
        f"| **Files Changed (`.py`)** | {len(changed_files)} |",
        f"| **Upstream Callers Impacted** | {len(impacted_callers)} |",
        f"| **Total Analysis Latency** | {total_ms:.1f} ms |",
        f"| **LLM Tokens Used** | {llm_status} |",
        "",
        "### 📊 Top SHAP Risk Drivers",
    ]

    if shap_reasons:
        lines.extend(f"- {reason}" for reason in shap_reasons)
    else:
        lines.append("- No SHAP risk drivers available.")

    lines.append("")
    lines.append(f"### 🎯 Impacted Upstream Callers ({len(impacted_callers)})")
    if impacted_callers:
        for caller in impacted_callers[:25]:
            lines.append(f"- `{caller}`")
        if len(impacted_callers) > 25:
            lines.append(f"- *...and {len(impacted_callers) - 25} more callers*")
    else:
        lines.append("- No upstream callers impacted by the changed `.py` files.")

    if llm_invoked:
        raw_resp = (nim_result.get("raw_response") or "").strip()
        warning = raw_resp.split("```", 1)[0].strip()
        pytest_code = (nim_result.get("pytest_code") or "").strip()

        if pytest_code:
            lines.extend(
                [
                    "",
                    "<details>",
                    "<summary>🧪 Surgical Pytest Edge-Case Suite</summary>",
                    "",
                ]
            )
            if warning:
                lines.extend([f"> **Root-Cause Warning:** {warning}", ""])
            lines.extend(["```python", pytest_code, "```", "", "</details>"])
        elif warning:
            lines.extend(["", f"> **Root-Cause Warning:** {warning}"])

    lines.append("")
    return "\n".join(lines)


def run_ci_check(repo_path: str | Path, base_ref: str, output_path: str | Path) -> dict:
    """Execute the full deterministic + ML + NIM PR check and write Markdown output."""
    t_start = time.perf_counter()
    repo = Path(repo_path).resolve()

    changed_files, diff_text = detect_changed_py_files(repo, base_ref)
    graph, _ = build_call_graph(repo)

    changed_set = set(changed_files)
    changed_nodes = [
        node_id for node_id in graph.nodes if node_id.split("::", 1)[0] in changed_set
    ]
    impacted_set: set[str] = set()
    for node_id in changed_nodes:
        impacted_set.update(get_blast_radius(graph, node_id))
    impacted_callers = sorted(impacted_set)

    df, _ = build_feature_dataset(repo)
    real_rows = df[~df["is_synthetic"]] if "is_synthetic" in df else df
    sample_row = (real_rows.iloc[[-1]] if not real_rows.empty else df.iloc[[0]]).copy()

    if changed_files:
        added_lines, deleted_lines = _count_diff_lines(diff_text)
        branch_count = 0
        for rel_file in changed_files:
            fp = repo / rel_file
            if fp.is_file():
                try:
                    tree = ast.parse(fp.read_text(encoding="utf-8"))
                    branch_count += sum(
                        1 for n in ast.walk(tree) if isinstance(n, BRANCH_NODE_TYPES)
                    )
                except (OSError, UnicodeDecodeError, SyntaxError):
                    pass

        sample_row.iloc[0, sample_row.columns.get_loc("files_touched")] = len(changed_files)
        sample_row.iloc[0, sample_row.columns.get_loc("ast_blast_radius")] = len(impacted_callers)
        sample_row.iloc[0, sample_row.columns.get_loc("function_count")] = len(changed_nodes)
        sample_row.iloc[0, sample_row.columns.get_loc("cyclomatic_branches")] = branch_count
        if added_lines or deleted_lines:
            sample_row.iloc[0, sample_row.columns.get_loc("lines_added")] = max(added_lines, 1)
            sample_row.iloc[0, sample_row.columns.get_loc("lines_deleted")] = deleted_lines

    ml_results = train_and_score(df, sample_row=sample_row)
    risk_score = float(ml_results["risk_score"])
    shap_reasons: list[str] = ml_results["reasons"]

    nim_result = generate_surgical_pytest(
        risk_score=risk_score,
        diff_snippet=diff_text or f"# Changed files: {', '.join(changed_files) or 'none'}",
        impacted_callers=impacted_callers,
        shap_reasons=shap_reasons,
        threshold=70.0,
    )

    total_ms = (time.perf_counter() - t_start) * 1000.0
    report_md = build_markdown_report(
        risk_score=risk_score,
        changed_files=changed_files,
        impacted_callers=impacted_callers,
        shap_reasons=shap_reasons,
        total_ms=total_ms,
        nim_result=nim_result,
    )

    out_file = Path(output_path)
    out_file.write_text(report_md, encoding="utf-8")

    return {
        "risk_score": risk_score,
        "changed_files": changed_files,
        "impacted_callers": impacted_callers,
        "llm_invoked": bool(nim_result.get("invoked", False)),
        "total_ms": total_ms,
        "output_path": str(out_file.resolve()),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prahari AI CI/CD Pull Request Risk Reviewer.")
    parser.add_argument("--repo", default=".", help="Path to repository (default: .)")
    parser.add_argument("--base-ref", default="origin/main", help="Base git ref (default: origin/main)")
    parser.add_argument("--output", default="prahari_report.md", help="Output Markdown path")
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    summary = run_ci_check(args.repo, args.base_ref, args.output)
    print(
        f"Prahari AI PR Check complete: risk={summary['risk_score']:.1f}%, "
        f"changed_py={len(summary['changed_files'])}, "
        f"impacted_callers={len(summary['impacted_callers'])}, "
        f"llm_invoked={summary['llm_invoked']}, "
        f"latency={summary['total_ms']:.1f}ms -> {summary['output_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
