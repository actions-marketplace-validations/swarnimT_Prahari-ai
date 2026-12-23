"""GitHub Actions CI/CD PR reviewer CLI for Prahari AI."""

from __future__ import annotations

import argparse
import ast
import subprocess
import time
from pathlib import Path
from typing import Any

from ast_graph import CONFIDENCE_RANK, build_call_graph, get_blast_radius_details
from nim_agent import generate_surgical_pytest
from risk_engine import (
    BRANCH_NODE_TYPES,
    DEFAULT_RISK_THRESHOLD_PCT,
    build_feature_dataset,
    compute_recent_file_churn,
    train_and_score,
)

MAX_MERMAID_EDGES = 18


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


def _status_badge(
    risk_score: float,
    llm_invoked: bool,
    threshold: float = DEFAULT_RISK_THRESHOLD_PCT,
) -> str:
    if risk_score >= threshold:
        return "🔴 HIGH RISK — SURGICAL TESTS GENERATED" if llm_invoked else "🔴 HIGH RISK"
    if risk_score >= max(threshold - 15.0, 25.0):
        return "🟡 MODERATE RISK"
    return "🟢 LOW RISK"


def _build_mermaid_blast_radius(
    changed_nodes: list[str],
    direct_set: set[str],
    transitive_set: set[str],
    impacted_edges: list[tuple[str, str]],
    edge_confidence: dict[tuple[str, str], str] | None = None,
    max_edges: int = MAX_MERMAID_EDGES,
) -> list[str]:
    """Build a GitHub-renderable Mermaid flowchart highlighting changed vs. impacted callers."""
    if not changed_nodes and not impacted_edges:
        return []

    conf_map = edge_confidence or {}
    changed_set = set(changed_nodes)
    # Prioritize direct 1-hop edges into changed nodes before deeper transitive edges.
    ordered_edges = sorted(
        impacted_edges,
        key=lambda e: (0 if e[1] in changed_set else 1, e[0], e[1]),
    )
    shown_edges = ordered_edges[:max_edges]
    truncated_edges = len(ordered_edges) - len(shown_edges)

    nodes_in_diagram: list[str] = []
    seen: set[str] = set()
    for u, v in shown_edges:
        for node in (u, v):
            if node not in seen:
                seen.add(node)
                nodes_in_diagram.append(node)
    for node in changed_nodes:
        if node not in seen:
            seen.add(node)
            nodes_in_diagram.append(node)

    node_ids = {node: f"N{idx}" for idx, node in enumerate(nodes_in_diagram)}

    lines = [
        "### 🕸️ Blast-Radius Call Graph",
        "",
        "```mermaid",
        "flowchart LR",
        "    classDef changed fill:#DC2626,stroke:#FCA5A5,color:#FFFFFF,stroke-width:2px;",
        "    classDef direct fill:#F59E0B,stroke:#FDE68A,color:#111827,stroke-width:1.5px;",
        "    classDef transitive fill:#3B82F6,stroke:#93C5FD,color:#FFFFFF,stroke-width:1px;",
    ]

    for node in nodes_in_diagram:
        nid = node_ids[node]
        safe_label = node.replace('"', "'")
        lines.append(f'    {nid}["{safe_label}"]')

    has_uncertain = False
    for u, v in shown_edges:
        conf = conf_map.get((u, v), "high")
        if conf in ("medium", "low"):
            arrow = "-.->"
            has_uncertain = True
        else:
            arrow = "-->"
        lines.append(f"    {node_ids[u]} {arrow} {node_ids[v]}")

    changed_ids = [node_ids[n] for n in nodes_in_diagram if n in changed_set]
    direct_ids = [node_ids[n] for n in nodes_in_diagram if n in direct_set and n not in changed_set]
    trans_ids = [
        node_ids[n]
        for n in nodes_in_diagram
        if n in transitive_set and n not in changed_set and n not in direct_set
    ]

    if changed_ids:
        lines.append(f"    class {','.join(changed_ids)} changed;")
    if direct_ids:
        lines.append(f"    class {','.join(direct_ids)} direct;")
    if trans_ids:
        lines.append(f"    class {','.join(trans_ids)} transitive;")

    lines.append("```")
    if has_uncertain:
        lines.append(
            "*Solid arrows (`-->`) = high-confidence AST calls; "
            "dashed arrows (`-.->`) = medium/low-confidence attribute or dynamic calls.*"
        )
    if truncated_edges > 0:
        lines.append(
            f"*Showing {len(shown_edges)} of {len(ordered_edges)} impacted call edges "
            f"(+{truncated_edges} additional edges omitted for readability).*"
        )
    return lines


def build_markdown_report(
    risk_score: float,
    changed_files: list[str],
    impacted_callers: list[str],
    shap_reasons: list[str],
    total_ms: float,
    nim_result: dict[str, Any],
    *,
    score_breakdown: dict[str, Any] | None = None,
    function_breakdown: list[dict[str, Any]] | None = None,
    changed_nodes: list[str] | None = None,
    direct_callers: list[str] | None = None,
    transitive_callers: list[str] | None = None,
    high_confidence_callers: list[str] | None = None,
    uncertain_callers: list[str] | None = None,
    impacted_edges: list[tuple[str, str]] | None = None,
    edge_confidence: dict[tuple[str, str], str] | None = None,
    recent_churn: dict[str, Any] | None = None,
    threshold: float = DEFAULT_RISK_THRESHOLD_PCT,
) -> str:
    """Render a GitHub-flavored Markdown PR review report with explainability & Mermaid graph."""
    llm_invoked = bool(nim_result.get("invoked", False))
    badge = _status_badge(risk_score, llm_invoked, threshold=threshold)

    if llm_invoked:
        mode = "fallback" if nim_result.get("fallback") else "live"
        llm_status = f"Invoked `{nim_result.get('model', 'NVIDIA NIM')}` ({mode})"
    else:
        llm_status = "0 tokens (NVIDIA NIM sleeping)"

    direct_list = direct_callers or []
    transitive_list = transitive_callers or []
    high_conf_list = high_confidence_callers or []
    uncertain_list = uncertain_callers or []

    caller_summary = f"{len(impacted_callers)} ({len(direct_list)} direct, {len(transitive_list)} transitive)"
    if high_conf_list or uncertain_list:
        caller_summary += f" • `{len(high_conf_list)}` high-conf / `{len(uncertain_list)}` uncertain"

    lines = [
        "## 🛡️ Prahari AI — Deterministic PR Blast-Radius Report",
        "",
        f"**Status:** {badge}",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Regression Risk Score** | **{risk_score:.1f}%** |",
        f"| **Files Changed (`.py`)** | {len(changed_files)} |",
        f"| **Upstream Callers Impacted** | {caller_summary} |",
        f"| **Total Analysis Latency** | {total_ms:.1f} ms |",
        f"| **LLM Tokens Used** | {llm_status} |",
        "",
        "### 📊 Risk-Score Explainability (SHAP Breakdown)",
    ]

    if score_breakdown:
        base_pct = score_breakdown.get("base_risk_pct", 0.0)
        lines.append(f"- **Base Model Risk:** `{base_pct:.1f}%` → **Final Score:** `{risk_score:.1f}%`")
        for factor in score_breakdown.get("factors", [])[:5]:
            sign = "+" if factor["impact_pct"] >= 0 else ""
            lines.append(
                f"- **{factor['label']}** (`{factor['value']}`): `{sign}{factor['impact_pct']:.1f}%`"
            )
    elif shap_reasons:
        lines.extend(f"- {reason}" for reason in shap_reasons)
    else:
        lines.append("- No SHAP risk drivers available.")

    if recent_churn and recent_churn.get("total_commit_touches", 0) > 0:
        lines.append(
            f"- **Recent 30-Commit Git Churn:** `{recent_churn['total_commit_touches']}` commit touches "
            f"(`{recent_churn['total_lines_modified']}` lines modified across changed files)"
        )

    if function_breakdown:
        lines.extend(
            [
                "",
                "### 🔍 Changed Functions & Blast-Radius Breakdown",
                "",
                "| Changed Function | Direct (1-hop) | Transitive (2+ hops) | Max Depth | Confidence | Blast Share | Top Impacted Callers |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for item in function_breakdown[:15]:
            top_paths = ", ".join(f"`{c}`" for c in item["top_callers"][:3]) or "—"
            conf_label = (
                f"{item.get('high_conf_count', item['direct_count'] + item['transitive_count'])} high"
                + (f" / {item.get('uncertain_count', 0)} unc." if item.get("uncertain_count", 0) else "")
            )
            lines.append(
                f"| `{item['function_id']}` | {item['direct_count']} | {item['transitive_count']} "
                f"| {item['max_depth']} | {conf_label} | {item['blast_share_pct']:.1f}% | {top_paths} |"
            )
        if len(function_breakdown) > 15:
            lines.append(f"\n*+{len(function_breakdown) - 15} additional changed functions omitted.*")

    mermaid_lines = _build_mermaid_blast_radius(
        changed_nodes=changed_nodes or [],
        direct_set=set(direct_list),
        transitive_set=set(transitive_list),
        impacted_edges=impacted_edges or [],
        edge_confidence=edge_confidence,
    )
    if mermaid_lines:
        lines.extend(["", *mermaid_lines])

    lines.append("")
    lines.append(f"### 🎯 Impacted Upstream Callers ({len(impacted_callers)})")
    if impacted_callers:
        for caller in impacted_callers[:25]:
            hop_tag = "1-hop" if caller in set(direct_list) else "transitive"
            lines.append(f"- `{caller}` *({hop_tag})*")
        if len(impacted_callers) > 25:
            lines.append(f"- *...and {len(impacted_callers) - 25} more callers*")
    else:
        lines.append("- No upstream callers impacted by the changed `.py` files.")

    if llm_invoked:
        raw_resp = (nim_result.get("raw_response") or "").strip()
        warning = raw_resp.split("```", 1)[0].strip()
        pytest_code = (nim_result.get("pytest_code") or "").strip()

        if pytest_code:
            mutant_killed = nim_result.get("mutant_killed")
            mutation_badge = ""
            if mutant_killed is True:
                mutation_badge = "**Mutation Check:** 🟢 Killed (Catches Injected Fault)"
            elif mutant_killed is False:
                mutation_badge = "**Mutation Check:** 🟡 Survived (Weak Assertion)"

            lines.extend(
                [
                    "",
                    "<details>",
                    "<summary>🧪 Surgical Pytest Edge-Case Suite</summary>",
                    "",
                ]
            )
            if mutation_badge:
                lines.extend([mutation_badge, ""])
            if warning:
                lines.extend([f"> **Root-Cause Warning:** {warning}", ""])
            lines.extend(["```python", pytest_code, "```", "", "</details>"])
        elif warning:
            lines.extend(["", f"> **Root-Cause Warning:** {warning}"])

    lines.append("")
    return "\n".join(lines)


def run_ci_check(
    repo_path: str | Path,
    base_ref: str,
    output_path: str | Path,
    threshold: float = DEFAULT_RISK_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Execute the full deterministic + ML + NIM PR check and write Markdown output."""
    t_start = time.perf_counter()
    repo = Path(repo_path).resolve()

    changed_files, diff_text = detect_changed_py_files(repo, base_ref)
    graph, _ = build_call_graph(repo)

    changed_set = set(changed_files)
    changed_nodes = sorted(
        node_id for node_id in graph.nodes if node_id.split("::", 1)[0] in changed_set
    )

    direct_set: set[str] = set()
    transitive_set: set[str] = set()
    high_conf_set: set[str] = set()
    uncertain_set: set[str] = set()
    impacted_set: set[str] = set()
    all_edges: set[tuple[str, str]] = set()
    edge_confidence: dict[tuple[str, str], str] = {}
    per_func_details: list[dict[str, Any]] = []

    for node_id in changed_nodes:
        details = get_blast_radius_details(graph, node_id)
        direct_set.update(details["direct_callers"])
        transitive_set.update(details["transitive_callers"])
        high_conf_set.update(details["high_confidence_callers"])
        uncertain_set.update(details["uncertain_callers"])
        impacted_set.update(details["all_callers"])
        all_edges.update(details["edges"])
        for edge_meta in details["edge_details"]:
            key = (edge_meta["source"], edge_meta["target"])
            conf = edge_meta["confidence"]
            prev = edge_confidence.get(key)
            if prev is None or CONFIDENCE_RANK[conf] > CONFIDENCE_RANK[prev]:
                edge_confidence[key] = conf
        per_func_details.append(
            {
                "function_id": node_id,
                "direct_count": len(details["direct_callers"]),
                "transitive_count": len(details["transitive_callers"]),
                "high_conf_count": len(details["high_confidence_callers"]),
                "uncertain_count": len(details["uncertain_callers"]),
                "total_count": len(details["all_callers"]),
                "max_depth": details["max_depth"],
                "top_callers": details["direct_callers"] + details["transitive_callers"],
            }
        )

    # Remove nodes that are themselves direct callers from transitive_set for clean tiering.
    transitive_set -= direct_set
    uncertain_set -= high_conf_set
    impacted_callers = sorted(impacted_set)

    total_func_callers = sum(item["total_count"] for item in per_func_details)
    for item in per_func_details:
        item["blast_share_pct"] = (
            (item["total_count"] / total_func_callers) * 100.0 if total_func_callers > 0 else 0.0
        )
    per_func_details.sort(key=lambda x: (-x["total_count"], x["function_id"]))

    df, _ = build_feature_dataset(repo)
    real_rows = df[~df["is_synthetic"]] if "is_synthetic" in df else df
    sample_row = (real_rows.iloc[[-1]] if not real_rows.empty else df.iloc[[0]]).copy()

    recent_churn = compute_recent_file_churn(repo, changed_files, max_commits=30)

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
        sample_row.iloc[0, sample_row.columns.get_loc("historical_file_churn")] = max(
            int(sample_row.iloc[0]["historical_file_churn"]),
            recent_churn["total_commit_touches"],
        )
        if added_lines or deleted_lines:
            sample_row.iloc[0, sample_row.columns.get_loc("lines_added")] = max(added_lines, 1)
            sample_row.iloc[0, sample_row.columns.get_loc("lines_deleted")] = deleted_lines

    ml_results = train_and_score(df, sample_row=sample_row)
    risk_score = float(ml_results["risk_score"])
    shap_reasons: list[str] = ml_results["reasons"]
    score_breakdown: dict[str, Any] = ml_results.get("score_breakdown", {})

    target_source: str | None = None
    target_module_name = "target_module"
    if changed_files:
        primary_fp = repo / changed_files[0]
        if primary_fp.is_file():
            try:
                target_source = primary_fp.read_text(encoding="utf-8")
                target_module_name = primary_fp.stem
            except (OSError, UnicodeDecodeError):
                target_source = None

    nim_result = generate_surgical_pytest(
        risk_score=risk_score,
        diff_snippet=diff_text or f"# Changed files: {', '.join(changed_files) or 'none'}",
        impacted_callers=impacted_callers,
        shap_reasons=shap_reasons,
        threshold=threshold,
        target_source=target_source,
        target_module_name=target_module_name,
        run_tests=True,
    )

    total_ms = (time.perf_counter() - t_start) * 1000.0
    report_md = build_markdown_report(
        risk_score=risk_score,
        changed_files=changed_files,
        impacted_callers=impacted_callers,
        shap_reasons=shap_reasons,
        total_ms=total_ms,
        nim_result=nim_result,
        score_breakdown=score_breakdown,
        function_breakdown=per_func_details,
        changed_nodes=changed_nodes,
        direct_callers=sorted(direct_set),
        transitive_callers=sorted(transitive_set),
        high_confidence_callers=sorted(high_conf_set),
        uncertain_callers=sorted(uncertain_set),
        impacted_edges=sorted(all_edges),
        edge_confidence=edge_confidence,
        recent_churn=recent_churn,
        threshold=threshold,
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
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_RISK_THRESHOLD_PCT,
        help=f"Risk percentage threshold for high-risk/NIM trigger (default: {DEFAULT_RISK_THRESHOLD_PCT:g}%%)",
    )
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    summary = run_ci_check(args.repo, args.base_ref, args.output, threshold=args.threshold)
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
