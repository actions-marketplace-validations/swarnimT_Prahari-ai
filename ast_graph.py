"""Static AST call-graph builder and blast-radius analyzer for Python repositories."""

from __future__ import annotations

import argparse
import ast
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

SKIP_DIRS: frozenset[str] = frozenset({"venv", ".git", "__pycache__"})


def scan_python_files(target_dir: str | Path) -> list[Path]:
    """Recursively collect all .py files under target_dir, skipping ignored directories."""
    root = Path(target_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Target path is not a directory: {root}")

    py_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                py_files.append(Path(dirpath) / filename)
    return py_files


def _extract_callee_name(call_node: ast.Call) -> str | None:
    """Return the simple function/method name from an ast.Call node, if statically determinable."""
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


class _FileASTAnalyzer(ast.NodeVisitor):
    """Collect function definitions, imports, and function calls within a single Python file."""

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.definitions: list[str] = []
        self.calls: list[tuple[str, str, str | None]] = []  # (caller_id, callee_name, qualifier)
        self.imports: dict[str, str] = {}  # local_alias -> module_or_symbol_hint
        self._caller_stack: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local_name = alias.asname or alias.name.split(".")[0]
            self.imports[local_name] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        for alias in node.names:
            local_name = alias.asname or alias.name
            self.imports[local_name] = f"{module}.{alias.name}" if module else alias.name
        self.generic_visit(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        node_id = f"{self.rel_path}::{node.name}"
        self.definitions.append(node_id)
        self._caller_stack.append(node_id)
        self.generic_visit(node)
        self._caller_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        if self._caller_stack:
            callee_name = _extract_callee_name(node)
            if callee_name:
                qualifier = (
                    node.func.value.id
                    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    else None
                )
                self.calls.append((self._caller_stack[-1], callee_name, qualifier))
        self.generic_visit(node)


def _resolve_target(
    callee_name: str,
    qualifier: str | None,
    caller_file: str,
    imports: dict[str, str],
    file_defs: dict[str, dict[str, str]],
    name_index: dict[str, list[str]],
) -> str | None:
    """Resolve a call to an internal function node ID if possible."""
    # 1. Prefer an explicit imported module/symbol match when available.
    if qualifier and qualifier in imports:
        mod_path = imports[qualifier].replace(".", "/")
        for candidate in name_index.get(callee_name, []):
            candidate_file = candidate.split("::", 1)[0]
            if candidate_file.removesuffix(".py").endswith(mod_path):
                return candidate

    if not qualifier and callee_name in imports:
        imported_target = imports[callee_name]
        mod_part = imported_target.rsplit(".", 1)[0].replace(".", "/")
        for candidate in name_index.get(callee_name, []):
            candidate_file = candidate.split("::", 1)[0]
            if candidate_file.removesuffix(".py").endswith(mod_part):
                return candidate

    # 2. Match a definition in the same file (e.g. local helper or self.method()).
    local_match = file_defs.get(caller_file, {}).get(callee_name)
    if local_match:
        return local_match

    # 3. Match a unique definition across the repository.
    candidates = name_index.get(callee_name, [])
    if len(candidates) == 1:
        return candidates[0]

    return None


def build_call_graph(target_dir: str | Path) -> tuple[nx.DiGraph, int]:
    """Scan target_dir and build a directed call graph (caller -> callee) of internal functions.

    Returns:
        A tuple of (graph, files_scanned).
    """
    root = Path(target_dir).resolve()
    py_files = scan_python_files(root)

    graph = nx.DiGraph()
    file_defs: dict[str, dict[str, str]] = {}
    name_index: dict[str, list[str]] = defaultdict(list)
    file_analyzers: list[tuple[str, _FileASTAnalyzer]] = []

    for py_file in py_files:
        rel_path = py_file.relative_to(root).as_posix()
        try:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path)
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue

        analyzer = _FileASTAnalyzer(rel_path)
        analyzer.visit(tree)
        file_analyzers.append((rel_path, analyzer))

        per_file: dict[str, str] = {}
        for node_id in analyzer.definitions:
            func_name = node_id.split("::", 1)[1]
            graph.add_node(node_id, file=rel_path, name=func_name)
            per_file[func_name] = node_id
            if node_id not in name_index[func_name]:
                name_index[func_name].append(node_id)
        file_defs[rel_path] = per_file

    for rel_path, analyzer in file_analyzers:
        for caller_id, callee_name, qualifier in analyzer.calls:
            target_id = _resolve_target(
                callee_name=callee_name,
                qualifier=qualifier,
                caller_file=rel_path,
                imports=analyzer.imports,
                file_defs=file_defs,
                name_index=name_index,
            )
            if target_id and target_id != caller_id:
                graph.add_edge(caller_id, target_id)

    return graph, len(py_files)


def get_blast_radius(graph: nx.DiGraph, target_func: str) -> set[str]:
    """Return every upstream function that transitively depends on target_func."""
    if target_func not in graph:
        raise ValueError(f"Function '{target_func}' not found in call graph.")
    return nx.ancestors(graph, target_func)


def get_blast_radius_details(graph: nx.DiGraph, target_func: str) -> dict[str, Any]:
    """Return hop-by-hop upstream callers and call edges impacting target_func."""
    if target_func not in graph:
        raise ValueError(f"Function '{target_func}' not found in call graph.")

    reversed_graph = graph.reverse(copy=False)
    distances = nx.single_source_shortest_path_length(reversed_graph, target_func)
    hop_depths = {node: dist for node, dist in distances.items() if dist > 0}

    direct_callers = sorted(node for node, dist in hop_depths.items() if dist == 1)
    transitive_callers = sorted(node for node, dist in hop_depths.items() if dist >= 2)
    all_callers = sorted(hop_depths.keys())

    relevant_nodes = set(all_callers) | {target_func}
    impacted_edges = sorted(
        (u, v)
        for u, v in graph.edges
        if u in relevant_nodes and v in relevant_nodes
    )

    return {
        "target": target_func,
        "direct_callers": direct_callers,
        "transitive_callers": transitive_callers,
        "all_callers": all_callers,
        "hop_depths": hop_depths,
        "max_depth": max(hop_depths.values(), default=0),
        "edges": impacted_edges,
    }


def get_top_critical_nodes(graph: nx.DiGraph, top_n: int = 5) -> list[tuple[str, int]]:
    """Return the top_n functions ranked by upstream blast radius size (descending)."""
    if top_n <= 0:
        return []

    ranked = [
        (node, len(get_blast_radius(graph, node)))
        for node in graph.nodes
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:top_n]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze a Python repository's AST call graph and function blast radius."
    )
    parser.add_argument(
        "folder",
        type=str,
        help="Path to the target Python repository folder.",
    )
    return parser


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()

    try:
        graph, files_scanned = build_call_graph(args.folder)
    except NotADirectoryError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Target directory : {Path(args.folder).resolve()}")
    print(f"Files scanned    : {files_scanned}")
    print(f"Functions (nodes): {graph.number_of_nodes()}")
    print(f"Call links (edges): {graph.number_of_edges()}")

    top_nodes = get_top_critical_nodes(graph, top_n=5)
    print("\nTop 5 highest blast-radius functions:")
    if not top_nodes:
        print("  (No functions found.)")
        return 0

    for rank, (func_id, radius_size) in enumerate(top_nodes, start=1):
        print(f"  {rank}. {func_id} (blast radius: {radius_size})")

    most_critical_func, critical_size = top_nodes[0]
    upstream_dependents = sorted(get_blast_radius(graph, most_critical_func))

    print(f"\nBlast radius simulation for #1 critical function: {most_critical_func}")
    print(f"Total upstream functions impacted: {critical_size}")
    if upstream_dependents:
        for dep in upstream_dependents:
            print(f"  <- {dep}")
    else:
        print("  (No upstream callers depend on this function.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
