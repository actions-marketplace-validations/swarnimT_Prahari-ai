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

SKIP_DIRS: frozenset[str] = frozenset(
    {
        "venv",
        ".venv",
        "env",
        ".env",
        "site-packages",
        "dist-packages",
        ".git",
        "__pycache__",
        "node_modules",
        ".tox",
        "dist",
        "build",
    }
)


def scan_python_files(target_dir: str | Path, max_files: int | None = None) -> list[Path]:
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
                if max_files is not None and len(py_files) >= max_files:
                    return py_files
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
        # (caller_id, callee_name, qualifier, call_kind, dynamic_reason)
        self.calls: list[tuple[str, str, str | None, str, str | None]] = []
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
            caller_id = self._caller_stack[-1]
            # Detect dynamic invocations such as getattr(obj, "fn"), eval(...), exec(...), importlib.import_module(...)
            if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
                attr_arg = node.args[1]
                if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
                    self.calls.append(
                        (caller_id, attr_arg.value, None, "dynamic", "dynamic getattr() invocation")
                    )
            elif isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                self.calls.append(
                    (caller_id, node.func.id, None, "dynamic", f"dynamic {node.func.id}() invocation")
                )
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "importlib"
            ):
                self.calls.append(
                    (caller_id, "import_module", "importlib", "dynamic", "dynamic importlib.import_module()")
                )
            else:
                callee_name = _extract_callee_name(node)
                if callee_name:
                    if isinstance(node.func, ast.Attribute):
                        qualifier = node.func.value.id if isinstance(node.func.value, ast.Name) else None
                        call_kind = "attribute"
                    else:
                        qualifier = None
                        call_kind = "direct"
                    self.calls.append((caller_id, callee_name, qualifier, call_kind, None))
        self.generic_visit(node)


CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


def _resolve_target(
    callee_name: str,
    qualifier: str | None,
    call_kind: str,
    dynamic_reason: str | None,
    caller_file: str,
    imports: dict[str, str],
    file_defs: dict[str, dict[str, str]],
    name_index: dict[str, list[str]],
) -> tuple[str | None, str, str]:
    """Resolve a call to (node_id, confidence, reason) if possible."""
    # 1. Explicit imported module or symbol match.
    if qualifier and qualifier in imports:
        mod_path = imports[qualifier].replace(".", "/")
        for candidate in name_index.get(callee_name, []):
            candidate_file = candidate.split("::", 1)[0]
            if candidate_file.removesuffix(".py").endswith(mod_path):
                if call_kind == "dynamic":
                    return candidate, "low", dynamic_reason or "dynamic module call"
                return candidate, "high", "explicitly imported module call"

    if not qualifier and callee_name in imports:
        imported_target = imports[callee_name]
        mod_part = imported_target.rsplit(".", 1)[0].replace(".", "/")
        for candidate in name_index.get(callee_name, []):
            candidate_file = candidate.split("::", 1)[0]
            if candidate_file.removesuffix(".py").endswith(mod_part):
                if call_kind == "dynamic":
                    return candidate, "low", dynamic_reason or "dynamic imported symbol call"
                return candidate, "high", "explicitly imported symbol call"

    # 2. Match a definition in the same file.
    local_match = file_defs.get(caller_file, {}).get(callee_name)
    if local_match:
        if call_kind == "dynamic":
            return local_match, "low", dynamic_reason or "dynamic local symbol invocation"
        if call_kind == "attribute":
            return (
                local_match,
                "medium",
                f"attribute call '{qualifier or 'expr'}.{callee_name}()' (inferred receiver)",
            )
        return local_match, "high", "direct local function call"

    # 3. Match a unique definition across the repository.
    candidates = name_index.get(callee_name, [])
    if len(candidates) == 1:
        if call_kind == "dynamic":
            return candidates[0], "low", dynamic_reason or "dynamic repository symbol invocation"
        if call_kind == "attribute":
            return (
                candidates[0],
                "medium",
                f"attribute call '{qualifier or 'expr'}.{callee_name}()' matched to unique repo symbol",
            )
        return candidates[0], "high", "unique repository function call"

    return None, "low", "unresolved symbol reference"


def build_call_graph(
    target_dir: str | Path,
    max_files: int | None = None,
) -> tuple[nx.DiGraph, int]:
    """Scan target_dir and build a directed call graph (caller -> callee) of internal functions.

    Returns:
        A tuple of (graph, files_scanned).
    """
    root = Path(target_dir).resolve()
    py_files = scan_python_files(root, max_files=max_files)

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
        for caller_id, callee_name, qualifier, call_kind, dyn_reason in analyzer.calls:
            target_id, confidence, reason = _resolve_target(
                callee_name=callee_name,
                qualifier=qualifier,
                call_kind=call_kind,
                dynamic_reason=dyn_reason,
                caller_file=rel_path,
                imports=analyzer.imports,
                file_defs=file_defs,
                name_index=name_index,
            )
            if target_id and target_id != caller_id:
                existing = graph.get_edge_data(caller_id, target_id)
                if existing and CONFIDENCE_RANK.get(existing.get("confidence", "low"), 0) >= CONFIDENCE_RANK[confidence]:
                    continue
                graph.add_edge(caller_id, target_id, confidence=confidence, reason=reason)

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
    edge_details = [
        {
            "source": u,
            "target": v,
            "confidence": graph.edges[u, v].get("confidence", "high"),
            "reason": graph.edges[u, v].get("reason", "direct call"),
        }
        for u, v in impacted_edges
    ]

    # Classify each caller by whether it has a high-confidence path to target_func.
    high_only_graph = nx.DiGraph(
        (u, v)
        for u, v in impacted_edges
        if graph.edges[u, v].get("confidence", "high") == "high"
    )
    high_conf_set = (
        nx.ancestors(high_only_graph, target_func)
        if target_func in high_only_graph
        else set()
    )
    high_confidence_callers = sorted(n for n in all_callers if n in high_conf_set)
    uncertain_callers = sorted(n for n in all_callers if n not in high_conf_set)

    return {
        "target": target_func,
        "direct_callers": direct_callers,
        "transitive_callers": transitive_callers,
        "all_callers": all_callers,
        "high_confidence_callers": high_confidence_callers,
        "uncertain_callers": uncertain_callers,
        "hop_depths": hop_depths,
        "max_depth": max(hop_depths.values(), default=0),
        "edges": impacted_edges,
        "edge_details": edge_details,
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
