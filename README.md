<div align="center">

![Prahari AI Banner](assets/banner.svg)

<h3>Hybrid Static + ML PR Blast-Radius Pipeline &amp; Sandboxed Pytest Generator</h3>

[Architecture](#architecture) • [Benchmarks](#benchmarks) • [Known Limitations](#known-limitations) • [GitHub Action](#github-action) • [MCP Server](#mcp-server) • [Quickstart](#quickstart)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-Gated%20%3E%3D50%25-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![MCP Server](https://img.shields.io/badge/MCP-Streamable%20HTTP%20%2B%20stdio-000000?style=for-the-badge)](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai)
[![GitHub Action](https://img.shields.io/badge/GitHub%20Action-PR%20Guardian-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](.github/workflows/prahari.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

[![Prahari AI MCP connector](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai/badges/score.svg)](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai)
[![mcptry](https://mcptry.com/badge/io.github.swarnimT/prahari-ai)](https://mcptry.com/servers/io.github.swarnimT/prahari-ai)

</div>

---

## Hybrid Static + ML Pipeline

Prahari AI is a **Hybrid Static + ML Pipeline** for Python Pull Requests:
1. **Static AST Call-Graph & Edge Confidence (`ast_graph.py`)**: Parses Python ASTs into a directed NetworkX graph, classifies call edges (`high` direct/imported, `medium` attribute calls, `low` dynamic `getattr`/`eval`/`exec`/`importlib`), and computes hop-by-hop upstream callers (`nx.ancestors`).
2. **Git Churn + LightGBM & SHAP Scorer (`risk_engine.py`)**: Mines `git log --numstat` history (including 30-commit recent file churn), fuses it with AST blast radius and cyclomatic branch counts, and outputs a calibrated regression risk score (`0–100%`) with `shap.TreeExplainer` feature attributions.
3. **Threshold-Gated NVIDIA NIM + Sandboxed Pytest Validator (`nim_agent.py`)**: When risk crosses `DEFAULT_RISK_THRESHOLD_PCT` (**50%**), invokes a single-model NVIDIA NIM call (`nvidia/nemotron-3.5-lightning-30b-a3b` or configured `NVIDIA_NIM_MODEL`), executes the generated `pytest` suite in a secret-stripped temporary sandbox (with POSIX CPU/memory limits), runs 1-shot self-heal on collection/syntax crashes, and verifies test effectiveness with an AST fault-injection mutant-kill check.

---

## Capability Comparison

| Capability | Raw LLM PR Bots | Static-Only Linters | **Prahari AI (v2.1)** |
| :--- | :---: | :---: | :---: |
| **AST Call-Graph Blast Radius & Edge Confidence** | ❌ Diff-only context | ⚠️ Single-file rules | ✅ Transitive `nx.ancestors` + `high`/`medium`/`low` edge confidence |
| **SHAP Score Explainability** | ❌ Uncalibrated prose | ❌ Rule IDs only | ✅ Quantitative `TreeExplainer` breakdown + hop-level table |
| **Threshold-Gated Pytest Generation** | ❌ Runs LLM on every PR | ❌ No test synthesis | ✅ Skips `< 50%` risk (`0` tokens); invokes NIM at `>= 50%` |
| **Subprocess Secret Sandboxing & AST Mutant-Kill Check** | ❌ Unvalidated snippets | ❌ N/A | ✅ Env-sanitized sandbox + 1-shot self-heal + AST mutant check |
| **Native MCP Server (`/mcp` + `stdio`)** | ⚠️ Varies | ❌ Rarely | ✅ Official `FastMCP` tools, resource, and prompt |

---

<a id="architecture"></a>
## Visual System Architecture

```mermaid
flowchart LR
    A["Git Diff + Target Repo"] --> B["AST Call Graph + Edge Confidence<br/>(ast_graph.py)"]
    B --> C["30-Commit Git Churn + LightGBM & SHAP<br/>(risk_engine.py)"]
    C --> D{"Risk Threshold Gate<br/>(>= 50%?)"}
    D -->|"< 50% Risk (0 LLM Tokens)"| E["Fast Deterministic Report"]
    D -->|">= 50% Risk"| F["NVIDIA NIM Pytest + Sandbox & Mutant-Kill<br/>(nim_agent.py)"]
    E --> G["Sticky PR Comment (ci_pr_check.py)<br/>& MCP Server (mcp_server.py / api.py)"]
    F --> G
```

---

## Live PR Comment Preview

On every Pull Request, `ci_pr_check.py` posts or updates a single sticky comment containing the SHAP risk breakdown, a changed-function explainability table, a confidence-coded Mermaid blast-radius graph (`-->` for high-confidence AST calls, `-.->` for attribute/dynamic calls), and a mutation-checked `pytest` suite when `risk >= 50%`:

<details>
<summary><strong>Preview: High-Risk PR Comment Output (74.2% Risk)</strong></summary>

> **Status:** 🔴 HIGH RISK — SURGICAL TESTS GENERATED

| Metric | Value |
| :--- | :--- |
| **Regression Risk Score** | **74.2%** |
| **Files Changed (`.py`)** | 1 |
| **Upstream Callers Impacted** | 3 (2 direct, 1 transitive) • `1` high-conf / `2` uncertain |
| **Total Analysis Latency** | 85.0 ms |
| **LLM Tokens Used** | Invoked `nvidia/nemotron-3.5-lightning-30b-a3b` (live) |

**Risk-Score Explainability (SHAP Breakdown)**
- **Base Model Risk:** `21.0%` → **Final Score:** `74.2%`
- **AST Blast Radius** (`3`): `+28.5%`
- **Historical File Churn** (`12`): `+24.7%`
- **Recent 30-Commit Git Churn:** `12` commit touches (`184` lines modified)

| Changed Function | Direct (1-hop) | Transitive (2+ hops) | Max Depth | Confidence | Blast Share | Top Impacted Callers |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `core.py::core_fn` | 2 | 1 | 2 | 1 high / 2 unc. | 100.0% | `service.py::call_via_attr`, `service.py::call_via_getattr`, `service.py::run` |

```mermaid
flowchart LR
    classDef changed fill:#DC2626,stroke:#FCA5A5,color:#FFFFFF,stroke-width:2px;
    classDef direct fill:#F59E0B,stroke:#FDE68A,color:#111827,stroke-width:1.5px;
    classDef transitive fill:#3B82F6,stroke:#93C5FD,color:#FFFFFF,stroke-width:1px;
    N0["service.py::call_via_getattr"]
    N1["core.py::core_fn"]
    N2["service.py::run"]
    N3["service.py::call_via_attr"]
    N0 -.-> N1
    N2 --> N1
    N3 -.-> N2
    class N1 changed;
    class N0,N2 direct;
    class N3 transitive;
```
*Solid arrows (`-->`) = high-confidence AST calls; dashed arrows (`-.->`) = medium/low-confidence attribute or dynamic calls.*

**Mutation Check:** 🟢 Killed (Catches Injected Fault)

</details>

---

<a id="benchmarks"></a>
## Benchmark & Training Data Methodology

Evaluated via [`benchmark.py`](benchmark.py) (saved to [`benchmark_results.json`](benchmark_results.json)) at `DEFAULT_RISK_THRESHOLD_PCT = 50.0%` across **30 curated multi-module PR scenarios** (15 regression-inducing across signature edits, high-churn hotfixes, deep transitive callers, and `getattr` dynamic dispatch; 15 safe across leaf helpers, docstrings, type hints, and test-only diffs), compared against a **Lines-of-Code (LOC) diff-size baseline** (`lines_added + lines_deleted >= 30`):

| Metric | Prahari AI (`threshold=50.0%`) | LOC Diff-Size Baseline (`>= 30 lines`) |
| :--- | :---: | :---: |
| **Scenarios Evaluated** | `30` (`TP=11, FP=0, TN=15, FN=4`) | `30` |
| **Precision** | **`1.0000`** | `0.3750` |
| **Recall** | **`0.7333`** | `0.4000` |
| **F1-Score** | **`0.8462`** | `0.3871` |
| **ROC-AUC** | **`0.9356`** | `0.4089` (**`+0.5267` lift**) |
| **False Positive Rate** | **`0.0000`** | `0.6667` |
| **False Negative Rate** | **`0.2667`** | `0.6000` |
| **Precision@5** | **`1.0000`** | `0.4000` |
| **Average Latency** | **`107.82 ms`** | — |

- **False-Negative Transparency**: On the 30 synthetic scenarios, Prahari AI had a `26.67%` false-negative rate (`4` missed regressions on lower-churn / narrower-blast-radius edits) while achieving `0.0000` false positives.
- **Self-Repo Historical Check**: Running stratified cross-validation on this repository's `13` real commits (augmented with synthetic rows due to `< 30` commits) yields `ROC-AUC = 0.5712` vs. LOC `0.6008` (`Precision@5 = 0.6000` vs. LOC `0.8000`)—expected for a brand-new repository where most commits are initial feature additions.
- **How LightGBM Trains**: `risk_engine.py` trains `LGBMClassifier` on local repository `git log --numstat` history using commit-message/churn heuristics (`fix`, `bug`, `hotfix`, `patch`, `error`) as **weak-supervision labels** (augmenting repositories with `< 30` commits) rather than post-merge production incident logs.

```bash
python benchmark.py                           # Run 30-scenario suite + self-repo check
python benchmark.py --self-repo               # Benchmark real commits in this repo
python benchmark.py --repo /path/to/repo --commits 50
```

---

<a id="known-limitations"></a>
## Known Limitations

1. **Python-Only AST Analysis**: Built on Python's standard `ast` module; multi-language support is out of scope for v2.
2. **Dynamic Dispatch & Runtime Reflection**: Calls via `getattr`, `eval`, `exec`, monkey-patching, or dynamic dependency injection are flagged as low-confidence dashed edges (`-.->`) rather than statically resolved.
3. **Heuristic Training Labels**: Commit-message keywords are weak-supervision proxies for regression risk, not ground-truth production incident telemetry.
4. **Process-Level Sandboxing vs. Full Container Isolation**: Generated `pytest` runs in a secret-stripped temporary directory with POSIX CPU/memory limits (`RLIMIT_CPU=10s`, `RLIMIT_AS=512MB`) rather than a full Docker/gVisor microVM.

---

<a id="github-action"></a>
## GitHub Action (30-Second CI/CD Setup)

Add `.github/workflows/prahari.yml` to any Python repository—no Python files to copy:

```yaml
name: Prahari AI Review
on:
  pull_request:
    types: [opened, synchronize, reopened]
permissions:
  pull-requests: write
  contents: read
jobs:
  review:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 50
      - uses: swarnimT/Prahari-ai@main
        with:
          nvidia-api-key: ${{ secrets.NVIDIA_API_KEY }}
```

- `NVIDIA_API_KEY` is optional: if omitted, full AST + LightGBM + SHAP analysis still runs and uses the offline surgical test fallback when `risk >= 50%`.
- `thollander/actions-comment-pull-request@v3` (`comment-tag: prahari-ai-report`) updates a single sticky PR comment on every push.

---

<a id="mcp-server"></a>
## MCP Server (Gemini CLI, Claude Desktop & Docker)

- **Live Remote MCP Endpoint:** `https://prahari-ai-zkxe.onrender.com/mcp`
- **Glama Connector Inspector:** [glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai)

**Exposed MCP Capabilities ([`mcp_server.py`](mcp_server.py)):**
- **Tools:** `analyze_pr_regression_risk`, `generate_regression_pytests`
- **Resource:** `prahari://docs/architecture`
- **Prompt:** `pr_risk_review_prompt`

**Gemini CLI:**
```bash
gemini mcp add --transport http prahari-ai https://prahari-ai-zkxe.onrender.com/mcp
```

**`~/.gemini/settings.json`:**
```json
{
  "mcpServers": {
    "prahari-ai": {
      "httpUrl": "https://prahari-ai-zkxe.onrender.com/mcp"
    }
  }
}
```

**Claude Desktop (`stdio`):**
```json
{
  "mcpServers": {
    "prahari-ai": {
      "command": "python",
      "args": ["/absolute/path/to/Prahari-ai/mcp_server.py"],
      "env": {
        "NVIDIA_API_KEY": "nvapi-your-optional-key"
      }
    }
  }
}
```

**Docker (Sandboxed `stdio` MCP):**
```bash
docker build -t prahari-ai-mcp .
docker run -i --rm -e NVIDIA_API_KEY=nvapi-your-optional-key prahari-ai-mcp
```

---

<a id="quickstart"></a>
## Local CLI, REST API & Mission Control UI

```bash
git clone https://github.com/swarnimT/Prahari-ai.git
cd Prahari-ai
python -m venv venv
.\venv\Scripts\Activate.ps1   # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

```bash
python ast_graph.py .                                                       # AST call graph & #1 blast radius
python risk_engine.py --repo .                                              # LightGBM + SHAP risk scorer
python nim_agent.py                                                         # Threshold-gated NIM + sandboxed pytest validator
python ci_pr_check.py --repo . --base-ref origin/main --output prahari_report.md
python benchmark.py                                                         # 30-scenario + LOC baseline benchmark
uvicorn api:app --reload                                                    # REST + /mcp Streamable HTTP gateway
uvicorn app:app --reload                                                    # Mission Control UI (http://127.0.0.1:8000)
```
