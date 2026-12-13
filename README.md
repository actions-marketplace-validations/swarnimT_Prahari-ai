<div align="center">

![Prahari AI Banner](assets/banner.svg)

<h3>Deterministic-First AST Blast-Radius Engine, LightGBM + SHAP Risk Scorer, and Threshold-Gated NVIDIA NIM Pytest Generator</h3>

[Architecture](#architecture) • [Benchmarks](#benchmarks) • [GitHub Action](#github-action) • [MCP Server](#mcp-server) • [Quickstart](#quickstart)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-Surgical%20Fallback-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![MCP Server](https://img.shields.io/badge/MCP-Streamable%20HTTP%20%2B%20stdio-000000?style=for-the-badge)](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai)
[![GitHub Action](https://img.shields.io/badge/GitHub%20Action-PR%20Guardian-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](.github/workflows/prahari.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

[![Prahari AI MCP connector](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai/badges/score.svg)](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai)

</div>

---

## Why Hybrid Beats Raw LLM Wrappers

Most AI PR reviewers forward every diff straight to a frontier LLM—burning tokens on harmless refactors, missing cross-module callers, and occasionally generating broken tests. Prahari AI flips that model: **deterministic static analysis and classical ML handle 100% of PRs first**, waking up NVIDIA NIM **only** when regression risk crosses **70%**, and executing every generated test in a `pytest` subprocess before surfacing it.

| Capability | Raw LLM PR Bots | Static-Only Linters | **Prahari AI (Hybrid v2)** |
| :--- | :--- | :--- | :--- |
| **Cost per PR** | High (LLM invoked on every commit) | \$0 (rule-based) | **\$0 for `<70%` risk**; LLM gated to high-risk PRs |
| **False-Positive Noise** | High (diff-only prose guesses) | Medium (style/lint noise) | **0.0% FPR** on curated benchmark (`ROC-AUC 0.96`) |
| **Hallucinated / Broken Tests** | Unvalidated code snippets | None | **Subprocess `pytest` validated** + 1-shot self-heal |
| **Structural Call-Graph Reach** | Blind beyond diff context | Single-file AST rules | **Transitive `nx.ancestors` graph** + edge confidence (`high`/`med`/`low`) |
| **Explainability** | Generic natural-language text | Rule IDs | **SHAP feature breakdown** + hop-level **Mermaid** graph |

---

<a id="architecture"></a>
## Visual System Architecture

```mermaid
flowchart LR
    A["Git Diff + Target Repo"] --> B["AST Call Graph + Edge Confidence<br/>(ast_graph.py)"]
    B --> C["30-Commit Git Churn + LightGBM & SHAP<br/>(risk_engine.py)"]
    C --> D{"Risk Threshold Gate<br/>(>= 70%?)"}
    D -->|"< 70% Risk (0 LLM Tokens)"| E["Fast Deterministic Report"]
    D -->|">= 70% Risk"| F["NVIDIA NIM Pytest + Subprocess Self-Heal<br/>(nim_agent.py)"]
    E --> G["Sticky PR Comment (ci_pr_check.py)<br/>& MCP Server (mcp_server.py / api.py)"]
    F --> G
```

---

## Live PR Comment Preview

On every Pull Request, Prahari AI posts or updates a single sticky comment containing the SHAP risk breakdown, a changed-function explainability table, a confidence-coded Mermaid blast-radius graph (`-->` for high-confidence AST calls, `-.->` for attribute/dynamic calls), and validated `pytest` edge-case tests when triggered:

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

</details>

---

<a id="benchmarks"></a>
## Verified Benchmark Results

Evaluated via [`benchmark.py`](benchmark.py) (saved to [`benchmark_results.json`](benchmark_results.json)) across 10 curated multi-module PR scenarios (core signature edits, high-churn parser refactors, auth validator changes, and deep transitive callers vs. leaf/docstring/test-only edits):

| Metric | Result |
| :--- | :---: |
| **Scenarios Evaluated** | `10` |
| **Precision** | **`1.0000`** (`100%`) |
| **Recall** | **`0.6000`** |
| **F1-Score** | **`0.7500`** |
| **ROC-AUC** | **`0.9600`** |
| **False Positive Rate** | **`0.0000`** (`0%`) |
| **Average Latency** | **`135.99 ms`** |

Run the benchmark locally (curated suite or your own Git repo):
```bash
python benchmark.py
python benchmark.py --repo /path/to/repo --commits 50
```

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

- `NVIDIA_API_KEY` is optional: if omitted, full AST + LightGBM + SHAP analysis still runs and falls back cleanly when risk `>= 70%`.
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
python nim_agent.py                                                         # Threshold-gated NIM + pytest validator
python ci_pr_check.py --repo . --base-ref origin/main --output prahari_report.md
python benchmark.py                                                         # Historical regression benchmark
uvicorn api:app --reload                                                    # REST + /mcp Streamable HTTP gateway
uvicorn app:app --reload                                                    # Mission Control UI (http://127.0.0.1:8000)
```
