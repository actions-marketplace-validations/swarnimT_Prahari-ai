# 🛡️ Prahari AI — Deterministic PR Blast-Radius & Regression Risk Predictor

> **Deterministic-First, Surgical LLM Fallback.**  
> Prahari AI maps Python call-graph blast radii with static AST analysis, scores regression risk with LightGBM + SHAP in milliseconds, and wakes up an LLM **only** when risk crosses **70%**.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-FF0051?style=for-the-badge)](https://shap.readthedocs.io/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-Surgical%20Fallback-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Mission%20Control-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

---

## Use with Gemini CLI & AI Agents (Remote MCP)

Connect any MCP-compatible AI agent or **Gemini CLI** directly to Prahari AI's live remote Streamable HTTP MCP server—no local setup required:

- **Live Remote MCP Endpoint:** `https://prahari-ai-zkxe.onrender.com/mcp`

### 1. Add via Gemini CLI
```bash
gemini mcp add --transport http prahari-ai https://prahari-ai-zkxe.onrender.com/mcp
```

### 2. Or Configure `~/.gemini/settings.json`
```json
{
  "mcpServers": {
    "prahari-ai": {
      "httpUrl": "https://prahari-ai-zkxe.onrender.com/mcp"
    }
  }
}
```

### 3. Example Prompts in Gemini CLI
Once connected, natural-language requests automatically discover and invoke `analyze_pr`:
- *"Check the blast radius of my Python PR and generate pytest tests."*
- *"Analyze the regression risk of `https://github.com/swarnimT/Prahari-ai.git` if I modify `ast_graph.py`."*
- *"Which upstream callers are impacted by this Python diff, and what are the top SHAP risk drivers?"*

---

## Why Prahari AI?

### The Problem with "LLM-Wrapper" PR Bots
Most AI code-review bots send every Pull Request diff straight to a frontier LLM. That approach is:
- **Token-wasteful & slow**: Routine refactors and low-risk edits burn LLM tokens and seconds of latency.
- **Blind to repository topology**: Diff-only prompts miss transitive upstream callers that silently break across modules.
- **Unexplainable**: Generic prose comments offer no calibrated risk probability or quantitative feature attribution.

### The Prahari AI Solution
Prahari AI flips the architecture to **Deterministic-First, Surgical LLM Fallback**:
1. **Static AST + NetworkX Call Graph (`ast_graph.py`)**: Parses every `.py` file in the repository to build a directed call graph (`caller -> callee`) and compute exact transitive upstream callers (`nx.ancestors`) in milliseconds.
2. **Git Churn + LightGBM & SHAP Scorer (`risk_engine.py`)**: Mines `git log --numstat` history (lines added/deleted, files touched, historical file churn, bug-fix labels), fuses it with AST blast radius and cyclomatic branch counts (`if`, `for`, `while`, `try`, `except`), and predicts regression risk (`0–100%`) with top-3 `shap.TreeExplainer` reasons.
3. **Threshold-Gated NVIDIA NIM Guard (`nim_agent.py`)**:
   - **Risk `< 70%`**: Immediately skips LLM inference in `<1 ms` (`0` tokens spent).
   - **Risk `>= 70%`**: Invokes NVIDIA NIM (`qwen/qwen2.5-coder-32b-instruct` by default, configurable via `NVIDIA_NIM_MODEL`) to generate a 2-sentence blast-radius root-cause warning and runnable `pytest` edge-case unit tests targeting the exact impacted callers and SHAP drivers (with a graceful offline fallback if `NVIDIA_API_KEY` is missing or unauthorized).

---

## System Architecture

```mermaid
flowchart LR
    A["Git Diff + Target Repo"] --> B["Stage 1: Python AST & NetworkX Graph<br/>(ast_graph.py)"]
    B --> C["Stage 2: Git Churn Miner + LightGBM & SHAP<br/>(risk_engine.py)"]
    C --> D{"Risk Gatekeeper<br/>(Threshold: 70%)"}
    D -->|"< 70% Risk (0 Tokens)"| E["Fast Approve / Deterministic Report"]
    D -->|">= 70% Risk"| F["Stage 3: NVIDIA NIM Surgical Agent<br/>(nim_agent.py)"]
    E --> G["GitHub PR Comment (ci_pr_check.py)<br/>& Mission Control UI (app.py)"]
    F --> G
```

---

## 30-Second Quickstart — Add to Any GitHub Repo (CI/CD Bot)

No Python files to copy—just drop a single workflow file (`.github/workflows/prahari.yml`) into any Python repository to run Prahari AI via `uses: swarnimT/Prahari-ai@main`:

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

- **Optional Secret**: Add `NVIDIA_API_KEY` under **Settings → Secrets and variables → Actions**. If omitted, Prahari AI still runs full AST + LightGBM + SHAP analysis and uses its built-in offline surgical test fallback when risk `>= 70%`.
- **Sticky PR Comments**: `thollander/actions-comment-pull-request@v3` (`comment-tag: prahari-ai-report`) posts or updates a single Markdown blast-radius report on every Pull Request.

---

## Local CLI & Mission Control Dashboard Setup

### 1. Clone & Install
```bash
git clone https://github.com/swarnimT/Prahari-ai.git
cd Prahari-ai

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`
Create a `.env` file in the project root:

**Option A — NVIDIA NIM Cloud (default):**
```env
NVIDIA_API_KEY=nvapi-your-key-here
NVIDIA_NIM_MODEL=qwen/qwen2.5-coder-32b-instruct
```

**Option B — Air-Gapped Local Ollama (`qwen2.5-coder:7b`):**  
`nim_agent.py` uses the OpenAI-compatible SDK (`OpenAI(base_url=..., api_key=...)`). To run completely air-gapped against a local Ollama server, set `NVIDIA_NIM_MODEL=qwen2.5-coder:7b` in `.env` and point `NVIDIA_NIM_BASE_URL` in `nim_agent.py` to `http://localhost:11434/v1` (with `NVIDIA_API_KEY=ollama`).

### 3. Run the CLI Modules
```bash
# 1. Inspect AST call graph & #1 blast-radius function
python ast_graph.py .

# 2. Mine Git history, train LightGBM, and print SHAP explanations
python risk_engine.py --repo .

# 3. Test threshold-gated NVIDIA NIM surgical fallback (32% vs 84%)
python nim_agent.py

# 4. Run full CI PR check and generate prahari_report.md
python ci_pr_check.py --repo . --base-ref origin/main --output prahari_report.md
```

### 4. Launch the Mission Control Dashboard
```bash
uvicorn app:app --reload
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser to explore:
- **4 Live KPI Cards**: Color-coded Regression Risk Score, AST Blast Radius, Deterministic Latency (`ast_ms` + `ml_ms`), and NVIDIA NIM Guard status (`SLEEPING • 0 Tokens` vs `ACTIVE • Pytest Generated`).
- **Interactive Cytoscape.js Call Graph**: Target function highlighted in **red**, impacted upstream callers in **amber**, with click-to-retarget inspection.
- **SHAP Explainability Bars & Surgical Pytest Drawer**: Feature attribution bars plus 1-click **Copy Pytest** for generated edge-case suites.

---

## Repository Structure

```text
Prahari-ai/
├── .github/
│   └── workflows/
│       └── prahari.yml        # GitHub Actions PR review workflow
├── static/
│   └── index.html             # Obsidian-dark Mission Control UI (Tailwind + Cytoscape.js)
├── app.py                     # FastAPI backend & /api/analyze orchestrator
├── ast_graph.py               # AST call-graph builder & NetworkX blast-radius analyzer
├── risk_engine.py             # Git history miner, LightGBM classifier & SHAP explainer
├── nim_agent.py               # Threshold-gated (>=70%) NVIDIA NIM surgical pytest generator
├── ci_pr_check.py             # CI/CD CLI generating GitHub-flavored Markdown PR reports
├── action.yml                 # Reusable GitHub Composite Action entrypoint
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
└── README.md
```

---

## Sample PR Comment Output (High-Risk PR)

```markdown
## 🛡️ Prahari AI — Deterministic PR Blast-Radius Report

**Status:** 🔴 HIGH RISK — SURGICAL TESTS GENERATED

| Metric | Value |
| :--- | :--- |
| **Regression Risk Score** | **84.0%** |
| **Files Changed (`.py`)** | 2 |
| **Upstream Callers Impacted** | 10 |
| **Total Analysis Latency** | 412.6 ms |
| **LLM Tokens Used** | Invoked `qwen/qwen2.5-coder-32b-instruct` (live) |

### 📊 Top SHAP Risk Drivers
- +31.4% risk: high AST blast radius (10 upstream callers)
- +18.2% risk: high historical file churn (9 past changes)
- +11.0% risk: high cyclomatic complexity (24 control branches)

### 🎯 Impacted Upstream Callers (10)
- `app.py::analyze_repository`
- `ci_pr_check.py::run_ci_check`
- `risk_engine.py::build_feature_dataset`

<details>
<summary>🧪 Surgical Pytest Edge-Case Suite</summary>

> **Root-Cause Warning:** Modifying `_resolve_target` impacts 10 upstream callers across `app.py`, `ci_pr_check.py`, and `risk_engine.py`, amplifying regression risk (+31.4% SHAP blast-radius contribution). Verify boundary candidate lists and empty-match handling before merging.

```python
import pytest

def test_resolve_target_ambiguous_candidates_returns_none():
    ...
```

</details>
```
