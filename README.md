# 🛡️ Prahari AI — Native MCP Server for PR Blast-Radius & Regression Risk

> **Deterministic-First, Surgical LLM Fallback.**  
> Prahari AI is a native **Model Context Protocol (MCP)** server that maps Python call-graph blast radii with static AST analysis, scores pull-request regression risk with LightGBM + SHAP in milliseconds, and wakes up NVIDIA NIM **only** when risk crosses **70%**.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![MCP Server](https://img.shields.io/badge/MCP-Official%20SDK-000000?style=for-the-badge)](https://modelcontextprotocol.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-FF0051?style=for-the-badge)](https://shap.readthedocs.io/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-Surgical%20Fallback-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20UI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
[![Prahari AI MCP connector](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai/badges/score.svg)](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai)

> **Verified Glama MCP Connector:** Inspect exposed tools, resources, and prompts—or test `https://prahari-ai-zkxe.onrender.com/mcp` live online—via [Glama's MCP Inspector](https://glama.ai/mcp/connectors/io.github.swarnimT/prahari-ai).

---

## Exposed MCP Capabilities (`mcp_server.py`)

### Tools (`tools/list`)
| Tool | Purpose | Key Parameters |
| :--- | :--- | :--- |
| **`analyze_pr_regression_risk`** | Builds the Python AST call graph (`ast_graph.py`), computes transitive upstream callers (`nx.ancestors`), and scores LightGBM + SHAP regression risk (`0–100%`). | `repo_url` (local path or GitHub URL), `changed_files`, `diff_text`, `target_function` |
| **`generate_regression_pytests`** | Threshold-gated NVIDIA NIM (`nvidia/nemotron-3.5-lightning-30b-a3b`) agent that skips `< 70%` risk in `<1ms` (`0` tokens) and generates targeted `pytest` edge-case suites for `>= 70%` risk. | `risk_score`, `diff_snippet`, `impacted_callers`, `shap_reasons`, `threshold`, `nvidia_api_key`, `model` |

### Resources (`resources/list`)
- **`prahari://docs/architecture`**: Returns Prahari AI's 3-stage deterministic-first architecture specification.

### Prompts (`prompts/list`)
- **`pr_risk_review_prompt`**: Structured PR review workflow prompt guiding agents to run `analyze_pr_regression_risk` first and gate `generate_regression_pytests` at `>= 70%` risk.

---

## Connect to the MCP Server

### 1. Remote Streamable HTTP (Gemini CLI & Hosted Agents)
- **Live Remote MCP Endpoint:** `https://prahari-ai-zkxe.onrender.com/mcp`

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

**Example Prompts in Gemini CLI:**
- *"Check the blast radius of my Python PR and generate pytest tests."*
- *"Analyze the regression risk of `https://github.com/swarnimT/Prahari-ai.git` if I modify `ast_graph.py`."*
- *"Which upstream callers are impacted by this Python diff, and what are the top SHAP risk drivers?"*

### 2. Local `stdio` (Claude Desktop)
Clone the repository and point Claude Desktop to `mcp_server.py` in `claude_desktop_config.json`:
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

### 3. Docker (Sandboxed `stdio` MCP)
```bash
docker build -t prahari-ai-mcp .
docker run -i --rm -e NVIDIA_API_KEY=nvapi-your-optional-key prahari-ai-mcp
```

---

## System Architecture

```mermaid
flowchart LR
    A["Git Diff + Target Repo"] --> B["Stage 1: Python AST & NetworkX Graph<br/>(ast_graph.py)"]
    B --> C["Stage 2: Git Churn Miner + LightGBM & SHAP<br/>(risk_engine.py)"]
    C --> D{"Risk Gatekeeper<br/>(Threshold: 70%)"}
    D -->|"< 70% Risk (0 Tokens)"| E["Fast Approve / Deterministic Report"]
    D -->|">= 70% Risk"| F["Stage 3: NVIDIA NIM Surgical Agent<br/>(nim_agent.py)"]
    E --> G["MCP Tools (mcp_server.py) • REST API (api.py)<br/>CI Bot (ci_pr_check.py) • Mission Control UI (app.py)"]
    F --> G
```

---

## GitHub Actions CI/CD Bot (30-Second Setup)

Drop a single workflow file (`.github/workflows/prahari.yml`) into any Python repository to run Prahari AI via `uses: swarnimT/Prahari-ai@main`:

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

If `NVIDIA_API_KEY` is omitted, Prahari AI still runs full AST + LightGBM + SHAP analysis and uses its built-in offline surgical test fallback when risk `>= 70%`.

---

## Local CLI, REST API & Mission Control UI

```bash
git clone https://github.com/swarnimT/Prahari-ai.git
cd Prahari-ai
python -m venv venv
.\venv\Scripts\Activate.ps1   # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

```bash
# Run native MCP server over stdio
python mcp_server.py

# Run FastAPI REST + Streamable HTTP MCP gateway (/analyze, /health, /mcp)
uvicorn api:app --reload

# Run Mission Control dark-mode dashboard (http://127.0.0.1:8000)
uvicorn app:app --reload

# Run standalone CLI modules
python ast_graph.py .
python risk_engine.py --repo .
python nim_agent.py
python ci_pr_check.py --repo . --base-ref origin/main --output prahari_report.md
```

---

## Repository Structure

```text
Prahari-ai/
├── .github/workflows/prahari.yml  # GitHub Actions PR review workflow
├── static/index.html              # Obsidian-dark Mission Control UI
├── mcp_server.py                  # Official FastMCP server (tools, resource, prompt)
├── api.py                         # FastAPI REST + /mcp Streamable HTTP gateway
├── app.py                         # FastAPI Mission Control UI backend
├── ast_graph.py                   # AST call-graph builder & NetworkX blast-radius analyzer
├── risk_engine.py                 # Git history miner, LightGBM classifier & SHAP explainer
├── nim_agent.py                   # Threshold-gated (>=70%) NVIDIA NIM pytest generator
├── ci_pr_check.py                 # CI/CD CLI generating Markdown PR reports
├── Dockerfile                     # Sandboxed stdio MCP container (Glama-compatible)
├── action.yml                     # Reusable GitHub Composite Action
├── server.json                    # MCP Registry metadata
├── smithery.yaml                  # Smithery remote MCP configuration
├── openapi.json                   # Exported OpenAPI 3.1 specification
├── requirements.txt               # Python dependencies
└── LICENSE                        # MIT License
```
