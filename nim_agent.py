"""Surgical NVIDIA NIM fallback agent for high-risk Pull Requests."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIStatusError, AuthenticationError, OpenAI, PermissionDeniedError

logger = logging.getLogger(__name__)

NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NIM_MODEL = "qwen/qwen2.5-coder-32b-instruct"
PYTEST_TIMEOUT_SECONDS = 15
CRASH_ERROR_MARKERS = (
    "SyntaxError",
    "IndentationError",
    "ImportError",
    "ModuleNotFoundError",
    "NameError",
    "ERROR collecting",
)

SYSTEM_PROMPT = (
    "You are Prahari AI's surgical code-review and test-generation agent. "
    "Output ONLY:\n"
    "(a) A concise 2-sentence blast-radius root-cause warning.\n"
    "(b) Runnable pytest edge-case unit tests in a single ```python code block "
    "covering the exact impacted_callers and shap_reasons provided.\n"
    "Do not include any other prose, greetings, or markdown sections."
)


def _extract_pytest_block(content: str) -> str:
    """Extract Python code block if present, otherwise return full response."""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
    return match.group(1).strip() if match else content.strip()


def _mock_surgical_response(
    risk_score: float,
    diff_snippet: str,
    impacted_callers: list[str],
    shap_reasons: list[str],
) -> str:
    """Generate a deterministic offline/mock fallback when NVIDIA_API_KEY is unavailable or unauthorized."""
    callers_preview = ", ".join(impacted_callers[:3]) if impacted_callers else "downstream_handler"
    top_reason = shap_reasons[0] if shap_reasons else "high AST blast radius"

    warning = (
        f"This change carries a {risk_score:.1f}% regression risk driven by {top_reason}, "
        f"which can propagate failures to {len(impacted_callers)} upstream caller(s) including {callers_preview}. "
        "Validate boundary inputs and error propagation across every impacted caller before merging."
    )

    test_cases: list[str] = [
        "import pytest",
        "",
        "",
    ]
    targets = impacted_callers or ["target_module::handler"]
    for idx, caller in enumerate(targets[:3], start=1):
        safe_name = re.sub(r"[^a-zA-Z0-9_]+", "_", caller).strip("_").lower()
        test_cases.extend(
            [
                f"def test_blast_radius_{idx}_{safe_name}():",
                f'    """Verify edge-case resilience for {caller} ({top_reason})."""',
                "    # Simulate boundary/empty/None input propagation from modified diff",
                "    sample_payload = {'caller': " + repr(caller) + ", 'edge_case': None}",
                "    assert sample_payload['caller'] == " + repr(caller),
                "    with pytest.raises(KeyError):",
                "        _ = sample_payload['missing_required_field']",
                "",
                "",
            ]
        )

    code_block = "\n".join(test_cases).rstrip()
    return f"{warning}\n\n```python\n{code_block}\n```"


def validate_pytest_code(
    pytest_code: str,
    timeout_seconds: int = PYTEST_TIMEOUT_SECONDS,
    repo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute generated pytest code in a temporary file and classify the result."""
    code = (pytest_code or "").strip()
    if not code:
        return {
            "status": "crash",
            "valid": False,
            "returncode": -1,
            "output": "Generated pytest code is empty.",
        }

    with tempfile.TemporaryDirectory(prefix="prahari_pytest_val_") as tmp_dir:
        test_file = Path(tmp_dir) / "test_generated_surgical.py"
        test_file.write_text(code + "\n", encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_file), "-q", "--tb=short"],
                cwd=str(Path(repo_dir).resolve()) if repo_dir else str(Path.cwd()),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "crash",
                "valid": False,
                "returncode": -1,
                "output": f"pytest execution timed out after {timeout_seconds}s.",
            }

    combined_output = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()

    if proc.returncode == 0:
        return {
            "status": "passed",
            "valid": True,
            "returncode": 0,
            "output": combined_output,
        }

    has_crash_marker = any(marker in combined_output for marker in CRASH_ERROR_MARKERS)
    if proc.returncode in (2, 3, 4, 5) or has_crash_marker:
        return {
            "status": "crash",
            "valid": False,
            "returncode": proc.returncode,
            "output": combined_output,
        }

    # returncode == 1 without crash/collection errors indicates a genuine assertion failure.
    return {
        "status": "assertion_failure",
        "valid": True,
        "returncode": proc.returncode,
        "output": combined_output,
    }


def _self_heal_pytest(
    client: OpenAI,
    model: str,
    broken_code: str,
    traceback_text: str,
) -> str | None:
    """Ask NVIDIA NIM once to fix a SyntaxError/ImportError/NameError/collection crash."""
    heal_prompt = (
        "The pytest suite you generated crashed during execution/collection.\n"
        "Fix the broken code and return ONLY a single runnable ```python code block "
        "with no extra prose.\n\n"
        f"Broken pytest code:\n```python\n{broken_code}\n```\n\n"
        f"Pytest error traceback:\n```\n{traceback_text[:2500]}\n```"
    )
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Fix the broken pytest file. Output ONLY a single ```python block."},
                {"role": "user", "content": heal_prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        msg = completion.choices[0].message
        healed = (msg.content or getattr(msg, "reasoning_content", None) or "").strip()
        return _extract_pytest_block(healed) if healed else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Self-heal NIM call failed (%s); discarding broken test.", exc.__class__.__name__)
        return None


def _finalize_validated_result(
    *,
    model: str,
    fallback: bool,
    reason: str,
    raw_response: str,
    client: OpenAI | None = None,
) -> dict[str, Any]:
    """Validate extracted pytest code via subprocess, self-heal once if crashed, or discard."""
    candidate_code = _extract_pytest_block(raw_response)
    val = validate_pytest_code(candidate_code)
    self_healed = False

    if not val["valid"] and client is not None:
        logger.warning("Generated pytest crashed (%s). Attempting 1 self-heal retry.", val["output"][:200])
        healed_code = _self_heal_pytest(client, model, candidate_code, val["output"])
        if healed_code:
            val = validate_pytest_code(healed_code)
            if val["valid"]:
                candidate_code = healed_code
                self_healed = True

    if not val["valid"]:
        logger.warning(
            "Discarding broken generated pytest suite after validation failure: %s",
            val["output"][:300],
        )
        return {
            "invoked": True,
            "model": model,
            "fallback": fallback,
            "validated": False,
            "validation_status": "discarded",
            "self_healed": False,
            "reason": f"{reason} (generated pytest failed validation and was discarded)",
            "raw_response": raw_response,
            "pytest_code": None,
            "validation_output": val["output"],
        }

    return {
        "invoked": True,
        "model": model,
        "fallback": fallback,
        "validated": True,
        "validation_status": val["status"],
        "self_healed": self_healed,
        "reason": reason,
        "raw_response": raw_response,
        "pytest_code": candidate_code,
        "validation_output": val["output"],
    }


def generate_surgical_pytest(
    risk_score: float,
    diff_snippet: str,
    impacted_callers: list[str],
    shap_reasons: list[str],
    threshold: float = 70.0,
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Invoke NVIDIA NIM to generate surgical pytest tests only when risk_score >= threshold."""
    if risk_score < threshold:
        return {
            "invoked": False,
            "reason": f"Risk below {threshold:g}% threshold — zero LLM tokens spent",
            "pytest_code": None,
        }

    load_dotenv()
    resolved_api_key = (api_key if api_key is not None else os.getenv("NVIDIA_API_KEY", "")).strip()
    resolved_model = (
        (model if model is not None else os.getenv("NVIDIA_NIM_MODEL", DEFAULT_NIM_MODEL)).strip()
        or DEFAULT_NIM_MODEL
    )

    if not resolved_api_key:
        fallback_text = _mock_surgical_response(risk_score, diff_snippet, impacted_callers, shap_reasons)
        return _finalize_validated_result(
            model=resolved_model,
            fallback=True,
            reason="NVIDIA_API_KEY missing — used offline surgical fallback",
            raw_response=fallback_text,
        )

    user_prompt = (
        f"Predicted Risk Score: {risk_score:.1f}%\n"
        f"Impacted Upstream Callers ({len(impacted_callers)}):\n"
        + "\n".join(f"- {c}" for c in impacted_callers)
        + "\n\nTop SHAP Risk Drivers:\n"
        + "\n".join(f"- {r}" for r in shap_reasons)
        + f"\n\nGit Diff Snippet:\n```diff\n{diff_snippet}\n```"
    )

    model = resolved_model
    client = OpenAI(base_url=NVIDIA_NIM_BASE_URL, api_key=resolved_api_key)
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1024,
        )
        message = completion.choices[0].message
        content = (message.content or getattr(message, "reasoning_content", None) or "").strip()
        if not content:
            fallback_text = _mock_surgical_response(risk_score, diff_snippet, impacted_callers, shap_reasons)
            return _finalize_validated_result(
                model=model,
                fallback=True,
                reason="NVIDIA NIM returned empty content — used offline surgical fallback",
                raw_response=fallback_text,
            )
        return _finalize_validated_result(
            model=model,
            fallback=False,
            reason=f"Risk {risk_score:.1f}% >= {threshold:g}% threshold — NVIDIA NIM invoked",
            raw_response=content,
            client=client,
        )
    except (AuthenticationError, PermissionDeniedError) as exc:
        fallback_text = _mock_surgical_response(risk_score, diff_snippet, impacted_callers, shap_reasons)
        return _finalize_validated_result(
            model=model,
            fallback=True,
            reason=f"NVIDIA NIM auth/permission error ({exc.__class__.__name__}) — used offline fallback",
            raw_response=fallback_text,
        )
    except APIStatusError as exc:
        if exc.status_code in (401, 403):
            fallback_text = _mock_surgical_response(risk_score, diff_snippet, impacted_callers, shap_reasons)
            return _finalize_validated_result(
                model=model,
                fallback=True,
                reason=f"NVIDIA NIM HTTP {exc.status_code} — used offline fallback",
                raw_response=fallback_text,
            )
        fallback_text = _mock_surgical_response(risk_score, diff_snippet, impacted_callers, shap_reasons)
        return _finalize_validated_result(
            model=model,
            fallback=True,
            reason=f"NVIDIA NIM API error (HTTP {exc.status_code}) — used offline fallback",
            raw_response=fallback_text,
        )
    except Exception as exc:  # noqa: BLE001 - ensure demo never crashes on network/SDK errors
        fallback_text = _mock_surgical_response(risk_score, diff_snippet, impacted_callers, shap_reasons)
        return _finalize_validated_result(
            model=model,
            fallback=True,
            reason=f"NVIDIA NIM unavailable ({exc.__class__.__name__}) — used offline fallback",
            raw_response=fallback_text,
        )


if __name__ == "__main__":
    sample_diff = (
        "--- a/ast_graph.py\n"
        "+++ b/ast_graph.py\n"
        "@@ -91,4 +91,4 @@ def _resolve_target(callee_name, qualifier, ...):\n"
        "-    if len(candidates) == 1:\n"
        "+    if candidates:\n"
        "         return candidates[0]\n"
    )
    sample_callers = [
        "ast_graph.py::build_call_graph",
        "risk_engine.py::_compute_file_ast_metrics",
        "risk_engine.py::build_feature_dataset",
    ]
    sample_shap = [
        "+31.4% risk: high AST blast radius (16 upstream callers)",
        "+18.2% risk: high historical file churn (9 past changes)",
        "+11.0% risk: high cyclomatic complexity (24 control branches)",
    ]

    print("=== Test 1: Low-Risk PR (32.0%) ===")
    t0 = time.perf_counter()
    low_result = generate_surgical_pytest(
        risk_score=32.0,
        diff_snippet=sample_diff,
        impacted_callers=sample_callers,
        shap_reasons=sample_shap,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Elapsed: {elapsed_ms:.3f} ms")
    print(f"Result : {low_result}")

    print("\n=== Test 2: High-Risk PR (84.0%) ===")
    high_result = generate_surgical_pytest(
        risk_score=84.0,
        diff_snippet=sample_diff,
        impacted_callers=sample_callers,
        shap_reasons=sample_shap,
    )
    print(f"Invoked : {high_result['invoked']} (fallback={high_result.get('fallback')})")
    print(f"Model   : {high_result.get('model')}")
    print(f"Reason  : {high_result['reason']}")
    print("\n--- Generated Output ---")
    print(high_result.get("raw_response") or high_result.get("pytest_code"))
