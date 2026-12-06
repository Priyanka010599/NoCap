"""Standardized VLM evaluation runner with deterministic parsing, grading, and failure bucketing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.model_clients import BaseVLMClient, build_vlm_client, redact_secrets
from src.schemas import AnswerType, EvalResult, TaskItem

EVAL_PROMPT_TEMPLATE = (
    "You are an industrial process engineer auditing a Piping & Instrumentation Diagram (P&ID).\n"
    "Carefully inspect the attached diagram, including flow arrows, OPEN vs CLOSED (red) valves, "
    "solid black T-junction dots (connected pipes), semicircular bridge-jump arcs (non-connecting pipe crossings), "
    "and instrument bubbles.\n\n"
    "Question: {question}\n\n"
    "Respond concisely and end your response with a single line in the exact format:\n"
    "FINAL ANSWER: <your answer>"
)


def build_eval_prompt(task: TaskItem) -> str:
    """Format standardized evaluation prompt for a TaskItem."""
    return EVAL_PROMPT_TEMPLATE.format(question=task.question)


def parse_answer(raw_response: str, answer_type: AnswerType) -> str:
    """Deterministically extract and normalize the model's final answer."""
    if not raw_response or not raw_response.strip():
        return ""

    text = raw_response.strip()
    # Prefer explicit FINAL ANSWER: line if present
    m_final = re.search(r"FINAL\s+ANSWER\s*:\s*(.+)", text, flags=re.IGNORECASE)
    candidate = m_final.group(1).strip() if m_final else text.splitlines()[-1].strip()
    # Strip markdown bold/backticks/trailing punctuation
    candidate = re.sub(r"[`*_]+", "", candidate).strip().rstrip(".")

    if answer_type == "yes_no":
        m_yn = re.search(r"\b(YES|NO)\b", candidate, flags=re.IGNORECASE)
        if m_yn:
            return m_yn.group(1).upper()
        m_yn_full = re.search(r"\b(YES|NO)\b", text, flags=re.IGNORECASE)
        return m_yn_full.group(1).upper() if m_yn_full else candidate.upper()

    if answer_type == "tag_id":
        m_tag = re.search(r"\b([A-Z]{1,3}-\d{2,3})\b", candidate.upper())
        if m_tag:
            return m_tag.group(1)
        m_tag_full = re.search(r"\b([A-Z]{1,3}-\d{2,3})\b", text.upper())
        return m_tag_full.group(1) if m_tag_full else candidate.upper()

    if answer_type == "integer":
        m_int = re.search(r"-?\d+", candidate)
        if m_int:
            return str(int(m_int.group(0)))
        return candidate

    if answer_type == "reading":
        # Normalize whitespace and unit casing (e.g., "4.2 bar", "82 C", "120 L/m")
        m_read = re.search(
            r"(\d+(?:\.\d+)?)\s*(bar|c|°c|deg\s*c|l/m|lpm)",
            candidate,
            flags=re.IGNORECASE,
        )
        if m_read:
            num_str = m_read.group(1)
            unit_raw = m_read.group(2).lower().replace(" ", "")
            if unit_raw in ("c", "°c", "degc"):
                unit = "C"
            elif unit_raw in ("l/m", "lpm"):
                unit = "L/m"
            else:
                unit = "bar"
            return f"{num_str} {unit}"
        return re.sub(r"\s+", " ", candidate)

    return candidate


def _normalize_for_compare(val: str, answer_type: AnswerType) -> str:
    v = re.sub(r"\s+", " ", val.strip())
    if answer_type in ("yes_no", "tag_id"):
        return v.upper()
    if answer_type == "integer":
        try:
            return str(int(v))
        except ValueError:
            return v
    if answer_type == "reading":
        # Compare numeric value + canonical unit
        parts = v.split()
        if len(parts) >= 2:
            try:
                num = float(parts[0])
                unit = " ".join(parts[1:]).lower()
                return f"{num:.2f} {unit}"
            except ValueError:
                pass
        return v.lower()
    return v.lower()


def grade_answer(parsed_answer: str, task: TaskItem) -> bool:
    """Return True if parsed_answer matches any acceptable ground-truth answer."""
    if not parsed_answer:
        return False
    norm_pred = _normalize_for_compare(parsed_answer, task.answer_type)
    accepted = task.acceptable_answers or [task.ground_truth]
    for gt in accepted:
        if norm_pred == _normalize_for_compare(gt, task.answer_type):
            return True
    return False


def classify_failure(
    task: TaskItem, parsed_answer: str, error: str | None = None
) -> str:
    """Derive failure-taxonomy bucket from the actual error between prediction and ground truth."""
    if error or not parsed_answer:
        return "api_or_format_error"

    gt = task.ground_truth.strip()
    pred = parsed_answer.strip()

    if task.answer_type == "yes_no":
        p_up = pred.upper()
        g_up = gt.upper()
        if p_up not in ("YES", "NO"):
            return "api_or_format_error"
        return "yes_no_false_positive" if (g_up == "NO" and p_up == "YES") else "yes_no_false_negative"

    if task.answer_type == "tag_id":
        m_gt = re.match(r"^([A-Z]+)-(\d+)$", gt.upper())
        m_pr = re.match(r"^([A-Z]+)-(\d+)$", pred.upper())
        if not m_pr:
            return "api_or_format_error"
        if m_gt and m_gt.group(1) == m_pr.group(1):
            return "tag_wrong_number"
        return "tag_wrong_family"

    if task.answer_type == "reading":
        gt_parts = gt.split(None, 1)
        pr_parts = pred.split(None, 1)
        if len(pr_parts) < 2:
            return "api_or_format_error"
        if len(gt_parts) == 2 and gt_parts[1].strip().lower() != pr_parts[1].strip().lower():
            return "reading_wrong_unit"
        return "reading_wrong_value"

    if task.answer_type == "integer":
        try:
            p_int = int(pred)
            g_int = int(gt)
        except ValueError:
            return "api_or_format_error"
        return "count_overestimate" if p_int > g_int else "count_underestimate"

    return "other_reasoning_error"


def evaluate_tasks(
    tasks: list[TaskItem],
    model_configs: list[dict[str, Any]],
    mock: bool = False,
    timeout: float = 45.0,
    max_retries: int = 2,
    temperature: float = 0.0,
    output_path: str | Path | None = None,
) -> list[EvalResult]:
    """Evaluate all configured models across all tasks and persist eval_results.json."""
    clients: list[BaseVLMClient] = [
        build_vlm_client(
            mcfg,
            mock=mock,
            timeout=timeout,
            max_retries=max_retries,
            temperature=temperature,
        )
        for mcfg in model_configs
    ]
    results: list[EvalResult] = []

    for client in clients:
        for task in tasks:
            prompt = build_eval_prompt(task)
            resp = client.predict(task.image_path, prompt, task=task)
            parsed = parse_answer(resp.text, task.answer_type) if not resp.error else ""
            is_correct = (not resp.error) and grade_answer(parsed, task)
            failure_bucket = (
                None if is_correct else classify_failure(task, parsed, resp.error)
            )
            results.append(
                EvalResult(
                    task_id=task.task_id,
                    diagram_id=task.diagram_id,
                    model_id=client.model_id,
                    model_display_name=client.display_name,
                    task_type=task.task_type,
                    complexity=task.complexity,
                    perturbation=task.perturbation,
                    ground_truth=task.ground_truth,
                    raw_response=resp.text,
                    parsed_answer=parsed,
                    is_correct=is_correct,
                    failure_bucket=failure_bucket,
                    latency_ms=resp.latency_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    error=redact_secrets(resp.error),
                )
            )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": "mock" if mock else "live",
            "total_evaluations": len(results),
            "results": [r.model_dump() for r in results],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return results
