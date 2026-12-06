"""Unit tests for deterministic answer parsing, grading, and failure taxonomy."""

from __future__ import annotations

from src.evaluator import classify_failure, grade_answer, parse_answer
from src.schemas import TaskItem


def _make_task(
    task_type: str,
    answer_type: str,
    gt: str,
    acceptable: list[str] | None = None,
    perturbation: str = "clean",
) -> TaskItem:
    return TaskItem(
        task_id="test_task_01",
        diagram_id="pid_test_01",
        seed=1,
        complexity="medium",
        perturbation=perturbation,  # type: ignore[arg-type]
        task_type=task_type,  # type: ignore[arg-type]
        question="Dummy question",
        answer_type=answer_type,  # type: ignore[arg-type]
        ground_truth=gt,
        acceptable_answers=acceptable or [gt],
        image_path="outputs/images/pid_test_01.png",
        graph_hash="0123456789abcdef",
    )


def test_parse_and_grade_yes_no() -> None:
    task = _make_task("flow_reachability", "yes_no", "NO")
    raw = "Tracing from TK-101, valve V-102 is closed.\nFINAL ANSWER: **No.**"
    parsed = parse_answer(raw, "yes_no")
    assert parsed == "NO"
    assert grade_answer(parsed, task) is True


def test_parse_and_grade_tag_id_with_multiple_valid_cuts() -> None:
    task = _make_task(
        "valve_isolation", "tag_id", "V-101", acceptable=["V-101", "V-103"]
    )
    raw = "Either V-101 or V-103 blocks flow.\nFINAL ANSWER: `v-103`"
    parsed = parse_answer(raw, "tag_id")
    assert parsed == "V-103"
    assert grade_answer(parsed, task) is True


def test_parse_and_grade_sensor_reading_normalization() -> None:
    task = _make_task("sensor_tag_reading", "reading", "82 C")
    raw = "The temperature gauge shows 82 degrees.\nFINAL ANSWER: 82 °C"
    parsed = parse_answer(raw, "reading")
    assert parsed == "82 C"
    assert grade_answer(parsed, task) is True


def test_parse_and_grade_integer() -> None:
    task = _make_task("component_count", "integer", "3")
    raw = "There are three pumps.\nFINAL ANSWER: 3 pumps"
    parsed = parse_answer(raw, "integer")
    assert parsed == "3"
    assert grade_answer(parsed, task) is True


def test_failure_taxonomy_bucketing() -> None:
    t_cross = _make_task("crossing_disambiguation", "yes_no", "NO")
    assert classify_failure(t_cross, "YES") == "crossing_vs_tjunction_confusion"

    t_ocr_scan = _make_task(
        "sensor_tag_reading", "reading", "4.2 bar", perturbation="heavy_scan"
    )
    assert classify_failure(t_ocr_scan, "4.8 bar") == "scan_degraded_ocr_misread"

    t_api = _make_task("component_count", "integer", "2")
    assert classify_failure(t_api, "", error="Timeout") == "api_or_format_error"
