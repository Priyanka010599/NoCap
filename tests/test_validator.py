"""Validator tests: prove defective tasks (occluded/colliding tags, blank images, text-solvable prompts) are rejected."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.cli import load_config
from src.graph_builder import build_pid_graph
from src.renderer import render_pid_diagram
from src.schemas import BBox
from src.task_generator import generate_tasks_for_graph
from src.validator import (
    check_bbox_collisions,
    check_image_legibility,
    check_task_leakage,
    validate_dataset,
)


def test_validator_catches_occluded_label_collision(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    c_cfg = cfg["generation"]["complexity_levels"][0]
    p_cfg = cfg["generation"]["perturbation_levels"][0]

    g = build_pid_graph("defect_bbox", seed=777, complexity_cfg=c_cfg, perturbation="clean")
    g = render_pid_diagram(g, p_cfg, tmp_path / "defect_bbox.png")

    # Inject a deliberate bounding-box collision between node 0 and node 1 labels
    g.nodes[1].label_bbox = BBox(
        x1=g.nodes[0].label_bbox.x1,  # type: ignore[union-attr]
        y1=g.nodes[0].label_bbox.y1,  # type: ignore[union-attr]
        x2=g.nodes[0].label_bbox.x2,  # type: ignore[union-attr]
        y2=g.nodes[0].label_bbox.y2,  # type: ignore[union-attr]
    )
    issues = check_bbox_collisions(g, max_overlap_iou=0.0, min_clearance_px=1.0)
    assert any(i.gate == "bbox_collision" for i in issues)


def test_validator_catches_washed_out_unreadable_image(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    c_cfg = cfg["generation"]["complexity_levels"][0]
    g = build_pid_graph("defect_blank", seed=778, complexity_cfg=c_cfg, perturbation="clean")
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (g.image_width, g.image_height), color=(240, 240, 240)).save(blank_path)
    g.image_path = blank_path.as_posix()

    issues = check_image_legibility(g, min_contrast_std=12.0)
    assert any(i.gate == "image_legibility" for i in issues)


def test_validator_catches_text_solvable_leaking_prompt(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    c_cfg = cfg["generation"]["complexity_levels"][0]
    p_cfg = cfg["generation"]["perturbation_levels"][0]

    g = build_pid_graph("defect_leak", seed=779, complexity_cfg=c_cfg, perturbation="clean")
    g = render_pid_diagram(g, p_cfg, tmp_path / "defect_leak.png")
    tasks = generate_tasks_for_graph(g, max_tasks=5)

    # Inject a leaking prompt whose ground_truth appears verbatim in the question
    leaking = tasks[0].model_copy(
        update={
            "task_id": "defect_leak__leaked",
            "answer_type": "tag_id",
            "ground_truth": "PT-201",
            "acceptable_answers": ["PT-201"],
            "question": "What is the tag ID of sensor PT-201 shown in the diagram?",
        }
    )
    leak_issues = check_task_leakage(leaking)
    assert any(i.gate == "blind_text_filter" for i in leak_issues)

    report, valid_tasks = validate_dataset(
        graphs=[g], tasks=[leaking], val_cfg=cfg["validation"]
    )
    assert not report.passed
    assert report.rejected_tasks == 1
    assert len(valid_tasks) == 0
