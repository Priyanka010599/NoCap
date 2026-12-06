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
    evaluate_blind_text_solver,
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


def test_stronger_blind_solver_below_threshold_on_1800_tasks() -> None:
    """Over 1,800 tasks (3x3x40x5), stronger blind solver <= 35% overall and <= majority+5pp per group."""
    cfg = load_config("config.yaml")
    tasks = []
    idx = 0
    for c_cfg in cfg["generation"]["complexity_levels"]:
        for p_cfg in cfg["generation"]["perturbation_levels"]:
            for s in range(40):
                idx += 1
                seed = 10000 + idx * 31
                g = build_pid_graph(
                    diagram_id=f"blind_{c_cfg['name']}_{p_cfg['name']}_{s:02d}",
                    seed=seed,
                    complexity_cfg=c_cfg,
                    perturbation=p_cfg["name"],
                )
                g.image_path = f"outputs/tasks/images/{g.diagram_id}.png"
                tasks.extend(generate_tasks_for_graph(g, max_tasks=5))

    assert len(tasks) == 1800
    overall_acc, per_group = evaluate_blind_text_solver(tasks)
    assert overall_acc <= 0.35, f"Stronger blind solver accuracy {overall_acc:.2%} > 35%"

    for group_key, stats in per_group.items():
        diff = stats["solver_accuracy"] - stats["majority_rate"]
        assert diff <= 0.05 + 1e-9, (
            f"Group {group_key} blind accuracy {stats['solver_accuracy']:.2%} exceeds "
            f"majority rate {stats['majority_rate']:.2%} by {diff:.2%} (>5pp)"
        )


def test_component_count_varies_across_50_seeds_per_complexity() -> None:
    """For each complexity level, component_count takes >= 3 distinct values across 50 seeds."""
    cfg = load_config("config.yaml")
    for c_cfg in cfg["generation"]["complexity_levels"]:
        counts: set[str] = set()
        for s in range(50):
            g = build_pid_graph(
                diagram_id=f"cnt_{c_cfg['name']}_{s:02d}",
                seed=20000 + s * 17,
                complexity_cfg=c_cfg,
                perturbation="clean",
            )
            g.image_path = f"outputs/tasks/images/{g.diagram_id}.png"
            for t in generate_tasks_for_graph(g, max_tasks=5):
                if t.task_type == "component_count":
                    counts.add(t.ground_truth)
        assert len(counts) >= 3, (
            f"Complexity {c_cfg['name']} component_count only had {len(counts)} distinct values: {counts}"
        )
