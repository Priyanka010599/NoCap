"""Determinism tests: same seed => byte-identical graph JSON, hash, and task JSON."""

from __future__ import annotations

from pathlib import Path

from src.cli import load_config
from src.graph_builder import build_pid_graph, compute_graph_hash
from src.renderer import render_pid_diagram
from src.task_generator import generate_tasks_for_graph


def test_graph_and_tasks_are_byte_identical_for_same_seed(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    c_cfg = cfg["generation"]["complexity_levels"][1]  # medium
    p_cfg = cfg["generation"]["perturbation_levels"][1]  # mild_scan

    g1 = build_pid_graph("det_01", seed=4242, complexity_cfg=c_cfg, perturbation="mild_scan")
    g2 = build_pid_graph("det_01", seed=4242, complexity_cfg=c_cfg, perturbation="mild_scan")

    assert g1.model_dump_json() == g2.model_dump_json()
    assert compute_graph_hash(g1) == compute_graph_hash(g2)

    g1 = render_pid_diagram(g1, p_cfg, tmp_path / "run1.png")
    g2 = render_pid_diagram(g2, p_cfg, tmp_path / "run2.png")

    # Normalize image_path before comparing task JSON payloads
    g1.image_path = "outputs/tasks/images/det_01.png"
    g2.image_path = "outputs/tasks/images/det_01.png"

    t1 = generate_tasks_for_graph(g1, max_tasks=5)
    t2 = generate_tasks_for_graph(g2, max_tasks=5)

    assert len(t1) == len(t2) == 5
    for a, b in zip(t1, t2):
        assert a.model_dump_json() == b.model_dump_json()


def test_different_seeds_produce_distinct_graphs() -> None:
    cfg = load_config("config.yaml")
    c_cfg = cfg["generation"]["complexity_levels"][1]

    g1 = build_pid_graph("det_a", seed=1001, complexity_cfg=c_cfg, perturbation="clean")
    g2 = build_pid_graph("det_b", seed=2002, complexity_cfg=c_cfg, perturbation="clean")

    assert compute_graph_hash(g1) != compute_graph_hash(g2)
