"""Geometry & topology tests: zero bounding-box label collisions & valid DAG connectivity."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.cli import load_config
from src.graph_builder import build_pid_graph
from src.renderer import render_pid_diagram
from src.validator import check_bbox_collisions, check_graph_connectivity, check_image_legibility


@pytest.mark.parametrize("complexity_idx", [0, 1, 2])
@pytest.mark.parametrize("perturb_idx", [0, 1, 2])
def test_zero_bbox_collisions_and_valid_connectivity(
    tmp_path: Path, complexity_idx: int, perturb_idx: int
) -> None:
    cfg = load_config("config.yaml")
    c_cfg = cfg["generation"]["complexity_levels"][complexity_idx]
    p_cfg = cfg["generation"]["perturbation_levels"][perturb_idx]

    seed = 9000 + complexity_idx * 100 + perturb_idx
    diagram_id = f"geom_{c_cfg['name']}_{p_cfg['name']}"
    graph = build_pid_graph(
        diagram_id=diagram_id,
        seed=seed,
        complexity_cfg=c_cfg,
        perturbation=p_cfg["name"],
    )
    graph = render_pid_diagram(graph, p_cfg, tmp_path / f"{diagram_id}.png")

    conn_issues = check_graph_connectivity(graph)
    assert conn_issues == [], f"Connectivity issues: {conn_issues}"

    bbox_issues = check_bbox_collisions(graph, max_overlap_iou=0.0, min_clearance_px=1.0)
    assert bbox_issues == [], f"BBox collisions detected: {bbox_issues}"

    leg_issues = check_image_legibility(graph, min_contrast_std=12.0)
    assert leg_issues == [], f"Legibility issues: {leg_issues}"

    # Verify explicit bridge crossings and T-junctions exist
    assert len(graph.crossings) >= 1, "Expected at least one non-connecting bridge crossing."
    assert any(n.kind == "tjunction" for n in graph.nodes), "Expected at least one T-junction."
