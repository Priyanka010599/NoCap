"""Geometry & topology tests: zero bounding-box label collisions & valid DAG connectivity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from src.cli import load_config
from src.graph_builder import build_pid_graph
from src.renderer import render_pid_diagram
from src.validator import check_bbox_collisions, check_graph_connectivity, check_image_legibility


def _non_bg_ratio(arr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    crop = arr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    # Background is pure white (255, 255, 255); non-background has any channel < 245
    non_bg = np.any(crop < 245, axis=-1)
    return float(np.mean(non_bg))


@pytest.mark.parametrize("complexity_idx", [0, 1, 2])
def test_symbol_bboxes_align_with_drawn_pixels(tmp_path: Path, complexity_idx: int) -> None:
    """Prove stored symbol_bboxes sit on actual drawn pixels and save overlay PNG."""
    cfg = load_config("config.yaml")
    c_cfg = cfg["generation"]["complexity_levels"][complexity_idx]
    p_cfg = cfg["generation"]["perturbation_levels"][0]  # clean

    diagram_id = f"align_{c_cfg['name']}"
    img_path = tmp_path / f"{diagram_id}.png"
    graph = build_pid_graph(
        diagram_id=diagram_id,
        seed=5100 + complexity_idx,
        complexity_cfg=c_cfg,
        perturbation="clean",
    )
    graph = render_pid_diagram(graph, p_cfg, img_path)

    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im)
    h, w, _ = arr.shape

    overlay = im.copy()
    draw = ImageDraw.Draw(overlay)
    if graph.title_bbox:
        b = graph.title_bbox
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=(37, 99, 235), width=2)
    if graph.legend_bbox:
        b = graph.legend_bbox
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=(37, 99, 235), width=2)
    for edge in graph.edges:
        if edge.label_bbox:
            b = edge.label_bbox
            draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=(234, 88, 12), width=1)

    for node in graph.nodes:
        assert node.symbol_bbox is not None
        sb = node.symbol_bbox
        x1, y1 = max(0, int(round(sb.x1))), max(0, int(round(sb.y1)))
        x2, y2 = min(w, int(round(sb.x2))), min(h, int(round(sb.y2)))
        ratio = _non_bg_ratio(arr, x1, y1, x2, y2)
        assert ratio >= 0.15, f"{node.id} ({node.kind}) symbol_bbox only {ratio:.1%} non-bg"

        # Shifted 60 px away must not match the symbol region equally
        bw, bh = x2 - x1, y2 - y1
        shifted_ratios = []
        for dx, dy in [(60, 0), (-60, 0), (0, 60), (0, -60)]:
            sx1, sy1 = x1 + dx, y1 + dy
            sx2, sy2 = sx1 + bw, sy1 + bh
            if 0 <= sx1 and sx2 <= w and 0 <= sy1 and sy2 <= h:
                shifted_ratios.append(_non_bg_ratio(arr, sx1, sy1, sx2, sy2))
        assert shifted_ratios and min(shifted_ratios) < ratio * 0.85, (
            f"{node.id} shifted regions matched symbol equally: {ratio:.2f} vs {shifted_ratios}"
        )

        draw.rectangle([sb.x1, sb.y1, sb.x2, sb.y2], outline=(22, 163, 74), width=2)
        if node.label_bbox:
            lb = node.label_bbox
            draw.rectangle([lb.x1, lb.y1, lb.x2, lb.y2], outline=(220, 38, 38), width=2)

    overlay_path = tmp_path / f"overlay_{c_cfg['name']}.png"
    overlay.save(overlay_path)
    assert overlay_path.exists()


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

    # Verify every process edge with a segment >= 0.65 units carries an arrow on a non-overlapped segment
    import math
    for edge in graph.edges:
        if edge.line_style != "process" or len(edge.waypoints) < 2:
            continue
        seg_lens = [
            math.hypot(edge.waypoints[i + 1][0] - edge.waypoints[i][0],
                       edge.waypoints[i + 1][1] - edge.waypoints[i][1])
            for i in range(len(edge.waypoints) - 1)
        ]
        if max(seg_lens) >= 0.65:
            assert edge.has_arrow is True
            arrow_idx = 2 if len(edge.waypoints) > 2 else 0
            assert seg_lens[arrow_idx] >= 0.65, (
                f"Edge {edge.pipe_id} arrow segment {arrow_idx} too short ({seg_lens[arrow_idx]:.2f})"
            )


def test_config_component_targets_honored_over_50_seeds() -> None:
    """For every complexity level over 50 seeds, num_pumps and num_heat_exchangers meet config."""
    cfg = load_config("config.yaml")
    for c_cfg in cfg["generation"]["complexity_levels"]:
        for s in range(50):
            g = build_pid_graph(
                diagram_id=f"cfg_{c_cfg['name']}_{s:02d}",
                seed=30000 + s * 13,
                complexity_cfg=c_cfg,
                perturbation="clean",
            )
            assert g.metadata["num_pumps"] >= int(c_cfg["num_pumps"])
            assert g.metadata["num_heat_exchangers"] >= int(c_cfg["num_heat_exchangers"])
            assert g.metadata["num_valves"] >= int(c_cfg["num_valves"])


def test_infeasible_config_raises_value_error() -> None:
    """Grid too small for requested components raises ValueError instead of silently dropping."""
    bad_cfg = {
        "name": "simple",
        "rows": 2,
        "cols": 3,  # only 2 interior cells
        "num_pumps": 2,
        "num_valves": 2,
        "num_heat_exchangers": 1,
        "num_sensors": 1,
        "force_crossings": 0,
        "force_tjunctions": 1,
    }
    with pytest.raises(ValueError, match="Infeasible"):
        build_pid_graph("bad_01", seed=1, complexity_cfg=bad_cfg, perturbation="clean")
