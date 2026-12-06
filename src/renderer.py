"""High-resolution P&ID schematic renderer with controlled real-world scan perturbations."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image, ImageFilter

from src.graph_builder import COL_SPACING, MARGIN_X, MARGIN_Y, ROW_SPACING
from src.schemas import BBox, GraphSpec, NodeSpec


def _draw_tank(ax: plt.Axes, x: float, y: float, is_sink: bool) -> tuple[float, float]:
    w, h = 0.68, 0.78
    fc = "#e8f1fa" if not is_sink else "#eaf7ee"
    ec = "#1b365d" if not is_sink else "#1b5e3a"
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=2.2,
        zorder=4,
    )
    ax.add_patch(box)
    # Liquid level indicator line inside tank
    ax.plot(
        [x - w * 0.36, x + w * 0.36],
        [y - h * 0.08, y - h * 0.08],
        color=ec,
        linewidth=1.1,
        linestyle="--",
        zorder=5,
    )
    return w / 2 + 0.06, h / 2 + 0.06


def _draw_pump(ax: plt.Axes, x: float, y: float) -> tuple[float, float]:
    r = 0.30
    circ = Circle(
        (x, y), r, facecolor="#fff7e6", edgecolor="#8a4b08", linewidth=2.2, zorder=4
    )
    ax.add_patch(circ)
    # Centrifugal impeller triangle pointing right
    tri = Polygon(
        [(x - 0.14, y - 0.15), (x - 0.14, y + 0.15), (x + 0.18, y)],
        closed=True,
        facecolor="#8a4b08",
        edgecolor="#8a4b08",
        zorder=5,
    )
    ax.add_patch(tri)
    return r + 0.04, r + 0.04


def _draw_valve(ax: plt.Axes, x: float, y: float, state: str) -> tuple[float, float]:
    w, h = 0.56, 0.36
    is_closed = state == "closed"
    fc = "#d62828" if is_closed else "#e2e8f0"
    ec = "#8b0000" if is_closed else "#1f2937"
    # Classic ISA bowtie valve symbol (two opposing triangles)
    left_tri = Polygon(
        [(x - w / 2, y - h / 2), (x - w / 2, y + h / 2), (x, y)],
        closed=True,
        facecolor=fc,
        edgecolor=ec,
        linewidth=2.0,
        zorder=4,
    )
    right_tri = Polygon(
        [(x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x, y)],
        closed=True,
        facecolor=fc,
        edgecolor=ec,
        linewidth=2.0,
        zorder=4,
    )
    ax.add_patch(left_tri)
    ax.add_patch(right_tri)
    # Stem & handwheel
    ax.plot([x, x], [y, y + 0.28], color=ec, linewidth=1.8, zorder=5)
    ax.plot([x - 0.15, x + 0.15], [y + 0.28, y + 0.28], color=ec, linewidth=2.0, zorder=5)
    if is_closed:
        # Bold X / closed indicator bar
        ax.plot([x - 0.10, x + 0.10], [y - 0.10, y + 0.10], color="#ffffff", linewidth=1.6, zorder=6)
    return w / 2 + 0.04, 0.30


def _draw_heat_exchanger(ax: plt.Axes, x: float, y: float) -> tuple[float, float]:
    r = 0.34
    circ = Circle(
        (x, y), r, facecolor="#fdecec", edgecolor="#9b1c1c", linewidth=2.2, zorder=4
    )
    ax.add_patch(circ)
    # Zigzag thermal coil inside circle
    zx = [x - 0.22, x - 0.10, x, x + 0.10, x + 0.22]
    zy = [y, y + 0.14, y - 0.14, y + 0.14, y]
    ax.plot(zx, zy, color="#9b1c1c", linewidth=1.9, zorder=5)
    return r + 0.04, r + 0.04


def _draw_tjunction(ax: plt.Axes, x: float, y: float) -> tuple[float, float]:
    # Solid filled black junction dot (standard P&ID connected T-junction)
    dot = Circle((x, y), 0.10, facecolor="#111827", edgecolor="#111827", zorder=6)
    ax.add_patch(dot)
    return 0.12, 0.12


def _draw_sensor(ax: plt.Axes, node: NodeSpec) -> tuple[float, float]:
    x, y = node.x, node.y
    r = 0.28
    circ = Circle(
        (x, y), r, facecolor="#f3e8ff", edgecolor="#5b21b6", linewidth=1.8, zorder=5
    )
    ax.add_patch(circ)
    # Horizontal line across ISA instrument bubble
    ax.plot([x - r * 0.92, x + r * 0.92], [y, y], color="#5b21b6", linewidth=1.0, zorder=6)
    return r + 0.04, r + 0.04


def _draw_pipe_segment_with_hops(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    hops: list[tuple[float, float]],
    color: str = "#1f2937",
    linewidth: float = 2.4,
    has_arrow: bool = True,
) -> None:
    """Draw an orthogonal pipe segment, inserting bridge jump arcs at non-connecting crossings."""
    x1, y1 = p1
    x2, y2 = p2
    is_vertical = abs(x1 - x2) < 1e-3
    hop_r = 0.15

    if is_vertical and hops:
        # Sort hops along traversal direction
        going_down = y2 < y1
        sorted_hops = sorted(hops, key=lambda pt: pt[1], reverse=going_down)
        cur_y = y1
        for hx, hy in sorted_hops:
            if going_down:
                ax.plot([x1, x1], [cur_y, hy + hop_r], color=color, linewidth=linewidth, zorder=2)
                arc = Arc(
                    (hx, hy),
                    width=hop_r * 2,
                    height=hop_r * 2,
                    angle=0,
                    theta1=270,
                    theta2=90,
                    color=color,
                    linewidth=linewidth,
                    zorder=3,
                )
                ax.add_patch(arc)
                cur_y = hy - hop_r
            else:
                ax.plot([x1, x1], [cur_y, hy - hop_r], color=color, linewidth=linewidth, zorder=2)
                arc = Arc(
                    (hx, hy),
                    width=hop_r * 2,
                    height=hop_r * 2,
                    angle=0,
                    theta1=270,
                    theta2=90,
                    color=color,
                    linewidth=linewidth,
                    zorder=3,
                )
                ax.add_patch(arc)
                cur_y = hy + hop_r
        ax.plot([x1, x1], [cur_y, y2], color=color, linewidth=linewidth, zorder=2)
    else:
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth, zorder=2)

    if has_arrow:
        dx = x2 - x1
        dy = y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len > 0.65:
            # Place directional arrow at 38% along the segment (away from midpoints/crossings)
            t = 0.36
            ax_x = x1 + dx * t
            ax_y = y1 + dy * t
            ux, uy = dx / seg_len, dy / seg_len
            # Avoid overlapping a hop
            if any(math.hypot(ax_x - hx, ax_y - hy) < 0.28 for hx, hy in hops):
                t = 0.22
                ax_x = x1 + dx * t
                ax_y = y1 + dy * t
            ax.annotate(
                "",
                xy=(ax_x + ux * 0.16, ax_y + uy * 0.16),
                xytext=(ax_x - ux * 0.10, ax_y - uy * 0.10),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.55,head_width=0.35",
                    color=color,
                    lw=1.8,
                ),
                zorder=3,
            )


def _get_rotation_angle_deg(perturb_cfg: dict[str, Any], seed: int) -> float:
    """Return the exact CCW rotation angle (degrees) applied by PIL.Image.rotate."""
    if perturb_cfg.get("name") == "clean":
        return 0.0
    rot_deg = float(perturb_cfg.get("rotation_deg", 0.0))
    if rot_deg <= 0.0:
        return 0.0
    sign = -1.0 if (seed % 2 == 0) else 1.0
    return sign * rot_deg


def _rotate_point_pil(
    x: float, y: float, angle_deg: float, width: int, height: int
) -> tuple[float, float]:
    """Rotate a top-left pixel point identically to PIL.Image.rotate(angle_deg, expand=False)."""
    if angle_deg == 0.0:
        return round(x, 2), round(y, 2)
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    cx = width / 2.0
    cy = height / 2.0
    dx = x - cx
    dy = y - cy
    rx = cx + dx * cos_a + dy * sin_a
    ry = cy - dx * sin_a + dy * cos_a
    return round(rx, 2), round(ry, 2)


def _rotate_bbox_pil(bbox: BBox, angle_deg: float, width: int, height: int) -> BBox:
    """Return axis-aligned bounding box of a bbox's 4 corners after PIL rotation."""
    if angle_deg == 0.0:
        return bbox
    corners = [
        _rotate_point_pil(bbox.x1, bbox.y1, angle_deg, width, height),
        _rotate_point_pil(bbox.x2, bbox.y1, angle_deg, width, height),
        _rotate_point_pil(bbox.x2, bbox.y2, angle_deg, width, height),
        _rotate_point_pil(bbox.x1, bbox.y2, angle_deg, width, height),
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))


def _apply_scan_perturbation(
    img: Image.Image, perturb_cfg: dict[str, Any], seed: int
) -> Image.Image:
    """Apply deterministic real-world scan perturbations using Pillow and NumPy."""
    if perturb_cfg["name"] == "clean":
        return img

    rng = np.random.default_rng(seed + 7919)
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape

    # 1. Paper tint blending
    tint = np.array(perturb_cfg.get("paper_tint", [255, 255, 255]), dtype=np.float32)
    arr = arr * (tint / 255.0)

    # 2. Uneven scanner illumination / vignette
    vignette_strength = float(perturb_cfg.get("vignette_strength", 0.0))
    if vignette_strength > 0.0:
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = h / 2.0, w / 2.0
        dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
        dist = np.clip(dist / math.sqrt(2.0), 0.0, 1.0)
        mask = 1.0 - vignette_strength * (dist ** 1.8)
        arr = arr * mask[:, :, None]

    # 3. Gaussian sensor / scanner noise
    noise_std = float(perturb_cfg.get("noise_std", 0.0))
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
        arr = arr + noise

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr, mode="RGB")

    # 4. Slight scanner skew rotation
    angle_deg = _get_rotation_angle_deg(perturb_cfg, seed)
    if angle_deg != 0.0:
        fill = tuple(int(c) for c in perturb_cfg.get("paper_tint", [245, 245, 240]))
        out = out.rotate(
            angle_deg,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=fill,
        )

    # 5. Mild optical blur
    blur_radius = float(perturb_cfg.get("blur_radius", 0.0))
    if blur_radius > 0.0:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # 6. JPEG compression artifacts (round-trip through in-memory JPEG buffer)
    jpeg_q = int(perturb_cfg.get("jpeg_quality", 100))
    if jpeg_q < 100:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")

    return out


def render_pid_diagram(
    graph: GraphSpec,
    perturb_cfg: dict[str, Any],
    output_path: str | Path,
    dpi: int = 140,
) -> GraphSpec:
    """Render GraphSpec to PNG, populate exact pixel bboxes, and apply scan perturbations."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig_w = graph.image_width / dpi
    fig_h = graph.image_height / dpi

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    max_x = MARGIN_X + (graph.cols - 1) * COL_SPACING + 1.4
    max_y = MARGIN_Y + (graph.rows - 1) * ROW_SPACING + 2.75
    min_y = -0.55
    ax.set_xlim(0.0, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # Engineering drawing border & title block (inset safely for 2.6 deg scan skew)
    border = Rectangle(
        (0.28, min_y + 0.25),
        max_x - 0.56,
        (max_y - min_y) - 0.57,
        fill=False,
        edgecolor="#374151",
        linewidth=1.6,
        zorder=1,
    )
    ax.add_patch(border)

    title_txt = ax.text(
        0.52,
        max_y - 0.56,
        "PROCESS PIPING & INSTRUMENTATION DIAGRAM (P&ID)  |  REV A",
        fontsize=8.5,
        fontweight="bold",
        fontfamily="monospace",
        color="#111827",
        va="top",
        ha="left",
        zorder=8,
    )
    # Compact legend anchored cleanly along bottom drawing border (zero header overlap)
    legend_txt = ax.text(
        max_x / 2.0,
        min_y + 0.36,
        "SOLID DOT = T-JUNCTION (CONNECTED)   |   ARC HOP = BRIDGE CROSSING (UNCONNECTED)   |   RED VALVE = CLOSED",
        fontsize=7.4,
        fontfamily="monospace",
        color="#374151",
        va="bottom",
        ha="center",
        zorder=8,
    )

    # Index crossings by vertical edge id
    hops_by_edge: dict[str, list[tuple[float, float]]] = {}
    crossing_points: list[tuple[float, float]] = []
    for c in graph.crossings:
        hops_by_edge.setdefault(c.vertical_edge_id, []).append((c.x, c.y))
        crossing_points.append((c.x, c.y))

    # Draw edges first and keep pipe tag artists to capture bboxes
    pipe_tag_artists: list[tuple[Any, Any]] = []
    for edge in graph.edges:
        if edge.line_style == "instrument":
            p1, p2 = edge.waypoints[0], edge.waypoints[-1]
            ax.plot(
                [p1[0], p2[0]],
                [p1[1], p2[1]],
                color="#5b21b6",
                linewidth=1.5,
                linestyle="--",
                zorder=2,
            )
            continue

        pts = edge.waypoints
        edge_hops = hops_by_edge.get(edge.id, [])
        arrow_seg_idx = 2 if len(pts) > 2 else 0
        for idx in range(len(pts) - 1):
            p1, p2 = pts[idx], pts[idx + 1]
            is_vert = abs(p1[0] - p2[0]) < 1e-3
            seg_hops = []
            if is_vert and edge_hops:
                y_lo, y_hi = min(p1[1], p2[1]), max(p1[1], p2[1])
                seg_hops = [
                    (hx, hy)
                    for hx, hy in edge_hops
                    if abs(hx - p1[0]) < 1e-2 and y_lo < hy < y_hi
                ]
            _draw_pipe_segment_with_hops(
                ax,
                p1,
                p2,
                seg_hops,
                color="#1f2937",
                linewidth=2.3,
                has_arrow=(edge.has_arrow and idx == arrow_seg_idx),
            )

        # Draw pipe tag on longest horizontal or vertical segment
        if len(pts) >= 2:
            if len(pts) == 2:
                mx = (pts[0][0] + pts[1][0]) / 2.0
                my = (pts[0][1] + pts[1][1]) / 2.0
                is_vert = abs(pts[0][0] - pts[1][0]) < 1e-3
                if is_vert:
                    lx, ly = mx + 0.34, my
                else:
                    # Shift slightly if a crossing sits near midpoint
                    if any(math.hypot(mx - cx, my - cy) < 0.35 for cx, cy in crossing_points):
                        lx, ly = mx - 0.56, my + 0.22
                    else:
                        lx, ly = mx, my + 0.22
            else:
                # Multi-segment crossover pipe: label beside vertical leg (pts[2] -> pts[3])
                lx = pts[2][0] + 0.36
                ly = (pts[2][1] + pts[3][1]) / 2.0
                if any(math.hypot(lx - cx, ly - cy) < 0.45 for cx, cy in crossing_points):
                    ly += 0.42
            ptxt = ax.text(
                lx,
                ly,
                edge.pipe_id,
                fontsize=7.2,
                fontfamily="monospace",
                color="#374151",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.85),
                zorder=7,
            )
            pipe_tag_artists.append((edge, ptxt))

    # Helper to convert data coords -> pixel coords (top-left origin)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    img_h_px = fig.bbox.height

    def data_pt_to_px(x: float, y: float) -> tuple[float, float]:
        p = ax.transData.transform((x, y))
        return round(float(p[0]), 2), round(float(img_h_px - p[1]), 2)

    def data_box_to_px(x1: float, y1: float, x2: float, y2: float) -> BBox:
        p_bl = ax.transData.transform((x1, y1))
        p_tr = ax.transData.transform((x2, y2))
        return BBox(
            x1=round(float(p_bl[0]), 2),
            y1=round(float(img_h_px - p_tr[1]), 2),
            x2=round(float(p_tr[0]), 2),
            y2=round(float(img_h_px - p_bl[1]), 2),
        )

    def artist_to_px(artist: Any) -> BBox:
        ext = artist.get_window_extent(renderer=renderer)
        return BBox(
            x1=round(float(ext.x0), 2),
            y1=round(float(img_h_px - ext.y1), 2),
            x2=round(float(ext.x1), 2),
            y2=round(float(img_h_px - ext.y0), 2),
        )

    graph.title_bbox = artist_to_px(title_txt)
    graph.legend_bbox = artist_to_px(legend_txt)
    for edge in graph.edges:
        edge.waypoints_px = [data_pt_to_px(px, py) for px, py in edge.waypoints]
    for edge, ptxt in pipe_tag_artists:
        edge.label_bbox = artist_to_px(ptxt)

    # Pre-compute vertical branch direction for each tjunction so labels sit off the vertical pipe
    tj_vert_dir: dict[str, int] = {}
    for edge in graph.edges:
        if edge.line_style != "process" or len(edge.waypoints) != 2:
            continue
        p0, p1 = edge.waypoints[0], edge.waypoints[1]
        if abs(p0[0] - p1[0]) < 1e-2:
            # Vertical segment: record whether pipe goes up (+1) or down (-1) from each endpoint
            tj_vert_dir[edge.source] = 1 if p1[1] > p0[1] else -1
            tj_vert_dir[edge.target] = 1 if p0[1] > p1[1] else -1

    # Draw nodes and capture exact bounding boxes
    for node in graph.nodes:
        lbl_x = node.x
        if node.kind in ("tank", "sink"):
            hw, hh = _draw_tank(ax, node.x, node.y, is_sink=(node.kind == "sink"))
            lbl_text = node.label
            lbl_y = node.y - hh - 0.24
        elif node.kind == "pump":
            hw, hh = _draw_pump(ax, node.x, node.y)
            lbl_text = node.label
            lbl_y = node.y - hh - 0.22
        elif node.kind == "valve":
            hw, hh = _draw_valve(ax, node.x, node.y, node.state)
            state_tag = "CLOSED" if node.state == "closed" else "OPEN"
            lbl_text = f"{node.label} ({state_tag})"
            lbl_y = node.y - hh - 0.22
        elif node.kind == "heat_exchanger":
            hw, hh = _draw_heat_exchanger(ax, node.x, node.y)
            lbl_text = node.label
            lbl_y = node.y - hh - 0.22
        elif node.kind == "tjunction":
            hw, hh = _draw_tjunction(ax, node.x, node.y)
            lbl_text = node.label
            # Place diagonally away from the vertical branch pipe
            vdir = tj_vert_dir.get(node.id, -1)
            lbl_x = node.x - 0.42
            lbl_y = node.y + (0.34 if vdir < 0 else -0.34)
        else:  # sensor
            hw, hh = _draw_sensor(ax, node)
            # Tag inside bubble + reading directly above bubble
            ax.text(
                node.x,
                node.y + 0.09,
                node.label.split("-")[0],
                fontsize=7.2,
                fontweight="bold",
                fontfamily="monospace",
                color="#4c1d95",
                ha="center",
                va="center",
                zorder=7,
            )
            ax.text(
                node.x,
                node.y - 0.11,
                node.label.split("-")[1],
                fontsize=6.8,
                fontfamily="monospace",
                color="#4c1d95",
                ha="center",
                va="center",
                zorder=7,
            )
            lbl_text = f"{node.label}: {node.reading}" if node.reading else node.label
            lbl_y = node.y + hh + 0.18

        node.symbol_bbox = data_box_to_px(
            node.x - hw, node.y - hh, node.x + hw, node.y + hh
        )

        txt = ax.text(
            lbl_x,
            lbl_y,
            lbl_text,
            fontsize=8.0 if node.kind != "sensor" else 7.4,
            fontweight="bold",
            fontfamily="monospace",
            color="#991b1b" if (node.kind == "valve" and node.state == "closed") else "#111827",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.14",
                facecolor="#ffffff",
                edgecolor="#d1d5db",
                linewidth=0.6,
                alpha=0.95,
            ),
            zorder=8,
        )
        fig.canvas.draw()
        node.label_bbox = artist_to_px(txt)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)

    img = Image.open(buf).convert("RGB")
    img = _apply_scan_perturbation(img, perturb_cfg, seed=graph.seed)

    # Apply the exact same PIL skew rotation to all stored bounding boxes & pixel waypoints
    angle_deg = _get_rotation_angle_deg(perturb_cfg, graph.seed)
    if angle_deg != 0.0:
        w, h = graph.image_width, graph.image_height
        if graph.title_bbox is not None:
            graph.title_bbox = _rotate_bbox_pil(graph.title_bbox, angle_deg, w, h)
        if graph.legend_bbox is not None:
            graph.legend_bbox = _rotate_bbox_pil(graph.legend_bbox, angle_deg, w, h)
        for node in graph.nodes:
            if node.symbol_bbox is not None:
                node.symbol_bbox = _rotate_bbox_pil(node.symbol_bbox, angle_deg, w, h)
            if node.label_bbox is not None:
                node.label_bbox = _rotate_bbox_pil(node.label_bbox, angle_deg, w, h)
        for edge in graph.edges:
            if edge.label_bbox is not None:
                edge.label_bbox = _rotate_bbox_pil(edge.label_bbox, angle_deg, w, h)
            if edge.waypoints_px:
                edge.waypoints_px = [
                    _rotate_point_pil(px, py, angle_deg, w, h)
                    for px, py in edge.waypoints_px
                ]

    img.save(out_path, format="PNG")

    graph.image_path = out_path.as_posix()
    return graph
