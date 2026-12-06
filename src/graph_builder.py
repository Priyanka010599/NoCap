"""Deterministic seeded P&ID DAG generator with pipe crossings vs T-junctions."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import networkx as nx

from src.schemas import CrossingSpec, EdgeSpec, GraphSpec, NodeSpec

COL_SPACING = 2.6
ROW_SPACING = 2.4
MARGIN_X = 1.4
MARGIN_Y = 1.6


def _grid_xy(row: int, col: int, rows: int) -> tuple[float, float]:
    """Convert (row, col) to logical Cartesian coordinates (row 0 at top)."""
    x = MARGIN_X + col * COL_SPACING
    y = MARGIN_Y + (rows - 1 - row) * ROW_SPACING
    return round(x, 3), round(y, 3)


def compute_graph_hash(graph: GraphSpec) -> str:
    """Deterministic SHA-256 hash of a graph's topology and node attributes."""
    payload = {
        "diagram_id": graph.diagram_id,
        "seed": graph.seed,
        "complexity": graph.complexity,
        "perturbation": graph.perturbation,
        "nodes": [
            {
                "id": n.id,
                "kind": n.kind,
                "label": n.label,
                "row": n.row,
                "col": n.col,
                "state": n.state,
                "subtype": n.subtype,
                "reading": n.reading,
                "attached_to": n.attached_to,
            }
            for n in graph.nodes
        ],
        "edges": [
            {
                "id": e.id,
                "pipe_id": e.pipe_id,
                "source": e.source,
                "target": e.target,
                "line_style": e.line_style,
            }
            for e in graph.edges
        ],
        "crossings": [
            {
                "id": c.id,
                "horizontal_edge_id": c.horizontal_edge_id,
                "vertical_edge_id": c.vertical_edge_id,
                "is_connected": c.is_connected,
            }
            for c in graph.crossings
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def graph_to_networkx(
    graph: GraphSpec, respect_closed_valves: bool = True
) -> nx.DiGraph:
    """Build a directed process-flow graph (excluding instrument lines)."""
    g = nx.DiGraph()
    node_map = {n.id: n for n in graph.nodes}
    for n in graph.nodes:
        if n.kind == "sensor":
            continue
        g.add_node(n.id, **n.model_dump())

    for e in graph.edges:
        if e.line_style != "process":
            continue
        src_node = node_map.get(e.source)
        dst_node = node_map.get(e.target)
        if src_node is None or dst_node is None:
            continue
        if respect_closed_valves:
            if src_node.kind == "valve" and src_node.state == "closed":
                continue
        g.add_edge(e.source, e.target, edge_id=e.id, pipe_id=e.pipe_id)
    return g


def build_pid_graph(
    diagram_id: str,
    seed: int,
    complexity_cfg: dict[str, Any],
    perturbation: str,
    image_width: int = 1400,
    image_height: int = 920,
) -> GraphSpec:
    """Generate a deterministic synthetic P&ID graph with crossings & T-junctions."""
    rng = random.Random(seed)
    complexity = complexity_cfg["name"]
    rows = int(complexity_cfg["rows"])
    cols = int(complexity_cfg["cols"])

    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    crossings: list[CrossingSpec] = []

    # Seeded starting offsets per diagram so tag IDs cannot be guessed without the image
    counters = {
        "tank": 100 + rng.randint(1, 79),
        "sink": 200 + rng.randint(1, 79),
        "pump": 100 + rng.randint(1, 79),
        "valve": 100 + rng.randint(1, 79),
        "heat_exchanger": 100 + rng.randint(1, 79),
        "tjunction": 10 + rng.randint(1, 69),
        "PT": 200 + rng.randint(1, 79),
        "TT": 300 + rng.randint(1, 79),
        "FT": 400 + rng.randint(1, 79),
        "pipe": 100 + rng.randint(1, 69),
    }

    def next_tag(prefix: str, key: str) -> str:
        val = counters[key]
        counters[key] += 1
        return f"{prefix}-{val:03d}" if key != "tjunction" else f"{prefix}-{val:02d}"

    # Decide interior cell roles deterministically
    interior_cells = [(r, c) for r in range(rows) for c in range(1, cols - 1)]
    rng.shuffle(interior_cells)

    target_pumps = int(complexity_cfg.get("num_pumps", 1))
    target_valves = int(complexity_cfg.get("num_valves", 2))
    target_hx = int(complexity_cfg.get("num_heat_exchangers", 1))
    target_tjunctions = int(complexity_cfg.get("force_tjunctions", 1))
    target_crossings = int(complexity_cfg.get("force_crossings", 1))
    target_sensors = int(complexity_cfg.get("num_sensors", 2))

    required_cells = (2 * target_tjunctions) + target_pumps + target_hx + target_valves
    if required_cells > len(interior_cells):
        raise ValueError(
            f"Infeasible complexity config '{complexity}': requires {required_cells} interior cells "
            f"(2*{target_tjunctions} tjunctions + {target_pumps} pumps + {target_hx} HX + "
            f"{target_valves} valves), but {rows}x{cols} grid only has {len(interior_cells)} interior cells."
        )
    if target_tjunctions > max(0, cols - 2):
        raise ValueError(
            f"Infeasible complexity config '{complexity}': force_tjunctions={target_tjunctions} "
            f"exceeds available interior columns ({max(0, cols - 2)})."
        )

    cell_roles: dict[tuple[int, int], str] = {}

    # 1. Reserve column pairs for required T-junctions (vertical connections between adjacent rows)
    tjunction_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    candidate_t_cols = list(range(1, cols - 1))
    rng.shuffle(candidate_t_cols)
    used_t_cells: set[tuple[int, int]] = set()
    for c in candidate_t_cols:
        if len(tjunction_pairs) >= target_tjunctions:
            break
        r_top = rng.randint(0, rows - 2)
        r_bot = r_top + 1
        if (r_top, c) not in used_t_cells and (r_bot, c) not in used_t_cells:
            tjunction_pairs.append(((r_top, c), (r_bot, c)))
            used_t_cells.add((r_top, c))
            used_t_cells.add((r_bot, c))
            cell_roles[(r_top, c)] = "tjunction"
            cell_roles[(r_bot, c)] = "tjunction"

    if len(tjunction_pairs) < target_tjunctions:
        raise ValueError(
            f"Could not place {target_tjunctions} T-junction pairs in {rows}x{cols} grid."
        )

    remaining_cells = [cell for cell in interior_cells if cell not in cell_roles]

    def assign_role(role: str, count: int) -> None:
        if count > len(remaining_cells):
            raise ValueError(
                f"Infeasible config '{complexity}': cannot place {count} '{role}' nodes "
                f"with only {len(remaining_cells)} interior cells remaining."
            )
        for _ in range(count):
            cell = remaining_cells.pop(0)
            cell_roles[cell] = role

    # 2. Assign required equipment FIRST: pumps, heat exchangers, then minimum valves (spreading across rows)
    assign_role("pump", target_pumps)
    assign_role("heat_exchanger", target_hx)

    valves_left = target_valves
    for r in range(rows):
        if valves_left <= 0:
            break
        row_avail = [cell for cell in remaining_cells if cell[0] == r]
        if row_avail:
            chosen = row_avail[0]
            remaining_cells.remove(chosen)
            cell_roles[chosen] = "valve"
            valves_left -= 1
    assign_role("valve", valves_left)

    # 3. Fill any leftover optional interior cells with valves or pumps
    while remaining_cells:
        cell = remaining_cells.pop(0)
        cell_roles[cell] = rng.choice(["valve", "pump"])

    # Build grid nodes
    grid_nodes: dict[tuple[int, int], NodeSpec] = {}
    valve_nodes: list[NodeSpec] = []

    for r in range(rows):
        for c in range(cols):
            x, y = _grid_xy(r, c, rows)
            if c == 0:
                tag = next_tag("TK", "tank")
                node = NodeSpec(
                    id=tag,
                    kind="tank",
                    label=tag,
                    row=r,
                    col=c,
                    x=x,
                    y=y,
                    state="source",
                    subtype="feed_tank",
                )
            elif c == cols - 1:
                tag = next_tag("TK", "sink")
                node = NodeSpec(
                    id=tag,
                    kind="sink",
                    label=tag,
                    row=r,
                    col=c,
                    x=x,
                    y=y,
                    state="receiving",
                    subtype="product_vessel",
                )
            else:
                role = cell_roles[(r, c)]
                if role == "pump":
                    tag = next_tag("P", "pump")
                    node = NodeSpec(
                        id=tag,
                        kind="pump",
                        label=tag,
                        row=r,
                        col=c,
                        x=x,
                        y=y,
                        state="running",
                        subtype="centrifugal",
                    )
                elif role == "valve":
                    tag = next_tag("V", "valve")
                    subtype = rng.choice(["gate", "ball"])
                    node = NodeSpec(
                        id=tag,
                        kind="valve",
                        label=tag,
                        row=r,
                        col=c,
                        x=x,
                        y=y,
                        state="open",
                        subtype=subtype,
                    )
                    valve_nodes.append(node)
                elif role == "heat_exchanger":
                    tag = next_tag("HX", "heat_exchanger")
                    node = NodeSpec(
                        id=tag,
                        kind="heat_exchanger",
                        label=tag,
                        row=r,
                        col=c,
                        x=x,
                        y=y,
                        state="normal",
                        subtype="shell_tube",
                    )
                else:
                    tag = next_tag("J", "tjunction")
                    node = NodeSpec(
                        id=tag,
                        kind="tjunction",
                        label=tag,
                        row=r,
                        col=c,
                        x=x,
                        y=y,
                        state="connected",
                        subtype="tee",
                    )
            grid_nodes[(r, c)] = node
            nodes.append(node)

    # Vary closed-valve count per diagram (seeded range) so component_count is non-constant
    if len(valve_nodes) >= 2:
        max_closed = max(1, min(len(valve_nodes) - 1, round(len(valve_nodes) * 0.65)))
        num_closed = rng.randint(0, max_closed)
        closed_candidates = list(valve_nodes)
        rng.shuffle(closed_candidates)
        for v in closed_candidates[:num_closed]:
            v.state = "closed"

    # 1. Create horizontal process pipes along each row (left-to-right)
    horiz_edge_lookup: dict[tuple[int, int], EdgeSpec] = {}
    edge_idx = 1

    for r in range(rows):
        for c in range(cols - 1):
            src = grid_nodes[(r, c)]
            dst = grid_nodes[(r, c + 1)]
            pipe_id = next_tag("L", "pipe")
            edge = EdgeSpec(
                id=f"E-{edge_idx:03d}",
                pipe_id=pipe_id,
                source=src.id,
                target=dst.id,
                waypoints=[(src.x, src.y), (dst.x, dst.y)],
                line_style="process",
                has_arrow=True,
            )
            edge_idx += 1
            edges.append(edge)
            horiz_edge_lookup[(r, c)] = edge

    # 2. Create vertical T-junction branch pipes (explicitly CONNECTED)
    for (r_top, c), (r_bot, _) in tjunction_pairs:
        src = grid_nodes[(r_top, c)]
        dst = grid_nodes[(r_bot, c)]
        # Deterministic direction: top->bottom or bottom->top
        if rng.random() < 0.5:
            src, dst = dst, src
        pipe_id = next_tag("L", "pipe")
        edge = EdgeSpec(
            id=f"E-{edge_idx:03d}",
            pipe_id=pipe_id,
            source=src.id,
            target=dst.id,
            waypoints=[(src.x, src.y), (dst.x, dst.y)],
            line_style="process",
            has_arrow=True,
        )
        edge_idx += 1
        edges.append(edge)

    # 3. Create explicit non-connecting pipe crossings (BRIDGE JUMPS)
    # A vertical crossover pipe leaves a node on row_a, travels horizontally to the midpoint
    # between col c and c+1, goes vertically across at least one intermediate horizontal pipe
    # (without connecting!), and enters a node on row_b.
    crossing_idx = 1
    used_crossing_cols: set[int] = set()
    candidate_cross_cols = list(range(0, cols - 2))
    rng.shuffle(candidate_cross_cols)

    for c in candidate_cross_cols:
        if len(crossings) >= target_crossings:
            break
        if c in used_crossing_cols:
            continue

        x_mid = round((_grid_xy(0, c, rows)[0] + _grid_xy(0, c + 1, rows)[0]) / 2.0, 3)

        if rows >= 3:
            # Route from (r_a, c) -> (x_mid, y_a) -> (x_mid, y_b) -> (r_b, c+1)
            # crossing row r_mid horizontally between c and c+1!
            r_a = 0
            r_b = rows - 1
            if rows >= 4 and rng.random() < 0.5:
                r_a = rng.choice([0, 1])
                r_b = r_a + 2
            src = grid_nodes[(r_a, c)]
            dst = grid_nodes[(r_b, c + 1)]
            # Keep DAG property (strictly increasing col from c to c+1)
            pipe_id = next_tag("L", "pipe")
            waypoints = [
                (src.x, src.y),
                (x_mid, src.y),
                (x_mid, dst.y),
                (dst.x, dst.y),
            ]
            edge = EdgeSpec(
                id=f"E-{edge_idx:03d}",
                pipe_id=pipe_id,
                source=src.id,
                target=dst.id,
                waypoints=waypoints,
                line_style="process",
                has_arrow=True,
            )
            edge_idx += 1
            edges.append(edge)

            # Record every intermediate horizontal pipe crossed at x_mid
            for r_mid in range(min(r_a, r_b) + 1, max(r_a, r_b)):
                h_edge = horiz_edge_lookup[(r_mid, c)]
                _, y_mid = _grid_xy(r_mid, c, rows)
                crossings.append(
                    CrossingSpec(
                        id=f"X-{crossing_idx:02d}",
                        horizontal_edge_id=h_edge.id,
                        vertical_edge_id=edge.id,
                        x=x_mid,
                        y=y_mid,
                        is_connected=False,
                    )
                )
                crossing_idx += 1
            used_crossing_cols.add(c)
        else:
            # rows == 2: Route from (0, c) down across row 1's horizontal pipe (c -> c+1)
            # to a lower bypass lane, then right and up into (1, c+2)
            if c + 2 >= cols:
                continue
            src = grid_nodes[(0, c)]
            dst = grid_nodes[(1, c + 2)]
            y_row1 = _grid_xy(1, c, rows)[1]
            y_bypass = round(y_row1 - 1.05, 3)
            x_up = round((_grid_xy(1, c + 1, rows)[0] + dst.x) / 2.0, 3)
            pipe_id = next_tag("L", "pipe")
            waypoints = [
                (src.x, src.y),
                (x_mid, src.y),
                (x_mid, y_bypass),
                (x_up, y_bypass),
                (x_up, dst.y),
                (dst.x, dst.y),
            ]
            edge = EdgeSpec(
                id=f"E-{edge_idx:03d}",
                pipe_id=pipe_id,
                source=src.id,
                target=dst.id,
                waypoints=waypoints,
                line_style="process",
                has_arrow=True,
            )
            edge_idx += 1
            edges.append(edge)
            h_edge = horiz_edge_lookup[(1, c)]
            crossings.append(
                CrossingSpec(
                    id=f"X-{crossing_idx:02d}",
                    horizontal_edge_id=h_edge.id,
                    vertical_edge_id=edge.id,
                    x=x_mid,
                    y=y_row1,
                    is_connected=False,
                )
            )
            crossing_idx += 1
            used_crossing_cols.add(c)

    # 4. Attach sensors above selected non-junction interior/equipment nodes (seeded count variation)
    sensor_hosts = [
        n
        for n in nodes
        if n.kind in ("pump", "heat_exchanger", "tank", "valve")
        and n.col < cols - 1
    ]
    rng.shuffle(sensor_hosts)
    min_sensors = max(1, target_sensors - 1)
    max_sensors = min(len(sensor_hosts), target_sensors + 1)
    actual_sensors = rng.randint(min_sensors, max(min_sensors, max_sensors)) if sensor_hosts else 0
    sensor_types = [
        ("PT", "pressure", lambda r: f"{r.uniform(1.5, 9.5):.1f} bar"),
        ("TT", "temperature", lambda r: f"{r.randint(35, 145)} C"),
        ("FT", "flow", lambda r: f"{r.randint(40, 260)} L/m"),
    ]
    for i, host in enumerate(sensor_hosts[:actual_sensors]):
        prefix, subtype, gen_val = sensor_types[i % len(sensor_types)]
        tag = next_tag(prefix, prefix)
        reading = gen_val(rng)
        sx = host.x
        sy = round(host.y + 0.92, 3)
        sensor = NodeSpec(
            id=tag,
            kind="sensor",
            label=tag,
            row=host.row,
            col=host.col,
            x=sx,
            y=sy,
            state="active",
            subtype=subtype,
            reading=reading,
            attached_to=host.id,
        )
        nodes.append(sensor)
        edges.append(
            EdgeSpec(
                id=f"E-{edge_idx:03d}",
                pipe_id=f"I-{edge_idx:03d}",
                source=host.id,
                target=sensor.id,
                waypoints=[(host.x, host.y + 0.28), (sx, sy - 0.28)],
                line_style="instrument",
                has_arrow=False,
            )
        )
        edge_idx += 1

    graph = GraphSpec(
        diagram_id=diagram_id,
        seed=seed,
        complexity=complexity,
        perturbation=perturbation,
        rows=rows,
        cols=cols,
        nodes=nodes,
        edges=edges,
        crossings=crossings,
        image_width=image_width,
        image_height=image_height,
        metadata={
            "num_tanks": sum(1 for n in nodes if n.kind in ("tank", "sink")),
            "num_pumps": sum(1 for n in nodes if n.kind == "pump"),
            "num_valves": sum(1 for n in nodes if n.kind == "valve"),
            "num_closed_valves": sum(
                1 for n in nodes if n.kind == "valve" and n.state == "closed"
            ),
            "num_heat_exchangers": sum(1 for n in nodes if n.kind == "heat_exchanger"),
            "num_sensors": sum(1 for n in nodes if n.kind == "sensor"),
            "num_tjunctions": sum(1 for n in nodes if n.kind == "tjunction"),
            "num_crossings": len(crossings),
        },
    )
    return graph
