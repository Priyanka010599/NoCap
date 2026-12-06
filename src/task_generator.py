"""Programmatic Q&A + verifiable ground-truth synthesizer for P&ID graphs."""

from __future__ import annotations

import random

import networkx as nx

from src.graph_builder import compute_graph_hash, graph_to_networkx
from src.schemas import GraphSpec, TaskItem


def _find_single_valve_cuts(
    graph: GraphSpec, src: str, dst: str
) -> list[str]:
    """Return all currently OPEN valve IDs whose individual closure blocks src -> dst."""
    g_live = graph_to_networkx(graph, respect_closed_valves=True)
    if not nx.has_path(g_live, src, dst):
        return []

    open_valves = [n.id for n in graph.nodes if n.kind == "valve" and n.state == "open"]
    cuts: list[str] = []
    for vid in open_valves:
        if vid not in g_live:
            continue
        g_mod = g_live.copy()
        # Closing a valve removes all outgoing process flow from that valve
        g_mod.remove_edges_from(list(g_mod.out_edges(vid)))
        if not nx.has_path(g_mod, src, dst):
            cuts.append(vid)
    return sorted(cuts)


def generate_tasks_for_graph(
    graph: GraphSpec, max_tasks: int = 5
) -> list[TaskItem]:
    """Deterministically generate verifiable visual reasoning tasks for a GraphSpec."""
    rng = random.Random(graph.seed + 104729)
    ghash = compute_graph_hash(graph)
    g_live = graph_to_networkx(graph, respect_closed_valves=True)
    edge_by_id = {e.id: e for e in graph.edges}

    tanks = [n.id for n in graph.nodes if n.kind == "tank"]
    sinks = [n.id for n in graph.nodes if n.kind == "sink"]
    sensors = [n for n in graph.nodes if n.kind == "sensor"]
    tjunctions = [n for n in graph.nodes if n.kind == "tjunction"]

    tasks: list[TaskItem] = []

    def add_task(
        suffix: str,
        task_type: str,
        question: str,
        answer_type: str,
        ground_truth: str,
        acceptable_answers: list[str] | None = None,
        metadata: dict | None = None,
    ) -> None:
        if len(tasks) >= max_tasks:
            return
        acc = acceptable_answers if acceptable_answers else [ground_truth]
        tasks.append(
            TaskItem(
                task_id=f"{graph.diagram_id}__{suffix}",
                diagram_id=graph.diagram_id,
                seed=graph.seed,
                complexity=graph.complexity,
                perturbation=graph.perturbation,
                task_type=task_type,  # type: ignore[arg-type]
                question=question,
                answer_type=answer_type,  # type: ignore[arg-type]
                ground_truth=ground_truth,
                acceptable_answers=acc,
                image_path=graph.image_path,
                graph_hash=ghash,
                metadata=metadata or {},
            )
        )

    # 1. Flow Reachability (YES / NO)
    reachable_pairs: list[tuple[str, str]] = []
    blocked_pairs: list[tuple[str, str]] = []
    for t in tanks:
        for s in sinks:
            if nx.has_path(g_live, t, s):
                reachable_pairs.append((t, s))
            else:
                blocked_pairs.append((t, s))

    want_yes = (graph.seed % 2 == 0)
    chosen_pair: tuple[str, str] | None = None
    if want_yes and reachable_pairs:
        chosen_pair = rng.choice(reachable_pairs)
        gt = "YES"
    elif (not want_yes) and blocked_pairs:
        chosen_pair = rng.choice(blocked_pairs)
        gt = "NO"
    elif reachable_pairs:
        chosen_pair = rng.choice(reachable_pairs)
        gt = "YES"
    elif blocked_pairs:
        chosen_pair = rng.choice(blocked_pairs)
        gt = "NO"

    if chosen_pair is not None:
        src, dst = chosen_pair
        hop_len = (
            nx.shortest_path_length(g_live, src, dst)
            if gt == "YES"
            else -1
        )
        add_task(
            suffix="flow_reachability",
            task_type="flow_reachability",
            question=(
                f"With the valves in their currently shown OPEN/CLOSED states, "
                f"can process fluid flow from {src} to {dst} following the directional "
                f"flow arrows? Answer YES or NO."
            ),
            answer_type="yes_no",
            ground_truth=gt,
            metadata={"source": src, "target": dst, "hop_depth": hop_len},
        )

    # 2. Valve Isolation (tag_id or counterfactual yes_no)
    iso_candidates: list[tuple[str, str, list[str]]] = []
    for src, dst in reachable_pairs:
        cuts = _find_single_valve_cuts(graph, src, dst)
        if cuts:
            iso_candidates.append((src, dst, cuts))

    if iso_candidates:
        src, dst, cuts = rng.choice(iso_candidates)
        add_task(
            suffix="valve_isolation",
            task_type="valve_isolation",
            question=(
                f"Which single currently OPEN valve can be closed to completely block "
                f"process flow from {src} to {dst}? Reply with the valve tag ID only "
                f"(format: V-9XX)."
            ),
            answer_type="tag_id",
            ground_truth=cuts[0],
            acceptable_answers=cuts,
            metadata={"source": src, "target": dst, "all_valid_cuts": cuts},
        )
    else:
        # Fallback counterfactual isolation check ONLY on a currently reachable pair
        open_valves = [n.id for n in graph.nodes if n.kind == "valve" and n.state == "open"]
        if open_valves and reachable_pairs:
            src, dst = rng.choice(reachable_pairs)
            v = rng.choice(open_valves)
            g_mod = g_live.copy()
            if v in g_mod:
                g_mod.remove_edges_from(list(g_mod.out_edges(v)))
            still_flows = nx.has_path(g_mod, src, dst)
            add_task(
                suffix="valve_isolation",
                task_type="valve_isolation",
                question=(
                    f"If valve {v} were closed, could process fluid still flow from "
                    f"{src} to {dst}? Answer YES or NO."
                ),
                answer_type="yes_no",
                ground_truth="YES" if still_flows else "NO",
                metadata={"valve": v, "source": src, "target": dst},
            )

    # 3. Crossing vs T-junction Disambiguation (YES = connected T-junction, NO = bridge jump)
    ask_bridge = (graph.seed % 2 == 1)
    crossing_added = False

    if (ask_bridge or not tjunctions) and graph.crossings:
        cx = rng.choice(graph.crossings)
        h_edge = edge_by_id[cx.horizontal_edge_id]
        v_edge = edge_by_id[cx.vertical_edge_id]
        add_task(
            suffix="crossing_disambiguation",
            task_type="crossing_disambiguation",
            question=(
                f"Do process pipes {h_edge.pipe_id} and {v_edge.pipe_id} physically "
                f"connect at their intersection (T-junction), or does one cross over "
                f"the other without connecting? Answer YES if they connect, or NO if "
                f"they do not connect."
            ),
            answer_type="yes_no",
            ground_truth="NO",
            metadata={
                "pipe_a": h_edge.pipe_id,
                "pipe_b": v_edge.pipe_id,
                "intersection_kind": "bridge_crossing",
            },
        )
        crossing_added = True

    if not crossing_added and tjunctions:
        tj = rng.choice(tjunctions)
        incident = [
            e
            for e in graph.edges
            if e.line_style == "process" and (e.source == tj.id or e.target == tj.id)
        ]
        # Prefer pairing one horizontal and one vertical edge meeting at tj
        horiz = [
            e
            for e in incident
            if abs(e.waypoints[0][1] - e.waypoints[-1][1]) < 1e-2
        ]
        vert = [
            e
            for e in incident
            if abs(e.waypoints[0][0] - e.waypoints[-1][0]) < 1e-2
        ]
        if horiz and vert:
            pa, pb = horiz[0].pipe_id, vert[0].pipe_id
            add_task(
                suffix="crossing_disambiguation",
                task_type="crossing_disambiguation",
                question=(
                    f"Do process pipes {pa} and {pb} physically connect at their "
                    f"intersection (T-junction), or does one cross over the other "
                    f"without connecting? Answer YES if they connect, or NO if they "
                    f"do not connect."
                ),
                answer_type="yes_no",
                ground_truth="YES",
                metadata={
                    "pipe_a": pa,
                    "pipe_b": pb,
                    "intersection_kind": "tjunction",
                    "junction_id": tj.id,
                },
            )

    # 4. Sensor Tag / Reading Extraction (tests small-font OCR under scan degradation)
    if sensors:
        sensor = rng.choice(sensors)
        if graph.seed % 2 == 0 and sensor.reading:
            reading_format = {"pressure": "0.0 bar", "temperature": "0 C", "flow": "0 L/m"}[sensor.subtype]
            add_task(
                suffix="sensor_tag_reading",
                task_type="sensor_tag_reading",
                question=(
                    f"What numerical reading (including units) is displayed for the "
                    f"{sensor.subtype} sensor attached to {sensor.attached_to}? "
                    f"Reply with the reading and unit only (format: {reading_format})."
                ),
                answer_type="reading",
                ground_truth=sensor.reading,
                metadata={"sensor_id": sensor.id, "attached_to": sensor.attached_to},
            )
        else:
            add_task(
                suffix="sensor_tag_reading",
                task_type="sensor_tag_reading",
                question=(
                    f"What is the instrument tag ID of the {sensor.subtype} sensor "
                    f"attached to {sensor.attached_to}? Reply with the tag ID only "
                    f"(format: XX-999)."
                ),
                answer_type="tag_id",
                ground_truth=sensor.id,
                metadata={"sensor_id": sensor.id, "attached_to": sensor.attached_to},
            )

    # 5. Component Count (integer)
    count_modes = [
        (
            "closed_valves",
            "How many CLOSED valves (filled red symbols labeled CLOSED) are shown in this P&ID schematic? Reply with a single integer.",
            sum(1 for n in graph.nodes if n.kind == "valve" and n.state == "closed"),
        ),
        (
            "pumps",
            "How many pumps (circular symbols with an internal triangle) are shown in this P&ID schematic? Reply with a single integer.",
            sum(1 for n in graph.nodes if n.kind == "pump"),
        ),
        (
            "sensors",
            "How many instrument sensors (purple circular bubbles on dashed lines) are shown in this P&ID schematic? Reply with a single integer.",
            sum(1 for n in graph.nodes if n.kind == "sensor"),
        ),
    ]
    mode_idx = graph.seed % len(count_modes)
    mode_name, q_text, cnt = count_modes[mode_idx]
    add_task(
        suffix="component_count",
        task_type="component_count",
        question=q_text,
        answer_type="integer",
        ground_truth=str(cnt),
        metadata={"count_target": mode_name},
    )

    # If any task (e.g., valve_isolation when no reachable path exists) was skipped,
    # backfill with a distinct component_count target so each diagram still gets max_tasks.
    if len(tasks) < max_tasks:
        alt_idx = (mode_idx + 1) % len(count_modes)
        alt_name, alt_q, alt_cnt = count_modes[alt_idx]
        add_task(
            suffix="component_count_alt",
            task_type="component_count",
            question=alt_q,
            answer_type="integer",
            ground_truth=str(alt_cnt),
            metadata={"count_target": alt_name},
        )

    return tasks
