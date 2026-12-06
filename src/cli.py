"""Single-command CLI for Visual Task Factory: generate, validate, evaluate, analyze, run-all."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.analyzer import analyze_results
from src.evaluator import evaluate_tasks
from src.graph_builder import build_pid_graph
from src.renderer import render_pid_diagram
from src.schemas import GraphSpec, TaskItem
from src.task_generator import generate_tasks_for_graph
from src.validator import validate_dataset


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cmd_generate(
    cfg: dict[str, Any],
    seed_override: int | None = None,
    num_tasks_override: int | None = None,
) -> tuple[list[GraphSpec], list[TaskItem]]:
    gen_cfg = cfg["generation"]
    paths = cfg["paths"]
    outputs_dir = Path(paths["outputs_dir"])
    images_dir = Path(paths["images_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    master_seed = int(seed_override) if seed_override is not None else int(gen_cfg["master_seed"])
    diagrams_per_cell = int(gen_cfg["diagrams_per_cell"])
    tasks_per_diagram = int(gen_cfg["tasks_per_diagram"])
    img_w = int(gen_cfg["image_width"])
    img_h = int(gen_cfg["image_height"])
    dpi = int(gen_cfg.get("dpi", 140))

    n_cells = len(gen_cfg["complexity_levels"]) * len(gen_cfg["perturbation_levels"])
    if num_tasks_override is not None and num_tasks_override > 0:
        min_diagrams = max(1, (num_tasks_override + tasks_per_diagram - 1) // tasks_per_diagram)
        diagrams_per_cell = max(1, (min_diagrams + n_cells - 1) // n_cells)

    graphs: list[GraphSpec] = []
    tasks_by_cell: list[list[TaskItem]] = []

    idx = 0
    for c_cfg in gen_cfg["complexity_levels"]:
        for p_cfg in gen_cfg["perturbation_levels"]:
            cell_tasks: list[TaskItem] = []
            for rep in range(diagrams_per_cell):
                idx += 1
                item_seed = master_seed + idx * 97
                diagram_id = f"pid_{c_cfg['name']}_{p_cfg['name']}_{rep + 1:02d}"
                graph = build_pid_graph(
                    diagram_id=diagram_id,
                    seed=item_seed,
                    complexity_cfg=c_cfg,
                    perturbation=p_cfg["name"],
                    image_width=img_w,
                    image_height=img_h,
                )
                img_path = images_dir / f"{diagram_id}.png"
                graph = render_pid_diagram(graph, p_cfg, img_path, dpi=dpi)
                graphs.append(graph)
                cell_tasks.extend(
                    generate_tasks_for_graph(graph, max_tasks=tasks_per_diagram)
                )
            tasks_by_cell.append(cell_tasks)

    if num_tasks_override is not None and num_tasks_override > 0:
        # Balanced round-robin selection across all (complexity x perturbation) cells
        tasks: list[TaskItem] = []
        round_idx = 0
        while len(tasks) < num_tasks_override:
            added_any = False
            for bucket in tasks_by_cell:
                if round_idx < len(bucket) and len(tasks) < num_tasks_override:
                    tasks.append(bucket[round_idx])
                    added_any = True
            if not added_any:
                break
            round_idx += 1
    else:
        tasks = [t for bucket in tasks_by_cell for t in bucket]

    graphs_path = outputs_dir / "graphs.json"
    graphs_path.write_text(
        json.dumps([g.model_dump() for g in graphs], indent=2), encoding="utf-8"
    )

    dataset_path = Path(paths["dataset_file"])
    with open(dataset_path, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")

    print(
        f"[generate] Created {len(graphs)} P&ID diagrams and {len(tasks)} tasks "
        f"(seed={master_seed}) -> {dataset_path}"
    )
    return graphs, tasks


def _load_graphs_and_tasks(cfg: dict[str, Any]) -> tuple[list[GraphSpec], list[TaskItem]]:
    paths = cfg["paths"]
    graphs_path = Path(paths["outputs_dir"]) / "graphs.json"
    dataset_path = Path(paths["dataset_file"])
    raw_graphs = json.loads(graphs_path.read_text(encoding="utf-8"))
    graphs = [GraphSpec.model_validate(g) for g in raw_graphs]
    tasks = [
        TaskItem.model_validate_json(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return graphs, tasks


def cmd_validate(cfg: dict[str, Any]) -> int:
    graphs, tasks = _load_graphs_and_tasks(cfg)
    report, valid_tasks = validate_dataset(
        graphs=graphs,
        tasks=tasks,
        val_cfg=cfg["validation"],
        output_dir=cfg["paths"]["validation_dir"],
    )
    # Persist filtered valid tasks back to dataset.jsonl if any were rejected
    if report.rejected_tasks > 0:
        dataset_path = Path(cfg["paths"]["dataset_file"])
        with open(dataset_path, "w", encoding="utf-8") as f:
            for t in valid_tasks:
                f.write(t.model_dump_json() + "\n")

    status = "PASS" if report.passed else "FAIL"
    print(
        f"[validate] Status={status} | Diagrams={report.passed_diagrams}/{report.total_diagrams} | "
        f"Tasks={report.passed_tasks}/{report.total_tasks} | Blind-Text Acc={report.blind_text_accuracy:.1%}"
    )
    return 0 if report.passed else 1


def cmd_evaluate(
    cfg: dict[str, Any], mock: bool = False, model_filter: list[str] | None = None
) -> None:
    _, tasks = _load_graphs_and_tasks(cfg)
    eval_cfg = cfg["evaluation"]
    model_configs = eval_cfg["models"]
    if model_filter:
        allowed = set(model_filter)
        model_configs = [m for m in model_configs if m["id"] in allowed]
    results = evaluate_tasks(
        tasks=tasks,
        model_configs=model_configs,
        mock=mock,
        timeout=float(eval_cfg.get("timeout_seconds", 45.0)),
        max_retries=int(eval_cfg.get("max_retries", 2)),
        temperature=float(eval_cfg.get("temperature", 0.0)),
        output_path=cfg["paths"]["eval_results_file"],
    )
    n_ok = sum(1 for r in results if r.is_correct)
    print(
        f"[evaluate] Completed {len(results)} evaluations (mode={'mock' if mock else 'live'}) | "
        f"Overall Hit Rate={n_ok}/{len(results)} -> {cfg['paths']['eval_results_file']}"
    )


def cmd_analyze(cfg: dict[str, Any]) -> None:
    paths = cfg["paths"]
    metrics = analyze_results(
        eval_results_path=paths["eval_results_file"],
        dataset_path=paths["dataset_file"],
        charts_dir=paths["charts_dir"],
        findings_md_path=paths["findings_report_file"],
        html_report_path=paths["html_report_file"],
    )
    print(
        f"[analyze] Generated charts in {paths['charts_dir']}, "
        f"{paths['findings_report_file']}, and {paths['html_report_file']}"
    )
    for m in metrics["models"]:
        o = metrics["overall"][m]
        print(f"  - {o['display_name']}: {o['accuracy']:.1%} ({o['correct']}/{o['total']})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visual-task-factory",
        description="Synthetic Industrial P&ID Visual Task Factory CLI",
    )
    parser.add_argument(
        "--config", default="config.yaml", help="Path to YAML configuration file."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate deterministic P&ID diagrams and Q&A dataset.")
    p_gen.add_argument("--seed", type=int, default=None, help="Override master seed from config.yaml.")
    p_gen.add_argument("--num-tasks", type=int, default=None, help="Target total number of tasks to generate.")

    sub.add_parser("validate", help="Run automated geometric, legibility, and blind-text quality gates.")

    p_eval = sub.add_parser("evaluate", help="Evaluate configured VLMs on the dataset.")
    p_eval.add_argument("--mock", action="store_true", help="Use deterministic offline mock VLM mode.")
    p_eval.add_argument("--models", default="", help="Comma-separated subset of model IDs to evaluate.")

    sub.add_parser("analyze", help="Compute accuracy matrices, charts, findings report, and HTML inspector.")

    p_all = sub.add_parser("run-all", help="Run full generate -> validate -> evaluate -> analyze pipeline.")
    p_all.add_argument("--mock", action="store_true", help="Use deterministic offline mock VLM mode.")
    p_all.add_argument("--models", default="", help="Comma-separated subset of model IDs to evaluate.")
    p_all.add_argument("--seed", type=int, default=None, help="Override master seed from config.yaml.")
    p_all.add_argument("--num-tasks", type=int, default=None, help="Target total number of tasks to generate.")

    p_ui = sub.add_parser("ui", help="Launch the interactive local Web UI workbench.")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_ui.add_argument("--open", dest="open_browser", action="store_true", help="Open browser automatically.")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "generate":
        cmd_generate(cfg, seed_override=args.seed, num_tasks_override=args.num_tasks)
        return 0
    if args.command == "validate":
        return cmd_validate(cfg)
    if args.command == "evaluate":
        m_filter = [x.strip() for x in args.models.split(",") if x.strip()] or None
        cmd_evaluate(cfg, mock=args.mock, model_filter=m_filter)
        return 0
    if args.command == "analyze":
        cmd_analyze(cfg)
        return 0
    if args.command == "run-all":
        cmd_generate(cfg, seed_override=args.seed, num_tasks_override=args.num_tasks)
        rc = cmd_validate(cfg)
        if rc != 0:
            print("[run-all] Validation gate failed; aborting evaluation.", file=sys.stderr)
            return rc
        m_filter = [x.strip() for x in args.models.split(",") if x.strip()] or None
        cmd_evaluate(cfg, mock=args.mock, model_filter=m_filter)
        cmd_analyze(cfg)
        return 0
    if args.command == "ui":
        from src.ui_server import serve_ui

        serve_ui(
            config_path=args.config,
            host=args.host,
            port=args.port,
            open_browser=args.open_browser,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
