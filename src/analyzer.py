"""Accuracy matrices, failure taxonomy, matplotlib PNG charts, findings_report.md, and static HTML inspector."""

from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.schemas import EvalResult, TaskItem

COMPLEXITY_ORDER = ["simple", "medium", "complex"]
PERTURBATION_ORDER = ["clean", "mild_scan", "heavy_scan"]
TASK_ORDER = [
    "flow_reachability",
    "valve_isolation",
    "crossing_disambiguation",
    "sensor_tag_reading",
    "component_count",
]


MOCK_BANNER_TEXT = "SIMULATED RESULTS — mock model, not real VLM output"


def _acc(items: list[EvalResult]) -> float:
    return (sum(1 for r in items if r.is_correct) / len(items)) if items else 0.0


def compute_metrics(results: list[EvalResult]) -> dict[str, Any]:
    """Compute structured accuracy matrices and failure taxonomy buckets."""
    models: list[str] = []
    display_map: dict[str, str] = {}
    for r in results:
        if r.model_id not in display_map:
            models.append(r.model_id)
            display_map[r.model_id] = r.model_display_name

    by_model: dict[str, list[EvalResult]] = defaultdict(list)
    for r in results:
        by_model[r.model_id].append(r)

    overall: dict[str, dict[str, Any]] = {}
    by_complexity: dict[str, dict[str, float]] = {}
    by_perturbation: dict[str, dict[str, float]] = {}
    by_task_type: dict[str, dict[str, float]] = {}
    grid_2d: dict[str, dict[str, dict[str, float]]] = {}
    failure_buckets: dict[str, dict[str, int]] = {}

    for m in models:
        m_res = by_model[m]
        overall[m] = {
            "display_name": display_map[m],
            "accuracy": round(_acc(m_res), 4),
            "correct": sum(1 for r in m_res if r.is_correct),
            "total": len(m_res),
            "avg_latency_ms": round(
                float(np.mean([r.latency_ms for r in m_res])) if m_res else 0.0, 1
            ),
            "total_tokens": sum(r.prompt_tokens + r.completion_tokens for r in m_res),
        }
        by_complexity[m] = {
            c: round(_acc([r for r in m_res if r.complexity == c]), 4)
            for c in COMPLEXITY_ORDER
        }
        by_perturbation[m] = {
            p: round(_acc([r for r in m_res if r.perturbation == p]), 4)
            for p in PERTURBATION_ORDER
        }
        by_task_type[m] = {
            t: round(_acc([r for r in m_res if r.task_type == t]), 4)
            for t in TASK_ORDER
        }
        grid_2d[m] = {
            c: {
                p: round(
                    _acc([r for r in m_res if r.complexity == c and r.perturbation == p]),
                    4,
                )
                for p in PERTURBATION_ORDER
            }
            for c in COMPLEXITY_ORDER
        }
        fb = Counter(r.failure_bucket for r in m_res if not r.is_correct and r.failure_bucket)
        failure_buckets[m] = dict(sorted(fb.items(), key=lambda kv: -kv[1]))

    by_task_perturbation: dict[str, dict[str, float]] = {
        t: {
            p: round(
                _acc([r for r in results if r.task_type == t and r.perturbation == p]),
                4,
            )
            for p in PERTURBATION_ORDER
        }
        for t in TASK_ORDER
    }

    return {
        "models": models,
        "display_map": display_map,
        "overall": overall,
        "by_complexity": by_complexity,
        "by_perturbation": by_perturbation,
        "by_task_type": by_task_type,
        "by_task_perturbation": by_task_perturbation,
        "grid_2d": grid_2d,
        "failure_buckets": failure_buckets,
    }


def generate_diagnostic_insights(metrics: dict[str, Any]) -> list[str]:
    """Compute data-driven diagnostic insights directly from evaluation metrics."""
    models = metrics["models"]
    display_map = metrics["display_map"]
    if not models:
        return ["No evaluation results available."]

    insights: list[str] = []

    # 1. Worst task type per model
    worst_parts: list[str] = []
    for m in models:
        bt = metrics["by_task_type"][m]
        worst_task, worst_acc = min(bt.items(), key=lambda kv: kv[1])
        worst_parts.append(f"{display_map[m]}: `{worst_task}` ({worst_acc:.1%})")
    insights.append(
        "**Worst Task Type by Model:** " + "; ".join(worst_parts) + "."
    )

    # 2. Clean -> Heavy Scan degradation per task type
    btp = metrics.get("by_task_perturbation", {})
    scan_drops: list[tuple[str, float, float, float]] = []
    for t in TASK_ORDER:
        if t in btp:
            c_acc = btp[t].get("clean", 0.0)
            h_acc = btp[t].get("heavy_scan", 0.0)
            scan_drops.append((t, c_acc - h_acc, c_acc, h_acc))
    if scan_drops:
        scan_drops.sort(key=lambda x: -x[1])
        top_t, top_drop, top_c, top_h = scan_drops[0]
        detail = ", ".join(
            f"`{t}` ({c:.1%} -> {h:.1%}, {d:+.1%})" for t, d, c, h in scan_drops
        )
        insights.append(
            f"**Clean → Heavy Scan Degradation:** Largest drop on `{top_t}` "
            f"({top_c:.1%} -> {top_h:.1%}, {top_drop:+.1%}). Breakdown: {detail}."
        )

    # 3. Simple -> Complex drop per model
    comp_parts: list[str] = []
    for m in models:
        bc = metrics["by_complexity"][m]
        s_acc = bc.get("simple", 0.0)
        c_acc = bc.get("complex", 0.0)
        drop = s_acc - c_acc
        comp_parts.append(
            f"{display_map[m]} ({s_acc:.1%} -> {c_acc:.1%}, {drop:+.1%})"
        )
    insights.append(
        "**Simple → Complex Scaling Drop:** " + "; ".join(comp_parts) + "."
    )

    return insights


def _plot_accuracy_by_perturbation(metrics: dict[str, Any], out_path: Path) -> None:
    models = metrics["models"]
    display_map = metrics["display_map"]
    x = np.arange(len(PERTURBATION_ORDER))
    width = 0.24
    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    for idx, m in enumerate(models):
        vals = [metrics["by_perturbation"][m][p] * 100.0 for p in PERTURBATION_ORDER]
        offset = (idx - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=display_map[m],
            color=colors[idx % len(colors)],
            edgecolor="#1f2937",
            linewidth=0.7,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.5,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["Clean", "Mild Scan", "Heavy Scan"], fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title("VLM Accuracy Degradation Under Real-World Scan Perturbations", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, format="png")
    plt.close(fig)


def _plot_accuracy_heatmaps(metrics: dict[str, Any], out_path: Path) -> None:
    models = metrics["models"]
    display_map = metrics["display_map"]
    n = max(1, len(models))
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.0), dpi=150)
    if n == 1:
        axes = [axes]

    for ax, m in zip(axes, models):
        mat = np.array(
            [
                [metrics["grid_2d"][m][c][p] * 100.0 for p in PERTURBATION_ORDER]
                for c in COMPLEXITY_ORDER
            ],
            dtype=float,
        )
        im = ax.imshow(mat, cmap="RdYlGn", vmin=20, vmax=100)
        ax.set_xticks(range(len(PERTURBATION_ORDER)))
        ax.set_xticklabels(["Clean", "Mild", "Heavy"], fontsize=9)
        ax.set_yticks(range(len(COMPLEXITY_ORDER)))
        ax.set_yticklabels(["Simple", "Medium", "Complex"], fontsize=9)
        ax.set_title(display_map[m], fontsize=11, fontweight="bold")
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                ax.text(
                    c,
                    r,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#111827" if val > 45 else "#ffffff",
                )

    fig.suptitle("Accuracy Matrix: Structural Complexity × Scan Perturbation", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, format="png", bbox_inches="tight")
    plt.close(fig)


def _plot_failure_taxonomy(metrics: dict[str, Any], out_path: Path) -> None:
    models = metrics["models"]
    display_map = metrics["display_map"]
    all_buckets = sorted(
        {b for m in models for b in metrics["failure_buckets"][m].keys()}
    )
    if not all_buckets:
        all_buckets = ["none"]

    fig, ax = plt.subplots(figsize=(9.2, 4.5), dpi=150)
    y = np.arange(len(models))
    left = np.zeros(len(models))
    palette = ["#ef4444", "#f97316", "#eab308", "#8b5cf6", "#06b6d4", "#64748b"]

    for idx, bucket in enumerate(all_buckets):
        counts = np.array(
            [metrics["failure_buckets"][m].get(bucket, 0) for m in models], dtype=float
        )
        ax.barh(
            y,
            counts,
            left=left,
            label=bucket.replace("_", " ").title(),
            color=palette[idx % len(palette)],
            edgecolor="#ffffff",
            linewidth=0.8,
        )
        left += counts

    ax.set_yticks(y)
    ax.set_yticklabels([display_map[m] for m in models], fontsize=10)
    ax.set_xlabel("Number of Failed Tasks", fontsize=10)
    ax.set_title("Failure Taxonomy Breakdown by Model", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        fontsize=8.2,
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(out_path, format="png", bbox_inches="tight")
    plt.close(fig)


def _write_findings_markdown(
    metrics: dict[str, Any],
    mode: str,
    out_path: Path,
) -> None:
    models = metrics["models"]
    display_map = metrics["display_map"]
    lines = [
        "# Visual Task Factory — P&ID Evaluation Findings Report",
        "",
    ]
    if mode == "mock":
        lines += [
            f"> [!WARNING]\n> **{MOCK_BANNER_TEXT}**",
            "",
        ]
    lines += [
        f"> **Evaluation Mode:** `{mode}` | **Models Evaluated:** {len(models)}",
        "",
        "## 1. Executive Summary",
        "",
        "| Model | Overall Accuracy | Correct / Total | Avg Latency (ms) | Total Tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in models:
        o = metrics["overall"][m]
        lines.append(
            f"| **{o['display_name']}** | {o['accuracy']:.1%} | {o['correct']} / {o['total']} | {o['avg_latency_ms']:.1f} | {o['total_tokens']:,} |"
        )

    lines += [
        "",
        "## 2. Accuracy by Task Type",
        "",
        "| Model | Flow Reachability | Valve Isolation | Crossing Disambig. | Sensor OCR | Component Count |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        bt = metrics["by_task_type"][m]
        lines.append(
            f"| {display_map[m]} | {bt['flow_reachability']:.1%} | {bt['valve_isolation']:.1%} | "
            f"{bt['crossing_disambiguation']:.1%} | {bt['sensor_tag_reading']:.1%} | {bt['component_count']:.1%} |"
        )

    lines += [
        "",
        "## 3. Accuracy by Variation Axes (Complexity & Scan Perturbation)",
        "",
        "| Model | Simple | Medium | Complex | Clean | Mild Scan | Heavy Scan |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        bc = metrics["by_complexity"][m]
        bp = metrics["by_perturbation"][m]
        lines.append(
            f"| {display_map[m]} | {bc['simple']:.1%} | {bc['medium']:.1%} | {bc['complex']:.1%} | "
            f"{bp['clean']:.1%} | {bp['mild_scan']:.1%} | {bp['heavy_scan']:.1%} |"
        )

    insights = generate_diagnostic_insights(metrics)
    lines += [
        "",
        "## 4. Key Diagnostic Insights",
        "",
    ] + [f"{idx}. {text}" for idx, text in enumerate(insights, start=1)] + [
        "",
        "## 5. Visual Charts",
        "",
        "![Accuracy by Scan Perturbation](charts/accuracy_by_perturbation.png)",
        "",
        "![Complexity x Perturbation Heatmap](charts/accuracy_heatmap_grid.png)",
        "",
        "![Failure Taxonomy](charts/failure_taxonomy.png)",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_html_report(
    metrics: dict[str, Any],
    results: list[EvalResult],
    tasks_by_id: dict[str, TaskItem],
    mode: str,
    out_path: Path,
) -> None:
    models = metrics["models"]
    cards_html = []
    for m in models:
        o = metrics["overall"][m]
        cards_html.append(
            f"""
            <div class="card">
              <div class="card-title">{html.escape(o['display_name'])}</div>
              <div class="card-metric">{o['accuracy']:.1%}</div>
              <div class="card-sub">{o['correct']} / {o['total']} correct &middot; {o['avg_latency_ms']:.0f} ms avg</div>
            </div>
            """
        )

    rows_html = []
    for r in results:
        t = tasks_by_id.get(r.task_id)
        q_text = t.question if t else ""
        if t and t.image_path:
            try:
                rel_img = Path(t.image_path).resolve().relative_to(out_path.parent.resolve()).as_posix()
            except ValueError:
                rel_img = t.image_path
        else:
            rel_img = ""
        status_cls = "pass" if r.is_correct else "fail"
        status_lbl = "PASS" if r.is_correct else "FAIL"
        fb = r.failure_bucket or "-"
        rows_html.append(
            f"""
            <tr data-model="{html.escape(r.model_id)}" data-complexity="{r.complexity}"
                data-perturbation="{r.perturbation}" data-task="{r.task_type}" data-status="{status_cls}">
              <td><a href="{html.escape(rel_img)}" target="_blank"><img src="{html.escape(rel_img)}" class="thumb" loading="lazy" alt="{html.escape(r.diagram_id)}"/></a></td>
              <td><strong>{html.escape(r.model_display_name)}</strong><br/><span class="muted">{html.escape(r.diagram_id)}</span></td>
              <td><span class="pill">{html.escape(r.task_type)}</span><br/><span class="muted">{r.complexity} / {r.perturbation}</span></td>
              <td class="qcol">{html.escape(q_text)}</td>
              <td><code>{html.escape(r.ground_truth)}</code></td>
              <td><code>{html.escape(r.parsed_answer or '(empty)')}</code></td>
              <td><span class="badge {status_cls}">{status_lbl}</span><br/><span class="muted">{html.escape(fb)}</span></td>
            </tr>
            """
        )

    model_opts = "".join(
        f'<option value="{html.escape(m)}">{html.escape(metrics["display_map"][m])}</option>'
        for m in models
    )
    task_opts = "".join(f'<option value="{t}">{t}</option>' for t in TASK_ORDER)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Visual Task Factory — P&amp;ID Evaluation Inspector</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  header {{ background: #0f172a; color: #ffffff; padding: 20px 32px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
  main {{ max-width: 1380px; margin: 24px auto; padding: 0 24px 48px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  .card-title {{ font-size: 14px; color: #475569; font-weight: 600; }}
  .card-metric {{ font-size: 32px; font-weight: 700; color: #1d4ed8; margin: 6px 0; }}
  .card-sub {{ font-size: 13px; color: #64748b; }}
  .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; margin-bottom: 28px; }}
  .chart-box {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; text-align: center; }}
  .chart-box img {{ max-width: 100%; height: auto; border-radius: 6px; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 12px; background: #fff; padding: 14px; border: 1px solid #e2e8f0; border-radius: 10px; margin-bottom: 16px; align-items: center; }}
  .filters select {{ padding: 6px 10px; border-radius: 6px; border: 1px solid #cbd5e1; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  .thumb {{ width: 130px; height: auto; border: 1px solid #cbd5e1; border-radius: 4px; }}
  .qcol {{ max-width: 360px; }}
  .muted {{ color: #64748b; font-size: 12px; }}
  .pill {{ display: inline-block; background: #e0e7ff; color: #3730a3; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 11px; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .mock-banner {{ background: #fef3c7; border: 2px solid #d97706; color: #92400e; padding: 12px 18px; border-radius: 8px; font-weight: 700; margin-bottom: 18px; text-align: center; }}
</style>
</head>
<body>
<header>
  <h1>Visual Task Factory — Synthetic P&amp;ID Evaluation Inspector</h1>
  <p>Innodata Frontier AI Hackathon (Track 2) &middot; Mode: {html.escape(mode)} &middot; Total Evaluations: {len(results)}</p>
</header>
<main>
  {f'<div class="mock-banner">{html.escape(MOCK_BANNER_TEXT)}</div>' if mode == "mock" else ''}
  <div class="cards">{''.join(cards_html)}</div>
  <div class="charts">
    <div class="chart-box"><img src="charts/accuracy_by_perturbation.png" alt="Accuracy by Perturbation"/></div>
    <div class="chart-box"><img src="charts/accuracy_heatmap_grid.png" alt="Accuracy Heatmap"/></div>
    <div class="chart-box"><img src="charts/failure_taxonomy.png" alt="Failure Taxonomy"/></div>
  </div>
  <div class="filters">
    <strong>Filter Results:</strong>
    <select id="fModel"><option value="">All Models</option>{model_opts}</select>
    <select id="fComp"><option value="">All Complexities</option><option value="simple">Simple</option><option value="medium">Medium</option><option value="complex">Complex</option></select>
    <select id="fPert"><option value="">All Perturbations</option><option value="clean">Clean</option><option value="mild_scan">Mild Scan</option><option value="heavy_scan">Heavy Scan</option></select>
    <select id="fTask"><option value="">All Task Types</option>{task_opts}</select>
    <select id="fStat"><option value="">All Status</option><option value="fail">Failures Only</option><option value="pass">Passes Only</option></select>
    <span id="rowCount" class="muted"></span>
  </div>
  <table id="evalTable">
    <thead>
      <tr>
        <th>Diagram</th><th>Model / ID</th><th>Task &amp; Regime</th><th>Question</th><th>Ground Truth</th><th>Predicted</th><th>Status / Bucket</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</main>
<script>
  const selects = ['fModel','fComp','fPert','fTask','fStat'].map(id => document.getElementById(id));
  function applyFilters() {{
    const [m, c, p, t, s] = selects.map(el => el.value);
    const rows = document.querySelectorAll('#evalTable tbody tr');
    let shown = 0;
    rows.forEach(tr => {{
      const ok = (!m || tr.dataset.model === m)
        && (!c || tr.dataset.complexity === c)
        && (!p || tr.dataset.perturbation === p)
        && (!t || tr.dataset.task === t)
        && (!s || tr.dataset.status === s);
      tr.style.display = ok ? '' : 'none';
      if (ok) shown++;
    }});
    document.getElementById('rowCount').textContent = `Showing ${{shown}} of ${{rows.length}} rows`;
  }}
  selects.forEach(el => el.addEventListener('change', applyFilters));
  applyFilters();
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def analyze_results(
    eval_results_path: str | Path,
    dataset_path: str | Path,
    charts_dir: str | Path,
    findings_md_path: str | Path,
    html_report_path: str | Path,
) -> dict[str, Any]:
    """Load eval_results.json and dataset.jsonl, compute metrics, charts, MD, and HTML."""
    raw_eval = json.loads(Path(eval_results_path).read_text(encoding="utf-8"))
    mode = raw_eval.get("mode", "unknown")
    results = [EvalResult.model_validate(r) for r in raw_eval["results"]]

    tasks_by_id: dict[str, TaskItem] = {}
    for line in Path(dataset_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = TaskItem.model_validate_json(line)
            tasks_by_id[t.task_id] = t

    metrics = compute_metrics(results)
    c_dir = Path(charts_dir)
    c_dir.mkdir(parents=True, exist_ok=True)

    _plot_accuracy_by_perturbation(metrics, c_dir / "accuracy_by_perturbation.png")
    _plot_accuracy_heatmaps(metrics, c_dir / "accuracy_heatmap_grid.png")
    _plot_failure_taxonomy(metrics, c_dir / "failure_taxonomy.png")

    _write_findings_markdown(metrics, mode, Path(findings_md_path))
    _write_html_report(metrics, results, tasks_by_id, mode, Path(html_report_path))
    return metrics
