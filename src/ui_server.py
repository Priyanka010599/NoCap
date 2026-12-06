"""Zero-dependency interactive local Web UI for Visual Task Factory (pure Python stdlib)."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from src.analyzer import analyze_results, compute_metrics
from src.evaluator import evaluate_tasks
from src.graph_builder import build_pid_graph
from src.renderer import render_pid_diagram
from src.schemas import EvalResult, TaskItem
from src.task_generator import generate_tasks_for_graph
from src.validator import check_bbox_collisions, check_graph_connectivity, validate_dataset

_RUN_LOCK = threading.Lock()


def _load_cfg(config_path: str = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_dashboard_state(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg["paths"]
    eval_path = Path(paths["eval_results_file"])
    dataset_path = Path(paths["dataset_file"])
    val_path = Path(paths["validation_dir"]) / "validation_summary.json"

    state: dict[str, Any] = {
        "project": cfg.get("project", {}),
        "models": cfg.get("evaluation", {}).get("models", []),
        "generation": cfg.get("generation", {}),
        "has_results": False,
        "mode": "none",
        "metrics": None,
        "validation": None,
        "rows": [],
        "charts": [
            "/outputs/charts/accuracy_by_perturbation.png",
            "/outputs/charts/accuracy_heatmap_grid.png",
            "/outputs/charts/failure_taxonomy.png",
        ],
    }

    if val_path.exists():
        state["validation"] = json.loads(val_path.read_text(encoding="utf-8"))

    tasks_by_id: dict[str, TaskItem] = {}
    if dataset_path.exists():
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = TaskItem.model_validate_json(line)
                tasks_by_id[t.task_id] = t

    if eval_path.exists():
        raw_eval = json.loads(eval_path.read_text(encoding="utf-8"))
        results = [EvalResult.model_validate(r) for r in raw_eval.get("results", [])]
        state["has_results"] = len(results) > 0
        state["mode"] = raw_eval.get("mode", "mock")
        state["metrics"] = compute_metrics(results)
        rows = []
        for r in results:
            t = tasks_by_id.get(r.task_id)
            img_url = ""
            if t and t.image_path:
                p = Path(t.image_path)
                try:
                    rel = p.resolve().relative_to(Path.cwd().resolve()).as_posix()
                    img_url = f"/{rel}"
                except ValueError:
                    img_url = f"/{t.image_path.lstrip('/')}"
            rows.append(
                {
                    "task_id": r.task_id,
                    "diagram_id": r.diagram_id,
                    "model_id": r.model_id,
                    "model_display_name": r.model_display_name,
                    "task_type": r.task_type,
                    "complexity": r.complexity,
                    "perturbation": r.perturbation,
                    "question": t.question if t else "",
                    "ground_truth": r.ground_truth,
                    "parsed_answer": r.parsed_answer,
                    "raw_response": r.raw_response,
                    "is_correct": r.is_correct,
                    "failure_bucket": r.failure_bucket or "",
                    "latency_ms": r.latency_ms,
                    "image_url": img_url,
                }
            )
        state["rows"] = rows

    return state


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Visual Task Factory — Interactive P&amp;ID Workbench</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --panel-2: #1e293b; --border: #263248;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #3b82f6; --accent-2: #2563eb;
    --ok: #22c55e; --bad: #ef4444; --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { background: linear-gradient(90deg, #0f172a, #1e1b4b); border-bottom: 1px solid var(--border); padding: 16px 28px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  header h1 { margin: 0; font-size: 20px; letter-spacing: -0.01em; }
  header .sub { color: var(--muted); font-size: 13px; margin-top: 2px; }
  .tabs { display: flex; gap: 8px; }
  .tab-btn { background: var(--panel-2); color: var(--muted); border: 1px solid var(--border); padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }
  .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  main { max-width: 1420px; margin: 20px auto; padding: 0 24px 56px; }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-end; }
  label { display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); font-weight: 600; }
  input, select { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 13px; min-width: 130px; }
  button.primary { background: var(--accent); color: #fff; border: none; border-radius: 8px; padding: 9px 18px; font-weight: 600; font-size: 13px; cursor: pointer; }
  button.primary:hover { background: var(--accent-2); }
  button.primary:disabled { opacity: 0.55; cursor: wait; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card-title { font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 700; }
  .card-val { font-size: 30px; font-weight: 800; margin: 6px 0 4px; color: #60a5fa; }
  .card-sub { font-size: 12px; color: var(--muted); }
  .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .chart-card { background: #ffffff; border-radius: 12px; padding: 10px; text-align: center; }
  .chart-card img { max-width: 100%; height: auto; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
  th { background: var(--panel-2); color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.03em; }
  .thumb { width: 135px; border-radius: 6px; border: 1px solid var(--border); cursor: zoom-in; background: #fff; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: #1e3a8a; color: #bfdbfe; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 800; }
  .badge.pass { background: rgba(34,197,94,0.18); color: #4ade80; }
  .badge.fail { background: rgba(239,68,68,0.18); color: #f87171; }
  .status-msg { font-size: 13px; color: #93c5fd; margin-left: 8px; }
  .hidden { display: none !important; }
  .playground-grid { display: grid; grid-template-columns: 1.55fr 1fr; gap: 18px; }
  @media (max-width: 1000px) { .playground-grid { grid-template-columns: 1fr; } }
  .preview-img { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #fff; }
  .task-box { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px; }
  .task-box .q { font-size: 13px; margin: 6px 0; line-height: 1.45; }
  .task-box .gt { font-family: monospace; font-size: 12px; color: #4ade80; }
  #modal { position: fixed; inset: 0; background: rgba(2,6,23,0.88); display: flex; align-items: center; justify-content: center; z-index: 999; padding: 24px; }
  #modal img { max-width: 95vw; max-height: 92vh; border-radius: 10px; background: #fff; box-shadow: 0 20px 60px rgba(0,0,0,0.6); }
</style>
</head>
<body>
<header>
  <div>
    <h1>Visual Task Factory &mdash; Industrial P&amp;ID Workbench</h1>
    <div class="sub">Innodata Frontier AI Hackathon (Track 2) &middot; Deterministic Generator, Quality Gates &amp; Multi-VLM Evaluator</div>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('dashboard', this)">Evaluation Dashboard</button>
    <button class="tab-btn" onclick="switchTab('playground', this)">Live P&amp;ID Playground</button>
  </div>
</header>

<main>
  <!-- TAB 1: DASHBOARD -->
  <section id="tab-dashboard">
    <div id="mockBanner" class="panel hidden" style="background: rgba(245,158,11,0.16); border: 2px solid #f59e0b; color: #fde68a; font-weight: 700; text-align: center;">
      SIMULATED RESULTS &mdash; mock model, not real VLM output
    </div>
    <div class="panel">
      <div class="row">
        <label>Master Seed
          <input id="runSeed" type="number" value="42"/>
        </label>
        <label>Target Tasks
          <input id="runTasks" type="number" value="40" min="5" max="180"/>
        </label>
        <label>Evaluation Mode
          <select id="runMode">
            <option value="mock" selected>Deterministic Mock (Offline)</option>
            <option value="live">Live VLM APIs (.env keys)</option>
          </select>
        </label>
        <button id="runBtn" class="primary" onclick="runPipeline()">Run Full Pipeline</button>
        <span id="runStatus" class="status-msg"></span>
      </div>
    </div>

    <div id="kpiCards" class="cards"></div>

    <div id="chartsGrid" class="charts"></div>

    <div class="panel">
      <div class="row" style="margin-bottom: 12px;">
        <label>Model <select id="fModel" onchange="renderTable()"></select></label>
        <label>Complexity
          <select id="fComp" onchange="renderTable()">
            <option value="">All</option><option value="simple">Simple</option><option value="medium">Medium</option><option value="complex">Complex</option>
          </select>
        </label>
        <label>Perturbation
          <select id="fPert" onchange="renderTable()">
            <option value="">All</option><option value="clean">Clean</option><option value="mild_scan">Mild Scan</option><option value="heavy_scan">Heavy Scan</option>
          </select>
        </label>
        <label>Task Type
          <select id="fTask" onchange="renderTable()">
            <option value="">All</option>
            <option value="flow_reachability">flow_reachability</option>
            <option value="valve_isolation">valve_isolation</option>
            <option value="crossing_disambiguation">crossing_disambiguation</option>
            <option value="sensor_tag_reading">sensor_tag_reading</option>
            <option value="component_count">component_count</option>
          </select>
        </label>
        <label>Status
          <select id="fStat" onchange="renderTable()">
            <option value="">All</option><option value="fail">Failures Only</option><option value="pass">Passes Only</option>
          </select>
        </label>
        <span id="rowCount" class="status-msg"></span>
      </div>
      <div style="overflow-x: auto;">
        <table>
          <thead>
            <tr>
              <th>Schematic</th><th>Model &amp; ID</th><th>Task &amp; Regime</th><th>Question</th><th>Ground Truth</th><th>Predicted</th><th>Result</th>
            </tr>
          </thead>
          <tbody id="evalTbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: LIVE PLAYGROUND -->
  <section id="tab-playground" class="hidden">
    <div class="panel">
      <div class="row">
        <label>Seed <input id="pgSeed" type="number" value="2026"/></label>
        <label>Complexity
          <select id="pgComp">
            <option value="simple">Simple (2x4)</option>
            <option value="medium">Medium (3x5)</option>
            <option value="complex" selected>Complex (4x6)</option>
          </select>
        </label>
        <label>Scan Perturbation
          <select id="pgPert">
            <option value="clean">Clean</option>
            <option value="mild_scan">Mild Scan</option>
            <option value="heavy_scan">Heavy Scan</option>
          </select>
        </label>
        <button id="pgBtn" class="primary" onclick="generatePreview()">Generate Live P&amp;ID + Tasks</button>
        <span id="pgStatus" class="status-msg"></span>
      </div>
    </div>
    <div class="playground-grid">
      <div class="panel">
        <img id="pgImg" class="preview-img hidden" alt="Live P&ID preview"/>
        <div id="pgPlaceholder" style="color: var(--muted); padding: 60px 20px; text-align: center;">Click <strong>Generate Live P&amp;ID + Tasks</strong> to synthesize a schematic on the fly.</div>
      </div>
      <div class="panel">
        <div id="pgGates" style="margin-bottom: 12px;"></div>
        <div id="pgTasks"></div>
      </div>
    </div>
  </section>
</main>

<div id="modal" class="hidden" onclick="this.classList.add('hidden')">
  <img id="modalImg" src="" alt="Zoomed schematic"/>
</div>

<script>
let STATE = null;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function switchTab(name, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('tab-dashboard').classList.toggle('hidden', name !== 'dashboard');
  document.getElementById('tab-playground').classList.toggle('hidden', name !== 'playground');
}

function openModal(src) {
  document.getElementById('modalImg').src = src;
  document.getElementById('modal').classList.remove('hidden');
}

async function loadState() {
  const res = await fetch('/api/state');
  STATE = await res.json();
  renderDashboard();
}

function renderDashboard() {
  const cards = document.getElementById('kpiCards');
  const charts = document.getElementById('chartsGrid');
  const fModel = document.getElementById('fModel');
  const banner = document.getElementById('mockBanner');
  if (banner) banner.classList.toggle('hidden', STATE.mode !== 'mock');

  cards.innerHTML = '';
  if (STATE.validation) {
    const v = STATE.validation;
    const badge = v.passed ? '<span class="badge pass">PASS</span>' : '<span class="badge fail">FAIL</span>';
    cards.innerHTML += `
      <div class="card">
        <div class="card-title">Quality Gates ${badge}</div>
        <div class="card-val" style="color:${v.passed ? '#4ade80' : '#f87171'}">${v.passed_tasks}/${v.total_tasks}</div>
        <div class="card-sub">Diagrams: ${v.passed_diagrams}/${v.total_diagrams} &middot; Blind-Text: ${(v.blind_text_accuracy*100).toFixed(1)}%</div>
      </div>`;
  }

  if (STATE.metrics) {
    const m = STATE.metrics;
    fModel.innerHTML = '<option value="">All Models</option>' + m.models.map(id => `<option value="${esc(id)}">${esc(m.display_map[id])}</option>`).join('');
    m.models.forEach(id => {
      const o = m.overall[id];
      cards.innerHTML += `
        <div class="card">
          <div class="card-title">${esc(o.display_name)}</div>
          <div class="card-val">${(o.accuracy*100).toFixed(1)}%</div>
          <div class="card-sub">${o.correct}/${o.total} correct &middot; ${o.avg_latency_ms} ms avg &middot; ${STATE.mode}</div>
        </div>`;
    });
    const ts = Date.now();
    charts.innerHTML = STATE.charts.map(c => `<div class="chart-card"><img src="${c}?t=${ts}" alt="chart"/></div>`).join('');
  }
  renderTable();
}

function renderTable() {
  const tbody = document.getElementById('evalTbody');
  if (!STATE || !STATE.rows) return;
  const fm = document.getElementById('fModel').value;
  const fc = document.getElementById('fComp').value;
  const fp = document.getElementById('fPert').value;
  const ft = document.getElementById('fTask').value;
  const fs = document.getElementById('fStat').value;

  const filtered = STATE.rows.filter(r =>
    (!fm || r.model_id === fm) &&
    (!fc || r.complexity === fc) &&
    (!fp || r.perturbation === fp) &&
    (!ft || r.task_type === ft) &&
    (!fs || (fs === 'pass' ? r.is_correct : !r.is_correct))
  );

  document.getElementById('rowCount').textContent = `Showing ${filtered.length} of ${STATE.rows.length} evaluations`;
  tbody.innerHTML = filtered.map(r => `
    <tr>
      <td><img class="thumb" src="${esc(r.image_url)}" onclick="openModal('${esc(r.image_url)}')" loading="lazy"/></td>
      <td><strong>${esc(r.model_display_name)}</strong><br/><span style="color:var(--muted);font-size:12px">${esc(r.diagram_id)}</span></td>
      <td><span class="pill">${esc(r.task_type)}</span><br/><span style="color:var(--muted);font-size:12px">${esc(r.complexity)} / ${esc(r.perturbation)}</span></td>
      <td style="max-width:340px">${esc(r.question)}</td>
      <td><code>${esc(r.ground_truth)}</code></td>
      <td><code>${esc(r.parsed_answer || '(empty)')}</code></td>
      <td>
        <span class="badge ${r.is_correct ? 'pass' : 'fail'}">${r.is_correct ? 'PASS' : 'FAIL'}</span>
        ${r.failure_bucket ? `<br/><span style="color:var(--muted);font-size:11px">${esc(r.failure_bucket)}</span>` : ''}
      </td>
    </tr>`).join('');
}

async function runPipeline() {
  const btn = document.getElementById('runBtn');
  const status = document.getElementById('runStatus');
  btn.disabled = true;
  status.textContent = 'Running generate -> validate -> evaluate -> analyze...';
  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        seed: parseInt(document.getElementById('runSeed').value, 10) || 42,
        num_tasks: parseInt(document.getElementById('runTasks').value, 10) || 40,
        mock: document.getElementById('runMode').value === 'mock'
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Pipeline failed');
    status.textContent = `Done! ${data.tasks} tasks validated & evaluated.`;
    await loadState();
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function generatePreview() {
  const btn = document.getElementById('pgBtn');
  const status = document.getElementById('pgStatus');
  btn.disabled = true;
  status.textContent = 'Rendering P&ID schematic...';
  try {
    const res = await fetch('/api/preview', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        seed: parseInt(document.getElementById('pgSeed').value, 10) || 2026,
        complexity: document.getElementById('pgComp').value,
        perturbation: document.getElementById('pgPert').value
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Preview failed');
    const img = document.getElementById('pgImg');
    img.src = 'data:image/png;base64,' + data.image_b64;
    img.classList.remove('hidden');
    img.onclick = () => openModal(img.src);
    document.getElementById('pgPlaceholder').classList.add('hidden');
    document.getElementById('pgGates').innerHTML = `
      <span class="badge ${data.bbox_collisions === 0 ? 'pass' : 'fail'}">BBox Collisions: ${data.bbox_collisions}</span>
      <span class="badge ${data.connectivity_ok ? 'pass' : 'fail'}">DAG Connectivity: ${data.connectivity_ok ? 'OK' : 'FAIL'}</span>
      <span class="pill">Crossings: ${data.crossings}</span>
      <span class="pill">T-Junctions: ${data.tjunctions}</span>`;
    document.getElementById('pgTasks').innerHTML = data.tasks.map(t => `
      <div class="task-box">
        <div><span class="pill">${esc(t.task_type)}</span></div>
        <div class="q">${esc(t.question)}</div>
        <div class="gt">Ground Truth: ${esc(t.ground_truth)}</div>
      </div>`).join('');
    status.textContent = `Rendered ${data.diagram_id} (${data.tasks.length} tasks).`;
  } catch (e) {
    status.textContent = 'Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

loadState();
</script>
</body>
</html>
"""


def _make_handler(config_path: str) -> type[BaseHTTPRequestHandler]:
    class UIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # keep console clean

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/" or path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/state":
                cfg = _load_cfg(config_path)
                self._send_json(_get_dashboard_state(cfg))
                return

            if path.startswith("/outputs/"):
                rel = path.lstrip("/")
                target = (Path.cwd() / rel).resolve()
                outputs_root = (Path.cwd() / "outputs").resolve()
                if outputs_root in target.parents and target.is_file():
                    mime, _ = mimetypes.guess_type(target.name)
                    raw = target.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", mime or "application/octet-stream")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def _parse_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 1_000_000:
                    return None, "Invalid Content-Length."
            except ValueError:
                return None, "Invalid Content-Length header."
            if length == 0:
                return {}, None
            try:
                raw = self.rfile.read(length).decode("utf-8")
                parsed_body = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return None, f"Malformed JSON body: {exc}"
            if not isinstance(parsed_body, dict):
                return None, "Request body must be a JSON object."
            return parsed_body, None

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            body, body_err = self._parse_json_body()
            if body_err is not None or body is None:
                self._send_json({"error": body_err or "Malformed request body."}, status=HTTPStatus.BAD_REQUEST)
                return

            cfg = _load_cfg(config_path)

            if parsed.path == "/api/preview":
                try:
                    raw_seed = int(body.get("seed", 2026))
                except (TypeError, ValueError):
                    self._send_json({"error": "Invalid integer for 'seed'."}, status=HTTPStatus.BAD_REQUEST)
                    return
                seed = max(0, min(2_147_483_647, raw_seed))
                comp_name = str(body.get("complexity", "complex"))
                pert_name = str(body.get("perturbation", "clean"))
                c_cfg = next(
                    (c for c in cfg["generation"]["complexity_levels"] if c["name"] == comp_name),
                    cfg["generation"]["complexity_levels"][0],
                )
                p_cfg = next(
                    (p for p in cfg["generation"]["perturbation_levels"] if p["name"] == pert_name),
                    cfg["generation"]["perturbation_levels"][0],
                )
                diagram_id = f"preview_{comp_name}_{pert_name}_{seed}"
                with _RUN_LOCK:
                    g = build_pid_graph(
                        diagram_id=diagram_id,
                        seed=seed,
                        complexity_cfg=c_cfg,
                        perturbation=p_cfg["name"],
                        image_width=int(cfg["generation"]["image_width"]),
                        image_height=int(cfg["generation"]["image_height"]),
                    )
                    with tempfile.TemporaryDirectory() as td:
                        img_path = Path(td) / f"{diagram_id}.png"
                        g = render_pid_diagram(
                            g, p_cfg, img_path, dpi=int(cfg["generation"].get("dpi", 140))
                        )
                        img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                    tasks = generate_tasks_for_graph(g, max_tasks=5)
                    bbox_issues = check_bbox_collisions(g, max_overlap_iou=0.0, min_clearance_px=1.0)
                    conn_issues = check_graph_connectivity(g)
                self._send_json(
                    {
                        "diagram_id": diagram_id,
                        "image_b64": img_b64,
                        "bbox_collisions": len(bbox_issues),
                        "connectivity_ok": len(conn_issues) == 0,
                        "crossings": len(g.crossings),
                        "tjunctions": sum(1 for n in g.nodes if n.kind == "tjunction"),
                        "tasks": [
                            {
                                "task_type": t.task_type,
                                "question": t.question,
                                "ground_truth": t.ground_truth,
                            }
                            for t in tasks
                        ],
                    }
                )
                return

            if parsed.path == "/api/run":
                from src.cli import cmd_generate

                try:
                    raw_seed = int(body.get("seed", 42))
                    raw_num_tasks = int(body.get("num_tasks", 40))
                except (TypeError, ValueError):
                    self._send_json(
                        {"error": "Invalid integer for 'seed' or 'num_tasks'."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

                seed = max(0, min(2_147_483_647, raw_seed))
                num_tasks = max(5, min(180, raw_num_tasks))
                mock = bool(body.get("mock", True))
                if not mock and os.getenv("VTF_ALLOW_LIVE", "").strip() != "1":
                    self._send_json(
                        {"error": "Live VLM evaluation is disabled. Set VTF_ALLOW_LIVE=1 to enable."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return

                with _RUN_LOCK:
                    graphs, tasks = cmd_generate(
                        cfg, seed_override=seed, num_tasks_override=num_tasks
                    )
                    report, valid_tasks = validate_dataset(
                        graphs=graphs,
                        tasks=tasks,
                        val_cfg=cfg["validation"],
                        output_dir=cfg["paths"]["validation_dir"],
                    )
                    if not report.passed:
                        # Invalidate stale eval_results.json so dashboard never shows mismatched results
                        eval_file = Path(cfg["paths"]["eval_results_file"])
                        if eval_file.exists():
                            eval_file.unlink()
                        self._send_json(
                            {"error": f"Validation gate failed ({len(report.issues)} issues)."},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    evaluate_tasks(
                        tasks=valid_tasks,
                        model_configs=cfg["evaluation"]["models"],
                        mock=mock,
                        timeout=float(cfg["evaluation"].get("timeout_seconds", 45.0)),
                        max_retries=int(cfg["evaluation"].get("max_retries", 2)),
                        temperature=float(cfg["evaluation"].get("temperature", 0.0)),
                        output_path=cfg["paths"]["eval_results_file"],
                    )
                    analyze_results(
                        eval_results_path=cfg["paths"]["eval_results_file"],
                        dataset_path=cfg["paths"]["dataset_file"],
                        charts_dir=cfg["paths"]["charts_dir"],
                        findings_md_path=cfg["paths"]["findings_report_file"],
                        html_report_path=cfg["paths"]["html_report_file"],
                    )
                self._send_json({"ok": True, "tasks": len(valid_tasks), "seed": seed})
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    return UIHandler


def serve_ui(
    config_path: str = "config.yaml",
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> None:
    """Start the local interactive Visual Task Factory Web UI."""
    server = ThreadingHTTPServer((host, port), _make_handler(config_path))
    url = f"http://{host}:{port}"
    print(f"[ui] Visual Task Factory Workbench running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ui] Shutting down server.")
    finally:
        server.server_close()
