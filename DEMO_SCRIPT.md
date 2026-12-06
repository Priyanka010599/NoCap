# DEMO_SCRIPT.md — 3-Minute Live Walkthrough Script (Deliverable 5)

## 0:00 – 0:30 | Problem & Why P&IDs Break Frontier VLMs
- **Talking Point:** "Welcome to our Track 2 Visual Task Factory submission. We target **Industrial Piping & Instrumentation Diagrams (P&IDs)** — mission-critical engineering schematics where Frontier VLMs routinely fail on non-connecting bridge crossings vs. T-junctions, directional valve isolation, and small-font sensor OCR under real-world field scan degradation."
- **Show:** `DESIGN.md` architecture diagram and `config.yaml` (showing the 2D variation grid: `simple`/`medium`/`complex` × `clean`/`mild_scan`/`heavy_scan`).

## 0:30 – 1:15 | Automated Verification & Quality Gates (`pytest`)
- **Run Command:**
  ```powershell
  .venv\Scripts\python.exe -m pytest -v
  ```
- **Talking Point:** "Before evaluating a single model, our test suite proves four guarantees:
  1. **Determinism** (`test_determinism.py`): Same seed produces byte-identical graphs and tasks.
  2. **Zero Label Collisions** (`test_geometry.py`): Every cell of the 3×3 variation grid passes exact pixel bounding-box overlap checks.
  3. **Defect Rejection** (`test_validator.py`): Synthetic occluded tags, blank renders, and text-leaking prompts are automatically caught and rejected.
  4. **Deterministic Grading** (`test_evaluator.py`): Exact & normalized answer parsing across yes/no, tag IDs, unit-normalized readings, and multi-cut valve isolation."

## 1:15 – 2:15 | Single-Command End-to-End Factory Run
- **Run Command:**
  ```powershell
  .venv\Scripts\python.exe -m src.cli run-all --mock
  ```
- **Talking Point:** "With one command, the factory generates 18 seeded P&IDs (90 verifiable tasks) across all 9 complexity × scan cells, runs all 5 quality gates (reporting blind text-only baseline accuracy well below 35%), evaluates 3 VLM tiers (270 total evaluations), and compiles all charts and reports. Swapping `--mock` for live API keys in `.env` runs the exact same pipeline against Gemini 2.5 Flash, GPT-4o, and Qwen2.5-VL-72B."

## 2:15 – 3:00 | Visual Inspection of Findings & Failure Taxonomy
- **Open:**
  1. `outputs/tasks/images/pid_complex_clean_01.png` vs. `outputs/tasks/images/pid_complex_heavy_scan_01.png` (highlight bridge jump arcs vs. solid-dot T-junctions, red closed valves, and realistic scan skew/noise).
  2. `outputs/charts/accuracy_heatmap_grid.png` and `outputs/charts/failure_taxonomy.png`.
  3. `outputs/report.html` in a browser — filter by `Failures Only` + `crossing_disambiguation` to inspect exact failure cases alongside their rendered P&ID schematics.
- **Closing:** "Everything is pure Python, deterministic, Windows-safe, and extensible to new schematic domains by swapping `graph_builder.py` and `renderer.py`."
