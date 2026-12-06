# Visual Task Factory — Industrial P&ID Visual Reasoning & VLM Benchmark

**Innodata Frontier AI Hackathon — Track 2 (Visual Task Factory: Visual Problem & Model Evaluation)**

A deterministic, end-to-end synthetic visual benchmark factory that generates high-resolution **Industrial Piping & Instrumentation Diagrams (P&IDs)** with verifiable ground-truth Q&A, enforces automated geometric and anti-leakage quality gates, evaluates Frontier VLMs (Gemini, OpenAI, OpenRouter, or deterministic offline `--mock`), and produces publication-grade failure-taxonomy reports and an interactive HTML visual inspector.

---

## 3-Step Quickstart

### 1. Create Environment & Install Pure-Python Dependencies
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure API Keys (Optional for `--mock` Mode)
```powershell
Copy-Item .env.example .env
# Edit .env with GEMINI_API_KEY, OPENAI_API_KEY, and/or OPENROUTER_API_KEY for live evaluation.
```

### 3. Run Tests & Full Pipeline in One Command
```powershell
# Run deterministic unit & quality-gate test suite
.venv\Scripts\python.exe -m pytest -v

# Execute complete Generate -> Validate -> Evaluate -> Analyze pipeline (offline deterministic mock)
# Note: --mock profiles are hand-set for offline pipeline verification, not measured VLM benchmarks.
.venv\Scripts\python.exe -m src.cli run-all --mock

# Or run live against configured VLM APIs
.venv\Scripts\python.exe -m src.cli run-all
```

---

## CLI Reference

| Command | Description |
|---|---|
| `python -m src.cli generate` | Generates seeded P&ID DAGs, renders PNG schematics with scan perturbations, and writes `outputs/dataset.jsonl`. |
| `python -m src.cli validate` | Runs geometric bounding-box collision checks, DAG connectivity, contrast legibility, and blind text-only leakage gates. |
| `python -m src.cli evaluate [--mock] [--models m1,m2]` | Evaluates configured VLMs with standardized prompts, exact/normalized graders, latency & token tracking. |
| `python -m src.cli analyze` | Computes accuracy matrices, failure taxonomy charts (`outputs/charts/*.png`), `outputs/findings_report.md`, and `outputs/report.html`. |
| `python -m src.cli run-all [--mock]` | Runs all 4 stages end-to-end, halting if validation gates fail. |

## Key Artifacts
- `outputs/dataset.jsonl` — Validated visual reasoning benchmark tasks with verifiable ground truth.
- `outputs/tasks/images/*.png` — Rendered P&ID schematics across `simple`/`medium`/`complex` × `clean`/`mild_scan`/`heavy_scan`.
- `outputs/eval_results.json` — Raw model responses, parsed answers, grading, latency, and token metrics.
- `outputs/findings_report.md` — Executive summary, accuracy matrices, and failure taxonomy analysis.
- `outputs/report.html` — Self-contained interactive visual inspector (filter by model, complexity, perturbation, task type, or failures).
- `validation/validation_summary.json` — Automated quality gate audit report.
