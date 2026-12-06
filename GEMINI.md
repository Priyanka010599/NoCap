# GEMINI.md — Visual Task Factory Workspace Rules

## Project Overview
This workspace contains the **Visual Task Factory** submission for **Track 2 (Visual Problem & Model Evaluation)** of the Innodata Frontier AI Hackathon.
- **Image Family:** Synthetic Industrial Piping & Instrumentation Diagrams (P&IDs) & Process Flow Schematics.
- **Core Goal:** Deterministic generation, automated quality validation, multi-model VLM evaluation, and failure-mode analysis across structural complexity and real-world scan perturbations.

## Environment & Dependency Rules
1. **Windows-Safe Pure Python Wheels Only:** Never introduce dependencies requiring fragile native OS binaries on Windows (do NOT use `cairosvg`, `pygraphviz`, or `opencv-python`).
2. **Approved Packages:** `pillow`, `matplotlib`, `networkx`, `numpy`, `pydantic`, `pyyaml`, `httpx`, `python-dotenv`, `pytest`.
3. **Virtual Environment:** Always use `.venv\Scripts\python.exe` (or activated `.venv`) for running scripts and tests.

## Engineering & Determinism Rules
1. **Strict Seeding:** Every diagram, layout, perturbation, task, and mock model response must be deterministically seeded from `config.yaml` and item seeds. Same seed => byte-identical graph JSON, task JSON, and reproducible image rendering.
2. **Zero Label Collisions:** All rendered component tags and annotations must pass bounding-box overlap checks (`validator.py`).
3. **No Text-Only Leakage:** Every task must require visual inspection of the diagram; blind text-only heuristics must not solve the prompt.
4. **Schema Integrity:** All artifacts (`GraphSpec`, `TaskItem`, `EvalResult`, `ValidationReport`) must validate strictly against Pydantic models in `src/schemas.py`.

## Standard Verification Commands
```powershell
# 1. Run full unit & integration test suite
.venv\Scripts\python.exe -m pytest -v

# 2. Run end-to-end pipeline in deterministic mock mode
.venv\Scripts\python.exe -m src.cli run-all --mock

# 3. Individual stage commands
.venv\Scripts\python.exe -m src.cli generate
.venv\Scripts\python.exe -m src.cli validate
.venv\Scripts\python.exe -m src.cli evaluate --mock
.venv\Scripts\python.exe -m src.cli analyze
```
