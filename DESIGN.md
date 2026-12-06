# DESIGN.md — Visual Task Factory Architecture & Methodology (Deliverable 4)

## 1. Domain Motivation: Industrial P&IDs
Piping & Instrumentation Diagrams (P&IDs) are the canonical blueprints used in chemical plants, refineries, water treatment facilities, and power stations. Automating safety auditing, valve isolation tracing, and sensor verification from scanned field drawings has high real-world industrial impact, yet Frontier VLMs systematically struggle on P&IDs due to four structural bottlenecks:
1. **Non-Connecting Bridge Crossings vs. Connected T-Junctions:** Standard VLMs treat orthogonal line intersections as connected graphs, conflating semicircular bridge-jump arcs with solid-dot T-junctions.
2. **Multi-Hop Valve Isolation & Flow Directionality:** Tracing directed flow across open vs. closed (red) valves and finding minimal cut-set valves requires exact topological reasoning rather than local visual matching.
3. **Small-Font Tag & Reading OCR Under Scan Degradation:** Tiny ISA-5.1 component tags (`V-104`, `PT-202`, `HX-101`) and process readings (`4.8 bar`, `82 C`) degrade sharply under scanner skew, blur, uneven illumination, and JPEG compression.
4. **Fine-Grained Visual Counting:** Counting specific equipment states (e.g., closed valves vs. all valves) under dense schematic clutter.

---

## 2. System Architecture

```text
config.yaml (Master Seed + 2D Variation Grid + Model Registry)
      │
      ▼
[1. graph_builder.py]  ──► Deterministic Seeded DAG (Tanks, Pumps, Valves, HX, Sensors, T-Junctions, Bridge Crossings)
      │
      ▼
[2. renderer.py]       ──► High-Res Matplotlib Vector Render + Exact Pixel BBoxes + Pillow/NumPy Scan Perturbations
      │
      ▼
[3. task_generator.py] ──► NetworkX-Verified Ground-Truth Q&A Across 5 Task Types (outputs/dataset.jsonl)
      │
      ▼
[4. validator.py]      ──► Automated Quality Gates (BBox Collisions, DAG Integrity, Contrast, Blind Text-Only Filter)
      │
      ▼
[5. evaluator.py]      ──► Unified VLM Clients (Gemini / OpenAI / OpenRouter / --mock) + Deterministic Parser & Grader
      │
      ▼
[6. analyzer.py]       ──► 2D Accuracy Heatmaps + Failure Taxonomy Charts + findings_report.md + Interactive report.html
```

---

## 3. Variation Grid & Task Taxonomy

### Two Controlled Variation Axes
1. **Axis 1 — Structural Complexity (`simple`, `medium`, `complex`):** Scales grid dimensions (`2×4` -> `3×5` -> `4×6`), component density, multi-hop path depth, number of T-junctions (`1 -> 3`), and non-connecting bridge crossings (`1 -> 3`).
2. **Axis 2 — Real-World Scan Perturbation (`clean`, `mild_scan`, `heavy_scan`):** Applies deterministic scanner skew (`0° -> 2.6°`), Gaussian sensor noise (`std 0 -> 16`), optical blur (`0 -> 1.1 px`), uneven illumination vignette (`0 -> 0.28`), paper tinting, and JPEG compression (`Q=100 -> Q=42`).

### Five Verifiable Task Types
| Task Type | Answer Type | Verifiable Ground-Truth Computation | Target VLM Capability |
|---|---|---|---|
| `flow_reachability` | `yes_no` | `nx.has_path(g_live, tank, sink)` respecting closed valves | Directed multi-hop graph tracing |
| `valve_isolation` | `tag_id` / `yes_no` | Single-valve cut enumeration on `g_live` (all valid cuts accepted) | Counterfactual topological intervention |
| `crossing_disambiguation` | `yes_no` | Exact `CrossingSpec` (`NO`) vs. `tjunction` incident edges (`YES`) | Fine-grained intersection geometry |
| `sensor_tag_reading` | `reading` / `tag_id` | Direct lookup from `NodeSpec(kind="sensor")` attached to host | Small-font OCR under scan degradation |
| `component_count` | `integer` | Exact count of closed valves / pumps / sensors in `GraphSpec` | Visual symbol discrimination & counting |

---

## 4. Quality Gates & Anti-Leakage Guarantees
Every generated diagram and task must pass 5 automated gates in `src/validator.py`:
1. **`schema_integrity`:** Strict Pydantic v2 validation + SHA-256 `graph_hash` verification.
2. **`graph_connectivity`:** Acyclic DAG check, valid edge endpoints, non-empty source tanks and sinks.
3. **`bbox_collision`:** Exact pixel-space bounding-box verification guaranteeing zero label-to-label overlaps, zero label-to-other-symbol overlaps, and strict in-bounds placement.
4. **`image_legibility`:** Resolution check + minimum grayscale contrast standard deviation (`>= 12.0`).
5. **`blind_text_filter`:** Rejects any prompt where the answer leaks verbatim in the question text and enforces that a deterministic blind text-only solver achieves `<= 35%` accuracy across the dataset.

---

## 5. Model Choices & Evaluation Design
- **Model Registry (`config.yaml`):** Compares three distinct VLM tiers — **Gemini 2.5 Flash** (fast proprietary frontier), **GPT-4o** (balanced proprietary frontier), and **Qwen2.5-VL-72B** (strong open-weights VLM via OpenRouter).
- **Deterministic Prompting & Grading:** Temperature `0.0`, standardized `FINAL ANSWER: <value>` protocol, regex/unit normalization (e.g., `82 °C` == `82 C`), and multi-answer cut-set support for `valve_isolation`.
- **Offline Reproducibility (`--mock`):** Seeded `MockVLMClient` reproduces realistic model-tier and perturbation-dependent failure profiles so judges can verify the full pipeline, charts, and HTML inspector offline in seconds without API keys.
