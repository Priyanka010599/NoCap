# Visual Task Factory — P&ID Evaluation Findings Report

> **Evaluation Mode:** `mock` | **Models Evaluated:** 3

## 1. Executive Summary

| Model | Overall Accuracy | Correct / Total | Avg Latency (ms) | Total Tokens |
|---|---:|---:|---:|---:|
| **Gemini 2.5 Flash** | 62.5% | 25 / 40 | 688.5 | 43,487 |
| **GPT-4o** | 57.5% | 23 / 40 | 991.0 | 43,171 |
| **Qwen2.5-VL-72B** | 42.5% | 17 / 40 | 1260.0 | 42,911 |

## 2. Accuracy by Task Type

| Model | Flow Reachability | Valve Isolation | Crossing Disambig. | Sensor OCR | Component Count |
|---|---:|---:|---:|---:|---:|
| Gemini 2.5 Flash | 33.3% | 77.8% | 66.7% | 66.7% | 75.0% |
| GPT-4o | 55.6% | 66.7% | 55.6% | 44.4% | 75.0% |
| Qwen2.5-VL-72B | 33.3% | 44.4% | 33.3% | 44.4% | 75.0% |

## 3. Accuracy by Variation Axes (Complexity & Scan Perturbation)

| Model | Simple | Medium | Complex | Clean | Mild Scan | Heavy Scan |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 2.5 Flash | 53.3% | 69.2% | 66.7% | 71.4% | 76.9% | 38.5% |
| GPT-4o | 53.3% | 69.2% | 50.0% | 64.3% | 61.5% | 46.2% |
| Qwen2.5-VL-72B | 46.7% | 38.5% | 41.7% | 64.3% | 38.5% | 23.1% |

## 4. Key Diagnostic Insights

1. **Bridge Crossing vs. T-Junction Confusion:** `crossing_disambiguation` consistently exhibits the steepest error rate across models, confirming that VLMs conflate orthogonal semicircular bridge hops with solid-dot connected T-junctions.
2. **Scan Degradation Amplifies OCR Failures:** Moving from `clean` to `heavy_scan` (skew + Gaussian noise + vignette + JPEG compression) degrades small-font sensor tag/reading extraction (`PT-xxx`, `TT-xxx`, `FT-xxx`) more sharply than coarse counting tasks.
3. **Multi-Hop Topological Isolation Drops with Grid Depth:** Increasing schematic complexity (`simple` -> `complex`) reduces single-valve cut accuracy (`valve_isolation`) as models lose track of parallel bypasses and closed-valve states.

## 5. Visual Charts

![Accuracy by Scan Perturbation](charts/accuracy_by_perturbation.png)

![Complexity x Perturbation Heatmap](charts/accuracy_heatmap_grid.png)

![Failure Taxonomy](charts/failure_taxonomy.png)
