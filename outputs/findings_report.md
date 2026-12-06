# Visual Task Factory — P&ID Evaluation Findings Report

> [!WARNING]
> **SIMULATED RESULTS — mock model, not real VLM output**

> **Evaluation Mode:** `mock` | **Models Evaluated:** 3

## 1. Executive Summary

| Model | Overall Accuracy | Correct / Total | Avg Latency (ms) | Total Tokens |
|---|---:|---:|---:|---:|
| **Gemini 2.5 Flash** | 58.9% | 53 / 90 | 675.5 | 96,843 |
| **GPT-4o** | 67.8% | 61 / 90 | 993.7 | 97,436 |
| **Qwen2.5-VL-72B** | 53.3% | 48 / 90 | 1250.0 | 96,529 |

## 2. Accuracy by Task Type

| Model | Flow Reachability | Valve Isolation | Crossing Disambig. | Sensor OCR | Component Count |
|---|---:|---:|---:|---:|---:|
| Gemini 2.5 Flash | 66.7% | 66.7% | 38.9% | 50.0% | 72.2% |
| GPT-4o | 66.7% | 50.0% | 55.6% | 72.2% | 94.4% |
| Qwen2.5-VL-72B | 50.0% | 50.0% | 55.6% | 61.1% | 50.0% |

## 3. Accuracy by Variation Axes (Complexity & Scan Perturbation)

| Model | Simple | Medium | Complex | Clean | Mild Scan | Heavy Scan |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 2.5 Flash | 90.0% | 46.7% | 40.0% | 63.3% | 56.7% | 56.7% |
| GPT-4o | 76.7% | 76.7% | 50.0% | 73.3% | 70.0% | 60.0% |
| Qwen2.5-VL-72B | 70.0% | 43.3% | 46.7% | 73.3% | 66.7% | 20.0% |

## 4. Key Diagnostic Insights

1. **Worst Task Type by Model:** Gemini 2.5 Flash: `crossing_disambiguation` (38.9%); GPT-4o: `valve_isolation` (50.0%); Qwen2.5-VL-72B: `flow_reachability` (50.0%).
2. **Clean → Heavy Scan Degradation:** Largest drop on `sensor_tag_reading` (77.8% -> 38.9%, +38.9%). Breakdown: `sensor_tag_reading` (77.8% -> 38.9%, +38.9%), `component_count` (88.9% -> 55.6%, +33.3%), `crossing_disambiguation` (66.7% -> 38.9%, +27.8%), `valve_isolation` (55.6% -> 38.9%, +16.7%), `flow_reachability` (61.1% -> 55.6%, +5.5%).
3. **Simple → Complex Scaling Drop:** Gemini 2.5 Flash (90.0% -> 40.0%, +50.0%); GPT-4o (76.7% -> 50.0%, +26.7%); Qwen2.5-VL-72B (70.0% -> 46.7%, +23.3%).

## 5. Visual Charts

![Accuracy by Scan Perturbation](charts/accuracy_by_perturbation.png)

![Complexity x Perturbation Heatmap](charts/accuracy_heatmap_grid.png)

![Failure Taxonomy](charts/failure_taxonomy.png)
