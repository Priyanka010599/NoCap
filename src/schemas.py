"""Pydantic schemas for the Visual Task Factory pipeline."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class BBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates (origin top-left)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def intersects(self, other: "BBox", margin: float = 0.0) -> bool:
        """Return True if boxes overlap (optionally expanded by margin px)."""
        return not (
            self.x2 + margin <= other.x1
            or other.x2 + margin <= self.x1
            or self.y2 + margin <= other.y1
            or other.y2 + margin <= self.y1
        )

    def iou(self, other: "BBox") -> float:
        """Compute Intersection over Union."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0


NodeKind = Literal[
    "tank",
    "pump",
    "valve",
    "heat_exchanger",
    "sensor",
    "tjunction",
    "sink",
]


class NodeSpec(BaseModel):
    """A single P&ID component or junction node."""

    id: str
    kind: NodeKind
    label: str
    row: int
    col: int
    x: float
    y: float
    state: str = "normal"  # e.g., open, closed, running, normal
    subtype: str = ""  # e.g., gate, ball, pressure, temperature, flow
    reading: str | None = None
    attached_to: str | None = None  # For sensors mounted on a pipe/node
    symbol_bbox: BBox | None = None
    label_bbox: BBox | None = None


class EdgeSpec(BaseModel):
    """A directed process or instrument line between two nodes."""

    id: str
    pipe_id: str
    source: str
    target: str
    waypoints: list[tuple[float, float]] = Field(default_factory=list)
    waypoints_px: list[tuple[float, float]] = Field(default_factory=list)
    label_bbox: BBox | None = None
    line_style: Literal["process", "instrument"] = "process"
    has_arrow: bool = True


class CrossingSpec(BaseModel):
    """Explicit record of an orthogonal pipe crossing (non-connecting bridge jump)."""

    id: str
    horizontal_edge_id: str
    vertical_edge_id: str
    x: float
    y: float
    is_connected: bool = False  # Always False for bridge jumps


class GraphSpec(BaseModel):
    """Complete deterministic specification of a synthetic P&ID diagram."""

    diagram_id: str
    seed: int
    complexity: Literal["simple", "medium", "complex"]
    perturbation: Literal["clean", "mild_scan", "heavy_scan"]
    rows: int
    cols: int
    nodes: list[NodeSpec]
    edges: list[EdgeSpec]
    crossings: list[CrossingSpec] = Field(default_factory=list)
    image_width: int = 1400
    image_height: int = 920
    image_path: str = ""
    title_bbox: BBox | None = None
    legend_bbox: BBox | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


TaskType = Literal[
    "flow_reachability",
    "valve_isolation",
    "crossing_disambiguation",
    "sensor_tag_reading",
    "component_count",
]

AnswerType = Literal["yes_no", "tag_id", "tag_set", "integer", "reading"]


class TaskItem(BaseModel):
    """A single verifiable visual reasoning question tied to a rendered P&ID."""

    task_id: str
    diagram_id: str
    seed: int
    complexity: Literal["simple", "medium", "complex"]
    perturbation: Literal["clean", "mild_scan", "heavy_scan"]
    task_type: TaskType
    question: str
    answer_type: AnswerType
    ground_truth: str
    acceptable_answers: list[str] = Field(default_factory=list)
    image_path: str
    graph_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ValidationIssue(BaseModel):
    """A single quality-gate finding."""

    item_id: str
    gate: str
    severity: Literal["error", "warning"]
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationReport(BaseModel):
    """Aggregated validation results across all generated diagrams and tasks."""

    total_diagrams: int
    total_tasks: int
    passed_diagrams: int
    passed_tasks: int
    rejected_tasks: int
    blind_text_accuracy: float
    passed: bool
    gate_summary: dict[str, dict[str, int]] = Field(default_factory=dict)
    issues: list[ValidationIssue] = Field(default_factory=list)


class EvalResult(BaseModel):
    """Evaluation outcome for a single (model, task) pair."""

    task_id: str
    diagram_id: str
    model_id: str
    model_display_name: str
    task_type: TaskType
    complexity: Literal["simple", "medium", "complex"]
    perturbation: Literal["clean", "mild_scan", "heavy_scan"]
    ground_truth: str
    raw_response: str
    parsed_answer: str
    is_correct: bool
    failure_bucket: str | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None
