"""Stdlib-only in-process tests for UI server hardening (Item 7)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import yaml

from src.schemas import ValidationReport
from src.ui_server import _make_handler


class _FakeSocket:
    """Minimal stdlib in-memory socket adapter for BaseHTTPRequestHandler."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args: Any, **kwargs: Any) -> io.BytesIO:
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


def _dispatch(
    handler_cls: type,
    method: str,
    path: str,
    body: bytes = b"",
    content_type: str = "application/json",
) -> tuple[int, dict[str, Any]]:
    raw_req = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: localhost\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"\r\n"
    ).encode("utf-8") + body

    sock = _FakeSocket(raw_req)
    handler_cls(sock, ("127.0.0.1", 12345), server=None)
    raw_resp = sock._wfile.getvalue().decode("utf-8")
    head, _, resp_body = raw_resp.partition("\r\n\r\n")
    status_code = int(head.splitlines()[0].split()[1])
    payload = json.loads(resp_body) if resp_body.strip().startswith("{") else {"raw": resp_body}
    return status_code, payload


def test_ui_rejects_live_mode_without_env_flag(monkeypatch) -> None:
    monkeypatch.delenv("VTF_ALLOW_LIVE", raising=False)
    handler_cls = _make_handler("config.yaml")
    code, data = _dispatch(
        handler_cls,
        "POST",
        "/api/run",
        json.dumps({"seed": 42, "num_tasks": 10, "mock": False}).encode("utf-8"),
    )
    assert code == 403
    assert "VTF_ALLOW_LIVE" in data["error"]


def test_ui_returns_400_for_malformed_json() -> None:
    handler_cls = _make_handler("config.yaml")
    code, data = _dispatch(handler_cls, "POST", "/api/preview", b"{not valid json")
    assert code == 400
    assert "Malformed JSON" in data["error"]

    code2, data2 = _dispatch(handler_cls, "POST", "/api/run", b"[1, 2, 3]")
    assert code2 == 400
    assert "JSON object" in data2["error"]


def test_ui_clamps_seed_and_num_tasks_and_invalidates_eval_on_validation_failure(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out_dir = tmp_path / "outputs"
    val_dir = tmp_path / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    eval_file = out_dir / "eval_results.json"
    eval_file.write_text(json.dumps({"mode": "mock", "results": []}), encoding="utf-8")

    cfg["paths"]["outputs_dir"] = str(out_dir)
    cfg["paths"]["images_dir"] = str(out_dir / "tasks" / "images")
    cfg["paths"]["charts_dir"] = str(out_dir / "charts")
    cfg["paths"]["validation_dir"] = str(val_dir)
    cfg["paths"]["dataset_file"] = str(out_dir / "dataset.jsonl")
    cfg["paths"]["eval_results_file"] = str(eval_file)
    cfg["paths"]["findings_report_file"] = str(out_dir / "findings_report.md")
    cfg["paths"]["html_report_file"] = str(out_dir / "report.html")

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    captured: dict[str, Any] = {}

    def fake_cmd_generate(c, seed_override=None, num_tasks_override=None):
        captured["seed"] = seed_override
        captured["num_tasks"] = num_tasks_override
        return [], []

    def fake_validate_dataset(**kwargs):
        return (
            ValidationReport(
                total_diagrams=0,
                total_tasks=0,
                passed_diagrams=0,
                passed_tasks=0,
                rejected_tasks=0,
                blind_text_accuracy=0.0,
                passed=False,
            ),
            [],
        )

    monkeypatch.setattr("src.cli.cmd_generate", fake_cmd_generate)
    monkeypatch.setattr("src.ui_server.validate_dataset", fake_validate_dataset)

    handler_cls = _make_handler(str(cfg_path))
    code, data = _dispatch(
        handler_cls,
        "POST",
        "/api/run",
        json.dumps({"seed": -999, "num_tasks": 9999, "mock": True}).encode("utf-8"),
    )
    assert code == 400
    assert captured["seed"] == 0
    assert captured["num_tasks"] == 180
    # Stale eval_results.json must be invalidated on validation failure
    assert not eval_file.exists()
