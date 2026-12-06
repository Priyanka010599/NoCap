"""Unit tests for deterministic answer parsing, grading, and failure taxonomy."""

from __future__ import annotations

from src.evaluator import classify_failure, grade_answer, parse_answer
from src.schemas import TaskItem


def _make_task(
    task_type: str,
    answer_type: str,
    gt: str,
    acceptable: list[str] | None = None,
    perturbation: str = "clean",
) -> TaskItem:
    return TaskItem(
        task_id="test_task_01",
        diagram_id="pid_test_01",
        seed=1,
        complexity="medium",
        perturbation=perturbation,  # type: ignore[arg-type]
        task_type=task_type,  # type: ignore[arg-type]
        question="Dummy question",
        answer_type=answer_type,  # type: ignore[arg-type]
        ground_truth=gt,
        acceptable_answers=acceptable or [gt],
        image_path="outputs/tasks/images/pid_test_01.png",
        graph_hash="0123456789abcdef",
    )


def test_parse_and_grade_yes_no() -> None:
    task = _make_task("flow_reachability", "yes_no", "NO")
    raw = "Tracing from TK-101, valve V-102 is closed.\nFINAL ANSWER: **No.**"
    parsed = parse_answer(raw, "yes_no")
    assert parsed == "NO"
    assert grade_answer(parsed, task) is True


def test_parse_and_grade_tag_id_with_multiple_valid_cuts() -> None:
    task = _make_task(
        "valve_isolation", "tag_id", "V-101", acceptable=["V-101", "V-103"]
    )
    raw = "Either V-101 or V-103 blocks flow.\nFINAL ANSWER: `v-103`"
    parsed = parse_answer(raw, "tag_id")
    assert parsed == "V-103"
    assert grade_answer(parsed, task) is True


def test_parse_and_grade_sensor_reading_normalization() -> None:
    task = _make_task("sensor_tag_reading", "reading", "82 C")
    raw = "The temperature gauge shows 82 degrees.\nFINAL ANSWER: 82 °C"
    parsed = parse_answer(raw, "reading")
    assert parsed == "82 C"
    assert grade_answer(parsed, task) is True


def test_parse_and_grade_integer() -> None:
    task = _make_task("component_count", "integer", "3")
    raw = "There are three pumps.\nFINAL ANSWER: 3 pumps"
    parsed = parse_answer(raw, "integer")
    assert parsed == "3"
    assert grade_answer(parsed, task) is True


def test_failure_taxonomy_bucketing() -> None:
    t_yn_no = _make_task("crossing_disambiguation", "yes_no", "NO")
    assert classify_failure(t_yn_no, "YES") == "yes_no_false_positive"

    t_yn_yes = _make_task("flow_reachability", "yes_no", "YES")
    assert classify_failure(t_yn_yes, "NO") == "yes_no_false_negative"

    t_tag = _make_task("valve_isolation", "tag_id", "V-104")
    assert classify_failure(t_tag, "V-108") == "tag_wrong_number"
    assert classify_failure(t_tag, "P-104") == "tag_wrong_family"

    t_read = _make_task("sensor_tag_reading", "reading", "4.2 bar", perturbation="heavy_scan")
    assert classify_failure(t_read, "4.8 bar") == "reading_wrong_value"
    assert classify_failure(t_read, "4.2 C") == "reading_wrong_unit"

    t_cnt = _make_task("component_count", "integer", "2")
    assert classify_failure(t_cnt, "4") == "count_overestimate"
    assert classify_failure(t_cnt, "1") == "count_underestimate"
    assert classify_failure(t_cnt, "", error="Timeout") == "api_or_format_error"


def test_analyzer_insights_are_data_driven_and_mock_banner_present(tmp_path) -> None:
    """Analyzer produces distinct insights for different result sets and shows mock banner."""
    import json
    from src.analyzer import MOCK_BANNER_TEXT, analyze_results
    from src.schemas import EvalResult

    def _run_case(tag: str, fail_task_type: str, mode: str) -> tuple[str, str]:
        case_dir = tmp_path / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        tasks = [
            _make_task(tt, "yes_no", "YES", perturbation=pert).model_copy(
                update={"task_id": f"{tt}_{pert}", "complexity": comp}
            )
            for tt in [
                "flow_reachability",
                "valve_isolation",
                "crossing_disambiguation",
                "sensor_tag_reading",
                "component_count",
            ]
            for pert in ["clean", "heavy_scan"]
            for comp in ["simple", "complex"]
        ]
        ds_path = case_dir / "dataset.jsonl"
        ds_path.write_text("\n".join(t.model_dump_json() for t in tasks) + "\n", encoding="utf-8")

        evals = [
            EvalResult(
                task_id=t.task_id,
                diagram_id=t.diagram_id,
                model_id="m1",
                model_display_name="Model One",
                task_type=t.task_type,
                complexity=t.complexity,
                perturbation=t.perturbation,
                ground_truth="YES",
                raw_response="FINAL ANSWER: YES",
                parsed_answer="NO" if t.task_type == fail_task_type else "YES",
                is_correct=(t.task_type != fail_task_type),
                failure_bucket="err" if t.task_type == fail_task_type else None,
            )
            for t in tasks
        ]
        ev_path = case_dir / "eval_results.json"
        ev_path.write_text(
            json.dumps({"mode": mode, "results": [e.model_dump() for e in evals]}),
            encoding="utf-8",
        )
        md_path = case_dir / "findings.md"
        html_path = case_dir / "report.html"
        analyze_results(ev_path, ds_path, case_dir / "charts", md_path, html_path)
        return md_path.read_text(encoding="utf-8"), html_path.read_text(encoding="utf-8")

    md_a, html_a = _run_case("case_a", "component_count", "mock")
    md_b, html_b = _run_case("case_b", "flow_reachability", "live")

    assert "`component_count` (0.0%)" in md_a
    assert "`flow_reachability` (0.0%)" in md_b
    assert md_a != md_b

    assert MOCK_BANNER_TEXT in md_a
    assert MOCK_BANNER_TEXT in html_a
    assert MOCK_BANNER_TEXT not in md_b
    assert MOCK_BANNER_TEXT not in html_b


def test_gemini_client_uses_header_and_redacts_secret_on_429(tmp_path, monkeypatch) -> None:
    """Gemini key is sent only in x-goog-api-key header and never leaks into saved error."""
    import httpx
    from PIL import Image
    from src.model_clients import GeminiVLMClient, redact_secrets

    secret = "AIzaSySUPER_SECRET_TEST_KEY_999"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    img_path = tmp_path / "tiny.png"
    Image.new("RGB", (16, 16), color=(255, 255, 255)).save(img_path)

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["header_key"] = request.headers.get("x-goog-api-key")
        return httpx.Response(429, text=f"Quota exceeded for key={secret}")

    client = GeminiVLMClient(
        {"id": "gemini-2.5-flash", "provider": "gemini"},
        transport=httpx.MockTransport(handler),
    )
    resp = client.predict(str(img_path), "Test prompt")

    assert captured["header_key"] == secret
    assert "key=" not in captured["url"]
    assert secret not in captured["url"]
    assert resp.error is not None
    assert secret not in resp.error
    assert "429" in resp.error

    # Verify redaction helper strips ?key=, Bearer, and env values
    leaked = f"Error at https://api.example.com?key={secret} with Bearer tok_abc123"
    cleaned = redact_secrets(leaked)
    assert cleaned is not None
    assert secret not in cleaned
    assert "tok_abc123" not in cleaned


def test_gemini_client_thinking_config_multipart_and_finish_reason(tmp_path, monkeypatch) -> None:
    """Gemini sends thinkingBudget=0, maxOutputTokens=1024, joins all parts, and logs finishReason."""
    import json
    import httpx
    from PIL import Image
    from src.model_clients import GeminiVLMClient

    monkeypatch.setenv("GEMINI_API_KEY", "test_key_123456")
    img_path = tmp_path / "tiny.png"
    Image.new("RGB", (16, 16), color=(255, 255, 255)).save(img_path)

    captured_payload = {}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Part 1"}, {"text": "FINAL ANSWER: YES"}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    c1 = GeminiVLMClient({"id": "gemini-2.5-flash", "provider": "gemini"}, transport=httpx.MockTransport(ok_handler))
    r1 = c1.predict(str(img_path), "Prompt")
    gc = captured_payload["generationConfig"]
    assert gc["maxOutputTokens"] == 1024
    assert gc["thinkingConfig"] == {"thinkingBudget": 0}
    assert "Part 1" in r1.text and "FINAL ANSWER: YES" in r1.text
    assert r1.error is None

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]},
        )

    c2 = GeminiVLMClient({"id": "gemini-2.5-flash", "provider": "gemini"}, transport=httpx.MockTransport(empty_handler))
    r2 = c2.predict(str(img_path), "Prompt")
    assert r2.text == ""
    assert r2.error is not None and "MAX_TOKENS" in r2.error


def test_client_retries_429_and_honors_temperature(tmp_path, monkeypatch) -> None:
    """Client retries HTTP 429/5xx up to max_retries and passes configured temperature."""
    import json
    import httpx
    from PIL import Image
    from src.model_clients import GeminiVLMClient

    monkeypatch.setenv("GEMINI_API_KEY", "test_key_retry_99")
    img_path = tmp_path / "tiny.png"
    Image.new("RGB", (16, 16), color=(255, 255, 255)).save(img_path)

    attempts = {"n": 0, "temp": None}

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        attempts["temp"] = json.loads(request.content.decode("utf-8"))["generationConfig"]["temperature"]
        if attempts["n"] < 3:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "FINAL ANSWER: YES"}]}, "finishReason": "STOP"}]},
        )

    client = GeminiVLMClient(
        {"id": "gemini-2.5-flash", "provider": "gemini"},
        max_retries=2,
        temperature=0.25,
        transport=httpx.MockTransport(flaky_handler),
        retry_backoff_base=0.0,
    )
    resp = client.predict(str(img_path), "Prompt")
    assert attempts["n"] == 3
    assert attempts["temp"] == 0.25
    assert resp.error is None
    assert "YES" in resp.text
