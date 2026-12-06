"""Unified VLM adapter: Gemini API, OpenAI/OpenRouter endpoints, and deterministic --mock mode."""

from __future__ import annotations

import base64
import hashlib
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.schemas import TaskItem


@dataclass
class ModelResponse:
    """Standardized response payload from any VLM backend."""

    text: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


class BaseVLMClient:
    """Abstract interface for VLM adapters."""

    def __init__(
        self,
        model_cfg: dict[str, Any],
        timeout: float = 45.0,
        max_retries: int = 2,
        temperature: float = 0.0,
    ) -> None:
        self.model_id: str = model_cfg["id"]
        self.display_name: str = model_cfg.get("display_name", self.model_id)
        self.provider: str = model_cfg.get("provider", "mock")
        self.model_cfg = model_cfg
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.temperature = float(temperature)

    def predict(
        self, image_path: str, prompt: str, task: TaskItem | None = None
    ) -> ModelResponse:
        raise NotImplementedError


class MockVLMClient(BaseVLMClient):
    """Deterministic offline VLM simulator with realistic failure profiles."""

    PROFILE_BASE_ACC = {
        "frontier_strong": 0.92,
        "frontier_balanced": 0.86,
        "open_weights": 0.77,
    }
    COMPLEXITY_PENALTY = {"simple": 0.0, "medium": 0.08, "complex": 0.18}
    PERTURBATION_PENALTY = {"clean": 0.0, "mild_scan": 0.07, "heavy_scan": 0.19}
    TASK_PENALTY = {
        "component_count": 0.02,
        "flow_reachability": 0.06,
        "sensor_tag_reading": 0.08,
        "valve_isolation": 0.12,
        "crossing_disambiguation": 0.16,
    }

    def predict(
        self, image_path: str, prompt: str, task: TaskItem | None = None
    ) -> ModelResponse:
        if task is None:
            return ModelResponse(text="FINAL ANSWER: YES", latency_ms=12.0)

        profile = self.model_cfg.get("mock_profile", "frontier_balanced")
        seed_str = f"{self.model_id}::{task.task_id}::{task.seed}"
        seed_int = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed_int)

        base = self.PROFILE_BASE_ACC.get(profile, 0.80)
        p_correct = (
            base
            - self.COMPLEXITY_PENALTY.get(task.complexity, 0.0)
            - self.PERTURBATION_PENALTY.get(task.perturbation, 0.0)
            - self.TASK_PENALTY.get(task.task_type, 0.0)
        )
        # Heavy scan hurts sensor OCR disproportionately
        if task.perturbation == "heavy_scan" and task.task_type == "sensor_tag_reading":
            p_correct -= 0.12
        # Open-weights models struggle more on complex bridge crossings
        if profile == "open_weights" and task.task_type == "crossing_disambiguation":
            p_correct -= 0.08

        p_correct = max(0.15, min(0.98, p_correct))
        is_hit = rng.random() < p_correct

        if is_hit:
            ans = task.ground_truth
        else:
            ans = self._fabricate_realistic_error(task, rng)

        base_lat = {"frontier_strong": 620, "frontier_balanced": 940, "open_weights": 1180}.get(
            profile, 850
        )
        latency = round(base_lat + rng.uniform(-110, 240), 1)
        return ModelResponse(
            text=f"Reasoning: Inspected the P&ID layout and trace.\nFINAL ANSWER: {ans}",
            latency_ms=latency,
            prompt_tokens=980 + rng.randint(0, 120),
            completion_tokens=28 + rng.randint(0, 18),
        )

    @staticmethod
    def _fabricate_realistic_error(task: TaskItem, rng: random.Random) -> str:
        gt = task.ground_truth.strip()
        if task.answer_type == "yes_no":
            return "NO" if gt.upper() == "YES" else "YES"
        if task.answer_type == "integer":
            val = int(gt) if gt.isdigit() else 2
            delta = rng.choice([-1, 1])
            return str(max(0, val + delta))
        if task.answer_type == "tag_id":
            m = re.match(r"^([A-Z]+)-(\d+)$", gt)
            if m:
                prefix, num = m.group(1), int(m.group(2))
                return f"{prefix}-{num + rng.choice([1, 2, 3]):03d}"
            return "V-109"
        if task.answer_type == "reading":
            parts = gt.split()
            if len(parts) >= 2:
                try:
                    num = float(parts[0])
                    unit = " ".join(parts[1:])
                    if "." in parts[0]:
                        return f"{num + rng.choice([0.6, -0.5, 1.0]):.1f} {unit}"
                    return f"{int(num) + rng.choice([10, -8, 12])} {unit}"
                except ValueError:
                    pass
            return "9.9 bar"
        return "UNKNOWN"


_SECRET_ENV_VARS = ("GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")


def redact_secrets(text: str | None) -> str | None:
    """Strip API keys, Bearer tokens, and ?key= query values from error strings."""
    if text is None:
        return None
    out = re.sub(r"(?i)([?&]key=)[^&\s'\"]+", r"\1[REDACTED]", text)
    out = re.sub(r"(?i)(Bearer\s+)[^\s'\",]+", r"\1[REDACTED]", out)
    for var in _SECRET_ENV_VARS:
        val = os.getenv(var, "").strip()
        if val and len(val) >= 6:
            out = out.replace(val, "[REDACTED]")
    return out


def _post_with_retries(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int,
    backoff_base: float = 0.5,
) -> httpx.Response:
    """POST with seed-free exponential backoff retries on HTTP 429 and 5xx."""
    last_resp: httpx.Response | None = None
    for attempt in range(max_retries + 1):
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code not in (429,) and resp.status_code < 500:
            resp.raise_for_status()
            return resp
        last_resp = resp
        if attempt < max_retries and backoff_base > 0:
            time.sleep(backoff_base * (2 ** attempt))
    assert last_resp is not None
    last_resp.raise_for_status()
    return last_resp


class GeminiVLMClient(BaseVLMClient):
    """Live Google Gemini API client via REST (httpx)."""

    def __init__(
        self,
        model_cfg: dict[str, Any],
        timeout: float = 45.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        transport: httpx.BaseTransport | None = None,
        retry_backoff_base: float = 0.5,
    ) -> None:
        super().__init__(
            model_cfg, timeout=timeout, max_retries=max_retries, temperature=temperature
        )
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.transport = transport
        self.retry_backoff_base = retry_backoff_base

    def predict(
        self, image_path: str, prompt: str, task: TaskItem | None = None
    ) -> ModelResponse:
        if not self.api_key:
            return ModelResponse(
                text="", latency_ms=0.0, error="Missing GEMINI_API_KEY in environment."
            )

        b64_img = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": b64_img}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": 1024,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = _post_with_retries(
                    client,
                    url,
                    headers,
                    payload,
                    max_retries=self.max_retries,
                    backoff_base=self.retry_backoff_base,
                )
                data = resp.json()
            latency = (time.perf_counter() - t0) * 1000.0
            cand = (data.get("candidates") or [{}])[0]
            parts = cand.get("content", {}).get("parts") or []
            text = "\n".join(
                str(p["text"]) for p in parts if isinstance(p, dict) and p.get("text")
            ).strip()
            finish_reason = cand.get("finishReason", "UNKNOWN")
            err = None if text else f"Empty response (finishReason={finish_reason})"
            usage = data.get("usageMetadata", {})
            return ModelResponse(
                text=text,
                latency_ms=round(latency, 1),
                prompt_tokens=int(usage.get("promptTokenCount", 0)),
                completion_tokens=int(usage.get("candidatesTokenCount", 0)),
                error=err,
            )
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return ModelResponse(
                text="", latency_ms=round(latency, 1), error=redact_secrets(str(exc))
            )


class OpenAICompatibleVLMClient(BaseVLMClient):
    """Live OpenAI / OpenRouter vision-language client via httpx."""

    def __init__(
        self,
        model_cfg: dict[str, Any],
        timeout: float = 45.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        transport: httpx.BaseTransport | None = None,
        retry_backoff_base: float = 0.5,
    ) -> None:
        super().__init__(
            model_cfg, timeout=timeout, max_retries=max_retries, temperature=temperature
        )
        self.transport = transport
        self.retry_backoff_base = retry_backoff_base
        if self.provider == "openrouter":
            self.api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
            self.endpoint = "https://openrouter.ai/api/v1/chat/completions"
            self.remote_model = model_cfg.get("model_slug", self.model_id)
        else:
            self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
            self.endpoint = "https://api.openai.com/v1/chat/completions"
            self.remote_model = model_cfg.get("model_slug", self.model_id)

    def predict(
        self, image_path: str, prompt: str, task: TaskItem | None = None
    ) -> ModelResponse:
        if not self.api_key:
            env_var = "OPENROUTER_API_KEY" if self.provider == "openrouter" else "OPENAI_API_KEY"
            return ModelResponse(
                text="", latency_ms=0.0, error=f"Missing {env_var} in environment."
            )

        b64_img = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.remote_model,
            "temperature": self.temperature,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                        },
                    ],
                }
            ],
        }
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = _post_with_retries(
                    client,
                    self.endpoint,
                    headers,
                    payload,
                    max_retries=self.max_retries,
                    backoff_base=self.retry_backoff_base,
                )
                data = resp.json()
            latency = (time.perf_counter() - t0) * 1000.0
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return ModelResponse(
                text=text,
                latency_ms=round(latency, 1),
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
            )
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return ModelResponse(
                text="", latency_ms=round(latency, 1), error=redact_secrets(str(exc))
            )


def build_vlm_client(
    model_cfg: dict[str, Any],
    mock: bool = False,
    timeout: float = 45.0,
    max_retries: int = 2,
    temperature: float = 0.0,
) -> BaseVLMClient:
    """Factory returning the appropriate live or deterministic mock VLM client."""
    if mock:
        return MockVLMClient(
            model_cfg, timeout=timeout, max_retries=max_retries, temperature=temperature
        )
    provider = model_cfg.get("provider", "openai")
    if provider == "gemini":
        return GeminiVLMClient(
            model_cfg, timeout=timeout, max_retries=max_retries, temperature=temperature
        )
    return OpenAICompatibleVLMClient(
        model_cfg, timeout=timeout, max_retries=max_retries, temperature=temperature
    )
