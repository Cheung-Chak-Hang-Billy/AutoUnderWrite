"""LLM clients and response parsing."""

from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from .config import LLMConfig


class LLMError(RuntimeError):
    pass


class PermanentLLMError(LLMError):
    """A 4xx response that should not be retried."""


class BudgetExceeded(LLMError):
    """Raised when a configured call or cost budget is exhausted."""


@dataclass
class Usage:
    """Token and cost accounting for one or more LLM calls."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    stages: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def record(self, stage: str, prompt_tokens: int, completion_tokens: int, cost: float) -> None:
        self.calls += 1
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        self.cost_usd += float(cost)
        bucket = self.stages.setdefault(
            stage, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
        )
        bucket["calls"] += 1
        bucket["prompt_tokens"] += int(prompt_tokens)
        bucket["completion_tokens"] += int(completion_tokens)
        bucket["cost_usd"] += float(cost)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "stages": self.stages,
        }


class LLMClient:
    def __init__(self) -> None:
        self.usage = Usage()
        self.max_cost_usd = 0.0
        self.max_calls = 0

    def _check_budget(self) -> None:
        if self.max_calls and self.usage.calls >= self.max_calls:
            raise BudgetExceeded(
                f"LLM call budget exhausted ({self.usage.calls}/{self.max_calls} calls)"
            )
        if self.max_cost_usd and self.usage.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded(
                f"LLM cost budget exhausted (${self.usage.cost_usd:.4f}/${self.max_cost_usd:.2f})"
            )

    def complete(
        self,
        stage: str,
        system: str,
        user: str,
        temperature: Optional[float] = None,
    ) -> str:
        raise NotImplementedError


MOCK_FILES = {
    "problem_analysis": "problem_analysis.txt",
    "theory_evolution": "proposal.json",
    "math_audit": "audit.txt",
    "fix_math": "proposal.json",
    "pseudocode": "pseudocode.md",
    "pseudocode_review": "pseudocode_review.json",
    "coding": "code.py",
    "code_review": "code_review.json",
    "calibration": "calibration.json",
    "referee": "referee.json",
}


class MockLLM(LLMClient):
    """Deterministic fixture-backed client for tests and demos."""

    def __init__(self, fixture_dir: Path) -> None:
        super().__init__()
        self.fixture_dir = Path(fixture_dir)

    def complete(
        self,
        stage: str,
        system: str,
        user: str,
        temperature: Optional[float] = None,
    ) -> str:
        filename = MOCK_FILES.get(stage)
        if not filename:
            raise LLMError(f"no mock fixture for stage: {stage}")
        path = self.fixture_dir / filename
        if not path.exists():
            raise LLMError(f"missing mock fixture: {path}")
        return path.read_text(encoding="utf-8")


class OpenAICompatibleLLM(LLMClient):
    """Minimal OpenAI-compatible chat-completions client."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__()
        self.config = config
        self.max_cost_usd = float(config.max_cost_usd or 0.0)
        self.max_calls = int(config.max_calls or 0)
        if not config.api_key:
            raise LLMError(
                f"Missing API key. Set {config.api_key_env} or use --mock."
            )

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens / 1_000_000.0 * float(self.config.input_cost_per_million)
            + completion_tokens / 1_000_000.0 * float(self.config.output_cost_per_million)
        )

    def complete(
        self,
        stage: str,
        system: str,
        user: str,
        temperature: Optional[float] = None,
    ) -> str:
        self._check_budget()
        temp = temperature
        if temp is None:
            temp = self.config.temperatures.get(stage, 0.2)
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temp,
            "max_tokens": int(self.config.max_tokens),
        }
        if getattr(self.config, "thinking", ""):
            payload["thinking"] = {"type": self.config.thinking}
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Optional[Exception] = None
        for attempt in range(self.config.max_retries):
            try:
                with httpx.Client(timeout=self.config.timeout) as client:
                    response = client.post(url, json=payload, headers=headers)
                    if response.status_code >= 400:
                        detail = (response.text or "").strip()[:1000]
                        message = (
                            f"HTTP {response.status_code} from {url}: {detail}"
                        )
                        if 400 <= response.status_code < 500:
                            raise PermanentLLMError(message)
                        raise LLMError(message)
                    data = response.json()
                choice = data["choices"][0]
                message = choice.get("message") or {}
                text = message.get("content") or ""
                reasoning = message.get("reasoning_content") or ""
                reported = data.get("usage") or {}
                prompt_tokens = int(
                    reported.get("prompt_tokens") or max(1, len(system + user) // 4)
                )
                completion_tokens = int(
                    reported.get("completion_tokens")
                    or max(1, len(text or reasoning) // 4)
                )
                self.usage.record(
                    stage,
                    prompt_tokens,
                    completion_tokens,
                    self._cost(prompt_tokens, completion_tokens),
                )
                if not text.strip():
                    raise PermanentLLMError(
                        f"Empty content from model '{self.config.model}' "
                        f"(finish_reason={choice.get('finish_reason')}, "
                        f"reasoning_chars={len(reasoning)}). If DeepSeek thinking "
                        "mode is on, set 'thinking: disabled' in configs/llm.yaml."
                    )
                return text
            except (BudgetExceeded, PermanentLLMError):
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(2**attempt)
        raise LLMError(f"LLM request failed after retries: {last_error}")


def extract_json(text: str) -> Dict[str, Any]:
    """Parse a JSON object from an LLM response, including fenced blocks."""

    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in response")
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Common LLM issues: trailing commas and Python-style single quotes.
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            value = ast.literal_eval(candidate)
            if not isinstance(value, dict):
                raise ValueError("Parsed value is not a JSON object")
            return value


def extract_code(text: str) -> str:
    """Extract Python code from a response, preferring fenced blocks."""

    fence = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    if "def " in text:
        return text.strip()
    raise ValueError("No Python code found in response")


def verdict_is_pass(text: str) -> bool:
    upper = text.upper()
    if "OVERALL: PASS" in upper or "OVERALL:PASS" in upper:
        return True
    try:
        data = extract_json(text)
        return str(data.get("verdict", "")).upper() == "PASS"
    except Exception:
        return False
