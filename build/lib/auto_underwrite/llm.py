"""LLM clients and response parsing."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from .config import LLMConfig


class LLMError(RuntimeError):
    pass


class LLMClient:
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
        self.config = config
        if not config.api_key:
            raise LLMError(
                f"Missing API key. Set {config.api_key_env} or use --mock."
            )

    def complete(
        self,
        stage: str,
        system: str,
        user: str,
        temperature: Optional[float] = None,
    ) -> str:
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
            "max_tokens": 4096,
        }
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Optional[Exception] = None
        for attempt in range(self.config.max_retries):
            try:
                with httpx.Client(timeout=self.config.timeout) as client:
                    response = client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                return data["choices"][0]["message"]["content"]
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
        # Common LLM issue: trailing commas.
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        return json.loads(candidate)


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
