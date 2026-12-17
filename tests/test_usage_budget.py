import httpx
import pytest

from auto_underwrite.config import LLMConfig
from auto_underwrite.llm import (
    BudgetExceeded,
    MockLLM,
    OpenAICompatibleLLM,
    PermanentLLMError,
)


def test_usage_accounting():
    client = MockLLM("/tmp")
    client.usage.record("coding", 100, 50, 0.001)
    client.usage.record("referee", 20, 10, 0.0005)
    data = client.usage.to_dict()
    assert data["calls"] == 2
    assert data["prompt_tokens"] == 120
    assert data["completion_tokens"] == 60
    assert data["total_tokens"] == 180
    assert data["cost_usd"] == pytest.approx(0.0015)
    assert data["stages"]["coding"]["calls"] == 1


def test_cost_estimate_uses_config_prices(monkeypatch):
    monkeypatch.setenv("AU_TEST_KEY", "x")
    config = LLMConfig(
        api_key_env="AU_TEST_KEY",
        input_cost_per_million=1.0,
        output_cost_per_million=2.0,
    )
    client = OpenAICompatibleLLM(config)
    assert client._cost(1_000_000, 0) == pytest.approx(1.0)
    assert client._cost(0, 1_000_000) == pytest.approx(2.0)
    assert client._cost(500_000, 500_000) == pytest.approx(1.5)


def test_call_budget_stops_before_request(monkeypatch):
    monkeypatch.setenv("AU_TEST_KEY", "x")
    client = OpenAICompatibleLLM(LLMConfig(api_key_env="AU_TEST_KEY", max_calls=1))
    client.usage.record("coding", 10, 10, 0.0)
    with pytest.raises(BudgetExceeded):
        client.complete("coding", "system", "user")


def test_cost_budget_stops_before_request(monkeypatch):
    monkeypatch.setenv("AU_TEST_KEY", "x")
    client = OpenAICompatibleLLM(
        LLMConfig(api_key_env="AU_TEST_KEY", max_cost_usd=0.01)
    )
    client.usage.record("coding", 10, 10, 0.02)
    with pytest.raises(BudgetExceeded):
        client.complete("coding", "system", "user")


class _BadResponse:
    status_code = 400
    text = '{"error":{"message":"Invalid max_tokens value, valid range [1, 8192]"}}'


class _RecordingClient:
    calls = 0

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, *args, **kwargs):
        type(self).calls += 1
        return _BadResponse()


def test_400_reports_body_and_is_not_retried(monkeypatch):
    monkeypatch.setenv("AU_TEST_KEY", "x")
    _RecordingClient.calls = 0
    monkeypatch.setattr(httpx, "Client", _RecordingClient)
    client = OpenAICompatibleLLM(
        LLMConfig(api_key_env="AU_TEST_KEY", max_retries=3)
    )
    with pytest.raises(PermanentLLMError) as exc:
        client.complete("analysis", "system", "user")
    assert "Invalid max_tokens" in str(exc.value)
    assert _RecordingClient.calls == 1


class _OkResponse:
    status_code = 200
    text = ""

    def __init__(self, content, reasoning="", finish="stop"):
        self.content = content
        self.reasoning = reasoning
        self.finish = finish

    def json(self):
        return {
            "choices": [
                {
                    "message": {
                        "content": self.content,
                        "reasoning_content": self.reasoning,
                    },
                    "finish_reason": self.finish,
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }


class _PayloadClient:
    last_payload = None
    response = None

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None, headers=None):
        type(self).last_payload = json
        return type(self).response


def test_thinking_is_disabled_in_payload(monkeypatch):
    monkeypatch.setenv("AU_TEST_KEY", "x")
    _PayloadClient.response = _OkResponse('{"a": 1}')
    monkeypatch.setattr(httpx, "Client", _PayloadClient)
    client = OpenAICompatibleLLM(
        LLMConfig(api_key_env="AU_TEST_KEY", thinking="disabled")
    )
    assert client.complete("analysis", "system", "user") == '{"a": 1}'
    assert _PayloadClient.last_payload["thinking"] == {"type": "disabled"}


def test_empty_content_raises_clear_error(monkeypatch):
    monkeypatch.setenv("AU_TEST_KEY", "x")
    _PayloadClient.response = _OkResponse(
        "", reasoning="long chain of thought", finish="length"
    )
    monkeypatch.setattr(httpx, "Client", _PayloadClient)
    client = OpenAICompatibleLLM(LLMConfig(api_key_env="AU_TEST_KEY"))
    with pytest.raises(PermanentLLMError) as exc:
        client.complete("theory_evolution", "system", "user")
    assert "thinking" in str(exc.value)
    assert client.usage.total_tokens == 15
