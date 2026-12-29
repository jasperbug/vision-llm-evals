from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import requests

from vision_llm_evals.config import ModelConfig, Prompt, load_config, parse_model
from vision_llm_evals.policy import Policy, Prediction
from vision_llm_evals.providers import (
    HTTPProvider,
    MockProvider,
    OnnxProvider,
    ProviderError,
    Request,
    parse_gemini,
    parse_openai,
    retry_after,
)
from vision_llm_evals.util import EvalError

PROMPT = Prompt("v1", "Classify the image.")
ANSWER = '{"label":"PET","confidence":0.9}'


class FakeResponse:
    def __init__(
        self, status: int = 200, data: Any = None, headers: dict[str, str] | None = None
    ) -> None:
        self.status_code = status
        self.data = data
        self.headers = headers or {}

    def json(self) -> Any:
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


class FakeSession:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> Any:
        self.calls.append({"url": url, **kwargs})
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def close(self) -> None:
        pass


def openai_body(text: str = ANSWER) -> dict[str, Any]:
    return {
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": text}]},
        ],
        "usage": {"input_tokens": 100, "output_tokens": 30},
    }


def call(
    config: ModelConfig,
    policy: Policy,
    monkeypatch: pytest.MonkeyPatch,
    response: Any,
    request: Request | None = None,
) -> tuple[Any, FakeSession]:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    session = FakeSession(response)
    provider = HTTPProvider(config, policy, 12.0, session=session)  # type: ignore[arg-type]
    return provider.predict(request or Request(b"image"), PROMPT), session


def test_openai_responses_structured_output(
    paid_model: ModelConfig, policy: Policy, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = replace(paid_model, reasoning_effort="low")
    response, session = call(model, policy, monkeypatch, FakeResponse(data=openai_body()))
    sent = session.calls[0]
    assert sent["url"] == "https://api.openai.com/v1/responses"
    assert sent["headers"]["Authorization"] == "Bearer test-openai"
    assert sent["timeout"] == 12.0
    assert sent["allow_redirects"] is False
    body = sent["json"]
    assert body["store"] is False
    assert body["max_output_tokens"] == 500
    assert body["reasoning"] == {"effort": "low"}
    fmt = body["text"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["strict"] is True
    assert fmt["schema"] == policy.schema()
    content = body["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": PROMPT.text}
    assert content[1]["image_url"].startswith("data:image/png;base64,")
    assert policy.parse(response.text) == Prediction("PET", 0.9)
    assert (response.input_tokens, response.output_tokens) == (100, 30)


def test_gemini_schema_and_thinking_tokens(policy: Policy, monkeypatch: pytest.MonkeyPatch) -> None:
    model = ModelConfig(name="g", provider="gemini", model="gemini-test", thinking_level="low")
    data = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"parts": [{"text": "internal", "thought": True}, {"text": ANSWER}]},
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 80,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 20,
        },
    }
    response, session = call(model, policy, monkeypatch, FakeResponse(data=data))
    sent = session.calls[0]
    assert sent["url"].endswith("/models/gemini-test:generateContent")
    assert "test-gemini" not in sent["url"]
    assert sent["headers"]["x-goog-api-key"] == "test-gemini"
    generation = sent["json"]["generationConfig"]
    assert generation["responseMimeType"] == "application/json"
    assert generation["responseJsonSchema"] == policy.schema()
    assert generation["thinkingConfig"] == {"thinkingLevel": "low"}
    assert response.text == ANSWER
    assert response.output_tokens == 30


def test_refusals_incomplete_and_missing_usage() -> None:
    refused = openai_body()
    refused["output"] = [
        {"type": "message", "content": [{"type": "refusal", "refusal": "cannot help"}]}
    ]
    assert parse_openai(refused).status == "refused"
    incomplete = openai_body()
    incomplete["status"] = "incomplete"
    assert parse_openai(incomplete).status == "invalid"
    del incomplete["usage"]
    assert parse_openai(incomplete).input_tokens is None
    assert parse_gemini({"promptFeedback": {"blockReason": "SAFETY"}}).status == "refused"
    assert parse_gemini({"candidates": [{"finishReason": "MAX_TOKENS"}]}).status == "invalid"
    assert parse_gemini({}).status == "invalid"


@pytest.mark.parametrize(
    ("status", "retryable", "charged"),
    [
        (400, False, False),
        (401, False, False),
        (403, False, False),
        (404, False, False),
        (408, True, True),
        (429, True, False),
        (500, True, True),
        (503, True, True),
        (302, False, False),
    ],
)
def test_http_errors(
    paid_model: ModelConfig,
    policy: Policy,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    retryable: bool,
    charged: bool,
) -> None:
    with pytest.raises(ProviderError) as caught:
        call(
            paid_model,
            policy,
            monkeypatch,
            FakeResponse(status, {"detail": "do not log this"}, {"Retry-After": "3"}),
        )
    assert caught.value.retryable is retryable
    assert caught.value.charge_reserved is charged
    assert caught.value.retry_after == 3
    assert str(caught.value) == f"HTTP {status}"


@pytest.mark.parametrize("error", [requests.Timeout("secret url"), requests.ConnectionError()])
def test_transport_errors(
    paid_model: ModelConfig, policy: Policy, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    with pytest.raises(ProviderError) as caught:
        call(paid_model, policy, monkeypatch, error)
    assert caught.value.retryable
    assert caught.value.charge_reserved
    assert "secret url" not in str(caught.value)


@pytest.mark.parametrize("data", [ValueError("bad"), [], {"output": [None]}])
def test_malformed_success_response(
    paid_model: ModelConfig, policy: Policy, monkeypatch: pytest.MonkeyPatch, data: Any
) -> None:
    response, _ = call(paid_model, policy, monkeypatch, FakeResponse(data=data))
    assert response.status == "invalid"


def test_generic_http(policy: Policy, monkeypatch: pytest.MonkeyPatch) -> None:
    model = parse_model(
        {
            "name": "local",
            "provider": "http",
            "cost_per_request_usd": 0.01,
            "api_key_env": "VISION_HTTP_API_KEY",
        },
        Path("."),
    )
    monkeypatch.setenv("VISION_HTTP_URL", "http://localhost:8000/classify")
    monkeypatch.setenv("VISION_HTTP_API_KEY", "test-local")
    response, session = call(model, policy, monkeypatch, FakeResponse(data=json.loads(ANSWER)))
    assert policy.parse(response.text).label == "PET"
    assert session.calls[0]["json"]["schema"] == policy.schema()
    assert session.calls[0]["headers"]["Authorization"] == "Bearer test-local"
    assert model.reservation() == 0.01


def test_insecure_http_rejected(policy: Policy, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISION_HTTP_URL", "http://example.com/classify")
    with pytest.raises(EvalError, match="HTTPS"):
        HTTPProvider(ModelConfig(name="h", provider="http"), policy, 1)


def test_missing_key(paid_model: ModelConfig, policy: Policy) -> None:
    with pytest.raises(EvalError, match="OPENAI_API_KEY"):
        HTTPProvider(paid_model, policy, 1)


def test_retry_after_formats() -> None:
    assert retry_after(None) is None
    assert retry_after("2.5") == 2.5
    assert retry_after("-1") == 0
    assert retry_after("invalid") is None
    assert retry_after("nan") is None
    assert retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0


def test_mock_is_deterministic(demo_dir: Path) -> None:
    config = load_config(demo_dir / "config.toml")
    model = config.models[0]
    provider = MockProvider(model, config.policy)
    sample = config.dataset.samples[0]
    request = Request(config.dataset.read_image(sample))
    assert provider.predict(request, PROMPT) == provider.predict(request, PROMPT)
    perfect = MockProvider(replace(model, error_rates={}), config.policy)
    assert config.policy.parse(perfect.predict(request, PROMPT).text).label == sample.label


@pytest.mark.parametrize("output_type", ["logits", "probabilities"])
def test_real_onnx_inference(demo_dir: Path, output_type: str) -> None:
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    config = load_config(demo_dir / "config.toml")
    labels = list(config.policy.labels)
    value = 8.0 if output_type == "logits" else 1.0
    # Map the mean of each input to a fixed class distribution.
    inp = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 8, 8])
    out = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, len(labels)])
    constant = helper.make_tensor(
        "constant",
        TensorProto.FLOAT,
        [1, len(labels)],
        [value if label == "PVC" else 0.0 for label in labels],
    )
    graph = helper.make_graph(
        [
            helper.make_node("ReduceSum", ["image"], ["summed"], keepdims=1),
            helper.make_node("Sub", ["summed", "summed"], ["zero"]),
            helper.make_node("Flatten", ["zero"], ["flat"], axis=1),
            helper.make_node("Add", ["flat", "constant"], ["scores"]),
        ],
        "classifier",
        [inp],
        [out],
        [constant],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    path = demo_dir / "classifier.onnx"
    onnx.save(model, path)
    onnx_config = parse_model(
        {
            "name": "onnx",
            "provider": "onnx",
            "model_path": path.name,
            "image_size": 8,
            "output_type": output_type,
        },
        demo_dir,
    )
    provider = OnnxProvider(onnx_config, config.policy)
    sample = config.dataset.samples[0]
    response = provider.predict(Request(config.dataset.read_image(sample)), PROMPT)
    prediction = config.policy.parse(response.text)
    assert prediction.label == "PVC"
    assert np.isclose(prediction.confidence, 1.0, atol=0.01)
    config.models = [onnx_config]
    assert len(config.variants()) == 1
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(EvalError, match="changed"):
        OnnxProvider(onnx_config, config.policy)
