from __future__ import annotations

import base64
import io
import json
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit

import requests
from PIL import Image

from .config import ModelConfig, Prompt
from .policy import Policy
from .util import EvalError


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
        charge_reserved: bool = True,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
        self.charge_reserved = charge_reserved


@dataclass(frozen=True)
class Response:
    text: str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    failure: str | None = None
    status: str = "ok"


@dataclass(frozen=True)
class Request:
    """Model input. Ground-truth labels and dataset identifiers are never included."""

    image: bytes


def env_required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise EvalError(f"Environment variable {name} is not set")
    return value


def token_count(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=UTC)
            seconds = (date - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def encoded(image: bytes) -> str:
    return base64.b64encode(image).decode("ascii")


class Provider(ABC):
    @abstractmethod
    def predict(self, request: Request, prompt: Prompt) -> Response:
        raise NotImplementedError

    def close(self) -> None:  # noqa: B027 - optional hook
        pass


class HTTPProvider(Provider):
    def __init__(
        self,
        config: ModelConfig,
        policy: Policy,
        timeout: float,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.policy = policy
        self.timeout = timeout
        self.session = session or requests.Session()
        defaults = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
        key_env = config.api_key_env or defaults.get(config.provider, "")
        self.key = env_required(key_env) if key_env else ""
        if config.provider == "openai":
            self.url = "https://api.openai.com/v1/responses"
        elif config.provider == "gemini":
            self.url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{config.model}:generateContent"
            )
        else:
            self.url = env_required(config.url_env)
            parts = urlsplit(self.url)
            local = parts.hostname in {"localhost", "127.0.0.1", "::1"}
            if (
                not parts.hostname
                or parts.username
                or parts.password
                or parts.fragment
                or not (parts.scheme == "https" or (parts.scheme == "http" and local))
            ):
                raise EvalError("HTTP model URL must use HTTPS (HTTP is allowed for localhost)")

    def payload(self, request: Request, prompt: Prompt) -> tuple[dict[str, str], dict[str, Any]]:
        c = self.config
        b64 = encoded(request.image)
        schema = self.policy.schema()
        headers = {"Content-Type": "application/json"}
        if c.provider == "openai":
            headers["Authorization"] = f"Bearer {self.key}"
            body: dict[str, Any] = {
                "model": c.model,
                "store": False,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt.text},
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{b64}",
                            },
                        ],
                    }
                ],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "image_classification",
                        "schema": schema,
                        "strict": True,
                    }
                },
                "max_output_tokens": c.max_output_tokens,
            }
            if c.reasoning_effort:
                body["reasoning"] = {"effort": c.reasoning_effort}
            return headers, body
        if c.provider == "gemini":
            headers["x-goog-api-key"] = self.key
            generation: dict[str, Any] = {
                "maxOutputTokens": c.max_output_tokens,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            }
            if c.thinking_level:
                generation["thinkingConfig"] = {"thinkingLevel": c.thinking_level}
            return headers, {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": prompt.text},
                            {"inlineData": {"mimeType": "image/png", "data": b64}},
                        ],
                    }
                ],
                "generationConfig": generation,
            }
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        return headers, {
            "model": c.model,
            "prompt": prompt.text,
            "image_url": f"data:image/png;base64,{b64}",
            "schema": schema,
        }

    def predict(self, request: Request, prompt: Prompt) -> Response:
        headers, body = self.payload(request, prompt)
        try:
            response = self.session.post(
                self.url,
                headers=headers,
                json=body,
                timeout=self.timeout,
                allow_redirects=False,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            raise ProviderError(type(exc).__name__, retryable=True) from None
        except requests.RequestException as exc:
            raise ProviderError(type(exc).__name__) from None
        status = response.status_code
        if not 200 <= status < 300:
            # Rejected client requests are treated as unbilled. Server errors may have
            # occurred after inference, so retain the reserved amount.
            raise ProviderError(
                f"HTTP {status}",
                retryable=status in {408, 429} or 500 <= status <= 599,
                retry_after=retry_after(response.headers.get("Retry-After")),
                charge_reserved=not (300 <= status < 500 and status != 408),
            )
        try:
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Expected an object")
            if self.config.provider == "openai":
                return parse_openai(data)
            if self.config.provider == "gemini":
                return parse_gemini(data)
            return Response(text=json.dumps(data))
        except (ValueError, TypeError, AttributeError, KeyError):
            return Response(text=None, failure="Malformed provider response", status="invalid")

    def close(self) -> None:
        self.session.close()


def parse_openai(data: dict[str, Any]) -> Response:
    chunks: list[str] = []
    refused = False
    for item in data.get("output") or []:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    chunks.append(part.get("text") or "")
                elif part.get("type") == "refusal":
                    refused = True
    usage = data.get("usage") or {}
    inputs = token_count(usage.get("input_tokens"))
    outputs = token_count(usage.get("output_tokens"))
    if refused:
        return Response(None, inputs, outputs, "Model refused the request", "refused")
    if data.get("status") != "completed":
        return Response(None, inputs, outputs, "Response was not completed", "invalid")
    return Response("".join(chunks), inputs, outputs)


def parse_gemini(data: dict[str, Any]) -> Response:
    usage = data.get("usageMetadata") or {}
    inputs = token_count(usage.get("promptTokenCount"))
    candidates = data.get("candidates") or []
    generated = token_count(usage.get("candidatesTokenCount", 0))
    thinking = token_count(usage.get("thoughtsTokenCount", 0))
    tool = token_count(usage.get("toolUsePromptTokenCount", 0))
    outputs = generated + thinking if generated is not None and thinking is not None else None
    if inputs is not None:
        inputs = inputs + tool if tool is not None else None
    if not candidates:
        if (data.get("promptFeedback") or {}).get("blockReason"):
            return Response(None, inputs, outputs, "Provider blocked the request", "refused")
        return Response(None, inputs, outputs, "No response candidates", "invalid")
    candidate = candidates[0]
    reason = candidate.get("finishReason")
    if reason != "STOP":
        blocked = reason in {
            "SAFETY",
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "IMAGE_SAFETY",
        }
        return Response(
            None,
            inputs,
            outputs,
            "Provider blocked the response" if blocked else "Response was not completed",
            "refused" if blocked else "invalid",
        )
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    return Response(text, inputs, outputs)


class OnnxProvider(Provider):
    def __init__(self, config: ModelConfig, policy: Policy, session: Any = None) -> None:
        self.config = config
        self.policy = policy
        try:
            import numpy as np
        except ImportError as exc:
            raise EvalError("Install vision-llm-evals[onnx] to use ONNX models") from exc
        self.np = np
        if session is None:
            try:
                import onnxruntime
            except ImportError as exc:
                raise EvalError("Install vision-llm-evals[onnx] to use ONNX models") from exc
            from pathlib import Path

            from .util import digest

            content = Path(config.model_path).read_bytes()
            if digest(content) != config.model_sha256:
                raise EvalError("ONNX model changed after the configuration was loaded")
            session = onnxruntime.InferenceSession(content, providers=["CPUExecutionProvider"])
        self.session = session
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, request: Request, prompt: Prompt) -> Response:
        np = self.np
        c = self.config
        with Image.open(io.BytesIO(request.image)) as image:
            resized = image.convert("RGB").resize((c.image_size, c.image_size))
            array = np.asarray(resized, dtype=np.float32) / 255.0
        array = (array - np.array(c.mean, dtype=np.float32)) / np.array(c.std, dtype=np.float32)
        if c.layout == "NCHW":
            array = array.transpose(2, 0, 1)
        output = np.asarray(
            self.session.run(None, {self.input_name: array[None, ...].astype(np.float32)})[0],
            dtype=np.float64,
        )
        labels = list(self.policy.labels)
        if output.shape == (1, len(labels)):
            output = output[0]
        if output.shape != (len(labels),) or not np.all(np.isfinite(output)):
            return Response(None, failure="Unexpected ONNX output", status="invalid")
        if c.output_type == "logits":
            weights = np.exp(output - np.max(output))
            probabilities = weights / weights.sum()
        else:
            if np.any(output < 0) or not np.isclose(output.sum(), 1.0, atol=1e-3):
                return Response(None, failure="Invalid ONNX probabilities", status="invalid")
            probabilities = output
        index = int(np.argmax(probabilities))
        return Response(
            json.dumps(
                {
                    "label": labels[index],
                    "confidence": min(1.0, float(probabilities[index])),
                }
            )
        )


# Synthetic demo images use these background colors. The mock reads pixels only.
MOCK_COLORS: dict[str, tuple[int, int, int]] = {
    "PE": (70, 130, 220),
    "PP": (70, 180, 100),
    "PS": (230, 190, 60),
    "PVC": (210, 80, 80),
    "PET": (160, 100, 210),
}


class MockProvider(Provider):
    """Deterministic offline classifier for the bundled synthetic demo."""

    def __init__(self, config: ModelConfig, policy: Policy) -> None:
        self.config = config
        self.policy = policy
        if not set(MOCK_COLORS) <= set(policy.labels):
            raise EvalError("The mock provider requires the bundled plastic-sorting labels")

    def predict(self, request: Request, prompt: Prompt) -> Response:
        from .util import digest

        with Image.open(io.BytesIO(request.image)) as image:
            color = image.convert("RGB").getpixel((0, 0))
        labels = list(MOCK_COLORS)
        if color not in MOCK_COLORS.values():
            label = "UNKNOWN" if "UNKNOWN" in self.policy.labels else labels[0]
            return Response(json.dumps({"label": label, "confidence": 0.0}), 0, 0)
        label = next(name for name, value in MOCK_COLORS.items() if value == color)
        seed = digest(
            request.image + (self.config.name + "\0" + prompt.version + "\0" + prompt.text).encode()
        )
        roll = int(seed[:8], 16) / 2**32
        rate = self.config.error_rates.get(prompt.version, 0.0)
        confidence = 0.95
        if roll < rate:
            label = labels[(labels.index(label) + 1) % len(labels)]
            confidence = 0.8
        elif roll < rate + 0.1:
            confidence = 0.4
        return Response(json.dumps({"label": label, "confidence": confidence}), 0, 0)


def make_provider(config: ModelConfig, policy: Policy, timeout: float) -> Provider:
    if config.provider in {"openai", "gemini", "http"}:
        return HTTPProvider(config, policy, timeout)
    if config.provider == "onnx":
        return OnnxProvider(config, policy)
    if config.provider == "mock":
        return MockProvider(config, policy)
    raise EvalError(f"Unknown provider: {config.provider}")
