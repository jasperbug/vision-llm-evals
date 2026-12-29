from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .dataset import Dataset, load_dataset
from .policy import Policy, load_policy, safe_name
from .util import EvalError, digest, integer, number, object_digest, require_keys

PROVIDERS = {"openai", "gemini", "http", "onnx", "mock"}


@dataclass(frozen=True)
class ModelConfig:
    name: str
    provider: str
    model: str = ""
    input_usd_per_million: float = 0.0
    output_usd_per_million: float = 0.0
    max_input_tokens: int = 16000
    max_output_tokens: int = 1024
    cost_per_request_usd: float = 0.0
    url_env: str = "VISION_HTTP_URL"
    api_key_env: str = ""
    reasoning_effort: str | None = None
    thinking_level: str | None = None
    model_path: str = ""
    model_sha256: str = ""
    image_size: int = 224
    layout: str = "NCHW"
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)
    output_type: str = "logits"
    error_rates: dict[str, float] = field(default_factory=dict)

    @property
    def paid(self) -> bool:
        return self.provider in {"openai", "gemini"} or (
            self.provider == "http" and self.cost_per_request_usd > 0
        )

    def reservation(self) -> float:
        if self.provider in {"openai", "gemini"}:
            return self.token_cost(self.max_input_tokens, self.max_output_tokens)
        if self.provider == "http":
            return self.cost_per_request_usd
        return 0.0

    def token_cost(self, inputs: int, outputs: int) -> float:
        return (
            inputs * self.input_usd_per_million + outputs * self.output_usd_per_million
        ) / 1_000_000


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str

    @property
    def sha256(self) -> str:
        return digest(self.text.encode("utf-8"))


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int = 3
    timeout_s: float = 60.0
    backoff_s: float = 1.0
    max_delay_s: float = 30.0


@dataclass
class Config:
    dataset: Dataset
    policy: Policy
    prompts: list[Prompt]
    models: list[ModelConfig]
    retry: RetryConfig = field(default_factory=RetryConfig)
    split: str = "dev"
    bootstrap_samples: int = 1000
    seed: int = 42
    limit: int | None = None
    max_consecutive_errors: int = 5

    def identity(self) -> dict[str, Any]:
        models = []
        for model in self.models:
            data = asdict(model)
            data["mean"] = list(model.mean)
            data["std"] = list(model.std)
            # Local filesystem locations do not affect inference; the file hash does.
            data.pop("model_path")
            models.append(data)
        value = {
            "dataset": self.dataset.fingerprint,
            "policy": self.policy.to_dict(),
            "prompts": [
                {"version": p.version, "sha256": p.sha256, "text": p.text} for p in self.prompts
            ],
            "models": models,
            "retry": asdict(self.retry),
            "split": self.split,
            "sample_ids": [s.id for s in self.dataset.select(self.split, self.limit)],
        }
        return value

    def fingerprint(self) -> str:
        return object_digest(self.identity())

    def variants(self) -> list[tuple[ModelConfig, Prompt]]:
        variants: list[tuple[ModelConfig, Prompt]] = []
        for model in self.models:
            if model.provider == "onnx":
                variants.append((model, Prompt("", "")))
            else:
                variants.extend((model, prompt) for prompt in self.prompts)
        return variants


SPECIFIC_FIELDS: dict[str, set[str]] = {
    "openai": {
        "model",
        "input_usd_per_million",
        "output_usd_per_million",
        "max_input_tokens",
        "max_output_tokens",
        "api_key_env",
        "reasoning_effort",
    },
    "gemini": {
        "model",
        "input_usd_per_million",
        "output_usd_per_million",
        "max_input_tokens",
        "max_output_tokens",
        "api_key_env",
        "thinking_level",
    },
    "http": {"model", "cost_per_request_usd", "url_env", "api_key_env"},
    "onnx": {"model_path", "image_size", "layout", "mean", "std", "output_type"},
    "mock": {"error_rates"},
}


def parse_model(data: dict[str, Any], directory: Path) -> ModelConfig:
    if not isinstance(data, dict):
        raise EvalError("Each model must be a table")
    provider = data.get("provider")
    if provider not in PROVIDERS:
        raise EvalError(f"Unknown provider: {provider}")
    require_keys(data, {"name", "provider"} | SPECIFIC_FIELDS[provider], "model")
    values = dict(data)
    values["name"] = safe_name(values.get("name"), "model name")
    required: list[str] = []
    if provider in {"openai", "gemini"}:
        required = [
            "model",
            "input_usd_per_million",
            "output_usd_per_million",
            "max_input_tokens",
        ]
    elif provider == "http":
        required = ["cost_per_request_usd"]
    elif provider == "onnx":
        required = ["model_path"]
    missing = [key for key in required if key not in values]
    if missing:
        raise EvalError(f"Model {values['name']} requires: {', '.join(missing)}")
    for key in (
        "input_usd_per_million",
        "output_usd_per_million",
        "cost_per_request_usd",
    ):
        if key in values:
            values[key] = number(values[key], key)
    for key in ("max_input_tokens", "max_output_tokens", "image_size"):
        if key in values:
            values[key] = integer(values[key], key, 1)
    for key in (
        "model",
        "url_env",
        "api_key_env",
        "reasoning_effort",
        "thinking_level",
    ):
        if key in values and (not isinstance(values[key], str) or not values[key]):
            raise EvalError(f"{key} must be a non-empty string")
    if provider == "gemini":
        safe_name(values["model"], "Gemini model")
    if provider == "onnx":
        if not isinstance(values["model_path"], str) or not values["model_path"]:
            raise EvalError("model_path must be a file path")
        path = (directory / values["model_path"]).resolve()
        values["model_path"] = str(path)
        values["model_sha256"] = digest(path.read_bytes())
        for key in ("mean", "std"):
            if key in values:
                vector = values[key]
                if not isinstance(vector, list) or len(vector) != 3:
                    raise EvalError(f"{key} must contain three numbers")
                values[key] = tuple(
                    number(v, key, -1000 if key == "mean" else 0.0000001) for v in vector
                )
        if values.get("layout", "NCHW") not in {"NCHW", "NHWC"}:
            raise EvalError("layout must be NCHW or NHWC")
        if values.get("output_type", "logits") not in {"logits", "probabilities"}:
            raise EvalError("output_type must be logits or probabilities")
    if provider == "mock":
        rates = values.get("error_rates", {})
        if not isinstance(rates, dict):
            raise EvalError("error_rates must be a table")
        values["error_rates"] = {k: number(v, "error rate", 0, 1) for k, v in rates.items()}
    return ModelConfig(**values)


def load_config(path: Path) -> Config:
    path = path.resolve()
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    require_keys(data, {"run", "retry", "prompts", "models"}, "config")
    run = data.get("run", {})
    if not isinstance(run, dict):
        raise EvalError("run must be a table")
    require_keys(
        run,
        {
            "dataset",
            "policy",
            "split",
            "bootstrap_samples",
            "seed",
            "limit",
            "max_consecutive_errors",
        },
        "run",
    )
    for key in ("dataset", "policy"):
        if not isinstance(run.get(key), str):
            raise EvalError(f"run.{key} is required")
    directory = path.parent
    policy = load_policy(directory / run["policy"])
    dataset = load_dataset(directory / run["dataset"], policy)
    prompts: list[Prompt] = []
    for entry in data.get("prompts", []):
        require_keys(entry, {"version", "file"}, "prompt")
        if "version" not in entry or "file" not in entry:
            raise EvalError("Prompt requires version and file")
        text = (directory / entry["file"]).read_text(encoding="utf-8").strip()
        if not text:
            raise EvalError("Prompt file is empty")
        prompts.append(Prompt(safe_name(entry["version"], "prompt version"), text))
    models = [parse_model(entry, directory) for entry in data.get("models", [])]
    if not models:
        raise EvalError("Configure at least one model")
    if not prompts and any(m.provider != "onnx" for m in models):
        raise EvalError("Configure at least one prompt")
    if len({p.version for p in prompts}) != len(prompts):
        raise EvalError("Prompt versions must be unique")
    if len({m.name for m in models}) != len(models):
        raise EvalError("Model names must be unique")
    for model in models:
        unknown = set(model.error_rates) - {p.version for p in prompts}
        if unknown:
            raise EvalError(f"Mock model {model.name} refers to unknown prompt versions")
    retry_data = data.get("retry", {})
    require_keys(retry_data, {"max_attempts", "timeout_s", "backoff_s", "max_delay_s"}, "retry")
    retry = RetryConfig(
        max_attempts=integer(retry_data.get("max_attempts", 3), "max_attempts", 1),
        timeout_s=number(retry_data.get("timeout_s", 60), "timeout_s", 0.001),
        backoff_s=number(retry_data.get("backoff_s", 1), "backoff_s"),
        max_delay_s=number(retry_data.get("max_delay_s", 30), "max_delay_s"),
    )
    config = Config(
        dataset=dataset,
        policy=policy,
        prompts=prompts,
        models=models,
        retry=retry,
        split=run.get("split", "dev"),
        bootstrap_samples=integer(run.get("bootstrap_samples", 1000), "bootstrap_samples", 1),
        seed=integer(run.get("seed", 42), "seed"),
        limit=integer(run["limit"], "limit", 1) if "limit" in run else None,
        max_consecutive_errors=integer(
            run.get("max_consecutive_errors", 5), "max_consecutive_errors", 1
        ),
    )
    dataset.select(config.split, config.limit)
    return config
