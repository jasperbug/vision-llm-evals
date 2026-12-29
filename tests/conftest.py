from __future__ import annotations

import json
import shutil
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from vision_llm_evals.config import Config, ModelConfig, load_config
from vision_llm_evals.demo import bundled_demo
from vision_llm_evals.policy import Policy


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "VISION_HTTP_URL", "VISION_HTTP_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture
def demo_dir(tmp_path: Path) -> Path:
    destination = tmp_path / "fixture"
    shutil.copytree(bundled_demo(), destination)
    return destination


@pytest.fixture
def config(demo_dir: Path) -> Config:
    result = load_config(demo_dir / "config.toml")
    result.bootstrap_samples = 100
    result.models = result.models[:1]
    result.prompts = result.prompts[:1]
    result.limit = 3
    return result


@pytest.fixture
def policy() -> Policy:
    return Policy(
        labels={
            "PE": "pyrolysis",
            "PP": "pyrolysis",
            "PS": "pyrolysis",
            "PVC": "reject",
            "PET": "bottle_recycling",
            "UNKNOWN": "review",
        },
        critical=(("PVC", "pyrolysis"),),
    )


@pytest.fixture
def edit_manifest(demo_dir: Path) -> Callable[[Callable[[dict[str, Any]], None]], Path]:
    def edit(change: Callable[[dict[str, Any]], None]) -> Path:
        path = demo_dir / "manifest.json"
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))
        return path

    return edit


@pytest.fixture
def paid_model() -> ModelConfig:
    return ModelConfig(
        name="cloud",
        provider="openai",
        model="test-vision-model",
        input_usd_per_million=10.0,
        output_usd_per_million=20.0,
        max_input_tokens=1000,
        max_output_tokens=500,
    )
