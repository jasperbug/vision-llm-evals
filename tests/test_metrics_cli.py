from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

from vision_llm_evals.cli import load_env, main
from vision_llm_evals.config import ModelConfig
from vision_llm_evals.metrics import (
    cluster_bootstrap,
    paired_difference,
    percentile,
    score,
    summarize,
    wilson,
)
from vision_llm_evals.policy import Policy
from vision_llm_evals.runner import read_journal
from vision_llm_evals.util import EvalError


def test_wilson() -> None:
    assert wilson(0, 0) is None
    low, high = wilson(5, 10) or (0, 0)
    assert low == pytest.approx(0.2366, abs=0.0001)
    assert high == pytest.approx(0.7634, abs=0.0001)
    assert (wilson(0, 10) or (1, 1))[0] == pytest.approx(0)
    assert (wilson(10, 10) or (0, 0))[1] == pytest.approx(1)
    with pytest.raises(EvalError):
        wilson(3, 2)


def test_bootstrap_is_reproducible_and_clustered() -> None:
    values = [1.0] * 10 + [0.0] * 10
    groups = ["a"] * 10 + ["b"] * 10
    first = cluster_bootstrap(values, groups, 500, 7)
    assert first == cluster_bootstrap(values, groups, 500, 7)
    # Resampling two whole clusters can only produce 0, 0.5, or 1.
    assert first is not None
    assert first[0] == 0.0
    assert first[1] == 1.0
    assert cluster_bootstrap([], []) is None
    assert cluster_bootstrap([1, 1], ["a", "a"]) is None
    with pytest.raises(EvalError):
        cluster_bootstrap([1], [])


def test_percentile() -> None:
    assert percentile([3, 1, 2], 0.5) == 2
    assert percentile([0, 10], 0.25) == 2.5
    with pytest.raises(EvalError):
        percentile([], 0.5)


def test_summary_metrics(policy: Policy) -> None:
    rows = [
        score(policy, "1", "a", "PE", "ok", {"label": "PP", "confidence": 0.9}),
        score(policy, "2", "a", "PVC", "ok", {"label": "PE", "confidence": 0.9}),
        score(policy, "3", "b", "PET", "ok", {"label": "PET", "confidence": 0.2}),
        score(policy, "4", "b", "PS", "error", None),
    ]
    result = summarize(rows, policy, 100)
    assert result["label_accuracy"] == 0.25
    assert result["policy_accuracy"] == 0.25
    assert result["critical_errors"] == 1
    assert result["critical_error_rate"] == 1
    assert result["review_rate"] == 0.5
    assert result["failures"] == 1
    assert result["selective_accuracy"] == 0.5
    assert result["confusion"]["PS"] == {"(failure)": 1}
    assert result["groups"] == 2


def test_empty_summary(policy: Policy) -> None:
    result = summarize([], policy)
    assert result["n"] == 0
    assert result["policy_accuracy"] is None


def test_paired_comparison(policy: Policy) -> None:
    rows = [
        score(policy, str(i), str(i), "PVC", "ok", {"label": "PVC", "confidence": 1})
        for i in range(3)
    ]
    same = paired_difference(rows, list(reversed(rows)), 50)
    assert same["difference"] == 0
    assert same["bootstrap95"] == [0, 0]
    with pytest.raises(EvalError, match="same samples"):
        paired_difference(rows, rows[:2])


def test_cli_demo_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "demo"
    assert main(["demo", "--out", str(out)]) == 0
    for name in ("journal.jsonl", "report.md", "report.json", "summary.csv", "predictions.csv"):
        assert (out / name).is_file()
    assert "Offline demo" in (out / "report.md").read_text()
    with (out / "summary.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 4
    with (out / "predictions.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 80
    assert main(["report", "--out", str(out), "--bootstrap-samples", "20"]) == 0
    assert json.loads((out / "report.json").read_text())["bootstrap_samples"] == 20
    capsys.readouterr()


def test_cli_validation_dry_run_and_resume(
    demo_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(demo_dir / "config.toml")
    out = tmp_path / "run"
    assert main(["validate", "--config", config]) == 0
    assert main(["run", "--config", config, "--out", str(out), "--split", "test", "--dry-run"]) == 0
    assert not out.exists()
    assert main(["run", "--config", config, "--out", str(out), "--max-requests", "2"]) == 3
    assert main(["run", "--config", config, "--out", str(out)]) == 0
    assert read_journal(out).stop_reason == "complete"
    capsys.readouterr()


def test_cli_missing_credentials(
    demo_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = demo_dir / "config.toml"
    content = path.read_text()
    content = content[: content.index("[[models]]")]
    content += """[[models]]
name = "cloud"
provider = "openai"
model = "test-vision-model"
input_usd_per_million = 1.0
output_usd_per_million = 2.0
max_input_tokens = 2000
"""
    path.write_text(content)
    out = tmp_path / "run"
    base = ["run", "--config", str(path), "--out", str(out)]
    assert main([*base, "--dry-run"]) == 0
    assert main(base) == 2
    assert main([*base, "--budget-usd", "1"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / ".env"
    path.write_text('# comment\nexport OPENAI_API_KEY="from-file"\nGEMINI_API_KEY=new\n')
    monkeypatch.setenv("GEMINI_API_KEY", "existing")
    monkeypatch.setenv("OPENAI_API_KEY", "temporary")
    monkeypatch.delenv("OPENAI_API_KEY")
    load_env(path)
    assert os.environ["OPENAI_API_KEY"] == "from-file"
    assert os.environ["GEMINI_API_KEY"] == "existing"
    monkeypatch.delenv("OPENAI_API_KEY")
    path.write_text("this is invalid\n")
    with pytest.raises(EvalError, match="line 1"):
        load_env(path)


def test_cli_report_missing(tmp_path: Path) -> None:
    assert main(["report", "--out", str(tmp_path / "missing")]) == 2
    assert not (tmp_path / "missing").exists()


def test_free_http_reservation() -> None:
    assert ModelConfig(name="h", provider="http").reservation() == 0
