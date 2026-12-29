from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from vision_llm_evals.config import Config, ModelConfig, Prompt
from vision_llm_evals.providers import Provider, ProviderError, Request, Response
from vision_llm_evals.report import build_report
from vision_llm_evals.runner import Runner, read_journal, run_lock
from vision_llm_evals.util import EvalError


class Scripted(Provider):
    def __init__(self, outcomes: list[Any] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.calls: list[tuple[Request, str]] = []
        self.closed = False

    def predict(self, request: Request, prompt: Prompt) -> Response:
        self.calls.append((request, prompt.version))
        outcome = (
            self.outcomes.pop(0)
            if self.outcomes
            else Response('{"label":"PE","confidence":0.9}', 100, 30)
        )
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, Response)
        return outcome

    def close(self) -> None:
        self.closed = True


def run(
    config: Config,
    directory: Path,
    provider: Scripted,
    budget: float | None = 1.0,
    **kwargs: Any,
) -> Any:
    return Runner(
        config,
        directory,
        budget_usd=budget,
        factory=lambda _: provider,
        sleep=lambda _: None,
        **kwargs,
    ).run()


@pytest.fixture
def paid(config: Config, paid_model: ModelConfig) -> Config:
    config.models = [paid_model]
    return config


def test_cost_and_resume_without_repeating_calls(paid: Config, tmp_path: Path) -> None:
    provider = Scripted()
    out = tmp_path / "run"
    state = run(paid, out, provider)
    assert state.stop_reason == "complete"
    assert len(provider.calls) == 3
    assert state.spent == pytest.approx(3 * 0.0016)
    assert provider.closed
    again = Scripted()
    resumed = run(paid, out, again)
    assert again.calls == []
    assert resumed.spent == pytest.approx(state.spent)
    journal = (out / "journal.jsonl").read_text()
    assert "data:image" not in journal


def test_retries_backoff_and_shared_cost(paid: Config, tmp_path: Path) -> None:
    paid.limit = 1
    provider = Scripted(
        [
            ProviderError("HTTP 429", retryable=True, retry_after=4, charge_reserved=False),
            ProviderError("Timeout", retryable=True),
        ]
    )
    paid.retry = replace(paid.retry, backoff_s=1.0, max_delay_s=30.0)
    delays: list[float] = []
    state = Runner(
        paid, tmp_path / "run", 1.0, factory=lambda _: provider, sleep=delays.append
    ).run()
    assert state.stop_reason == "complete"
    assert len(state.attempts) == 3
    assert state.spent == pytest.approx(0.02 + 0.0016)
    assert delays[0] == 4
    assert 1 <= delays[1] <= 2
    report = build_report(tmp_path / "run")
    assert report["variants"][0]["estimated_cost_usd"] == pytest.approx(0.02)
    assert report["variants"][0]["attempt_errors"] == 2


def test_budget_prevents_call_before_sending(paid: Config, tmp_path: Path) -> None:
    provider = Scripted()
    state = run(paid, tmp_path / "run", provider, budget=0.019)
    assert provider.calls == []
    assert state.stop_reason == "budget"
    assert state.spent == 0


def test_budget_persists_across_resumes(paid: Config, tmp_path: Path) -> None:
    paid.prompts.append(Prompt("v2", "Another prompt."))
    out = tmp_path / "run"
    provider = Scripted()
    first = run(paid, out, provider, budget=0.021)
    # One actual call costs 0.0016; a second reservation of 0.02 would exceed 0.021.
    assert first.stop_reason == "budget"
    assert len(provider.calls) == 1
    second = run(paid, out, provider, budget=0.021)
    assert second.stop_reason == "budget"
    assert len(provider.calls) == 1
    final = run(paid, out, provider, budget=1.0)
    assert final.stop_reason == "complete"
    assert len(provider.calls) == 6


def test_retry_also_respects_budget(paid: Config, tmp_path: Path) -> None:
    provider = Scripted([ProviderError("Timeout", retryable=True)])
    state = run(paid, tmp_path / "run", provider, budget=0.03)
    assert state.stop_reason == "budget"
    assert len(provider.calls) == 1
    assert state.results == {}


def test_request_limit_counts_retries(paid: Config, tmp_path: Path) -> None:
    provider = Scripted([ProviderError("HTTP 429", retryable=True, charge_reserved=False)])
    state = run(paid, tmp_path / "run", provider, max_requests=2)
    assert state.stop_reason == "request_limit"
    assert len(state.attempts) == 2
    assert len(state.results) == 1


def test_missing_usage_keeps_reservation(paid: Config, tmp_path: Path) -> None:
    paid.limit = 1
    provider = Scripted([Response('{"label":"PE","confidence":0.9}')])
    state = run(paid, tmp_path / "run", provider)
    assert state.spent == pytest.approx(0.02)
    assert state.attempts[1]["estimated"] is True


def test_actual_overrun_stops_run(paid: Config, tmp_path: Path) -> None:
    provider = Scripted([Response('{"label":"PE","confidence":0.9}', 100000, 30)])
    state = run(paid, tmp_path / "run", provider, budget=0.03)
    assert state.stop_reason == "budget_exceeded"
    assert len(provider.calls) == 1
    assert state.spent > 0.03


def test_interrupted_request_retains_reservation(paid: Config, tmp_path: Path) -> None:
    out = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        run(paid, out, Scripted([KeyboardInterrupt()]))
    state = read_journal(out)
    assert state.stop_reason == "interrupted"
    assert state.spent == pytest.approx(0.02)
    assert not state.attempts[1]["settled"]
    resumed = run(paid, out, Scripted())
    assert resumed.stop_reason == "complete"
    assert resumed.spent == pytest.approx(0.02 + 3 * 0.0016)


@pytest.mark.parametrize(
    "response",
    [
        Response("invalid json", 100, 30),
        Response(None, 100, 30, "Model refused the request", "refused"),
    ],
)
def test_model_failures_are_saved_and_not_resampled(
    paid: Config, tmp_path: Path, response: Response
) -> None:
    paid.limit = 1
    provider = Scripted([response])
    out = tmp_path / "run"
    state = run(paid, out, provider)
    assert next(iter(state.results.values()))["status"] in {"invalid", "refused"}
    run(paid, out, provider)
    assert len(provider.calls) == 1
    report = build_report(out)
    assert report["variants"][0]["failures"] == 1
    assert report["variants"][0]["policy_accuracy"] == 0


def test_provider_errors_retry_only_on_resume(paid: Config, tmp_path: Path) -> None:
    provider = Scripted(
        [
            Response('{"label":"PE","confidence":0.9}', 1, 1),
            ProviderError("HTTP 400", charge_reserved=False),
        ]
    )
    out = tmp_path / "run"
    state = run(paid, out, provider)
    assert state.stop_reason == "provider_errors"
    assert len(provider.calls) == 3
    resumed_provider = Scripted()
    resumed = run(paid, out, resumed_provider)
    assert resumed.stop_reason == "complete"
    assert len(resumed_provider.calls) == 1


def test_consecutive_errors_stop(paid: Config, tmp_path: Path) -> None:
    paid.max_consecutive_errors = 2
    provider = Scripted([ProviderError("HTTP 401", charge_reserved=False) for _ in range(3)])
    state = run(paid, tmp_path / "run", provider)
    assert state.stop_reason == "consecutive_errors"
    assert len(provider.calls) == 2


def test_long_retry_after_defers_to_resume(paid: Config, tmp_path: Path) -> None:
    paid.limit = 1
    provider = Scripted(
        [ProviderError("HTTP 429", retryable=True, retry_after=120, charge_reserved=False)]
    )
    state = run(paid, tmp_path / "run", provider)
    assert len(provider.calls) == 1
    assert state.stop_reason == "provider_errors"


@pytest.mark.parametrize("change", ["prompt", "split", "model", "policy", "limit", "dataset"])
def test_resume_rejects_changed_configuration(paid: Config, tmp_path: Path, change: str) -> None:
    out = tmp_path / "run"
    run(paid, out, Scripted())
    if change == "prompt":
        paid.prompts = [Prompt("v1", "Changed content under the same version.")]
    elif change == "split":
        paid.split = "test"
    elif change == "model":
        paid.models = [replace(paid.models[0], model="different-model")]
    elif change == "policy":
        paid.policy = replace(paid.policy, min_confidence=0.2)
    elif change == "limit":
        paid.limit = 2
    elif change == "dataset":
        paid.dataset = replace(paid.dataset, fingerprint="0" * 64)
    provider = Scripted()
    with pytest.raises(EvalError, match="Cannot resume"):
        run(paid, out, provider)
    assert provider.calls == []


def test_truncated_journal_is_recovered(paid: Config, tmp_path: Path) -> None:
    out = tmp_path / "run"
    run(paid, out, Scripted())
    journal = out / "journal.jsonl"
    with journal.open("ab") as handle:
        handle.write(b'{"type":')
    assert read_journal(out).stop_reason == "complete"
    provider = Scripted()
    run(paid, out, provider)
    assert provider.calls == []
    for line in journal.read_text().splitlines():
        json.loads(line)


def test_corrupt_middle_of_journal_fails(paid: Config, tmp_path: Path) -> None:
    out = tmp_path / "run"
    run(paid, out, Scripted())
    journal = out / "journal.jsonl"
    lines = journal.read_bytes().splitlines(keepends=True)
    lines.insert(1, b"broken\n")
    journal.write_bytes(b"".join(lines))
    with pytest.raises(EvalError, match="Corrupt journal"):
        read_journal(out)


def test_concurrent_run_is_rejected(config: Config, tmp_path: Path) -> None:
    out = tmp_path / "run"
    with run_lock(out), pytest.raises(EvalError, match="Another process"):
        run(config, out, Scripted())


def test_paid_run_requires_budget(paid: Config, tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="budget"):
        Runner(paid, tmp_path / "run")


def test_preflight_failure_makes_no_calls(paid: Config, tmp_path: Path) -> None:
    paid.models.append(replace(paid.models[0], name="second"))
    first = Scripted()

    def factory(model: ModelConfig) -> Provider:
        if model.name == "second":
            raise EvalError("missing credentials")
        return first

    with pytest.raises(EvalError, match="missing credentials"):
        Runner(paid, tmp_path / "run", 1.0, factory=factory).run()
    assert first.calls == []
    assert first.closed


def test_partial_report_uses_common_samples(paid: Config, tmp_path: Path) -> None:
    paid.models.append(replace(paid.models[0], name="second"))
    out = tmp_path / "run"
    run(paid, out, Scripted(), max_requests=3)
    report = build_report(out)
    assert report["common_samples"] == 1
    assert [v["completed"] for v in report["variants"]] == [2, 1]
    assert all(v["n"] == 1 for v in report["variants"])
    assert any(p["status"] == "pending" for p in report["predictions"])
