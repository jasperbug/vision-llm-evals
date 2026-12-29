from __future__ import annotations

import fcntl
import json
import os
import random
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import Config, ModelConfig
from .policy import Prediction
from .providers import Provider, ProviderError, Request, make_provider
from .util import EvalError, canonical, number

ProviderFactory = Callable[[ModelConfig], Provider]


class BudgetExceeded(Exception):
    pass


@dataclass
class JournalState:
    header: dict[str, Any]
    attempts: dict[int, dict[str, Any]]
    results: dict[tuple[str, str, str], dict[str, Any]]
    stop_reason: str | None = None

    @property
    def spent(self) -> float:
        return sum(float(a["cost_usd"]) for a in self.attempts.values())


def apply_event(state: JournalState, event: dict[str, Any]) -> None:
    kind = event.get("type")
    if kind == "reserve":
        state.attempts[event["attempt"]] = {**event, "settled": False}
    elif kind == "settle":
        index = event["attempt"]
        if index not in state.attempts:
            raise EvalError("Journal settlement has no reservation")
        state.attempts[index].update(event)
        state.attempts[index]["settled"] = True
    elif kind == "result":
        key = (event["model"], event["prompt"], event["sample"])
        state.results[key] = event
    elif kind == "stop":
        state.stop_reason = event["reason"]
    elif kind == "start":
        state.stop_reason = None
    else:
        raise EvalError("Unknown journal event")


def read_journal(path: Path, *, repair: bool = False) -> JournalState:
    journal = path / "journal.jsonl" if path.is_dir() else path
    raw = journal.read_bytes()
    lines = raw.splitlines(keepends=True)
    state: JournalState | None = None
    offset = 0
    for i, line in enumerate(lines):
        last_partial = i == len(lines) - 1 and not line.endswith(b"\n")
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError) as exc:
            if last_partial and state is not None:
                if repair:
                    with journal.open("r+b") as handle:
                        handle.truncate(offset)
                break
            raise EvalError(f"Corrupt journal at line {i + 1}") from exc
        if not isinstance(event, dict):
            raise EvalError(f"Corrupt journal at line {i + 1}")
        if state is None:
            if event.get("type") != "run" or event.get("version") != 1:
                raise EvalError("Journal must start with a run record")
            state = JournalState(event, {}, {})
        else:
            apply_event(state, event)
        offset += len(line)
        # Keep a complete final JSON value that lost its trailing newline.
        if last_partial and repair:
            with journal.open("ab") as handle:
                handle.write(b"\n")
    if state is None:
        raise EvalError("Journal is empty")
    return state


class Journal:
    def __init__(self, directory: Path) -> None:
        self.path = directory / "journal.jsonl"

    def append(self, event: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(canonical(event) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


@contextmanager
def run_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise EvalError("Another process is using this run directory") from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def check_identity(state: JournalState, config: Config) -> None:
    if state.header.get("fingerprint") != config.fingerprint():
        previous = state.header.get("identity", {})
        current = config.identity()
        changed = [
            key for key in current if canonical(previous.get(key)) != canonical(current.get(key))
        ]
        detail = ", ".join(changed) or "configuration"
        raise EvalError(f"Cannot resume: {detail} changed. Use a new output directory.")


class Runner:
    def __init__(
        self,
        config: Config,
        directory: Path,
        budget_usd: float | None = None,
        max_requests: int | None = None,
        *,
        factory: ProviderFactory | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config
        self.directory = directory
        if budget_usd is not None:
            number(budget_usd, "budget_usd")
        if budget_usd is None and any(m.paid for m in config.models):
            raise EvalError("Paid providers require --budget-usd")
        if max_requests is not None and (
            isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests < 0
        ):
            raise EvalError("max_requests must be a non-negative integer")
        self.budget = budget_usd if budget_usd is not None else 0.0
        self.max_requests = max_requests
        self.factory = factory or (
            lambda model: make_provider(model, config.policy, config.retry.timeout_s)
        )
        self.sleep = sleep
        self.clock = clock
        self.journal = Journal(directory)
        self.rng = random.Random(0)

    def emit(self, event: dict[str, Any]) -> None:
        self.journal.append(event)
        apply_event(self.state, event)

    def run(self) -> JournalState:
        with run_lock(self.directory), ExitStack() as stack:
            if self.journal.path.exists():
                self.state = read_journal(self.journal.path, repair=True)
                check_identity(self.state, self.config)
            else:
                selected = self.config.dataset.select(self.config.split, self.config.limit)
                header = {
                    "type": "run",
                    "version": 1,
                    "fingerprint": self.config.fingerprint(),
                    "identity": self.config.identity(),
                    "samples": [
                        {
                            "id": sample.id,
                            "label": sample.label,
                            "group": self.config.dataset.groups[sample.id],
                            "sha256": sample.sha256,
                        }
                        for sample in selected
                    ],
                    "variants": [
                        [model.name, prompt.version] for model, prompt in self.config.variants()
                    ],
                    "reporting": {
                        "bootstrap_samples": self.config.bootstrap_samples,
                        "seed": self.config.seed,
                    },
                }
                self.journal.append(header)
                self.state = JournalState(header, {}, {})
            samples = self.config.dataset.select(self.config.split, self.config.limit)
            # Interleave variants per image so a budget stop leaves comparable coverage.
            work = [
                (sample, model, prompt)
                for sample in samples
                for model, prompt in self.config.variants()
            ]
            pending = [
                (sample, model, prompt)
                for sample, model, prompt in work
                if not self.finished((model.name, prompt.version, sample.id))
            ]
            providers: dict[str, Provider] = {}
            # Initialize every needed provider before making any paid call.
            for _, model, _ in pending:
                if model.name not in providers:
                    provider = self.factory(model)
                    stack.callback(provider.close)
                    providers[model.name] = provider
            self.emit({"type": "start"})
            consecutive_errors = 0
            reason = "complete"
            try:
                for sample, model, prompt in pending:
                    key = {
                        "model": model.name,
                        "prompt": prompt.version,
                        "sample": sample.id,
                    }
                    # Verify the image before reserving budget.
                    request = Request(self.config.dataset.read_image(sample))
                    result: dict[str, Any] | None = None
                    for attempt in range(self.config.retry.max_attempts):
                        reserved = model.reservation()
                        if self.state.spent + reserved > self.budget + 1e-12:
                            raise BudgetExceeded("budget")
                        if (
                            self.max_requests is not None
                            and len(self.state.attempts) >= self.max_requests
                        ):
                            raise BudgetExceeded("request_limit")
                        index = len(self.state.attempts) + 1
                        self.emit(
                            {
                                "type": "reserve",
                                "attempt": index,
                                **key,
                                "cost_usd": reserved,
                                "estimated": reserved > 0,
                            }
                        )
                        started = self.clock()
                        try:
                            response = providers[model.name].predict(request, prompt)
                        except ProviderError as exc:
                            elapsed = max(0.0, self.clock() - started)
                            cost = reserved if exc.charge_reserved else 0.0
                            self.emit(
                                {
                                    "type": "settle",
                                    "attempt": index,
                                    "cost_usd": cost,
                                    "estimated": cost > 0,
                                    "latency_s": elapsed,
                                    "status": "error",
                                    "error": str(exc),
                                }
                            )
                            if exc.retryable and attempt + 1 < self.config.retry.max_attempts:
                                delay = min(
                                    self.config.retry.max_delay_s,
                                    self.config.retry.backoff_s * 2**attempt,
                                )
                                delay = min(
                                    self.config.retry.max_delay_s,
                                    delay * (0.5 + self.rng.random() * 0.5),
                                )
                                if exc.retry_after is not None:
                                    # Do not retry sooner than the server requested.
                                    if exc.retry_after > self.config.retry.max_delay_s:
                                        result = {
                                            **key,
                                            "type": "result",
                                            "status": "error",
                                            "prediction": None,
                                            "error": "Retry-After exceeds configured maximum delay",
                                        }
                                        break
                                    delay = max(delay, exc.retry_after)
                                self.sleep(delay)
                                continue
                            result = {
                                **key,
                                "type": "result",
                                "status": "error",
                                "prediction": None,
                                "error": str(exc),
                            }
                            break
                        elapsed = max(0.0, self.clock() - started)
                        estimated = False
                        cost = reserved
                        if model.provider in {"openai", "gemini"}:
                            if (
                                response.input_tokens is not None
                                and response.output_tokens is not None
                            ):
                                cost = model.token_cost(
                                    response.input_tokens, response.output_tokens
                                )
                            else:
                                estimated = reserved > 0
                        self.emit(
                            {
                                "type": "settle",
                                "attempt": index,
                                "cost_usd": cost,
                                "estimated": estimated,
                                "latency_s": elapsed,
                                "status": response.status,
                                "input_tokens": response.input_tokens,
                                "output_tokens": response.output_tokens,
                            }
                        )
                        status = response.status
                        error = response.failure
                        prediction: Prediction | None = None
                        if status == "ok":
                            try:
                                prediction = self.config.policy.parse(response.text)
                            except EvalError as exc:
                                status = "invalid"
                                error = str(exc)
                        result = {
                            **key,
                            "type": "result",
                            "status": status,
                            "prediction": asdict(prediction) if prediction else None,
                            "error": error,
                        }
                        break
                    if result is None:
                        raise RuntimeError("No result produced")
                    self.emit(result)
                    consecutive_errors = (
                        consecutive_errors + 1 if result["status"] == "error" else 0
                    )
                    if self.state.spent > self.budget + 1e-12:
                        reason = "budget_exceeded"
                        break
                    if consecutive_errors >= self.config.max_consecutive_errors:
                        reason = "consecutive_errors"
                        break
            except BudgetExceeded as exc:
                reason = str(exc)
            except KeyboardInterrupt:
                self.emit({"type": "stop", "reason": "interrupted"})
                raise
            if reason == "complete" and any(
                r["status"] == "error" for r in self.state.results.values()
            ):
                reason = "provider_errors"
            self.emit({"type": "stop", "reason": reason})
            return self.state

    def finished(self, key: tuple[str, str, str]) -> bool:
        result = self.state.results.get(key)
        return result is not None and result["status"] != "error"
