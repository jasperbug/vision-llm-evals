from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from .policy import Policy, Prediction
from .util import EvalError


@dataclass(frozen=True)
class Scored:
    sample: str
    group: str
    label: str
    predicted: str | None
    expected_action: str
    action: str
    status: str
    confidence: float | None

    @property
    def label_correct(self) -> bool:
        return self.predicted == self.label

    @property
    def policy_correct(self) -> bool:
        return self.status == "ok" and self.action == self.expected_action


def score(
    policy: Policy,
    sample: str,
    group: str,
    label: str,
    status: str,
    prediction: dict[str, Any] | None,
) -> Scored:
    parsed = Prediction(**prediction) if prediction is not None and status == "ok" else None
    return Scored(
        sample=sample,
        group=group,
        label=label,
        predicted=parsed.label if parsed else None,
        expected_action=policy.action(label),
        action=policy.decide(parsed),
        status=status,
        confidence=parsed.confidence if parsed else None,
    )


def wilson(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float] | None:
    if total < 0 or successes < 0 or successes > total:
        raise EvalError("Invalid counts for Wilson interval")
    if not 0 < confidence < 1:
        raise EvalError("Confidence must be between 0 and 1")
    if total == 0:
        return None
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise EvalError("Cannot calculate a percentile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def cluster_bootstrap(
    values: Sequence[float],
    groups: Sequence[str],
    samples: int = 1000,
    seed: int = 42,
) -> tuple[float, float] | None:
    if len(values) != len(groups):
        raise EvalError("Values and groups must have the same length")
    if not values:
        return None
    clusters: dict[str, list[float]] = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        clusters[group].append(value)
    # With a single independent group, resampling cannot estimate uncertainty.
    if len(clusters) < 2:
        return None
    aggregates = [(sum(clusters[g]), len(clusters[g])) for g in sorted(clusters)]
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(samples):
        draw = rng.choices(aggregates, k=len(aggregates))
        estimates.append(sum(x[0] for x in draw) / sum(x[1] for x in draw))
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def per_class(rows: Sequence[Scored]) -> dict[str, dict[str, float | int | None]]:
    labels = sorted(
        {r.label for r in rows} | {r.predicted for r in rows if r.predicted is not None}
    )
    result: dict[str, dict[str, float | int | None]] = {}
    for label in labels:
        tp = sum(r.label == label and r.predicted == label for r in rows)
        fp = sum(r.label != label and r.predicted == label for r in rows)
        fn = sum(r.label == label and r.predicted != label for r in rows)
        result[label] = {
            "support": tp + fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }
    return result


def interval_list(value: tuple[float, float] | None) -> list[float] | None:
    return list(value) if value is not None else None


def summarize(
    rows: Sequence[Scored], policy: Policy, bootstrap_samples: int = 1000, seed: int = 42
) -> dict[str, Any]:
    n = len(rows)
    label_hits = sum(r.label_correct for r in rows)
    policy_hits = sum(r.policy_correct for r in rows)
    classes = per_class(rows)
    critical_labels = {label for label, _ in policy.critical}
    critical_rows = [r for r in rows if r.label in critical_labels]
    critical_hits = sum((r.label, r.action) in policy.critical for r in critical_rows)
    automated = [r for r in rows if r.status == "ok" and r.action != policy.review_action]
    confusion: dict[str, dict[str, int]] = {}
    matrix: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        matrix[r.label][r.predicted if r.predicted is not None else "(failure)"] += 1
    for label in sorted(matrix):
        confusion[label] = dict(sorted(matrix[label].items()))
    return {
        "n": n,
        "groups": len({r.group for r in rows}),
        "label_accuracy": label_hits / n if n else None,
        "label_wilson95": interval_list(wilson(label_hits, n)),
        "policy_accuracy": policy_hits / n if n else None,
        "policy_wilson95": interval_list(wilson(policy_hits, n)),
        "policy_bootstrap95": interval_list(
            cluster_bootstrap(
                [float(r.policy_correct) for r in rows],
                [r.group for r in rows],
                bootstrap_samples,
                seed,
            )
        ),
        "macro_f1": mean([float(c["f1"] or 0.0) for c in classes.values()]),
        "selective_accuracy": (
            sum(r.policy_correct for r in automated) / len(automated) if automated else None
        ),
        "automation_rate": len(automated) / n if n else None,
        "review_rate": (sum(r.action == policy.review_action for r in rows) / n if n else None),
        "critical_n": len(critical_rows),
        "critical_errors": critical_hits,
        "critical_error_rate": (critical_hits / len(critical_rows) if critical_rows else None),
        "failures": sum(r.status != "ok" for r in rows),
        "per_class": classes,
        "confusion": confusion,
    }


def paired_difference(
    baseline: Sequence[Scored],
    candidate: Sequence[Scored],
    bootstrap_samples: int = 1000,
    seed: int = 42,
    metric: Callable[[Scored], bool] = lambda row: row.policy_correct,
) -> dict[str, Any]:
    left = {r.sample: r for r in baseline}
    right = {r.sample: r for r in candidate}
    if set(left) != set(right):
        raise EvalError("Paired comparison requires the same samples")
    diffs: list[float] = []
    groups: list[str] = []
    for sample in sorted(left):
        if left[sample].group != right[sample].group:
            raise EvalError("Paired samples belong to different groups")
        diffs.append(float(metric(right[sample])) - float(metric(left[sample])))
        groups.append(left[sample].group)
    return {
        "n": len(diffs),
        "difference": mean(diffs),
        "bootstrap95": interval_list(cluster_bootstrap(diffs, groups, bootstrap_samples, seed)),
    }
