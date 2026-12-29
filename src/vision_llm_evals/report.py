from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .metrics import Scored, paired_difference, percentile, score, summarize
from .policy import Policy
from .runner import read_journal
from .util import EvalError, atomic_write, integer


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def ci(value: list[float] | None) -> str:
    return "n/a" if value is None else f"[{pct(value[0])}, {pct(value[1])}]"


def seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def build_report(
    directory: Path, *, bootstrap_samples: int | None = None, seed: int | None = None
) -> dict[str, Any]:
    state = read_journal(directory)
    identity = state.header["identity"]
    policy = Policy.from_dict(identity["policy"])
    samples: list[dict[str, Any]] = state.header["samples"]
    settings = state.header.get("reporting", {})
    count = integer(
        bootstrap_samples
        if bootstrap_samples is not None
        else settings.get("bootstrap_samples", 1000),
        "bootstrap_samples",
        1,
    )
    random_seed = seed if seed is not None else settings.get("seed", 42)
    variants: list[tuple[str, str]] = [(v[0], v[1]) for v in state.header["variants"]]
    common = {
        sample["id"]
        for sample in samples
        if all((model, prompt, sample["id"]) in state.results for model, prompt in variants)
    }
    rows_out: list[dict[str, Any]] = []
    scored: dict[tuple[str, str], list[Scored]] = {}
    predictions: list[dict[str, Any]] = []
    for model, prompt in variants:
        current: list[Scored] = []
        completed = 0
        for sample in samples:
            result = state.results.get((model, prompt, sample["id"]))
            prediction: dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "sample": sample["id"],
                "source_group": sample["group"],
                "label": sample["label"],
                "predicted": "",
                "confidence": "",
                "expected_action": policy.action(sample["label"]),
                "action": "",
                "status": "pending",
                "included": False,
            }
            predictions.append(prediction)
            if result is None:
                continue
            completed += 1
            row = score(
                policy,
                sample["id"],
                sample["group"],
                sample["label"],
                result["status"],
                result.get("prediction"),
            )
            if sample["id"] in common:
                current.append(row)
            data = asdict(row)
            data.pop("group")
            prediction.update(data)
            prediction["included"] = sample["id"] in common
        scored[(model, prompt)] = current
        attempts = [
            a for a in state.attempts.values() if a["model"] == model and a["prompt"] == prompt
        ]
        latencies = [float(a["latency_s"]) for a in attempts if a.get("settled")]
        cost = sum(float(a["cost_usd"]) for a in attempts)
        rows_out.append(
            {
                "model": model,
                "prompt": prompt,
                "completed": completed,
                "planned": len(samples),
                **summarize(current, policy, count, random_seed),
                "attempts": len(attempts),
                "attempt_errors": sum(a.get("status") == "error" for a in attempts),
                "unsettled_attempts": sum(not a.get("settled") for a in attempts),
                "input_tokens": sum(a.get("input_tokens") or 0 for a in attempts),
                "output_tokens": sum(a.get("output_tokens") or 0 for a in attempts),
                "cost_usd": cost,
                "estimated_cost_usd": sum(
                    float(a["cost_usd"]) for a in attempts if a.get("estimated")
                ),
                "cost_per_1000_usd": cost / completed * 1000 if completed else None,
                "latency_mean_s": sum(latencies) / len(latencies) if latencies else None,
                "latency_p50_s": percentile(latencies, 0.5) if latencies else None,
                "latency_p95_s": percentile(latencies, 0.95) if latencies else None,
            }
        )
    comparisons: list[dict[str, Any]] = []
    for candidate in variants[1:]:
        baseline = variants[0]
        comparisons.append(
            {
                "baseline": list(baseline),
                "candidate": list(candidate),
                **paired_difference(scored[baseline], scored[candidate], count, random_seed),
            }
        )
    return {
        "fingerprint": state.header["fingerprint"],
        "dataset_sha256": identity["dataset"],
        "split": identity["split"],
        "status": state.stop_reason or "interrupted",
        "common_samples": len(common),
        "planned_samples": len(samples),
        "total_cost_usd": state.spent,
        "bootstrap_samples": count,
        "seed": random_seed,
        "variants": rows_out,
        "comparisons": comparisons,
        "predictions": predictions,
    }


SUMMARY_COLUMNS = [
    "model",
    "prompt",
    "completed",
    "planned",
    "n",
    "label_accuracy",
    "label_wilson95",
    "policy_accuracy",
    "policy_wilson95",
    "policy_bootstrap95",
    "macro_f1",
    "selective_accuracy",
    "automation_rate",
    "review_rate",
    "critical_n",
    "critical_errors",
    "critical_error_rate",
    "failures",
    "attempts",
    "attempt_errors",
    "unsettled_attempts",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "estimated_cost_usd",
    "cost_per_1000_usd",
    "latency_mean_s",
    "latency_p50_s",
    "latency_p95_s",
]

PREDICTION_COLUMNS = [
    "model",
    "prompt",
    "sample",
    "source_group",
    "label",
    "predicted",
    "confidence",
    "expected_action",
    "action",
    "status",
    "included",
]


def csv_text(rows: list[dict[str, Any]], columns: list[str]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                c: json.dumps(row[c])
                if isinstance(row.get(c), list)
                else ("" if row.get(c) is None else row.get(c, ""))
                for c in columns
            }
        )
    return output.getvalue()


def variant_name(model: str, prompt: str) -> str:
    return f"{model} / {prompt}" if prompt else model


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    def line(values: list[str]) -> str:
        return "| " + " | ".join(values) + " |"

    return [line(headers), line(["---"] * len(headers)), *[line(row) for row in rows]]


def markdown(result: dict[str, Any], *, demo: bool = False) -> str:
    lines = ["# Evaluation report", ""]
    if demo:
        lines.extend(
            [
                "> Offline demo on synthetic images with a mock provider. "
                "These scores illustrate the report and do not measure a real model.",
                "",
            ]
        )
    lines.extend(
        [
            f"- Status: **{result['status']}**",
            f"- Split: **{result['split']}**",
            f"- Common images: **{result['common_samples']} / {result['planned_samples']}**",
            f"- Total recorded cost: **USD {result['total_cost_usd']:.6f}**",
            f"- Dataset SHA-256: {result['dataset_sha256']}",
            f"- Run fingerprint: {result['fingerprint']}",
            "",
            "## Quality",
            "",
            "Quality metrics use the images completed by every variant. "
            "Invalid outputs, refusals, and provider errors count as incorrect.",
            "",
        ]
    )
    quality = []
    costs = []
    for r in result["variants"]:
        name = variant_name(r["model"], r["prompt"])
        quality.append(
            [
                name,
                f"{r['completed']}/{r['planned']}",
                pct(r["label_accuracy"]),
                pct(r["policy_accuracy"]),
                ci(r["policy_wilson95"]),
                ci(r["policy_bootstrap95"]),
                pct(r["macro_f1"]),
                pct(r["review_rate"]),
                f"{r['critical_errors']}/{r['critical_n']}" if r["critical_n"] else "n/a",
            ]
        )
        costs.append(
            [
                name,
                str(r["attempts"]),
                str(r["input_tokens"]),
                str(r["output_tokens"]),
                f"{r['cost_usd']:.6f}",
                f"{r['estimated_cost_usd']:.6f}",
                seconds(r["latency_p50_s"]),
                seconds(r["latency_p95_s"]),
            ]
        )
    lines.extend(
        table(
            [
                "Variant",
                "Done",
                "Label accuracy",
                "Policy accuracy",
                "Policy Wilson 95%",
                "Policy cluster bootstrap 95%",
                "Macro F1",
                "Review rate",
                "Critical errors",
            ],
            quality,
        )
    )
    lines.extend(
        [
            "",
            "## Cost and latency",
            "",
            "Includes all attempts and resumed passes. Latency is measured per request attempt.",
            "",
        ]
    )
    lines.extend(
        table(
            [
                "Variant",
                "Attempts",
                "Input tokens",
                "Output tokens",
                "Cost (USD)",
                "Estimated portion (USD)",
                "p50 (s)",
                "p95 (s)",
            ],
            costs,
        )
    )
    if result["comparisons"]:
        lines.extend(
            [
                "",
                "## Paired comparisons",
                "",
                "Difference in policy accuracy relative to the first configured variant, "
                "in percentage points.",
                "",
            ]
        )
        comparisons = []
        for c in result["comparisons"]:
            diff, bounds = c["difference"], c["bootstrap95"]
            comparisons.append(
                [
                    variant_name(*c["candidate"]),
                    variant_name(*c["baseline"]),
                    "n/a" if diff is None else f"{diff * 100:+.1f}",
                    "n/a"
                    if bounds is None
                    else f"[{bounds[0] * 100:+.1f}, {bounds[1] * 100:+.1f}]",
                ]
            )
        lines.extend(
            table(
                ["Candidate", "Baseline", "Difference (pp)", "Paired cluster bootstrap 95% (pp)"],
                comparisons,
            )
        )
    lines.extend(["", "## Per-class results", ""])
    for r in result["variants"]:
        lines.extend([f"### {variant_name(r['model'], r['prompt'])}", ""])
        lines.extend(
            table(
                ["Label", "Support", "Precision", "Recall", "F1"],
                [
                    [label, str(v["support"]), pct(v["precision"]), pct(v["recall"]), pct(v["f1"])]
                    for label, v in r["per_class"].items()
                ],
            )
        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_report(
    directory: Path, *, bootstrap_samples: int | None = None, seed: int | None = None
) -> str:
    if not (directory / "journal.jsonl").is_file():
        raise EvalError(f"No run journal in {directory}")
    result = build_report(directory, bootstrap_samples=bootstrap_samples, seed=seed)
    state = read_journal(directory)
    demo = all(m["provider"] == "mock" for m in state.header["identity"]["models"])
    text = markdown(result, demo=demo)
    atomic_write(directory / "report.md", text)
    atomic_write(directory / "summary.csv", csv_text(result["variants"], SUMMARY_COLUMNS))
    atomic_write(directory / "predictions.csv", csv_text(result["predictions"], PREDICTION_COLUMNS))
    atomic_write(directory / "report.json", json.dumps(result, indent=2) + "\n")
    return text
