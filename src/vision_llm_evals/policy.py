from __future__ import annotations

import re
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .util import EvalError, number, require_keys

SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def safe_name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SAFE_NAME.fullmatch(value):
        raise EvalError(f"{field} must contain only letters, digits, '.', '_' or '-'")
    return value


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


@dataclass(frozen=True)
class Policy:
    labels: dict[str, str]
    min_confidence: float = 0.6
    review_action: str = "review"
    critical: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.labels:
            raise EvalError("Policy must define at least one label")
        for label, action in self.labels.items():
            safe_name(label, "label")
            safe_name(action, "action")
        safe_name(self.review_action, "review_action")
        number(self.min_confidence, "min_confidence", 0, 1)
        for label, action in self.critical:
            if label not in self.labels or action not in set(self.labels.values()):
                raise EvalError("Critical policy rule refers to an unknown label or action")

    def action(self, label: str) -> str:
        return self.labels[label]

    def decide(self, prediction: Prediction | None) -> str:
        if prediction is None or prediction.confidence < self.min_confidence:
            return self.review_action
        return self.labels[prediction.label]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": list(self.labels)},
                "confidence": {
                    "type": "number",
                    "description": "Confidence in the predicted label, from 0 to 1.",
                },
            },
            "required": ["label", "confidence"],
            "additionalProperties": False,
        }

    def parse(self, text: str | None) -> Prediction:
        import json

        if not text:
            raise EvalError("Empty model response")
        try:
            data = json.loads(text)
        except (ValueError, TypeError) as exc:
            raise EvalError("Model response is not valid JSON") from exc
        return self.validate(data)

    def validate(self, data: Any) -> Prediction:
        if not isinstance(data, dict) or set(data) != {"label", "confidence"}:
            raise EvalError("Model response must contain exactly label and confidence")
        label = data["label"]
        if not isinstance(label, str) or label not in self.labels:
            raise EvalError("Model response contains an unknown label")
        confidence = number(data["confidence"], "confidence", 0, 1)
        return Prediction(label, confidence)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["critical"] = [list(pair) for pair in self.critical]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Policy:
        require_keys(data, {"labels", "min_confidence", "review_action", "critical"}, "policy")
        labels = data.get("labels")
        if not isinstance(labels, dict):
            raise EvalError("Policy labels must be a table")
        critical: list[tuple[str, str]] = []
        for rule in data.get("critical", []):
            if isinstance(rule, dict):
                require_keys(rule, {"label", "action"}, "critical rule")
                if "label" not in rule or "action" not in rule:
                    raise EvalError("Critical rule requires label and action")
                critical.append((rule["label"], rule["action"]))
            elif isinstance(rule, (list, tuple)) and len(rule) == 2:
                critical.append((rule[0], rule[1]))
            else:
                raise EvalError("Invalid critical rule")
        return cls(
            labels=dict(labels),
            min_confidence=number(data.get("min_confidence", 0.6), "min_confidence", 0, 1),
            review_action=data.get("review_action", "review"),
            critical=tuple(critical),
        )


def load_policy(path: Path) -> Policy:
    with path.open("rb") as handle:
        return Policy.from_dict(tomllib.load(handle))
