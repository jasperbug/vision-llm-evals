from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vision_llm_evals.config import load_config
from vision_llm_evals.dataset import create_manifest, encode_image, load_dataset
from vision_llm_evals.policy import Policy, Prediction
from vision_llm_evals.util import EvalError, digest


@pytest.mark.parametrize(
    ("label", "action"),
    [
        ("PE", "pyrolysis"),
        ("PP", "pyrolysis"),
        ("PS", "pyrolysis"),
        ("PVC", "reject"),
        ("PET", "bottle_recycling"),
        ("UNKNOWN", "review"),
    ],
)
def test_plastic_policy(policy: Policy, label: str, action: str) -> None:
    assert policy.decide(Prediction(label, 0.9)) == action


def test_abstention(policy: Policy) -> None:
    assert policy.decide(Prediction("PP", 0.59)) == "review"
    assert policy.decide(Prediction("PP", 0.6)) == "pyrolysis"
    assert policy.decide(None) == "review"
    assert Policy.from_dict(policy.to_dict()) == policy


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "not json",
        "[]",
        '{"label":"PP"}',
        '{"label":"other","confidence":0.9}',
        '{"label":["PP"],"confidence":0.9}',
        '{"label":"PP","confidence":true}',
        '{"label":"PP","confidence":"0.9"}',
        '{"label":"PP","confidence":1.1}',
        '{"label":"PP","confidence":-0.1}',
        '{"label":"PP","confidence":NaN}',
        '{"label":"PP","confidence":0.9,"extra":1}',
    ],
)
def test_strict_response_validation(policy: Policy, text: str | None) -> None:
    with pytest.raises(EvalError):
        policy.parse(text)


def test_valid_response(policy: Policy) -> None:
    assert policy.parse('{"label":"PET","confidence":1}') == Prediction("PET", 1.0)
    schema = policy.schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])


def test_splits_keep_source_photos_together(demo_dir: Path, policy: Policy) -> None:
    dataset = load_dataset(demo_dir / "manifest.json", policy)
    seen: dict[str, set[str]] = {}
    for sample in dataset.samples:
        seen.setdefault(sample.source_photo, set()).add(dataset.splits[sample.id])
    assert len(seen) == 20
    assert all(len(splits) == 1 for splits in seen.values())
    for split in ("dev", "test"):
        selected = dataset.select(split)
        assert len(selected) == 20
        assert {s.label for s in selected} == {"PE", "PP", "PS", "PVC", "PET"}
    again = load_dataset(demo_dir / "manifest.json", policy)
    assert dataset.splits == again.splits
    assert dataset.fingerprint == again.fingerprint


def test_manifest_order_does_not_change_split(
    demo_dir: Path, policy: Policy, edit_manifest: Any
) -> None:
    before = load_dataset(demo_dir / "manifest.json", policy)
    path = edit_manifest(lambda data: data["samples"].reverse())
    after = load_dataset(path, policy)
    assert before.fingerprint == after.fingerprint
    assert before.splits == after.splits


def test_duplicate_pixels_are_grouped_across_sources(
    demo_dir: Path, policy: Policy, edit_manifest: Any
) -> None:
    data = json.loads((demo_dir / "manifest.json").read_text())
    first, other = data["samples"][0], data["samples"][2]
    # Re-encode with different compression: different bytes, identical decoded pixels.
    with Image.open(demo_dir / first["path"]) as image:
        image.save(demo_dir / other["path"], format="PNG", compress_level=0)
    new_hash = digest((demo_dir / other["path"]).read_bytes())

    def change(manifest: dict[str, Any]) -> None:
        manifest["samples"][2]["sha256"] = new_hash

    dataset = load_dataset(edit_manifest(change), policy)
    assert new_hash != first["sha256"]
    grouped = [first, data["samples"][1], other, data["samples"][3]]
    assert len({dataset.groups[s["id"]] for s in grouped}) == 1
    assert len({dataset.splits[s["id"]] for s in grouped}) == 1


def test_changed_image_is_rejected(demo_dir: Path, policy: Policy) -> None:
    path = demo_dir / "manifest.json"
    dataset = load_dataset(path, policy)
    sample = dataset.samples[0]
    (demo_dir / sample.path).write_bytes(b"changed")
    with pytest.raises(EvalError, match="SHA-256 mismatch"):
        load_dataset(path, policy)
    with pytest.raises(EvalError, match="SHA-256 mismatch"):
        dataset.read_image(sample)


def test_changed_label_changes_fingerprint(
    demo_dir: Path, policy: Policy, edit_manifest: Any
) -> None:
    before = load_dataset(demo_dir / "manifest.json", policy)

    def change(data: dict[str, Any]) -> None:
        data["samples"][0]["label"] = "PVC"

    assert load_dataset(edit_manifest(change), policy).fingerprint != before.fingerprint


@pytest.mark.parametrize("bad_path", ["../outside.png", "/tmp/outside.png", "images\\bad.png"])
def test_unsafe_paths(policy: Policy, edit_manifest: Any, bad_path: str) -> None:
    def change(data: dict[str, Any]) -> None:
        data["samples"][0]["path"] = bad_path

    with pytest.raises(EvalError, match="path"):
        load_dataset(edit_manifest(change), policy)


def test_symlink_escape(demo_dir: Path, tmp_path: Path, policy: Policy, edit_manifest: Any) -> None:
    outside = tmp_path / "outside.png"
    outside.write_bytes((demo_dir / "images" / "image-001.png").read_bytes())
    (demo_dir / "link.png").symlink_to(outside)

    def change(data: dict[str, Any]) -> None:
        data["samples"][0]["path"] = "link.png"

    with pytest.raises(EvalError, match="outside"):
        load_dataset(edit_manifest(change), policy)


@pytest.mark.parametrize(
    ("field", "value"),
    [("id", "image-002"), ("label", "missing"), ("source_photo", ""), ("id", "=formula")],
)
def test_invalid_manifest_entries(
    policy: Policy, edit_manifest: Any, field: str, value: str
) -> None:
    def change(data: dict[str, Any]) -> None:
        data["samples"][0][field] = value

    with pytest.raises(EvalError):
        load_dataset(edit_manifest(change), policy)


def test_image_metadata_is_removed() -> None:
    image = Image.new("RGB", (20, 10), (1, 2, 3))
    exif = Image.Exif()
    exif[0x010E] = "private metadata"
    raw = io.BytesIO()
    image.save(raw, format="JPEG", exif=exif)
    cleaned = encode_image(raw.getvalue())
    with Image.open(io.BytesIO(cleaned)) as result:
        assert not result.getexif()
        assert result.size == (20, 10)


def test_create_manifest(demo_dir: Path, policy: Policy) -> None:
    rows = demo_dir / "labels.csv"
    with rows.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "path", "source_photo", "label"])
        writer.writerow(["a", "images/image-001.png", "source-a", "PE"])
        writer.writerow(["b", "images/image-003.png", "source-b", "PE"])
    output = demo_dir / "custom.json"
    dataset = create_manifest(rows, output, policy)
    assert set(dataset.splits.values()) == {"dev", "test"}
    with pytest.raises(EvalError, match="already exists"):
        create_manifest(rows, output, policy)


@pytest.mark.parametrize(
    "addition",
    [
        "\n[unexpected]\n",
        "\n[[models]]\nname = 'bad'\nprovider = 'unknown'\n",
        "\n[[models]]\nname = 'paid'\nprovider = 'openai'\nmodel = 'x'\n",
    ],
)
def test_invalid_configuration(demo_dir: Path, addition: str) -> None:
    path = demo_dir / "config.toml"
    path.write_text(path.read_text() + addition)
    with pytest.raises(EvalError):
        load_config(path)


def test_limit_and_split_validation(demo_dir: Path, policy: Policy) -> None:
    dataset = load_dataset(demo_dir / "manifest.json", policy)
    with pytest.raises(EvalError):
        dataset.select("train")
    with pytest.raises(EvalError):
        dataset.select("dev", 0)
    assert len(dataset.select("test", 2)) == 2
