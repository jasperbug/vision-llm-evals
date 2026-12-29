from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from .policy import Policy, safe_name
from .util import EvalError, atomic_write, digest, integer, number, object_digest, require_keys


@dataclass(frozen=True)
class Sample:
    id: str
    path: str
    source_photo: str
    label: str
    sha256: str


@dataclass(frozen=True)
class Dataset:
    path: Path
    samples: tuple[Sample, ...]
    groups: dict[str, str]
    splits: dict[str, str]
    fingerprint: str
    seed: int
    dev_fraction: float

    def select(self, split: str, limit: int | None = None) -> list[Sample]:
        if split not in {"dev", "test", "all"}:
            raise EvalError("split must be dev, test, or all")
        selected = [s for s in self.samples if split == "all" or self.splits[s.id] == split]
        if limit is not None:
            integer(limit, "limit", 1)
            selected = selected[:limit]
        if not selected:
            raise EvalError(f"No samples in split '{split}'")
        return selected

    def read_image(self, sample: Sample) -> bytes:
        raw = resolve_image(self.path.parent, sample.path).read_bytes()
        if digest(raw) != sample.sha256:
            raise EvalError(f"SHA-256 mismatch for sample {sample.id}")
        return encode_image(raw)


def resolve_image(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise EvalError("Image path must be a relative POSIX path")
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts:
        raise EvalError("Image path must stay inside the dataset directory")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise EvalError("Image path resolves outside the dataset directory")
    return resolved


def open_image(raw: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            oriented = ImageOps.exif_transpose(image)
            if oriented.mode in {"RGBA", "LA"} or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                rgb = oriented.convert("RGB")
            return Image.frombytes("RGB", rgb.size, rgb.tobytes())
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise EvalError("Could not read image") from exc


def encode_image(raw: bytes) -> bytes:
    image = open_image(raw)
    image.thumbnail((1024, 1024))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def pixel_hash(raw: bytes) -> str:
    image = open_image(raw)
    header = f"{image.width}x{image.height}:".encode()
    return digest(header + image.tobytes())


def build_groups(samples: list[Sample], pixels: dict[str, str]) -> dict[str, str]:
    parent = list(range(len(samples)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        parent[find(b)] = find(a)

    seen: dict[tuple[str, str], int] = {}
    for i, sample in enumerate(samples):
        for key in (("source", sample.source_photo), ("pixels", pixels[sample.id])):
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    components: dict[int, list[str]] = defaultdict(list)
    for i, sample in enumerate(samples):
        components[find(i)].append(sample.source_photo)
    names = {root: min(sources) for root, sources in components.items()}
    return {sample.id: names[find(i)] for i, sample in enumerate(samples)}


def assign_splits(
    samples: list[Sample], groups: dict[str, str], seed: int, dev_fraction: float
) -> dict[str, str]:
    members: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        members[groups[sample.id]].append(sample)
    strata: dict[str, list[str]] = defaultdict(list)
    for group, items in members.items():
        counts = Counter(item.label for item in items)
        label = min(counts, key=lambda name: (-counts[name], name))
        strata[label].append(group)
    assignment: dict[str, str] = {}

    def rank(group: str) -> str:
        return object_digest([seed, group])

    for label in sorted(strata):
        ordered = sorted(strata[label], key=rank)
        n = len(ordered)
        if n >= 2:
            count = min(n - 1, max(1, int(n * dev_fraction + 0.5)))
        else:
            fraction = int(rank(ordered[0])[:16], 16) / 2**64
            count = int(fraction < dev_fraction)
        for i, group in enumerate(ordered):
            assignment[group] = "dev" if i < count else "test"
    return {sample.id: assignment[groups[sample.id]] for sample in samples}


def load_dataset(path: Path, policy: Policy) -> Dataset:
    path = path.resolve()
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise EvalError("Manifest must be a JSON object")
    require_keys(
        data, {"version", "seed", "dev_fraction", "description", "license", "samples"}, "manifest"
    )
    if data.get("version") != 1:
        raise EvalError("Unsupported manifest version")
    seed = integer(data.get("seed", 42), "seed")
    fraction = number(data.get("dev_fraction", 0.5), "dev_fraction", 0, 1)
    if not 0 < fraction < 1:
        raise EvalError("dev_fraction must be strictly between 0 and 1")
    entries = data.get("samples")
    if not isinstance(entries, list) or not entries:
        raise EvalError("Manifest must contain samples")
    samples: list[Sample] = []
    pixels: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise EvalError("Every sample must be an object")
        require_keys(entry, {"id", "path", "source_photo", "label", "sha256"}, "sample")
        if set(entry) != {"id", "path", "source_photo", "label", "sha256"}:
            raise EvalError("Sample requires id, path, source_photo, label, and sha256")
        sample = Sample(**entry)
        safe_name(sample.id, "sample id")
        safe_name(sample.source_photo, "source_photo")
        if sample.id in pixels:
            raise EvalError(f"Duplicate sample id: {sample.id}")
        if sample.label not in policy.labels:
            raise EvalError(f"Unknown label for sample {sample.id}")
        raw = resolve_image(path.parent, sample.path).read_bytes()
        if digest(raw) != sample.sha256:
            raise EvalError(f"SHA-256 mismatch for sample {sample.id}")
        pixels[sample.id] = pixel_hash(raw)
        samples.append(sample)
    samples.sort(key=lambda s: s.id)
    groups = build_groups(samples, pixels)
    splits = assign_splits(samples, groups, seed, fraction)
    fingerprint = object_digest(
        {
            "samples": [asdict(s) for s in samples],
            "seed": seed,
            "dev_fraction": fraction,
            "splits": splits,
        }
    )
    return Dataset(path, tuple(samples), groups, splits, fingerprint, seed, fraction)


def create_manifest(
    labels_csv: Path, output: Path, policy: Policy, seed: int = 42, dev_fraction: float = 0.5
) -> Dataset:
    if output.exists():
        raise EvalError(f"{output} already exists; choose another output path")
    integer(seed, "seed")
    if not 0 < number(dev_fraction, "dev_fraction", 0, 1) < 1:
        raise EvalError("dev_fraction must be strictly between 0 and 1")
    samples: list[Sample] = []
    with labels_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"id", "path", "source_photo", "label"} <= set(
            reader.fieldnames
        ):
            raise EvalError("CSV requires id, path, source_photo, and label columns")
        for row in reader:
            image = resolve_image(labels_csv.resolve().parent, row["path"])
            try:
                relative = image.relative_to(output.resolve().parent).as_posix()
            except ValueError as exc:
                raise EvalError("Put the manifest in a parent directory of all images") from exc
            samples.append(
                Sample(
                    id=row["id"],
                    path=relative,
                    source_photo=row["source_photo"],
                    label=row["label"],
                    sha256=digest(image.read_bytes()),
                )
            )
    atomic_write(
        output,
        json.dumps(
            {
                "version": 1,
                "seed": seed,
                "dev_fraction": dev_fraction,
                "samples": [asdict(s) for s in samples],
            },
            indent=2,
        )
        + "\n",
    )
    try:
        return load_dataset(output, policy)
    except Exception:
        output.unlink(missing_ok=True)
        raise
