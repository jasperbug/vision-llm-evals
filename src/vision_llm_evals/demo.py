from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw

from .dataset import Sample
from .providers import MOCK_COLORS
from .util import EvalError, atomic_write, digest

POLICY = """min_confidence = 0.6
review_action = "review"

[labels]
PE = "pyrolysis"
PP = "pyrolysis"
PS = "pyrolysis"
PVC = "reject"
PET = "bottle_recycling"
UNKNOWN = "review"

[[critical]]
label = "PVC"
action = "pyrolysis"
"""

V1 = """Identify the main plastic material in the image.
Return one label from the allowed set and your confidence between 0 and 1.
If you cannot determine the material, return UNKNOWN.
"""

V2 = """Identify the main plastic material in the image.
Look for visible resin identification marks and use only evidence that is visible in the image.
Return one label from the allowed set and your confidence between 0 and 1.
If the image is unclear or the material cannot be determined, return UNKNOWN.
"""

DEMO_CONFIG = """[run]
dataset = "manifest.json"
policy = "policy.toml"
split = "dev"
bootstrap_samples = 1000
seed = 42

[retry]
max_attempts = 3
timeout_s = 60
backoff_s = 0
max_delay_s = 0

[[prompts]]
version = "v1"
file = "prompt_v1.txt"

[[prompts]]
version = "v2"
file = "prompt_v2.txt"

[[models]]
name = "mock-baseline"
provider = "mock"
error_rates = { v1 = 0.3, v2 = 0.2 }

[[models]]
name = "mock-candidate"
provider = "mock"
error_rates = { v1 = 0.2, v2 = 0.1 }
"""


def bundled_demo() -> Path:
    return Path(__file__).resolve().parent / "demo_data"


def generate_demo(directory: Path) -> Path:
    if directory.exists() and any(directory.iterdir()):
        raise EvalError(f"{directory} is not empty; choose an empty directory")
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    samples: list[Sample] = []
    index = 0
    for label, color in MOCK_COLORS.items():
        for source in range(4):
            source_id = f"source-{label.lower()}-{source + 1}"
            for crop in range(2):
                index += 1
                image = Image.new("RGB", (128, 96), color)
                draw = ImageDraw.Draw(image)
                left = 24 + source * 4
                if crop == 0:
                    draw.rounded_rectangle((left, 16, 100, 80), radius=8, fill=(245, 245, 245))
                else:
                    draw.ellipse((left, 16, 104, 80), fill=(245, 245, 245))
                draw.text((54, 42), label, fill=(20, 20, 20))
                image.putpixel((127, 95), (index, 30, 60))
                sample_id = f"image-{index:03d}"
                path = images / f"{sample_id}.png"
                image.save(path, format="PNG", optimize=True)
                samples.append(
                    Sample(
                        id=sample_id,
                        path=f"images/{sample_id}.png",
                        source_photo=source_id,
                        label=label,
                        sha256=digest(path.read_bytes()),
                    )
                )
    manifest = directory / "manifest.json"
    atomic_write(
        manifest,
        json.dumps(
            {
                "version": 1,
                "seed": 42,
                "dev_fraction": 0.5,
                "description": "Generated synthetic cards; no photographs.",
                "license": "MIT",
                "samples": [asdict(sample) for sample in samples],
            },
            indent=2,
        )
        + "\n",
    )
    atomic_write(directory / "policy.toml", POLICY)
    atomic_write(directory / "prompt_v1.txt", V1)
    atomic_write(directory / "prompt_v2.txt", V2)
    atomic_write(directory / "config.toml", DEMO_CONFIG)
    return directory / "config.toml"
