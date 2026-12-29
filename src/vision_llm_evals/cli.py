from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path

from . import __version__
from .config import load_config
from .dataset import create_manifest
from .demo import bundled_demo
from .policy import load_policy
from .report import write_report
from .runner import Runner, check_identity, read_journal, run_lock
from .util import EvalError


def load_env(path: Path) -> None:
    """Read simple KEY=VALUE entries without executing shell syntax."""
    if not path.is_file():
        raise EvalError(f"Environment file not found: {path}")
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise EvalError(f"Invalid environment entry at line {line_number}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision-llm-evals",
        description="Evaluate image classifiers and multimodal models against a decision policy.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Run the bundled offline demo")
    demo.add_argument("--out", type=Path, default=Path("outputs/demo"))

    validate = commands.add_parser("validate", help="Verify a dataset and show its splits")
    validate.add_argument("--config", type=Path, required=True)

    manifest = commands.add_parser("manifest", help="Create a hashed dataset manifest from CSV")
    manifest.add_argument("--csv", type=Path, required=True)
    manifest.add_argument("--output", type=Path, required=True)
    manifest.add_argument("--policy", type=Path, required=True)
    manifest.add_argument("--seed", type=int, default=42)
    manifest.add_argument("--dev-fraction", type=float, default=0.5)

    run = commands.add_parser("run", help="Start or resume an evaluation")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--split", choices=["dev", "test", "all"])
    run.add_argument("--budget-usd", type=float)
    run.add_argument("--max-requests", type=int)
    run.add_argument("--env-file", type=Path)
    run.add_argument(
        "--dry-run", action="store_true", help="Validate and estimate without API calls"
    )

    report = commands.add_parser("report", help="Regenerate reports from a saved run")
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--bootstrap-samples", type=int)
    report.add_argument("--seed", type=int)
    return parser


def execute(args: argparse.Namespace) -> int:
    if args.command == "demo":
        config = load_config(bundled_demo() / "config.toml")
        Runner(config, args.out).run()
        with run_lock(args.out):
            print(write_report(args.out))
        return 0
    if args.command == "manifest":
        dataset = create_manifest(
            args.csv, args.output, load_policy(args.policy), args.seed, args.dev_fraction
        )
        print(f"Created {dataset.path.name}: {len(dataset.samples)} images")
        print(f"Dataset SHA-256: {dataset.fingerprint}")
        return 0
    if args.command == "report":
        if not (args.out / "journal.jsonl").is_file():
            raise EvalError(f"No run journal in {args.out}")
        with run_lock(args.out):
            print(write_report(args.out, bootstrap_samples=args.bootstrap_samples, seed=args.seed))
        return 0

    config = load_config(args.config)
    dataset = config.dataset
    if args.command == "validate":
        print(
            f"Verified {len(dataset.samples)} images in {len(set(dataset.groups.values()))} groups"
        )
        print(f"Dataset SHA-256: {dataset.fingerprint}")
        for split in ("dev", "test"):
            samples = [s for s in dataset.samples if dataset.splits[s.id] == split]
            counts = Counter(s.label for s in samples)
            labels = ", ".join(f"{label}={counts[label]}" for label in sorted(counts))
            print(f"{split}: {len(samples)} images ({labels})")
        return 0

    if args.split:
        config.split = args.split
    samples = dataset.select(config.split, config.limit)
    if args.env_file:
        load_env(args.env_file)

    journal = args.out / "journal.jsonl"
    if args.dry_run:
        planned = len(samples) * len(config.variants())
        pending = [(m, p) for _ in samples for m, p in config.variants()]
        spent = 0.0
        if journal.exists():
            state = read_journal(args.out)
            check_identity(state, config)
            spent = state.spent
            pending = [
                (m, p)
                for sample in samples
                for m, p in config.variants()
                if (result := state.results.get((m.name, p.version, sample.id))) is None
                or result["status"] == "error"
            ]
        first = sum(m.reservation() for m, _ in pending)
        print(f"Verified dataset: {dataset.fingerprint}")
        print(f"Split: {config.split}; images: {len(samples)}; variants: {len(config.variants())}")
        print(f"Planned evaluations: {planned}; pending: {len(pending)}")
        print(f"Previously recorded cost: USD {spent:.6f}")
        print(f"Reserved cost for one attempt per pending evaluation: USD {first:.6f}")
        print(
            "Reserved cost if every pending evaluation uses all attempts: "
            f"USD {first * config.retry.max_attempts:.6f}"
        )
        return 0

    runner = Runner(config, args.out, args.budget_usd, args.max_requests)
    interrupted = False
    try:
        runner.run()
    except KeyboardInterrupt:
        interrupted = True
    if not journal.exists():
        return 130 if interrupted else 2
    with run_lock(args.out):
        write_report(args.out)
        state = read_journal(args.out)
    status = state.stop_reason or "interrupted"
    print(f"Status: {status}; recorded cost: USD {state.spent:.6f}")
    print(f"Report: {args.out / 'report.md'}")
    if interrupted:
        return 130
    return 0 if status == "complete" else 3


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except (ValueError, OSError) as exc:
        message = str(exc) or type(exc).__name__
        print(f"error: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
