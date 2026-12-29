# vision-llm-evals

[![CI](https://github.com/jasperbug/vision-llm-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/jasperbug/vision-llm-evals/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An evaluation harness for comparing image classifiers and multimodal language models. It measures both what a model recognizes and what your application would do with that answer.

Two different labels can lead to the same action, and some mistakes are much worse than others. This project keeps classification separate from the decision policy, so you can see whether a new model or prompt improves the decisions your application makes.

The bundled example sorts household plastics:

| Material | Action |
|---|---|
| PE, PP, PS | Pyrolysis |
| PVC | Reject |
| PET | Bottle recycling |
| Unknown or low confidence | Manual review |

The policy is configurable, so you can use the same pipeline for other single-label classification tasks.

## Architecture

```mermaid
flowchart LR
    A[Images and SHA-256 manifest] --> B[Verify images]
    B --> C[Split dev/test by source photo]
    C --> D[Evaluation runner]
    P[Versioned prompts] --> D
    D --> E[OpenAI / Gemini / HTTP / ONNX / Mock]
    E --> F[Validate structured predictions]
    F --> G[Append-only run journal]
    L[Shared budget and request limits] --> D
    G --> H[Apply decision policy]
    H --> I[Markdown, CSV, and JSON reports]
```

## Features

- **Multiple providers:** OpenAI Responses API with strict JSON-schema Structured Outputs, Gemini with structured JSON output, a generic HTTP classifier, local ONNX models, and a deterministic offline mock.
- **Prompt comparisons:** Run every prompt version on the same images and compare each variant with a paired bootstrap.
- **Resumable runs:** Save each attempt to disk, retry transient failures with exponential backoff, and resume without repeating completed work.
- **Budget controls:** Set one dollar budget and an optional request limit shared by all models and prompts, including retries.
- **Reproducible data checks:** Verify image hashes before sending requests and refuse to resume if the dataset, prompt, model configuration, or policy has changed.
- **Uncertainty estimates:** Wilson intervals and bootstrap intervals that resample whole source photos.
- **Cost and latency:** Record token usage, estimated spending, mean latency, and p50/p95 latency.
- **Reports:** Export Markdown, summary CSV, per-image CSV, and JSON.

## Quick start

Requires Python 3.11 or later on Linux or macOS.

```bash
git clone https://github.com/jasperbug/vision-llm-evals.git
cd vision-llm-evals
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
vision-llm-evals demo
```

The demo runs entirely offline and doesn't need an API key. It compares two simulated models and two prompts on a development split, prints a report, and writes these files to `outputs/demo`:

| File | Contents |
|---|---|
| `journal.jsonl` | Run configuration, individual attempts, costs, and predictions |
| `report.md` | Readable comparison tables |
| `summary.csv` | One row per model and prompt |
| `predictions.csv` | One row per image, model, and prompt, including pending images |
| `report.json` | Full metrics, confidence intervals, and confusion matrices |

Running `vision-llm-evals demo` again reuses the saved results. Pass another output directory to start a new run:

```bash
vision-llm-evals demo --out outputs/demo-2
```

The demo contains 40 generated images: five materials, four source images per material, and two variants of each source. They were created by [the demo generator](src/vision_llm_evals/demo.py) and are covered by this project's MIT license. The mock classifier reads the background color of these images and introduces simulated errors. **Demo scores only demonstrate the pipeline; they are not measurements of a real model.** Use your own representative images to evaluate actual models.

## Run with OpenAI or Gemini

Edit [examples/cloud.toml](examples/cloud.toml) to replace `YOUR_OPENAI_MODEL` and `YOUR_GEMINI_MODEL` with vision-capable models that support structured outputs. Update the token prices to match your providers' current pricing; the values in the example are placeholders. Delete a `[[models]]` section if you only want to use one provider.

Export your keys in the shell:

```bash
export OPENAI_API_KEY="your-openai-key"
export GEMINI_API_KEY="your-gemini-key"
```

Alternatively, copy `.env.example` to `.env`, fill it in, and pass `--env-file .env` to the `run` command. Environment files aren't loaded automatically, and existing environment variables take precedence.

```bash
# Verify data and inspect the maximum estimated cost without calling an API.
vision-llm-evals validate --config examples/cloud.toml
vision-llm-evals run --config examples/cloud.toml --out outputs/dev-run --dry-run

# Run on the development split.
vision-llm-evals run --config examples/cloud.toml --out outputs/dev-run \
  --budget-usd 2 --max-requests 200

# Repeat the same command to resume.
vision-llm-evals run --config examples/cloud.toml --out outputs/dev-run \
  --budget-usd 2 --max-requests 200

# Evaluate the final choice on held-out images in a separate run.
vision-llm-evals run --config examples/cloud.toml --out outputs/test-run \
  --split test --budget-usd 2

# Regenerate a report offline.
vision-llm-evals report --out outputs/dev-run
```

The CLI exits with 0 on completion, 2 on invalid input or configuration, 3 if a run stops early or has provider errors, and 130 if interrupted. Stopping early still produces a report. The budget and request limit are cumulative across all passes of the same run; raise them to continue a stopped run.

Live evaluations send images to the configured provider. Only use images you're allowed to send there.

## Local models

[examples/local.toml](examples/local.toml) configures a generic HTTP classifier:

```bash
export VISION_HTTP_URL="http://localhost:8000/classify"
vision-llm-evals run --config examples/local.toml --out outputs/local-run
```

The harness sends a POST request containing `model`, `prompt`, `image_url` (a PNG data URL), and the JSON `schema`. Your server returns:

```json
{"label": "PP", "confidence": 0.91}
```

Set `cost_per_request_usd` if each call has a cost, and set `api_key_env` to send an optional bearer token. Remote endpoints must use HTTPS.

For ONNX, install the optional dependencies with `python -m pip install -e ".[onnx]"` and uncomment the ONNX section in `examples/local.toml`. The adapter expects a single image input and a first output containing either logits or probabilities. Output indices follow the order of labels in the policy file. You can map a public vision model, such as CircularNet, to these labels yourself. ONNX models don't use prompts, so each one runs only once per image.

## Use your own dataset

Create a CSV with the columns `id`, `path`, `source_photo`, and `label`:

```csv
id,path,source_photo,label
image-001,images/001-a.jpg,photo-001,PP
image-002,images/001-b.jpg,photo-001,PP
image-003,images/002.jpg,photo-002,PVC
```

Image paths are relative to the CSV file. Give every crop or variant of the same original photo the same `source_photo`. Then generate a manifest:

```bash
vision-llm-evals manifest \
  --csv data/labels.csv \
  --output data/manifest.json \
  --policy src/vision_llm_evals/demo_data/policy.toml \
  --seed 42 --dev-fraction 0.5
```

Point `run.dataset` in your configuration at the new manifest. All paths in a configuration file are relative to that file.

To evaluate another domain, edit a copy of [the policy](src/vision_llm_evals/demo_data/policy.toml) and write matching prompts. A policy maps each label to an action, sets a confidence threshold for manual review, and lists critical errors. In the example, routing PVC to pyrolysis is a critical error.

## Metrics

| Metric | Meaning |
|---|---|
| Label accuracy | Fraction of images whose predicted label exactly matches the ground truth. |
| Policy accuracy | Fraction of images whose resulting action matches the action for the ground-truth label. |
| Macro F1 | Unweighted average of per-label F1 over labels that appear as ground truth or predictions. |
| Review rate | Fraction of images sent to manual review, including failures. |
| Critical errors | Number of critical policy violations, reported over the images belonging to labels that have critical rules. |
| Wilson 95% | Wilson score interval, treating each image as an independent observation. |
| Cluster bootstrap 95% | Percentile bootstrap interval obtained by resampling whole source-photo groups. |
| Paired difference | Difference in policy accuracy from the first configured variant, with both variants resampled on the same groups. |

The JSON report also includes selective accuracy (policy accuracy among automated decisions), automation rate, and per-class precision, recall, and F1.

Every variant is scored on the same set of images: those completed by all variants in the run. If a run stops early, this avoids comparing one model on easy images with another on a different subset. Invalid responses, refusals, and provider errors count as incorrect and go to manual review. Pending images are excluded.

Wilson intervals are easy to interpret but can be too narrow when several images come from the same photo. Prefer the cluster intervals in that case. Confidence reported by a language model is self-reported and shouldn't be assumed to be calibrated.

Cost includes retries and previous resumed passes. The estimated portion of cost covers attempts whose actual usage wasn't available. Latency is measured for each request attempt and excludes time spent waiting between retries.

## Design notes

### Structured outputs and policy separation

Models return only a label and a confidence. OpenAI requests use the Responses API with `text.format.type = "json_schema"` and `strict = true`, and the same schema is sent to Gemini. Every response, including responses from local models, is validated again locally. Requests disable OpenAI response storage with `store = false`.

Routing decisions happen after classification in deterministic code. Changing the policy doesn't require asking a model to reinterpret business rules, and the policy remains the same across providers. Ground-truth labels, sample identifiers, and filenames are never sent to a model.

### Budget caps, retries, and resuming

Before each attempt, the runner writes a reservation to the journal. For token-based providers, the reservation is calculated from `max_input_tokens`, `max_output_tokens`, and the configured prices. After the response, the reservation is replaced with the cost calculated from reported usage. Gemini thinking tokens are billed as output. OpenAI output-token counts already include reasoning tokens.

The output limit is sent with each request. The input limit is an estimate you choose: set it high enough to cover text and image tokens for your provider. If actual usage exceeds the remaining budget, the runner records the cost and stops. This is a client-side control, so use your provider's billing limits as well.

Timeouts and connection failures are retried, as are HTTP 408, 429, and 5xx responses. If a failed request may have been processed, its full reservation remains counted. Refusals and invalid model outputs are saved as results and aren't silently regenerated. Provider errors are retried when you resume.

A file lock prevents two processes from writing to the same run. If the process crashes while writing the last journal line, resuming discards that incomplete line. Any reservation without a recorded settlement remains charged to the budget.

### Splits that prevent leakage

The splitter groups images by `source_photo` and merges groups that contain identical decoded image pixels. It then assigns groups to development and test splits, stratifying by each group's most common label. Use the development split to tune prompts and confidence thresholds, and run the test split after you've settled on a configuration.

This detects shared source identifiers and exact duplicates. It doesn't detect near-duplicates such as different photographs of the same object, so assign those the same `source_photo` yourself.

### Reproducibility

The manifest stores a SHA-256 hash for every image. Each run fingerprints the dataset, split, policy, prompt contents, and model settings, including the hash of an ONNX model file. Bootstrap sampling uses a fixed seed. Images are normalized, resized to at most 1024 pixels on the longest side, and stripped of metadata before inference.

These checks make the evaluation inputs reproducible. Hosted models can still return different answers to the same request.

Run the offline checks with:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

The same commands are available through `make demo` and `make check`.

## Project layout

```text
src/vision_llm_evals/   Core runner, providers, manifest/splitting, policy & metrics, CLI
examples/               Sample cloud (OpenAI/Gemini) and local (HTTP/ONNX) TOML configs
tests/                  Offline test suite (102 tests)
Makefile                Shortcuts for lint, test, and offline demo
```

## Author

Built by [Jasper Tsai](https://github.com/jasperbug) ([LinkedIn](https://www.linkedin.com/in/jasper850903)).

## License

[MIT](LICENSE)
