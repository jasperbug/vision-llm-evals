PYTHON ?= python3

.PHONY: install test lint demo check clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

demo:
	$(PYTHON) -m vision_llm_evals demo --out outputs/demo

check: lint test

clean:
	rm -rf outputs .pytest_cache .ruff_cache
