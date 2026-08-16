.DEFAULT_GOAL := help
.PHONY: help install test lint format typecheck demo clean

PYTHON ?= python3
VENV   := .venv
BIN    := $(VENV)/bin
RUNS   := runs

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)

install: $(BIN)/python ## Create a venv and install the package with dev extras
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -e ".[dev]"

test: ## Run the test suite (offline, no API keys required)
	$(BIN)/python -m pytest

lint: ## Run ruff lint + format check and mypy
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy

format: ## Apply ruff autofixes and formatting
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

typecheck: ## Run mypy only
	$(BIN)/mypy

demo: ## Run the offline A/B prompt regression demo (no API keys)
	@mkdir -p $(RUNS)
	@echo "→ baseline: prompt v1"
	@$(BIN)/llm-eval run examples/suites/support_qa_v1.yaml --out $(RUNS)/v1.json
	@echo
	@echo "→ candidate: prompt v2"
	@$(BIN)/llm-eval run examples/suites/support_qa_v2.yaml --out $(RUNS)/v2.json
	@echo
	@echo "→ regression diff (exit code 1 here is the point: the gate caught it)"
	@$(BIN)/llm-eval diff $(RUNS)/v1.json $(RUNS)/v2.json \
		--html $(RUNS)/diff.html --out $(RUNS)/diff.json || true
	@echo
	@echo "HTML report written to $(RUNS)/diff.html"

clean: ## Remove build, cache, and run artifacts
	rm -rf $(RUNS) .pytest_cache .mypy_cache .ruff_cache dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} +
