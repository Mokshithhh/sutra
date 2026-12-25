# Sutra - trust-first supply-chain control tower
# On Windows without GNU make, use: .\make.ps1 <target>

ifeq ($(OS),Windows_NT)
	PY := .venv/Scripts/python
else
	PY := .venv/bin/python
endif
PROFILE ?= full

.PHONY: help setup data data-sample dq pipeline train risk agent chat whatif docs test lint format clean all ui api

help:  ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup:  ## Create venv and install dependencies
	python -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:  ## Phase 1: generate synthetic data (PROFILE=full|sample)
	$(PY) -m sutra.data_gen.generate --profile $(PROFILE)

data-sample:  ## Generate the small CI sample
	$(PY) -m sutra.data_gen.generate --profile sample

dq:  ## Phase 3: DQ agent - profile, fix/quarantine, trust score, eval vs ground truth
	$(PY) -m sutra.dq.run

pipeline:  ## Phase 2: dbt build bronze -> silver -> gold (+ tests, docs)
	$(PY) -m sutra.pipeline.run

train:  ## Phase 4: backtest baseline vs LightGBM A/B, final fit, SHAP
	$(PY) -m sutra.forecasting.backtest

risk:  ## Phase 5: risk engine + OR-Tools options for top alerts
	$(PY) -m sutra.risk.run

agent:  ## Phase 6: agent triages top alerts (pauses for human approval)
	$(PY) -m sutra.agent.run --top 10

chat:  ## Phase 6: ask a question, e.g. make chat Q="worst supplier"
	$(PY) -m sutra.agent.chat "$(Q)"

whatif:  ## Phase 7: what-if scenarios (reorder-point vs Sutra, Monte-Carlo)
	$(PY) -m sutra.simulate.whatif --all

docs:  ## Serve dbt docs on http://localhost:8080
	cd dbt && DBT_PROFILES_DIR=. ../$(PY) -m dbt.cli.main docs serve --port 8080

test:  ## Run pytest
	$(PY) -m pytest

lint:  ## Run ruff
	$(PY) -m ruff check src tests app
	$(PY) -m ruff format --check src tests app

format:  ## Auto-format with ruff
	$(PY) -m ruff check --fix src tests app
	$(PY) -m ruff format src tests app

clean:  ## Remove generated data and artifacts
	rm -rf data/raw data/artifacts data/*.duckdb data/*.json dbt/target

ui:  ## Phase 8: launch the Streamlit control-tower dashboard
	$(PY) -m streamlit run app/dashboard.py

api:  ## Phase 9: launch the FastAPI service
	$(PY) -m uvicorn app.api:app --reload --host 127.0.0.1 --port 8000

all: data dq pipeline train risk agent whatif test  ## Full pipeline end to end
