# Sutra — Trust-First Agentic Supply-Chain Control Tower

Sutra is an end-to-end synthetic FMCG and quick-commerce control tower for Indian dark stores. It profiles and cleans data, builds a dbt medallion warehouse, forecasts demand, explains risk, proposes constrained recovery actions, pauses at a human approval gate, and supports exploratory what-if simulation.

All data and results are synthetic. No real customers or supplier records are used.

## Project status

**Complete:** all 10 implementation phases are present in this repository.

| Phase | Deliverable | Status |
|---|---|---|
| 1 | Synthetic Indian supply-chain data generator | Complete |
| 2 | dbt bronze/silver/gold warehouse and tests | Complete |
| 3 | DQ profiling, remediation policy and evaluation | Complete |
| 4 | Leakage-safe backtesting, LightGBM A/B, SHAP explanations | Complete |
| 5 | Stockout/wastage risk and OR-Tools action options | Complete |
| 6 | Guarded SQL chat and approval-gated LangGraph agent | Complete |
| 7 | Monte-Carlo what-if scenarios and BAU comparison | Complete |
| 8 | Streamlit operations dashboard | Complete |
| 9 | FastAPI read/decision service | Complete |
| 10 | Reproducible setup, reports and project documentation | Complete |

## Architecture

```mermaid
flowchart LR
    G[Synthetic generators] --> R[Raw landing]
    R --> D[DQ agent]
    D -->|clean| B[dbt bronze]
    B --> S[dbt silver]
    S --> O[dbt gold]
    O --> F[Forecasting + SHAP]
    O --> E[Risk engine]
    F --> E
    E --> X[OR-Tools options]
    X --> A[LangGraph agent]
    A -->|approve/reject| U[(Audit + action store)]
    O --> C[Guarded SQL chat]
    R --> W[What-if Monte Carlo]
```

## Key safeguards

- The DQ agent uses a measured remediation policy and evaluates precision/recall against generated ground truth.
- Forecast features are horizon-anchored and censor stockout observations before rolling calculations.
- SQL chat accepts only read-only `gold`-schema SELECTs with automatic limits.
- The agent never executes directly: a named human must approve a stored option rank.
- Re-running an approval or executing it twice is rejected.
- Audit records are append-only and preserve inputs, outputs, model name and decision context.

## Setup

Requires Python 3.11+.

### Windows PowerShell

```powershell
.\make.ps1 setup
```

### Linux/macOS or Git Bash

```bash
make setup
```

## Run the full project

```powershell
.\make.ps1 data
.\make.ps1 dq
.\make.ps1 pipeline
.\make.ps1 train
.\make.ps1 risk
.\make.ps1 agent
.\make.ps1 whatif
.\make.ps1 test
```

For a faster local/directory-only test profile:

```powershell
.\make.ps1 data-sample
.\make.ps1 test
```

A Unix Makefile is also included:

```bash
make all       # full end-to-end pipeline
make test
make ui        # Streamlit at http://localhost:8501
make api       # FastAPI at http://127.0.0.1:8000
```

## Dashboards and APIs

```powershell
.\make.ps1 ui
.\make.ps1 api
```

The Streamlit dashboard displays model, risk and what-if reports and operational approval status.
The FastAPI service exposes health, alert, chat and report endpoints, including:

- `GET /health`
- `GET /alerts`
- `GET /alerts/{alert_id}`
- `POST /alerts/{alert_id}/approve`
- `POST /alerts/{alert_id}/reject`
- `POST /chat`
- `GET /reports/risk`
- `GET /reports/forecast`
- `GET /reports/whatif`

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## CLI examples

```bash
make chat Q="Which Mumbai stores will stock out of milk this weekend?"
make chat Q="worst supplier"
make chat Q="fill rate by city"

python -m sutra.agent.run --approve AL-XXXXX --option 1 --approver "Priya (Ops)"
python -m sutra.agent.run --reject AL-XXXXX --approver "Priya (Ops)" --reason "Already handled"
```

## Generated outputs

- `data/raw/` — bronze source tables
- `data/dq_ground_truth.json` — injected DQ issue keys
- `data/sutra.duckdb` — dbt warehouse
- `data/artifacts/` — forecast models and simulation truths
- `data/sutra_ops.sqlite` — alerts, decisions and append-only audit trail
- `reports/` — Markdown and JSON metrics, what-if reports and figures
- `dbt/target/` — dbt manifest, catalog and docs

## Testing and quality

```powershell
.\make.ps1 test
.\make.ps1 lint
```

The test suite covers synthetic data generation, DQ detection/remediation, dbt models, forecasting leakage, SHAP explanations, optimisation constraints, what-if simulation, SQL guardrails, approval gates and audit behavior.
