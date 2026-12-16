# Sutra — trust-first agentic supply-chain control tower

> A control tower that cleans its own data, understands Indian festivals and monsoons,
> explains every alert, and never acts without human approval.

**Status:** under construction. Phase 1 (synthetic data generator) is done. The full README with
architecture, impact numbers and quickstart arrives in Phase 10.

## Phase 1 quickstart

```bash
make setup                 # or on Windows: .\make.ps1 setup
make data                  # 2 years x 30 dark stores x 150 SKUs (~1 min)
make dq                    # DQ agent: fix/quarantine, trust score, precision/recall (~1.5 min)
make pipeline              # dbt build: bronze -> silver -> gold + 66 tests + docs (~1 min)
make data-sample           # small CI profile (~1 s)
make train                 # backtest + LightGBM A/B + SHAP (~15 min)
make risk                  # risk engine + OR-Tools action options (~10 s)
make agent                 # agent triages top alerts; pauses for human approval
make chat Q="Which Mumbai stores will stock out of milk this weekend?"
make whatif                # what-if scenarios: reorder-point vs Sutra (reports/whatif_scenarios.md)
make test
```

Outputs land in `data/raw/` (bronze source files), `data/dq_ground_truth.json` (every injected
data-quality issue) and `data/artifacts/sim_truth.npz` (latent true demand, used only for evaluation).
All results are produced from **synthetic data**.
