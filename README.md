# connection-bot-impact

Reproducible pilot planning for chatbot impact on AHT.

Current default analysis scope combines queue-level AHT for prefixes:
`Q 2000`, `Q 2002`, and `Q 2004`.

For each agent-day, the script computes a **contact-weighted combined AHT** across
selected queues, then runs power calculations for an **agent-randomized pre/post
DiD design**.

The default DiD outputs now use a **simulation-backed panel resampling check**
that preserves the observed agent/date structure and missingness. The older
closed-form change-score approximation is still written separately for comparison.

## Project setup (uv)

```bash
uv sync
```

This installs dependencies from `pyproject.toml` into `.venv`.

## Run the analysis + randomization

```bash
uv run python pilot_power_randomization.py \
  --agent-detail "Agent Detail .xlsx" \
  --queue-prefixes "Q 2000,Q 2002,Q 2004" \
  --seniority "Res Seniority 03 18 2026.xlsx" \
  --n-treatment 30 \
  --n-control 30 \
  --seed 42 \
  --output-dir outputs
```

Useful flags:

- `--outcome-weighting equal_agent_day|contact_weighted`
- `--power-primary-method simulation|analytic`
- `--simulations 2000`
- `--simulation-max-pilot-days 60`

## Key outputs

- `outputs/queue_level_baseline.csv` — extracted queue-level rows (Q2000/Q2002/Q2004)
- `outputs/agent_day_baseline.csv` — contact-weighted combined AHT per agent-day
- `outputs/queue_mix_summary.csv` — contacts and weighted AHT by queue prefix
- `outputs/pilot_assignment_30_30.csv` — treatment/control assignment
- `outputs/pilot_holdout.csv` — extra agent(s) not selected for 30/30
- `outputs/power_required_days_did.csv` — primary DiD pilot-length table
- `outputs/power_required_days_post_only.csv` — post-only power table
- `outputs/power_mde_did.csv` — primary DiD MDE table
- `outputs/power_required_days_did_analytic.csv` — analytic DiD approximation
- `outputs/power_mde_did_analytic.csv` — analytic DiD MDE table
- `outputs/power_required_days_did_simulation.csv` — simulation-backed DiD table
- `outputs/power_mde_did_simulation.csv` — simulation-backed DiD MDE table
- `outputs/power_simulation_diagnostics.csv` — simulation validity diagnostics
- `outputs/power_methodology_summary.md` — design assumptions and headline interpretation
- `outputs/summary.json` — run metadata and baseline stats
