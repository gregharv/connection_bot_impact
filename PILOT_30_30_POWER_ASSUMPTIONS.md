# Chatbot Pilot Power Assumptions

## What this project is powering

This repository is now explicitly set up for an **agent-randomized** pilot where:

- agents are assigned to treatment or control
- the primary outcome is **combined agent-day AHT**
- the estimand is the difference between each agent's **post-period mean AHT** and
  **pre-period mean AHT**, compared across treatment and control

Within each agent-day, queue rows from `Q 2000`, `Q 2002`, and `Q 2004` are first
collapsed into one **contact-weighted** AHT. By default, the power analysis then
uses **equal weighting across observed agent-days within each agent** when forming
pre/post agent means.

## Methodology

The script now writes two DiD views:

1. `power_required_days_did_simulation.csv`
   Primary method. Resamples the observed agent-date panel with replacement,
   preserves the observed missingness pattern, and evaluates repeated randomized
   pre/post change tests.
2. `power_required_days_did_analytic.csv`
   Fast approximation using a closed-form change-score variance formula on daily
   agent means.

The legacy aliases:

- `power_required_days_did.csv`
- `power_mde_did.csv`

point to the selected primary method. The default primary method is
`simulation`.

## Current baseline used by default

From `Agent Detail .xlsx` filtered to queue prefixes `Q 2000`, `Q 2002`, `Q 2004`,
then aggregated to combined agent-day AHT:

- Queue-level rows extracted: **1,455**
- Aggregated agent-day rows used for power: **718**
- Agents: **60**
- Baseline dates: **13**
- Unweighted mean agent-day AHT: **476.49 sec**
- Contact-weighted mean agent-day AHT: **448.02 sec**
- Avg combined inbound contacts per agent-day: **38.92**
- Within-agent day-to-day variance of daily means: **8757.46**
- Two-way residual variance after agent/date demeaning: **6828.10**

## Headline 30/30 results

With `30` treatment and `30` control agents, `alpha = 0.05`, `power = 0.80`, and
`13` baseline days:

### Simulation-backed required pilot days

| Target reduction | Effect (sec) | Required pilot days |
|---|---:|---:|
| 5.0% | 23.82 | **15** |
| 7.5% | 35.74 | **5** |
| 10.0% | 47.65 | **3** |
| 15.0% | 71.47 | **1** |

### Analytic approximation

| Target reduction | Effect (sec) | Required pilot days |
|---|---:|---:|
| 5.0% | 23.82 | **22** |
| 7.5% | 35.74 | **5** |
| 10.0% | 47.65 | **3** |
| 15.0% | 71.47 | **1** |

### MDE at fixed pilot lengths, 30/30

| Pilot days | Simulation MDE (sec) | Analytic MDE (sec) |
|---|---:|---:|
| 5 | 32.79 | 35.62 |
| 7 | 29.55 | 31.74 |
| 10 | 27.17 | 28.47 |
| 14 | 24.07 | 26.07 |
| 20 | 22.38 | 24.12 |
| 30 | 20.60 | 22.48 |

## Interpretation

- This project now makes sense for power analysis **if** the real pilot is
  truly randomized at the `agent` level and judged on **agent-level pre/post AHT change**.
- The simulation-backed table should be treated as the main planning artifact.
- The analytic table is still useful as a quick approximation and a cross-check.
- If the true KPI is overall queue/contact-level AHT rather than agent-level
  change, the current design is not the right target.

## Reproduce

```bash
uv sync
uv run python pilot_power_randomization.py \
  --agent-detail "Agent Detail .xlsx" \
  --queue-prefixes "Q 2000,Q 2002,Q 2004" \
  --seniority "Res Seniority 03 18 2026.xlsx" \
  --n-treatment 30 \
  --n-control 30 \
  --seed 42 \
  --output-dir outputs_q2000_q2002_q2004
```

Primary files to inspect after a run:

- `outputs_q2000_q2002_q2004/power_methodology_summary.md`
- `outputs_q2000_q2002_q2004/power_required_days_did.csv`
- `outputs_q2000_q2002_q2004/power_required_days_did_analytic.csv`
- `outputs_q2000_q2002_q2004/power_required_days_did_simulation.csv`
- `outputs_q2000_q2002_q2004/power_mde_did.csv`
- `outputs_q2000_q2002_q2004/summary.json`
