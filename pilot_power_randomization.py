#!/usr/bin/env python3
"""
Reproducible pilot setup for chatbot AHT experiment.

What this script does:
1) Parse selected queue rows from "Agent Detail .xlsx"
   (default prefixes: "Q 2000", "Q 2002", "Q 2004")
2) Build one combined agent-day AHT (contact-weighted across selected queues)
3) Compute power-analysis inputs and diagnostics for agent-level DiD
4) Run both:
   - an analytic change-score approximation
   - a simulation-backed power check using the observed panel structure
4) Build a random 30/30 split while accounting for tenure from
   "Res Seniority 03 18 2026.xlsx" (stratified randomization)
5) Save outputs for reuse with future data refreshes

Run example (with project-managed dependencies):
uv run python pilot_power_randomization.py \
  --agent-detail "Agent Detail .xlsx" \
  --queue-prefixes "Q 2000,Q 2002,Q 2004" \
  --seniority "Res Seniority 03 18 2026.xlsx" \
  --n-treatment 30 --n-control 30 --seed 42 --output-dir outputs
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
from pathlib import Path
from statistics import NormalDist
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


DAY_NAMES = {
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
}


def normalize_name(name: str) -> Tuple[str, str]:
    """Return (last_name_normalized, first_name_normalized)."""
    name = " ".join(str(name).strip().split())
    if "," in name:
        last, rest = [p.strip() for p in name.split(",", 1)]
    else:
        parts = name.split()
        last = parts[-1] if parts else ""
        rest = " ".join(parts[:-1])

    first = rest.split()[0] if rest else ""

    def clean(x: str) -> str:
        return re.sub(r"[^a-z]", "", x.lower())

    return clean(last), clean(first)


def normalize_full_key(name: str) -> str:
    last, first = normalize_name(name)
    return f"{last},{first}"


def parse_agent_header(value: str) -> Tuple[Optional[str], str]:
    """Parse 'Agent: 2059  LastName, FirstName' -> ('2059', ' LastName, FirstName')."""
    text = str(value).replace("Agent:", "").strip()
    m = re.match(r"^(\d+)\s+(.*)$", text)
    if m:
        return m.group(1), m.group(2).strip()
    return None, text


def parse_agent_detail(path: str, queue_prefixes: List[str]) -> pd.DataFrame:
    """
    Parse queue-level agent-day AHT rows for selected queue prefixes.

    The export is structured as:
      Day header row (e.g., Monday, date) -> queue rows -> day total row.

    We capture queue rows where column A starts with any prefix in queue_prefixes,
    e.g. "Q 2000", "Q 2002", "Q 2004".
    """
    raw = pd.read_excel(path, header=None)

    selected_prefixes = [p.strip() for p in queue_prefixes if p.strip()]
    if not selected_prefixes:
        raise ValueError("queue_prefixes is empty")

    current_agent_id: Optional[str] = None
    current_agent_name: Optional[str] = None
    current_day_name: Optional[str] = None
    current_date: Optional[pd.Timestamp] = None
    rows: List[dict] = []

    for _, r in raw.iterrows():
        c0 = r[0]

        if isinstance(c0, str) and c0.startswith("Agent:"):
            current_agent_id, current_agent_name = parse_agent_header(c0)
            current_day_name = None
            current_date = None
            continue

        # Day context row (non-total row has non-numeric inbound)
        if c0 in DAY_NAMES:
            inbound = r[2]
            dt = pd.to_datetime(str(r[1]), errors="coerce")

            is_day_header = pd.isna(inbound) or isinstance(inbound, str)
            if is_day_header and not pd.isna(dt):
                current_day_name = str(c0)
                current_date = pd.Timestamp(dt).normalize()
            continue

        if not isinstance(c0, str):
            continue

        queue_label = c0.strip()
        if not any(queue_label.startswith(prefix) for prefix in selected_prefixes):
            continue

        if current_date is None or current_day_name is None:
            continue

        inbound = r[2]
        aht = r[8]
        is_valid = (
            isinstance(inbound, (int, float, np.integer, np.floating))
            and not pd.isna(inbound)
            and isinstance(aht, str)
            and bool(re.match(r"^\d{2}:\d{2}:\d{2}$", aht))
        )
        if not is_valid:
            continue

        aht_sec = pd.to_timedelta(aht).total_seconds()
        rows.append(
            {
                "agent_id": current_agent_id,
                "agent_name": current_agent_name,
                "agent_key": f"{current_agent_id or 'NA'}|{current_agent_name or 'NA'}",
                "queue_name": queue_label,
                "queue_prefix": next(
                    (
                        prefix
                        for prefix in selected_prefixes
                        if queue_label.startswith(prefix)
                    ),
                    "",
                ),
                "date": current_date,
                "day_name": current_day_name,
                "inbound_contacts": int(inbound),
                "aht": aht,
                "aht_sec": float(aht_sec),
            }
        )

    out = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["agent_key", "date", "queue_name"])
        .copy()
    )
    out = out.sort_values(["agent_name", "date", "queue_name"]).reset_index(drop=True)
    return out


def aggregate_queue_rows_to_agent_day(queue_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse selected queue rows into one contact-weighted agent-day AHT.

    For each agent-date:
      AHT_combined = sum(inbound_q * AHT_q) / sum(inbound_q)

    Agent-days with zero total contacts across selected queues are dropped.
    """
    if queue_rows.empty:
        return queue_rows.copy()

    df = queue_rows.copy()

    grouped = df.groupby(
        ["agent_id", "agent_name", "agent_key", "date", "day_name"], as_index=False
    ).agg(
        total_inbound_contacts=("inbound_contacts", "sum"),
        weighted_aht_numerator=(
            "aht_sec",
            lambda s: float(np.sum(s * df.loc[s.index, "inbound_contacts"])),
        ),
        queues_present=("queue_name", lambda x: " | ".join(sorted(set(x)))),
        n_queues_present=("queue_name", "nunique"),
    )

    grouped = grouped[grouped["total_inbound_contacts"] > 0].copy()
    grouped["aht_sec"] = (
        grouped["weighted_aht_numerator"] / grouped["total_inbound_contacts"]
    )
    grouped["inbound_contacts"] = grouped["total_inbound_contacts"]

    out = grouped[
        [
            "agent_id",
            "agent_name",
            "agent_key",
            "date",
            "day_name",
            "inbound_contacts",
            "aht_sec",
            "n_queues_present",
            "queues_present",
        ]
    ].copy()

    out = out.sort_values(["agent_name", "date"]).reset_index(drop=True)
    return out


def estimate_variance_components(agent_day: pd.DataFrame) -> dict:
    """
    One-way random effects decomposition on *daily mean* AHT observations:
      y_it = mu + u_i + e_it

    Where each y_it is one agent-day *combined* mean across selected queues
    (contact-weighted by queue inbound contacts), not call-level data.

    - var(u_i) = sigma_between_agent_dailymean
    - var(e_it) = sigma_within_agent_across_days_dailymean

    Note: because inputs are daily averages, we cannot estimate within-day / per-contact
    variance components from this dataset.
    """
    df = agent_day.copy()
    mu = float(df["aht_sec"].mean())
    weighted_mu = float(np.average(df["aht_sec"], weights=df["inbound_contacts"]))
    weighted_sd = float(
        np.sqrt(
            np.average(
                (df["aht_sec"] - weighted_mu) ** 2, weights=df["inbound_contacts"]
            )
        )
    )

    grp = df.groupby("agent_key").agg(n=("aht_sec", "size"), mean=("aht_sec", "mean"))
    n_total = len(df)
    k = len(grp)
    nbar = float(grp["n"].mean())

    ssb = float(((grp["mean"] - mu) ** 2 * grp["n"]).sum())
    temp = df.join(grp["mean"], on="agent_key", rsuffix="_agent")
    ssw = float(((temp["aht_sec"] - temp["mean"]) ** 2).sum())

    msb = ssb / max(k - 1, 1)
    msw = ssw / max(n_total - k, 1)

    sigma_within_dailymean = msw
    sigma_between_dailymean = max((msb - msw) / nbar, 0.0)
    agent_means = temp["mean"]
    date_means = df.groupby("date")["aht_sec"].transform("mean")
    two_way_residual = df["aht_sec"] - agent_means - date_means + mu

    return {
        "n_obs": n_total,
        "n_agents": k,
        "n_dates": int(df["date"].nunique()),
        "mean_aht_sec_unweighted": mu,
        "mean_aht_sec_weighted": weighted_mu,
        "sd_aht_sec_unweighted": float(df["aht_sec"].std(ddof=1)),
        "sd_aht_sec_weighted": weighted_sd,
        "avg_contacts_per_agent_day": float(df["inbound_contacts"].mean()),
        "sigma_between_agent_dailymean": float(sigma_between_dailymean),
        "sigma_within_agent_across_days_dailymean": float(sigma_within_dailymean),
        "sigma_agent_day_two_way_residual": float(two_way_residual.var(ddof=1)),
        # Backward-compat aliases for older outputs/notebooks
        "sigma_u2_between_agent": float(sigma_between_dailymean),
        "sigma_w2_within_agent_day": float(sigma_within_dailymean),
        "avg_days_per_agent": nbar,
    }


def choose_effect_scale_mean(stats: dict, outcome_weighting: str) -> float:
    if outcome_weighting == "equal_agent_day":
        return float(stats["mean_aht_sec_unweighted"])
    if outcome_weighting == "contact_weighted":
        return float(stats["mean_aht_sec_weighted"])
    raise ValueError(f"Unsupported outcome_weighting: {outcome_weighting}")


def build_agent_day_panel(agent_day: pd.DataFrame) -> dict:
    dates = sorted(pd.to_datetime(agent_day["date"]).dt.normalize().unique())
    agents = sorted(agent_day["agent_key"].unique().tolist())

    aht = (
        agent_day.pivot(index="date", columns="agent_key", values="aht_sec")
        .reindex(index=dates, columns=agents)
        .to_numpy(dtype=float)
    )
    contacts = (
        agent_day.pivot(index="date", columns="agent_key", values="inbound_contacts")
        .reindex(index=dates, columns=agents)
        .to_numpy(dtype=float)
    )
    contacts = np.nan_to_num(contacts, nan=0.0)
    observed = ~np.isnan(aht)

    return {
        "dates": dates,
        "agents": agents,
        "aht": aht,
        "contacts": contacts,
        "observed": observed,
        "agent_observation_rate_mean": float(observed.mean(axis=0).mean()),
        "date_observation_rate_mean": float(observed.mean(axis=1).mean()),
    }


def aggregate_period_agent_means(
    period_aht: np.ndarray, period_contacts: np.ndarray, outcome_weighting: str
) -> np.ndarray:
    if outcome_weighting == "equal_agent_day":
        valid = ~np.isnan(period_aht)
        numerator = np.where(valid, period_aht, 0.0).sum(axis=0)
        denominator = valid.sum(axis=0)
    elif outcome_weighting == "contact_weighted":
        safe_aht = np.where(np.isnan(period_aht), 0.0, period_aht)
        numerator = (safe_aht * period_contacts).sum(axis=0)
        denominator = period_contacts.sum(axis=0)
    else:
        raise ValueError(f"Unsupported outcome_weighting: {outcome_weighting}")

    means = np.full(numerator.shape, np.nan, dtype=float)
    np.divide(numerator, denominator, out=means, where=denominator > 0)
    return means


def simulate_null_did_distribution(
    panel: dict,
    n_treatment: int,
    n_control: int,
    baseline_days: int,
    pilot_days: int,
    outcome_weighting: str,
    n_simulations: int,
    seed: int,
) -> dict:
    aht = panel["aht"]
    contacts = panel["contacts"]
    n_dates_total, n_agents_total = aht.shape
    target_total = n_treatment + n_control

    if target_total > n_agents_total:
        raise ValueError(
            f"Requested {target_total} agents, but panel only contains {n_agents_total}."
        )

    rng = np.random.default_rng(seed)
    effect_hat = np.full(n_simulations, np.nan, dtype=float)
    se_hat = np.full(n_simulations, np.nan, dtype=float)
    n_treatment_valid = np.zeros(n_simulations, dtype=int)
    n_control_valid = np.zeros(n_simulations, dtype=int)

    full_agent_idx = np.arange(n_agents_total)

    for i in range(n_simulations):
        if target_total == n_agents_total:
            selected = full_agent_idx.copy()
        else:
            selected = rng.choice(full_agent_idx, size=target_total, replace=False)

        rng.shuffle(selected)
        pre_idx = rng.integers(0, n_dates_total, size=baseline_days)
        post_idx = rng.integers(0, n_dates_total, size=pilot_days)

        pre_aht = aht[np.ix_(pre_idx, selected)]
        pre_contacts = contacts[np.ix_(pre_idx, selected)]
        post_aht = aht[np.ix_(post_idx, selected)]
        post_contacts = contacts[np.ix_(post_idx, selected)]

        pre_mean = aggregate_period_agent_means(
            pre_aht, pre_contacts, outcome_weighting=outcome_weighting
        )
        post_mean = aggregate_period_agent_means(
            post_aht, post_contacts, outcome_weighting=outcome_weighting
        )
        change = post_mean - pre_mean

        treat_change = change[:n_treatment]
        control_change = change[n_treatment:]

        treat_vals = treat_change[np.isfinite(treat_change)]
        control_vals = control_change[np.isfinite(control_change)]

        n_treatment_valid[i] = len(treat_vals)
        n_control_valid[i] = len(control_vals)

        if len(treat_vals) < 2 or len(control_vals) < 2:
            continue

        se_sq = treat_vals.var(ddof=1) / len(treat_vals) + control_vals.var(
            ddof=1
        ) / len(control_vals)
        if se_sq <= 0:
            continue

        effect_hat[i] = float(treat_vals.mean() - control_vals.mean())
        se_hat[i] = math.sqrt(se_sq)

    valid = np.isfinite(effect_hat) & np.isfinite(se_hat) & (se_hat > 0)
    return {
        "effect_hat_null": effect_hat,
        "se_hat": se_hat,
        "valid_simulations": int(valid.sum()),
        "valid_share": float(valid.mean()) if len(valid) else 0.0,
        "avg_valid_treatment_agents": float(n_treatment_valid.mean()),
        "avg_valid_control_agents": float(n_control_valid.mean()),
    }


def empirical_power_from_null_distribution(
    null_effect_hat: np.ndarray,
    null_se_hat: np.ndarray,
    delta_sec: float,
    z_alpha: float,
) -> float:
    valid = np.isfinite(null_effect_hat) & np.isfinite(null_se_hat) & (null_se_hat > 0)
    if not valid.any():
        return 0.0

    shifted_test_stat = np.abs(
        (null_effect_hat[valid] - delta_sec) / null_se_hat[valid]
    )
    return float((shifted_test_stat > z_alpha).mean())


def empirical_mde_from_null_distribution(
    null_effect_hat: np.ndarray,
    null_se_hat: np.ndarray,
    z_alpha: float,
    target_power: float,
    initial_upper_bound: float,
) -> float:
    if initial_upper_bound <= 0:
        initial_upper_bound = 1.0

    valid = np.isfinite(null_effect_hat) & np.isfinite(null_se_hat) & (null_se_hat > 0)
    if not valid.any():
        return math.inf

    lower = 0.0
    upper = float(initial_upper_bound)

    while (
        empirical_power_from_null_distribution(
            null_effect_hat, null_se_hat, delta_sec=upper, z_alpha=z_alpha
        )
        < target_power
    ):
        upper *= 2.0
        if upper > 10_000:
            return math.inf

    for _ in range(30):
        midpoint = (lower + upper) / 2.0
        midpoint_power = empirical_power_from_null_distribution(
            null_effect_hat, null_se_hat, delta_sec=midpoint, z_alpha=z_alpha
        )
        if midpoint_power >= target_power:
            upper = midpoint
        else:
            lower = midpoint

    return upper


def required_days_post_only(
    delta_sec: float,
    n_treatment: int,
    n_control: int,
    sigma_u2: float,
    sigma_w2: float,
    z_total: float,
) -> float:
    """
    Solve for pilot days D under post-only two-sample comparison.

    sigma_u2: between-agent variance of daily means
    sigma_w2: within-agent across-days variance of daily means
    """
    inv_n = 1.0 / n_treatment + 1.0 / n_control
    denom = (delta_sec**2) / (z_total**2 * inv_n) - sigma_u2
    if denom <= 0:
        return math.inf
    return sigma_w2 / denom


def required_days_did(
    delta_sec: float,
    n_treatment: int,
    n_control: int,
    baseline_days: int,
    sigma_w2: float,
    z_total: float,
) -> float:
    """
    Solve for pilot days D under diff-in-diff / pre-post change comparison.

    sigma_w2 is the within-agent across-days variance of *daily means*.
    """
    inv_n = 1.0 / n_treatment + 1.0 / n_control
    denom = (delta_sec**2) / (z_total**2 * sigma_w2 * inv_n) - 1.0 / baseline_days
    if denom <= 0:
        return math.inf
    return 1.0 / denom


def mde_did_sec(
    n_treatment: int,
    n_control: int,
    baseline_days: int,
    pilot_days: int,
    sigma_w2: float,
    z_total: float,
) -> float:
    """MDE on daily-mean AHT scale for DiD."""
    inv_n = 1.0 / n_treatment + 1.0 / n_control
    se = math.sqrt(sigma_w2 * (1.0 / baseline_days + 1.0 / pilot_days) * inv_n)
    return z_total * se


def build_analytic_power_tables(
    stats: dict,
    alpha: float,
    power: float,
    baseline_days: int,
    group_sizes: Iterable[int],
    effect_percents: Iterable[float],
    mde_days: Iterable[int],
    outcome_weighting: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sigma_u2 = stats["sigma_between_agent_dailymean"]
    sigma_w2 = stats["sigma_within_agent_across_days_dailymean"]
    mu = choose_effect_scale_mean(stats, outcome_weighting=outcome_weighting)

    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    z_total = z_alpha + z_power

    rows_post: List[dict] = []
    rows_did: List[dict] = []

    for n in group_sizes:
        for p in effect_percents:
            delta = mu * p

            d_post = required_days_post_only(
                delta_sec=delta,
                n_treatment=n,
                n_control=n,
                sigma_u2=sigma_u2,
                sigma_w2=sigma_w2,
                z_total=z_total,
            )
            d_did = required_days_did(
                delta_sec=delta,
                n_treatment=n,
                n_control=n,
                baseline_days=baseline_days,
                sigma_w2=sigma_w2,
                z_total=z_total,
            )

            rows_post.append(
                {
                    "method": "analytic_change_score_approx",
                    "n_per_group": n,
                    "effect_percent": p,
                    "effect_seconds": delta,
                    "required_pilot_days": np.inf
                    if math.isinf(d_post)
                    else math.ceil(d_post),
                }
            )
            rows_did.append(
                {
                    "method": "analytic_change_score_approx",
                    "n_per_group": n,
                    "effect_percent": p,
                    "effect_seconds": delta,
                    "required_pilot_days": np.inf
                    if math.isinf(d_did)
                    else math.ceil(d_did),
                }
            )

    # MDE table for DID at varying pilot lengths
    rows_mde: List[dict] = []
    for n in group_sizes:
        for d in mde_days:
            mde_sec = mde_did_sec(
                n_treatment=n,
                n_control=n,
                baseline_days=baseline_days,
                pilot_days=d,
                sigma_w2=sigma_w2,
                z_total=z_total,
            )
            rows_mde.append(
                {
                    "method": "analytic_change_score_approx",
                    "n_per_group": n,
                    "pilot_days": d,
                    "mde_seconds": mde_sec,
                    "mde_percent": mde_sec / mu,
                }
            )

    return pd.DataFrame(rows_post), pd.DataFrame(rows_did), pd.DataFrame(rows_mde)


def build_simulation_power_tables(
    agent_day: pd.DataFrame,
    stats: dict,
    alpha: float,
    power: float,
    baseline_days: int,
    group_sizes: Iterable[int],
    effect_percents: Iterable[float],
    mde_days: Iterable[int],
    outcome_weighting: str,
    n_simulations: int,
    max_pilot_days: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = build_agent_day_panel(agent_day)
    mu = choose_effect_scale_mean(stats, outcome_weighting=outcome_weighting)
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    effect_percents = list(effect_percents)
    mde_days = list(mde_days)

    cache: Dict[Tuple[int, int], dict] = {}

    def get_dist(n_per_group: int, pilot_days: int) -> dict:
        key = (n_per_group, pilot_days)
        if key not in cache:
            cache[key] = simulate_null_did_distribution(
                panel=panel,
                n_treatment=n_per_group,
                n_control=n_per_group,
                baseline_days=baseline_days,
                pilot_days=pilot_days,
                outcome_weighting=outcome_weighting,
                n_simulations=n_simulations,
                seed=seed + n_per_group * 1_000 + pilot_days,
            )
        return cache[key]

    rows_did: List[dict] = []
    for n in group_sizes:
        power_by_effect: Dict[float, List[Tuple[int, float, float]]] = {
            p: [] for p in effect_percents
        }

        for d in range(1, max_pilot_days + 1):
            dist = get_dist(n, d)
            null_effect_hat = dist["effect_hat_null"]
            null_se_hat = dist["se_hat"]

            for p in effect_percents:
                delta = mu * p
                simulated_power = empirical_power_from_null_distribution(
                    null_effect_hat, null_se_hat, delta_sec=delta, z_alpha=z_alpha
                )
                power_by_effect[p].append((d, simulated_power, dist["valid_share"]))

        for p in effect_percents:
            delta = mu * p
            required_days = math.inf
            power_at_required = np.nan
            valid_share_at_required = np.nan

            for d, simulated_power, valid_share in power_by_effect[p]:
                if simulated_power >= power:
                    required_days = d
                    power_at_required = simulated_power
                    valid_share_at_required = valid_share
                    break

            if math.isinf(required_days) and power_by_effect[p]:
                _, power_at_required, valid_share_at_required = power_by_effect[p][-1]

            rows_did.append(
                {
                    "method": "simulation_resampled_panel",
                    "n_per_group": n,
                    "effect_percent": p,
                    "effect_seconds": delta,
                    "required_pilot_days": required_days,
                    "estimated_power_at_reported_days": power_at_required,
                    "valid_simulation_share_at_reported_days": valid_share_at_required,
                }
            )

    rows_mde: List[dict] = []
    initial_upper_bound = max(mu * 0.10, 1.0)
    for n in group_sizes:
        for d in mde_days:
            dist = get_dist(n, d)
            mde_sec = empirical_mde_from_null_distribution(
                dist["effect_hat_null"],
                dist["se_hat"],
                z_alpha=z_alpha,
                target_power=power,
                initial_upper_bound=initial_upper_bound,
            )
            rows_mde.append(
                {
                    "method": "simulation_resampled_panel",
                    "n_per_group": n,
                    "pilot_days": d,
                    "mde_seconds": mde_sec,
                    "mde_percent": mde_sec / mu if math.isfinite(mde_sec) else np.inf,
                    "valid_simulation_share": dist["valid_share"],
                }
            )

    sim_summary_rows = [
        {
            "method": "simulation_resampled_panel",
            "n_per_group": n,
            "pilot_days": d,
            "valid_simulations": cache[(n, d)]["valid_simulations"],
            "valid_simulation_share": cache[(n, d)]["valid_share"],
            "avg_valid_treatment_agents": cache[(n, d)]["avg_valid_treatment_agents"],
            "avg_valid_control_agents": cache[(n, d)]["avg_valid_control_agents"],
        }
        for n, d in sorted(cache)
    ]

    return (
        pd.DataFrame(rows_did),
        pd.DataFrame(rows_mde),
        pd.DataFrame(sim_summary_rows),
    )


def load_seniority(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    expected = {"Employee Name", "Adjusted Service Date"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Seniority file missing columns: {sorted(missing)}")

    out = df[["Employee Name", "Adjusted Service Date", "Job Description"]].copy()
    out["Employee Name"] = out["Employee Name"].astype(str).str.strip()
    out["Adjusted Service Date"] = pd.to_datetime(
        out["Adjusted Service Date"], errors="coerce"
    )
    return out


def match_agents_to_seniority(
    agents: pd.DataFrame,
    seniority: pd.DataFrame,
    fuzzy_threshold: float = 0.90,
    ambiguity_gap: float = 0.03,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match by normalized last+first token, then fuzzy fallback for minor typos.
    Returns:
      merged_agents, unmatched_agents
    """
    sen = seniority.copy()
    sen["sen_key"] = sen["Employee Name"].map(normalize_full_key)

    # Exact map (first occurrence kept)
    exact_map: Dict[str, int] = {}
    for idx, k in sen["sen_key"].items():
        exact_map.setdefault(k, idx)

    used_seniority_idx = set()
    rows = []
    unmatched = []

    for _, a in agents.iterrows():
        a_key = normalize_full_key(a["agent_name"])
        matched_idx = None
        method = None
        score = None

        if a_key in exact_map:
            candidate = exact_map[a_key]
            if candidate not in used_seniority_idx:
                matched_idx = candidate
                method = "exact"
                score = 1.0

        if matched_idx is None:
            # Fuzzy fallback
            candidates = []
            for idx, sk in sen["sen_key"].items():
                if idx in used_seniority_idx:
                    continue
                s = difflib.SequenceMatcher(None, a_key, sk).ratio()
                candidates.append((s, idx))

            if candidates:
                candidates.sort(reverse=True, key=lambda x: x[0])
                best_score, best_idx = candidates[0]
                second_score = candidates[1][0] if len(candidates) > 1 else -1.0
                if (
                    best_score >= fuzzy_threshold
                    and (best_score - second_score) >= ambiguity_gap
                ):
                    matched_idx = best_idx
                    method = "fuzzy"
                    score = float(best_score)

        if matched_idx is None:
            unmatched.append(a.to_dict())
            continue

        used_seniority_idx.add(matched_idx)
        srow = sen.loc[matched_idx]
        rows.append(
            {
                **a.to_dict(),
                "matched_employee_name": srow["Employee Name"],
                "service_date": srow["Adjusted Service Date"],
                "job_description": srow.get("Job Description", np.nan),
                "match_method": method,
                "match_score": score,
            }
        )

    matched_df = pd.DataFrame(rows)
    unmatched_df = pd.DataFrame(unmatched)
    return matched_df, unmatched_df


def proportional_allocation(
    counts: pd.Series, target_total: int, rng: np.random.Generator
) -> Dict[str, int]:
    """Largest-remainder allocation across strata that sums exactly to target_total."""
    if target_total > int(counts.sum()):
        raise ValueError("target_total exceeds available count")

    if target_total < 0:
        raise ValueError("target_total must be >= 0")

    if target_total == 0:
        return {k: 0 for k in counts.index}

    weights = counts / counts.sum()
    quotas = weights * target_total
    base = np.floor(quotas).astype(int)
    remainder = target_total - int(base.sum())

    frac = quotas - base
    # Random tie-break for equal fractional parts
    jitter = pd.Series(rng.random(len(frac)), index=frac.index)
    order = (frac + 1e-9 * jitter).sort_values(ascending=False).index.tolist()

    alloc = base.to_dict()
    for i in range(remainder):
        alloc[order[i]] += 1

    return alloc


def stratified_random_split(
    population: pd.DataFrame,
    n_treatment: int,
    n_control: int,
    seed: int,
    stratum_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return:
      randomized_df (selected + assignment), holdout_df
    """
    rng = np.random.default_rng(seed)

    target_total = n_treatment + n_control
    n_available = len(population)
    if target_total > n_available:
        raise ValueError(
            f"Requested {target_total} total agents, but only {n_available} available."
        )

    pop = population.copy().reset_index(drop=True)
    pop["row_id"] = np.arange(len(pop))

    # Step 1: choose selected pool if we have extras
    if n_available > target_total:
        counts = pop[stratum_col].value_counts().sort_index()
        keep_alloc = proportional_allocation(counts, target_total, rng)

        keep_ids: List[int] = []
        for stratum, k in keep_alloc.items():
            idx = pop.index[pop[stratum_col] == stratum].to_numpy()
            if k >= len(idx):
                chosen = idx
            else:
                chosen = rng.choice(idx, size=k, replace=False)
            keep_ids.extend(chosen.tolist())

        selected = pop.loc[sorted(keep_ids)].copy()
        holdout = pop.drop(index=sorted(keep_ids)).copy()
    else:
        selected = pop.copy()
        holdout = pop.iloc[0:0].copy()

    # Step 2: treatment allocation inside selected pool
    counts_sel = selected[stratum_col].value_counts().sort_index()
    treat_alloc = proportional_allocation(counts_sel, n_treatment, rng)

    selected["assignment"] = "control"
    for stratum, n_t in treat_alloc.items():
        idx = selected.index[selected[stratum_col] == stratum].to_numpy()
        if n_t <= 0:
            continue
        chosen = rng.choice(idx, size=n_t, replace=False)
        selected.loc[chosen, "assignment"] = "treatment"

    # Sanity checks
    if (selected["assignment"] == "treatment").sum() != n_treatment:
        raise RuntimeError("Treatment allocation did not hit target exactly.")
    if (selected["assignment"] == "control").sum() != n_control:
        raise RuntimeError("Control allocation did not hit target exactly.")

    selected = (
        selected.drop(columns=["row_id"])
        .sort_values([stratum_col, "agent_name"])
        .reset_index(drop=True)
    )
    holdout = (
        holdout.drop(columns=["row_id"])
        .sort_values([stratum_col, "agent_name"])
        .reset_index(drop=True)
    )
    return selected, holdout


def add_tenure_and_strata(
    matched_agents: pd.DataFrame,
    as_of_date: pd.Timestamp,
    n_bins: int = 3,
) -> pd.DataFrame:
    out = matched_agents.copy()
    out["tenure_years"] = (as_of_date - out["service_date"]).dt.days / 365.25

    # Quantile bins for balance-friendly strata
    labels = [f"Tenure_Q{i + 1}" for i in range(n_bins)]
    out["tenure_stratum"] = pd.qcut(
        out["tenure_years"], q=n_bins, labels=labels, duplicates="drop"
    ).astype(str)

    return out


def format_days_value(value: float) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float) and math.isfinite(value):
        if float(value).is_integer():
            return str(int(value))
        return f"{value:.2f}"
    return "inf"


def write_methodology_report(
    path: Path,
    stats: dict,
    summary: dict,
    analytic_did: pd.DataFrame,
    simulation_did: pd.DataFrame,
    analytic_mde: pd.DataFrame,
    simulation_mde: pd.DataFrame,
) -> None:
    selected_n = summary["inputs"]["n_treatment"]
    selected_weighting = summary["inputs"]["outcome_weighting"]
    baseline_days = summary["inputs"]["baseline_days_used_for_power"]
    selected_mean = summary["baseline_stats"]["mean_aht_sec_selected_for_effect_scale"]

    analytic_5pct = analytic_did[
        (analytic_did["n_per_group"] == selected_n)
        & (analytic_did["effect_percent"] == 0.05)
    ]
    simulation_5pct = simulation_did[
        (simulation_did["n_per_group"] == selected_n)
        & (simulation_did["effect_percent"] == 0.05)
    ]
    analytic_30d = analytic_mde[
        (analytic_mde["n_per_group"] == selected_n) & (analytic_mde["pilot_days"] == 30)
    ]
    simulation_30d = simulation_mde[
        (simulation_mde["n_per_group"] == selected_n)
        & (simulation_mde["pilot_days"] == 30)
    ]

    lines = [
        "# Power Methodology Summary",
        "",
        "## Design alignment",
        "- Randomization unit: `agent`.",
        "- Primary estimand: `agent_day_change` (difference in each agent's post vs pre average AHT, compared across treatment and control).",
        f"- Outcome weighting across days within agent: `{selected_weighting}`.",
        "- Queue aggregation within an agent-day remains contact-weighted across the selected queues.",
        "",
        "## Baseline diagnostics",
        f"- Agent-day rows: **{stats['n_obs']}** across **{stats['n_agents']}** agents and **{stats['n_dates']}** dates.",
        f"- Baseline days used in power formulas: **{baseline_days}**.",
        f"- Mean AHT used for percent-effect scaling: **{selected_mean:.2f} sec**.",
        f"- Unweighted mean AHT: **{stats['mean_aht_sec_unweighted']:.2f} sec**.",
        f"- Contact-weighted mean AHT: **{stats['mean_aht_sec_weighted']:.2f} sec**.",
        f"- Within-agent day-to-day variance of daily means: **{stats['sigma_within_agent_across_days_dailymean']:.2f}**.",
        f"- Two-way residual variance after agent/date demeaning: **{stats['sigma_agent_day_two_way_residual']:.2f}**.",
        "",
        "## Interpretation",
        "- `power_required_days_did_analytic.csv` is a fast change-score approximation.",
        "- `power_required_days_did_simulation.csv` is the primary design check. It resamples the observed agent-date panel, preserves observed missingness, and evaluates agent-level pre/post change tests under repeated random assignment.",
        "- `power_required_days_did.csv` and `power_mde_did.csv` are aliases to the selected primary method.",
        "",
    ]

    if not analytic_5pct.empty and not simulation_5pct.empty:
        analytic_days = format_days_value(
            float(analytic_5pct.iloc[0]["required_pilot_days"])
        )
        simulation_days = format_days_value(
            float(simulation_5pct.iloc[0]["required_pilot_days"])
        )
        lines.extend(
            [
                "## 30/30 headline example",
                f"- Analytic 5% detectable effect: **{analytic_days}** business days.",
                f"- Simulation-backed 5% detectable effect: **{simulation_days}** business days.",
            ]
        )

    if not analytic_30d.empty and not simulation_30d.empty:
        lines.append(
            f"- Analytic MDE at 30 days: **{float(analytic_30d.iloc[0]['mde_seconds']):.2f} sec**."
        )
        lines.append(
            f"- Simulation-backed MDE at 30 days: **{float(simulation_30d.iloc[0]['mde_seconds']):.2f} sec**."
        )

    lines.extend(
        [
            "",
            "## Cautions",
            "- The simulation assumes the pilot-period variability resembles the observed baseline panel.",
            "- No separate spillover, staffing-shift, or learning-curve model is imposed.",
            "- If the operational KPI is queue-level overall AHT rather than agent-level change, these numbers are no longer the right target.",
            "",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Parse queue rows and aggregate to one combined agent-day AHT
    queue_prefixes = [x.strip() for x in args.queue_prefixes.split(",") if x.strip()]
    queue_rows = parse_agent_detail(args.agent_detail, queue_prefixes=queue_prefixes)
    if queue_rows.empty:
        raise RuntimeError("No queue-level records parsed from agent detail file.")

    agent_day = aggregate_queue_rows_to_agent_day(queue_rows)
    if agent_day.empty:
        raise RuntimeError("No aggregated agent-day records after queue weighting.")

    # unique agents seen in baseline data
    agents = (
        agent_day[["agent_id", "agent_name", "agent_key"]]
        .drop_duplicates()
        .sort_values("agent_name")
        .reset_index(drop=True)
    )

    # 2) Power analysis
    stats = estimate_variance_components(agent_day)
    baseline_days = (
        args.baseline_days if args.baseline_days is not None else int(stats["n_dates"])
    )

    effect_percents = [float(x) for x in args.effect_percents.split(",") if x.strip()]
    group_sizes = [int(x) for x in args.group_sizes.split(",") if x.strip()]
    mde_days = [int(x) for x in args.mde_days.split(",") if x.strip()]
    outcome_weighting = args.outcome_weighting

    post_tbl, analytic_did_tbl, analytic_mde_tbl = build_analytic_power_tables(
        stats=stats,
        alpha=args.alpha,
        power=args.power,
        baseline_days=baseline_days,
        group_sizes=group_sizes,
        effect_percents=effect_percents,
        mde_days=mde_days,
        outcome_weighting=outcome_weighting,
    )
    simulation_did_tbl, simulation_mde_tbl, simulation_meta_tbl = (
        build_simulation_power_tables(
            agent_day=agent_day,
            stats=stats,
            alpha=args.alpha,
            power=args.power,
            baseline_days=baseline_days,
            group_sizes=group_sizes,
            effect_percents=effect_percents,
            mde_days=mde_days,
            outcome_weighting=outcome_weighting,
            n_simulations=args.simulations,
            max_pilot_days=args.simulation_max_pilot_days,
            seed=args.seed,
        )
    )

    if args.power_primary_method == "analytic":
        primary_did_tbl = analytic_did_tbl.copy()
        primary_mde_tbl = analytic_mde_tbl.copy()
    else:
        primary_did_tbl = simulation_did_tbl.copy()
        primary_mde_tbl = simulation_mde_tbl.copy()

    # 3) Tenure-aware randomization
    seniority = load_seniority(args.seniority)
    matched, unmatched = match_agents_to_seniority(
        agents,
        seniority,
        fuzzy_threshold=args.fuzzy_threshold,
        ambiguity_gap=args.fuzzy_ambiguity_gap,
    )

    # Add unmatched with unknown tenure so full agent pool can still be randomized
    unmatched_aug = unmatched.copy()
    if not unmatched_aug.empty:
        unmatched_aug["matched_employee_name"] = np.nan
        unmatched_aug["service_date"] = pd.NaT
        unmatched_aug["job_description"] = np.nan
        unmatched_aug["match_method"] = "unmatched"
        unmatched_aug["match_score"] = np.nan

    all_agents = pd.concat([matched, unmatched_aug], ignore_index=True, sort=False)

    as_of_date = (
        pd.Timestamp(args.tenure_as_of).normalize()
        if args.tenure_as_of
        else pd.Timestamp(agent_day["date"].max()).normalize()
    )

    known = all_agents[all_agents["service_date"].notna()].copy()
    unknown = all_agents[all_agents["service_date"].isna()].copy()

    if not known.empty:
        known = add_tenure_and_strata(
            known, as_of_date=as_of_date, n_bins=args.tenure_bins
        )
    if not unknown.empty:
        unknown["tenure_years"] = np.nan
        unknown["tenure_stratum"] = "Tenure_Unknown"

    randomization_pool = pd.concat([known, unknown], ignore_index=True, sort=False)

    selected, holdout = stratified_random_split(
        randomization_pool,
        n_treatment=args.n_treatment,
        n_control=args.n_control,
        seed=args.seed,
        stratum_col="tenure_stratum",
    )

    # 4) Write outputs
    queue_rows.to_csv(out_dir / "queue_level_baseline.csv", index=False)
    agent_day.to_csv(out_dir / "agent_day_baseline.csv", index=False)
    post_tbl.to_csv(out_dir / "power_required_days_post_only.csv", index=False)
    primary_did_tbl.to_csv(out_dir / "power_required_days_did.csv", index=False)
    primary_mde_tbl.to_csv(out_dir / "power_mde_did.csv", index=False)
    analytic_did_tbl.to_csv(
        out_dir / "power_required_days_did_analytic.csv", index=False
    )
    analytic_mde_tbl.to_csv(out_dir / "power_mde_did_analytic.csv", index=False)
    simulation_did_tbl.to_csv(
        out_dir / "power_required_days_did_simulation.csv", index=False
    )
    simulation_mde_tbl.to_csv(out_dir / "power_mde_did_simulation.csv", index=False)
    simulation_meta_tbl.to_csv(
        out_dir / "power_simulation_diagnostics.csv", index=False
    )
    selected.to_csv(out_dir / "pilot_assignment_30_30.csv", index=False)
    holdout.to_csv(out_dir / "pilot_holdout.csv", index=False)
    unmatched.to_csv(out_dir / "seniority_unmatched_agents.csv", index=False)

    assignment_summary = (
        selected.groupby(["tenure_stratum", "assignment"])
        .size()
        .rename("n")
        .reset_index()
    )
    assignment_summary.to_csv(
        out_dir / "pilot_assignment_balance_by_tenure.csv", index=False
    )

    queue_mix_summary = (
        queue_rows.groupby("queue_prefix", as_index=False)
        .agg(
            rows=("queue_prefix", "size"),
            contacts=("inbound_contacts", "sum"),
            weighted_aht_sec=(
                "aht_sec",
                lambda s: float(
                    np.average(s, weights=queue_rows.loc[s.index, "inbound_contacts"])
                ),
            ),
            agents=("agent_key", "nunique"),
            dates=("date", "nunique"),
        )
        .sort_values("queue_prefix")
        .reset_index(drop=True)
    )
    queue_mix_summary.to_csv(out_dir / "queue_mix_summary.csv", index=False)

    summary = {
        "inputs": {
            "agent_detail": args.agent_detail,
            "queue_prefixes": queue_prefixes,
            "queue_aggregation_method": "contact_weighted_mean_across_selected_queues",
            "seniority": args.seniority,
            "seed": args.seed,
            "n_treatment": args.n_treatment,
            "n_control": args.n_control,
            "alpha": args.alpha,
            "power": args.power,
            "baseline_days_used_for_power": baseline_days,
            "estimand": args.estimand,
            "outcome_weighting": outcome_weighting,
            "power_primary_method": args.power_primary_method,
            "simulations": args.simulations,
            "simulation_max_pilot_days": args.simulation_max_pilot_days,
            "tenure_as_of": str(as_of_date.date()),
        },
        "baseline_stats": {
            **stats,
            "mean_aht_sec_selected_for_effect_scale": choose_effect_scale_mean(
                stats, outcome_weighting=outcome_weighting
            ),
        },
        "queue_filter_stats": {
            "queue_level_rows": int(len(queue_rows)),
            "agent_day_rows_after_aggregation": int(len(agent_day)),
            "queue_prefix_breakdown": queue_mix_summary.to_dict(orient="records"),
        },
        "panel_diagnostics": {
            **build_agent_day_panel(agent_day),
        },
        "matching": {
            "agents_in_agent_detail": int(len(agents)),
            "matched_to_seniority": int(len(matched)),
            "unmatched": int(len(unmatched)),
            "fuzzy_matches": int((matched.get("match_method") == "fuzzy").sum())
            if not matched.empty
            else 0,
        },
        "randomization": {
            "selected_total": int(len(selected)),
            "treatment": int((selected["assignment"] == "treatment").sum()),
            "control": int((selected["assignment"] == "control").sum()),
            "holdout": int(len(holdout)),
        },
        "files_written": {
            "queue_level_baseline": str(out_dir / "queue_level_baseline.csv"),
            "agent_day_baseline": str(out_dir / "agent_day_baseline.csv"),
            "queue_mix_summary": str(out_dir / "queue_mix_summary.csv"),
            "power_required_days_post_only": str(
                out_dir / "power_required_days_post_only.csv"
            ),
            "power_required_days_did": str(out_dir / "power_required_days_did.csv"),
            "power_mde_did": str(out_dir / "power_mde_did.csv"),
            "power_required_days_did_analytic": str(
                out_dir / "power_required_days_did_analytic.csv"
            ),
            "power_mde_did_analytic": str(out_dir / "power_mde_did_analytic.csv"),
            "power_required_days_did_simulation": str(
                out_dir / "power_required_days_did_simulation.csv"
            ),
            "power_mde_did_simulation": str(out_dir / "power_mde_did_simulation.csv"),
            "power_simulation_diagnostics": str(
                out_dir / "power_simulation_diagnostics.csv"
            ),
            "pilot_assignment": str(out_dir / "pilot_assignment_30_30.csv"),
            "pilot_holdout": str(out_dir / "pilot_holdout.csv"),
            "seniority_unmatched_agents": str(
                out_dir / "seniority_unmatched_agents.csv"
            ),
            "pilot_assignment_balance": str(
                out_dir / "pilot_assignment_balance_by_tenure.csv"
            ),
            "power_methodology_summary": str(out_dir / "power_methodology_summary.md"),
        },
    }

    summary["panel_diagnostics"] = {
        "n_panel_dates": len(summary["panel_diagnostics"]["dates"]),
        "n_panel_agents": len(summary["panel_diagnostics"]["agents"]),
        "agent_observation_rate_mean": summary["panel_diagnostics"][
            "agent_observation_rate_mean"
        ],
        "date_observation_rate_mean": summary["panel_diagnostics"][
            "date_observation_rate_mean"
        ],
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    write_methodology_report(
        out_dir / "power_methodology_summary.md",
        stats=summary["baseline_stats"],
        summary=summary,
        analytic_did=analytic_did_tbl,
        simulation_did=simulation_did_tbl,
        analytic_mde=analytic_mde_tbl,
        simulation_mde=simulation_mde_tbl,
    )

    # Console summary
    print("Wrote outputs to:", out_dir)
    print("- Agents in baseline:", len(agents))
    print("- Matched to seniority:", len(matched), "| Unmatched:", len(unmatched))
    print(
        "- Assignment counts:",
        (selected["assignment"] == "treatment").sum(),
        "treatment /",
        (selected["assignment"] == "control").sum(),
        "control",
    )
    print("- Holdout:", len(holdout))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pilot power analysis + tenure-stratified randomization"
    )

    p.add_argument(
        "--agent-detail",
        default="Agent Detail .xlsx",
        help="Path to Agent Detail .xlsx",
    )
    p.add_argument(
        "--queue-prefixes",
        default="Q 2000,Q 2002,Q 2004",
        help="Comma-separated queue prefixes in Agent Detail column A",
    )
    p.add_argument(
        "--seniority",
        default="Res Seniority 03 18 2026.xlsx",
        help="Path to seniority xlsx",
    )
    p.add_argument("--output-dir", default="outputs", help="Output directory")

    p.add_argument("--n-treatment", type=int, default=30)
    p.add_argument("--n-control", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.80)
    p.add_argument(
        "--baseline-days",
        type=int,
        default=None,
        help="Override baseline days used in DID power formula",
    )

    p.add_argument(
        "--group-sizes", default="10,15,20,25,30", help="Comma list for power table"
    )
    p.add_argument(
        "--effect-percents",
        default="0.05,0.075,0.10,0.15",
        help="Comma list of relative AHT reductions",
    )
    p.add_argument(
        "--mde-days",
        default="5,7,10,14,20,30",
        help="Comma list of pilot days for MDE table",
    )
    p.add_argument(
        "--estimand",
        default="agent_day_change",
        choices=["agent_day_change"],
        help="Primary estimand used for the power calculations",
    )
    p.add_argument(
        "--outcome-weighting",
        default="equal_agent_day",
        choices=["equal_agent_day", "contact_weighted"],
        help="How pre/post daily outcomes are aggregated within each agent for DiD power",
    )
    p.add_argument(
        "--power-primary-method",
        default="simulation",
        choices=["analytic", "simulation"],
        help="Which DiD method should populate the legacy primary power output files",
    )
    p.add_argument(
        "--simulations",
        type=int,
        default=2000,
        help="Number of null-panel simulations per group-size/pilot-day combination",
    )
    p.add_argument(
        "--simulation-max-pilot-days",
        type=int,
        default=60,
        help="Largest pilot-day value searched when deriving simulation-based required days",
    )

    p.add_argument(
        "--tenure-as-of",
        default=None,
        help="Date (YYYY-MM-DD) for tenure calc; default max date in agent detail",
    )
    p.add_argument(
        "--tenure-bins",
        type=int,
        default=3,
        help="Number of quantile bins for tenure strata",
    )

    p.add_argument(
        "--fuzzy-threshold", type=float, default=0.90, help="Name fuzzy-match threshold"
    )
    p.add_argument(
        "--fuzzy-ambiguity-gap",
        type=float,
        default=0.03,
        help="Min gap between best and second-best fuzzy scores",
    )

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
