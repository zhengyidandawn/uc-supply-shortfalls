"""Daily largest net-load ramps and largest day-ahead demand under-forecasts in five balancing areas.

Reads the processed EIA panel, the extracted day-ahead demand forecasts and the saved 24-hour online
allowances. Writes results/ba_underforecast/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "ba_underforecast"
REGIONS = ("ERCO", "CISO", "ISNE", "MISO", "SWPP")
STANDARD_OFFSET = {"ERCO": -6, "CISO": -8, "ISNE": -5, "MISO": -5, "SWPP": -6}
TOP = .05
BLOCK = 30
DRAWS = 1000
SEED = 20261126


def hourly(region, panel, forecast):
    frame = panel.loc[panel.region.eq(region)].merge(forecast.loc[forecast.region.eq(region)],
                                                      on=["region", "timestamp_utc"], how="left")
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True)
    assert frame.timestamp_utc.diff().iloc[1:].eq(pd.Timedelta("1h")).all()
    demand = frame.demand_value.where(frame.qc_flags.isna())
    forecast_demand = frame.demand_forecast_value.where(frame.demand_forecast_value.gt(0))
    limit = 10 * forecast_demand.quantile(.999)
    forecast_demand = forecast_demand.where(forecast_demand.le(limit))
    net = demand - frame.wind_generation_value.clip(lower=0) - frame.solar_generation_value.clip(lower=0)
    frame["ramp_mw"] = net.diff().clip(lower=0)
    frame["underforecast_mw"] = (demand - forecast_demand).clip(lower=0)
    frame["absolute_error_pct"] = 100 * (demand - forecast_demand).abs() / demand
    frame["local_day"] = (frame.timestamp_utc.dt.tz_localize(None)
                          + pd.Timedelta(hours=STANDARD_OFFSET[region])).dt.floor("D")
    return frame


def daily(frame):
    table = frame.groupby("local_day").agg(ramp_mw=("ramp_mw", "max"), underforecast_mw=("underforecast_mw", "max"),
                                           ramp_hours=("ramp_mw", "count"),
                                           forecast_hours=("underforecast_mw", "count"))
    table = table.loc[table.ramp_hours.eq(24) & table.forecast_hours.eq(24)]
    return table.loc[(table.index >= "2021-01-01") & (table.index < "2025-01-01"), ["ramp_mw", "underforecast_mw"]]


def origin_table(region, frame):
    allowance = pd.read_csv(RESULTS / f"adaptive_{region}_24h.csv.gz", parse_dates=["timestamp_utc"])
    allowance = allowance[["timestamp_utc", "target_mw", "adaptive_reserve_mw"]]
    errors = frame.set_index("timestamp_utc").underforecast_mw
    complete = errors.rolling(24).count().shift(-24)
    ahead = errors[::-1].rolling(24).max()[::-1].shift(-1)
    local = allowance.timestamp_utc.dt.tz_localize(None) + pd.Timedelta(hours=STANDARD_OFFSET[region])
    allowance = allowance.loc[local.dt.hour.eq(0)].copy()
    allowance["underforecast_mw"] = ahead.reindex(allowance.timestamp_utc).to_numpy()
    allowance = allowance.loc[complete.reindex(allowance.timestamp_utc).eq(24).to_numpy()]
    allowance["covered"] = allowance.adaptive_reserve_mw.ge(allowance.target_mw)
    return allowance.dropna()


def block_indices(count, rng):
    starts = rng.integers(count, size=(DRAWS, int(np.ceil(count / BLOCK)), 1))
    return (starts + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :count] % count


def statistics(days, origins):
    rho = spearmanr(days.ramp_mw, days.underforecast_mw).statistic
    top_ramp = days.ramp_mw.ge(days.ramp_mw.quantile(1 - 2 * TOP))
    top_error = days.underforecast_mw.ge(days.underforecast_mw.quantile(1 - 2 * TOP))
    large = origins.underforecast_mw.ge(origins.underforecast_mw.quantile(1 - TOP))
    return dict(rank_correlation=rho, top_decile_overlap_pct=100 * (top_ramp & top_error).sum() / top_error.sum(),
                ramp_coverage_pct=100 * origins.covered.mean(),
                ramp_coverage_large_underforecast_pct=100 * origins.covered[large].mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    panel = pd.read_csv(PROCESSED / "eia_hourly_panel.csv", parse_dates=["timestamp_utc"], low_memory=False)
    forecast = pd.read_csv(PROCESSED / "eia_demand_forecast.csv", parse_dates=["timestamp_utc"])
    regions = REGIONS[:1] if args.smoke else REGIONS
    rng = np.random.default_rng(SEED)
    rows, saved = [], []
    for region in regions:
        frame = hourly(region, panel, forecast)
        days = daily(frame)
        origins = origin_table(region, frame)
        point = statistics(days, origins)
        draws = []
        day_index, origin_index = block_indices(len(days), rng), block_indices(len(origins), rng)
        for draw in range(DRAWS // 10 if args.smoke else DRAWS):
            draws.append(statistics(days.iloc[day_index[draw]], origins.iloc[origin_index[draw]]))
        draws = pd.DataFrame(draws)
        record = dict(region=region, days=len(days), origins=len(origins),
                      demand_forecast_mape_pct=float(frame.absolute_error_pct.mean()),
                      mean_ramp_mw=float(days.ramp_mw.mean()), mean_underforecast_mw=float(days.underforecast_mw.mean()))
        for key, value in point.items():
            record[key] = value
            record[f"{key}_lower_95"], record[f"{key}_upper_95"] = np.nanquantile(draws[key], [.025, .975])
        rows.append(record)
        saved.append(days.assign(region=region).reset_index())
    summary = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    summary.to_csv(OUTPUT / f"ba_underforecast_summary{suffix}.csv", index=False)
    pd.concat(saved).to_csv(OUTPUT / f"ba_underforecast_daily{suffix}.csv", index=False)
    protocol = dict(regions=list(regions), local_day="fixed standard-time offset", daily_top_share=2 * TOP,
                    separate_midnight_origin_top_share=TOP,
                    bootstrap=dict(block_days=BLOCK, draws=DRAWS, seed=SEED),
                    allowance="24-hour online allowance issued at local midnight, 2023-2024 test windows")
    (OUTPUT / f"ba_underforecast_protocol{suffix}.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
