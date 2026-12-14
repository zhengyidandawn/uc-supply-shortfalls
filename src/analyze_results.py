from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PANEL = ROOT / "data" / "processed" / "eia_noaa_reliability_panel.csv"
PREDICTIONS = RESULTS / "rolling_hourly_predictions_v3.csv.gz"
WINDOW_METRICS = RESULTS / "rolling_window_metrics_v3.csv"
BOOTSTRAP_OUTPUT = RESULTS / "rolling_bootstrap_intervals_v3.csv"
STRATA_OUTPUT = RESULTS / "rolling_strata_summary_v3.csv"
STRATA_BOOTSTRAP_OUTPUT = RESULTS / "rolling_strata_bootstrap_intervals_v3.csv"
SUMMARY_OUTPUT = RESULTS / "rolling_evidence_assessment_v3.json"
METHODS = ("history", "calendar_calibration", "quantile", "global_calibration", "state_calibration")
PAIRS = {
    "state_minus_global": ("state_calibration", "global_calibration"),
    "global_minus_history": ("global_calibration", "history"),
    "global_minus_calendar": ("global_calibration", "calendar_calibration"),
    "global_minus_raw": ("global_calibration", "quantile"),
}
METRICS = ("coverage", "mean_reserve_mw", "mean_shortage_mw", "quantile_loss_mw")
HORIZONS = (1, 4, 12, 24)
PRIMARY_LEVEL = 0.95
BLOCK_DAYS = (7, 30)


def regional_thresholds(test_start: pd.Timestamp) -> dict[tuple[str, int], dict[str, float]]:
    target_columns = [f"target_upward_net_load_ramp_{horizon}h_mw" for horizon in HORIZONS]
    panel = pd.read_csv(
        PANEL,
        usecols=["timestamp_utc", "region", "demand_mwh", "weather_temperature_c", "renewable_share_lag_1_pct", *target_columns],
    )
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    baseline = panel.loc[panel["timestamp_utc"] < test_start]
    thresholds = {}
    for region, rows in baseline.groupby("region"):
        for horizon, target_column in zip(HORIZONS, target_columns, strict=True):
            complete = rows.loc[rows["timestamp_utc"] + pd.Timedelta(hours=horizon) < test_start, target_column]
            thresholds[(region, horizon)] = {
                "temperature_p90_c": float(rows["weather_temperature_c"].quantile(0.90)),
                "renewables_p90_pct": float(rows["renewable_share_lag_1_pct"].quantile(0.90)),
                "ramp_p90_mw": float(complete.quantile(0.90)),
                "pretest_peak_demand_mw": float(rows["demand_mwh"].max()),
            }
    return thresholds


def metric_values(frame: pd.DataFrame) -> np.ndarray:
    target = frame["target_mw"].to_numpy()[:, None]
    reserve = frame[list(METHODS)].to_numpy()
    shortage = np.maximum(target - reserve, 0.0)
    quantile_loss = PRIMARY_LEVEL * shortage + (1 - PRIMARY_LEVEL) * np.maximum(reserve - target, 0.0)
    return np.stack((target <= reserve, reserve, shortage, quantile_loss), axis=-1)


def block_resamples(
    frame: pd.DataFrame, days: int, replicates: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    offset = (frame["timestamp_utc"] - frame["window_start_utc"]) // pd.Timedelta(days=days)
    block_ids, blocks = pd.factorize(pd.MultiIndex.from_arrays([frame["window_start_utc"], offset]))
    weights = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=replicates)
    return block_ids, weights


def estimate_with_intervals(
    values: np.ndarray,
    block_ids: np.ndarray,
    weights: np.ndarray,
    method_pairs: dict[str, tuple[str, str]],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    block_counts = np.bincount(block_ids, minlength=weights.shape[1])
    sums = np.zeros((weights.shape[1], len(METHODS), len(METRICS)))
    np.add.at(sums, block_ids, values)
    counts = weights @ block_counts
    draws = (weights[counts > 0] @ sums.reshape(len(block_counts), -1)) / counts[counts > 0, None]
    draws = draws.reshape(-1, len(METHODS), len(METRICS))
    if not len(draws):
        raise ValueError("No bootstrap draw contains stratum observations")
    point = values.mean(axis=0)
    estimates = {}
    for index, method in enumerate(METHODS):
        lower, upper = np.quantile(draws[:, index], [0.025, 0.975], axis=0)
        estimates[method] = (point[index], lower, upper)
    for name, (left, right) in method_pairs.items():
        first, second = METHODS.index(left), METHODS.index(right)
        lower, upper = np.quantile(draws[:, first] - draws[:, second], [0.025, 0.975], axis=0)
        estimates[name] = (point[first] - point[second], lower, upper)
    return estimates


def summarize_group(
    frame: pd.DataFrame,
    limits: dict[str, float],
    replicates: int,
    rng: np.random.Generator,
) -> tuple[list[dict], list[dict], list[dict]]:
    values = metric_values(frame)
    resamples = {days: block_resamples(frame, days, replicates, rng) for days in BLOCK_DAYS}
    masks = {
        "all": np.ones(len(frame), dtype=bool),
        "hot_conditions": frame["temperature_c"].to_numpy() >= limits["temperature_p90_c"],
        "high_renewable_share": frame["renewable_share_pct"].to_numpy() >= limits["renewables_p90_pct"],
        "realized_upper_ramp": frame["target_mw"].to_numpy() >= limits["ramp_p90_mw"],
    }
    key = {"region": frame["region"].iloc[0], "horizon_h": int(frame["horizon_h"].iloc[0]), "quantile": PRIMARY_LEVEL}
    estimates, overall_intervals, stratum_intervals = [], [], []
    for name, mask in masks.items():
        subset = values[mask]
        count = len(subset)
        if not count:
            raise ValueError(f"Empty stratum {name} in {key}")
        peak = limits["pretest_peak_demand_mw"]
        for index, method in enumerate(METHODS):
            coverage, reserve, shortage, loss = subset[:, index, :].mean(axis=0)
            tail_count = math.ceil(0.05 * count)
            tail = float(np.partition(subset[:, index, 2], count - tail_count)[-tail_count:].mean())
            estimates.append({
                **key, "stratum": name, "method": method, "n": count,
                "rolling_windows": frame.loc[mask, "window_start_utc"].nunique(),
                "coverage": coverage, "mean_reserve_mw": reserve,
                "mean_shortage_mw": shortage, "mean_worst_5pct_shortage_mw": tail,
                "quantile_loss_mw": loss, "reserve_pct_pretest_peak": reserve / peak * 100,
                "shortage_pct_pretest_peak": shortage / peak * 100,
                "worst_5pct_shortage_pct_pretest_peak": tail / peak * 100, **limits,
            })
        for days, (block_ids, weights) in resamples.items():
            pairs = PAIRS if name == "all" else {"state_minus_global": PAIRS["state_minus_global"]}
            intervals = estimate_with_intervals(subset, block_ids[mask], weights, pairs)
            destination = overall_intervals if name == "all" else stratum_intervals
            for method, (point, lower, upper) in intervals.items():
                destination.extend(
                    {
                        **key, "stratum": name, "method": method, "metric": metric, "n": count,
                        "estimate": point[index], "lower_95": lower[index], "upper_95": upper[index],
                        "block_days": days, "bootstrap_replicates": replicates,
                    }
                    for index, metric in enumerate(METRICS)
                )
    return estimates, overall_intervals, stratum_intervals


def audit_predictions(hourly: pd.DataFrame, windows: pd.DataFrame) -> None:
    starts = pd.to_datetime(windows["window_start_utc"], utc=True)
    checks = {
        "training_target_cutoff": (pd.to_datetime(windows["last_training_target_utc"], utc=True) < starts - pd.Timedelta(days=30)).all(),
        "calibration_target_cutoff": (pd.to_datetime(windows["last_calibration_target_utc"], utc=True) < starts).all(),
        "unique_test_forecast": not hourly.duplicated(["region", "horizon_h", "timestamp_utc"]).any(),
        "origins_within_test_window": (
            (hourly["timestamp_utc"] >= hourly["window_start_utc"])
            & (hourly["timestamp_utc"] < hourly["window_start_utc"] + pd.Timedelta(days=30))
        ).all(),
        "finite_nonnegative_targets_and_reserves": (np.isfinite(hourly[["target_mw", *METHODS]]) & (hourly[["target_mw", *METHODS]] >= 0)).to_numpy().all(),
    }
    window_keys = ["region", "horizon_h", "window_start_utc"]
    primary = windows.loc[windows["quantile"] == PRIMARY_LEVEL].copy()
    primary["window_start_utc"] = starts.loc[primary.index]
    metrics = primary.pivot(index=window_keys, columns="method", values="n")
    counts = hourly.groupby(window_keys).size()
    checks["common_scoring_sample"] = (
        metrics.index.equals(counts.index)
        and set(metrics.columns) == set(METHODS)
        and metrics.eq(counts, axis="index").to_numpy().all()
    )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Prediction audit failed: {failed}")


def evidence_counts(intervals: pd.DataFrame, strata: pd.DataFrame) -> list[dict]:
    contrasts = pd.concat([intervals, strata], ignore_index=True)
    contrasts = contrasts.loc[contrasts["method"].isin(PAIRS)]
    records = []
    for (days, stratum, method, metric), subset in contrasts.groupby(["block_days", "stratum", "method", "metric"]):
        records.append({
            "block_days": int(days), "stratum": stratum, "comparison": method, "metric": metric,
            "tested_region_horizon_pairs": len(subset),
            "point_estimates_above_zero": int((subset["estimate"] > 0).sum()),
            "intervals_above_zero": int((subset["lower_95"] > 0).sum()),
            "intervals_below_zero": int((subset["upper_95"] < 0).sum()),
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and quantify the uncertainty of completed rolling forecasts.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2")

    hourly = pd.read_csv(PREDICTIONS, parse_dates=["timestamp_utc", "window_start_utc"])
    windows = pd.read_csv(WINDOW_METRICS)
    audit_predictions(hourly, windows)
    test_start = hourly["window_start_utc"].min()
    thresholds = regional_thresholds(test_start)
    rng = np.random.default_rng(args.seed)
    groups = hourly.groupby(["region", "horizon_h"], sort=True)
    if args.smoke:
        region, horizon = "ERCO", 24
        frame = groups.get_group((region, horizon))
        estimates, intervals, strata = summarize_group(frame, thresholds[(region, horizon)], 24, rng)
        actual = pd.DataFrame(intervals + strata)
        assert len(estimates) == 4 * len(METHODS)
        assert np.isfinite(actual[["estimate", "lower_95", "upper_95"]]).to_numpy().all()
        assert (actual["lower_95"] <= actual["upper_95"]).all()
        direct = float((frame["target_mw"] <= frame["global_calibration"]).mean())
        computed = actual.loc[(actual["stratum"] == "all") & (actual["method"] == "global_calibration") & (actual["metric"] == "coverage"), "estimate"]
        assert np.allclose(computed, direct)
        print("Analysis smoke passed: full timestamp and common-sample audit; finite 7- and 30-day paired intervals for ERCO/24h.")
        return

    point_rows, interval_rows, stratum_interval_rows = [], [], []
    for (region, horizon), frame in groups:
        estimates, intervals, strata = summarize_group(frame, thresholds[(region, horizon)], args.bootstrap, rng)
        point_rows.extend(estimates)
        interval_rows.extend(intervals)
        stratum_interval_rows.extend(strata)
    point = pd.DataFrame(point_rows)
    intervals = pd.DataFrame(interval_rows)
    strata_intervals = pd.DataFrame(stratum_interval_rows)
    point.to_csv(STRATA_OUTPUT, index=False)
    intervals.to_csv(BOOTSTRAP_OUTPUT, index=False)
    strata_intervals.to_csv(STRATA_BOOTSTRAP_OUTPUT, index=False)

    overall = point.loc[point["stratum"] == "all"]
    average = overall.groupby(["horizon_h", "method"], as_index=False)[
        ["coverage", "reserve_pct_pretest_peak", "shortage_pct_pretest_peak", "worst_5pct_shortage_pct_pretest_peak"]
    ].mean()
    report = {
        "status": "completed", "primary_quantile": PRIMARY_LEVEL,
        "test_origin_first_utc": hourly["timestamp_utc"].min().isoformat(),
        "test_origin_last_utc": hourly["timestamp_utc"].max().isoformat(),
        "hourly_forecast_origins_across_region_horizon_pairs": len(hourly),
        "bootstrap": {
            "replicates": args.bootstrap, "block_days": list(BLOCK_DAYS), "seed": args.seed,
            "resampling_unit": "Nonoverlapping time blocks within 30-day windows; the final block may be shorter.",
            "paired_method_comparisons": True, "pointwise_intervals": True,
        },
        "thresholds": "Region-specific pretest 90th percentiles, estimated using observations ending before the first test window.",
        "point_estimates_by_region_horizon_method": overall.to_dict(orient="records"),
        "equal_region_average_by_horizon_method": average.to_dict(orient="records"),
        "paired_interval_counts": evidence_counts(intervals, strata_intervals),
    }
    SUMMARY_OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Analyzed {len(hourly):,} forecast origins; wrote {len(intervals):,} overall and {len(strata_intervals):,} stratum intervals.")


if __name__ == "__main__":
    main()
