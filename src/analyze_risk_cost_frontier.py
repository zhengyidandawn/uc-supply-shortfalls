from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_results import PREDICTIONS, RESULTS, regional_thresholds


METHODS = ("history", "calendar_calibration", "quantile", "global_calibration", "state_calibration")
HORIZONS = (1, 4, 12, 24)
BLOCK_DAYS = (7, 30)
LOSS_RATIOS = (0.0, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
SEED = 20261122
POINT_OUTPUT = RESULTS / "risk_cost_frontier.csv"
INTERVAL_OUTPUT = RESULTS / "risk_cost_frontier_intervals.csv"
BREAK_EVEN_OUTPUT = RESULTS / "risk_cost_break_even_intervals.csv"
SUMMARY_OUTPUT = RESULTS / "risk_cost_frontier_summary.json"
ADAPTIVE_PREDICTIONS = RESULTS / "adaptive_conformal_predictions.csv.gz"
ADAPTIVE_OUTPUT = RESULTS / "risk_cost_adaptive_break_even.csv"


def metrics_by_block(frame: pd.DataFrame, peaks: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    regions = tuple(sorted(frame["region"].unique()))
    block_keys = frame[["window_start_utc", "block_offset"]].drop_duplicates().sort_values(
        ["window_start_utc", "block_offset"]
    ).reset_index(drop=True)
    block_lookup = pd.MultiIndex.from_frame(block_keys).get_indexer(
        pd.MultiIndex.from_frame(frame[["window_start_utc", "block_offset"]])
    )
    values = np.zeros((len(regions), len(block_keys), len(METHODS), 3), dtype=float)
    counts = np.zeros((len(regions), len(block_keys)), dtype=float)
    for region_index, region in enumerate(regions):
        selected = frame["region"].to_numpy() == region
        rows = frame.loc[selected]
        ids = block_lookup[selected]
        target = rows["target_mw"].to_numpy(float)[:, None]
        reserve = rows[list(METHODS)].to_numpy(float)
        shortage = np.maximum(target - reserve, 0.0)
        peak = peaks[(region, int(frame["horizon_h"].iloc[0]))]["pretest_peak_demand_mw"]
        scaled = np.stack((reserve / peak, shortage / peak, (target <= reserve).astype(float)), axis=-1)
        np.add.at(values[region_index], ids, scaled)
        np.add.at(counts[region_index], ids, 1.0)
    return values, counts, counts.sum(axis=1)


def summarize_horizon(frame: pd.DataFrame, peaks: dict, replicates: int, rng: np.random.Generator):
    horizon = int(frame["horizon_h"].iloc[0])
    point_rows, interval_rows, break_even_intervals = [], [], []
    frame = frame.copy()
    frame["block_offset"] = (
        (frame["timestamp_utc"] - frame["window_start_utc"]) // pd.Timedelta(days=7)
    ).astype(int)
    values, counts, _ = metrics_by_block(frame, peaks)
    regions = tuple(sorted(frame["region"].unique()))
    point_metrics = values.sum(axis=1) / counts.sum(axis=1)[:, None, None]
    point_metrics = point_metrics.mean(axis=0)

    for method_index, method in enumerate(METHODS):
        reserve, shortage, coverage = point_metrics[method_index]
        point_rows.append({
            "horizon_h": horizon, "method": method, "reserve_pct_peak": reserve * 100,
            "mean_shortfall_pct_peak": shortage * 100, "coverage_pct": coverage * 100,
        })

    for days in BLOCK_DAYS:
        working = frame.copy()
        working["block_offset"] = (
            (working["timestamp_utc"] - working["window_start_utc"]) // pd.Timedelta(days=days)
        ).astype(int)
        block_keys = working[["window_start_utc", "block_offset"]].drop_duplicates().sort_values(
            ["window_start_utc", "block_offset"]
        ).reset_index(drop=True)
        block_lookup = pd.MultiIndex.from_frame(block_keys).get_indexer(
            pd.MultiIndex.from_frame(working[["window_start_utc", "block_offset"]])
        )
        block_count = len(block_keys)
        block_values = np.zeros((len(regions), block_count, len(METHODS), 3), dtype=float)
        block_rows = np.zeros((len(regions), block_count), dtype=float)
        for region_index, region in enumerate(regions):
            selected = working["region"].to_numpy() == region
            rows = working.loc[selected]
            ids = block_lookup[selected]
            target = rows["target_mw"].to_numpy(float)[:, None]
            reserve = rows[list(METHODS)].to_numpy(float)
            shortage = np.maximum(target - reserve, 0.0)
            peak = peaks[(region, horizon)]["pretest_peak_demand_mw"]
            scaled = np.stack((reserve / peak, shortage / peak, (target <= reserve).astype(float)), axis=-1)
            np.add.at(block_values[region_index], ids, scaled)
            np.add.at(block_rows[region_index], ids, 1.0)
        weights = rng.multinomial(block_count, np.full(block_count, 1 / block_count), size=replicates)
        metric_draws = np.zeros((replicates, len(METHODS), 3), dtype=float)
        for region_index in range(len(regions)):
            draws = weights @ block_values[region_index].reshape(block_count, -1)
            draw_counts = weights @ block_rows[region_index]
            metric_draws += (draws / draw_counts[:, None]).reshape(replicates, len(METHODS), 3) / len(regions)

        for ratio in LOSS_RATIOS:
            point_loss = point_metrics[:, 0] + ratio * point_metrics[:, 1]
            draw_loss = metric_draws[:, :, 0] + ratio * metric_draws[:, :, 1]
            best = np.argmin(draw_loss, axis=1)
            for method_index, method in enumerate(METHODS):
                difference = draw_loss[:, method_index] - np.min(draw_loss, axis=1)
                lo, hi = np.quantile(difference, [0.025, 0.975])
                interval_rows.append({
                    "horizon_h": horizon, "block_days": days, "shortfall_cost_ratio": ratio,
                    "method": method, "mean_loss_pct_peak": point_loss[method_index] * 100,
                    "mean_regret_pct_peak": difference.mean() * 100,
                    "regret_lower_95": lo * 100, "regret_upper_95": hi * 100,
                    "best_probability": float(np.mean(best == method_index)),
                    "replicates": replicates,
                })
        for first_index, first in enumerate(METHODS):
            for second_index in range(first_index + 1, len(METHODS)):
                second = METHODS[second_index]
                reserve_difference = point_metrics[first_index, 0] - point_metrics[second_index, 0]
                shortfall_difference = point_metrics[first_index, 1] - point_metrics[second_index, 1]
                if reserve_difference * shortfall_difference >= 0:
                    continue
                draw_reserve_difference = metric_draws[:, first_index, 0] - metric_draws[:, second_index, 0]
                draw_shortfall_difference = metric_draws[:, first_index, 1] - metric_draws[:, second_index, 1]
                eligible = draw_reserve_difference * draw_shortfall_difference < 0
                ratios = -draw_reserve_difference[eligible] / draw_shortfall_difference[eligible]
                ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
                if len(ratios):
                    lower, upper = np.quantile(ratios, [0.025, 0.975])
                    break_even_intervals.append({
                        "horizon_h": horizon, "block_days": days,
                        "method_a": first, "method_b": second,
                        "break_even_shortfall_cost_ratio": -reserve_difference / shortfall_difference,
                        "lower_95": float(lower), "upper_95": float(upper),
                        "valid_bootstrap_fraction": len(ratios) / replicates,
                        "replicates": replicates,
                    })
    return point_rows, interval_rows, break_even_intervals


def break_even_rows(points: pd.DataFrame) -> list[dict]:
    output = []
    for horizon, group in points.groupby("horizon_h"):
        indexed = group.set_index("method")
        for first_index, first in enumerate(METHODS):
            for second in METHODS[first_index + 1:]:
                reserve_difference = indexed.loc[first, "reserve_pct_peak"] - indexed.loc[second, "reserve_pct_peak"]
                shortage_difference = indexed.loc[first, "mean_shortfall_pct_peak"] - indexed.loc[second, "mean_shortfall_pct_peak"]
                if reserve_difference * shortage_difference < 0:
                    ratio = -reserve_difference / shortage_difference
                    output.append({
                        "horizon_h": int(horizon), "lower_reserve_method": first if reserve_difference < 0 else second,
                        "lower_shortfall_method": first if shortage_difference < 0 else second,
                        "break_even_shortfall_cost_ratio": float(ratio),
                        "reserve_difference_pct_peak": float(reserve_difference),
                        "shortfall_difference_pct_peak": float(shortage_difference),
                    })
    return output


def adaptive_break_even(peaks: dict, replicates: int, rng: np.random.Generator, smoke: bool):
    adaptive = pd.read_csv(ADAPTIVE_PREDICTIONS, parse_dates=["timestamp_utc", "window_start_utc"])
    if smoke:
        adaptive = adaptive.loc[(adaptive["region"] == "ERCO") & (adaptive["horizon_h"] == 1)].copy()
    rows = []
    for horizon, group in adaptive.groupby("horizon_h", sort=True):
        group = group.copy()
        group["timestamp_utc"] = pd.to_datetime(group["timestamp_utc"], utc=True)
        group["window_start_utc"] = pd.to_datetime(group["window_start_utc"], utc=True)
        group["block_offset"] = (
            (group["timestamp_utc"] - group["window_start_utc"]) // pd.Timedelta(days=7)
        ).astype(int)
        regions = tuple(sorted(group["region"].unique()))
        point_delta = np.zeros(2, dtype=float)
        region_delta = []
        for region in regions:
            local = group.loc[group["region"] == region]
            peak = peaks[(region, int(horizon))]["pretest_peak_demand_mw"]
            target = local["target_mw"].to_numpy(float)
            adaptive_reserve = local["adaptive_reserve_mw"].to_numpy(float)
            global_reserve = local["global_calibration"].to_numpy(float)
            adaptive_shortage = np.maximum(target - adaptive_reserve, 0.0)
            global_shortage = np.maximum(target - global_reserve, 0.0)
            delta = np.array([
                (adaptive_reserve - global_reserve).mean() / peak,
                (adaptive_shortage - global_shortage).mean() / peak,
            ])
            region_delta.append(delta)
        point_delta = np.mean(region_delta, axis=0)
        point_ratio = -point_delta[0] / point_delta[1] if point_delta[0] > 0 and point_delta[1] < 0 else np.nan

        for days in BLOCK_DAYS:
            working = group.copy()
            working["block_offset"] = (
                (working["timestamp_utc"] - working["window_start_utc"]) // pd.Timedelta(days=days)
            ).astype(int)
            block_keys = working[["window_start_utc", "block_offset"]].drop_duplicates().sort_values(
                ["window_start_utc", "block_offset"]
            ).reset_index(drop=True)
            block_lookup = pd.MultiIndex.from_frame(block_keys).get_indexer(
                pd.MultiIndex.from_frame(working[["window_start_utc", "block_offset"]])
            )
            block_count = len(block_keys)
            weights = rng.multinomial(block_count, np.full(block_count, 1 / block_count), size=replicates)
            region_draws = []
            for region in regions:
                selected = working["region"].to_numpy() == region
                local = working.loc[selected]
                ids = block_lookup[selected]
                peak = peaks[(region, int(horizon))]["pretest_peak_demand_mw"]
                target = local["target_mw"].to_numpy(float)
                adaptive_reserve = local["adaptive_reserve_mw"].to_numpy(float)
                global_reserve = local["global_calibration"].to_numpy(float)
                diff = np.column_stack((
                    (adaptive_reserve - global_reserve) / peak,
                    (np.maximum(target - adaptive_reserve, 0.0)
                     - np.maximum(target - global_reserve, 0.0)) / peak,
                ))
                block_sums = np.zeros((block_count, 2), dtype=float)
                block_n = np.zeros(block_count, dtype=float)
                np.add.at(block_sums, ids, diff)
                np.add.at(block_n, ids, 1.0)
                region_draws.append((weights @ block_sums) / (weights @ block_n)[:, None])
            draws = np.mean(region_draws, axis=0)
            eligible = (draws[:, 0] > 0) & (draws[:, 1] < 0)
            ratios = -draws[eligible, 0] / draws[eligible, 1]
            ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
            lower, upper = np.quantile(ratios, [0.025, 0.975]) if len(ratios) else (np.nan, np.nan)
            rows.append({
                "horizon_h": int(horizon), "block_days": days,
                "adaptive_minus_global_reserve_pct_peak": point_delta[0] * 100,
                "adaptive_minus_global_shortfall_pct_peak": point_delta[1] * 100,
                "break_even_shortfall_cost_ratio": point_ratio,
                "lower_95": lower, "upper_95": upper,
                "valid_bootstrap_fraction": len(ratios) / replicates,
                "replicates": replicates,
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate rolling reserve--shortfall decision frontiers.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 20:
        parser.error("--bootstrap must be at least 20")

    frame = pd.read_csv(PREDICTIONS, usecols=[
        "region", "horizon_h", "timestamp_utc", "window_start_utc", "target_mw", *METHODS,
    ])
    for column in ("timestamp_utc", "window_start_utc"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    if args.smoke:
        frame = frame.loc[(frame["region"] == "ERCO") & (frame["horizon_h"] == 1)].copy()
    first_test = frame["window_start_utc"].min()
    peaks = regional_thresholds(first_test)
    rng = np.random.default_rng(SEED)
    point_rows, interval_rows, break_even_intervals = [], [], []
    for horizon, group in frame.groupby("horizon_h", sort=True):
        if args.smoke and horizon != 1:
            continue
        points, intervals, break_evens = summarize_horizon(
            group, peaks, 100 if args.smoke else args.bootstrap, rng
        )
        point_rows.extend(points)
        interval_rows.extend(intervals)
        break_even_intervals.extend(break_evens)
    adaptive_rows = adaptive_break_even(peaks, 100 if args.smoke else args.bootstrap, rng, args.smoke)
    point = pd.DataFrame(point_rows)
    intervals = pd.DataFrame(interval_rows)
    break_even = pd.DataFrame(break_even_intervals)
    assert np.isfinite(point.select_dtypes(include=[np.number])).all().all()
    assert np.isfinite(intervals.select_dtypes(include=[np.number])).all().all()
    assert (intervals["regret_lower_95"] <= intervals["regret_upper_95"]).all()
    assert point["coverage_pct"].between(0, 100).all()
    assert (intervals["mean_regret_pct_peak"] >= -1e-10).all()
    assert (break_even["valid_bootstrap_fraction"].between(0, 1)).all()
    adaptive_frame = pd.DataFrame(adaptive_rows)
    best_probability = intervals.groupby(["horizon_h", "block_days", "shortfall_cost_ratio"])[
        "best_probability"
    ].sum()
    assert np.allclose(best_probability.to_numpy(), 1.0)
    summary = {"status": "smoke_passed" if args.smoke else "completed",
               "question": "How does the selected calibration change with the relative cost assigned to mean ramp shortfall?",
               "loss_definition": "mean reserve proxy / pretest peak demand + lambda * mean positive ramp shortfall / pretest peak demand",
               "lambda_interpretation": "Relative marginal penalty per unit of mean ramp shortfall compared with one unit of reserve proxy.",
               "methods": list(METHODS), "loss_ratios": list(LOSS_RATIOS),
               "bootstrap_block_days": list(BLOCK_DAYS), "bootstrap_replicates": 100 if args.smoke else args.bootstrap,
               "equal_area_weighting": True,
               "break_even_pairs": break_even_rows(point),
               "scope": "Decision sensitivity over observed ramp proxies; lambda is a scenario parameter, not a measured market price."}
    if not args.smoke:
        point.to_csv(POINT_OUTPUT, index=False)
        intervals.to_csv(INTERVAL_OUTPUT, index=False)
        break_even.to_csv(BREAK_EVEN_OUTPUT, index=False)
        adaptive_frame.to_csv(ADAPTIVE_OUTPUT, index=False)
        SUMMARY_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "point_estimates": point.to_dict(orient="records"),
                      "break_even_intervals": break_even.to_dict(orient="records"),
                      "adaptive_feedback_break_even": adaptive_frame.to_dict(orient="records"),
                      "example_intervals": intervals.head(12).to_dict(orient="records")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
