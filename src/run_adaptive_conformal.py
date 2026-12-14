from __future__ import annotations

import argparse
import json
import math
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_results import PREDICTIONS, RESULTS
from run_study import (CALIBRATION_DAYS, FEATURES, LOOKBACK_DAYS, TEST_DAYS,
                       empirical_higher, make_model)


METHOD = "global_calibration"
LEVEL = 0.95


def adaptive_reserves(
    initial_target: np.ndarray, initial_forecast: np.ndarray,
    future_target: np.ndarray, future_forecast: np.ndarray, future_times: np.ndarray, *,
    gamma: float, horizon: int, initial_reserve: np.ndarray | None = None,
    initial_times: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    residuals = initial_target - initial_forecast
    residuals = residuals[np.isfinite(residuals)]
    if not len(residuals) or not np.isfinite(future_forecast).all() or not np.isfinite(future_target).all():
        raise ValueError("Insufficient finite calibration residuals or invalid forecasts")
    if len(future_target) != len(future_forecast) or len(future_target) != len(future_times):
        raise ValueError("Future targets, forecasts and timestamps must have matching lengths")
    scores = residuals.copy()
    error_level = 1 - LEVEL
    alpha_state = error_level
    reserves = []
    misses = []
    pending: list[tuple[np.datetime64, float, float, float]] = []
    if initial_reserve is not None or initial_times is not None:
        if initial_reserve is None or initial_times is None or not (
            len(initial_target) == len(initial_reserve) == len(initial_times)
        ):
            raise ValueError("Initial targets, reserves and timestamps must align")
        scores = np.empty(0, dtype=float)
        pending.extend(
            (origin + np.timedelta64(horizon, "h"), float(target), float(target - forecast), float(reserve))
            for target, forecast, reserve, origin in zip(initial_target, initial_forecast, initial_reserve,
                                                          initial_times, strict=True)
        )
    for index, (target, forecast, current_time) in enumerate(
        zip(future_target, future_forecast, future_times, strict=True)
    ):
        while pending and pending[0][0] <= current_time:
            _, released_target, released_residual, released_reserve = pending.pop(0)
            scores = np.append(scores, released_residual)
            alpha_state = float(np.clip(
                alpha_state + gamma * (error_level - float(released_target > released_reserve)), 0.01, 0.99
            ))
        quantile_level = float(np.clip(1 - alpha_state, 0.01, 0.99))
        if not len(scores):
            raise ValueError("No residuals have matured by the first scored forecast")
        rank = min(len(scores), max(1, math.ceil((len(scores) + 1) * quantile_level)))
        offset = float(np.partition(scores, rank - 1)[rank - 1])
        reserve = max(0.0, float(forecast) + offset)
        miss = float(target > reserve)
        reserves.append(reserve)
        misses.append(miss)
        pending.append((current_time + np.timedelta64(horizon, "h"), float(target), float(target - forecast), reserve))
    return np.asarray(reserves), np.asarray(misses)


def produce_window(frame: pd.DataFrame, region: str, horizon: int, alpha: float = LEVEL,
                   max_windows: int | None = None) -> tuple[pd.DataFrame, int]:
    target_column = f"target_upward_net_load_ramp_{horizon}h_mw"
    regional = frame.loc[frame["region"] == region].copy()
    regional["timestamp_utc"] = pd.to_datetime(regional["timestamp_utc"], utc=True)
    for column in [*FEATURES, target_column]:
        regional[column] = pd.to_numeric(regional[column], errors="coerce")
    eligible = regional.loc[np.isfinite(regional[[*FEATURES, target_column]]).all(axis=1)].copy()
    eligible = eligible.sort_values("timestamp_utc").reset_index(drop=True)
    target_ends = eligible["timestamp_utc"] + pd.Timedelta(hours=horizon)
    first_test = regional["timestamp_utc"].min().normalize() + pd.Timedelta(days=LOOKBACK_DAYS)
    windows = []
    cursor = first_test
    last_time = regional["timestamp_utc"].max()
    while cursor + pd.Timedelta(days=TEST_DAYS) <= last_time:
        windows.append(cursor)
        cursor += pd.Timedelta(days=TEST_DAYS)
    if max_windows is not None:
        windows = windows[:max_windows]
    index = pd.DatetimeIndex(eligible["timestamp_utc"])
    x = eligible[FEATURES].to_numpy(float)
    y = eligible[target_column].to_numpy(float)
    local_hours = eligible["local_hour"].to_numpy(dtype=np.int64)
    output = []
    for window_index, start in enumerate(windows):
        end = start + pd.Timedelta(days=TEST_DAYS)
        cal_start = start - pd.Timedelta(days=CALIBRATION_DAYS)
        train_start = start - pd.Timedelta(days=LOOKBACK_DAYS)
        train_idx = np.flatnonzero((index >= train_start) & (target_ends < cal_start))
        cal_idx = np.flatnonzero((index >= cal_start) & (target_ends < start))
        test_idx = np.flatnonzero((index >= start) & (index < end))
        model = make_model(alpha, 20260309 + int(alpha * 1000) + horizon * 100 + window_index)
        model.fit(pd.DataFrame(x[train_idx], columns=FEATURES), y[train_idx])
        cal_base = np.maximum(0, model.predict(pd.DataFrame(x[cal_idx], columns=FEATURES)))
        test_base = np.maximum(0, model.predict(pd.DataFrame(x[test_idx], columns=FEATURES)))
        cal_residual = y[cal_idx] - cal_base
        global_offset = empirical_higher(cal_residual, alpha)
        calendar_samples = [y[train_idx][eligible.iloc[train_idx]["local_hour"].to_numpy() == hour]
                            for hour in range(24)]
        calendar_quantiles = np.array([
            empirical_higher(sample if len(sample) else y[train_idx], alpha) for sample in calendar_samples
        ])
        calendar_residual = y[cal_idx] - calendar_quantiles[local_hours[cal_idx]]
        calendar_offset = empirical_higher(calendar_residual, alpha)
        calendar_base = calendar_quantiles[local_hours[test_idx]] + calendar_offset
        state_breaks = np.quantile(cal_base, [1 / 3, 2 / 3])
        cal_state = np.digitize(cal_base, state_breaks, right=True)
        test_state = np.digitize(test_base, state_breaks, right=True)
        adjustments = []
        for state in range(3):
            selected = cal_residual[cal_state == state]
            adjustments.append(empirical_higher(selected, alpha) if len(selected) >= 100 else global_offset)
        output.append(pd.DataFrame({
            "timestamp_utc": index[test_idx].astype(str),
            "window_start_utc": start.isoformat(),
            "target_mw": y[test_idx],
            "region": region,
            "horizon_h": horizon,
            "history": np.full(len(test_idx), empirical_higher(y[cal_idx], alpha)),
            "calendar_calibration": np.maximum(0, calendar_base),
            "quantile": test_base,
            "global_calibration": np.maximum(0, test_base + global_offset),
            "state_calibration": np.maximum(0, test_base + np.asarray(adjustments)[test_state]),
        }))
    if not output:
        raise ValueError(f"No rolling test windows for {region} at {horizon} hours")
    return pd.concat(output, ignore_index=True), len(windows)


def smoke() -> dict:
    initial_y = np.array([1., 3., 2., 5., 4., 6., 2., 1., 3., 4., 6., 5., 2., 3., 4., 7.])
    initial_q = np.full(len(initial_y), 2.5)
    test_q = np.array([2., 3., 3., 5.])
    test_y = np.array([2., 2., 5., 8.])
    times = np.array(["2026-01-01T00", "2026-01-01T01", "2026-01-01T04", "2026-01-01T05"], dtype="datetime64[h]")
    initial_times = np.array([f"2025-12-31T{i:02}" for i in range(8)], dtype="datetime64[h]")
    initial_reserve = initial_q[:8] + 1.0
    a, misses = adaptive_reserves(initial_y[:8], initial_q[:8], test_y, test_q, times, gamma=0.005, horizon=2,
                                  initial_reserve=initial_reserve, initial_times=initial_times)
    b, _ = adaptive_reserves(initial_y[:8] + 100., initial_q[:8] + 100., test_y + 100., test_q + 100., times,
                             gamma=0.005, horizon=2, initial_reserve=initial_reserve + 100.,
                             initial_times=initial_times)
    assert a.shape == test_q.shape and np.isfinite(a).all() and (a >= test_q).all()
    assert set(np.unique(misses)) <= {0., 1.}
    np.testing.assert_allclose(b - 100., a)
    return {"status": "passed", "scope": "one synthetic residual stream", "n": len(a),
            "reserve_min": float(a.min()), "reserve_max": float(a.max()),
            "translation_invariance": True, "all_finite_nonnegative_adjustments": True}


def evaluate(frame: pd.DataFrame, gamma: float, warmup: int) -> tuple[dict, np.ndarray, int]:
    forecasts = frame[METHOD].to_numpy(float)
    target = frame["target_mw"].to_numpy(float)
    horizon = int(frame["horizon_h"].iloc[0])
    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True).to_numpy(dtype="datetime64[ns]")
    calibration_ready = timestamps[warmup - 1] + np.timedelta64(horizon, "h")
    score_start = int(np.searchsorted(timestamps, calibration_ready, side="left"))
    if score_start >= len(frame):
        raise ValueError("No forecast origins remain after warm-up outcomes mature")
    reserve, _ = adaptive_reserves(target[:warmup], forecasts[:warmup], target[score_start:],
                                   forecasts[score_start:], timestamps[score_start:], gamma=gamma, horizon=horizon,
                                   initial_reserve=frame["state_calibration"].to_numpy(float)[:warmup],
                                   initial_times=timestamps[:warmup])
    target = target[score_start:]
    shortage = np.maximum(target - reserve, 0)
    baseline = frame["global_calibration"].to_numpy(float)[score_start:]
    return ({"coverage": float(np.mean(target <= reserve)), "mean_reserve_mw": float(reserve.mean()),
            "mean_shortage_mw": float(shortage.mean()), "mean_worst_5pct_shortage_mw": float(
                np.partition(shortage, len(shortage) - max(1, math.ceil(0.05 * len(shortage))))[
                    -max(1, math.ceil(0.05 * len(shortage))):].mean()),
            "n": int(len(target)), "baseline_coverage": float(np.mean(target <= baseline)),
            "baseline_mean_reserve_mw": float(baseline.mean())}, reserve, score_start)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.005)
    parser.add_argument("--warmup", type=int, default=720)
    parser.add_argument("--recompute", action="store_true", help="Recompute matched rolling quantile forecasts.")
    parser.add_argument("--reuse-rolling", action="store_true", help="Use saved matched rolling forecasts.")
    args = parser.parse_args()
    if args.smoke:
        report = smoke()
        panel_path = Path(PREDICTIONS).parents[1] / "data" / "processed" / "eia_noaa_reliability_panel.csv"
        panel = pd.read_csv(panel_path, low_memory=False)
        forecasts, _ = produce_window(panel, "ERCO", 1, max_windows=1)
        sample = forecasts.reset_index(drop=True)
        warmup = min(args.warmup, max(24, len(sample) // 3))
        sample["timestamp_utc"] = pd.to_datetime(sample["timestamp_utc"], utc=True)
        scored_start = int(sample["timestamp_utc"].searchsorted(
            sample.loc[warmup - 1, "timestamp_utc"] + pd.Timedelta(hours=1), side="left"))
        times = pd.to_datetime(sample["timestamp_utc"], utc=True).to_numpy(dtype="datetime64[ns]")
        reserve, _ = adaptive_reserves(
            sample["target_mw"].to_numpy(float)[:warmup], sample[METHOD].to_numpy(float)[:warmup],
            sample["target_mw"].to_numpy(float)[scored_start:], sample[METHOD].to_numpy(float)[scored_start:],
            times[scored_start:], gamma=args.gamma, horizon=1,
            initial_reserve=sample["state_calibration"].to_numpy(float)[:warmup], initial_times=times[:warmup])
        target = sample["target_mw"].to_numpy(float)[scored_start:]
        metrics = {"coverage": float(np.mean(target <= reserve)), "mean_reserve_mw": float(reserve.mean()),
                   "n": len(target)}
        if not np.isfinite(reserve).all() or (reserve < 0).any() or not 0.5 < metrics["coverage"] < 1:
            raise ValueError("Real-data smoke produced implausible reserves or coverage")
        report["real_data_smoke"] = {"status": "passed", "area": "ERCO", "horizon_h": 1,
                                     "test_window": sample["window_start_utc"].iloc[0], "warmup_n": warmup,
                                     "scored_origins": scored_start, **metrics}
        print(json.dumps(report, indent=2))
        return
    if args.recompute:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from threadpoolctl import threadpool_limits
        panel_path = Path(PREDICTIONS).parents[1] / "data" / "processed" / "eia_noaa_reliability_panel.csv"
        frame = pd.read_csv(panel_path, low_memory=False)
        tasks = [(region, horizon) for region in ("CISO", "ERCO", "ISNE", "MISO", "SWPP") for horizon in (1, 4, 12, 24)]
        worker_count = min(4, max(1, (os.cpu_count() or 4) // 4))
        outputs = {}
        with threadpool_limits(limits=2), ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {pool.submit(produce_window, frame, region, horizon): (region, horizon)
                       for region, horizon in tasks}
            for future in as_completed(futures):
                region, horizon = futures[future]
                outputs[(region, horizon)] = future.result()
                print(f"Recomputed global and tercile forecasts: {region} {horizon}h", flush=True)
        del frame
        base = pd.concat([forecasts for forecasts, _ in outputs.values()], ignore_index=True)
    elif args.reuse_rolling:
        base = pd.read_csv(PREDICTIONS, usecols=["timestamp_utc", "region", "horizon_h", "target_mw",
                                                "window_start_utc", "global_calibration", "state_calibration"])
    if args.recompute or args.reuse_rolling:
        base["timestamp_utc"] = pd.to_datetime(base["timestamp_utc"], utc=True)
        base["window_start_utc"] = pd.to_datetime(base["window_start_utc"], utc=True)
        adaptive_rows = []
        summary_rows = []
        for (region, horizon), group in base.groupby(["region", "horizon_h"], sort=True):
            group = group.sort_values(["window_start_utc", "timestamp_utc"]).reset_index(drop=True)
            windows = [window.sort_values("timestamp_utc").reset_index(drop=True)
                       for _, window in group.groupby("window_start_utc", sort=True)]
            if len(windows) < 2:
                raise ValueError(f"At least two rolling test windows are required for {region}/{horizon}h")
            initial = windows[0]
            future = pd.concat(windows[1:], ignore_index=True)
            init_target = initial["target_mw"].to_numpy(float)
            init_global = initial["global_calibration"].to_numpy(float)
            init_times = initial["timestamp_utc"].to_numpy(dtype="datetime64[ns]")
            future_target = future["target_mw"].to_numpy(float)
            future_global = future["global_calibration"].to_numpy(float)
            future_times = future["timestamp_utc"].to_numpy(dtype="datetime64[ns]")
            scored_start = int(np.searchsorted(
                future_times, init_times[-1] + np.timedelta64(int(horizon), "h"), side="left"
            ))
            if scored_start >= len(future):
                raise ValueError(f"No matured online scoring origins for {region}/{horizon}h")
            future = future.iloc[scored_start:].reset_index(drop=True)
            future_target = future_target[scored_start:]
            future_global = future_global[scored_start:]
            future_times = future_times[scored_start:]
            reserve, _ = adaptive_reserves(
                init_target, init_global, future_target, future_global, future_times,
                gamma=args.gamma, horizon=int(horizon), initial_reserve=init_global,
                initial_times=init_times,
            )
            scored_group = future.copy()
            scored_group["adaptive_reserve_mw"] = reserve
            adaptive_rows.append(scored_group)
            target = scored_group["target_mw"].to_numpy(float)
            reserve = scored_group["adaptive_reserve_mw"].to_numpy(float)
            global_reserve = scored_group["global_calibration"].to_numpy(float)
            summary_rows.append({"region": region, "horizon_h": int(horizon), "gamma": args.gamma,
                                 "warmup_n": len(initial), "wait_n": scored_start, "n": len(scored_group),
                                 "coverage": float(np.mean(target <= reserve)),
                                 "mean_reserve_mw": float(reserve.mean()),
                                 "mean_shortage_mw": float(np.maximum(target - reserve, 0).mean()),
                                 "baseline_coverage": float(np.mean(target <= global_reserve)),
                                 "baseline_mean_reserve_mw": float(global_reserve.mean())})
        base = pd.concat(adaptive_rows, ignore_index=True)
        base.to_csv(RESULTS / "adaptive_conformal_predictions.csv.gz", index=False, compression="gzip")
        pd.DataFrame(summary_rows).to_csv(RESULTS / "adaptive_conformal_window_metrics.csv", index=False)
        (RESULTS / "adaptive_conformal_recomputed_protocol.json").write_text(json.dumps({
            "forecast_recomputed": args.recompute, "model": "same LightGBM quantile configuration as rolling study",
            "training_calibration_test_days": [700, 30, 30], "origin_rows": int(len(base)),
            "rolling_windows": int(base["window_start_utc"].nunique()),
            "gamma": args.gamma, "initialization_n_per_area_horizon": {
                f"{row['region']}_{row['horizon_h']}h": row['warmup_n'] for row in summary_rows},
            "initialization_total": sum(row['warmup_n'] for row in summary_rows),
            "excluded_while_waiting": sum(row['wait_n'] for row in summary_rows),
            "first_scored_origin": "first eligible origin at or after the final initialization label release",
            "target_label_release": "timestamp_origin + horizon hours",
        }, indent=2), encoding="utf-8")
        print(f"Recomputed and evaluated {len(base)} matched origins across 20 groups.", flush=True)
        return
    frame = pd.read_csv(PREDICTIONS, usecols=["region", "horizon_h", "timestamp_utc", "window_start_utc",
                                               "target_mw", METHOD, "state_calibration"])
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    frame["window_start_utc"] = pd.to_datetime(frame["window_start_utc"], utc=True)
    frame = frame.sort_values(["region", "horizon_h", "window_start_utc", "timestamp_utc"])
    started = time.perf_counter()
    results = []
    for (region, horizon), group in frame.groupby(["region", "horizon_h"], sort=True):
        group = group.sort_values(["timestamp_utc"]).reset_index(drop=True)
        if len(group) <= args.warmup:
            continue
        metrics, reserve, score_start = evaluate(group, args.gamma, args.warmup)
        scored = group.iloc[score_start:].copy()
        scored["adaptive_reserve_mw"] = reserve
        scored["adaptive_shortfall_mw"] = np.maximum(scored["target_mw"].to_numpy() - reserve, 0)
        scored.to_csv(RESULTS / f"adaptive_{region}_{horizon}h.csv.gz", index=False, compression="gzip")
        results.append({"region": region, "horizon_h": int(horizon), "gamma": args.gamma,
                        "warmup_n": args.warmup, "method": "adaptive_conformal_residual", **metrics})
    output = pd.DataFrame(results)
    output.to_csv(RESULTS / "auxiliary_fixed_warmup_metrics.csv", index=False)
    summary = {"elapsed_seconds": round(time.perf_counter() - started, 3), "gamma": args.gamma,
               "warmup_n": args.warmup, "group_count": len(output), "results": output.to_dict(orient="records"),
               "area_mean": output.groupby(["horizon_h"])[["coverage", "mean_reserve_mw", "mean_shortage_mw",
                                                           "mean_worst_5pct_shortage_mw", "baseline_coverage",
                                                           "baseline_mean_reserve_mw"]]
                   .mean().reset_index().to_dict(orient="records")}
    (RESULTS / "adaptive_conformal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
