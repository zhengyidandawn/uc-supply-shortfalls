from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "eia_noaa_reliability_panel.csv"
OUT = ROOT / "results"
PREDICTIONS = OUT / "rolling_hourly_predictions_v3.csv.gz"
WINDOW_METRICS = OUT / "rolling_window_metrics_v3.csv"
SUMMARY = OUT / "rolling_study_summary_v3.json"
PROTOCOL = OUT / "rolling_experiment_protocol_v3.json"
SMOKE_REPORT = OUT / "rolling_smoke_v3.json"
FEATURES = [
    "demand_lag_1_mwh",
    "demand_lag_3_mwh",
    "demand_lag_6_mwh",
    "demand_lag_24_mwh",
    "net_load_lag_1_mwh",
    "net_load_lag_3_mwh",
    "net_load_lag_6_mwh",
    "net_load_lag_24_mwh",
    "renewable_share_lag_1_pct",
    "renewable_share_lag_3_pct",
    "renewable_share_lag_6_pct",
    "renewable_share_lag_24_pct",
    "weather_temperature_c",
    "weather_dewpoint_c",
    "weather_relative_humidity_pct",
    "weather_wind_speed_m_s",
    "local_hour",
    "local_day_of_week",
    "month",
    "utc_offset_minutes",
]
HORIZONS = (1, 4, 12, 24)
QUANTILES = (0.90, 0.95, 0.975)
METHODS = ("history", "calendar_calibration", "quantile", "global_calibration", "state_calibration")
LOOKBACK_DAYS = 730
CALIBRATION_DAYS = 30
TEST_DAYS = 30
STEP_DAYS = 30
MIN_STATE_CALIBRATION = 100
SMOKE_MAX_SECONDS = 120


def empirical_higher(values: np.ndarray, probability: float) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Calibration residuals must be finite and nonempty")
    rank = min(values.size, math.ceil((values.size + 1) * probability))
    return float(np.partition(values, rank - 1)[rank - 1])


def finite_number(value: object) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("All model features must be finite")
    return result


def make_model(alpha: float, seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=110,
        learning_rate=0.055,
        num_leaves=23,
        max_depth=7,
        min_child_samples=80,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def policy_metrics(
    observed: np.ndarray,
    reserves: np.ndarray,
    method: str,
    region: str,
    horizon: int,
    alpha: float,
    window_start: str,
    pretest_peak: float,
) -> dict[str, object]:
    shortage = np.maximum(observed - reserves, 0.0)
    tail_count = max(1, math.ceil(len(shortage) * 0.05))
    return {
        "region": region,
        "horizon_h": horizon,
        "quantile": alpha,
        "method": method,
        "window_start_utc": window_start,
        "n": len(observed),
        "coverage": float(np.mean(shortage == 0.0)),
        "mean_reserve_mw": float(np.mean(reserves)),
        "reserve_pct_pretest_peak": float(np.mean(reserves) / pretest_peak * 100.0),
        "mean_shortage_mw": float(np.mean(shortage)),
        "shortage_hours_pct": float(np.mean(shortage > 0.0) * 100.0),
        "shortage_cvar95_mw": float(np.mean(np.partition(shortage, len(shortage) - tail_count)[-tail_count:])),
        "reserve_minus_quantile_pinball": float(
            np.mean(alpha * np.maximum(observed - reserves, 0.0) + (1 - alpha) * np.maximum(reserves - observed, 0.0))
        ),
    }


def run_one_region_horizon(
    data: pd.DataFrame,
    region: str,
    horizon: int,
    max_windows: int | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    target_col = f"target_upward_net_load_ramp_{horizon}h_mw"
    frame = data.loc[data["region"] == region].copy()
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    numeric = FEATURES + [target_col, "demand_mwh"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    eligible = frame.loc[np.isfinite(frame[FEATURES + [target_col]]).all(axis=1)]

    origin = frame["timestamp_utc"].min().normalize()
    last_timestamp = frame["timestamp_utc"].max()
    window_starts: list[pd.Timestamp] = []
    cursor = origin + pd.Timedelta(days=LOOKBACK_DAYS)
    pretest_peak = float(frame.loc[frame["timestamp_utc"] < cursor, "demand_mwh"].max())
    if not np.isfinite(pretest_peak) or pretest_peak <= 0:
        raise ValueError(f"{region}: invalid pretest peak demand")
    while cursor + pd.Timedelta(days=TEST_DAYS) <= last_timestamp:
        window_starts.append(cursor)
        cursor += pd.Timedelta(days=STEP_DAYS)
    if max_windows is not None:
        window_starts = window_starts[:max_windows]
    if not window_starts:
        raise ValueError("The time series does not contain a complete train-calibration-test window")

    hourly_results: list[dict[str, object]] = []
    window_results: list[dict[str, object]] = []
    x_all = eligible[FEATURES].to_numpy(dtype=np.float64)
    y_all = eligible[target_col].to_numpy(dtype=np.float64)
    ts_index = pd.DatetimeIndex(eligible["timestamp_utc"])
    target_ends = ts_index + pd.Timedelta(hours=horizon)
    local_hours = eligible["local_hour"].to_numpy(dtype=np.int64)
    if not np.all((0 <= local_hours) & (local_hours < 24)):
        raise ValueError(f"{region}: invalid local hour")

    for window_number, test_start in enumerate(window_starts):
        test_end = test_start + pd.Timedelta(days=TEST_DAYS)
        calibration_start = test_start - pd.Timedelta(days=CALIBRATION_DAYS)
        train_start = test_start - pd.Timedelta(days=LOOKBACK_DAYS)
        train_indices = np.flatnonzero((ts_index >= train_start) & (target_ends < calibration_start))
        calibration_indices = np.flatnonzero((ts_index >= calibration_start) & (target_ends < test_start))
        test_indices = np.flatnonzero((ts_index >= test_start) & (ts_index < test_end))
        if min(len(train_indices), len(calibration_indices), len(test_indices)) == 0:
            raise ValueError(f"{region}/{horizon}h: empty temporal split at {test_start}")

        x_train, y_train = x_all[train_indices], y_all[train_indices]
        x_cal, y_cal = x_all[calibration_indices], y_all[calibration_indices]
        x_test, y_test = x_all[test_indices], y_all[test_indices]
        timestamp_strings = ts_index[test_indices].strftime("%Y-%m-%dT%H:%M:%SZ")
        end_format = "%Y-%m-%dT%H:%M:%SZ"
        last_training_target = target_ends[train_indices].max().strftime(end_format)
        last_calibration_target = target_ends[calibration_indices].max().strftime(end_format)
        train_hour = local_hours[train_indices]
        calendar_samples = [y_train[train_hour == hour] for hour in range(24)]

        for alpha in QUANTILES:
            calendar_quantiles = np.array(
                [empirical_higher(sample if sample.size else y_train, alpha) for sample in calendar_samples]
            )
            calendar_residual = y_cal - calendar_quantiles[local_hours[calibration_indices]]
            calendar_reserve = np.maximum(
                0.0, calendar_quantiles[local_hours[test_indices]] + empirical_higher(calendar_residual, alpha)
            )
            model = make_model(alpha, seed=20260309 + int(alpha * 1000) + horizon * 100 + window_number)
            model.fit(x_train, y_train)
            prediction_cal = np.maximum(
                0.0, model.predict(pd.DataFrame(x_cal, columns=FEATURES))
            )
            prediction_test = np.maximum(
                0.0, model.predict(pd.DataFrame(x_test, columns=FEATURES))
            )
            if not (np.isfinite(prediction_cal).all() and np.isfinite(prediction_test).all()):
                raise ValueError(f"{region}/{horizon}h: non-finite predictions")

            calibration_residual = y_cal - prediction_cal
            global_adjustment = empirical_higher(calibration_residual, alpha)
            global_reserve = np.maximum(0.0, prediction_test + global_adjustment)

            state_breaks = np.quantile(prediction_cal, [1 / 3, 2 / 3])
            cal_state = np.digitize(prediction_cal, state_breaks, right=True)
            test_state = np.digitize(prediction_test, state_breaks, right=True)
            state_adjustments: dict[int, float] = {}
            state_counts: dict[int, int] = {}
            for state in range(3):
                mask = cal_state == state
                state_counts[state] = int(mask.sum())
                if mask.sum() < MIN_STATE_CALIBRATION:
                    state_adjustments[state] = global_adjustment
                else:
                    state_adjustments[state] = empirical_higher(calibration_residual[mask], alpha)
            conditional_reserve = np.maximum(
                0.0,
                prediction_test + np.array([state_adjustments[int(s)] for s in test_state]),
            )
            history_reserve = np.full(x_test.shape[0], empirical_higher(y_cal, alpha), dtype=np.float64)
            raw_reserve = prediction_test
            reserves_by_method = {
                "history": history_reserve,
                "calendar_calibration": calendar_reserve,
                "quantile": raw_reserve,
                "global_calibration": global_reserve,
                "state_calibration": conditional_reserve,
            }

            for method, reserves in reserves_by_method.items():
                metric_row = policy_metrics(
                    y_test,
                    reserves,
                    method,
                    region,
                    horizon,
                    alpha,
                    test_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    pretest_peak,
                )
                metric_row["calibration_n"] = len(y_cal)
                metric_row["training_n"] = len(y_train)
                metric_row["last_training_target_utc"] = last_training_target
                metric_row["last_calibration_target_utc"] = last_calibration_target
                metric_row["state_adjustment_low_mw"] = state_adjustments[0]
                metric_row["state_adjustment_mid_mw"] = state_adjustments[1]
                metric_row["state_adjustment_high_mw"] = state_adjustments[2]
                window_results.append(metric_row)

            if alpha == 0.95:
                hourly_results.extend(
                    {
                        "timestamp_utc": timestamp_strings[index],
                        "region": region,
                        "horizon_h": horizon,
                        "target_mw": float(y_test[index]),
                        "temperature_c": float(x_test[index, 12]),
                        "renewable_share_pct": float(x_test[index, 8]),
                        "window_start_utc": test_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "window_number": window_number,
                        "history": float(history_reserve[index]),
                        "calendar_calibration": float(calendar_reserve[index]),
                        "quantile": float(raw_reserve[index]),
                        "global_calibration": float(global_reserve[index]),
                        "state_calibration": float(conditional_reserve[index]),
                    }
                    for index in range(len(y_test))
                )

        if window_number == 0:
            print(
                f"{region} {horizon}h: first window passed ({len(y_train)} train, "
                f"{len(y_cal)} calibration, {len(y_test)} test)",
                flush=True,
            )

    return hourly_results, window_results


def atomic_csv(path: Path, frame: pd.DataFrame, compression: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    frame.to_csv(temporary, index=False, compression=compression)
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Rolling open-data reserve sizing experiment.")
    parser.add_argument("--smoke", action="store_true", help="Run one rolling window at the shortest and longest horizons.")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    if not PANEL.exists():
        raise FileNotFoundError(f"Missing prepared study panel: {PANEL}")
    worker_count = args.workers or min(8, max(1, (os.cpu_count() or 4) // 4))
    worker_count = max(1, worker_count)
    frame = pd.read_csv(PANEL, low_memory=False)
    if args.smoke:
        original_quantiles = QUANTILES
        globals()["QUANTILES"] = (0.95,)
        started = time.perf_counter()
        with threadpool_limits(limits=2):
            smoke_runs = [run_one_region_horizon(frame, "ERCO", horizon, max_windows=1) for horizon in (1, 24)]
        elapsed = time.perf_counter() - started
        smoke_metrics = [row for _, windows in smoke_runs for row in windows]
        counts_and_cutoffs = all(
            row["training_n"] >= 650 * 24
            and row["calibration_n"] >= 25 * 24
            and row["n"] >= 25 * 24
            and pd.Timestamp(row["last_training_target_utc"])
            < pd.Timestamp(row["window_start_utc"]) - pd.Timedelta(days=CALIBRATION_DAYS)
            and row["last_calibration_target_utc"] < row["window_start_utc"]
            for row in smoke_metrics
        )
        checks = {
            "target_labels_available_before_next_phase": counts_and_cutoffs,
            "finite_nonnegative_reserves": all(
                np.isfinite(row[method]) and row[method] >= 0
                for hourly, _ in smoke_runs for row in hourly for method in METHODS
            ),
            "calibrated_coverage_range": all(
                0.85 <= row["coverage"] <= 0.995
                for row in smoke_metrics
                if row["horizon_h"] == 1 and row["method"] in ("global_calibration", "state_calibration")
            ),
            "runtime_under_120_seconds": elapsed <= SMOKE_MAX_SECONDS,
            "common_hourly_test_observations": all(
                {row["method"] for row in windows} == set(METHODS)
                and all(row["n"] == len(hourly) for row in windows)
                for hourly, windows in smoke_runs
            ),
        }
        report = {
            "status": "passed" if all(checks.values()) else "failed",
            "smoke_scope": "ERCO, 1 h and 24 h, first rolling window, 95% target",
            "elapsed_seconds": round(elapsed, 3),
            "checks": checks,
            "metrics": smoke_metrics,
            "interpretation": (
                "Pipeline is ready for the full experiment; the single-window estimate is a computational smoke check, "
                "not confirmatory evidence."
                if all(checks.values())
                else "Investigate the failed smoke criteria before any full experiment."
            ),
        }
        SMOKE_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        globals()["QUANTILES"] = original_quantiles
        return 0 if all(checks.values()) else 1

    tasks = [(region, horizon) for region in sorted(frame["region"].unique()) for horizon in HORIZONS]
    started = time.perf_counter()
    protocol = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "panel_sha256": sha256_file(PANEL),
        "analysis_script_sha256": sha256_file(Path(__file__).resolve()),
        "python_version": sys.version,
        "protocol": {
            "analysis_period": "2021-2024",
            "regions": sorted(frame["region"].unique().tolist()),
            "horizons_hours": list(HORIZONS),
            "target_quantiles": list(QUANTILES),
            "training_lookback_days": LOOKBACK_DAYS - CALIBRATION_DAYS,
            "calibration_days": CALIBRATION_DAYS,
            "test_days": TEST_DAYS,
            "roll_step_days": STEP_DAYS,
            "minimum_state_calibration_n": MIN_STATE_CALIBRATION,
            "state_bins": 3,
            "methods": list(METHODS),
            "models": {
                "estimator": "LightGBM gradient-boosted quantile regression",
                "n_estimators": 110,
                "learning_rate": 0.055,
                "num_leaves": 23,
                "max_depth": 7,
                "min_child_samples": 80,
                "colsample_bytree": 0.9,
                "reg_lambda": 2.0,
                "random_seed_root": 20260309,
            },
            "finite_sample_quantile_rank": "ceil((n + 1) * alpha)",
            "prediction_lower_bound_mw": 0,
            "label_cutoff": "The final hour of each fitting/calibration target is strictly before the next phase starts.",
            "calendar_baseline": "Fitting-period empirical quantiles by local hour and a pooled signed residual correction from the calibration period.",
            "weather_cutoff": "Completed UTC hour before the decision timestamp",
            "common_scoring_sample": "Complete pre-origin predictors and observed target; common across all policies",
            "test_outcomes_unseen_before_prediction": True,
        },
    }
    if PROTOCOL.exists():
        previous = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        if previous["panel_sha256"] != protocol["panel_sha256"] or previous["analysis_script_sha256"] != protocol["analysis_script_sha256"]:
            raise ValueError("A frozen experiment exists for different inputs or code; preserve it and use a new protocol filename.")
    else:
        PROTOCOL.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(
        f"Frozen experiment protocol; panel SHA-256 {protocol['panel_sha256']}",
        flush=True,
    )
    hourly_all: list[dict[str, object]] = []
    metrics_all: list[dict[str, object]] = []
    errors: list[str] = []
    with threadpool_limits(limits=worker_count * 2):
        with ThreadPoolExecutor(max_workers=min(worker_count, len(tasks))) as executor:
            futures = {
                executor.submit(run_one_region_horizon, frame, region, horizon): (region, horizon)
                for region, horizon in tasks
            }
            for future in as_completed(futures):
                region, horizon = futures[future]
                try:
                    hourly, metrics = future.result()
                except Exception as error:
                    errors.append(f"{region}/{horizon}h: {type(error).__name__}: {error}")
                    print(errors[-1], file=sys.stderr, flush=True)
                    continue
                hourly_all.extend(hourly)
                metrics_all.extend(metrics)
                print(
                    f"Completed {region} {horizon}h: {len(metrics)} window-method rows",
                    flush=True,
                )

    if errors:
        report = {"status": "failed", "errors": errors, "elapsed_seconds": time.perf_counter() - started}
        (OUT / "rolling_study_failure_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1

    hourly_frame = pd.DataFrame(hourly_all).sort_values(["region", "horizon_h", "timestamp_utc"])
    metrics_frame = pd.DataFrame(metrics_all).sort_values(["region", "horizon_h", "window_start_utc", "quantile", "method"])
    atomic_csv(PREDICTIONS, hourly_frame, compression="gzip")
    atomic_csv(WINDOW_METRICS, metrics_frame)
    grouped = (
        metrics_frame.groupby(["horizon_h", "quantile", "method"], as_index=False)
        .agg(
            window_count=("n", "count"),
            test_hours=("n", "sum"),
            coverage_mean=("coverage", "mean"),
            reserve_pct_pretest_peak=("reserve_pct_pretest_peak", "mean"),
            shortage_mw=("mean_shortage_mw", "mean"),
            shortage_hours_pct=("shortage_hours_pct", "mean"),
            shortage_cvar95_mw=("shortage_cvar95_mw", "mean"),
            pinball=("reserve_minus_quantile_pinball", "mean"),
        )
        .to_dict(orient="records")
    )
    report = {
        "status": "completed",
        "protocol": {
            "analysis_years": [2021, 2024],
            "regions": sorted(frame["region"].unique().tolist()),
            "horizons_hours": list(HORIZONS),
            "target_quantiles": list(QUANTILES),
            "rolling_lookback_days_including_calibration": LOOKBACK_DAYS,
            "training_days": LOOKBACK_DAYS - CALIBRATION_DAYS,
            "calibration_days": CALIBRATION_DAYS,
            "test_days": TEST_DAYS,
            "rolling_step_days": STEP_DAYS,
            "methods": list(METHODS),
            "finite_sample_order_statistic": "ceil((n + 1) * alpha), one-indexed",
            "state_definition": "Terciles of calibration-period predicted reserve; identical cut points applied to test predictions.",
            "state_minimum_calibration_count": MIN_STATE_CALIBRATION,
            "label_cutoff": protocol["protocol"]["label_cutoff"],
            "calendar_baseline": protocol["protocol"]["calendar_baseline"],
            "predictor_availability": "Energy lags of at least one hour, weather from the fully completed prior UTC hour, local calendar fields.",
            "common_sample": "Rows with complete pre-origin features and observed horizon target; the same rows score each method.",
            "interval_dependence": "Seven-day block resampling will be used in the result-analysis script.",
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "hourly_prediction_rows_for_primary_95pct": len(hourly_frame),
        "window_metric_rows": len(metrics_frame),
        "grouped_metrics": grouped,
        "interpretation_limit": "These outcomes quantify coverage of a future net-load ramp proxy. They do not measure procured reserve, generator response, customer interruption, or system loss-of-load risk.",
    }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {len(hourly_frame)} hourly predictions and {len(metrics_frame)} window metrics", flush=True)
    print(json.dumps({"status": report["status"], "elapsed_seconds": report["elapsed_seconds"], "grouped_metrics": grouped}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
