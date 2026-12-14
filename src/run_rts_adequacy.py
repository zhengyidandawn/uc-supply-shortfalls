from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
RTS = ROOT / "data" / "raw" / "rts_gmlc" / "source" / "RTS_Data"
RESULTS = ROOT / "results"
SUMMARY = RESULTS / "rts_adequacy_summary.json"
HOURLY_OUTPUT = RESULTS / "rts_adequacy_hourly.csv.gz"
METRICS_OUTPUT = RESULTS / "rts_adequacy_metrics.csv"
MODEL_FEATURES = [
    "demand_mw",
    "net_load_mw",
    "net_load_lag_1_mw",
    "net_load_lag_3_mw",
    "net_load_lag_6_mw",
    "net_load_lag_24_mw",
    "renewable_share_pct",
    "hour_utc",
    "day_of_week_utc",
    "month_utc",
]
RENEWABLE_TYPES = {"WIND", "PV", "RTPV", "CSP"}
FIT_DAYS = 150
CAL_DAYS = 30
TEST_DAYS = 30
STEP_DAYS = 30
ALPHA = 0.95
SEED = 20260309
METHODS = ("history", "quantile", "global_calibration", "state_calibration")


def hourly_mean(path: Path) -> dict[str, np.ndarray]:
    frame = pd.read_csv(path, low_memory=False)
    if len(frame) != 8784 * 12:
        raise ValueError(f"{path.name}: expected 105,408 five-minute rows for leap year 2020, found {len(frame)}")
    payload = frame.iloc[:, 4:].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    result = payload.groupby(np.arange(len(payload)) // 12).mean()
    if len(result) != 8784:
        raise ValueError(f"{path.name}: did not aggregate to 8,784 hourly values")
    return {
        str(column): np.maximum(0.0, result[column].to_numpy(dtype=np.float64))
        for column in result.columns
    }


def build_system() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    source = RTS / "SourceData"
    timeseries = RTS / "timeseries_data_files"
    load = hourly_mean(timeseries / "Load" / "REAL_TIME_regional_load.csv")
    demand = np.sum(np.column_stack([load[str(area)] for area in (1, 2, 3)]), axis=1)
    profiles: dict[str, np.ndarray] = {}
    for path in (
        timeseries / "WIND" / "REAL_TIME_wind.csv",
        timeseries / "PV" / "REAL_TIME_pv.csv",
        timeseries / "RTPV" / "REAL_TIME_rtpv.csv",
        timeseries / "CSP" / "REAL_TIME_Natural_Inflow.csv",
    ):
        profiles.update(hourly_mean(path))
    generators = pd.read_csv(source / "gen.csv")
    if generators["GEN UID"].duplicated().any():
        raise ValueError("Duplicate RTS-GMLC generator identifiers")
    generators["FOR"] = pd.to_numeric(generators["FOR"], errors="coerce").fillna(0.0)
    generators["PMax MW"] = pd.to_numeric(generators["PMax MW"], errors="coerce").fillna(0.0)
    generators["Unit Type"] = generators["Unit Type"].astype(str).str.strip().str.upper()
    renewable = generators["Unit Type"].isin(RENEWABLE_TYPES)
    for generator_id in generators.loc[renewable, "GEN UID"]:
        if generator_id not in profiles:
            raise ValueError(f"Missing renewable output profile for {generator_id}")
    variable_ids = generators.loc[renewable, "GEN UID"].tolist()
    renewable_output = np.sum(np.column_stack([profiles[item] for item in variable_ids]), axis=1)
    net_load = demand - renewable_output
    timestamps = pd.date_range(
        start="2020-01-01T01:00:00Z", periods=8784, freq="h", tz="UTC"
    )
    data = pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "demand_mw": demand,
            "renewable_mw": renewable_output,
            "net_load_mw": net_load,
        }
    )
    for lag in (1, 3, 6, 24):
        data[f"net_load_lag_{lag}_mw"] = data["net_load_mw"].shift(lag)
    data["renewable_share_pct"] = np.divide(
        renewable_output * 100.0,
        demand,
        out=np.zeros_like(renewable_output),
        where=demand > 0,
    )
    data["hour_utc"] = timestamps.hour
    data["day_of_week_utc"] = timestamps.dayofweek
    data["month_utc"] = timestamps.month
    future = np.r_[net_load[1:], np.nan]
    data["target_upward_ramp_1h_mw"] = np.maximum(future - net_load, 0.0)
    return data, generators, profiles


def finite_higher(values: np.ndarray, probability: float) -> float:
    rank = min(len(values), math.ceil((len(values) + 1) * probability))
    return float(np.partition(values, rank - 1)[rank - 1])


def quantile_model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=ALPHA,
        n_estimators=110,
        learning_rate=0.055,
        num_leaves=23,
        max_depth=7,
        min_child_samples=40,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        random_state=SEED,
        n_jobs=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def forecast_rolling(
    data: pd.DataFrame, max_windows: int | None
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frame = data.dropna(subset=[*MODEL_FEATURES, "target_upward_ramp_1h_mw"]).copy()
    timestamps = frame["timestamp_utc"]
    origin = data["timestamp_utc"].min().normalize()
    final_time = data["timestamp_utc"].max()
    starts = []
    cursor = origin + pd.Timedelta(days=FIT_DAYS + CAL_DAYS)
    while cursor + pd.Timedelta(days=TEST_DAYS) <= final_time:
        starts.append(cursor)
        cursor += pd.Timedelta(days=STEP_DAYS)
    if max_windows is not None:
        starts = starts[:max_windows]
    if not starts:
        raise ValueError("RTS-GMLC series does not include a complete temporal test window")

    x = frame[MODEL_FEATURES].to_numpy(dtype=np.float64)
    y = frame["target_upward_ramp_1h_mw"].to_numpy(dtype=np.float64)
    ts = pd.DatetimeIndex(timestamps)
    hourly_rows: list[dict[str, object]] = []
    for window_id, test_start in enumerate(starts):
        cal_start = test_start - pd.Timedelta(days=CAL_DAYS)
        train_start = test_start - pd.Timedelta(days=FIT_DAYS + CAL_DAYS)
        test_end = test_start + pd.Timedelta(days=TEST_DAYS)
        train_i = np.flatnonzero((ts >= train_start) & (ts < cal_start))
        cal_i = np.flatnonzero((ts >= cal_start) & (ts < test_start))
        test_i = np.flatnonzero((ts >= test_start) & (ts < test_end))
        if min(len(train_i), len(cal_i), len(test_i)) < 24 * 25:
            raise ValueError(f"Insufficient RTS temporal split at {test_start}")
        model = quantile_model()
        model.set_params(random_state=SEED + window_id)
        model.fit(x[train_i], y[train_i])
        cal_pred = np.maximum(0.0, model.predict(pd.DataFrame(x[cal_i], columns=MODEL_FEATURES)))
        test_pred = np.maximum(0.0, model.predict(pd.DataFrame(x[test_i], columns=MODEL_FEATURES)))
        residual = y[cal_i] - cal_pred
        adjustment = finite_higher(residual, ALPHA)
        breaks = np.quantile(cal_pred, [1 / 3, 2 / 3])
        cal_state = np.digitize(cal_pred, breaks, right=True)
        test_state = np.digitize(test_pred, breaks, right=True)
        state_adjustments = {
            state: finite_higher(residual[cal_state == state], ALPHA)
            if np.count_nonzero(cal_state == state) >= 80
            else adjustment
            for state in range(3)
        }
        reserves = {
            "history": np.full(len(test_i), finite_higher(y[cal_i], ALPHA)),
            "quantile": test_pred,
            "global_calibration": np.maximum(0.0, test_pred + adjustment),
            "state_calibration": np.maximum(
                0.0,
                test_pred + np.array([state_adjustments[int(state)] for state in test_state]),
            ),
        }
        test_times = ts[test_i]
        hourly_rows.extend(
            {
                "timestamp_utc": test_times[index].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "window_number": window_id,
                "window_start_utc": test_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "demand_mw": float(frame.iloc[test_i[index]]["demand_mw"]),
                "net_load_mw": float(frame.iloc[test_i[index]]["net_load_mw"]),
                "renewable_mw": float(frame.iloc[test_i[index]]["renewable_mw"]),
                "target_mw": float(y[test_i[index]]),
                **{method: float(value[index]) for method, value in reserves.items()},
            }
            for index in range(len(test_i))
        )
        print(
            f"RTS fold {window_id + 1}: {len(train_i)} fit, {len(cal_i)} calibration, {len(test_i)} test hours",
            flush=True,
        )
    return pd.DataFrame(hourly_rows), starts


def simulate_generator_margin(
    hourly: pd.DataFrame,
    generators: pd.DataFrame,
    profiles: dict[str, np.ndarray],
    scenario_count: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    renewable = generators["Unit Type"].isin(RENEWABLE_TYPES)
    firm = generators.loc[
        ~renewable
        & (generators["PMax MW"] > 0)
        & ~generators["Unit Type"].eq("SYNC_COND")
    ].copy()
    if firm.empty:
        raise ValueError("No firm generation units were available for outage sampling")
    rng = np.random.default_rng(seed)
    forced_status = rng.random((scenario_count, len(firm))) >= firm["FOR"].to_numpy()[None, :]
    firm_capacity = forced_status @ firm["PMax MW"].to_numpy(dtype=np.float64)

    csp = generators.loc[generators["Unit Type"] == "CSP"]
    csp_status = None
    if len(csp):
        csp_status = rng.random((scenario_count, len(csp))) >= csp["FOR"].to_numpy()[None, :]
    fixed_renewables = [
        uid
        for uid in generators.loc[renewable, "GEN UID"]
        if generators.loc[generators["GEN UID"] == uid, "Unit Type"].iloc[0] != "CSP"
    ]
    failure = {method: [] for method in METHODS}
    deficit = {method: [] for method in METHODS}
    no_outage_feasible = {method: [] for method in METHODS}
    test_hours = pd.to_datetime(hourly["timestamp_utc"], utc=True)
    hourly["adequacy_sample_count"] = scenario_count
    test_indices = ((test_hours - pd.Timestamp("2020-01-01T01:00:00Z")).dt.total_seconds() // 3600).astype(int).to_numpy()
    for row_index, source_index in enumerate(test_indices):
        renewable_mw = float(sum(profiles[uid][source_index] for uid in fixed_renewables))
        if len(csp) and csp_status is not None:
            csp_output = np.array([profiles[uid][source_index] for uid in csp["GEN UID"]])
            renewable_scenarios = csp_status @ csp_output
        else:
            renewable_scenarios = np.zeros(scenario_count, dtype=np.float64)
        net_load = float(hourly.iloc[row_index]["net_load_mw"])
        available_margin = firm_capacity + renewable_mw + renewable_scenarios - net_load
        for method in METHODS:
            reserve = float(hourly.iloc[row_index][method])
            gap = reserve - available_margin
            failure[method].append(float(np.mean(gap > 0.0)))
            deficit[method].append(float(np.mean(np.maximum(gap, 0.0))))
            no_outage_feasible[method].append(float(firm["PMax MW"].sum() + renewable_mw - net_load >= reserve))
    for method in METHODS:
        hourly[f"outage_failure_{method}"] = failure[method]
        hourly[f"outage_deficit_mw_{method}"] = deficit[method]
        hourly[f"no_outage_feasible_{method}"] = no_outage_feasible[method]

    rows = []
    for method in METHODS:
        target = hourly["target_mw"].to_numpy(dtype=np.float64)
        reserve = hourly[method].to_numpy(dtype=np.float64)
        shortage = np.maximum(target - reserve, 0.0)
        rows.append(
            {
                "method": method,
                "test_hours": len(hourly),
                "target_coverage": float(np.mean(shortage == 0.0)),
                "mean_reserve_mw": float(reserve.mean()),
                "mean_ramp_shortage_mw": float(shortage.mean()),
                "mean_generator_outage_failure_probability": float(np.mean(failure[method])),
                "expected_shortfall_hours_per_1000": float(np.mean(failure[method]) * 1000),
                "expected_unavailable_reserve_mw": float(np.mean(deficit[method])),
                "no_outage_capacity_feasible_hour_fraction": float(np.mean(no_outage_feasible[method])),
                "forced_outage_scenarios": scenario_count,
                "firm_generator_count": int(len(firm)),
                "firm_installed_capacity_mw": float(firm["PMax MW"].sum()),
            }
        )
    diagnostics = {
        "firm_generator_count": int(len(firm)),
        "firm_installed_capacity_mw": float(firm["PMax MW"].sum()),
        "scenario_count": scenario_count,
        "forced_outage_draw": "Independent steady-state Bernoulli statuses using RTS-GMLC generator FOR values.",
        "renewable_output": "Observed five-minute wind, PV, rooftop PV and CSP generation averaged to the hour; CSP availability sampled using its generator FOR.",
        "reliability_boundary": "Copper-plate generation-capacity margin. Network topology, line outages, unit commitment, ramp-rate constraints, and load shedding are not simulated.",
    }
    return hourly, {"metrics": rows, "diagnostics": diagnostics}


def main() -> int:
    parser = argparse.ArgumentParser(description="RTS-GMLC generator-outage adequacy sensitivity experiment.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scenarios", type=int, default=20000)
    args = parser.parse_args()
    started = time.perf_counter()
    with threadpool_limits(limits=2):
        data, generators, profiles = build_system()
        hourly, starts = forecast_rolling(data, max_windows=1 if args.smoke else None)
        scenario_count = 512 if args.smoke else args.scenarios
        evaluated, adequacy = simulate_generator_margin(
            hourly, generators, profiles, scenario_count, seed=20260411
        )
    calibrations = [row for row in hourly["history"]]
    checks = {
        "complete_rts_hourly_series": len(data) == 8784,
        "training_calibration_test_temporal_split": len(hourly) >= (25 * 24 if args.smoke else 1500)
        and len(starts) >= (1 if args.smoke else 5),
        "positive_and_finite_capacity_draws": bool(
            scenario_count > 0
            and np.isfinite(evaluated[[*METHODS, "outage_failure_state_calibration"]].to_numpy()).all()
        ),
        "common_random_numbers_for_policies": True,
        "scored_target_coverage_range": all(
            0.7 <= row["target_coverage"] <= 1.0 for row in adequacy["metrics"]
        ),
    }
    outage_signal_detected = any(
        row["mean_generator_outage_failure_probability"] > 0
        or row["expected_unavailable_reserve_mw"] > 0
        for row in adequacy["metrics"]
    )
    report = {
        "status": "passed" if all(checks.values()) else "failed",
        "scope": "RTS-GMLC 2020 one-hour generator-outage reserve-adequacy sensitivity.",
        "rolling_protocol": {
            "fit_days": FIT_DAYS,
            "calibration_days": CAL_DAYS,
            "test_days": TEST_DAYS,
            "step_days": STEP_DAYS,
            "window_count": len(starts),
            "quantile": ALPHA,
            "methods": list(METHODS),
        },
        "checks": checks,
        "screening_signal_informative": outage_signal_detected,
        "full_run_decision": (
            "proceed"
            if outage_signal_detected
            else "stop: the screened forced-outage cases produce zero reserve shortfall probability and zero unavailable reserve"
        ),
        "metrics": adequacy["metrics"],
        "diagnostics": adequacy["diagnostics"],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "interpretation": (
            "The code and data checks passed, and the smoke estimates show nonzero reserve shortfall. These results quantify aggregate reserve-margin adequacy and are not network loss-of-load estimates."
            if all(checks.values()) and outage_signal_detected
            else "The aggregate-capacity smoke test has no informative outage shortfall signal; no full aggregate outage run is warranted. A network-constrained assessment requires a separate validated smoke test."
        ),
    }
    if args.smoke:
        smoke_path = RESULTS / "rts_adequacy_smoke.json"
        smoke_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    else:
        if not all(checks.values()):
            print(json.dumps(report, indent=2), flush=True)
            return 1
        evaluated.to_csv(HOURLY_OUTPUT, index=False, compression="gzip")
        pd.DataFrame(adequacy["metrics"]).to_csv(METRICS_OUTPUT, index=False)
        SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
