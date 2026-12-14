from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analyze_results import PANEL, RESULTS, block_resamples


REGIONS = ("CISO", "ERCO", "ISNE", "MISO", "SWPP")
HORIZONS = (1, 4, 12, 24)
REPLICATES = 1000
METRICS = ("coverage", "reserve_pct_peak", "mean_shortfall_pct_peak")


def main() -> None:
    panel = pd.read_csv(PANEL, usecols=["timestamp_utc", "region", "demand_mwh"])
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    peak = panel.loc[panel["timestamp_utc"] < "2023-01-01T00:00:00Z"].groupby("region")["demand_mwh"].max()
    rng = np.random.default_rng(20261123)
    summary_rows, interval_rows = [], []

    for horizon in HORIZONS:
        regional = {}
        region_frames = {}
        for region in REGIONS:
            frame = pd.read_csv(RESULTS / "adaptive_conformal_predictions.csv.gz")
            frame = frame.loc[(frame["region"] == region) & (frame["horizon_h"] == horizon)].copy()
            frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
            frame["window_start_utc"] = pd.to_datetime(frame["window_start_utc"], utc=True)
            target = frame["target_mw"].to_numpy(float)
            adaptive = frame["adaptive_reserve_mw"].to_numpy(float)
            global_reserve = frame["global_calibration"].to_numpy(float)
            adaptive_shortage = np.maximum(target - adaptive, 0)
            global_shortage = np.maximum(target - global_reserve, 0)
            area_peak = float(peak.loc[region])
            regional[region] = {
                "n": len(frame),
                "adaptive_coverage": float(np.mean(target <= adaptive)),
                "global_coverage": float(np.mean(target <= global_reserve)),
                "tercile_coverage": float(np.mean(target <= frame["state_calibration"].to_numpy(float))),
                "tercile_reserve_pct_peak": float(frame["state_calibration"].mean() / area_peak * 100),
                "tercile_mean_shortfall_pct_peak": float(
                    np.maximum(target - frame["state_calibration"].to_numpy(float), 0).mean() / area_peak * 100
                ),
                "tercile_coverage": float(np.mean(target <= frame["state_calibration"].to_numpy())),
                "tercile_reserve_pct_peak": float(frame["state_calibration"].mean() / area_peak * 100),
                "tercile_mean_shortfall_pct_peak": float(np.maximum(target - frame["state_calibration"].to_numpy(), 0).mean() / area_peak * 100),
                "adaptive_reserve_pct_peak": float(adaptive.mean() / area_peak * 100),
                "global_reserve_pct_peak": float(global_reserve.mean() / area_peak * 100),
                "adaptive_mean_shortfall_pct_peak": float(adaptive_shortage.mean() / area_peak * 100),
                "global_mean_shortfall_pct_peak": float(global_shortage.mean() / area_peak * 100),
                "adaptive_largest5_shortfall_pct_peak": float(
                    np.sort(adaptive_shortage)[-max(1, int(np.ceil(.05 * len(frame)))):].mean() / area_peak * 100
                ),
                "global_largest5_shortfall_pct_peak": float(
                    np.sort(global_shortage)[-max(1, int(np.ceil(.05 * len(frame)))):].mean() / area_peak * 100
                ),
            }
            difference_columns = np.column_stack((target <= adaptive, adaptive / area_peak * 100,
                                                   adaptive_shortage / area_peak * 100)) - np.column_stack(
                (target <= global_reserve, global_reserve / area_peak * 100, global_shortage / area_peak * 100)
            )
            region_frames[region] = (frame, difference_columns)
            summary_rows.append({"horizon_h": horizon, "region": region, **regional[region]})

        equal_area_difference = np.mean([np.array([
            regional[region][f"adaptive_{name}"] - regional[region][f"global_{name}"]
            for name in ("coverage", "reserve_pct_peak", "mean_shortfall_pct_peak")
        ]) for region in REGIONS], axis=0)
        for block_days in (7, 30):
            region_draws = []
            combined = pd.concat([region_frames[region][0] for region in REGIONS], ignore_index=True)
            all_ids, weights = block_resamples(combined, block_days, REPLICATES, rng)
            start = 0
            for region in REGIONS:
                frame, difference_columns = region_frames[region]
                end = start + len(frame)
                block_id = all_ids[start:end]
                start = end
                block_sums = np.zeros((weights.shape[1], len(METRICS)))
                block_counts = np.bincount(block_id, minlength=weights.shape[1])
                np.add.at(block_sums, block_id, difference_columns)
                denominators = weights @ block_counts
                region_draws.append((weights @ block_sums) / denominators[:, None])
            aggregate_draws = np.mean(region_draws, axis=0)
            for index, metric in enumerate(METRICS):
                lower, upper = np.quantile(aggregate_draws[:, index], [.025, .975])
                interval_rows.append({"horizon_h": horizon, "metric": metric,
                                      "difference_adaptive_minus_global": float(equal_area_difference[index]),
                                      "lower_95": float(lower), "upper_95": float(upper),
                                      "block_days": block_days, "replicates": REPLICATES})

    pd.DataFrame(summary_rows).to_csv(RESULTS / "adaptive_conformal_region_metrics.csv", index=False)
    pd.DataFrame(interval_rows).to_csv(RESULTS / "adaptive_conformal_paired_intervals.csv", index=False)
    report = {"equal_area": pd.DataFrame(summary_rows).groupby("horizon_h").mean(numeric_only=True).reset_index()
              .to_dict(orient="records"), "paired_intervals": interval_rows,
              "resampling": {"method": "paired seven-day and thirty-day time blocks", "replicates": REPLICATES,
                             "seed": 20261123}}
    (RESULTS / "adaptive_conformal_evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
