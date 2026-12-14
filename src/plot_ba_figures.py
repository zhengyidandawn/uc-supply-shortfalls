"""Balancing-area figures for the manuscript and its supplement.

The script reads saved panel and evaluation tables only and runs no forecasting or calibration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from plot_rts_reserve_level import save, style

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PANEL = ROOT / "data" / "processed" / "eia_noaa_reliability_panel.csv"
FIGURES = ROOT / "article" / "ress" / "figures"
METHODS = ("history", "calendar_calibration", "quantile", "global_calibration", "state_calibration")
LABELS = {
    "history": "Recent empirical quantile",
    "calendar_calibration": "Local-hour calibration",
    "quantile": "Conditional quantile",
    "global_calibration": "Global residual calibration",
    "state_calibration": "Tercile calibration",
}
COLORS = {
    "history": "#69747e",
    "calendar_calibration": "#b58a27",
    "quantile": "#197f94",
    "global_calibration": "#da7138",
    "state_calibration": "#438261",
}
REGION_LABELS = {"ERCO": "Texas", "CISO": "California", "ISNE": "New England", "MISO": "Midcontinent",
                 "SWPP": "Southwest Power Pool"}
REGIONS = tuple(REGION_LABELS)
HORIZONS = (1, 4, 12, 24)
MARKERS = dict(zip(METHODS, ('o', 's', '^', 'D', 'v'), strict=True))


def data_figure(folder):
    audit = json.loads((RESULTS / "study_panel_quality_audit.json").read_text(encoding="utf-8"))
    panel = pd.read_csv(PANEL, low_memory=False)
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    baseline = panel.loc[panel["timestamp_utc"] < "2023-01-01T00:00:00Z"]
    peaks = pd.to_numeric(baseline["demand_mwh"], errors="coerce").groupby(baseline["region"]).max()
    figure, axes = plt.subplots(1, 2, figsize=(6.52, 2.28), layout="constrained",
                                gridspec_kw={"width_ratios": [1., 1.4]})
    axis = axes[0]
    positions = np.arange(len(REGIONS))
    complete = [100 * audit["regions"][region]["weather_eligibility_fraction"] for region in REGIONS]
    axis.plot(complete, positions, 'o', color='#15548a', markersize=5)
    axis.set_yticks(positions, REGIONS)
    axis.set_ylim(4.5, -.5)
    axis.set_xlim(98.4, 100.04)
    axis.set_xticks([98.5, 99.0, 99.5, 100.0])
    for position, value in zip(positions, complete, strict=True):
        axis.annotate(f'{value:.2f}', (value, position), xytext=(5, 0), textcoords='offset points',
                      va='center', fontsize=7.9, color='#15548a')
    axis.set_xlabel("Complete area-hours (%)")
    axis.set_title("(a) Record completeness", loc="left", fontweight="bold")
    axis.grid(axis="x", color="0.9", linewidth=.6)
    axis.set_axisbelow(True)
    axis = axes[1]
    colors = ("#197f94", "#da7138", "#687681", "#438261", "#a95f70")
    for region, color, marker in zip(REGIONS, colors, ('o', 's', 'D', '^', 'v'), strict=True):
        rows = panel.loc[panel["region"] == region]
        values = [pd.to_numeric(rows[f"target_upward_net_load_ramp_{horizon}h_mw"], errors="coerce").quantile(.95)
                  / peaks.loc[region] * 100 for horizon in HORIZONS]
        axis.plot(range(len(HORIZONS)), values, marker=marker, color=color, linewidth=1.2, markersize=4)
        axis.annotate(region, (len(HORIZONS) - 1, values[-1]), va='center',
                      textcoords="offset points", xytext=(5, 0), fontsize=7.9, color=color)
    axis.set_xticks(range(len(HORIZONS)), [f"{horizon} h" for horizon in HORIZONS])
    axis.set_xlim(-.15, len(HORIZONS) - .04)
    axis.spines["bottom"].set_bounds(0, len(HORIZONS) - 1)
    axis.set_xlabel("Forecast horizon")
    axis.set_ylabel("95th-percentile ramp (% of peak)")
    axis.set_title("(b) Largest upward hourly ramp", loc="left", fontweight="bold")
    axis.grid(axis="y", color="0.9", linewidth=.6)
    axis.set_axisbelow(True)
    save(figure, "fig_data_coverage_and_targets", folder)


def coverage_figure(folder):
    point = pd.read_csv(RESULTS / "rolling_strata_summary_v3.csv")
    overall = point.loc[(point["stratum"] == "all") & np.isclose(point["quantile"], .95)]
    intervals = pd.read_csv(RESULTS / "rolling_bootstrap_intervals_v3.csv")
    intervals = intervals.loc[(intervals["block_days"] == 7) & (intervals["metric"] == "coverage")
                              & (intervals["stratum"] == "all") & np.isclose(intervals["quantile"], .95)]
    assert not intervals.duplicated(["region", "horizon_h", "method"]).any()
    figure, axes = plt.subplots(2, 2, figsize=(6.48, 5.65), sharey=True, layout="constrained")
    offsets = np.linspace(-.34, .34, len(METHODS))
    for axis, horizon, letter in zip(axes.flat, HORIZONS, "abcd", strict=True):
        subset = overall.loc[overall["horizon_h"] == horizon]
        bounds = intervals.loc[intervals["horizon_h"] == horizon]
        for index, region in enumerate(REGIONS):
            estimates = subset.loc[subset["region"] == region].set_index("method")
            limits = bounds.loc[bounds["region"] == region].set_index("method")
            for offset, method in zip(offsets, METHODS, strict=True):
                estimate = 100 * float(estimates.loc[method, "coverage"])
                low = 100 * float(limits.loc[method, "lower_95"])
                high = 100 * float(limits.loc[method, "upper_95"])
                axis.hlines(index + offset, low, high, color=COLORS[method], linewidth=.95)
                axis.plot(estimate, index + offset, marker=MARKERS[method], markersize=3.2, color=COLORS[method])
        axis.axvline(95, color="#303942", linestyle="--", linewidth=.7)
        axis.set_yticks(range(len(REGIONS)), REGIONS)
        if letter == "a":
            axis.invert_yaxis()
        axis.set_title(f"({letter}) {horizon} h", loc="left", fontweight="bold")
        ranges = intervals.loc[intervals.method.isin(METHODS) & intervals.horizon_h.isin((1, 4) if horizon <= 4 else (12, 24))]
        axis.set_xlim(np.floor(100 * ranges.lower_95.min()) - .6, 98)
        axis.grid(axis="x", color="0.9", linewidth=.6)
        axis.set_axisbelow(True)
        axis.set_xlabel("Ramp coverage (%)")
    handles = [Line2D([0], [0], marker=MARKERS[method], linestyle="", color=COLORS[method], markersize=4, label=LABELS[method])
               for method in METHODS]
    figure.legend(handles=handles, frameon=False, ncol=3, loc="outside lower center")
    save(figure, "fig_area_coverage", folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=FIGURES)
    args = parser.parse_args()
    style()
    data_figure(args.output)
    coverage_figure(args.output)


if __name__ == "__main__":
    main()
