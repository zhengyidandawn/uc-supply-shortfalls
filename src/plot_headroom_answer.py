"""Preferred headroom level and its coverage under published and halved day-ahead errors.

Reads results/highs/reserve_level/headroom_answer.csv only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_rts_reserve_level import BLUE, FIGURES, RED, RESULTS, save, style

GREEN = "#2F7D4F"
CASES = {"published": ("Published day-ahead forecasts", BLUE), "halved": ("Day-ahead errors halved", RED)}
SAVINGS = {"saving_halved": ("Errors halved", RED)}


def scale(policy):
    return int(policy[-3:]) / 100


def axis_format(axis, title):
    axis.set_xscale("log")
    axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.set_xlabel("Value of lost load (\\$/MWh)")
    axis.set_title(title, loc="left", fontweight="bold")
    axis.grid(color="0.9", linewidth=.6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--block", type=int, default=30)
    args = parser.parse_args()
    folder = RESULTS / "highs" / "reserve_level" / ("smoke" if args.smoke else "")
    table = pd.read_csv(folder / "headroom_answer.csv").query("block_days == @args.block")
    output = RESULTS / "figures" / "smoke" if args.smoke else FIGURES
    style()
    figure, axes = plt.subplots(2, 2, figsize=(7.23, 4.1), layout="constrained", sharex=True)
    panels = ((axes[0, 0], None, "(a) Least-cost headroom multiplier", "Multiplier, $k$"),
              (axes[0, 1], "underforecast_coverage_pct", "(b) Forecast error coverage", "Days covered (%)"),
              (axes[1, 0], "ramp_coverage_pct", "(c) Ramp coverage", "Days covered (%)"))
    for axis, column, title, label in panels:
        for case, (name, color) in CASES.items():
            part = table.query("family == @case").sort_values("value_of_lost_load")
            prices = part.value_of_lost_load.to_numpy()
            pattern = '-' if case == 'published' else '--'
            if column is None:
                axis.step(prices, [scale(policy) for policy in part.best_policy], where="post", color=color,
                          linewidth=1.5, label=name, ls=pattern)
                continue
            axis.fill_between(prices, part[f"{column}_lower_95"], part[f"{column}_upper_95"], step="post", color=color,
                              alpha=.13, linewidth=0)
            axis.step(prices, part[column], where="post", color=color, linewidth=1.45, label=name, ls=pattern)
        axis_format(axis, title)
        axis.set_ylabel(label)
    axes[0, 0].set_ylim(0, 2.1)
    axes[0, 1].set_ylim(48, 104)
    axes[1, 0].set_ylim(-3, 106)
    axis = axes[1, 1]
    axis.axhline(0, color="0.35", linewidth=.7)
    for family, (name, color) in SAVINGS.items():
        part = table.query("family == @family").sort_values("value_of_lost_load")
        if part.empty:
            continue
        prices = part.value_of_lost_load.to_numpy()
        axis.fill_between(prices, part.expected_cost_lower_95 / 1e3, part.expected_cost_upper_95 / 1e3, color=GREEN,
                          alpha=.15, linewidth=0)
        axis.plot(prices, part.expected_cost / 1e3, color=GREEN, linewidth=1.4, label=name)
    axis_format(axis, "(d) Difference in minimum daily cost")
    axis.set_ylabel("Thousand $/day")
    axis.set_ylim(0, None)
    axes[0, 0].set_xlim(table.value_of_lost_load.min(), table.value_of_lost_load.max())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for axis in axes[0]:
        axis.set_xlabel("")
    figure.legend(handles, labels, frameon=False, ncol=2, loc="outside upper center")
    save(figure, "fig_headroom_answer", output)


if __name__ == "__main__":
    main()
