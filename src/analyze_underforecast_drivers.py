"""Composition and day-ahead predictability of the largest daily under-forecast of net load.

Reads the public test-system profiles only; no optimization runs here.
Writes underforecast_daily.csv and underforecast_drivers.csv next to the headroom-level results.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from run_rts_deliverability import PROFILES, RTS, allowances, inputs, series
from run_rts_reserve_level import LAST_DAY, OUTPUT, TEST_START

GROUPS = {"wind": ("WIND",), "solar": ("PV", "RTPV", "CSP"), "hydro": ("HYDRO",)}


def supply_by_group(real_time):
    generators = pd.read_csv(RTS / "SourceData" / "gen.csv")
    totals = {}
    for group, kinds in GROUPS.items():
        total = 0.
        for kind in kinds:
            units = generators[generators["Unit Type"] == kind]
            frame = series(*PROFILES[kind], real_time)
            total = total + frame[units["GEN UID"]].to_numpy().clip(max=units["PMax MW"].to_numpy()).sum(axis=1)
        totals[group] = np.asarray(total)
    return totals


def daily_frame():
    _, _, _, _, _, load, clean = inputs()
    realized_supply, forecast_supply = supply_by_group(True), supply_by_group(False)
    for index, totals in enumerate((realized_supply, forecast_supply)):
        np.testing.assert_allclose(sum(totals.values()), clean[index].sum(axis=1), rtol=0, atol=1e-6)
    demand_error = load[0].sum(axis=1) - load[1].sum(axis=1)
    shortfall = {group: forecast_supply[group] - realized_supply[group] for group in GROUPS}
    error = demand_error + sum(shortfall.values())
    actual_net = load[0].sum(axis=1) - clean[0].sum(axis=1)
    forecast_net = load[1].sum(axis=1) - clean[1].sum(axis=1)
    np.testing.assert_allclose(error, actual_net - forecast_net, rtol=0, atol=1e-6)
    daily = allowances(load[0] - clean[0], load[1] - clean[1])
    days = np.arange(TEST_START, LAST_DAY + 1)
    rows = []
    for day in days:
        window = slice(day * 24, (day + 1) * 24)
        hour = int(np.argmax(error[window]))
        position = day * 24 + hour
        lag = slice((day - 2) * 24, (day - 1) * 24)
        rows.append(dict(day=day, largest_underforecast_mw=max(0., float(error[window].max())),
                         hour_of_day=hour, demand_error_mw=float(demand_error[position]),
                         wind_shortfall_mw=float(shortfall["wind"][position]),
                         solar_shortfall_mw=float(shortfall["solar"][position]),
                         hydro_shortfall_mw=float(shortfall["hydro"][position]),
                         largest_wind_shortfall_mw=float(shortfall["wind"][window].max()),
                         forecast_mean_wind_mw=float(forecast_supply["wind"][window].mean()),
                         realized_daily_max_ramp_mw=float(daily.at[day, "target_mw"]),
                         rolling_allowance_mw=float(daily.at[day, "rolling_mw"]),
                         lag2_underforecast_mw=max(0., float(error[lag].max()))))
    frame = pd.DataFrame(rows)
    forecast_ramp = np.maximum(0, np.column_stack((
        forecast_net.reshape(-1, 24)[days, 0] - actual_net[days * 24 - 1],
        np.diff(forecast_net.reshape(-1, 24)[days], axis=1))).max(axis=1))
    frame["forecast_daily_max_ramp_mw"] = forecast_ramp
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    frame = daily_frame()
    if args.smoke:
        frame = frame.head(30)
    positive = frame.largest_underforecast_mw > 0
    summary = [dict(quantity="days", value=len(frame)),
               dict(quantity="days_with_underforecast", value=int(positive.sum())),
               dict(quantity="mean_largest_underforecast_mw", value=frame.largest_underforecast_mw.mean())]
    for column in ("demand_error_mw", "wind_shortfall_mw", "solar_shortfall_mw", "hydro_shortfall_mw"):
        summary.append(dict(quantity=f"mean_{column}_at_largest_hour", value=frame.loc[positive, column].mean()))
    for driver in ("largest_wind_shortfall_mw", "forecast_mean_wind_mw", "forecast_daily_max_ramp_mw",
                   "realized_daily_max_ramp_mw", "rolling_allowance_mw", "lag2_underforecast_mw"):
        summary.append(dict(quantity=f"spearman_{driver}",
                            value=frame.largest_underforecast_mw.corr(frame[driver], method="spearman")))
    summary = pd.DataFrame(summary)
    folder = OUTPUT / ("smoke" if args.smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "underforecast_daily.csv", index=False)
    summary.to_csv(folder / "underforecast_drivers.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
