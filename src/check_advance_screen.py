"""Contrast forecasts with hindsight on the same archived k=1 operating path."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analyze_reliability_evidence import BASE, OUT, blocks, daily, interval
from run_common_state import design, system
from underforecast_rule import daily_wind_forecast


def inputs():
    network = system()
    features = design(network)
    actual, forecast = [(network["load"][position] - network["clean"][position]).sum(axis=1)
                        for position in (0, 1)]
    features["wind_output"] = daily_wind_forecast()[features.index]
    features["forecast_ramp"] = [np.diff(forecast[day * 24:(day + 1) * 24],
                                        prepend=actual[day * 24 - 1]).max().clip(min=0) for day in features.index]
    features["wind_margin"] = features.wind90 - features.ramp95
    features["history_margin"] = features.history90 - features.ramp95
    features["forecast_ramp_margin"] = features.forecast_ramp - features.ramp95
    features["error_margin"] = features.error - features.ramp95
    features["ramp_margin"] = features.ramp - features.ramp95
    scores = daily("full").query("policy == 'rolling_x100'").set_index("day")
    np.testing.assert_allclose(features.ramp95, scores.target_mw, atol=1e-6)
    operating = pd.read_csv(OUT / "operating_daily.csv").query("policy == 'rolling_x100'").set_index("day")
    features["excess_energy"] = operating.excess_energy
    features["energy"] = scores.unserved_mwh
    features["events"] = scores.curtailment_hours > 0
    residuals = (actual - forecast).reshape(-1, 24)
    surprise = np.diff(residuals, axis=1, prepend=np.zeros((len(residuals), 1))).max(axis=1).clip(min=0)
    features["surprise"] = surprise[features.index]
    features["surprise_margin"] = features.surprise - features.ramp95
    features["interior_surprise"] = np.diff(residuals, axis=1).max(axis=1).clip(min=0)[features.index] - features.ramp95
    features["interior_error"] = residuals[:, 1:].max(axis=1).clip(min=0)[features.index] - features.ramp95
    features["surprise_relative"] = [surprise[day] - surprise[day - 31:day - 1].max() for day in features.index]
    for day in features.index:
        schedule = pd.read_csv(BASE / "full" / "rolling_x100" / f"day_{day:03d}.csv",
                               usecols=["committed_capacity_mw", "forecast_net_load_mw", "forecast_upward_headroom_mw"])
        available = (schedule.committed_capacity_mw - schedule.forecast_net_load_mw).to_numpy()
        np.testing.assert_allclose(schedule.forecast_net_load_mw, forecast[day * 24:(day + 1) * 24])
        history = residuals[day - 61:day - 1]
        assert len(history) == 60
        for key, limit in [("request", features.at[day, "ramp95"]), ("capacity", available),
                           ("scheduled", schedule.forecast_upward_headroom_mw.to_numpy())]:
            features.at[day, key + "_exposure"] = np.maximum(history - limit, 0).sum(axis=1).mean()
        features.at[day, "realized_capacity_gap"] = np.maximum(residuals[day] - available, 0).sum()
        features.at[day, "minimum_spare_risk"] = -available.min()
    assert (features.realized_capacity_gap <= features.energy + 1e-4).all()
    assert not features.isna().any().any()
    features.to_csv(OUT / "screen_daily.csv")
    return features


def evaluate(panel):
    signals = ["history_margin", "wind_margin", "wind_output", "forecast_ramp", "forecast_ramp_margin",
               "ramp95", "ramp_margin", "error_margin", "excess_energy", "request_exposure",
               "capacity_exposure", "scheduled_exposure", "minimum_spare_risk", "realized_capacity_gap",
               "surprise", "surprise_margin", "surprise_relative", "error", "ramp", "interior_surprise", "interior_error"]
    results, comparisons = [], []
    for name, data in [("all", panel), ("early", panel.iloc[:138]), ("late", panel.iloc[138:]),
                       ("without_pair", panel.drop([116, 117]))]:
        indices = blocks(len(data))
        volume = data.energy.to_numpy()[indices]
        denominator = volume.sum(axis=1)
        valid = denominator > 0
        cap = int(np.ceil(.1 * len(data)))
        captures = {}
        for signal in signals:
            score = data[signal]
            ranking = score.sort_values(ascending=False, kind="stable").index
            order = rankdata(-score.to_numpy()[indices], axis=1, method="ordinal")
            values = (volume * (order <= cap)).sum(axis=1)
            captures[signal] = 100 * values[valid] / denominator[valid]
            for rule, selected in [("fixed_10pct", ranking[:cap]), ("positive", score.index[score > 1e-6])]:
                if rule == "positive" and not signal.endswith("margin"):
                    continue
                selected_data = data.loc[selected]
                results.append(dict(sample=name, signal=signal, rule=rule, days=len(data), total=data.events.sum(),
                                    reviewed=len(selected), detected=selected_data.events.sum(),
                                    fraction=100 * selected_data.energy.sum() / data.energy.sum()))
        for left, right in [("wind_margin", "history_margin"), ("wind_margin", "forecast_ramp"),
                            ("wind_margin", "wind_output"), ("error_margin", "ramp_margin"),
                            ("excess_energy", "error_margin"), ("capacity_exposure", "wind_margin"),
                            ("capacity_exposure", "request_exposure"), ("capacity_exposure", "minimum_spare_risk"),
                            ("error_margin", "surprise_margin"), ("error_margin", "surprise"),
                            ("error_margin", "surprise_relative"), ("error", "surprise"), ("error_margin", "error"),
                            ("interior_error", "interior_surprise")]:
            low, high = interval(captures[left] - captures[right])
            comparisons.append(dict(sample=name, reviewed=cap, first=left, second=right, valid=valid.sum(),
                                    low=low, high=high))
    measures = pd.DataFrame(results)
    measures.to_csv(OUT / "screen_capture.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "screen_intervals.csv", index=False)
    late = panel.iloc[138:]
    records = []
    for signal in ("history_margin", "wind_margin", "forecast_ramp", "wind_output", "request_exposure",
                   "capacity_exposure", "scheduled_exposure", "minimum_spare_risk"):
        threshold = panel.iloc[:138][signal].quantile(.90)
        alarms = late[signal].gt(threshold)
        records.append(dict(signal=signal, threshold=threshold, days=len(late), reviewed=alarms.sum(),
                            detected=late.events[alarms].sum(), events=late.events.sum(),
                            fraction=100 * late.energy[alarms].sum() / late.energy.sum()))
    report = pd.DataFrame(records)
    report.to_csv(OUT / "screen_threshold.csv", index=False)
    print(measures.query("sample in ['all', 'late']").round(3).to_string(index=False))
    print(report.round(3).to_string(index=False))


def alternative_losses(panel):
    series = {}
    for label, name in [("gap1", "rts_sequential"), ("gap05", "rts_sequential_sensitivity_30d_gap05_full")]:
        archive = pd.read_csv(BASE.parent / f"{name}.csv.gz").query("policy == 'rolling'")
        np.testing.assert_allclose(archive.groupby("day").target_mw.first(), panel.ramp95, atol=1e-6)
        series[label] = (panel.ramp95, archive.groupby("day").unserved_mwh.sum())
    for level in (100, 140, 170):
        trips = pd.read_csv(BASE / "security" / f"rolling_x{level}.csv.gz")
        for column in ("intact", "weighted", "worst"):
            series[f"{column}_{level}"] = (panel.ramp95 * level / 100, trips.groupby("day")[column].sum())
    checks = []
    for label, (target, loss) in series.items():
        assert loss.index.equals(panel.index)
        for score in ("error", "ramp", "surprise"):
            order = (panel[score] - target).sort_values(ascending=False, kind="stable").index
            for count in [28, 50]:
                checks.append(dict(experiment=label, signal=score, reviewed=count, total_mwh=loss.sum(),
                                   fraction=100 * loss.loc[order[:count]].sum() / loss.sum()))
    pd.DataFrame(checks).to_csv(OUT / "screen_alternatives.csv", index=False)


def mechanisms(panel):
    table = daily("full")
    results = []
    for scale in (60, 100, 140, 170, 200):
        schedule = table[table.policy.eq(f"rolling_x{scale:03d}")].set_index("day")
        parts = schedule[["mechanism_capacity_mwh", "mechanism_ramp_mwh", "mechanism_lines_mwh"]].copy()
        parts.columns = ["capacity", "ramp", "lines"]
        np.testing.assert_allclose(parts.sum(axis=1), schedule.unserved_mwh, atol=1e-6)
        parts["constrained"] = parts.ramp + parts.lines
        if scale == 100:
            np.testing.assert_allclose(parts.capacity, panel.realized_capacity_gap, atol=1e-4)
        for label, sample in [("all", parts), ("without_pair", parts.drop([116, 117]))]:
            take = int(np.ceil(.1 * len(sample)))
            ranks = {score: rankdata(-(panel.loc[sample.index, score] - schedule.loc[sample.index, "target_mw"]),
                                     method="ordinal") for score in ("error", "surprise", "ramp")}
            for key in parts:
                total = sample[key].sum()
                if total <= .01:
                    continue
                row = dict(scale=scale / 100, sample=label, component=key, days=sample[key].gt(.01).sum(),
                           total=total, reviewed=take)
                for score, order in ranks.items():
                    row[score] = np.clip(100 * sample.loc[order <= take, key].sum() / total, 0, 100)
                if scale == 100 and key in ("capacity", "constrained"):
                    indices = blocks(len(sample))
                    volumes = sample[key].to_numpy()[indices]
                    valid = volumes.sum(axis=1) > .01
                    shares = {}
                    for score, order in ranks.items():
                        chosen = rankdata(order[indices], axis=1, method="ordinal") <= take
                        shares[score] = 100 * (volumes * chosen).sum(axis=1)[valid] / volumes.sum(axis=1)[valid]
                    row["valid"] = valid.sum()
                    row["low"], row["high"] = interval(shares["error"] - shares["surprise"])
                results.append(row)
    report = pd.DataFrame(results)
    report.to_csv(OUT / "screen_mechanisms.csv", index=False)
    print(report.loc[report.scale.eq(1)].round(2).to_string(index=False))


def batch_review(panel):
    columns = ["error_margin", "surprise_margin", "ramp_margin", "error", "excess_energy"]
    results = []
    for shift in range(30):
        batches = (np.arange(len(panel)) + shift) // 30
        for signal in columns:
            order = panel[signal].groupby(batches).rank(ascending=False, method="first")
            sizes = panel[signal].groupby(batches).transform("size")
            chosen = order <= np.ceil(.1 * sizes)
            reviewed = panel.loc[chosen]
            results.append(dict(shift=shift, signal=signal, selected=len(reviewed),
                                detected=reviewed.events.sum(), total=panel.events.sum(),
                                fraction=100 * reviewed.energy.sum() / panel.energy.sum()))
    table = pd.DataFrame(results)
    table.to_csv(OUT / "screen_batches.csv", index=False)
    print(table.loc[table["shift"].eq(0)].round(2).to_string(index=False))
    print(table.groupby("signal").fraction.agg(["min", "max"]).round(2).to_string())


if __name__ == "__main__":
    panel = inputs()
    batch_review(panel)
    mechanisms(panel)
    evaluate(panel)
    alternative_losses(panel)
