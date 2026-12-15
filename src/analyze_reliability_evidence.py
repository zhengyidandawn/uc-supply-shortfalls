"""Reconstruct risk, costs, influence, prospective contrasts and temporal validation from saved records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from decision_prices import SENSITIVITY_GRID


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "highs" / "reserve_level"
OUT = BASE / "evidence"
SEED = 20261214


def blocks(count, width=30):
    rng = np.random.default_rng(SEED)
    origins = rng.integers(count, size=(4000, int(np.ceil(count / width)), 1))
    return (origins + np.arange(width)).reshape(4000, -1)[:, :count] % count


def interval(values):
    return np.nanquantile(values, [.025, .975])


def delta(values, width=30):
    data = np.asarray(values)
    low, high = interval(data[blocks(len(data), width)].mean(axis=1))
    return dict(estimate=data.mean(), low=low, high=high)


def daily(case):
    data = pd.read_csv(BASE / case / "reserve_level_daily.csv")
    assert not data.duplicated(["day", "policy"]).any()
    assert data.groupby("policy").size().eq(276).all()
    assert set(data.day) == set(range(90, 366))
    return data.sort_values(["policy", "day"]).reset_index(drop=True)


def screening():
    results, joint, robustness, differences = [], [], [], []
    for case in ("full", "full_err050"):
        frame = daily(case)
        for name, group in frame.groupby("policy"):
            group = group.reset_index(drop=True)
            energy = group.unserved_mwh.to_numpy()
            event = group.curtailment_hours.to_numpy() > 0
            observed = group.realized_daily_max_error_mw.to_numpy()
            actual = group.realized_daily_max_ramp_mw.to_numpy()
            target = group.target_mw.to_numpy()
            for ramp_ok in (0, 1):
                for error_ok in (0, 1):
                    subset = group.covered.eq(ramp_ok) & group.error_covered.eq(error_ok)
                    joint.append(dict(case=case, policy=name, ramp_covered=ramp_ok, error_covered=error_ok,
                                      days=subset.sum(), events=event[subset].sum(), energy=energy[subset].sum(),
                                      hours=group.curtailment_hours[subset].sum()))
            count = int((observed > target + 1e-6).sum())
            if not count or not energy.sum():
                continue
            for label, score in [("error_margin", observed - target), ("ramp_margin", actual - target),
                                 ("error", observed), ("ramp", actual)]:
                selected = np.argsort(-score, kind="stable")[:count]
                results.append(dict(case=case, policy=name, score=label, flagged=count,
                                    detected=event[selected].sum(), total_events=event.sum(),
                                    energy_pct=100 * energy[selected].sum() / energy.sum(),
                                    tail_mean=np.sort(energy)[-14:].mean(), worst=energy.max(),
                                    worst_two_pct=100 * np.sort(energy)[-2:].sum() / energy.sum()))
            if name not in ("rolling_x060", "rolling_x080", "rolling_x100", "rolling_x140", "rolling_x170"):
                continue
            for sample, keep in [("all", np.ones(len(group), bool)), ("first_half", group.day.lt(228)),
                                 ("second_half", group.day.ge(228)), ("drop_april_pair", ~group.day.isin([116, 117])),
                                 ("gap_1pct", group.schedule_relative_gap.le(.01000001))]:
                subset = group[keep]
                if subset.unserved_mwh.sum() == 0:
                    continue
                for label, score in [("error", observed - target), ("ramp", actual - target)]:
                    selected = np.argsort(-score[keep], kind="stable")[:int((1 - subset.error_covered).sum())]
                    robustness.append(dict(case=case, policy=name, sample=sample, score=label, days=len(subset),
                                           flagged=len(selected), events=event[keep].sum(),
                                           detected=event[keep][selected].sum(),
                                           energy_pct=100 * energy[keep][selected].sum() / energy[keep].sum()))
            if case != "full" or name != "rolling_x100":
                continue
            for width in (7, 30):
                indices = blocks(len(group), width)
                volume = energy[indices]
                caught = []
                for signal in (observed - target, actual - target):
                    order = rankdata(-signal[indices], axis=1, method="ordinal")
                    captured = order <= ((observed - target)[indices] > 1e-6).sum(axis=1, keepdims=True)
                    caught.append((volume * captured).sum(axis=1))
                denominator = volume.sum(axis=1)
                valid = denominator > 0
                low, high = interval(100 * (caught[0] - caught[1])[valid] / denominator[valid])
                differences.append(dict(block=width, low=low, high=high, valid=valid.sum()))
    for table, name in [(joint, "joint"), (results, "capture"), (robustness, "capture_checks"),
                        (differences, "capture_intervals")]:
        pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False)


def envelope(cost, loss):
    rows = []
    for label in cost.index:
        lower, upper = 0., np.inf
        for other in cost.index:
            difference = loss[other] - loss[label]
            if difference > 0:
                lower = max(lower, (cost[label] - cost[other]) / difference)
            elif difference < 0:
                upper = min(upper, (cost[label] - cost[other]) / difference)
            elif cost[other] < cost[label]:
                upper = -1.
        if upper > lower:
            rows.append(dict(policy=label, lower=lower, upper=upper))
    return rows


def decisions():
    schedules, choices, diagnostics, breakpoints, influence = {}, [], [], [], []
    for case in ("full", "full_err050"):
        data = daily(case)
        candidates = data[data.policy.str.startswith("rolling_x")]
        cost, loss = [candidates.pivot(index="day", columns="policy", values=metric)
                      for metric in ("cost_dollars", "unserved_mwh")]
        breakpoints.extend([dict(case=case, **entry) for entry in envelope(cost.mean(), loss.mean())])
        for value in SENSITIVITY_GRID:
            score = cost + value * loss
            train, test = score.iloc[:138], score.iloc[138:]
            choice = train.mean().idxmin()
            winner = test.mean().idxmin()
            reference = "rolling_x100"
            schedules[case, value] = test[choice].to_numpy()
            choices.append(dict(case=case, voll=value, trained=choice, later_best=winner,
                                full_best=score.mean().idxmin(), train_days=len(train), test_days=len(test),
                                cost_day=cost[choice].iloc[138:].mean(), loss_day=loss[choice].iloc[138:].mean(),
                                regret=(test[choice] - test[winner]).mean(),
                                **delta(test[choice] - test[reference])))
            for sample, subset in [("all", score), ("without_pair", score.drop([116, 117]))]:
                policy = subset.mean().idxmin()
                diagnostics.append(dict(case=case, voll=value, sample=sample, policy=policy,
                                        mean_score=subset[policy].mean(), loss=loss.loc[subset.index, policy].mean()))
            for start in range(len(score) - 29):
                retained = score.drop(score.index[start:start + 30])
                influence.append(dict(case=case, voll=value, omit_start=start + 90, best=retained.mean().idxmin()))
    savings = [dict(voll=value, **delta(schedules["full", value] - schedules["full_err050", value]))
               for value in SENSITIVITY_GRID]
    for table, name in [(choices, "temporal"), (savings, "later_savings"), (diagnostics, "influence"),
                        (breakpoints, "breakpoints"), (influence, "delete_month")]:
        pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False)


def decompose():
    folder = BASE / "full"
    source = ROOT / "data" / "raw" / "rts_gmlc" / "source" / "RTS_Data" / "SourceData"
    generators = pd.read_csv(source / "gen.csv")
    units = generators[generators["Unit Type"].isin(["CC", "CT", "STEAM", "NUCLEAR"])]
    fuel = units["Fuel Price $/MMBTU"]
    expense = (fuel * units["HR_avg_0"] / 1000 + units.VOM).to_numpy()
    start = (fuel * units["Start Heat Hot MBTU"] + units["Non Fuel Start Cost $"]).to_numpy()
    stop = units["Non Fuel Shutdown Cost $"].to_numpy()
    initial = np.array(json.loads((folder / "initial_state.json").read_text())["state"]["on"])
    daily_cost = daily("full").set_index(["policy", "day"])
    records = []
    for policy in ["rolling_x060", "rolling_x100", "rolling_x140", "rolling_x170", "rolling_x200",
                   "error_oracle", "wind_rule_x100", "wind_rule_x140", "wind_rule_x170"]:
        previous = initial.copy()
        for day in range(90, 366):
            path = folder / policy / f"day_{day:03d}"
            data = pd.read_csv(path.with_suffix(".csv"))
            with np.load(path.with_suffix(".npz")) as archive:
                status, power = archive["on"].astype(float), archive["power"].astype(float)
            change = np.diff(np.vstack([previous, status]), axis=0)
            previous = status[-1]
            generation = power.sum(axis=0)
            transition_cost = (np.maximum(change, 0) @ start + np.maximum(-change, 0) @ stop).sum()
            energy_cost = expense @ generation
            np.testing.assert_allclose(transition_cost + energy_cost, daily_cost.at[(policy, day), "cost_dollars"],
                                       atol=.15, rtol=0)
            gap = data.realized_net_load_mw - data.forecast_net_load_mw - data.target_mw
            covered = data.forecast_upward_headroom_mw + 1e-4 >= data.target_mw
            records.append(dict(policy=policy, day=day, energy_cost=energy_cost, transitions=transition_cost,
                                starts=np.maximum(change, 0).sum(), unit_hours=status.sum(), thermal=generation.sum(),
                                energy_price=energy_cost / generation.sum(), operating=energy_cost + transition_cost,
                                scheduled=data.forecast_upward_headroom_mw.mean(), realized=data.realized_upward_headroom_mw.mean(),
                                target=data.target_mw.mean(), deficit_hours=(~covered).sum(),
                                biggest_gap=data.forecast_headroom_gap_mw.max(), curtailment=data.unserved_mwh.sum(),
                                spill=data.spill_mwh.sum(), excess_energy=gap.clip(lower=0).sum(),
                                max_excess=max(0, gap.max()), excess_hours=(gap > 1e-6).sum(),
                                sum_covered_loss=data.loc[covered, "unserved_mwh"].sum()))
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "operating_daily.csv", index=False)
    frame.groupby("policy").mean(numeric_only=True).to_csv(OUT / "operating.csv")
    rows = []
    for level in (100, 140, 170):
        wind, roll = [frame[frame.policy == f"{kind}_x{level}"].set_index("day") for kind in ("wind_rule", "rolling")]
        volume = (wind.thermal - roll.thermal) * (wind.energy_price + roll.energy_price) / 2
        mix = (wind.energy_price - roll.energy_price) * (wind.thermal + roll.thermal) / 2
        np.testing.assert_allclose(volume + mix, wind.energy_cost - roll.energy_cost, atol=1e-6)
        for metric, diff in [("quantity", volume), ("mix", mix)] + [(key, wind[key] - roll[key])
                            for key in wind.select_dtypes("number").columns]:
            rows.append(dict(scale=level / 100, metric=metric, **delta(diff)))
    pd.DataFrame(rows).to_csv(OUT / "cost_contrast.csv", index=False)


def local_security():
    rows = []
    for scale in (100, 140, 170):
        frame = pd.read_csv(BASE / "security" / f"rolling_x{scale}.csv.gz")
        assert frame.hour.is_unique and len(frame) == 6624
        assert np.allclose(frame.intact, frame.published, atol=.001, rtol=0)
        target = daily("full").query("policy == @frame.policy.iloc[0]").set_index("day")
        covered = frame.day.map(target.error_covered).astype(bool)
        rows.append(dict(scale=scale / 100, cases=frame.cases.sum(), positive=frame.positive.sum(),
                         vulnerable_hours=(frame.positive > 0).sum(), intact_day=frame.intact.sum() / 276,
                         worst_hour=frame.worst.mean(), uniform_hour=frame.uniform.mean(),
                         weighted_day=frame.weighted.sum() / 276, weighted_hours=frame.weighted_event.sum(),
                         conditional_trip_hour=frame.weighted_trip.mean(),
                         covered_trip_pct=100 * frame.weighted_trip[covered].sum() / frame.weighted_trip.sum(),
                         covered_worst_pct=100 * frame.worst[covered].sum() / frame.worst.sum(),
                         **delta((frame.weighted - frame.intact).groupby(frame.day).sum())))
    pd.DataFrame(rows).to_csv(OUT / "unit_loss.csv", index=False)


def direct_contrasts():
    frame = daily("full")
    results = []
    for first, second in [("error_oracle", "rolling_x060"), ("oracle_scaled", "rolling_x100"),
                          ("wind_rule_x100", "rolling_x100"), ("wind_rule_x140", "rolling_x170"),
                          ("rolling_x140", "rolling_x100"), ("rolling_x170", "rolling_x140")]:
        left, right = [frame[frame.policy.eq(name)].set_index("day") for name in (first, second)]
        within_gap = (left.schedule_relative_gap <= .01000001) & (right.schedule_relative_gap <= .01000001)
        if (first, second) == ("rolling_x170", "rolling_x140"):
            pairs = pd.DataFrame(index=left.index)
            pairs["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(pairs.index, unit="D")
            pairs["within_gap"] = within_gap.astype(int)
            for scale, policy in [(140, right), (170, left)]:
                pairs[f"gap_pct_x{scale}"] = 100 * policy.schedule_relative_gap
                pairs[f"shortfall_day_x{scale}"] = (policy.curtailment_hours > 0).astype(int)
                pairs[f"ens_mwh_x{scale}"] = policy.unserved_mwh
            pairs["ens_reduction_mwh"] = right.unserved_mwh - left.unserved_mwh
            pairs["cost_increase_usd"] = left.cost_dollars - right.cost_dollars
            pairs.to_csv(OUT / "paired_reserve_days.csv")
        for label, subset in [("all", left.index), ("without_pair", left.index.difference([116, 117])),
                              ("within_gap", left.index[within_gap]),
                              ("first_half", left.index[:138]), ("second_half", left.index[138:])]:
            for metric in ("unserved_mwh", "cost_dollars", "realized_headroom_mw", "target_mw", "curtailment_hours"):
                values = left.loc[subset, metric] - right.loc[subset, metric]
                results.append(dict(first=first, second=second, sample=label, n=len(subset), metric=metric, **delta(values)))
    pd.DataFrame(results).to_csv(OUT / "direct.csv", index=False)


def common():
    from common_accuracy import read_case, report_strata
    folder = BASE / "common_state"
    targets = pd.read_csv(folder / "targets.csv", index_col="day")
    results, audit = [], []
    for policy in ("ramp95", "history90", "wind90"):
        paths = sorted(folder.glob(f"{policy}_*.csv"))
        assert len(paths) == 276, (policy, len(paths))
        for path in paths:
            day = int(path.stem.split("_")[-1])
            frame, row, previous = read_case(path, targets.at[day, policy])
            audit.append(row)
            assert frame.day.eq(day).all()
            assert np.array_equal(frame.hour, np.arange(day * 24, day * 24 + 24))
            assert (frame.policy == policy).all()
            assert frame.schedule_relative_gap.nunique() == 1
            assert frame.schedule_objective.nunique() == 1
            assert (frame.forecast_upward_headroom_mw + frame.forecast_headroom_gap_mw >= frame.target_mw - .001).all()
            assert frame.unserved_mwh.ge(-1e-6).all() and frame.cost_dollars.notna().all()
            np.testing.assert_allclose(frame.target_mw, targets.at[day, policy], atol=1e-6)
            error = targets.at[day, "error"]
            target = frame.target_mw.mean()
            gap = error - target
            results.append(dict(policy=policy, day=day, target=target, ramp=100 * (targets.at[day, "ramp"] <= target),
                                coverage=100 * (gap <= 1e-6), deficit=max(gap, 0), pinball=max(.9 * gap, -.1 * gap),
                                cost=frame.cost_dollars.sum(), energy=frame.unserved_mwh.sum(),
                                scheduled=frame.forecast_upward_headroom_mw.mean(),
                                events=int(frame.unserved_mwh.max() > .01), hours=(frame.unserved_mwh > .01).sum(),
                                refined=int("initial_gap" in previous), selected=int(previous.get("second_selected",False)),
                                original_gap=previous.get("initial_gap",previous.schedule_relative_gap),
                                extended=int(row["rerun"]), replaced=int(row["replaced"]),
                                gap=frame.schedule_relative_gap.iloc[0], retry=int(frame.schedule_retried.iloc[0]),
                                capped=int(frame.schedule_status.iloc[0] == "Time limit reached")))
    data = pd.DataFrame(results)
    assert not data.duplicated(["day", "policy"]).any()
    assert data.groupby("day").size().eq(3).all() and set(data.day) == set(range(90, 366))
    report_strata(audit, OUT, blocks)
    data["daily_score"] = data.cost + 10000 * data.energy
    data.to_csv(OUT / "common_daily.csv", index=False)
    report = data.groupby("policy").mean(numeric_only=True)
    counts = ["events", "hours", "capped", "retry", "refined", "selected", "extended", "replaced"]
    report[counts] = data.groupby("policy")[counts].sum()
    report["max_gap"] = data.groupby("policy").gap.max()
    report.to_csv(OUT / "common_summary.csv")
    checks = []
    clean = data.groupby("day").gap.max().le(.01000001)
    for first, second in [("wind90", "history90"), ("history90", "ramp95"), ("wind90", "ramp95")]:
        left, right = [data[data.policy.eq(name)].set_index("day") for name in (first, second)]
        for sample, subset in [("all", left.index), ("within_gap", clean[clean].index),
                               ("without_pair", left.index.difference([116, 117])),
                               ("early", left.index[:138]), ("late", left.index[138:])]:
            for metric in ("target", "cost", "energy", "hours", "events", "coverage", "deficit", "pinball", "daily_score"):
                for width in (7, 30):
                    checks.append(dict(first=first, second=second, sample=sample, n=len(subset), block=width,
                                       metric=metric, **delta(left.loc[subset, metric] - right.loc[subset, metric], width)))
    pd.DataFrame(checks).to_csv(OUT / "common_differences.csv", index=False)
    signals = pd.read_csv(OUT / "screen_daily.csv", index_col="day")
    rankings = []
    for policy, group in data.groupby("policy"):
        series = group.set_index("day").sort_index()
        for label, sample in [("all", series), ("without_pair", series.drop([116, 117]))]:
            indices = blocks(len(sample))
            volume = sample.energy.to_numpy()[indices]
            total = volume.sum(axis=1)
            valid = total > .01
            captures = {}
            row = dict(policy=policy, sample=label, valid=valid.sum(), total=sample.energy.sum())
            for name in ("error", "surprise", "ramp"):
                score = (signals.loc[sample.index, name] - sample.target).to_numpy()
                selected = np.argsort(-score, kind="stable")[:28]
                row[name] = 100 * sample.energy.iloc[selected].sum() / sample.energy.sum()
                row[name + "_days"] = sample.events.iloc[selected].sum()
                chosen = rankdata(-score[indices], axis=1, method="ordinal") <= 28
                captures[name] = (100 * (volume * chosen).sum(axis=1)[valid]) / total[valid]
            for name in ("surprise", "ramp"):
                row[name + "_low"], row[name + "_high"] = interval(captures["error"] - captures[name])
            rankings.append(row)
    pd.DataFrame(rankings).to_csv(OUT / "common_capture.csv", index=False)
    print(report.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--common", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.common:
        common()
    else:
        screening()
        decisions()
        direct_contrasts()
        local_security()
        decompose()
