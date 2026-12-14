"""Summaries, paired contrasts and decision quantities for the headroom-level trajectories."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from run_rts_reserve_level import (CURTAILMENT, OUTPUT, RELATIVE_GAP, RULE_LEVELS, SCENARIO_LEVELS, TEST_START,
                                   LEVELS, folder_name, level_name, rule_name)

SEED = 20261125
BLOCKS = (7, 30)
WEIGHTS = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000)
FRONTIER = [level_name(level) for level in sorted(set(LEVELS) | set(SCENARIO_LEVELS))]
RULES = [rule_name(level) for level in RULE_LEVELS]
REFERENCES = ("online", "trailing", "oracle", "oracle_scaled", "error_oracle", *RULES)
METRICS = ("cost_dollars", "unserved_mwh", "curtailment_hours", "starts", "target_mw", "covered",
           "realized_headroom_mw", "schedule_shortfall_mw", "unserved_lines_relaxed_mwh",
           "unserved_ramp_relaxed_mwh", "unserved_both_relaxed_mwh", "unserved_covered_mwh",
           "error_covered", "mechanism_capacity_mwh", "mechanism_ramp_mwh", "mechanism_lines_mwh")


def load(mode, last_day):
    frames = []
    folder = OUTPUT / mode
    for policy_folder in sorted(path for path in folder.iterdir() if path.is_dir() and path.name != "logs"):
        days = sorted(policy_folder.glob("day_*.csv"))
        if not days:
            continue
        frames.append(pd.concat([pd.read_csv(path) for path in days], ignore_index=True))
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.loc[frame.day.le(last_day)]
    expected = set(range(TEST_START, last_day + 1))
    complete = [policy for policy, part in frame.groupby("policy") if set(part.day) == expected]
    frame = frame.loc[frame.policy.isin(complete)].copy()
    assert not frame.duplicated(["policy", "hour"]).any()
    assert frame.groupby(["policy", "day"]).size().eq(24).all()
    assert frame.groupby(["policy", "day"]).schedule_relative_gap.nunique().eq(1).all()
    core = ["cost_dollars", "unserved_mwh", "spill_mwh", "target_mw", "realized_upward_headroom_mw"]
    assert np.isfinite(frame[core]).all().all()
    assert (frame.forecast_upward_headroom_mw + frame.forecast_headroom_gap_mw >= frame.target_mw - 1e-3).all()
    curtailed = frame.unserved_mwh.gt(CURTAILMENT)
    diagnosis = ["unserved_lines_relaxed_mwh", "unserved_ramp_relaxed_mwh", "unserved_both_relaxed_mwh"]
    assert frame.loc[curtailed, diagnosis].notna().all().all()
    for column in diagnosis:
        frame[column] = frame[column].where(curtailed, frame.unserved_mwh)
        assert (frame[column] <= frame.unserved_mwh + 1e-5).all()
    assert (frame.unserved_both_relaxed_mwh <= frame[["unserved_lines_relaxed_mwh",
                                                      "unserved_ramp_relaxed_mwh"]].min(axis=1) + 1e-5).all()
    return frame


def daily_table(frame):
    frame = frame.assign(curtailment_hour=frame.unserved_mwh.gt(CURTAILMENT).astype(int),
                         forecast_error_mw=frame.realized_net_load_mw - frame.forecast_net_load_mw,
                         time_limited=frame.schedule_status.eq("Time limit reached").astype(int))
    daily = frame.groupby(["policy", "day"], as_index=False).agg(
        cost_dollars=("cost_dollars", "sum"), unserved_mwh=("unserved_mwh", "sum"),
        curtailment_hours=("curtailment_hour", "sum"), starts=("starts", "sum"),
        target_mw=("target_mw", "first"), realized_daily_max_ramp_mw=("realized_daily_max_ramp_mw", "first"),
        realized_daily_max_error_mw=("forecast_error_mw", "max"),
        realized_headroom_mw=("realized_upward_headroom_mw", "mean"),
        schedule_shortfall_mw=("forecast_headroom_gap_mw", "mean"),
        unserved_lines_relaxed_mwh=("unserved_lines_relaxed_mwh", "sum"),
        unserved_ramp_relaxed_mwh=("unserved_ramp_relaxed_mwh", "sum"),
        unserved_both_relaxed_mwh=("unserved_both_relaxed_mwh", "sum"),
        schedule_relative_gap=("schedule_relative_gap", "first"), schedule_seconds=("schedule_seconds", "first"),
        schedule_status=("schedule_status", "first"), schedule_retried=("schedule_retried", "first"),
        time_limited=("time_limited", "first"))
    daily["realized_daily_max_error_mw"] = daily.realized_daily_max_error_mw.clip(lower=0)
    daily["covered"] = (daily.target_mw >= daily.realized_daily_max_ramp_mw - 1e-6).astype(float)
    daily["error_covered"] = (daily.target_mw >= daily.realized_daily_max_error_mw - 1e-6).astype(float)
    daily["unserved_covered_mwh"] = daily.unserved_mwh * daily.covered
    total, lines, ramp, both = (daily[column] for column in ("unserved_mwh", "unserved_lines_relaxed_mwh",
                                                              "unserved_ramp_relaxed_mwh", "unserved_both_relaxed_mwh"))
    daily["mechanism_capacity_mwh"] = both
    daily["mechanism_ramp_mwh"] = .5 * ((total - ramp) + (lines - both))
    daily["mechanism_lines_mwh"] = .5 * ((total - lines) + (ramp - both))
    assert np.allclose(daily[["mechanism_capacity_mwh", "mechanism_ramp_mwh", "mechanism_lines_mwh"]].sum(axis=1),
                       total, atol=1e-6)
    return daily


def bootstrap_means(daily, policies, draws):
    wide = daily.pivot(index="day", columns="policy", values=list(METRICS))
    wide = wide.loc[:, pd.MultiIndex.from_product([METRICS, policies])]
    assert wide.notna().all().all() and np.all(np.diff(wide.index) == 1)
    values = wide.to_numpy()
    point = values.mean(axis=0)
    rng = np.random.default_rng(SEED)
    samples = {}
    for block in BLOCKS:
        count = len(values)
        starts = rng.integers(count, size=(draws, int(np.ceil(count / block)), 1))
        indices = (starts + np.arange(block)).reshape(draws, -1)[:, :count] % count
        samples[block] = values[indices].mean(axis=1)
    columns = wide.columns
    return point, samples, {key: position for position, key in enumerate(columns)}


def interval(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return np.nan, np.nan
    return tuple(np.quantile(finite, [.025, .975]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--last-day", type=int, default=365)
    parser.add_argument("--error-scale", type=float, default=1.)
    args = parser.parse_args()
    mode = folder_name(args.smoke, args.error_scale)
    last_day = TEST_START + 1 if args.smoke else args.last_day
    frame = load(mode, last_day)
    daily = daily_table(frame)
    policies = [policy for policy in FRONTIER + list(REFERENCES) if policy in set(daily.policy)]
    frontier = [policy for policy in FRONTIER if policy in policies]
    draws = 100 if args.smoke else 2000
    point, samples, where = bootstrap_means(daily, policies, draws)

    def mean(metric, policy, block=None):
        position = where[(metric, policy)]
        return point[position] if block is None else samples[block][:, position]

    summary = daily.groupby("policy").agg(
        days=("day", "nunique"), target_mw=("target_mw", "mean"), coverage_pct=("covered", "mean"),
        error_coverage_pct=("error_covered", "mean"),
        cost_dollars=("cost_dollars", "mean"), unserved_mwh=("unserved_mwh", "mean"),
        curtailment_hours=("curtailment_hours", "mean"), starts=("starts", "mean"),
        realized_headroom_mw=("realized_headroom_mw", "mean"), schedule_shortfall_mw=("schedule_shortfall_mw", "mean"),
        unserved_lines_relaxed_mwh=("unserved_lines_relaxed_mwh", "mean"),
        unserved_ramp_relaxed_mwh=("unserved_ramp_relaxed_mwh", "mean"),
        unserved_both_relaxed_mwh=("unserved_both_relaxed_mwh", "mean"),
        mechanism_capacity_mwh=("mechanism_capacity_mwh", "mean"), mechanism_ramp_mwh=("mechanism_ramp_mwh", "mean"),
        mechanism_lines_mwh=("mechanism_lines_mwh", "mean"),
        unserved_covered_mwh=("unserved_covered_mwh", "mean"),
        days_with_unserved=("curtailment_hours", lambda values: int((values > 0).sum())),
        maximum_gap=("schedule_relative_gap", "max"),
        schedules_above_gap=("schedule_relative_gap", lambda values: int((values > RELATIVE_GAP + 1e-8).sum())),
        time_limited=("time_limited", "sum"),
        retried=("schedule_retried", "sum"), median_seconds=("schedule_seconds", "median"),
        maximum_seconds=("schedule_seconds", "max")).reindex(policies)
    summary["coverage_pct"] *= 100
    summary["error_coverage_pct"] *= 100
    summary["unserved_on_covered_days_share"] = summary.unserved_covered_mwh / summary.unserved_mwh
    association = []
    for policy, part in daily.groupby("policy"):
        for driver in ("realized_daily_max_error_mw", "realized_daily_max_ramp_mw", "target_mw"):
            correlation = np.nan
            if part.unserved_mwh.nunique() > 1 and part[driver].nunique() > 1:
                correlation = part.unserved_mwh.corr(part[driver], method="spearman")
            association.append(dict(policy=policy, driver=driver, spearman=correlation))
    association = pd.DataFrame(association)

    contrasts = []
    means = []
    for policy in policies:
        for metric in ("cost_dollars", "unserved_mwh", "covered", "error_covered", "target_mw"):
            for block in BLOCKS:
                low, high = interval(mean(metric, policy, block))
                means.append(dict(policy=policy, metric=metric, block_days=block, point=mean(metric, policy),
                                  lower_95=low, upper_95=high))
    pairs = [(right, left) for left, right in zip(frontier[:-1], frontier[1:])]
    pairs += [(policy, "rolling_x100") for policy in REFERENCES if policy in policies and "rolling_x100" in policies]
    for policy, comparator in (("oracle", "rolling_x060"), ("oracle", "rolling_x080"),
                               ("error_oracle", "rolling_x060"), ("error_oracle", "rolling_x080"),
                               ("error_oracle", "oracle")):
        if {policy, comparator} <= set(policies):
            pairs.append((policy, comparator))
    if {"online", "trailing"} <= set(policies):
        pairs.append(("online", "trailing"))
    for level in RULE_LEVELS:
        if {rule_name(level), level_name(level)} <= set(policies):
            pairs.append((rule_name(level), level_name(level)))
    for lower, upper in zip(RULE_LEVELS[:-1], RULE_LEVELS[1:]):
        if {rule_name(lower), level_name(upper)} <= set(policies):
            pairs.append((rule_name(lower), level_name(upper)))
    pairs = list(dict.fromkeys(pairs))
    for left, right in pairs:
        for metric in METRICS:
            for block in BLOCKS:
                low, high = interval(mean(metric, left, block) - mean(metric, right, block))
                contrasts.append(dict(left=left, right=right, metric=metric, block_days=block,
                                      difference=mean(metric, left) - mean(metric, right), lower_95=low, upper_95=high))
        for block in BLOCKS:
            delta_cost = mean("cost_dollars", left, block) - mean("cost_dollars", right, block)
            delta_unserved = mean("unserved_mwh", left, block) - mean("unserved_mwh", right, block)
            ratio = np.where(delta_unserved < 0, delta_cost / np.where(delta_unserved < 0, -delta_unserved, 1), np.nan)
            low, high = interval(ratio)
            point_cost = mean("cost_dollars", left) - mean("cost_dollars", right)
            point_unserved = mean("unserved_mwh", left) - mean("unserved_mwh", right)
            contrasts.append(dict(left=left, right=right, metric="cost_per_avoided_mwh", block_days=block,
                                  difference=point_cost / -point_unserved if point_unserved < 0 else np.nan,
                                  lower_95=low, upper_95=high,
                                  share_of_draws_with_reduction=float(np.mean(delta_unserved < 0))))

    levels = np.array([mean("target_mw", policy) for policy in frontier])
    adjusted = []
    for policy in REFERENCES:
        if policy not in policies or len(frontier) < 2:
            continue
        level = mean("target_mw", policy)
        upper_index = int(np.clip(np.searchsorted(levels, level), 1, len(levels) - 1))
        lower_policy, upper_policy = frontier[upper_index - 1], frontier[upper_index]
        weight = (level - levels[upper_index - 1]) / (levels[upper_index] - levels[upper_index - 1])
        for metric in ("cost_dollars", "unserved_mwh", "curtailment_hours", "covered", "error_covered"):
            def reference(block=None):
                return (1 - weight) * mean(metric, lower_policy, block) + weight * mean(metric, upper_policy, block)
            for block in BLOCKS:
                low, high = interval(mean(metric, policy, block) - reference(block))
                adjusted.append(dict(policy=policy, lower_level=lower_policy, upper_level=upper_policy,
                                     interpolation_weight=weight, metric=metric, block_days=block,
                                     policy_mean=mean(metric, policy), frontier_mean=reference(),
                                     difference=mean(metric, policy) - reference(), lower_95=low, upper_95=high))

    decisions = []
    for weight in WEIGHTS:
        scores = np.array([mean("cost_dollars", policy) + weight * mean("unserved_mwh", policy) for policy in frontier])
        record = dict(value_of_lost_load=weight, best_level=frontier[int(np.argmin(scores))])
        for block in BLOCKS:
            draws_scores = np.column_stack([mean("cost_dollars", policy, block) + weight * mean("unserved_mwh", policy, block)
                                            for policy in frontier])
            choice = pd.Series(np.array(frontier)[np.argmin(draws_scores, axis=1)]).value_counts(normalize=True)
            record[f"choice_shares_{block}d"] = json.dumps(choice.round(4).to_dict())
        decisions.append(record)

    curve = []
    for weight in np.unique(np.round(np.geomspace(300, 100_000, 61), -1)):
        scores = np.array([mean("cost_dollars", policy) + weight * mean("unserved_mwh", policy) for policy in frontier])
        for block in BLOCKS:
            draws_scores = np.column_stack([mean("cost_dollars", policy, block) + weight * mean("unserved_mwh", policy, block)
                                            for policy in frontier])
            shares = np.bincount(np.argmin(draws_scores, axis=1), minlength=len(frontier)) / len(draws_scores)
            curve.append(dict(value_of_lost_load=weight, block_days=block, best_level=frontier[int(np.argmin(scores))],
                              best_target_mw=levels[int(np.argmin(scores))],
                              **{f"share_{policy}": share for policy, share in zip(frontier, shares)}))

    rules = [policy for policy in RULES if policy in policies]
    extended = frontier + rules
    savings = []
    if rules:
        for weight in np.unique(np.round(np.geomspace(300, 100_000, 61), -1)):
            def best(family, block=None):
                values = [mean("cost_dollars", policy, block) + weight * mean("unserved_mwh", policy, block)
                          for policy in family]
                return np.min(np.column_stack(values), axis=1) if block else min(values)
            def chosen(family):
                return family[int(np.argmin([mean("cost_dollars", policy) + weight * mean("unserved_mwh", policy)
                                             for policy in family]))]
            record = dict(value_of_lost_load=weight, best_rolling=chosen(frontier), best_rule=chosen(extended),
                          saving=best(frontier) - best(extended), best_wind=chosen(rules),
                          saving_wind_only=best(frontier) - best(rules))
            for block in BLOCKS:
                low, high = interval(best(frontier, block) - best(extended, block))
                record[f"lower_95_{block}d"], record[f"upper_95_{block}d"] = low, high
                low, high = interval(best(frontier, block) - best(rules, block))
                record[f"wind_only_lower_95_{block}d"], record[f"wind_only_upper_95_{block}d"] = low, high
            savings.append(record)

    output = OUTPUT / mode
    daily.to_csv(output / "reserve_level_daily.csv", index=False)
    summary.to_csv(output / "reserve_level_summary.csv")
    pd.DataFrame(contrasts).to_csv(output / "reserve_level_contrasts.csv", index=False)
    pd.DataFrame(means).to_csv(output / "reserve_level_means.csv", index=False)
    comparison_columns = ("policy", "lower_level", "upper_level", "interpolation_weight", "metric", "block_days",
                          "policy_mean", "frontier_mean", "difference", "lower_95", "upper_95")
    pd.DataFrame(adjusted, columns=comparison_columns).to_csv(output / "reserve_level_frontier_adjusted.csv", index=False)
    pd.DataFrame(decisions).to_csv(output / "reserve_level_decisions.csv", index=False)
    pd.DataFrame(curve).to_csv(output / "reserve_level_decision_curve.csv", index=False)
    association.to_csv(output / "reserve_level_association.csv", index=False)
    if savings:
        pd.DataFrame(savings).to_csv(output / "reserve_level_rule_savings.csv", index=False)
    protocol = dict(status="passed", mode=mode, policies=policies, scored_days=int(daily.day.nunique()),
                    relative_gap_target=RELATIVE_GAP, bootstrap=dict(method="paired circular day blocks",
                    replicates=draws, block_days=list(BLOCKS), seed=SEED),
                    curtailment_threshold_mwh=CURTAILMENT,
                    schedules=int(daily.shape[0]), schedules_above_gap=int(summary.schedules_above_gap.sum()),
                    time_limited_schedules=int(summary.time_limited.sum()), retried_schedules=int(summary.retried.sum()),
                    maximum_gap=float(summary.maximum_gap.max()),
                    mechanism_split="Shapley average over the two orders of relaxing line ratings and ramp limits; "
                                    "the remainder with both relaxed is attributed to committed capacity")
    (output / "reserve_level_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())
    print(pd.DataFrame(contrasts).query("metric in ['cost_dollars', 'unserved_mwh', 'cost_per_avoided_mwh'] "
                                        "and block_days == 30").round(3).to_string(index=False))
    if adjusted:
        print(pd.DataFrame(adjusted).query("block_days == 30").round(3).to_string(index=False))
    print(pd.DataFrame(decisions).to_string(index=False))
    print(association.pivot(index="policy", columns="driver", values="spearman").round(3).to_string())


if __name__ == "__main__":
    main()
