"""Coverage at the cost-minimizing headroom level under published and halved day-ahead errors.

Reads the daily tables written by analyze_rts_reserve_level.py for both forecast cases.
Writes results/highs/reserve_level/headroom_answer.csv and headroom_answer_summary.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analyze_rts_reserve_level import BLOCKS, FRONTIER, RULES, SEED
from run_rts_reserve_level import OUTPUT

CASES = {"published": "full", "halved": "full_err050"}
METRICS = ("cost_dollars", "unserved_mwh", "covered", "error_covered", "target_mw")
DRAWS = 2000
WEIGHTS = np.unique(np.r_[np.round(np.geomspace(300, 100_000, 61), -1), 2500, 3000, 10000, 20000])


def cube(daily, policies):
    wide = daily.pivot(index="day", columns="policy", values=list(METRICS))
    wide = wide.loc[:, pd.MultiIndex.from_product([METRICS, policies])]
    assert wide.notna().all().all() and np.all(np.diff(wide.index) == 1)
    return wide.to_numpy().reshape(len(wide), len(METRICS), len(policies))


def resample(values, block, rng):
    count = len(values)
    starts = rng.integers(count, size=(DRAWS, int(np.ceil(count / block)), 1))
    indices = (starts + np.arange(block)).reshape(DRAWS, -1)[:, :count] % count
    return values[indices].mean(axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cases = {case: folder.replace("full", "smoke") if args.smoke else folder for case, folder in CASES.items()}
    target = OUTPUT / ("smoke" if args.smoke else "")
    frames = {case: pd.read_csv(OUTPUT / folder / "reserve_level_daily.csv") for case, folder in cases.items()}
    days = sorted(set.intersection(*(set(frame.day) for frame in frames.values())))
    families = {case: [policy for policy in FRONTIER if policy in set(frame.policy)] for case, frame in frames.items()}
    families["rule"] = families["published"] + [policy for policy in RULES if policy in set(frames["published"].policy)]
    sources = {"published": "published", "halved": "halved", "rule": "published"}
    values = {family: cube(frames[sources[family]].loc[frames[sources[family]].day.isin(days)], policies)
              for family, policies in families.items() if policies}
    point = {family: array.mean(axis=0) for family, array in values.items()}
    stacked = np.concatenate([values[family] for family in values], axis=2)
    widths = np.cumsum([0] + [values[family].shape[2] for family in values])
    rows = []
    for block in BLOCKS:
        rng = np.random.default_rng(SEED)
        draws = resample(stacked, block, rng)
        split = {family: draws[:, :, widths[index]:widths[index + 1]] for index, family in enumerate(values)}
        for weight in WEIGHTS:
            best = {}
            for family in values:
                cost = point[family][0] + weight * point[family][1]
                chosen = int(np.argmin(cost))
                sample_cost = split[family][:, 0] + weight * split[family][:, 1]
                sample_choice = np.argmin(sample_cost, axis=1)
                pick = np.arange(DRAWS)
                record = dict(block_days=block, value_of_lost_load=weight, family=family,
                              best_policy=families[family][chosen], expected_cost=cost[chosen],
                              target_mw=point[family][4, chosen], ramp_coverage_pct=100 * point[family][2, chosen],
                              underforecast_coverage_pct=100 * point[family][3, chosen])
                for name, row in (("ramp_coverage_pct", 2), ("underforecast_coverage_pct", 3), ("target_mw", 4)):
                    sample = split[family][pick, row, sample_choice] * (100 if row < 4 else 1)
                    record[f"{name}_lower_95"], record[f"{name}_upper_95"] = np.quantile(sample, [.025, .975])
                best[family] = sample_cost[pick, sample_choice]
                rows.append(record)
            for family in ("halved", "rule"):
                if family in best:
                    saving = best["published"] - best[family]
                    low, high = np.quantile(saving, [.025, .975])
                    rows.append(dict(block_days=block, value_of_lost_load=weight, family=f"saving_{family}",
                                     expected_cost=float(np.min(point["published"][0] + weight * point["published"][1])
                                                         - np.min(point[family][0] + weight * point[family][1])),
                                     expected_cost_lower_95=low, expected_cost_upper_95=high))
    table = pd.DataFrame(rows)
    table.to_csv(target / "headroom_answer.csv", index=False)
    thirty = table.query("block_days == 30")
    summary = {}
    for family in values:
        part = thirty.query("family == @family")
        for low, high in ((300, 2_000), (2_100, 100_000)):
            window = part.loc[part.value_of_lost_load.between(low, high)]
            summary[f"{family}_{low}_{high}"] = dict(
                policies=sorted(set(window.best_policy)),
                underforecast_coverage_pct=[float(window.underforecast_coverage_pct.min()),
                                            float(window.underforecast_coverage_pct.max())],
                underforecast_coverage_lower_95_min=float(window.underforecast_coverage_pct_lower_95.min()),
                ramp_coverage_pct=[float(window.ramp_coverage_pct.min()), float(window.ramp_coverage_pct.max())])
    (target / "headroom_answer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=2))
    print(thirty.loc[thirty.value_of_lost_load.isin(WEIGHTS[::6])].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
