"""Conditional dispatch under matched, persistent generator availability histories."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from run_rts_deliverability import Dispatch
from run_rts_reserve_level import OUTPUT, TEST_START, load_state, system


SEED = 20261214
SCALES = (100, 140, 170)
DIRECTORY = OUTPUT / "persistent"


def initialize(smoke):
    global network, baseline, replay, initial, transition, probability, fail, repair, schedules, folder, period
    network = system()
    period = 3 if smoke else 276
    folder = DIRECTORY / "smoke" if smoke else DIRECTORY
    maximum, ramp = network["maximum"], network["ramp"]
    transition = np.minimum(maximum, np.maximum(network["minimum"], ramp))
    units = network["thermal"]
    probability = units["FOR"].to_numpy()
    failure_rate = 1. / units["MTTF Hr"].to_numpy()
    repair_rate = 1. / units["MTTR Hr"].to_numpy()
    np.testing.assert_allclose(probability, failure_rate / (failure_rate + repair_rate))
    change = -np.expm1(-failure_rate - repair_rate)
    fail, repair = probability * change, (1 - probability) * change
    np.testing.assert_allclose((1 - probability) * fail, probability * repair)
    source = OUTPUT / "full"
    initial, _, _ = load_state(source / "initial_state.json")
    schedules = {}
    baseline = pd.read_csv(source / "reserve_level_daily.csv").set_index(["policy", "day"])
    for scale in SCALES:
        records = []
        for day in range(TEST_START, TEST_START + period):
            with np.load(source / f"rolling_x{scale}" / f"day_{day:03d}.npz") as archive:
                records.append(archive["on"])
        status = np.vstack(records).astype(bool)
        ceilings = np.tile(maximum, (len(status), 1))
        for index in range(len(status) - 2, -1, -1):
            ceilings[index] = np.minimum(maximum, np.where(status[index + 1], ceilings[index + 1] + ramp, transition))
        schedules[scale] = (status, ceilings)
    replay = Dispatch(None, *network["params"], np.zeros(len(maximum)), recourse=True)
    replay.origin.bounds(-np.inf, maximum)
    replay.model.costs(replay.shed, 100_000)
    replay.model.costs(replay.spill, 100_000)
    replay.model.costs(replay.power, network["energy"])
    replay.model.costs(replay.up, 0)
    replay.spill.bounds(0, replay.generators_at_bus @ maximum)


def scenario(index):
    destination = folder / ("intact.csv" if index == -1 else f"path_{index:03d}.csv")
    if destination.is_file():
        return f"{index} cached"
    rng = np.random.default_rng([SEED, index + 1])
    outages = np.zeros((period * 24, len(probability)), dtype=bool)
    if index >= 0:
        uniforms = rng.random(outages.shape)
        outages[0] = uniforms[0] < probability
        for hour in range(1, len(outages)):
            outages[hour] = np.where(outages[hour - 1], uniforms[hour] >= repair, uniforms[hour] < fail)
    records = []
    ramp, minimum, maximum = network["ramp"], network["minimum"], network["maximum"]
    for scale, (schedule, ceiling) in schedules.items():
        previous, power = initial[0].astype(bool), initial[1].copy()
        for offset, prescribed in enumerate(schedule):
            hour = TEST_START * 24 + offset
            missing = prescribed & outages[offset]
            current = prescribed & ~missing
            lower = np.maximum(minimum * current, (power - ramp) * (previous & current))
            upper = np.minimum(ceiling[offset], np.where(previous, power + ramp, transition) * current)
            assert (lower <= upper + 1e-5).all()
            assert (power[~prescribed] <= transition[~prescribed] + 1e-5).all()
            demand, available = network["load"][0][hour], network["clean"][0][hour]
            replay.balance.bounds(demand, demand)
            replay.clean.bounds(0, available)
            replay.shed.bounds(0, demand)
            replay.power.bounds(lower, np.maximum(lower, upper))
            replay.model.solve()
            power = replay.power.values.copy()
            loss = replay.shed.values.sum()
            capacity = max(0., demand.sum() - available.sum() - maximum @ current)
            assert loss + 1e-4 >= capacity
            if offset % 24 == 0:
                record = dict(path=index, scale=scale, day=hour // 24, loss=0., capacity=0., hours=0,
                              outage_hours=0, multi_hours=0, absent_unit_hours=0, all_down=0)
                records.append(record)
            record["loss"] += loss
            record["capacity"] += capacity
            record["hours"] += int(loss > .01)
            record["outage_hours"] += int(missing.any())
            record["multi_hours"] += int(missing.sum() > 1)
            record["absent_unit_hours"] += int(missing.sum())
            record["all_down"] += int(outages[offset].sum())
            previous = current
    result = pd.DataFrame(records)
    if index == -1:
        for scale, group in result.groupby("scale"):
            archived = baseline.loc[f"rolling_x{scale}", "unserved_mwh"].reindex(group.day)
            print("Intact check", scale, group.loss.sum(), archived.sum(), flush=True)
    temporary = destination.with_suffix(".tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(destination)
    return f"{index}: {result.groupby('scale').loss.mean().round(2).tolist()}"


def summarize(folder, paths):
    base = pd.read_csv(OUTPUT / "evidence/screen_daily.csv", index_col="day")
    data = pd.concat([pd.read_csv(folder / f"path_{index:03d}.csv") for index in range(paths)])
    intact = pd.read_csv(folder / "intact.csv")
    assert len(data) == paths * 3 * 276 and not data.duplicated(["path", "day", "scale"]).any()
    assert data.groupby(["path", "day"]).all_down.nunique().eq(1).all()
    data.to_csv(folder / "daily.csv.gz", index=False)
    summaries, samples, convergence, contrasts = [], [], [], []
    draws = np.random.default_rng(SEED + 1).integers(paths, size=(4000, paths))
    for scale, group in data.groupby("scale"):
        target = base.ramp95 * scale / 100
        daily_loss = group.pivot(index="path", columns="day", values="loss")
        current = daily_loss.mean(axis=1)
        checks = intact.loc[intact.scale.eq(scale)].set_index("day")
        observed = pd.read_csv(OUTPUT / "full/reserve_level_daily.csv")
        original = observed[observed.policy.eq(f"rolling_x{scale}")].set_index("day").unserved_mwh
        np.testing.assert_allclose(original, checks.loss, rtol=0, atol=.001)
        results = dict(scale=scale, paths=paths, no_failure=checks.loss.mean(), max_change=(original - checks.loss).abs().max(),
                       mean=current.mean(), mcse=current.std() / np.sqrt(paths), low=current.quantile(.05),
                       high=current.quantile(.95), hours=group.hours.sum()/paths, multi=group.multi_hours.sum()/paths,
                       covered=100 * daily_loss.loc[:, base.error <= target].to_numpy().sum() / daily_loss.to_numpy().sum())
        per_path = pd.DataFrame(dict(scale=scale, loss=current))
        denominator = current.to_numpy()[draws].sum(axis=1) * len(base)
        numerator = {}
        for signal in ("error", "ramp", "surprise"):
            ranking = (base[signal] - target).sort_values(ascending=False, kind="stable").index[:28]
            selected = daily_loss[ranking].sum(axis=1)
            results[signal] = 100 * selected.sum() / daily_loss.to_numpy().sum()
            per_path[signal] = 100 * selected / daily_loss.sum(axis=1)
            numerator[signal] = 100 * selected.to_numpy()[draws].sum(axis=1)
        for rival in ("ramp", "surprise"):
            differences = (numerator["error"] - numerator[rival]) / denominator
            low, high = np.quantile(differences, [.025, .975])
            results[rival + "_lo"], results[rival + "_hi"] = low, high
        for count in (48, 96, 192, 384):
            if count <= paths:
                partial = current.iloc[:count]
                convergence.append(dict(scale=scale, paths=count, mean=partial.mean(),
                                        mcse=partial.sem(), relative_mcse=partial.sem()/partial.mean()))
        summaries.append(results)
        samples.append(per_path.reset_index())
    summary = pd.DataFrame(summaries)
    summary.to_csv(folder / "summary.csv", index=False)
    paths_data = pd.concat(samples)
    paths_data.to_csv(folder / "paths.csv", index=False)
    pd.DataFrame(convergence).to_csv(folder / "convergence.csv", index=False)
    loss_matrix = paths_data.pivot(index="path", columns="scale", values="loss")
    for first, second in [(140, 100), (170, 140)]:
        diff = loss_matrix[first] - loss_matrix[second]
        contrasts.append(dict(first=first, second=second, mean=diff.mean(), mcse=diff.sem(),
                              improved=(diff < 0).sum(), paths=paths))
    pd.DataFrame(contrasts).to_csv(folder / "differences.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--paths", type=int, default=384)
    args = parser.parse_args()
    dest = DIRECTORY / "smoke" if args.smoke else DIRECTORY
    dest.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args.smoke,)) as pool:
            for report in pool.map(scenario, range(-1, 2 if args.smoke else args.paths)):
                print(report, flush=True)
    if not args.smoke:
        summarize(dest, args.paths)
