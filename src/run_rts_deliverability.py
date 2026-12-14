from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from run_adaptive_conformal import adaptive_reserves
from run_rts_adequacy import RTS
from rts_highs import INF, LinearModel, RESULTS, run_context


PROFILES = {
    "WIND": ("WIND", "wind"), "PV": ("PV", "pv"), "RTPV": ("RTPV", "rtpv"),
    "HYDRO": ("Hydro", "hydro"), "CSP": ("CSP", "Natural_Inflow"),
}
THERMAL = {"CC", "CT", "STEAM", "NUCLEAR"}
TEST_START = 90


def series(directory, name, real_time):
    filename = f"{'REAL_TIME' if real_time else 'DAY_AHEAD'}_{name}.csv"
    frame = pd.read_csv(RTS / "timeseries_data_files" / directory / filename)
    divisor = 12 if real_time else 1
    assert len(frame) == 8784 * divisor
    expected_days = pd.date_range("2020-01-01", periods=366, freq="D")
    np.testing.assert_array_equal(pd.to_datetime(frame.iloc[::24 * divisor, :3]), expected_days)
    np.testing.assert_array_equal(frame["Period"], np.tile(np.arange(1, 24 * divisor + 1), 366))
    values = frame.iloc[:, 4:].astype(float)
    assert values.notna().all().all() and values.min().min() >= 0
    return values.groupby(np.arange(len(frame)) // divisor).mean()


def inputs():
    source = RTS / "SourceData"
    buses = pd.read_csv(source / "bus.csv")
    lines = pd.read_csv(source / "branch.csv")
    generators = pd.read_csv(source / "gen.csv")
    thermal = generators[generators["Unit Type"].isin(THERMAL)].reset_index(drop=True)
    profile_units = generators[generators["Unit Type"].isin(PROFILES)].reset_index(drop=True)
    bus_index = {bus: index for index, bus in enumerate(buses["Bus ID"])}
    sending = lines["From Bus"].map(bus_index).to_numpy()
    receiving = lines["To Bus"].map(bus_index).to_numpy()
    incidence = np.zeros((len(lines), len(buses)))
    incidence[np.arange(len(lines)), sending] = 1
    incidence[np.arange(len(lines)), receiving] = -1
    assert np.linalg.matrix_rank(incidence) == len(buses) - 1
    tap = lines["Tr Ratio"].replace(0, 1).to_numpy()
    susceptance = 100.0 / (lines["X"].to_numpy() * tap)
    assert np.all(susceptance > 0)
    weights = buses["MW Load"] / buses.groupby("Area")["MW Load"].transform("sum")
    load_by_bus = []
    output_by_bus = []
    for real_time in (True, False):
        load = series("Load", "regional_load" if real_time else "regional_Load", real_time)
        nodal_load = load[buses["Area"].astype(str)].to_numpy() * weights.to_numpy()
        np.testing.assert_allclose(nodal_load.sum(axis=1), load.sum(axis=1))
        profiles = pd.concat([series(*spec, real_time) for spec in PROFILES.values()], axis=1)
        capacities = profile_units["PMax MW"].to_numpy()
        hourly = profiles[profile_units["GEN UID"]].to_numpy().clip(max=capacities)
        nodal_outputs = np.zeros_like(nodal_load)
        for idx, bus in enumerate(profile_units["Bus ID"]):
            nodal_outputs[:, bus_index[bus]] += hourly[:, idx]
        np.testing.assert_allclose(nodal_outputs.sum(axis=1), hourly.sum(axis=1))
        load_by_bus.append(nodal_load)
        output_by_bus.append(nodal_outputs)
    generators_at_bus = np.zeros((len(buses), len(thermal)))
    generators_at_bus[thermal["Bus ID"].map(bus_index), np.arange(len(thermal))] = 1
    return (thermal, csr_matrix(generators_at_bus), csr_matrix(incidence), susceptance,
            lines["Cont Rating"].to_numpy(float), load_by_bus, output_by_bus)


def allowances(actual, predicted, scored_start=TEST_START):
    actual_nl = actual.sum(axis=1)
    forecast_nl = predicted.sum(axis=1)
    daily_target = np.maximum(0, np.diff(actual_nl, prepend=actual_nl[0]).reshape(366, 24).max(axis=1))
    next_hours = forecast_nl.reshape(-1, 24)
    daily_forecast = np.maximum(0, np.column_stack((next_hours[1:, 0] - actual_nl[23:-1:24],
                                                   np.diff(next_hours[1:], axis=1))).max(axis=1))
    days = np.arange(1, 366)
    times = np.datetime64("2020-01-01T00", "h") + days * np.timedelta64(24, "h")
    target = daily_target[1:]
    start = scored_start - 1
    residual = target - daily_forecast
    recent = daily_forecast.copy()
    for idx in range(32, len(recent)):
        mature = np.sort(residual[idx - 31:idx - 1])
        recent[idx] = max(0, daily_forecast[idx] + mature[min(len(mature), int(np.ceil((len(mature) + 1) * .95))) - 1])
    online, _ = adaptive_reserves(target[:start], daily_forecast[:start], target[start:],
                                  daily_forecast[start:], times[start:], gamma=.005, horizon=30,
                                  initial_reserve=recent[:start], initial_times=times[:start])
    return pd.DataFrame({"day": days[start:], "target_mw": target[start:],
                         "rolling_mw": recent[start:], "online_mw": online}).set_index("day")


class Dispatch:
    def __init__(self, env, generators_at_bus, incidence, susceptance, limits, minimum,
                 maximum, ramp, energy_cost, fixed_cost, recourse, prepare=False):
        self.model = model = LinearModel(.002)
        self.incidence, self.generators_at_bus = incidence, generators_at_bus
        self.susceptance, self.limits = susceptance, limits
        self.minimum, self.maximum, self.ramp = minimum, maximum, ramp
        self.energy_cost, self.fixed_cost = energy_cost, fixed_cost
        nbus, ngen = generators_at_bus.shape
        theta = model.variables(nbus, lower=-INF)
        theta[0].bounds(0, 0)
        self.theta = theta
        branches = len(limits)
        self.flow = model.variables(branches, lower=-limits, upper=limits)
        self.power = model.variables(ngen, upper=maximum, cost=0 if recourse else energy_cost)
        self.clean = model.variables(nbus)
        self.shed = model.variables(nbus, cost=1 if recourse else 100_000)
        self.spill = model.variables(nbus, cost=1e-8 if recourse else 0)
        flow_matrix = csr_matrix(incidence.multiply(susceptance[:, None]))
        self.flow_equations = model.rows(branches, (self.flow, 1), (theta, -flow_matrix), lower=0, upper=0)
        self.balance = model.rows(nbus, (self.power, generators_at_bus), (self.clean, 1), (self.shed, 1),
                                  (self.spill, -1), (self.flow, -incidence.T), lower=0, upper=0)
        if recourse:
            self.up = model.variables(ngen, cost=1e-7)
            self.origin = model.rows(ngen, (self.power, 1), (self.up, -1), upper=0)
            self.budget = model.rows(1, (self.up, 1), upper=0)
        else:
            self.on = model.variables(ngen, upper=1, integer=True, cost=fixed_cost)
            model.rows(ngen, (self.power, 1), (self.on, -minimum), lower=0)
            model.rows(ngen, (self.power, 1), (self.on, -maximum), upper=0)
            if prepare:
                headroom = model.variables(ngen, upper=ramp)
                gap = model.variables(())
                self.headroom_variables = headroom
                self.headroom_gap = gap
                model.rows(ngen, (self.power, 1), (headroom, 1), (self.on, -maximum), upper=0)
                self.preparation = model.rows(1, (headroom, 1), (gap, 1), lower=0)
                model.costs(gap, 1000)
        self.outages = np.zeros(branches, dtype=bool)

    def solve(self, load, clean, *, initial=None, budget=None, network=True, headroom=0.,
              unavailable=None, line_outage=None):
        self.balance.bounds(load, load)
        self.clean.bounds(0, clean)
        self.shed.bounds(0, load)
        self.spill.bounds(0, 0. if line_outage is None else self.generators_at_bus @ self.maximum)
        ceiling = self.limits if network else np.full(len(self.limits), INF)
        outages = np.zeros_like(self.outages) if line_outage is None else line_outage
        if line_outage is not None:
            ceiling = ceiling.copy()
            ceiling[line_outage] = 0.
        if np.any(outages != self.outages):
            relaxation = 1e6 * outages
            self.flow_equations.bounds(-relaxation, relaxation)
            self.outages = outages.copy()
        self.flow.bounds(-ceiling, ceiling)
        if hasattr(self, "preparation"):
            self.preparation.bounds(headroom, INF)
        if initial is not None:
            power, on = initial
            failed = np.zeros(len(power), dtype=bool) if unavailable is None else unavailable
            minimum = np.where(failed, 0., self.minimum)
            maximum = np.where(failed, 0., self.maximum)
            ramp = np.where(failed, 0., self.ramp)
            available_power = np.where(failed, 0., power)
            available_units = np.where(failed, 0., on)
            self.power.bounds(np.maximum(minimum * available_units, available_power - ramp),
                              np.minimum(maximum * available_units, available_power + ramp))
            self.origin.bounds(-INF, available_power)
            self.budget.bounds(-INF, budget)
        self.model.solve()
        result = self.power.values
        shed = self.shed.values.sum()
        self.last_spill_mwh = self.spill.values.sum()
        np.testing.assert_allclose(self.generators_at_bus @ result + self.clean.values + self.shed.values
                                   - self.spill.values - self.incidence.T @ self.flow.values, load, atol=2e-5, rtol=0)
        connected = ~outages
        np.testing.assert_allclose(self.flow.values[connected],
            (self.susceptance * (self.incidence @ self.theta.values))[connected], atol=2e-5, rtol=0)
        assert (np.abs(self.flow.values) <= ceiling + 2e-5).all()
        assert (self.clean.values <= clean + 2e-5).all()
        if initial is None:
            on = np.rint(self.on.values)
            np.testing.assert_array_less(self.minimum * on - 2e-5, result)
            np.testing.assert_array_less(result, self.maximum * on + 2e-5)
            self.last_operating_cost = float(self.energy_cost @ result + self.fixed_cost @ on)
            self.last_base_shed_mw = float(shed)
            self.last_online_unit_count = int(on.sum())
            self.last_headroom_mw = float(np.minimum(
                np.maximum(0., self.maximum - result), self.ramp) @ on)
            self.last_headroom_target_mw = float(headroom) if hasattr(self, "preparation") else 0.
            self.last_headroom_gap_mw = (float(self.headroom_gap.values)
                if hasattr(self, "headroom_gap") else 0.)
            return shed, (result, on)
        assert (np.abs(result - available_power) <= ramp + 2e-5).all()
        assert (result >= minimum * available_units - 2e-5).all()
        assert (result <= maximum * available_units + 2e-5).all()
        assert np.maximum(0, result - available_power).sum() <= budget + 2e-5
        return shed


def smoke_network(env):
    parameters = (csr_matrix([[1.], [0.]]), csr_matrix([[1., -1.]]), np.array([100.]),
                  np.array([40.]), np.array([0.]), np.array([100.]), np.array([30.]),
                  np.array([10.]), np.array([1.]))
    base = Dispatch(env, *parameters, recourse=False)
    replay = Dispatch(env, *parameters, recourse=True)
    shed, initial = base.solve(np.array([0., 20.]), np.zeros(2))
    np.testing.assert_allclose(shed, 0, atol=1e-7)
    test_load = np.array([0., 60.])
    for budget, network, expected in ((100., True, 20.), (100., False, 10.), (10., False, 30.)):
        trial = replay.solve(test_load, np.zeros(2), initial=initial, budget=budget, network=network)
        np.testing.assert_allclose(trial, expected, atol=1e-7)
    outage_shed = replay.solve(test_load, np.zeros(2), initial=initial, budget=100.,
                               unavailable=np.array([True]))
    np.testing.assert_allclose(outage_shed, 60., atol=1e-7)
    line_shed = replay.solve(test_load, np.zeros(2), initial=initial, budget=100.,
                             line_outage=np.array([True]))
    np.testing.assert_allclose(line_shed, 60., atol=1e-7)
    triangle = Dispatch(env, csr_matrix([[1.], [0.], [0.]]),
        csr_matrix([[1., -1., 0.], [0., 1., -1.], [1., 0., -1.]]),
        np.array([100., 100., 100.]), np.array([100., 100., 40.]),
        np.array([0.]), np.array([100.]), np.array([50.]), np.array([10.]), np.array([1.]),
        recourse=False)
    triangle_recourse = Dispatch(env, csr_matrix([[1.], [0.], [0.]]),
        csr_matrix([[1., -1., 0.], [0., 1., -1.], [1., 0., -1.]]),
        np.array([100., 100., 100.]), np.array([100., 100., 40.]),
        np.array([0.]), np.array([100.]), np.array([50.]), np.array([10.]), np.array([1.]),
        recourse=True)
    _, triangle_state = triangle.solve(np.array([0., 0., 20.]), np.zeros(3))
    triangle_shed = triangle_recourse.solve(np.array([0., 0., 60.]), np.zeros(3),
        initial=triangle_state, budget=100., line_outage=np.array([False, False, True]))
    np.testing.assert_allclose(triangle_shed, 0., atol=1e-7)
    base.model.close()
    replay.model.close()
    triangle.model.close()
    triangle_recourse.model.close()


def run(smoke, headroom_share):
    thermal, mapping, incidence, susceptance, limits, load, clean = inputs()
    daily = allowances(load[0] - clean[0], load[1] - clean[1])
    if smoke:
        changed = load[0] - clean[0]
        changed[(TEST_START + 1) * 24 + 10, 0] += 10_000
        adjusted = allowances(changed, load[1] - clean[1])
        fields = ["rolling_mw", "online_mw"]
        np.testing.assert_allclose(daily.loc[:TEST_START + 2, fields], adjusted.loc[:TEST_START + 2, fields])
    minimum = thermal["PMin MW"].to_numpy()
    maximum = thermal["PMax MW"].to_numpy()
    ramp = thermal["Ramp Rate MW/Min"].to_numpy() * 60
    cost = thermal["Fuel Price $/MMBTU"].to_numpy() * thermal["HR_avg_0"].to_numpy() / 1000
    cost += thermal["VOM"].to_numpy()
    assert (cost >= 0).all() and (ramp > 0).all()
    parameters = (mapping, incidence, susceptance, limits, minimum, maximum, ramp,
                  cost, np.maximum(1., .05 * cost * minimum))
    output = []
    with run_context() as env:
        smoke_network(env)
        base = Dispatch(env, *parameters, recourse=False, prepare=headroom_share > 0)
        replay = Dispatch(env, *parameters, recourse=True)
        selected = [daily.index[0], daily.index[-1]] if smoke else daily.index
        for day in selected:
            strategy = daily.loc[day]
            for hour in range(day * 24, (day + 1) * 24):
                prior_load = load[0][hour - 1]
                base_shed, initial = base.solve(prior_load, clean[0][hour - 1],
                                                headroom=headroom_share * prior_load.sum())
                current_load, current_clean = load[0][hour], clean[0][hour]
                feasible = replay.solve(current_load, current_clean, initial=initial, budget=maximum.sum())
                for policy in ("rolling", "online"):
                    requirement = strategy[f"{policy}_mw"]
                    shed = replay.solve(current_load, current_clean, initial=initial, budget=requirement)
                    pooled_shed = replay.solve(current_load, current_clean, initial=initial, budget=requirement,
                                               network=False)
                    assert shed + 2e-5 >= max(feasible, pooled_shed)
                    net = load[0][hour - 1:hour + 1] - clean[0][hour - 1:hour + 1]
                    raw_ramp = max(0., net[1].sum() - net[0].sum())
                    assert raw_ramp <= strategy.target_mw + 1e-7
                    output.append(dict(day=int(day), hour=hour, policy=policy, allowance_mw=requirement,
                                       daily_ramp_mw=strategy.target_mw, hourly_ramp_mw=raw_ramp,
                                       base_shed_mw=base_shed, shed_mwh=shed, pooled_shed_mwh=pooled_shed,
                                       unlimited_shed_mwh=feasible))
            if smoke or day % 30 == 0:
                print(f"RTS day {day} complete", flush=True)
        base.model.close()
        replay.model.close()
    frame = pd.DataFrame(output)
    summary = frame.groupby("policy").agg(allowance_mw=("allowance_mw", "mean"),
        mean_shed_mwh=("shed_mwh", "mean"), pooled_shed_mwh=("pooled_shed_mwh", "mean"),
        unlimited_shed_mwh=("unlimited_shed_mwh", "mean"), max_base_shed_mw=("base_shed_mw", "max"),
        episodes=("shed_mwh", lambda values: int((values > .01).sum())))
    print(summary.to_string(), flush=True)
    return frame, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--headroom-share", type=float, choices=[0., .1], default=0.)
    args = parser.parse_args()
    frame, summary = run(args.smoke, args.headroom_share)
    suffix = "_prepared" if args.headroom_share > 0 else ""
    if args.smoke:
        (RESULTS / f"rts_deliverability{suffix}_smoke.json").write_text(json.dumps({"status": "passed",
            "hours": int(frame.hour.nunique()), "means": summary.to_dict(orient="index")}, indent=2), encoding="utf-8")
    else:
        frame.to_csv(RESULTS / f"rts_deliverability{suffix}_hourly.csv.gz", index=False, compression="gzip")
        summary.to_csv(RESULTS / f"rts_deliverability{suffix}_summary.csv")


if __name__ == "__main__":
    main()
