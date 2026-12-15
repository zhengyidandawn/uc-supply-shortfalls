"""Audit the one-day interventions and keep the original date strata fixed."""
from __future__ import annotations

import numpy as np
import pandas as pd

GAP = .01


def read_case(path, target):
    previous = pd.read_csv(path, float_precision="round_trip")
    frame = previous
    first = previous.iloc[0]
    if "initial_gap" in previous:
        np.testing.assert_allclose(previous.schedule_objective,
                                   np.minimum(previous.initial_objective, previous.second_objective))
    else:
        assert first.schedule_relative_gap <= .03
    retry = first.schedule_relative_gap > GAP
    saved = path.parent / "certified" / path.name
    assert saved.exists() == retry, f"Re-solve the pending case or check the archive: {path.name}"
    if retry:
        frame = pd.read_csv(saved, float_precision="round_trip")
        for key in ("day", "hour", "policy", "target_mw", "forecast_net_load_mw",
                    "realized_net_load_mw", "error", "ramp"):
            np.testing.assert_array_equal(previous[key], frame[key])
        assert frame.previous_objective.eq(first.schedule_objective).all()
        assert frame.previous_gap.eq(first.schedule_relative_gap).all()
        assert frame.schedule_objective.max() <= first.schedule_objective + 1e-4
        assert frame.schedule_dual_bound.min() >= first.schedule_dual_bound - 1e-4
        base = float(frame.entering_bound.iloc[0])
        assert base >= first.schedule_dual_bound - 1e-4
        np.testing.assert_allclose(frame.schedule_dual_bound,
                                   np.maximum(base, frame.new_bound), atol=1e-5, rtol=0)
        np.testing.assert_allclose(frame.schedule_objective,
                                   np.minimum(first.schedule_objective,frame.new_objective), atol=1e-5, rtol=0)
        assert frame.replaced.iloc[0] == saved.with_suffix(".npz").exists()
        if not frame.replaced.iloc[0]:
            for key in ["cost_dollars", "unserved_mwh", "forecast_upward_headroom_mw"]:
                np.testing.assert_array_equal(frame[key], previous[key])
    assert np.isclose(first.target_mw, target, rtol=0, atol=1e-7)
    for table in [previous, frame]:
        reported = table.schedule_relative_gap
        assert table.schedule_dual_bound.nunique() == 1
        np.testing.assert_allclose(reported, 1 - table.schedule_dual_bound/table.schedule_objective,
                                   rtol=0, atol=1e-7)
    assert frame.schedule_relative_gap.between(-1e-7, GAP+1e-9).all()
    record = dict(day=first.day, policy=first.policy, target=target, rerun=retry,
                  replaced=bool(frame.replaced.iloc[0]) if retry else False,
                  method=frame.method.iloc[0] if retry else "original",
                  limit_seconds=frame.limit_seconds.iloc[0] if retry else 0.)
    for stem, table in (("before",previous),("after",frame)):
        record.update({stem+"_gap":table.schedule_relative_gap.iloc[0],
                       stem+"_bound":table.schedule_dual_bound.iloc[0],
                       stem+"_objective":table.schedule_objective.iloc[0],
                       stem+"_cost":table.cost_dollars.sum(), stem+"_ens":table.unserved_mwh.sum(),
                       stem+"_scheduled":table.forecast_upward_headroom_mw.mean()})
    return frame, record, first


def report_strata(records, output, blocks):
    data = pd.DataFrame(records).sort_values(["day","policy"])
    assert len(data) == 828 and not data.duplicated(["day","policy"]).any()
    data.to_csv(output / "common_accuracy.csv", index=False)
    flags = data.groupby("day").rerun.any()
    a = data[data.policy.eq("wind90")].set_index("day")
    b = data[data.policy.eq("history90")].set_index("day")
    assert a.index.equals(b.index) and a.index.equals(flags.index)
    diff = a.select_dtypes(include="number") - b.select_dtypes(include="number")
    for metric in ("cost","ens","scheduled"):
        diff[metric+"_revision"] = diff["after_"+metric] - diff["before_"+metric]
    rows = []
    # Resample whole dates first, retaining the pre-refinement membership of
    # each day. Filtering a sampled calendar preserves the length of gaps.
    for name, mask in (("original_pass", ~flags), ("original_miss", flags), ("all",flags|~flags)):
        if not mask.any():
            continue
        for width in (7,30):
            indices = blocks(len(flags), width)
            retained = mask.to_numpy()[indices]
            count = retained.sum(axis=1)
            valid = count>0
            for key in ("target","before_cost","after_cost","cost_revision","before_ens","after_ens",
                        "ens_revision","before_scheduled","after_scheduled","scheduled_revision"):
                samples = (diff[key].to_numpy()[indices]*retained).sum(axis=1)[valid]/count[valid]
                low, high = np.quantile(samples,[.025,.975])
                rows.append(dict(stratum=name, days=int(mask.sum()), block=width, metric=key,
                                 estimate=diff.loc[mask,key].mean(), low=low, high=high, valid=valid.sum()))
    estimates = pd.DataFrame(rows)
    estimates.to_csv(output/"common_strata.csv", index=False)
    # Separate the sign of the request change from the occurrence of ENS.
    # All partitions use the same paired days, including days with zero loss.
    channels = []
    for basis, masks in (
            ("request", {"higher": diff.target > 0, "lower": diff.target < 0, "same":diff.target == 0}),
            ("shortfall", {"both":(a.after_ens>.01)&(b.after_ens>.01),
                           "wind_only":(a.after_ens>.01)&(b.after_ens<=.01),
                           "history_only":(a.after_ens<=.01)&(b.after_ens>.01),
                           "neither":(a.after_ens<=.01)&(b.after_ens<=.01)})):
        assert np.all(np.stack(list(masks.values())).sum(axis=0)==1)
        for category, mask in masks.items():
            if mask.any():
                channels.append(dict(basis=basis, category=category, days=mask.sum(),
                                     target_mw=diff.loc[mask,"target"].mean(),
                                     scheduled_mw=diff.loc[mask,"after_scheduled"].mean(),
                                     cost_day=diff.loc[mask,"after_cost"].mean(),
                                     ens_day=diff.loc[mask,"after_ens"].mean(),
                                     wind_total=a.loc[mask,"after_ens"].sum(),
                                     history_total=b.loc[mask,"after_ens"].sum()))
    pd.DataFrame(channels).to_csv(output/"common_channels.csv",index=False)
    print(data.groupby("policy").agg(reoptimized=("rerun","sum"), changes=("replaced","sum"),
                                      initial_max=("before_gap","max"), final_max=("after_gap","max")))
    print(estimates[estimates.block.eq(30)].round(4).to_string(index=False))
