"""Residual-load forecasts and observations: Bundesnetzagentur | SMARD.de (CC BY 4.0)."""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.stats import rankdata
from urllib3.util import Retry


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "external_residual"
RAW = ROOT / "data" / "raw" / "smard"
BASE = "https://www.smard.de/app/chart_data"
SERIES = {4359: "actual", 4362: "forecast", 123: "onshore", 3791: "offshore"}
REGIONS = ("DE", "AT")
START = pd.Timestamp("2020-12-30", tz="UTC")
END = pd.Timestamp("2026-01-02", tz="UTC")
LOCAL = threading.local()


def get_json(url):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retry))
    response = LOCAL.session.get(url, timeout=45)
    response.raise_for_status()
    return response.json()


def week(task):
    region, source, stamp = task
    name = f"{source}_{region}_hour_{stamp}.json"
    url = f"{BASE}/{source}/{region}/{name}"
    path = RAW / name
    if not path.exists():
        data = get_json(url)
        assert data["series"][0][0] == stamp
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf8")
    content = path.read_bytes()
    rows = json.loads(content)["series"]
    assert len(rows) in (167, 168, 169) and rows[0][0] == stamp
    return rows, dict(url=url, sha256=hashlib.sha256(content).hexdigest(), hours=len(rows))


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = []
    records = []
    with ThreadPoolExecutor(4) as pool:
        for region in REGIONS:
            frame = pd.DataFrame(index=pd.date_range(START, END, freq="h", inclusive="left"))
            for source, column in SERIES.items():
                if region == "AT" and source == 3791:
                    frame[column] = 0.
                    continue
                stamps = get_json(f"{BASE}/{source}/{region}/index_hour.json")["timestamps"]
                tasks = [(region, source, stamp) for stamp in stamps
                         if START - pd.Timedelta(days=8) < pd.Timestamp(stamp, unit="ms", tz="UTC") < END]
                rows = []
                for data, meta in pool.map(week, tasks):
                    rows.extend(data)
                    manifest.append(meta)
                table = pd.DataFrame(rows, columns=["time", column])
                table.index = pd.to_datetime(table.time, unit="ms", utc=True)
                assert table.index.is_unique and frame.index.isin(table.index).all()
                frame[column] = table[column]
                print(region, source, len(tasks), frame[column].count(), flush=True)
            records.append(frame.assign(region=region).rename_axis("utc").reset_index())
    pd.DataFrame(manifest).to_csv(OUT / "weekly_sources.csv", index=False)
    pd.concat(records).to_csv(OUT / "hourly.csv.gz", index=False)


def statistics(ramp, error):
    rank_ramp, rank_error = rankdata(ramp, axis=-1), rankdata(error, axis=-1)
    rank_ramp -= rank_ramp.mean(axis=-1, keepdims=True)
    rank_error -= rank_error.mean(axis=-1, keepdims=True)
    denominator = np.sqrt((rank_ramp ** 2).sum(axis=-1) * (rank_error ** 2).sum(axis=-1))
    correlation = (rank_ramp * rank_error).sum(axis=-1) / denominator
    high_ramp = ramp >= np.quantile(ramp, .9, axis=-1, keepdims=True)
    high_error = error >= np.quantile(error, .9, axis=-1, keepdims=True)
    overlap = 100 * (high_ramp & high_error).sum(axis=-1) / high_error.sum(axis=-1)
    return np.column_stack([correlation, overlap])


def summarize(data, region, convention, period):
    ramp = data.ramp.to_numpy()
    error = data.error.to_numpy()
    point = statistics(ramp, error)[0]
    rng = np.random.default_rng(20261214)
    count = len(data)
    indices = rng.integers(count, size=(2000, int(np.ceil(count / 30)), 1))
    indices = (indices + np.arange(30)).reshape(2000, -1)[:, :count] % count
    draws = np.concatenate([statistics(ramp[sample], error[sample]) for sample in np.array_split(indices, 20)])
    low, high = np.quantile(draws, [.025, .975], axis=0)
    return dict(region=region, convention=convention, period=period, days=count, rho=point[0],
                rho_low=low[0], rho_high=high[0], overlap=point[1], overlap_low=low[1], overlap_high=high[1],
                underforecast_days=int((error > 0).sum()), mean_error=error.mean(), mean_ramp=ramp.mean())


def analyze():
    table = pd.read_csv(OUT / "hourly.csv.gz", parse_dates=["utc"])
    metrics, records, surprises = [], [], []
    for region, data in table.groupby("region"):
        data = data.sort_values("utc").set_index("utc")
        assert data.index.to_series().diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
        data["ramp"] = data.actual.diff().clip(lower=0)
        data["error"] = (data.actual - data.forecast).clip(lower=0)
        data["signed"] = data.actual - data.forecast
        for convention, zone in [("CET", "Etc/GMT-1"), ("civil", "Europe/Berlin"), ("UTC", "UTC")]:
            groups = data.groupby(data.index.tz_convert(zone).tz_localize(None).normalize())
            daily = groups[["ramp", "error"]].max()
            complete = groups[["ramp", "error"]].count().eq(groups.size(), axis=0).all(axis=1)
            daily = daily.loc[complete].loc["2021":"2025"]
            daily.index.name = "date"
            changes = groups.signed.diff().where(groups.cumcount().gt(0), data.signed).clip(lower=0)
            daily["surprise"] = changes.groupby(data.index.tz_convert(zone).tz_localize(None).normalize()).max()
            assert daily.surprise.notna().all()
            alternate = daily[["surprise", "error"]].rename(columns={"surprise": "ramp"})
            surprises.append(summarize(alternate, region, convention, "all"))
            records.append(daily.assign(region=region, convention=convention).reset_index())
            metrics.append(summarize(daily, region, convention, "all"))
            for year, subset in daily.groupby(daily.index.year):
                metrics.append(summarize(subset, region, convention, year))
    pd.concat(records).to_csv(OUT / "daily.csv", index=False)
    pd.DataFrame(surprises).rename(columns={"mean_ramp": "mean_surprise"}).to_csv(OUT / "surprise.csv", index=False)
    result = pd.DataFrame(metrics)
    result.to_csv(OUT / "summary.csv", index=False)
    print(result.round(3).to_string(index=False))


def external_rules():
    from underforecast_rule import quantile_line
    from analyze_reliability_evidence import delta
    table = pd.read_csv(OUT / "hourly.csv.gz", parse_dates=["utc"])
    reports, records = [], []
    for region, frame in table.groupby("region"):
        frame = frame.sort_values("utc").set_index("utc")
        frame["wind"] = frame.onshore + frame.offshore
        frame["error"] = (frame.actual - frame.forecast).clip(lower=0)
        groups = frame.groupby(frame.index.tz_convert("Europe/Berlin").tz_localize(None).normalize())
        data = groups.agg(wind=("wind", "mean"), error=("error", "max"))
        valid = groups[["wind", "error"]].count().eq(groups.size(), axis=0).all(axis=1)
        data = data.loc[valid].loc["2021":"2025"]
        rows = []
        for date, current in data.loc["2022":"2025"].iterrows():
            history = data.loc[:date - pd.Timedelta(days=2)].tail(60)
            assert len(history) == 60 and history.index.max() < date - pd.Timedelta(days=1)
            feature = history.wind.to_numpy()
            sample = history.error.to_numpy()
            scale = feature.std()
            intercept, slope = quantile_line(feature / scale, sample, .9)
            wind = max(0., intercept + slope * current.wind / scale)
            base = np.sort(sample)[53]
            row = dict(region=region, day=date, last_label=history.index[-1], wind=current.wind, error=current.error)
            for name, value in [("history90", base), ("wind90", wind)]:
                gap = current.error - value
                row[name] = value
                row[f"{name}_loss"] = max(.9 * gap, -.1 * gap)
                row[f"{name}_covered"] = float(gap <= 0) * 100
                row[f"{name}_excess"] = max(gap, 0)
            rows.append(row)
        panel = pd.DataFrame(rows)
        records.append(panel)
        for period, subset in [("all", panel), *panel.groupby(panel.day.dt.year)]:
            for suffix in ("", "_loss", "_covered", "_excess"):
                wind, base = [subset[name + suffix] for name in ("wind90", "history90")]
                reports.append(dict(region=region, period=period, metric=suffix or "target", days=len(subset),
                                    wind=wind.mean(), history=base.mean(), **delta(wind - base)))
    pd.concat(records).to_csv(OUT / "forecast_days.csv", index=False)
    summary = pd.DataFrame(reports)
    summary.to_csv(OUT / "forecast_scores.csv", index=False)
    print(summary.loc[summary.period.eq("all")].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.download:
        download()
    analyze()
    external_rules()
