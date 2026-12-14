from __future__ import annotations

import csv
import json
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from prepare_study_panel import HORIZONS, LAGS, PANEL_OUTPUT, REGIONS, RESULTS, ROOT


OUTPUT = RESULTS / "study_panel_quality_audit.json"
TARGET_FIELDS = tuple(f"target_upward_net_load_ramp_{horizon}h_mw" for horizon in HORIZONS)
LAG_FIELDS = tuple(
    [f"demand_lag_{lag}_mwh" for lag in LAGS]
    + [f"net_load_lag_{lag}_mwh" for lag in LAGS]
    + [f"renewable_share_lag_{lag}_pct" for lag in LAGS]
)
WEATHER_FIELDS = (
    "weather_temperature_c",
    "weather_dewpoint_c",
    "weather_relative_humidity_pct",
    "weather_wind_speed_m_s",
)


def number(value: str) -> float | None:
    if not value:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite numeric observation found")
    return result


def quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def validate_region(region: str, records: list[tuple]) -> dict:
    expected_count = 35064
    if len(records) != expected_count:
        raise ValueError(f"{region}: expected {expected_count} rows, found {len(records)}")
    expected_timestamp = datetime(2021, 1, 1, tzinfo=timezone.utc)
    target_values = {horizon: [] for horizon in HORIZONS}
    upward_ramps = []
    net_loads = []
    renewable_shares = []
    temperatures = []
    eligible_counts = Counter()
    corrected_solar = 0
    corrected_wind = 0
    flagged_source_rows = 0
    years = {}

    for index, record in enumerate(records):
        (
            timestamp,
            demand,
            wind_raw,
            solar_raw,
            wind_used,
            solar_used,
            source_net_load,
            net_load,
            source_flag,
            current_ramp,
            targets,
            lag_values,
            weather_hour,
            weather_values,
            eligible_energy,
            eligible_weather,
            local_timestamp,
            renewable_share,
            solar_corrected,
            wind_corrected,
        ) = record
        if timestamp != expected_timestamp + timedelta(hours=index):
            raise ValueError(f"{region}: missing, duplicate, or out-of-order timestamp at row {index + 1}")
        if local_timestamp.astimezone(timezone.utc) != timestamp:
            raise ValueError(f"{region}: local and UTC timestamps disagree at {timestamp.isoformat()}")
        if wind_used is not None and wind_used < 0 or solar_used is not None and solar_used < 0:
            raise ValueError(f"{region}: a cleaned renewable generation value is negative")
        if source_net_load is not None:
            recomputed_source_net_load = demand - wind_used - solar_used
            if abs(source_net_load - recomputed_source_net_load) > 1e-6:
                raise ValueError(f"{region}: source net load does not match its component series")
        if source_flag:
            flagged_source_rows += 1
            if net_load is not None or eligible_energy or eligible_weather:
                raise ValueError(f"{region}: flagged source record enters an analysis sample")
        elif source_net_load is not None and net_load != source_net_load:
            raise ValueError(f"{region}: unflagged net load differs from its recorded component series")
        if weather_hour is not None and weather_hour != timestamp - timedelta(hours=1):
            raise ValueError(f"{region}: weather data include an hour after the decision time")

        future_targets = []
        for horizon in HORIZONS:
            output_target = targets[horizon]
            complete = index + horizon < len(records)
            observed_values = []
            if complete:
                for future_index in range(index, index + horizon + 1):
                    value = records[future_index][7]
                    if value is None:
                        complete = False
                        break
                    observed_values.append(value)
            expected_target = (
                max(
                    max(0.0, observed_values[position] - observed_values[position - 1])
                    for position in range(1, len(observed_values))
                )
                if complete
                else None
            )
            if (expected_target is None) != (output_target is None):
                raise ValueError(f"{region}: target availability disagrees for the {horizon}-hour horizon")
            if expected_target is not None and abs(expected_target - output_target) > 1e-6:
                raise ValueError(f"{region}: target value disagrees for the {horizon}-hour horizon")
            future_targets.append(output_target)
            if output_target is not None:
                target_values[horizon].append(output_target)

        if index == 0 or records[index - 1][7] is None or net_load is None:
            expected_ramp = None
        else:
            expected_ramp = net_load - records[index - 1][7]
        if (expected_ramp is None) != (current_ramp is None):
            raise ValueError(f"{region}: current net-load ramp availability disagrees")
        if expected_ramp is not None and abs(expected_ramp - current_ramp) > 1e-6:
            raise ValueError(f"{region}: current net-load ramp value disagrees")

        for lag_index, lag in enumerate(LAGS):
            past_index = index - lag
            prior_record = records[past_index] if past_index >= 0 else None
            valid_prior = prior_record if prior_record and not prior_record[8] else None
            lag_demand = lag_values[lag_index]
            lag_net = lag_values[len(LAGS) + lag_index]
            lag_share = lag_values[2 * len(LAGS) + lag_index]
            expected_demand = valid_prior[1] if valid_prior else None
            expected_net = valid_prior[7] if valid_prior else None
            expected_share = valid_prior[17] if valid_prior else None
            for observed, expected in ((lag_demand, expected_demand), (lag_net, expected_net), (lag_share, expected_share)):
                if (observed is None) != (expected is None):
                    raise ValueError(f"{region}: lag availability disagrees for lag {lag}")
                if observed is not None and abs(observed - expected) > 1e-6:
                    raise ValueError(f"{region}: lag value disagrees for lag {lag}")

        expected_energy_eligibility = all(value is not None for value in future_targets + list(lag_values)) and current_ramp is not None
        expected_weather_eligibility = expected_energy_eligibility and all(value is not None for value in weather_values)
        if eligible_energy != expected_energy_eligibility:
            raise ValueError(f"{region}: energy-analysis eligibility flag disagrees")
        if eligible_weather != expected_weather_eligibility:
            raise ValueError(f"{region}: weather-analysis eligibility flag disagrees")

        eligible_counts["energy"] += int(eligible_energy)
        eligible_counts["weather"] += int(eligible_weather)
        corrected_solar += int(solar_corrected)
        corrected_wind += int(wind_corrected)
        if net_load is not None:
            net_loads.append(net_load)
        if current_ramp is not None:
            upward_ramps.append(max(current_ramp, 0.0))
        if renewable_share is not None:
            renewable_shares.append(renewable_share)
        if weather_values[0] is not None:
            temperatures.append(weather_values[0])
        year = timestamp.year
        years.setdefault(year, {"rows": 0, "energy_eligible_rows": 0, "weather_eligible_rows": 0})
        years[year]["rows"] += 1
        years[year]["energy_eligible_rows"] += int(eligible_energy)
        years[year]["weather_eligible_rows"] += int(eligible_weather)

    return {
        "rows": len(records),
        "energy_eligible_rows": eligible_counts["energy"],
        "weather_eligible_rows": eligible_counts["weather"],
        "energy_eligibility_fraction": eligible_counts["energy"] / len(records),
        "weather_eligibility_fraction": eligible_counts["weather"] / len(records),
        "flagged_source_rows_excluded": flagged_source_rows,
        "negative_solar_hours_clipped_to_zero": corrected_solar,
        "negative_wind_hours_clipped_to_zero": corrected_wind,
        "net_load_mwh": {"p50": quantile(net_loads, 0.5), "minimum": min(net_loads), "maximum": max(net_loads)},
        "positive_net_load_ramp_mw": {
            "p50": quantile(upward_ramps, 0.5),
            "p95": quantile(upward_ramps, 0.95),
            "p99": quantile(upward_ramps, 0.99),
            "maximum": max(upward_ramps),
        },
        "renewable_share_pct": {
            "p50": quantile(renewable_shares, 0.5),
            "p95": quantile(renewable_shares, 0.95),
            "maximum": max(renewable_shares),
        },
        "station_temperature_c": {
            "minimum": min(temperatures),
            "median": quantile(temperatures, 0.5),
            "maximum": max(temperatures),
        },
        "target_distribution_mw": {
            f"{horizon}h": {
                "valid_rows": len(target_values[horizon]),
                "p50": quantile(target_values[horizon], 0.5),
                "p95": quantile(target_values[horizon], 0.95),
                "p99": quantile(target_values[horizon], 0.99),
                "maximum": max(target_values[horizon]),
            }
            for horizon in HORIZONS
        },
        "calendar_years": years,
    }


def read_region_rows(path: Path) -> dict[str, list[tuple]]:
    by_region = {region: [] for region in REGIONS}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "timestamp_utc",
            "timestamp_local",
            "region",
            "demand_mwh",
            "wind_generation_mwh_raw",
            "solar_generation_mwh_raw",
            "source_net_load_mwh",
            "wind_generation_mwh_used",
            "solar_generation_mwh_used",
            "net_load_mwh",
            "net_load_ramp_mw",
            "eia_qc_flags",
            *TARGET_FIELDS,
            *LAG_FIELDS,
            *WEATHER_FIELDS,
            "weather_hour_utc",
            "renewable_share_pct",
            "solar_nonnegative_correction",
            "wind_nonnegative_correction",
            "analysis_eligible_energy",
            "analysis_eligible_weather",
        }
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Study panel is missing fields: {missing}")
        for row in reader:
            region = row["region"]
            if region not in by_region:
                raise ValueError(f"Unexpected region code: {region}")
            timestamp = datetime.fromisoformat(row["timestamp_utc"].replace("Z", "+00:00")).astimezone(timezone.utc)
            local_timestamp = datetime.fromisoformat(row["timestamp_local"])
            weather_hour = (
                datetime.fromisoformat(row["weather_hour_utc"].replace("Z", "+00:00")).astimezone(timezone.utc)
                if row["weather_hour_utc"]
                else None
            )
            targets = {horizon: number(row[f"target_upward_net_load_ramp_{horizon}h_mw"]) for horizon in HORIZONS}
            lags = tuple(number(row[field]) for field in LAG_FIELDS)
            weather = tuple(number(row[field]) for field in WEATHER_FIELDS)
            zone, _ = REGIONS[region]
            if local_timestamp.utcoffset() != timestamp.astimezone(ZoneInfo(zone)).utcoffset():
                raise ValueError(f"{region}: daylight-saving offset disagrees at {timestamp.isoformat()}")
            by_region[region].append(
                (
                    timestamp,
                    number(row["demand_mwh"]),
                    number(row["wind_generation_mwh_raw"]),
                    number(row["solar_generation_mwh_raw"]),
                    number(row["wind_generation_mwh_used"]),
                    number(row["solar_generation_mwh_used"]),
                    number(row["source_net_load_mwh"]),
                    number(row["net_load_mwh"]),
                    bool(row["eia_qc_flags"]),
                    number(row["net_load_ramp_mw"]),
                    targets,
                    lags,
                    weather_hour,
                    weather,
                    row["analysis_eligible_energy"] == "1",
                    row["analysis_eligible_weather"] == "1",
                    local_timestamp,
                    number(row["renewable_share_pct"]),
                    row["solar_nonnegative_correction"] == "1",
                    row["wind_nonnegative_correction"] == "1",
                )
            )
    return by_region


def main() -> None:
    if not PANEL_OUTPUT.exists():
        raise FileNotFoundError(f"Run src/prepare_study_panel.py first: {PANEL_OUTPUT}")
    regions = read_region_rows(PANEL_OUTPUT)
    summaries = {region: validate_region(region, rows) for region, rows in regions.items()}
    total_rows = sum(report["rows"] for report in summaries.values())
    if total_rows != 175320:
        raise ValueError(f"Expected 175,320 rows, found {total_rows}")
    summary = {
        "status": "passed",
        "output": str(PANEL_OUTPUT.relative_to(ROOT)),
        "row_count": total_rows,
        "independent_target_and_lag_recomputation": "passed",
        "feature_and_target_time_order": "passed",
        "regions": summaries,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"quality audit: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
