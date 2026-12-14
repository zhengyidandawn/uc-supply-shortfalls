from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
EIA_INPUT = PROCESSED / "eia_hourly_panel.csv"
WEATHER_INPUT = PROCESSED / "noaa_weather_hourly.csv"
PANEL_OUTPUT = PROCESSED / "eia_noaa_reliability_panel.csv"
SMOKE_OUTPUT = RESULTS / "study_panel_smoke.json"
SUMMARY_OUTPUT = RESULTS / "study_panel_summary.json"
REGIONS = {
    "ERCO": ("America/Chicago", "72243012960"),
    "CISO": ("America/Los_Angeles", "72483993225"),
    "ISNE": ("America/New_York", "72509014739"),
    "MISO": ("America/Chicago", "72530094846"),
    "SWPP": ("America/Chicago", "72353013967"),
}
START = datetime(2021, 1, 1, tzinfo=timezone.utc)
END = datetime(2025, 1, 1, tzinfo=timezone.utc)
HORIZONS = (1, 4, 12, 24)
LAGS = (1, 3, 6, 24)
ENERGY_FIELDS = (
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
    "renewable_share_pct",
    "net_load_ramp_mw",
    "positive_net_load_ramp_mw",
    "solar_nonnegative_correction",
    "wind_nonnegative_correction",
    "eia_qc_flags",
)
WEATHER_FIELDS = (
    "weather_hour_utc",
    "weather_temperature_c",
    "weather_dewpoint_c",
    "weather_relative_humidity_pct",
    "weather_wind_speed_m_s",
)
MODEL_FIELDS = (
    *(f"demand_lag_{lag}_mwh" for lag in LAGS),
    *(f"net_load_lag_{lag}_mwh" for lag in LAGS),
    *(f"renewable_share_lag_{lag}_pct" for lag in LAGS),
    "local_hour",
    "local_day_of_week",
    "month",
    "utc_offset_minutes",
    "target_upward_net_load_ramp_1h_mw",
    "target_upward_net_load_ramp_4h_mw",
    "target_upward_net_load_ramp_12h_mw",
    "target_upward_net_load_ramp_24h_mw",
    "analysis_eligible_energy",
    "analysis_eligible_weather",
)
OUTPUT_FIELDS = (*ENERGY_FIELDS, *WEATHER_FIELDS, *MODEL_FIELDS)


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp lacks a UTC offset: {value}")
    return parsed.astimezone(timezone.utc)


def number(value: str) -> float | None:
    if value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def format_number(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def load_region_eia(region: str) -> list[dict]:
    rows = []
    with EIA_INPUT.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["region"] != region:
                continue
            timestamp = parse_timestamp(row["timestamp_utc"])
            if START <= timestamp < END:
                rows.append(
                    {
                        "timestamp": timestamp,
                        "demand": number(row["demand_value"]),
                        "wind_raw": number(row["wind_generation_value"]),
                        "solar_raw": number(row["solar_generation_value"]),
                        "wind": max(0.0, number(row["wind_generation_value"]))
                        if number(row["wind_generation_value"]) is not None
                        else None,
                        "solar": max(0.0, number(row["solar_generation_value"]))
                        if number(row["solar_generation_value"]) is not None
                        else None,
                        "qc_flags": row["qc_flags"],
                    }
                )
    rows.sort(key=lambda item: item["timestamp"])
    if len(rows) != 35064 or len({row["timestamp"] for row in rows}) != len(rows):
        raise ValueError(f"{region}: expected 35,064 unique 2021-2024 EIA hours, found {len(rows)}")
    return rows


def load_region_weather(region: str, station: str) -> dict[datetime, dict[str, float | None]]:
    weather = {}
    with WEATHER_INPUT.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["region"] != region or row["station_id"] != station:
                continue
            bucket_start = parse_timestamp(row["timestamp_utc"])
            observation_time = bucket_start + timedelta(hours=1)
            if START <= observation_time < END:
                if observation_time in weather:
                    raise ValueError(f"{region}: duplicate NOAA hour ending {observation_time.isoformat()}")
                weather[observation_time] = {
                    "temperature": number(row["temp_c"]),
                    "dewpoint": number(row["dewpoint_c"]),
                    "humidity": number(row["relative_humidity_pct"]),
                    "wind": number(row["wind_speed_m_s"]),
                }
    return weather


def build_region(region: str) -> tuple[list[dict[str, str]], dict]:
    zone_name, station = REGIONS[region]
    zone = ZoneInfo(zone_name)
    energy = load_region_eia(region)
    weather = load_region_weather(region, station)
    source_net_load = [
        row["demand"] - row["wind"] - row["solar"]
        if row["demand"] is not None and row["wind"] is not None and row["solar"] is not None
        else None
        for row in energy
    ]
    net_load = [
        value if value is not None and not row["qc_flags"] else None
        for value, row in zip(source_net_load, energy, strict=True)
    ]
    output = []
    eligible_energy = 0
    eligible_weather = 0
    missing_weather_hours = 0
    missing_energy_hours = 0
    corrected_solar_hours = 0
    corrected_wind_hours = 0
    source_extreme_flags = 0

    for index, source_row in enumerate(energy):
        timestamp = source_row["timestamp"]
        local_time = timestamp.astimezone(zone)
        weather_record = weather.get(timestamp)
        previous_net_load = net_load[index - 1] if index >= 1 else None
        ramp = net_load[index] - previous_net_load if net_load[index] is not None and previous_net_load is not None else None
        future_targets = {}
        for horizon in HORIZONS:
            target_values = []
            if index + horizon >= len(net_load):
                future_targets[horizon] = None
                continue
            complete = True
            for future_index in range(index + 1, index + horizon + 1):
                before = net_load[future_index - 1]
                after = net_load[future_index]
                if before is None or after is None:
                    complete = False
                    break
                target_values.append(max(0.0, after - before))
            future_targets[horizon] = max(target_values) if complete and target_values else None

        lags = {}
        for lag in LAGS:
            past_index = index - lag
            prior_is_eligible = past_index >= 0 and not energy[past_index]["qc_flags"]
            lags[f"demand_lag_{lag}_mwh"] = energy[past_index]["demand"] if prior_is_eligible else None
            lags[f"net_load_lag_{lag}_mwh"] = net_load[past_index] if past_index >= 0 else None
            prior_demand = energy[past_index]["demand"] if prior_is_eligible else None
            prior_generation = (
                energy[past_index]["wind"] + energy[past_index]["solar"]
                if prior_is_eligible
                and energy[past_index]["wind"] is not None
                and energy[past_index]["solar"] is not None
                else None
            )
            lags[f"renewable_share_lag_{lag}_pct"] = (
                100.0 * prior_generation / prior_demand
                if prior_demand is not None and prior_demand > 0 and prior_generation is not None
                else None
            )

        raw_generation = (source_row["wind_raw"], source_row["solar_raw"])
        used_generation = (source_row["wind"], source_row["solar"])
        corrected_wind = raw_generation[0] is not None and raw_generation[0] < 0
        corrected_solar = raw_generation[1] is not None and raw_generation[1] < 0
        corrected_wind_hours += int(corrected_wind)
        corrected_solar_hours += int(corrected_solar)
        source_extreme_flags += int(bool(source_row["qc_flags"]))
        missing_weather_hours += int(weather_record is None or any(weather_record[key] is None for key in weather_record))
        missing_energy_hours += int(net_load[index] is None)

        renewable_share = None
        if (
            not source_row["qc_flags"]
            and source_row["demand"] is not None
            and source_row["demand"] > 0
            and all(value is not None for value in used_generation)
        ):
            renewable_share = 100.0 * sum(used_generation) / source_row["demand"]

        energy_eligible = (
            future_targets[1] is not None
            and future_targets[4] is not None
            and future_targets[12] is not None
            and future_targets[24] is not None
            and all(value is not None for value in lags.values())
            and ramp is not None
        )
        weather_eligible = energy_eligible and weather_record is not None and all(
            value is not None for value in weather_record.values()
        )
        eligible_energy += int(energy_eligible)
        eligible_weather += int(weather_eligible)
        weather_columns = {
            "weather_hour_utc": (timestamp - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if weather_record is not None
            else "",
            "weather_temperature_c": format_number(weather_record["temperature"] if weather_record else None),
            "weather_dewpoint_c": format_number(weather_record["dewpoint"] if weather_record else None),
            "weather_relative_humidity_pct": format_number(weather_record["humidity"] if weather_record else None),
            "weather_wind_speed_m_s": format_number(weather_record["wind"] if weather_record else None),
        }
        row = {
            "timestamp_utc": timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "timestamp_local": local_time.isoformat(timespec="minutes"),
            "region": region,
            "demand_mwh": format_number(source_row["demand"]),
            "wind_generation_mwh_raw": format_number(source_row["wind_raw"]),
            "solar_generation_mwh_raw": format_number(source_row["solar_raw"]),
            "source_net_load_mwh": format_number(source_net_load[index]),
            "wind_generation_mwh_used": format_number(source_row["wind"]),
            "solar_generation_mwh_used": format_number(source_row["solar"]),
            "net_load_mwh": format_number(net_load[index]),
            "renewable_share_pct": format_number(renewable_share),
            "net_load_ramp_mw": format_number(ramp),
            "positive_net_load_ramp_mw": format_number(max(ramp, 0.0) if ramp is not None else None),
            "solar_nonnegative_correction": str(int(corrected_solar)),
            "wind_nonnegative_correction": str(int(corrected_wind)),
            "eia_qc_flags": source_row["qc_flags"],
            **weather_columns,
            **{key: format_number(value) for key, value in lags.items()},
            "local_hour": str(local_time.hour),
            "local_day_of_week": str(local_time.weekday()),
            "month": str(local_time.month),
            "utc_offset_minutes": str(int(local_time.utcoffset().total_seconds() // 60)),
            **{
                f"target_upward_net_load_ramp_{horizon}h_mw": format_number(future_targets[horizon])
                for horizon in HORIZONS
            },
            "analysis_eligible_energy": str(int(energy_eligible)),
            "analysis_eligible_weather": str(int(weather_eligible)),
        }
        output.append(row)

    report = {
        "region": region,
        "station_id": station,
        "timezone": zone_name,
        "rows": len(output),
        "period_start_utc": output[0]["timestamp_utc"],
        "period_end_utc_exclusive": (energy[-1]["timestamp"] + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eligible_energy_rows": eligible_energy,
        "eligible_weather_rows": eligible_weather,
        "energy_row_fraction": eligible_energy / len(output),
        "weather_row_fraction": eligible_weather / len(output),
        "rows_missing_complete_prior_hour_weather": missing_weather_hours,
        "rows_missing_current_net_load": missing_energy_hours,
        "rows_with_negative_solar_clipped_to_zero": corrected_solar_hours,
        "rows_with_negative_wind_clipped_to_zero": corrected_wind_hours,
        "rows_with_source_extreme_magnitude_flag": source_extreme_flags,
    }
    return output, report


def validate_built_region(region: str, rows: list[dict[str, str]]) -> None:
    expected_per_region = 35064
    if len(rows) != expected_per_region:
        raise ValueError(f"{region}: expected {expected_per_region} timestamps, received {len(rows)}")
    expected_timestamps = (START + timedelta(hours=index) for index in range(expected_per_region))
    observed_timestamps = (parse_timestamp(row["timestamp_utc"]) for row in rows)
    if any(actual != expected for actual, expected in zip(observed_timestamps, expected_timestamps, strict=True)):
        raise ValueError(f"{region}: UTC timestamps are missing, duplicated, or out of order")
    if any(row["region"] != region for row in rows):
        raise ValueError(f"{region}: regional panel contains a row assigned to a different region")
    sample = [
        row
        for row in rows
        if row["timestamp_utc"].startswith("2023-07-15") and row["analysis_eligible_energy"] == "1"
    ]
    if not sample:
        raise ValueError("No smoke-test rows have complete future targets and lagged energy features")
    for row in rows:
        if row["analysis_eligible_energy"] != "1":
            continue
        for horizon in HORIZONS:
            value = float(row[f"target_upward_net_load_ramp_{horizon}h_mw"])
            if value < 0 or not math.isfinite(value):
                raise ValueError(f"Invalid nonnegative ramp target for {row['region']} at {row['timestamp_utc']}")
        if float(row["positive_net_load_ramp_mw"]) < 0:
            raise ValueError(f"Invalid current ramp at {row['region']} {row['timestamp_utc']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the reproducible hourly multi-region energy study panel.")
    parser.add_argument("--smoke", action="store_true", help="Validate a small panel sample without writing the full data panel")
    args = parser.parse_args()
    if not EIA_INPUT.exists() or not WEATHER_INPUT.exists():
        raise FileNotFoundError("Run the EIA and NOAA processing scripts before building the study panel.")

    all_rows = 0
    energy_rows = 0
    weather_rows = 0
    regions = []
    RESULTS.mkdir(parents=True, exist_ok=True)
    temporary = PANEL_OUTPUT.with_name(PANEL_OUTPUT.name + ".part")
    smoke_sample = []
    output_stream = None
    if not args.smoke:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        output_stream = temporary.open("w", encoding="utf-8", newline="")
        writer = csv.DictWriter(output_stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()

    try:
        for region in REGIONS:
            rows, report = build_region(region)
            validate_built_region(region, rows)
            all_rows += len(rows)
            energy_rows += report["eligible_energy_rows"]
            weather_rows += report["eligible_weather_rows"]
            if args.smoke:
                smoke_sample.extend(
                    row for row in rows if row["timestamp_utc"].startswith("2023-07-15")
                )
            else:
                writer.writerows(rows)
            regions.append(report)
            print(f"{region}: {len(rows)} timestamps; {report['eligible_energy_rows']} energy-eligible", flush=True)
            del rows
    finally:
        if output_stream is not None:
            output_stream.close()

    if all_rows != 175320:
        raise ValueError(f"Expected 175,320 region-hours, received {all_rows}")
    summary = {
        "status": "smoke_passed" if args.smoke else "passed",
        "analysis_period_utc": {"start_inclusive": START.isoformat(), "end_exclusive": END.isoformat()},
        "region_count": len(REGIONS),
        "row_count": all_rows,
        "eligible_energy_rows": energy_rows,
        "eligible_weather_rows": weather_rows,
        "energy_row_fraction": energy_rows / all_rows,
        "weather_row_fraction": weather_rows / all_rows,
        "target_definition": "Maximum positive one-hour change in net load over the next 1, 4, 12, or 24 hourly steps.",
        "net_load_definition": "Demand minus nonnegative wind and solar generation; source values are retained in separate columns.",
        "weather_alignment": "NOAA values aggregate the fully completed UTC hour immediately before each origin timestamp.",
        "feature_availability_rule": "Calendar terms use the origin timestamp. Lag fields end at the origin. Future targets never enter predictors.",
        "smoke_sample_rows": len(smoke_sample) if args.smoke else None,
        "regions": regions,
    }
    if args.smoke:
        SMOKE_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"smoke summary: {SMOKE_OUTPUT.relative_to(ROOT)}")
        return

    temporary.replace(PANEL_OUTPUT)
    summary["output"] = str(PANEL_OUTPUT.relative_to(ROOT))
    SUMMARY_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"processed panel: {PANEL_OUTPUT.relative_to(ROOT)}")
    print(f"panel summary: {SUMMARY_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
