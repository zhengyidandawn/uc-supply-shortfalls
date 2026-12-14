from __future__ import annotations

import csv
import calendar
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "noaa_global_hourly"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
STATIONS = {
    "ERCO": ("72243012960", "America/Chicago"),
    "CISO": ("72483993225", "America/Los_Angeles"),
    "ISNE": ("72509014739", "America/New_York"),
    "MISO": ("72530094846", "America/Chicago"),
    "SWPP": ("72353013967", "America/Chicago"),
}
YEARS = range(2021, 2026)
ACCEPTED_QUALITY_CODES = frozenset({"0", "1", "3", "4", "5", "9", "A", "C", "I", "M", "P", "R", "U"})
FIELDS = (
    "region",
    "station_id",
    "timestamp_utc",
    "timestamp_local",
    "temp_c",
    "dewpoint_c",
    "relative_humidity_pct",
    "wind_speed_m_s",
    "observations_in_hour",
    "weather_qc_rejected_observations",
)


def quality_screened_value(value: str, value_index: int, quality_index: int) -> tuple[float | None, str]:
    parts = value.split(",")
    token = parts[value_index].strip() if len(parts) > value_index else ""
    quality = parts[quality_index].strip().upper() if len(parts) > quality_index else ""
    if token.lstrip("+-") in {"", "9999", "99999"}:
        return None, quality
    if quality not in ACCEPTED_QUALITY_CODES:
        return None, quality
    try:
        return float(token) / 10.0, quality
    except ValueError:
        return None, quality


def parse_tenths_celsius(value: str) -> tuple[float | None, str]:
    return quality_screened_value(value, 0, 1)


def parse_wind_speed(value: str) -> tuple[float | None, str]:
    result, quality = quality_screened_value(value, 3, 4)
    return result, quality


def parse_timestamp(value: str) -> datetime | None:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


def relative_humidity(temp_c: float | None, dewpoint_c: float | None) -> float | None:
    if temp_c is None or dewpoint_c is None:
        return None
    try:
        vapor = math.exp((17.625 * dewpoint_c) / (243.04 + dewpoint_c))
        saturation = math.exp((17.625 * temp_c) / (243.04 + temp_c))
        return max(0.0, min(100.0, 100.0 * vapor / saturation))
    except (OverflowError, ZeroDivisionError):
        return None


def fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def process_file(region: str, station: str, zone: str, year: int) -> tuple[list[dict], dict]:
    path = RAW / station / f"{year}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    buckets = defaultdict(lambda: [0.0, 0, 0.0, 0, 0.0, 0, 0, 0])
    quality_codes = {field: defaultdict(int) for field in ("TMP", "DEW", "WND")}
    raw_records = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"STATION", "DATE", "TMP", "DEW", "WND"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected NOAA columns in {path}")
        for row in reader:
            timestamp = parse_timestamp(row.get("DATE", ""))
            if timestamp is None:
                continue
            raw_records += 1
            values = buckets[timestamp]
            temp, temp_quality = parse_tenths_celsius(row.get("TMP", ""))
            dewpoint, dew_quality = parse_tenths_celsius(row.get("DEW", ""))
            wind, wind_quality = parse_wind_speed(row.get("WND", ""))
            quality_codes["TMP"][temp_quality or "absent"] += 1
            quality_codes["DEW"][dew_quality or "absent"] += 1
            quality_codes["WND"][wind_quality or "absent"] += 1
            if temp is not None:
                values[0] += temp
                values[1] += 1
            if dewpoint is not None:
                values[2] += dewpoint
                values[3] += 1
            if wind is not None:
                values[4] += wind
                values[5] += 1
            values[6] += 1
            values[7] += int(
                (temp_quality not in ACCEPTED_QUALITY_CODES and temp_quality != "")
                or (dew_quality not in ACCEPTED_QUALITY_CODES and dew_quality != "")
                or (wind_quality not in ACCEPTED_QUALITY_CODES and wind_quality != "")
            )

    rows = []
    temp_hours = 0
    wind_hours = 0
    for timestamp in sorted(buckets):
        temp_sum, temp_count, dew_sum, dew_count, wind_sum, wind_count, obs_count, rejected_count = buckets[timestamp]
        temp = temp_sum / temp_count if temp_count else None
        dewpoint = dew_sum / dew_count if dew_count else None
        wind = wind_sum / wind_count if wind_count else None
        temp_hours += int(temp is not None)
        wind_hours += int(wind is not None)
        rows.append(
            {
                "region": region,
                "station_id": station,
                "timestamp_utc": timestamp.isoformat().replace("+00:00", "Z"),
                "timestamp_local": timestamp.astimezone(ZoneInfo(zone)).isoformat(timespec="minutes"),
                "temp_c": fmt(temp),
                "dewpoint_c": fmt(dewpoint),
                "relative_humidity_pct": fmt(relative_humidity(temp, dewpoint)),
                "wind_speed_m_s": fmt(wind),
                "observations_in_hour": obs_count,
                "weather_qc_rejected_observations": rejected_count,
            }
        )
    summary = {
        "region": region,
        "station_id": station,
        "year": year,
        "raw_records": raw_records,
        "hourly_buckets": len(rows),
        "expected_utc_hours": 24 * (366 if calendar.isleap(year) else 365),
        "temperature_valid_hour_fraction": temp_hours / (24 * (366 if calendar.isleap(year) else 365)),
        "wind_valid_hour_fraction": wind_hours / (24 * (366 if calendar.isleap(year) else 365)),
        "quality_code_counts": {field: dict(sorted(counts.items())) for field, counts in quality_codes.items()},
        "quality_rejected_measurements": {
            field: sum(count for code, count in counts.items() if code and code not in ACCEPTED_QUALITY_CODES)
            for field, counts in quality_codes.items()
        },
        "first_timestamp_utc": rows[0]["timestamp_utc"] if rows else None,
        "last_timestamp_utc": rows[-1]["timestamp_utc"] if rows else None,
        "year_status": "complete" if year < 2025 else "partial_source_year",
    }
    return rows, summary


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = PROCESSED / "noaa_weather_hourly.csv"
    temporary = output.with_name(output.name + ".part")
    summaries = []
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for region, (station, zone) in STATIONS.items():
            for year in YEARS:
                rows, summary = process_file(region, station, zone, year)
                writer.writerows(rows)
                summaries.append(summary)
                print(
                    f"{region} {year}: {summary['raw_records']} records, "
                    f"{summary['hourly_buckets']} hourly buckets, {summary['year_status']}",
                    flush=True,
                )
    temporary.replace(output)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "output": str(output.relative_to(ROOT)),
        "rows": sum(item["hourly_buckets"] for item in summaries),
        "complete_analysis_period_candidate": "2021-2024",
        "quality_code_policy": "Accept NOAA Global Hourly codes 0, 1, 3, 4, 5, 9, A, C, I, M, P, R, U; exclude suspect and erroneous measurements.",
        "source_files": summaries,
    }
    summary_path = RESULTS / "noaa_processing_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"processed data: {output.relative_to(ROOT)}")
    print(f"summary: {summary_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
