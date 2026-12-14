from __future__ import annotations

import csv
import json
import math
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "raw" / "eia" / "EBA.zip"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
REGIONS = ("ERCO", "CISO", "ISNE", "MISO", "SWPP")
VARIABLES = {
    "demand": "ALL.D.H",
    "wind_generation": "ALL.NG.WND.H",
    "solar_generation": "ALL.NG.SUN.H",
}
START = datetime(2021, 1, 1, tzinfo=timezone.utc)
END = datetime(2025, 1, 1, tzinfo=timezone.utc)
EXPECTED_HOURS = int((END - START).total_seconds() // 3600)
OUTPUT_FIELDS = (
    "region",
    "timestamp_utc",
    "demand_value",
    "demand_unit",
    "wind_generation_value",
    "wind_generation_unit",
    "solar_generation_value",
    "solar_generation_unit",
    "qc_flags",
)


def parse_period(value: object) -> datetime | None:
    text = str(value).strip()
    for pattern in ("%Y%m%dT%HZ", "%Y%m%dT%H"):
        try:
            return datetime.strptime(text, pattern).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None


def parse_number(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip().replace(",", "")
        if not text or text.lower() in {"none", "null", "nan", "."}:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    return number if math.isfinite(number) else None


def expected_times() -> list[datetime]:
    return [START + timedelta(hours=index) for index in range(EXPECTED_HOURS)]


def quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def main() -> None:
    if not ARCHIVE.exists():
        raise FileNotFoundError(ARCHIVE)
    target_series = {
        f"EBA.{region}-{suffix}": (region, variable)
        for region in REGIONS
        for variable, suffix in VARIABLES.items()
    }
    found = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = [name for name in archive.namelist() if Path(name).name.lower() == "eba.txt"]
        if not members:
            raise FileNotFoundError("EIA bulk archive does not contain EBA.txt")
        markers = tuple(series_id.encode("ascii") for series_id in target_series)
        for member in members:
            print(f"reading EIA member: {member}", flush=True)
            with archive.open(member) as source:
                for raw_line in source:
                    raw_line = raw_line.strip()
                    if raw_line in {b"[", b"]"}:
                        continue
                    if raw_line.endswith(b","):
                        raw_line = raw_line[:-1]
                    if b'"series_id"' not in raw_line or not any(marker in raw_line for marker in markers):
                        continue
                    try:
                        record = json.loads(raw_line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    series_id = str(record.get("series_id", ""))
                    if series_id not in target_series:
                        continue
                    region, variable = target_series[series_id]
                    values = {}
                    invalid_periods = 0
                    invalid_values = 0
                    for pair in record.get("data", []):
                        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                            continue
                        timestamp = parse_period(pair[0])
                        if timestamp is None:
                            invalid_periods += 1
                            continue
                        if START <= timestamp < END:
                            value = parse_number(pair[1])
                            invalid_values += int(value is None and pair[1] is not None)
                            values[timestamp] = value
                    found[series_id] = {
                        "region": region,
                        "variable": variable,
                        "name": record.get("name", ""),
                        "unit": record.get("units", ""),
                        "values": values,
                        "unparsed_periods": invalid_periods,
                        "invalid_values": invalid_values,
                    }

    missing = sorted(set(target_series) - set(found))
    if missing:
        raise RuntimeError(f"Expected EIA series not found: {missing}")

    summary = {region: {} for region in REGIONS}
    for series_id, entry in found.items():
        values = entry["values"]
        finite_values = [value for value in values.values() if value is not None]
        upper_quantile = quantile(finite_values, 0.999)
        summary[entry["region"]][entry["variable"]] = {
            "series_id": series_id,
            "name": entry["name"],
            "unit": entry["unit"],
            "expected_hours": EXPECTED_HOURS,
            "observed_hours": len(values),
            "valid_values": len(finite_values),
            "coverage": len(finite_values) / EXPECTED_HOURS,
            "missing_values": EXPECTED_HOURS - len(finite_values),
            "unparsed_periods": entry["unparsed_periods"],
            "invalid_values": entry["invalid_values"],
            "minimum": min(finite_values) if finite_values else None,
            "maximum": max(finite_values) if finite_values else None,
            "p99_9": upper_quantile,
            "extreme_magnitude_flag_threshold": 10 * upper_quantile if upper_quantile is not None else None,
            "negative_value_count": sum(value < 0 for value in finite_values),
        }

    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = PROCESSED / "eia_hourly_panel.csv"
    temporary = output.with_name(output.name + ".part")
    times = expected_times()
    flagged = []
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for region in REGIONS:
            by_variable = {
                variable: found[f"EBA.{region}-{suffix}"]["values"]
                for variable, suffix in VARIABLES.items()
            }
            units = {
                variable: found[f"EBA.{region}-{suffix}"]["unit"]
                for variable, suffix in VARIABLES.items()
            }
            thresholds = {
                variable: summary[region][variable]["extreme_magnitude_flag_threshold"]
                for variable in VARIABLES
            }
            for timestamp in times:
                row = {"region": region, "timestamp_utc": timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")}
                flags = []
                for variable in VARIABLES:
                    value = by_variable[variable].get(timestamp)
                    row[f"{variable}_value"] = "" if value is None else f"{value:.6f}"
                    row[f"{variable}_unit"] = units[variable]
                    threshold = thresholds[variable]
                    if value is not None and threshold and value > threshold:
                        flags.append(variable)
                        flagged.append(
                            {
                                "region": region,
                                "timestamp_utc": row["timestamp_utc"],
                                "variable": variable,
                                "value": value,
                                "threshold": threshold,
                            }
                        )
                row["qc_flags"] = ";".join(flags)
                writer.writerow(row)
    temporary.replace(output)

    coverages = [
        record["coverage"]
        for region_data in summary.values()
        for record in region_data.values()
    ]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "output": str(output.relative_to(ROOT)),
        "analysis_period": {"start_utc": START.isoformat(), "end_utc_exclusive": END.isoformat()},
        "expected_hourly_rows": EXPECTED_HOURS * len(REGIONS),
        "actual_hourly_rows": EXPECTED_HOURS * len(REGIONS),
        "minimum_series_coverage": min(coverages),
        "all_series_coverage_at_least_0_95": min(coverages) >= 0.95,
        "extreme_magnitude_flag_rule": "value > 10 times the series-specific 99.9th percentile; values are retained",
        "flagged_observations": flagged,
        "regions": summary,
    }
    summary_path = RESULTS / "eia_processing_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"processed data: {output.relative_to(ROOT)}")
    print(f"summary: {summary_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
