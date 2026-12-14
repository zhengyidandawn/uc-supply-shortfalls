"""Extract hourly day-ahead demand forecasts for the five balancing areas from the EIA bulk archive."""
from __future__ import annotations

import csv
import json
import zipfile

from process_eia_data import ARCHIVE, END, PROCESSED, REGIONS, START, parse_number, parse_period

OUTPUT = PROCESSED / "eia_demand_forecast.csv"


def main() -> None:
    targets = {f"EBA.{region}-ALL.DF.H": region for region in REGIONS}
    markers = tuple(series_id.encode("ascii") for series_id in targets)
    found = {}
    with zipfile.ZipFile(ARCHIVE) as archive, archive.open("EBA.txt") as source:
        for raw_line in source:
            if b'"series_id"' not in raw_line or not any(marker in raw_line for marker in markers):
                continue
            record = json.loads(raw_line.strip().rstrip(b","))
            series_id = record.get("series_id", "")
            if series_id not in targets:
                continue
            values = {}
            for period, value in record.get("data", []):
                timestamp = parse_period(period)
                if timestamp is not None and START <= timestamp < END:
                    values[timestamp] = parse_number(value)
            found[targets[series_id]] = dict(name=record.get("name", ""), unit=record.get("units", ""),
                                             values=values)
            print(series_id, record.get("name", ""), len(values), flush=True)
    missing = sorted(set(REGIONS) - set(found))
    if missing:
        raise RuntimeError(f"Day-ahead demand forecast not found for {missing}")
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("region", "timestamp_utc", "demand_forecast_value", "demand_forecast_unit"))
        for region in REGIONS:
            entry = found[region]
            for timestamp in sorted(entry["values"]):
                writer.writerow((region, timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"), entry["values"][timestamp],
                                 entry["unit"]))


if __name__ == "__main__":
    main()
