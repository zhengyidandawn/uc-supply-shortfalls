from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "source_manifest.json"
EIA_URL = "https://www.eia.gov/opendata/bulk/EBA.zip"
RTS_COMMIT = "3ece0d3725c844056132393ee252b3083dd4eab4"
RTS_REPOSITORY = "https://github.com/GridMod/RTS-GMLC.git"
YEARS = range(2021, 2026)
STATIONS = {
    "ERCO": "72243012960",
    "CISO": "72483993225",
    "ISNE": "72509014739",
    "MISO": "72530094846",
    "SWPP": "72353013967",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"retrieved_at_utc": None, "files": {}}


def write_manifest(manifest: dict) -> None:
    manifest["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def download(url: str, destination: Path, validator) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and validator(destination):
        print(f"ready: {destination.relative_to(ROOT)}")
        return destination

    partial = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "Open energy reliability data preparation/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                append = offset > 0 and response.status == 206
                mode = "ab" if append else "wb"
                with partial.open(mode) as target:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        target.write(block)
            if not validator(partial):
                partial.unlink(missing_ok=True)
                raise ValueError(f"Downloaded content failed validation: {destination.name}")
            partial.replace(destination)
            return destination
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_error = exc
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"Download failed for {url}: {last_error}")


def remote_size(url: str) -> int:
    request = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": "Open energy reliability data preparation/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        length = response.headers.get("Content-Length")
    if length and length.isdigit():
        return int(length)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Open energy reliability data preparation/1.0",
            "Accept-Encoding": "identity",
            "Range": "bytes=0-0",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        match = re.fullmatch(r"bytes\s+0-0/(\d+)", response.headers.get("Content-Range", ""))
    if not match:
        raise RuntimeError(f"Could not determine remote file size: {url}")
    return int(match.group(1))


def download_range_chunk(url: str, start: int, end: int, total: int, path: Path) -> Path:
    expected_size = end - start + 1
    if path.exists() and path.stat().st_size == expected_size:
        return path
    for attempt in range(5):
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Open energy reliability data preparation/1.0",
                "Accept-Encoding": "identity",
                "Range": f"bytes={start}-{end}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                content_range = response.headers.get("Content-Range", "")
                expected_range = f"bytes {start}-{end}/{total}"
                if response.status != 206 or content_range.lower() != expected_range.lower():
                    raise ValueError(f"Unexpected range response: {response.status}, {content_range}")
                with path.open("wb") as target:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        target.write(block)
            if path.stat().st_size != expected_size:
                raise ValueError(f"Incomplete range: expected {expected_size} bytes")
            return path
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            path.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(f"Range download failed at byte {start}: {exc}") from exc
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"Range download failed at byte {start}")


def download_in_ranges(url: str, destination: Path, validator, chunk_size: int = 8 * 1024 * 1024) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and validator(destination):
        print(f"ready: {destination.relative_to(ROOT)}", flush=True)
        return destination

    total = remote_size(url)
    partial = destination.with_name(destination.name + ".part")
    for stale in destination.parent.glob(f"{destination.name}.range-*"):
        if stale.is_file() and stale.stat().st_size == 0:
            stale.unlink()
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > total:
        partial.unlink()
        offset = 0
    while offset < total:
        batch = []
        batch_end = min(offset + chunk_size * 3, total)
        for start in range(offset, batch_end, chunk_size):
            end = min(start + chunk_size - 1, total - 1)
            path = destination.with_name(f"{destination.name}.range-{start}-{end}")
            batch.append((start, end, path))
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                futures = {
                    executor.submit(download_range_chunk, url, start, end, total, path): (start, end, path)
                    for start, end, path in batch
                }
                for future in concurrent.futures.as_completed(futures):
                    future.result()
            with partial.open("ab") as target:
                for start, end, path in batch:
                    with path.open("rb") as source:
                        while True:
                            block = source.read(1024 * 1024)
                            if not block:
                                break
                            target.write(block)
                    path.unlink()
            offset = batch[-1][1] + 1
            print(f"downloaded {offset // (1024 * 1024)} / {total // (1024 * 1024)} MiB", flush=True)
        except Exception:
            for _, _, path in batch:
                path.unlink(missing_ok=True)
            raise
    if not validator(partial):
        partial.unlink(missing_ok=True)
        raise ValueError(f"Downloaded content failed validation: {destination.name}")
    partial.replace(destination)
    return destination


def valid_zip(path: Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def valid_noaa_csv(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        return {"STATION", "DATE", "TMP", "DEW", "WND"}.issubset(header)
    except (OSError, UnicodeError, csv.Error):
        return False


def add_manifest_entry(manifest: dict, key: str, url: str, path: Path, **metadata) -> None:
    manifest["files"][key] = {
        "url": url,
        "relative_path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        **metadata,
    }


def download_eia(manifest: dict) -> None:
    path = download_in_ranges(EIA_URL, RAW / "eia" / "EBA.zip", valid_zip)
    add_manifest_entry(manifest, "eia_eba_bulk", EIA_URL, path)
    write_manifest(manifest)


def git_blob_sha1(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def selected_rts_path(path: str) -> bool:
    if path in {"README.md", "RTS-GMLC_updates.md", "RTS_Data/timeseries_data_files/README.md"}:
        return True
    if path.startswith("RTS_Data/SourceData/"):
        return PurePosixPath(path).suffix.lower() in {".csv", ".md"}
    if path.startswith("RTS_Data/timeseries_data_files/"):
        return PurePosixPath(path).suffix.lower() == ".csv"
    return False


def rts_tree_entries(repo: Path) -> list[tuple[str, str]]:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "ls-tree",
            "-r",
            "-z",
            "--full-tree",
            RTS_COMMIT,
            "--",
            "RTS_Data/SourceData",
            "RTS_Data/timeseries_data_files",
            "README.md",
            "RTS-GMLC_updates.md",
        ],
        check=True,
        capture_output=True,
    )
    entries = []
    for item in result.stdout.split(b"\0"):
        if not item:
            continue
        metadata, raw_path = item.split(b"\t", 1)
        _, object_type, object_id = metadata.decode("ascii").split(" ", 2)
        path = raw_path.decode("utf-8")
        if object_type == "blob" and selected_rts_path(path):
            entries.append((path, object_id))
    return entries


def download_rts_file(path: str, object_id: str) -> dict:
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe RTS-GMLC path: {path}")
    target = RAW / "rts_gmlc" / "source" / Path(*relative.parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        existing = target.read_bytes()
        if git_blob_sha1(existing) == object_id:
            return {
                "path": str(target.relative_to(ROOT)),
                "upstream_path": path,
                "bytes": len(existing),
                "git_blob_sha1": object_id,
                "sha256": hashlib.sha256(existing).hexdigest(),
            }

    encoded_path = urllib.parse.quote(path, safe="/")
    url = f"https://raw.githubusercontent.com/GridMod/RTS-GMLC/{RTS_COMMIT}/{encoded_path}"
    last_error: Exception | None = None
    temporary = target.with_name(target.name + ".part")
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Open energy reliability data preparation/1.0"},
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                content = response.read()
            actual_git_hash = git_blob_sha1(content)
            if actual_git_hash != object_id:
                raise ValueError(f"Git blob hash mismatch for {path}: {actual_git_hash}")
            temporary.write_bytes(content)
            temporary.replace(target)
            return {
                "path": str(target.relative_to(ROOT)),
                "upstream_path": path,
                "bytes": len(content),
                "git_blob_sha1": object_id,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"RTS-GMLC file download failed for {path}: {last_error}")


def download_rts(manifest: dict) -> None:
    repo = RAW / "rts_gmlc" / "RTS-GMLC"
    repo.parent.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        if repo.exists() and any(repo.iterdir()):
            raise RuntimeError(f"RTS-GMLC target exists and is not an empty Git checkout: {repo}")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", RTS_REPOSITORY, str(repo)],
            check=True,
        )
    subprocess.run(["git", "-C", str(repo), "config", "http.version", "HTTP/1.1"], check=True)
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != RTS_COMMIT:
        subprocess.run(["git", "-C", str(repo), "fetch", "--depth=1", "origin", RTS_COMMIT], check=True)
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != RTS_COMMIT:
        raise RuntimeError(f"RTS-GMLC commit mismatch: expected {RTS_COMMIT}, got {head}")
    entries = rts_tree_entries(repo)
    if not entries:
        raise RuntimeError("No selected RTS-GMLC source files were found in the pinned commit.")
    files = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(download_rts_file, path, object_id) for path, object_id in entries]
        for future in concurrent.futures.as_completed(futures):
            files.append(future.result())
    manifest["files"]["rts_gmlc_repository"] = {
        "url": RTS_REPOSITORY,
        "relative_path": "data/raw/rts_gmlc/source",
        "commit": head,
        "source_file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": sorted(files, key=lambda item: item["upstream_path"]),
        "data_use_notice": "Retain the repository data-use notice and credit DOE/NREL/ALLIANCE.",
    }
    write_manifest(manifest)
    print(
        f"RTS-GMLC source files ready: {len(files)} files, "
        f"{manifest['files']['rts_gmlc_repository']['total_bytes']} bytes @ {head}",
        flush=True,
    )


def noaa_request_url(station_id: str, year: int) -> str:
    query = urllib.parse.urlencode(
        {
            "dataset": "global-hourly",
            "stations": station_id,
            "startDate": f"{year}-01-01",
            "endDate": f"{year}-12-31",
            "format": "csv",
        }
    )
    return f"https://www.ncei.noaa.gov/access/services/data/v1?{query}"


def download_noaa_file(region: str, station_id: str, year: int) -> tuple[str, str, Path, str]:
    url = noaa_request_url(station_id, year)
    path = RAW / "noaa_global_hourly" / station_id / f"{year}.csv"
    download(url, path, valid_noaa_csv)
    return region, station_id, path, url


def download_noaa(manifest: dict) -> None:
    tasks = [
        (region, station_id, year)
        for region, station_id in STATIONS.items()
        for year in YEARS
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(download_noaa_file, *task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            region, station_id, path, url = future.result()
            key = f"noaa_{region}_{station_id}_{path.stem}"
            add_manifest_entry(
                manifest,
                key,
                url,
                path,
                region=region,
                station_id=station_id,
                year=int(path.stem),
            )
            write_manifest(manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify public power-system inputs.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("eia", "noaa", "rts_gmlc"),
        default=("eia", "noaa", "rts_gmlc"),
    )
    args = parser.parse_args()
    manifest = read_manifest()
    for dataset in args.datasets:
        if dataset == "eia":
            download_eia(manifest)
        elif dataset == "noaa":
            download_noaa(manifest)
        elif dataset == "rts_gmlc":
            download_rts(manifest)
    print(f"manifest: {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
