"""Small, resumable Open-Meteo downloader. Default execution is an offline dry run."""

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
FORECAST = "https://previous-runs-api.open-meteo.com/v1/forecast"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
EVORA = {"uid": "evora_city", "code": "", "name": "Évora city acceptance point",
         "latitude": 38.572157, "longitude": -7.908406}
PRODUCTS = {
    "jma_gsm": {"provider": "JMA (Japan)", "family": "JMA GSM", "composite": False},
    "cmc_gem_gdps": {"provider": "ECCC (Canada)", "family": "GEM", "composite": False},
    "icon_seamless": {"provider": "DWD", "family": "ICON", "composite": True,
                      "constituents": ["ICON Global", "ICON EU", "ICON D2"],
                      "portugal_overlap": "EU through about day 5, then Global; D2 outside domain"},
    "ncep_gfs_seamless": {"provider": "NOAA (USA)", "family": "GFS", "composite": True,
                          "constituents": ["GFS 0.13/0.25 degrees", "HRRR CONUS"],
                          "portugal_overlap": "GFS only; North American regional component outside domain"},
    "ecmwf_ifs": {"provider": "ECMWF", "family": "IFS", "composite": False},
    "ecmwf_ifs025": {"provider": "ECMWF", "family": "IFS", "composite": False},
    "icon_global": {"provider": "DWD", "family": "ICON", "composite": False},
    "cma_grapes_global": {"provider": "CMA (China)", "family": "GRAPES", "composite": False},
    "meteofrance_arpege_world": {"provider": "Meteo-France", "family": "ARPEGE", "composite": False},
    "ecmwf_aifs025_single": {"provider": "ECMWF", "family": "AIFS", "composite": False},
    "ukmo_global_deterministic_10km": {"provider": "UK Met Office", "family": "UKMO", "composite": False,
                                        "upstream_licence": "CC BY-SA 4.0"},
}
HISTORICAL_PRODUCTS = {
    "era5": {"provider": "ECMWF / Copernicus", "product_type": "reanalysis", "composite": False},
    "ecmwf_ifs": {"provider": "ECMWF", "product_type": "historical analysis", "composite": False},
    "era5_land": {"provider": "ECMWF / Copernicus", "product_type": "land reanalysis", "composite": False},
}
PILOT_FORECAST = ROOT / "tests/output/station_altitude/forecast"
PILOT_HISTORICAL = ROOT / "tests/output/station_altitude/historical"
UNITS = {"temperature_2m": "°C", "dew_point_2m": "°C", "precipitation": "mm",
         "rain": "mm", "showers": "mm", "snowfall": "cm", "relative_humidity_2m": "%",
         "cloud_cover": "%", "wind_speed_10m": "m/s", "wind_gusts_10m": "m/s",
         "wind_direction_10m": "°", "shortwave_radiation": "W/m²"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(value.encode("utf-8"))
    temporary.replace(path)


def save_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_csv(path, frame, index=False):
    atomic_text(path, frame.to_csv(index=index, lineterminator="\n"))


def enabled_fields(config, historical=False, model=None):
    leads = [0] if historical else config.get("model_lead_days", {}).get(model, config["lead_days"])
    return [variable + (f"_previous_day{lead}" if lead else "")
            for variable, enabled in config["variables"].items() if enabled
            for lead in leads]


def split_field(field):
    match = re.fullmatch(r"(.+)_previous_day([1-7])", field)
    return (match[1], int(match[2])) if match else (field, 0)


def expected_index(start, end):
    return pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h",
                         name="timestamp_utc")


def station_elevation(station):
    value = station.get("altitude")
    if value is None or value == "":
        return None  # City test points have no catalogue elevation: keep the API terrain value.
    if isinstance(value, bool):
        raise ValueError("Station altitude must be a finite number")
    try:
        number = float(value)
    except (ValueError, TypeError):
        raise ValueError("Station altitude must be a finite number")
    if not math.isfinite(number):
        raise ValueError("Station altitude must be a finite number")
    return number


def make_params(config, model, station, start, end, fields=None, historical=False):
    params = {"latitude": float(station["latitude"]), "longitude": float(station["longitude"]),
            "start_date": str(start), "end_date": str(end), "models": model,
            "timezone": "GMT", "temperature_unit": "celsius", "precipitation_unit": "mm",
            "wind_speed_unit": "ms", "cell_selection": "land",
            "hourly": ",".join(fields or enabled_fields(config, historical, model))}
    elevation = station_elevation(station)
    if elevation is not None:
        params["elevation"] = elevation
    return params


def weighted_cost(params):
    days = (pd.Timestamp(params["end_date"]) - pd.Timestamp(params["start_date"])).days + 1
    return math.ceil(max(1, len(params["hourly"].split(",")) / 10 * max(1, days / 14)))


def header_number(headers, name):
    try:
        value = float(headers[name])
        return value if math.isfinite(value) and value >= 0 else None
    except (KeyError, ValueError, TypeError):
        return None


def parse_response(payload, params, strict=True):
    """Validate API values without filling gaps; retain every expected hour."""
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError(f"API error: {payload}")
    if payload.get("utc_offset_seconds") != 0:
        raise ValueError("Response must use UTC/GMT")
    for coordinate in ("latitude", "longitude", "elevation"):
        if not isinstance(payload.get(coordinate), (int, float)) or not math.isfinite(payload[coordinate]):
            raise ValueError(f"Missing/invalid returned {coordinate}")
    hourly = payload.get("hourly", {})
    if not isinstance(hourly, dict) or not isinstance(payload.get("hourly_units"), dict):
        raise ValueError("Hourly values and units must be JSON objects")
    times = hourly.get("time")
    if not isinstance(times, list):
        raise ValueError("Missing hourly time array")
    index = pd.DatetimeIndex(pd.to_datetime(times, errors="raise"), name="timestamp_utc")
    expected = expected_index(params["start_date"], params["end_date"])
    if index.has_duplicates or not index.isin(expected).all():
        raise ValueError("Duplicate, non-hourly or out-of-period timestamps")
    units = payload.get("hourly_units", {})
    if units.get("time") != "iso8601":
        raise ValueError("Unexpected time units")
    data = {}
    absent_fields = []
    for field in params["hourly"].split(","):
        variable, _ = split_field(field)
        if field not in hourly:
            absent_fields.append(field)
            data[field] = [None] * len(index)
            continue
        values = hourly[field]
        if not isinstance(values, list) or len(values) != len(index):
            raise ValueError(f"Unequal array length: {field}")
        if any(value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                     or not math.isfinite(value)) for value in values):
            raise ValueError(f"Non-numeric/non-finite value: {field}")
        if strict and variable in ("precipitation", "rain", "showers", "snowfall") and any(
                value is not None and value < 0 for value in values):
            raise ValueError(f"Negative precipitation: {field}")
        if not units.get(field) or (variable in UNITS and units[field] != UNITS[variable]):
            raise ValueError(f"Unexpected/missing units for {field}: {units.get(field)!r}")
        data[field] = values
    frame = pd.DataFrame(data, index=index, dtype=float).reindex(expected)
    return frame, {"absent_fields": absent_fields, "absent_timestamps": len(expected.difference(index)),
                   "returned_rows": len(index), "expected_rows": len(expected),
                   "negative_values": {field: int((frame[field] < 0).sum()) for field in frame
                                       if split_field(field)[0] in ("precipitation", "rain", "showers", "snowfall")},
                   "missing_values": {key: int(value) for key, value in frame.isna().sum().items()}}


def coverage_rows(frame, model, station, config, request_status="ok", error="", historical=False):
    index = expected_index(config["start_date"], config["end_date"])
    rows = []
    for field in enabled_fields(config, historical, model):
        values = frame[field].reindex(index) if field in frame else pd.Series(float("nan"), index=index)
        variable, lead = split_field(field)
        negative = values.lt(0) if variable in ("precipitation", "rain", "showers", "snowfall") else pd.Series(False, index=index)
        valid = values.notna() & ~negative
        usable = values.where(valid)
        yearly = {f"coverage_{year}_pct": float(valid[index.year == year].mean() * 100)
                  for year in sorted(set(index.year))}
        coverage = float(valid.mean() * 100)
        missing = ~valid
        groups = (missing != missing.shift()).cumsum()
        longest = int(missing.groupby(groups).sum().max())
        interior = missing.copy()
        if valid.any():
            interior.loc[:valid[valid].index[0]] = False
            interior.loc[valid[valid].index[-1]:] = False
        else:
            interior[:] = False  # No valid endpoints: a whole-series gap, not an interior gap.
        interior_groups = (interior != interior.shift()).cumsum()
        interior_longest = int(interior.groupby(interior_groups).sum().max())
        if request_status != "ok":
            status = "error"
        elif not valid.any():
            status = "unavailable"
        elif coverage < config["min_coverage_pct"] or min(yearly.values()) < config["min_coverage_per_year_pct"]:
            status = "insufficient"
        else:
            status = "full" if valid.all() else "eligible_partial"
        elevation = station_elevation(station)
        rows.append({"model": model, "category": "historical" if historical else category(config, model), "station": station["uid"],
                     "dataset_type": "historical" if historical else "forecast",
                     "requested_elevation": elevation, "elevation_policy": "station_catalogue" if elevation is not None else "api_dem",
                     "cell_selection": "land",
                     "station_code": station.get("code", ""), "station_name": station.get("name", ""),
                     "latitude": station["latitude"], "longitude": station["longitude"],
                     "field": field, "variable": variable, "lead": lead,
                     "required_for_eligibility": historical or lead > 0,
                     "start_date": config["start_date"], "end_date": config["end_date"],
                     "first_valid": usable.first_valid_index().isoformat() if valid.any() else "",
                     "last_valid": usable.last_valid_index().isoformat() if valid.any() else "",
                     "expected_hours": len(index), "valid_hours": int(valid.sum()) if request_status == "ok" else None,
                     "missing_hours": int(missing.sum()) if request_status == "ok" else None,
                     "null_hours": int(values.isna().sum()) if request_status == "ok" else None,
                     "invalid_negative_hours": int(negative.sum()) if request_status == "ok" else None,
                     "coverage_pct": coverage if request_status == "ok" else None,
                     **{key: value if request_status == "ok" else None for key, value in yearly.items()},
                     "longest_missing_hours": longest if request_status == "ok" else None,
                     "longest_interior_missing_hours": interior_longest if request_status == "ok" else None,
                     "interior_gap_over_24h": interior_longest > 24 if request_status == "ok" else None,
                     "status": status, "error": error})
    return rows


def category(config, model):
    return next((key for key, ids in config["candidate_models"].items() if model in ids), "not_selected")


@contextmanager
def process_lock(path):
    """The OS releases this lock on Ctrl+C/crash; the persistent file is harmless."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+b")
    try:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise RuntimeError("Another extractor is using this workspace/usage ledger")
    try:
        yield
    finally:
        stream.close()


class Client:
    """One shared, persistent weighted quota ledger, also covering retries and 429 pauses."""
    def __init__(self, config, root=ROOT, quota_mode="local"):
        if quota_mode not in ("local", "server"):
            raise ValueError("Quota mode must be local or server")
        self.config, self.root = config, Path(root)
        self.quota_mode = quota_mode
        self.lock = threading.RLock()
        self.ledger = self.root / "logs/api_usage.json"
        self.entries = read_json(self.ledger) if self.ledger.exists() else []
        self.external = config.get("known_external_usage", [])
        self.pause_path = self.root / "logs/api_pause.json"
        pause = read_json(self.pause_path) if self.pause_path.exists() else {}
        self.blocked_until = pause.get("until", 0)
        self.server_quota = pause.get("server_quota", {})
        self.stopped = threading.Event()
        self.attempts = []
        self._status_width = 0
        self._wait_reported = False
        self._next_status_at = 0

    def _clear_status(self):
        if self._status_width:
            print("\r" + " " * self._status_width + "\r", end="", flush=True)
        self._status_width = 0
        self._wait_reported = False
        self._next_status_at = 0

    def message(self, text, file=None):
        with self.lock:
            self._clear_status()
            print(text, file=file or sys.stdout, flush=True)

    def _show_wait(self, delay, reason, now):
        if now < self._next_status_at:
            return
        seconds = math.ceil(delay)
        text = (f"Quota/cooldown [{reason}]: {seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d} remaining"
                " (Ctrl+C to stop)")
        if sys.stdout.isatty():
            print("\r" + text.ljust(self._status_width), end="", flush=True)
            self._status_width = len(text)
        elif not self._wait_reported:
            print(text, flush=True)  # Redirected logs cannot repaint: one line per wait episode.
        self._wait_reported = True
        self._next_status_at = now + 10

    def _save_pause(self):
        save_json(self.pause_path, {"until": self.blocked_until, "server_quota": self.server_quota})

    def reserve(self, cost, params, endpoint):
        windows = {"minute": 60, "hour": 3600, "day": 86400, "month": 31 * 86400}
        if self.quota_mode == "local" and any(cost > budget for budget in self.config["quota"].values()):
            raise ValueError("Single request exceeds quota budget; reduce fallback_chunk_days")
        while not self.stopped.is_set():
            with self.lock:
                now = time.time()
                delay = max(0, self.blocked_until - now)
                reason = "server cooldown"
                if self.server_quota.get("reset", 0) > now and self.server_quota.get("remaining", cost) < cost:
                    delay = max(delay, self.server_quota["reset"] - now + 1)
                    reason = "server quota reset"
                if self.quota_mode == "local":
                    for key, seconds in windows.items():
                        recent = sorted((entry for entry in self.entries + self.external if entry["timestamp"] > now - seconds),
                                        key=lambda entry: entry["timestamp"])
                        excess = sum(entry["cost"] for entry in recent) + cost - self.config["quota"][key]
                        if excess > 0:
                            for entry in recent:
                                excess -= entry["cost"]
                                if excess <= 0:
                                    required_delay = entry["timestamp"] + seconds - now + 1
                                    if required_delay > delay:
                                        delay, reason = required_delay, f"local {key} budget"
                                    break
                if delay <= 0:
                    self.entries = [entry for entry in self.entries if entry["timestamp"] > now - windows["month"]]
                    reservation = {"timestamp": now, "retrieved_utc": utc_now(), "cost": cost, "estimated_cost": cost,
                                   "quota_mode": self.quota_mode, "model": params["models"], "endpoint": endpoint}
                    self.entries.append(reservation)
                    save_json(self.ledger, self.entries)
                    if self.server_quota.get("reset", 0) > now:
                        reservation["server_quota_key"] = [self.server_quota["reset"], self.server_quota.get("window")]
                        self.server_quota["remaining"] = max(0, self.server_quota["remaining"] - cost)
                        save_json(self.ledger, self.entries)
                        self._save_pause()
                    self._clear_status()
                    return reservation
                self._show_wait(delay, reason, now)
            self.stopped.wait(min(10, max(0.1, delay)))
        with self.lock:
            self._clear_status()
        raise RuntimeError("Dispatch stopped")

    def fetch(self, params, endpoint=FORECAST):
        cost = weighted_cost(params)
        for attempt in range(self.config["max_attempts"]):
            reservation = self.reserve(cost, params, endpoint)
            started = time.perf_counter()
            response = None
            failure = None
            try:
                response = requests.get(endpoint, params=params, timeout=tuple(self.config["timeout_seconds"]))
                if response.status_code >= 400:
                    failure = f"HTTP {response.status_code}: {response.text[:1000]}"
                else:
                    payload = response.json()
            except (requests.RequestException, ValueError) as exc:
                failure = f"{type(exc).__name__}: {exc}"
            names = ("X-RateLimit-Cost", "X-RateLimit-Limit", "X-RateLimit-Remaining",
                     "X-RateLimit-Reset", "X-RateLimit-Window", "Retry-After")
            supplied = {name.lower(): value for name, value in response.headers.items()} if response is not None else {}
            headers = {name: supplied[name.lower()] for name in names if name.lower() in supplied}
            server_cost = header_number(headers, "X-RateLimit-Cost")
            delay = min(60, 2 ** (attempt + 1))
            if response is not None and response.status_code == 429:
                delay = max(delay, 60)
                retry = header_number(headers, "Retry-After")
                if retry is None and headers.get("Retry-After"):
                    try:
                        retry = parsedate_to_datetime(headers["Retry-After"]).timestamp() - time.time()
                    except (ValueError, TypeError, OverflowError):
                        pass
                if retry is not None and math.isfinite(retry):
                    delay = max(delay, retry)
            metadata = {"retrieved_utc": utc_now(), "endpoint": endpoint, "query": params,
                        "url": response.url if response is not None else requests.Request("GET", endpoint, params=params).prepare().url,
                        "status_code": response.status_code if response is not None else None,
                        "elapsed_seconds": round(time.perf_counter() - started, 4),
                        "response_bytes": len(response.content) if response is not None else 0,
                        "attempt": attempt + 1, "estimated_equivalent_calls": cost, "error": failure or "",
                        "quota_mode": self.quota_mode, "server_equivalent_calls": server_cost,
                        "rate_limit_headers": headers}
            with self.lock:
                if server_cost is not None:
                    reservation.update(cost=server_cost, server_cost=server_cost)
                    save_json(self.ledger, self.entries)
                remaining = header_number(headers, "X-RateLimit-Remaining")
                reset = header_number(headers, "X-RateLimit-Reset")
                if remaining is not None and reset is not None:
                    window = header_number(headers, "X-RateLimit-Window")
                    if (self.quota_mode == "local" and self.server_quota.get("reset") == reset
                            and self.server_quota.get("window") == window):
                        projected = self.server_quota["remaining"]
                        if server_cost is not None and reservation.get("server_quota_key") == [reset, window]:
                            projected += cost - server_cost
                        remaining = max(0, min(remaining, projected))  # Delayed responses cannot restore spent allowance.
                    self.server_quota = {"remaining": remaining, "reset": reset,
                                         "limit": header_number(headers, "X-RateLimit-Limit"),
                                         "window": window}
                    self._save_pause()
                if response is not None and response.status_code == 429:
                    self.blocked_until = max(self.blocked_until, time.time() + delay)
                    self._save_pause()
                self.attempts.append(metadata)
                log = self.root / "logs/api_requests.jsonl"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(metadata, ensure_ascii=False) + "\n")
            observed = f", {server_cost:g} server calls" if server_cost is not None else ""
            self.message(f"{params['models']} {params['start_date']}..{params['end_date']} "
                         f"HTTP {metadata['status_code']} {metadata['elapsed_seconds']}s, {cost} estimated calls{observed}")
            if not failure:
                return payload, metadata
            transient = response is None or response.status_code in (408, 429) or response.status_code >= 500
            if not transient:
                raise RuntimeError(failure)
            if attempt + 1 == self.config["max_attempts"]:
                if response is not None and response.status_code == 429:
                    self.stopped.set()
                raise RuntimeError(failure)
            if response is not None and response.status_code == 429:
                continue  # reserve() shares and displays the server cooldown before retrying.
            if self.stopped.wait(delay):
                raise RuntimeError("Dispatch stopped")


def merge_frames(old, new):
    """Existing values win; a changed variable selection never deletes saved columns."""
    return old.combine_first(new).sort_index()


def save_checkpoint(csv_path, frame, meta):
    """A small journal makes CSV + sidecar replacement recoverable after interruption."""
    meta_path = csv_path.with_name(csv_path.stem + ".metadata.json")
    pending_path = csv_path.with_name(csv_path.stem + ".pending.json")
    content = frame.to_csv(index=True, lineterminator="\n")
    meta["sha256"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    meta["start_date"], meta["end_date"] = str(frame.index.min().date()), str(frame.index.max().date())
    meta["file_coverage"] = {"rows": len(frame), "fields": list(frame.columns),
                             "null_hours": {field: int(frame[field].isna().sum()) for field in frame},
                             "invalid_negative_hours": {field: int(frame[field].lt(0).sum()) for field in frame
                               if split_field(field)[0] in ("precipitation", "rain", "showers", "snowfall")}}
    save_json(pending_path, meta)
    atomic_text(csv_path, content)
    save_json(meta_path, meta)
    pending_path.unlink()


def ensure_forecast(config, client, model, station, start, end, folder, historical=False):
    """Per-product/station CSV is the checkpoint; sidecar proves its origin and contents."""
    folder = Path(folder) / model
    uid = str(station["uid"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", uid):
        raise ValueError(f"Unsafe station UID: {uid}")
    csv_path = folder / f"{uid}.csv"
    meta_path = folder / f"{uid}.metadata.json"
    pending_path = folder / f"{uid}.pending.json"
    fields = enabled_fields(config, historical, model)
    endpoint = ARCHIVE if historical else FORECAST
    elevation = station_elevation(station)
    index = expected_index(start, end)
    old = pd.DataFrame(index=pd.DatetimeIndex([], name="timestamp_utc"))
    history, units = [], {}
    # Complete an interrupted CSV/sidecar commit only when the content hash proves it.
    if pending_path.exists():
        pending_meta = read_json(pending_path)
        if csv_path.exists() and hashlib.sha256(csv_path.read_bytes()).hexdigest() == pending_meta["sha256"]:
            save_json(meta_path, pending_meta)
        pending_path.unlink()
    if csv_path.exists():
        if not meta_path.exists():
            raise ValueError(f"Unverified CSV without metadata: {csv_path}")
        meta = read_json(meta_path)
        if (meta["model"] != model or meta["requested_coordinates"] !=
                [float(station["latitude"]), float(station["longitude"])] or
                meta["endpoint"] != endpoint or meta["station"]["uid"] != station["uid"] or
                meta["sha256"] != hashlib.sha256(csv_path.read_bytes()).hexdigest()):
            raise ValueError(f"Saved identity/checksum mismatch: {csv_path}")
        old = pd.read_csv(csv_path, index_col="timestamp_utc", parse_dates=True)
        if old.index.has_duplicates or not old.index.equals(expected_index(meta["start_date"], meta["end_date"])):
            raise ValueError(f"Saved timestamps invalid: {csv_path}")
        history, units = meta["requests"], meta["units"]
        if any(request["query"].get("elevation") != elevation or request["query"].get("cell_selection", "land") != "land"
               for request in history):
            raise ValueError(f"Saved elevation/spatial policy mismatch: {csv_path}; preserve this folder and use a separate output")
        for field in old:
            variable, _ = split_field(field)
            absent = any(field in request.get("validation", {}).get("absent_fields", []) for request in history)
            if field not in units and absent and old[field].isna().all():
                continue
            if not units.get(field) or (variable in UNITS and units[field] != UNITS[variable]):
                raise ValueError(f"Saved units invalid: {field}")
    # Track requested coverage, including genuine archive nulls: nulls are not failed downloads.
    pending = {}
    for field in fields:
        covered = pd.Series(False, index=index)
        if field in old:
            for request in history:
                if field in request["query"]["hourly"].split(","):
                    covered.loc[(index >= pd.Timestamp(request["query"]["start_date"])) &
                                (index < pd.Timestamp(request["query"]["end_date"]) + pd.Timedelta(days=1))] = True
        uncovered = index[~covered]
        if len(uncovered):
            dates = sorted(set(uncovered.strftime("%Y-%m-%d")))
            begin = previous = dates[0]
            for current in dates[1:] + [None]:
                if current is not None and pd.Timestamp(current) - pd.Timestamp(previous) == pd.Timedelta(days=1):
                    previous = current
                    continue
                pending.setdefault((begin, previous), []).append(field)
                begin = previous = current
    for (begin, finish), wanted in pending.items():
        ranges = [(begin, finish)]
        while ranges:
            chunk_start, chunk_end = ranges.pop(0)
            params = make_params(config, model, station, chunk_start, chunk_end, wanted, historical)
            # Split before dispatch when one weighted request exceeds a configured window.
            if getattr(client, "quota_mode", "local") != "server" and weighted_cost(params) > min(config["quota"].values()):
                chunks = chunk_ranges(chunk_start, chunk_end, config["fallback_chunk_days"])
                if chunks == [(chunk_start, chunk_end)]:
                    raise ValueError("Reduce fallback_chunk_days to fit a single quota window")
                ranges[0:0] = chunks
                continue
            raw_number = len(history)
            while True:
                raw_path = folder / "raw" / f"{uid}_{chunk_start}_{chunk_end}_{raw_number:03d}.json"
                raw_request_path = raw_path.with_suffix(".request.json")
                if not raw_path.exists() or raw_request_path.exists():
                    break
                raw_number += 1  # Preserve older raw responses without a query/hash sidecar.
            if raw_path.exists() and raw_request_path.exists():
                request = read_json(raw_request_path)
                if (request.get("query") != params or request.get("endpoint") != endpoint
                        or request.get("raw_sha256") != hashlib.sha256(raw_path.read_bytes()).hexdigest()):
                    raise ValueError(f"Saved raw response identity/checksum mismatch: {raw_path}")
                payload = read_json(raw_path)
                message = f"RECOVER: {model}/{uid}: verified raw response reused; zero API requests"
                if isinstance(client, Client):
                    client.message(message)
                else:
                    print(message, flush=True)
            else:
                try:
                    payload, request = client.fetch(params, endpoint) if historical else client.fetch(params)
                except RuntimeError as exc:
                    days = (pd.Timestamp(chunk_end) - pd.Timestamp(chunk_start)).days + 1
                    # Only exhausted transient failures trigger chunk fallback; invalid 4xx stop.
                    if days > config["fallback_chunk_days"] and re.search(r"HTTP (408|5\d\d)|Timeout|ConnectionError", str(exc)):
                        ranges[0:0] = chunk_ranges(chunk_start, chunk_end, config["fallback_chunk_days"])
                        continue
                    raise
                save_json(raw_path, payload)
                request.update({"raw_file": str(raw_path), "endpoint": endpoint,
                                "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest()})
                save_json(raw_request_path, request)
            # Preserve reported negative source values. Exclude them from valid coverage,
            # flag them in metadata/reports, and never clip or silently change them.
            frame, validation = parse_response(payload, params, strict=False)
            old = merge_frames(old, frame)
            old = old.reindex(expected_index(old.index.min().date(), old.index.max().date()))
            units.update({key: value for key, value in payload["hourly_units"].items() if key != "time"})
            request.update({"raw_file": str(raw_path), "validation": validation,
                            "returned_coordinates": [payload["latitude"], payload["longitude"]],
                            "elevation": payload["elevation"]})
            history.append(request)
            product = HISTORICAL_PRODUCTS[model] if historical else PRODUCTS[model]
            meta = {"model": model, "category": "historical" if historical else category(config, model), **product,
                    "dataset_type": "historical" if historical else "forecast",
                    "station": station, "requested_coordinates": [float(station["latitude"]), float(station["longitude"])],
                    "requested_elevation": elevation, "elevation_policy": "station_catalogue" if elevation is not None else "api_dem",
                    "cell_selection": "land", "coordinate_reference": "API expects WGS84; supplied catalogue decimal coordinates retained; original datum not independently verified",
                    "source_time_convention": config["snirh_time_convention"],
                    "observation_interval_semantics": config["observation_interval_semantics"],
                    "endpoint": endpoint, "units": units, "requests": history, "updated_utc": utc_now(),
                    "start_date": str(old.index.min().date()), "end_date": str(old.index.max().date()),
                    "attribution": "Open-Meteo and " + product["provider"],
                    "time_semantics": "UTC valid time" + ("; historical model data, not station measurements" if historical else "; API day offsets, not reconstructed issuance timestamps")}
            save_checkpoint(csv_path, old, meta)
    if not pending:
        meta = read_json(meta_path)
        meta.update({"requested_elevation": elevation,
                     "elevation_policy": "station_catalogue" if elevation is not None else "api_dem",
                     "cell_selection": "land", "source_time_convention": config["snirh_time_convention"],
                     "observation_interval_semantics": config["observation_interval_semantics"]})
        save_json(meta_path, meta)
        message = f"RESUME: {model}/{uid}: saved requested fields reused; zero API requests"
        if isinstance(client, Client):
            client.message(message)
        else:
            print(message, flush=True)
    return old.reindex(index), meta


def chunk_ranges(start, end, days):
    ranges = []
    current, last = pd.Timestamp(start), pd.Timestamp(end)
    while current <= last:
        finish = min(last, current + pd.Timedelta(days=days - 1))
        ranges.append((str(current.date()), str(finish.date())))
        current = finish + pd.Timedelta(days=1)
    return ranges


def load_stations(config):
    path = ROOT / config["station_file"]
    stations = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    required = {"uid", "code", "name", "latitude", "longitude", "altitude", "status"}
    if not stations or not required.issubset(stations[0]):
        raise ValueError(f"Missing station catalogue columns: {required}")
    if config["active_only"]:
        stations = [station for station in stations if station["status"] == "ATIVA"]
    for field in ("uid", "code"):
        if len({station[field] for station in stations}) != len(stations):
            raise ValueError(f"Duplicate catalogue {field}")
    for station in stations:
        if not station["uid"].isdigit() or not -90 <= float(station["latitude"]) <= 90 or not -180 <= float(station["longitude"]) <= 180:
            raise ValueError(f"Invalid station identity/coordinates: {station}")
        if station_elevation(station) is None:
            raise ValueError(f"Catalogue station lacks altitude: {station['uid']}")
    return stations


def pilot_stations(stations):
    return [max(stations, key=lambda station: float(station["latitude"])),
            min(stations, key=lambda station: float(station["longitude"])),
            min(stations, key=lambda station: float(station["latitude"]))]


def validate_config(config):
    if type(config["target_forecast_models"]) is not int or not 1 <= config["target_forecast_models"] <= 6:
        raise ValueError("Forecast selection target must be between one and six")
    if type(config["accept_partial_forecast_portfolio"]) is not bool:
        raise ValueError("Partial forecast portfolio acceptance must be explicit boolean")
    if not enabled_fields(config) or any(type(value) is not bool for value in config["variables"].values()):
        raise ValueError("Variables must use boolean toggles with at least one enabled")
    if config["timezone"] != "GMT" or set(config["lead_days"]) != set(range(8)) or len(config["lead_days"]) != 8 or any(type(lead) is not int for lead in config["lead_days"]):
        raise ValueError("This acquisition requires GMT and leads 0 through 7 exactly once")
    if not isinstance(config.get("model_lead_days", {}), dict):
        raise ValueError("Model horizons must be a mapping of product IDs to day lists")
    for model, leads in config.get("model_lead_days", {}).items():
        if (model not in PRODUCTS or not isinstance(leads, list) or len(leads) < 2
                or any(type(lead) is not int for lead in leads)
                or leads != list(range(len(leads))) or len(leads) > 8):
            raise ValueError("Model horizons must use a known product and consecutive days 0 through 1..7")
    if not 1 <= config["max_workers"] <= 3 or not 1 <= config["max_attempts"] <= 5:
        raise ValueError("Use 1..3 workers and 1..5 attempts")
    for key in ("start_date", "end_date"):
        if not isinstance(config[key], str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", config[key]):
            raise ValueError("Dates must use YYYY-MM-DD without a time or timezone")
        datetime.strptime(config[key], "%Y-%m-%d")
    if pd.Timestamp(config["end_date"]) < pd.Timestamp(config["start_date"]):
        raise ValueError("Invalid date interval")
    ids = [model for group in config["candidate_models"].values() for model in group]
    if len(set(ids)) != len(ids) or any(model not in PRODUCTS for model in ids):
        raise ValueError("Use distinct documented candidate products; the six-product cap applies to selection")
    if len(config["models"]) > 7 or not set(config["models"]).issubset(ids):
        raise ValueError("Approved models must be a subset of tested candidates")
    if len(set(config["models"])) != len(config["models"]):
        raise ValueError("Approved model IDs must be unique")
    # ICON Seamless is an explicitly requested extra product, not a new model family.
    comparison_models = [model for model in config["models"] if model != "icon_seamless"]
    if len({PRODUCTS[model]["family"] for model in comparison_models}) != len(comparison_models):
        raise ValueError("Approved comparison forecasts must use distinct model families")
    if not set(config["historical_models"]).issubset(config["historical_candidate_models"]) or any(model not in HISTORICAL_PRODUCTS for model in config["historical_candidate_models"]):
        raise ValueError("Historical selections must be tested archive products")
    if len(config["historical_models"]) > 2 or len(set(config["historical_models"])) != len(config["historical_models"]):
        raise ValueError("Use at most two distinct approved historical products")
    if any(not 0 <= config[key] <= 100 for key in ("min_coverage_pct", "min_coverage_per_year_pct")):
        raise ValueError("Coverage thresholds must be between 0 and 100")
    if config["extended_leads_enabled"]:
        raise ValueError("Extended Single Runs extraction remains disabled")
    if config["fallback_chunk_days"] < 1 or min(config["quota"].values()) < 1:
        raise ValueError("Chunk length and quota budgets must be positive")
    for key, ceiling in {"minute": 480, "hour": 4000, "day": 8000, "month": 240000}.items():
        if config["quota"][key] > ceiling:
            raise ValueError("Conservative quotas may be reduced, not raised above the reviewed limits")


def acceptance(config, client, strict=True):
    if not all(config["variables"].get(variable) is True for variable in ("precipitation", "temperature_2m")):
        raise ValueError("Évora acceptance requires both core variables enabled; test single-variable toggles offline")
    core = dict(config, variables={"precipitation": True, "temperature_2m": True}, model_lead_days={})
    params = make_params(core, "ecmwf_ifs", EVORA, "2026-05-01", "2026-05-01")
    output = ROOT / "tests/output"
    payload, meta = client.fetch(params)
    save_json(output / "evora_acceptance.raw.json", payload)
    frame, checks = parse_response(payload, params)
    save_csv(output / "evora_acceptance.csv", frame, index=True)
    reference = (ROOT / "Test_Évora.csv").read_text(encoding="utf-8-sig")
    lines = reference.splitlines()
    position = next(i for i, line in enumerate(lines) if line.startswith("time,"))
    reference_frame = pd.read_csv(io.StringIO("\n".join(lines[position:])))
    schema = {re.sub(r" \([^)]*\)$", "", field) for field in reference_frame.columns}
    structural = schema == set(["time"] + list(frame.columns))
    checks.update({"reference_file": "Test_Évora.csv", "reference_schema_matches": structural,
                   "reference_rows": len(reference_frame), "numerical_reference_comparison": False,
                   "first_timestamp": frame.index[0].isoformat(), "last_timestamp": frame.index[-1].isoformat(),
                   "rows": len(frame), "columns_including_time": len(frame.columns) + 1})
    checks["passed"] = len(frame) == 24 and len(frame.columns) == 16 and structural and not frame.isna().any().any()
    meta.update({"validation": checks, "units": payload["hourly_units"],
                 "returned_coordinates": [payload["latitude"], payload["longitude"]], "elevation": payload["elevation"]})
    save_json(output / "evora_acceptance.metadata.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    if not structural or checks["absent_timestamps"] or checks["absent_fields"]:
        raise ValueError("Évora acceptance schema/time-axis failed; inspect saved metadata")
    if not checks["passed"] and strict:
        raise ValueError("Évora acceptance failed; inspect saved metadata before continuing")
    return frame


def run_tests(config, client, models=None, historical=False):
    """Screen full-period city coverage, then validate three catalogue stations for passes."""
    candidates = config["historical_candidate_models"] if historical else [model for group in config["candidate_models"].values() for model in group]
    models = models or candidates
    if len(models) != len(set(models)) or not set(models).issubset(candidates):
        raise ValueError("Test --models must contain distinct configured candidate IDs")
    prefix = "historical" if historical else "api"
    report = ROOT / f"reports/{prefix}_availability.csv"
    selection_path = ROOT / ("reports/historical_selection.json" if historical else "reports/model_selection.json")
    folder = PILOT_HISTORICAL if historical else PILOT_FORECAST
    rows, summaries = [], []
    if report.exists():
        previous = pd.read_csv(report, keep_default_na=False)
        if "dataset_type" in previous:
            rows = previous[~previous.model.isin(models)].to_dict("records")
    if selection_path.exists():
        previous_selection = read_json(selection_path)
        if previous_selection.get("elevation_policy") == "station_catalogue_when_available":
            summaries = [row for row in previous_selection["products"] if row["model"] not in models]
    locations = [EVORA] + pilot_stations(load_stations(config))
    for model in models:
        own_rows = []
        tested = 0
        for station in locations:
            try:
                frame, metadata = ensure_forecast(config, client, model, station, config["start_date"], config["end_date"], folder, historical)
                result = coverage_rows(frame, model, station, config, historical=historical)
            except (ValueError, RuntimeError) as exc:
                result = coverage_rows(pd.DataFrame(), model, station, config, "error", str(exc), historical)
                rows.extend(result)
                save_csv(report, pd.DataFrame(rows))
                raise  # Unknown API/schema failure remains unknown, not archive nulls.
            rows.extend(result)
            own_rows.extend(row for row in result if historical or row["lead"] > 0)
            tested += 1
            save_csv(report, pd.DataFrame(rows))
            if station is EVORA and any(row["status"] not in ("full", "eligible_partial") for row in own_rows):
                print(f"SCREEN FAILED: {model}; no further station requests for this ineligible period", flush=True)
                break
        statuses = {row["status"] for row in own_rows}
        summaries.append({"model": model, "category": "historical" if historical else category(config, model),
                          "family": HISTORICAL_PRODUCTS[model]["product_type"] if historical else PRODUCTS[model]["family"],
                          "required_lead_days": sorted({row["lead"] for row in own_rows}),
                          "pilot_locations_tested": tested,
                          "eligible": tested == len(locations) and statuses.issubset({"full", "eligible_partial"}),
                          "minimum_coverage_pct": min(row["coverage_pct"] for row in own_rows),
                          "minimum_year_coverage_pct": min(row[key] for row in own_rows for key in row if key.startswith("coverage_20")),
                          "statuses": sorted(statuses)})
        ranked = sorted([row for row in summaries if row["eligible"]],
                        key=lambda row: (row["minimum_year_coverage_pct"], row["minimum_coverage_pct"]), reverse=True)
        recommended, families = [], set()
        for row in ranked:
            if row["family"] not in families:
                recommended.append(row["model"])
                families.add(row["family"])
        target = 2 if historical else config["target_forecast_models"]
        save_json(selection_path, {"bulk_approved": False, "dataset_type": "historical" if historical else "forecast",
                  "target_models": target, "elevation_policy": "station_catalogue_when_available",
                  "source_time_convention": config["snirh_time_convention"],
                  "start_date": config["start_date"], "end_date": config["end_date"],
                  "threshold_overall_pct": config["min_coverage_pct"], "threshold_year_pct": config["min_coverage_per_year_pct"],
                  "model_lead_days": {} if historical else config.get("model_lead_days", {}),
                  "products": summaries, "recommended_models": recommended[:target],
                  "target_met": len(recommended) >= target,
                  "fewer_forecast_families_accepted_by_user": config["accept_partial_forecast_portfolio"] if not historical else None,
                  "pilot_attempts_this_run": len(client.attempts),
                  "estimated_equivalent_calls_this_run": sum(entry["estimated_equivalent_calls"] for entry in client.attempts)})
    print(json.dumps(summaries, indent=2), flush=True)


def production(config, client, models, historical=False):
    approved = config["historical_models"] if historical else config["models"]
    if not models or not set(models).issubset(approved):
        key = "historical_models" if historical else "models"
        raise ValueError(f"Production blocked: explicitly approve/populate config.{key} with validated IDs first")
    if len(set(models)) != len(models):
        raise ValueError("Requested model IDs must be unique")
    selection = read_json(ROOT / ("reports/historical_selection.json" if historical else "reports/model_selection.json"))
    eligible = set(selection["recommended_models"])
    # Permit the additional ICON product only after its own complete pilot passes.
    eligible.update(row["model"] for row in selection.get("products", [])
                    if row.get("model") == "icon_seamless" and row.get("eligible") is True)
    if not set(models).issubset(eligible):
        raise ValueError("Selected product failed or has not completed pilot eligibility")
    availability = pd.read_csv(ROOT / ("reports/historical_availability.csv" if historical else "reports/api_availability.csv"))
    pilot_ids = {str(station["uid"]) for station in [EVORA] + pilot_stations(load_stations(config))}
    for model in models:
        enabled = set(enabled_fields(config, historical, model))
        tested = availability[(availability.model == model) & ((availability.lead >= 0) if historical else (availability.lead > 0))]
        required = {field for field in enabled if historical or split_field(field)[1] > 0}
        tested = tested[tested.field.isin(required)]
        expected_pairs = {(uid, field) for uid in pilot_ids for field in required}
        actual_pairs = set(zip(tested.station.astype(str), tested.field))
        if actual_pairs != expected_pairs or len(tested) != len(expected_pairs) or not (tested.start_date == config["start_date"]).all() or not (tested.end_date == config["end_date"]).all():
            raise ValueError("Configuration changed: rerun pilot tests for enabled fields/period")
        if not tested.status.isin(["full", "eligible_partial"]).all() or tested.coverage_pct.isna().any():
            raise ValueError("Pilot has failed, incomplete or unknown coverage; repeat diagnostics before production")
        year_columns = [f"coverage_{year}_pct" for year in range(pd.Timestamp(config["start_date"]).year, pd.Timestamp(config["end_date"]).year + 1)]
        yearly = tested.reindex(columns=year_columns).apply(pd.to_numeric, errors="coerce")
        if yearly.isna().any().any() or ((yearly < 0) | (yearly > 100)).any().any():
            raise ValueError("Pilot yearly coverage is missing or invalid; repeat diagnostics before production")
        for station in [EVORA] + pilot_stations(load_stations(config)):
            observed = tested[tested.station.astype(str) == str(station["uid"])]
            elevation = station_elevation(station)
            if "elevation_policy" not in observed or not (observed.elevation_policy == ("station_catalogue" if elevation is not None else "api_dem")).all():
                raise ValueError("Station altitude policy changed: repeat the pilot before production")
            if "requested_elevation" not in observed or (elevation is None and observed.requested_elevation.notna().any()) or (elevation is not None and (observed.requested_elevation.isna().any() or not (observed.requested_elevation == elevation).all())):
                raise ValueError("Station altitude changed: repeat the pilot before production")
            if any(column not in observed or not (observed[column] == float(station[column])).all() for column in ("latitude", "longitude")):
                raise ValueError("Pilot coordinates changed: repeat the pilot before production")
        if tested.coverage_pct.min() < config["min_coverage_pct"] or (yearly.min() < config["min_coverage_per_year_pct"]).any():
            raise ValueError("Current thresholds are not met by pilot results")
    # Each task writes one independent station/product checkpoint.
    def extract_station(job):
        model, station = job
        target = ROOT / ("data/open_meteo/historical" if historical else "data/open_meteo/forecast")
        # Reuse pilot checkpoints only after validating their identity via ensure_forecast.
        pilot = (PILOT_HISTORICAL if historical else PILOT_FORECAST) / model
        if (pilot / f"{station['uid']}.csv").exists() and not (target / model / f"{station['uid']}.metadata.json").exists() and not (target / model / f"{station['uid']}.pending.json").exists():
            frame, metadata = ensure_forecast(config, client, model, station, config["start_date"], config["end_date"], pilot.parent, historical)
            save_checkpoint(target / model / f"{station['uid']}.csv", frame, metadata)
        frame, metadata = ensure_forecast(config, client, model, station, config["start_date"], config["end_date"], target, historical)
        return coverage_rows(frame, model, station, config, historical=historical)
    def extract(job):
        try:
            return extract_station(job)
        except (RuntimeError, ValueError) as exc:
            if isinstance(client, Client) and client.stopped.is_set():
                raise  # Stop the command after exhausted 429 retries; cancel its queued stations.
            model, station = job
            message = f"FAILED {model}/{station['uid']}: {exc}"
            if isinstance(client, Client):
                client.message(message, file=sys.stderr)
            else:
                print(message, file=sys.stderr, flush=True)
            return coverage_rows(pd.DataFrame(), model, station, config, "error", str(exc), historical)
    jobs = [(model, station) for model in models for station in load_stations(config)]
    rows = []
    path = ROOT / ("reports/historical_data_quality.csv" if historical else "reports/data_quality.csv")
    if path.exists():
        rows = pd.read_csv(path, keep_default_na=False).to_dict("records")
    workers = 1 if getattr(client, "quota_mode", "local") == "server" else config["max_workers"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        try:
            for job in jobs:
                futures.append(pool.submit(extract, job))
            for future in futures:
                # Finite waits let Windows deliver Ctrl+C while workers wait for quota.
                while not future.done():
                    wait([future], timeout=0.5)
                result = future.result()
                keys = {(row["model"], str(row["station"])) for row in result}
                rows = [row for row in rows if (row["model"], str(row["station"])) not in keys] + result
                save_csv(path, pd.DataFrame(rows))
        except BaseException:
            client.stopped.set()  # Set before executor shutdown, including during quota waits.
            for future in futures:
                future.cancel()  # Queued stations must not prolong shutdown.
            raise
    failed = [row for row in rows if row["model"] in models
              and row["field"] in enabled_fields(config, historical, row["model"])
              and (historical or row["lead"] > 0) and row["status"] not in ("full", "eligible_partial")]
    print(f"Quality report: {len(failed)} core field/location checks failed eligibility; inspect {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="dry-run", choices=["dry-run", "acceptance", "test", "extract", "historical-test", "extract-historical"])
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--models", help="Approved subset, comma separated; each model resumes independently")
    parser.add_argument("--quota-mode", choices=["local", "server"], default="local",
                        help="local: conservative budgets; server: sequential extraction using server quota feedback")
    args = parser.parse_args()
    config = read_json(args.config)
    validate_config(config)
    if args.command == "dry-run":
        stations = load_stations(config)
        params = make_params(config, "ecmwf_ifs", EVORA, config["start_date"], config["end_date"])
        candidate_costs = {model: weighted_cost(make_params(config, model, EVORA, config["start_date"], config["end_date"]))
                           for group in config["candidate_models"].values() for model in group}
        print(json.dumps({"network_requests": 0, "catalogue_stations": len(stations), "hours": len(expected_index(config["start_date"], config["end_date"])),
                          "quota_mode": args.quota_mode, "effective_workers": 1 if args.quota_mode == "server" else config["max_workers"],
                          "fields": enabled_fields(config), "approved_models": config["models"],
                          "candidate_forecast_fields": {model: enabled_fields(config, model=model)
                              for group in config["candidate_models"].values() for model in group},
                          "historical_fields": enabled_fields(config, True), "approved_historical_models": config["historical_models"],
                          "estimated_cost_per_full_request": weighted_cost(params),
                          "estimated_calls_per_candidate_request": candidate_costs,
                          "approved_forecast_bulk_estimated_calls": len(stations) * sum(candidate_costs[model] for model in config["models"]),
                          "pilot_stations": pilot_stations(stations)}, ensure_ascii=False, indent=2))
        return
    with process_lock(ROOT / "logs/extractor.lock"):
        client = Client(config, quota_mode=args.quota_mode)
        try:
            if args.quota_mode == "server":
                client.message("Server quota mode: one worker; local caps disabled; server cooldowns and checkpoints retained.")
            if args.command == "acceptance":
                acceptance(config, client)
            elif args.command == "test":
                run_tests(config, client, args.models.split(",") if args.models else None)
            elif args.command == "historical-test":
                run_tests(config, client, args.models.split(",") if args.models else None, historical=True)
            else:
                historical = args.command == "extract-historical"
                production(config, client, args.models.split(",") if args.models else config["historical_models" if historical else "models"], historical)
        except BaseException:
            client.stopped.set()
            raise


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Saved model/station checkpoints and quota usage are retained.", file=sys.stderr)
        sys.exit(130)
