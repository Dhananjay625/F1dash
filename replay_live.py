"""
replay_live.py — Replay historical F1 telemetry as a live-timing feed.

Reads a telemetry CSV (produced by build_session_csv.py) and emits JSON events
to a text file that live_dashboard.py tails in real time.

Supported event categories emitted:
  • SessionInfo      — emitted once at startup from CSV metadata columns
  • DriverList       — emitted once at startup with driver identity data
  • PositionEstimate — emitted per row (enriched with speed, gear, tyre, etc.)
  • CarData          — emitted alongside PositionEstimate (car telemetry channels)
  • TimingData       — emitted on lap change and/or pit events
  • TimingAppData    — emitted on lap change when compound/tyre-life info exists
  • WeatherData      — emitted periodically (~every 30 s replay-time) if weather.csv present
  • RaceControlMessages — emitted once at startup if race_control.csv present

Usage:
    python replay_live.py --help
    python replay_live.py --speed 50 --track-csv telemetry.csv --loop
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Environment variable defaults (override with CLI flags)
# ---------------------------------------------------------------------------
TRACK_CSV = os.environ.get("TRACK_CSV", "telemetry.csv")
LIVE_FILE = os.environ.get("LIVE_FILE", "live_timing.txt")

# How many seconds of *replay time* between WeatherData emissions
WEATHER_EMIT_INTERVAL_S = 30.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_seconds(value) -> float | None:
    """Convert a timedelta, '0 days HH:MM:SS.fff', or numeric string to float seconds."""
    if value is None:
        return None
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    text = str(value).strip()
    if text.startswith("0 days "):
        text = text.replace("0 days ", "", 1)
    parts = text.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        return float(text)
    except (ValueError, TypeError):
        return None


def safe_float(value) -> float | None:
    """Return float or None; never raises."""
    if value is None:
        return None
    try:
        v = float(value)
        import math
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def safe_int(value) -> int | None:
    """Return int or None; never raises."""
    f = safe_float(value)
    return None if f is None else int(f)


def col(row, name, default=None):
    """Safely retrieve a named attribute from a namedtuple row, returning default if absent."""
    try:
        v = getattr(row, name)
        if pd.isna(v):
            return default
        return v
    except (AttributeError, TypeError, ValueError):
        return default


def append_event(output_file: str, category: str, payload) -> None:
    """Append a JSON-encoded [category, payload, unix_timestamp] line to output_file."""
    msg = [category, payload, time.time()]
    with open(output_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(msg, default=str) + "\n")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_telemetry(track_csv: str) -> tuple[pd.DataFrame, set[str]]:
    """
    Load and normalise the telemetry CSV.

    Returns (DataFrame, column_set).  Columns that do not exist in the CSV are
    simply absent — callers must guard with `col()` or membership checks.
    """
    track = pd.read_csv(track_csv, low_memory=False)
    available_cols: set[str] = set(track.columns)

    # --- Mandatory columns ------------------------------------------------
    required = {"Driver", "LapNumber", "Distance", "X", "Y"}
    missing = required - available_cols
    if missing:
        raise ValueError(
            f"telemetry CSV is missing required columns: {', '.join(sorted(missing))}"
        )

    # --- Coerce numerics --------------------------------------------------
    numeric_cols = [
        "LapNumber", "Distance", "X", "Y", "Speed", "Throttle", "Brake",
        "RPM", "nGear", "DRS", "DistanceToDriverAhead", "TyreLife",
        "OfficialPosition", "SessionPart",
    ]
    for c in numeric_cols:
        if c in available_cols:
            track[c] = pd.to_numeric(track[c], errors="coerce")

    # --- Boolean coerce for Brake -----------------------------------------
    # FastF1 returns Brake as bool; after read_csv it may be string "True"/"False"
    if "Brake" in available_cols:
        track["Brake"] = track["Brake"].map(
            lambda v: True if str(v).strip().lower() in ("true", "1") else (
                False if str(v).strip().lower() in ("false", "0") else v
            )
        )
        track["Brake"] = pd.to_numeric(track["Brake"], errors="coerce")

    # --- Time / Date ------------------------------------------------------
    if "Time" in available_cols:
        track["TimeSeconds"] = track["Time"].apply(parse_seconds)
    else:
        track["TimeSeconds"] = None

    if "Date" in available_cols:
        track["Date"] = pd.to_datetime(track["Date"], errors="coerce")
    else:
        raise ValueError("telemetry CSV must contain a 'Date' column.")

    # Drop rows without anchor columns
    drop_subset = ["Driver", "LapNumber", "Distance", "Date"]
    track = track.dropna(subset=drop_subset).copy()
    track["LapNumber"] = track["LapNumber"].astype(int)

    # Sort chronologically
    sort_cols = ["Date"]
    if "TimeSeconds" in track.columns and track["TimeSeconds"].notna().any():
        sort_cols = ["Date", "Driver", "LapNumber", "TimeSeconds"]
    track = track.sort_values(sort_cols).reset_index(drop=True)

    return track, available_cols


def build_reference_lookup(track: pd.DataFrame) -> dict[str, float]:
    """
    For each driver, find the best full-lap elapsed time from completed laps
    (those where the max Distance is > 1 000 m).  Used as `ReferenceLapTime`.
    """
    if "TimeSeconds" not in track.columns or track["TimeSeconds"].isna().all():
        return {}

    lap_summary = (
        track.groupby(["Driver", "LapNumber"], as_index=False)
        .agg(last_lap_time=("TimeSeconds", "max"), lap_distance=("Distance", "max"))
    )
    valid = lap_summary[lap_summary["lap_distance"] > 1000].copy()
    best = (
        valid.sort_values(["Driver", "last_lap_time"], ascending=[True, True], na_position="last")
        .groupby("Driver", as_index=False)
        .first()
    )
    return {
        row["Driver"]: float(row["last_lap_time"])
        for _, row in best.iterrows()
        if pd.notna(row["last_lap_time"])
    }


def build_lap_distance_lookup(track: pd.DataFrame) -> dict[tuple[str, int], float]:
    """Map (driver, lap_number) -> max Distance on that lap (used to normalise progress)."""
    lap_summary = (
        track.groupby(["Driver", "LapNumber"], as_index=False)
        .agg(lap_distance=("Distance", "max"))
    )
    return {
        (row["Driver"], int(row["LapNumber"])): float(row["lap_distance"])
        for _, row in lap_summary.iterrows()
        if pd.notna(row["lap_distance"])
    }


def build_driver_info(track: pd.DataFrame, available_cols: set[str]) -> dict[str, dict]:
    """
    Return a dict keyed by driver TLA with identity fields suitable for DriverList.
    Uses RacingNumber (DriverNumber) as the inner key so the dashboard can cross-reference.
    """
    id_cols = [c for c in ["Driver", "DriverNumber", "Team", "BroadcastName", "FullName"] if c in available_cols]
    deduped = track[id_cols].drop_duplicates(subset=["Driver"]).dropna(subset=["Driver"])

    result: dict[str, dict] = {}
    for _, row in deduped.iterrows():
        drv = str(row["Driver"])
        racing_num = str(int(row["DriverNumber"])) if "DriverNumber" in id_cols and pd.notna(row.get("DriverNumber")) else drv
        entry = {
            "Tla": drv,
            "Abbreviation": drv,
            "RacingNumber": racing_num,
            "TeamName": row.get("Team") if "Team" in id_cols and pd.notna(row.get("Team")) else None,
            "BroadcastName": row.get("BroadcastName") if "BroadcastName" in id_cols and pd.notna(row.get("BroadcastName")) else None,
            "FullName": row.get("FullName") if "FullName" in id_cols and pd.notna(row.get("FullName")) else None,
        }
        # Also store under the racing number so the dashboard can look it up both ways
        result[racing_num] = entry
    return result


def build_session_info(track: pd.DataFrame, available_cols: set[str]) -> dict | None:
    """
    Build a SessionInfo payload from metadata columns baked into the CSV.
    Returns None if no metadata columns are present.
    """
    meta_cols = ["Year", "EventName", "SessionName", "SessionDate"]
    if not any(c in available_cols for c in meta_cols):
        return None

    first = track.iloc[0]

    def _get(col_name):
        if col_name not in available_cols:
            return None
        v = first.get(col_name)
        return None if pd.isna(v) else str(v)

    year = _get("Year")
    event_name = _get("EventName")
    session_name = _get("SessionName")
    session_date = _get("SessionDate")

    if not any([year, event_name, session_name]):
        return None

    meeting_name = event_name or f"{year} Grand Prix"

    return {
        "StartDate": session_date,
        "Name": session_name or "Race",
        "Type": session_name or "Race",
        "Meeting": {
            "Name": meeting_name,
            "OfficialName": meeting_name,
            "Country": {"Name": ""},
            "Circuit": {"ShortName": ""},
        },
        "ArchiveStatus": {"Status": "Complete"},
    }


# ---------------------------------------------------------------------------
# Auxiliary file loaders
# ---------------------------------------------------------------------------

def load_weather(csv_dir: Path) -> pd.DataFrame | None:
    """Load weather.csv from the same directory as the telemetry CSV, if it exists."""
    path = csv_dir / "weather.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, low_memory=False)
        # Normalise the time column to seconds
        time_col = None
        for candidate in ("Time", "SessionTime", "TimeSeconds"):
            if candidate in df.columns:
                time_col = candidate
                break
        if time_col is None:
            return None
        df["_WeatherSeconds"] = df[time_col].apply(parse_seconds)
        df = df.dropna(subset=["_WeatherSeconds"]).sort_values("_WeatherSeconds")
        return df.reset_index(drop=True)
    except Exception as exc:
        print(f"[replay] Warning: could not load weather.csv: {exc}")
        return None


def load_race_control(csv_dir: Path) -> list[dict] | None:
    """Load race_control.csv and return a list of message dicts, or None."""
    path = csv_dir / "race_control.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, low_memory=False)
        messages = []
        for _, row in df.iterrows():
            msg: dict = {}
            for col_name in ("Message", "Category", "Status", "Flag", "Utc"):
                if col_name in df.columns and pd.notna(row.get(col_name)):
                    msg[col_name] = str(row[col_name])
            if msg:
                messages.append(msg)
        return messages or None
    except Exception as exc:
        print(f"[replay] Warning: could not load race_control.csv: {exc}")
        return None


def interpolate_weather(weather_df: pd.DataFrame, target_seconds: float) -> dict | None:
    """Return the nearest weather row at or before target_seconds, as a dict."""
    if weather_df is None or weather_df.empty:
        return None
    idx = weather_df["_WeatherSeconds"].searchsorted(target_seconds, side="right") - 1
    idx = max(0, min(idx, len(weather_df) - 1))
    row = weather_df.iloc[idx]

    def _w(col_name):
        if col_name not in weather_df.columns:
            return None
        v = row.get(col_name)
        return None if pd.isna(v) else v

    return {
        "AirTemp": _w("AirTemp"),
        "TrackTemp": _w("TrackTemp"),
        "Humidity": _w("Humidity"),
        "Pressure": _w("Pressure"),
        "WindDirection": _w("WindDirection"),
        "WindSpeed": _w("WindSpeed"),
        "Rainfall": bool(_w("Rainfall")) if _w("Rainfall") is not None else False,
    }


# ---------------------------------------------------------------------------
# Sector-time helpers
# ---------------------------------------------------------------------------

def _format_sector_time(seconds: float | None) -> str | None:
    """Format a sector time float as 'MM:SS.mmm' string, or None."""
    if seconds is None:
        return None
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    if minutes:
        return f"{minutes}:{remainder:06.3f}"
    return f"{remainder:.3f}"


# ---------------------------------------------------------------------------
# Core replay loop
# ---------------------------------------------------------------------------

def emit_startup_events(
    output_file: str,
    track: pd.DataFrame,
    available_cols: set[str],
    driver_info: dict,
    race_control_messages: list[dict] | None,
    emit_rc: bool,
) -> None:
    """Emit one-time startup events: SessionInfo, DriverList, RaceControlMessages."""

    # SessionInfo
    session_info = build_session_info(track, available_cols)
    if session_info:
        append_event(output_file, "SessionInfo", session_info)
        print(f"[replay] Emitted SessionInfo: {session_info.get('Meeting', {}).get('Name')} / {session_info.get('Name')}")

    # DriverList — keyed by racing number (dashboard expects that format)
    if driver_info:
        append_event(output_file, "DriverList", driver_info)
        print(f"[replay] Emitted DriverList with {len(driver_info)} entries")

    # RaceControlMessages (full history dump at startup)
    if emit_rc and race_control_messages:
        append_event(output_file, "RaceControlMessages", {"Messages": race_control_messages})
        print(f"[replay] Emitted {len(race_control_messages)} race control messages")


def replay(
    track: pd.DataFrame,
    available_cols: set[str],
    reference_lookup: dict[str, float],
    lap_distance_lookup: dict[tuple[str, int], float],
    driver_info: dict,
    output_file: str,
    speed: float,
    weather_df: pd.DataFrame | None,
    emit_weather: bool,
    race_control_messages: list[dict] | None,
    emit_rc: bool,
) -> None:
    """
    Main replay loop.

    Iterates over every row of `track` in chronological order, sleeping
    `(row_interval / speed)` seconds between rows to simulate real-time playback.
    """

    # Truncate output file and write startup events
    with open(output_file, "w", encoding="utf-8") as fh:
        fh.write("")

    emit_startup_events(output_file, track, available_cols, driver_info, race_control_messages, emit_rc)

    # Replay state
    last_seen_lap: dict[str, int] = {}         # driver -> last emitted lap
    last_lap_lookup: dict[str, float] = {}     # driver -> last completed lap time (s)
    last_sector_times: dict[str, dict] = {}    # driver -> {1: s1, 2: s2, 3: s3}
    last_compound: dict[str, str] = {}         # driver -> tyre compound
    last_tyre_life: dict[str, int] = {}        # driver -> tyre life (laps)
    last_position: dict[str, int] = {}         # driver -> position
    in_pit: dict[str, bool] = {}               # driver -> currently in pit?

    # Weather tracking — use actual event timestamps (not per-lap TimeSeconds,
    # which resets each lap) to measure how far into the session we are.
    first_event_wall_ts: float | None = None
    last_weather_emit_session_s: float = -WEATHER_EMIT_INTERVAL_S  # force emit at t=0

    # The first Date value in the dataset (wall-clock anchor)
    previous_wall_ts: float | None = None

    print(f"[replay] Starting replay at {speed}x speed over {len(track)} rows …")

    for row in track.itertuples(index=False):
        # ----------------------------------------------------------------
        # Timing: sleep to simulate wall-clock pacing
        # ----------------------------------------------------------------
        row_date = row.Date  # already parsed datetime
        event_wall_ts: float = row_date.timestamp()

        if previous_wall_ts is not None:
            gap = (event_wall_ts - previous_wall_ts) / speed
            if gap > 0:
                time.sleep(gap)
        previous_wall_ts = event_wall_ts

        # ----------------------------------------------------------------
        # Extract fields (graceful degradation for missing columns)
        # ----------------------------------------------------------------
        driver = str(row.Driver)
        lap_number = int(row.LapNumber)
        distance = float(row.Distance)

        elapsed = safe_float(col(row, "TimeSeconds")) or 0.0
        speed_val = safe_float(col(row, "Speed"))
        throttle = safe_float(col(row, "Throttle"))
        brake = safe_float(col(row, "Brake"))
        rpm = safe_float(col(row, "RPM"))
        gear = safe_int(col(row, "nGear"))
        drs = safe_int(col(row, "DRS"))
        x_pos = safe_float(col(row, "X"))
        y_pos = safe_float(col(row, "Y"))
        z_pos = safe_float(col(row, "Z"))
        compound = col(row, "Compound")
        tyre_life = safe_int(col(row, "TyreLife"))
        dist_to_ahead = safe_float(col(row, "DistanceToDriverAhead"))
        position = safe_int(col(row, "OfficialPosition"))
        team = col(row, "Team")

        # Sector times — prefer the pre-computed *Seconds columns, fall back to
        # parsing the timedelta string, then to the short aliases (S1/S2/S3).
        s1 = (safe_float(col(row, "Sector1TimeSeconds"))
              or parse_seconds(col(row, "Sector1Time"))
              or safe_float(col(row, "S1")))
        s2 = (safe_float(col(row, "Sector2TimeSeconds"))
              or parse_seconds(col(row, "Sector2Time"))
              or safe_float(col(row, "S2")))
        s3 = (safe_float(col(row, "Sector3TimeSeconds"))
              or parse_seconds(col(row, "Sector3Time"))
              or safe_float(col(row, "S3")))

        # Pit flags
        pit_in = safe_float(col(row, "PitInTime"))
        pit_out = safe_float(col(row, "PitOutTime"))

        # ----------------------------------------------------------------
        # Progress & reference
        # ----------------------------------------------------------------
        lap_max_dist = lap_distance_lookup.get((driver, lap_number), distance)
        if not lap_max_dist or lap_max_dist <= 0:
            lap_max_dist = max(distance, 1.0)
        progress = max(0.0, min(distance / lap_max_dist, 1.0))
        reference_lap_time = reference_lookup.get(driver)

        # ----------------------------------------------------------------
        # Session-relative seconds (for weather scheduling)
        # Use raw event wall-clock timestamps so this is monotonically
        # increasing even as per-lap TimeSeconds resets each lap.
        # ----------------------------------------------------------------
        if first_event_wall_ts is None:
            first_event_wall_ts = event_wall_ts
        session_elapsed = event_wall_ts - first_event_wall_ts

        # ----------------------------------------------------------------
        # Lap-change events: TimingData + TimingAppData
        # ----------------------------------------------------------------
        if last_seen_lap.get(driver) != lap_number:
            # Build sector times payload
            sector_payload: dict = {}
            drv_sectors = last_sector_times.get(driver, {})
            if drv_sectors.get(1) is not None:
                sector_payload["0"] = {"Value": _format_sector_time(drv_sectors[1])}
            if drv_sectors.get(2) is not None:
                sector_payload["1"] = {"Value": _format_sector_time(drv_sectors[2])}
            if drv_sectors.get(3) is not None:
                sector_payload["2"] = {"Value": _format_sector_time(drv_sectors[3])}

            # Update stored sector times from this row if present
            if s1 is not None:
                last_sector_times.setdefault(driver, {})[1] = s1
            if s2 is not None:
                last_sector_times.setdefault(driver, {})[2] = s2
            if s3 is not None:
                last_sector_times.setdefault(driver, {})[3] = s3

            timing_line: dict = {
                "Tla": driver,
                "NumberOfLaps": lap_number,
                "LastLapTime": {"Value": last_lap_lookup.get(driver)},
            }
            if sector_payload:
                timing_line["Sectors"] = sector_payload
            if position is not None:
                timing_line["Position"] = position
                last_position[driver] = position
            elif driver in last_position:
                timing_line["Position"] = last_position[driver]

            # Pit flag
            if pit_in is not None:
                timing_line["InPit"] = True
                in_pit[driver] = True
            if pit_out is not None:
                timing_line["InPit"] = False
                in_pit[driver] = False
            elif in_pit.get(driver):
                timing_line["InPit"] = True

            append_event(output_file, "TimingData", {"Lines": {driver: timing_line}})

            # TimingAppData — tyre compound/life
            if compound and compound != last_compound.get(driver):
                last_compound[driver] = str(compound)
                stint_entry: dict = {"Compound": str(compound)}
                if tyre_life is not None:
                    stint_entry["TotalLaps"] = tyre_life
                append_event(
                    output_file,
                    "TimingAppData",
                    {"Lines": {driver: {"Stints": [stint_entry]}}},
                )
                last_tyre_life[driver] = tyre_life or 0
            elif tyre_life is not None and tyre_life != last_tyre_life.get(driver):
                # Update tyre life even without compound change
                last_tyre_life[driver] = tyre_life
                existing_compound = last_compound.get(driver) or compound
                if existing_compound:
                    stint_entry = {"Compound": str(existing_compound), "TotalLaps": tyre_life}
                    append_event(
                        output_file,
                        "TimingAppData",
                        {"Lines": {driver: {"Stints": [stint_entry]}}},
                    )

            last_seen_lap[driver] = lap_number

        # ----------------------------------------------------------------
        # PositionEstimate (every row)
        # ----------------------------------------------------------------
        pe_line: dict = {
            "LapNumber": lap_number,
            "Distance": distance,
            "Progress": progress,
            "Elapsed": elapsed,
            "ReferenceLapTime": reference_lap_time,
            "LastLapTime": last_lap_lookup.get(driver),
            "Team": team,
        }

        # Optionally enriched fields (None if column absent)
        if position is not None:
            pe_line["Position"] = position
        elif driver in last_position:
            pe_line["Position"] = last_position[driver]

        if speed_val is not None:
            pe_line["Speed"] = speed_val
        if throttle is not None:
            pe_line["Throttle"] = throttle
        if brake is not None:
            pe_line["Brake"] = brake
        if rpm is not None:
            pe_line["RPM"] = rpm
        if gear is not None:
            pe_line["Gear"] = gear
        if drs is not None:
            pe_line["DRS"] = drs
        if x_pos is not None:
            pe_line["X"] = x_pos
        if y_pos is not None:
            pe_line["Y"] = y_pos
        if z_pos is not None:
            pe_line["Z"] = z_pos
        if compound:
            pe_line["Compound"] = str(compound)
        if tyre_life is not None:
            pe_line["TyreLife"] = tyre_life
        if dist_to_ahead is not None:
            pe_line["DistanceToDriverAhead"] = dist_to_ahead

        # Sector times on the current row (if fresh data available)
        drv_sectors = last_sector_times.get(driver, {})
        if drv_sectors.get(1) is not None:
            pe_line["Sector1Time"] = _format_sector_time(drv_sectors[1])
        if drv_sectors.get(2) is not None:
            pe_line["Sector2Time"] = _format_sector_time(drv_sectors[2])
        if drv_sectors.get(3) is not None:
            pe_line["Sector3Time"] = _format_sector_time(drv_sectors[3])

        append_event(output_file, "PositionEstimate", {"Lines": {driver: pe_line}})

        # ----------------------------------------------------------------
        # CarData (new category — raw car telemetry channels)
        # ----------------------------------------------------------------
        car_line: dict = {}
        if speed_val is not None:
            car_line["Speed"] = speed_val
        if throttle is not None:
            car_line["Throttle"] = throttle
        if brake is not None:
            car_line["Brake"] = brake
        if rpm is not None:
            car_line["RPM"] = rpm
        if gear is not None:
            car_line["Gear"] = gear
        if drs is not None:
            car_line["DRS"] = drs

        if car_line:
            append_event(output_file, "CarData", {"Lines": {driver: car_line}})

        # ----------------------------------------------------------------
        # Lap completion — update last_lap_lookup when driver finishes a lap
        # ----------------------------------------------------------------
        if progress >= 0.99 and elapsed > 0:
            last_lap_lookup[driver] = elapsed

        # ----------------------------------------------------------------
        # Weather — emit periodically by replay-session-time
        # ----------------------------------------------------------------
        if emit_weather and weather_df is not None:
            if session_elapsed - last_weather_emit_session_s >= WEATHER_EMIT_INTERVAL_S:
                weather_payload = interpolate_weather(weather_df, elapsed)
                if weather_payload:
                    append_event(output_file, "WeatherData", weather_payload)
                last_weather_emit_session_s = session_elapsed

    print("[replay] Replay loop finished.")


# ---------------------------------------------------------------------------
# Outer control: loop / single pass
# ---------------------------------------------------------------------------

def replay_forever(
    track: pd.DataFrame,
    available_cols: set[str],
    reference_lookup: dict[str, float],
    lap_distance_lookup: dict[tuple[str, int], float],
    driver_info: dict,
    output_file: str,
    speed: float,
    loop_forever: bool,
    weather_df: pd.DataFrame | None,
    emit_weather: bool,
    race_control_messages: list[dict] | None,
    emit_rc: bool,
) -> None:
    """Run replay() once (or in an infinite loop if loop_forever=True)."""
    while True:
        replay(
            track=track,
            available_cols=available_cols,
            reference_lookup=reference_lookup,
            lap_distance_lookup=lap_distance_lookup,
            driver_info=driver_info,
            output_file=output_file,
            speed=speed,
            weather_df=weather_df,
            emit_weather=emit_weather,
            race_control_messages=race_control_messages,
            emit_rc=emit_rc,
        )
        if not loop_forever:
            break
        print("[replay] Looping …")
        time.sleep(1.0)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay historical F1 telemetry as a live-timing feed.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python replay_live.py --speed 50                      # fast replay for testing
  python replay_live.py --speed 1 --loop                # real-time, loops forever
  python replay_live.py --track-csv /data/telemetry.csv --no-weather
        """,
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=50.0,
        help="Replay speed multiplier (default: 50.0).  50x is good for testing; 1x is real-time.",
    )
    parser.add_argument(
        "--track-csv",
        default=TRACK_CSV,
        help=f"Path to the telemetry CSV (default: {TRACK_CSV}).",
    )
    parser.add_argument(
        "--output",
        default=LIVE_FILE,
        help=f"Output live-timing file (default: {LIVE_FILE}).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Restart the replay automatically when it reaches the end.",
    )
    parser.add_argument(
        "--no-weather",
        action="store_true",
        help="Skip emitting WeatherData events even if weather.csv exists alongside the CSV.",
    )
    parser.add_argument(
        "--no-rc",
        action="store_true",
        help="Skip emitting RaceControlMessages even if race_control.csv exists.",
    )
    args = parser.parse_args()

    csv_path = Path(args.track_csv).resolve()
    if not csv_path.exists():
        raise SystemExit(f"[replay] ERROR: telemetry CSV not found: {csv_path}")

    csv_dir = csv_path.parent

    print(f"[replay] Loading telemetry from: {csv_path}")
    track, available_cols = load_telemetry(str(csv_path))
    print(f"[replay] Loaded {len(track):,} rows, {len(available_cols)} columns: {sorted(available_cols)}")

    reference_lookup = build_reference_lookup(track)
    lap_distance_lookup = build_lap_distance_lookup(track)
    driver_info = build_driver_info(track, available_cols)

    # Auxiliary files
    weather_df = None if args.no_weather else load_weather(csv_dir)
    if weather_df is not None:
        print(f"[replay] Loaded weather.csv ({len(weather_df)} rows)")
    elif not args.no_weather:
        print("[replay] No weather.csv found — WeatherData will not be emitted")

    race_control_messages = None if args.no_rc else load_race_control(csv_dir)
    if race_control_messages:
        print(f"[replay] Loaded race_control.csv ({len(race_control_messages)} messages)")
    elif not args.no_rc:
        print("[replay] No race_control.csv found — RaceControlMessages will not be emitted")

    print(
        f"[replay] Speed={args.speed}x | Output={args.output} | Loop={args.loop} | "
        f"Weather={'off' if args.no_weather else ('on' if weather_df is not None else 'no file')} | "
        f"RC={'off' if args.no_rc else ('on' if race_control_messages else 'no file')}"
    )

    replay_forever(
        track=track,
        available_cols=available_cols,
        reference_lookup=reference_lookup,
        lap_distance_lookup=lap_distance_lookup,
        driver_info=driver_info,
        output_file=args.output,
        speed=args.speed,
        loop_forever=args.loop,
        weather_df=weather_df,
        emit_weather=not args.no_weather,
        race_control_messages=race_control_messages,
        emit_rc=not args.no_rc,
    )


if __name__ == "__main__":
    main()
