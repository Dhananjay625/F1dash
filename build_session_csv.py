"""
build_session_csv.py
--------------------
Comprehensive FastF1 data pipeline that pulls every available data channel
for a given session and writes multiple CSV outputs.

Primary output : telemetry.csv  (or --output path)
Auxiliary outputs (same directory, unless --no-aux):
  weather.csv        – per-sample weather data
  race_control.csv   – race-control messages
  circuit.csv        – corner / marshal-sector / marshal-light geometry
  lap_summary.csv    – one row per driver per lap

Usage
-----
python build_session_csv.py --year 2025 --event Miami --session Q \\
    --output /tmp/telemetry.csv [--drivers VER,NOR] [--no-aux]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# FastF1 cache
# ---------------------------------------------------------------------------
_CACHE_DIR = Path(".fastf1_cache")


def _enable_cache() -> None:
    _CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(_CACHE_DIR))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch one FastF1 session and write comprehensive CSV outputs."
    )
    parser.add_argument("--year", type=int, required=True, help="Season year, e.g. 2025")
    parser.add_argument("--event", required=True, help="Event name or round number, e.g. Miami")
    parser.add_argument(
        "--session",
        required=True,
        help="Session code: R, Q, SQ, S, FP1, FP2, FP3",
    )
    parser.add_argument(
        "--output",
        default="telemetry.csv",
        help="Path for the primary telemetry CSV (default: telemetry.csv)",
    )
    parser.add_argument(
        "--no-aux",
        action="store_true",
        default=False,
        help="Skip writing auxiliary CSV files (weather, race_control, circuit, lap_summary)",
    )
    parser.add_argument(
        "--drivers",
        default="",
        help="Comma-separated driver abbreviations to include, e.g. VER,NOR (empty = all)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_td_seconds(value) -> float | None:
    """Convert a timedelta-like to float seconds; returns None on failure."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        if hasattr(value, "total_seconds"):
            return float(value.total_seconds())
        s = str(value).strip()
        if s.startswith("0 days "):
            s = s[len("0 days "):]
        parts = s.split(":")
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        return float(s)
    except Exception:
        return None


def _safe_td_string(value) -> str | None:
    """Return a clean string representation of a timedelta; None if unavailable."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _safe_scalar(value):
    """Return a Python scalar from a pandas/numpy scalar, or None."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


# ---------------------------------------------------------------------------
# Qualifying-part classification
# ---------------------------------------------------------------------------

def _classify_quali_parts(session) -> dict:
    """Return a {(driver_number_str, lap_number_float): "Q1"/"Q2"/"Q3"} mapping."""
    parts: dict = {}
    if str(session.name).lower() not in ("qualifying", "q"):
        return parts
    try:
        q1, q2, q3 = session.laps.split_qualifying_sessions()
    except Exception:
        return parts
    for label, lap_set in (("Q1", q1), ("Q2", q2), ("Q3", q3)):
        if lap_set is None or lap_set.empty:
            continue
        for lap in lap_set.itertuples():
            key = (str(lap.DriverNumber), float(lap.LapNumber))
            parts[key] = label
    return parts


# ---------------------------------------------------------------------------
# Results lookup
# ---------------------------------------------------------------------------

def _build_results_lookup(session) -> dict:
    """Return a {driver_abbreviation: {...}} dict from session.results."""
    lookup: dict = {}
    try:
        if session.results is None or session.results.empty:
            return lookup
    except Exception:
        return lookup

    for _, row in session.results.iterrows():
        abbr = row.get("Abbreviation")
        if not abbr:
            continue
        first = str(row.get("FirstName") or "").strip()
        last = str(row.get("LastName") or "").strip()
        full_name = f"{first} {last}".strip()
        lookup[abbr] = {
            "OfficialPosition": _safe_scalar(row.get("Position")),
            "GridPosition": _safe_scalar(row.get("GridPosition")),
            "DriverNumber": _safe_scalar(row.get("DriverNumber")),
            "BroadcastName": _safe_scalar(row.get("BroadcastName")),
            "FullName": full_name or None,
            "TeamName": _safe_scalar(row.get("TeamName")),
            "ClassifiedTime": _safe_td_string(row.get("Time")),
            "Status": _safe_scalar(row.get("Status")),
            "Q1": _safe_td_string(row.get("Q1")),
            "Q2": _safe_td_string(row.get("Q2")),
            "Q3": _safe_td_string(row.get("Q3")),
        }
    return lookup


def _build_qualifying_grid_lookup(year: int, event, driver_filter: list[str] | None = None) -> dict:
    """Fallback grid order from qualifying results when race results omit GridPosition."""
    lookup: dict = {}
    try:
        qualifying = fastf1.get_session(year, event, "Q")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            qualifying.load(telemetry=False, weather=False, messages=False)
        if qualifying.results is None or qualifying.results.empty:
            return lookup
        results = qualifying.results.copy()
        if driver_filter:
            results = results[results["Abbreviation"].isin(driver_filter)]
        for _, row in results.iterrows():
            abbr = row.get("Abbreviation")
            if not abbr:
                continue
            lookup[abbr] = {
                "GridPosition": _safe_scalar(row.get("Position")),
                "Q1": _safe_td_string(row.get("Q1")),
                "Q2": _safe_td_string(row.get("Q2")),
                "Q3": _safe_td_string(row.get("Q3")),
            }
    except Exception:
        return {}
    return lookup


# ---------------------------------------------------------------------------
# DistanceToDriverAhead computation
# ---------------------------------------------------------------------------

def _compute_distance_to_driver_ahead(frame: pd.DataFrame) -> pd.Series:
    """
    Vectorised computation of DistanceToDriverAhead.

    Strategy:
    1. Group all rows by their millisecond-bucket (Date rounded to 500 ms).
    2. Within each bucket, sort drivers by Distance descending.
    3. For each driver the gap is: distance_of_next_driver_in_front - distance_of_this_driver.
       We wrap using LapLengthEstimate when the leader is at a lower raw distance
       (i.e. crossing the start/finish line).
    4. Rows where the bucket has only one driver get NaN.

    Returns a Series aligned to ``frame.index``.
    """
    result = pd.Series(np.nan, index=frame.index, dtype=float)

    if "Distance" not in frame.columns or "Date" not in frame.columns:
        return result

    dist_col = pd.to_numeric(frame["Distance"], errors="coerce")
    date_col = pd.to_datetime(frame["Date"], errors="coerce")

    # Use the global lap-length estimate for wrap-around, fallback to 0 (no wrap).
    lap_len: float = 0.0
    if "LapLengthEstimate" in frame.columns:
        lap_len_vals = pd.to_numeric(frame["LapLengthEstimate"], errors="coerce").dropna()
        if not lap_len_vals.empty:
            lap_len = float(lap_len_vals.median())

    # Bucket timestamps to 500 ms so nearby rows from different drivers align.
    # Use total_seconds-based approach to be safe with both tz-aware and tz-naive
    # datetimes (astype(np.int64) raises on tz-aware in newer pandas).
    try:
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        tc = date_col.dt.tz_localize("UTC") if date_col.dt.tz is None else date_col.dt.tz_convert("UTC")
        bucket = ((tc - epoch).dt.total_seconds() * 2).astype(int).rename("_bucket")
    except Exception:
        # Last-resort fallback: coerce to int64 nanoseconds
        bucket = (pd.to_datetime(date_col, errors="coerce").values.astype(np.int64) // (500 * 10**6))
        bucket = pd.Series(bucket, index=frame.index, name="_bucket")

    tmp = pd.DataFrame({"_dist": dist_col, "_bucket": bucket}, index=frame.index)
    tmp = tmp.dropna(subset=["_dist", "_bucket"])

    for bval, group in tmp.groupby("_bucket"):
        if len(group) < 2:
            continue
        sorted_idx = group.sort_values("_dist", ascending=False).index
        dists = group.loc[sorted_idx, "_dist"].values.astype(float)
        # gap[i] = dists[i-1] - dists[i]  for i >= 1; gap[0] (leader) = wrap
        gaps = np.empty(len(dists), dtype=float)
        gaps[0] = np.nan  # leader has no one ahead
        for j in range(1, len(dists)):
            g = dists[j - 1] - dists[j]
            # If wrap-around (leader crossed line, appears at low distance)
            if g < 0 and lap_len > 0:
                g += lap_len
            gaps[j] = max(0.0, g)
        result.loc[sorted_idx] = gaps

    return result


# ---------------------------------------------------------------------------
# Core telemetry builder
# ---------------------------------------------------------------------------

def build_telemetry(session, session_code: str, driver_filter: list[str]) -> pd.DataFrame:
    """
    Iterate over all laps, fetch per-sample telemetry, and merge session metadata.

    Returns a single DataFrame with every required column.
    """
    laps = session.laps.copy()

    # Apply driver filter early to save time.
    if driver_filter:
        laps = laps[laps["Driver"].isin(driver_filter)]

    laps = laps.sort_values(
        ["Driver", "LapNumber", "LapStartTime"], na_position="last"
    ).reset_index(drop=True)

    quali_parts = _classify_quali_parts(session)
    results = _build_results_lookup(session)

    # Session-level metadata
    event = session.event
    meeting_name: str = event["EventName"] if "EventName" in event.index else str(event)
    country: str = str(event.get("Country", "")) if hasattr(event, "get") else ""
    location: str = str(event.get("Location", "")) if hasattr(event, "get") else ""
    session_name: str = str(session.name)
    session_date: str = str(getattr(session, "date", ""))
    year: int = int(event.year)

    has_grid_positions = any(info.get("GridPosition") not in (None, "") for info in results.values())
    if session_name.lower() == "race" and not has_grid_positions:
        quali_grid = _build_qualifying_grid_lookup(year, meeting_name, driver_filter)
        for driver, info in quali_grid.items():
            results.setdefault(driver, {})
            if results[driver].get("GridPosition") in (None, ""):
                results[driver]["GridPosition"] = info.get("GridPosition")
            for field in ("Q1", "Q2", "Q3"):
                if results[driver].get(field) in (None, ""):
                    results[driver][field] = info.get(field)

    total_laps = len(laps)
    frames: list[pd.DataFrame] = []
    lap_length_samples: list[float] = []

    for lap_idx, (_, lap) in enumerate(laps.iterlaps(), start=1):
        if pd.isna(lap["LapNumber"]):
            continue

        driver: str = str(lap["Driver"])
        lap_num: float = float(lap["LapNumber"])

        if (lap_idx - 1) % 20 == 0 or lap_idx == total_laps:
            print(f"  Processing lap {lap_idx}/{total_laps} ({driver} L{int(lap_num)})...", flush=True)

        # ------------------------------------------------------------------
        # Fetch per-sample telemetry
        # ------------------------------------------------------------------
        try:
            telemetry = lap.get_telemetry().copy()
        except Exception as exc:
            warnings.warn(f"  [WARN] Could not get telemetry for {driver} lap {int(lap_num)}: {exc}")
            continue

        if telemetry.empty:
            continue

        telemetry["Date"] = pd.to_datetime(telemetry["Date"], errors="coerce")
        telemetry = telemetry.dropna(subset=["Date"])
        if telemetry.empty:
            continue

        # ------------------------------------------------------------------
        # Qualifying part
        # ------------------------------------------------------------------
        drv_num_str = str(lap.get("DriverNumber", ""))
        part = quali_parts.get((drv_num_str, lap_num))
        if part is None:
            part = session_name if session_name != "Qualifying" else "Q"

        # ------------------------------------------------------------------
        # Results info
        # ------------------------------------------------------------------
        info = results.get(driver, {})

        # ------------------------------------------------------------------
        # Lap-level scalars
        # ------------------------------------------------------------------
        lap_time_td = lap.get("LapTime")
        lap_time_str = _safe_td_string(lap_time_td)
        lap_time_sec = _safe_td_seconds(lap_time_td)

        s1_td = lap.get("Sector1Time")
        s2_td = lap.get("Sector2Time")
        s3_td = lap.get("Sector3Time")

        team = lap.get("Team") or info.get("TeamName")

        tyre_life = _safe_scalar(lap.get("TyreLife"))
        tyre_age = _safe_scalar(lap.get("TyreAge"))
        fresh_tyre = _safe_scalar(lap.get("FreshTyre"))
        compound = _safe_scalar(lap.get("Compound"))

        is_personal_best = _safe_scalar(lap.get("IsPersonalBest"))
        is_accurate = _safe_scalar(lap.get("IsAccurate"))
        track_status = _safe_scalar(lap.get("TrackStatus"))

        pit_in_str = _safe_td_string(lap.get("PitInTime"))
        pit_out_str = _safe_td_string(lap.get("PitOutTime"))

        # Speed trap values from laps frame
        speed_i1 = _safe_scalar(lap.get("SpeedI1"))
        speed_i2 = _safe_scalar(lap.get("SpeedI2"))
        speed_fl = _safe_scalar(lap.get("SpeedFL"))
        speed_st = _safe_scalar(lap.get("SpeedST"))

        # Collect lap lengths for later estimate
        if "Distance" in telemetry.columns:
            try:
                max_dist = float(pd.to_numeric(telemetry["Distance"], errors="coerce").max())
                if max_dist > 100:
                    lap_length_samples.append(max_dist)
            except Exception:
                pass

        # ------------------------------------------------------------------
        # Broadcast-safe columns that may not exist in all FastF1 versions
        # ------------------------------------------------------------------
        broadcast_name = info.get("BroadcastName") or _safe_scalar(lap.get("BroadcastName"))
        full_name = info.get("FullName")

        # ------------------------------------------------------------------
        # Attach lap metadata to every telemetry sample
        # ------------------------------------------------------------------
        n = len(telemetry)

        telemetry["Year"] = year
        telemetry["EventName"] = meeting_name
        telemetry["Country"] = country
        telemetry["Location"] = location
        telemetry["SessionName"] = session_name
        telemetry["SessionCode"] = str(session_code)
        telemetry["SessionPart"] = part
        telemetry["SessionDate"] = session_date

        telemetry["Driver"] = driver
        telemetry["DriverNumber"] = drv_num_str
        telemetry["Team"] = team
        telemetry["BroadcastName"] = broadcast_name
        telemetry["FullName"] = full_name

        telemetry["LapNumber"] = lap_num
        telemetry["LapTime"] = lap_time_str
        telemetry["LapTimeSeconds"] = lap_time_sec

        telemetry["Sector1Time"] = _safe_td_string(s1_td)
        telemetry["Sector2Time"] = _safe_td_string(s2_td)
        telemetry["Sector3Time"] = _safe_td_string(s3_td)
        telemetry["Sector1TimeSeconds"] = _safe_td_seconds(s1_td)
        telemetry["Sector2TimeSeconds"] = _safe_td_seconds(s2_td)
        telemetry["Sector3TimeSeconds"] = _safe_td_seconds(s3_td)

        telemetry["SpeedI1"] = speed_i1
        telemetry["SpeedI2"] = speed_i2
        telemetry["SpeedFL"] = speed_fl
        telemetry["SpeedST"] = speed_st

        telemetry["IsPersonalBest"] = is_personal_best
        telemetry["PitInTime"] = pit_in_str
        telemetry["PitOutTime"] = pit_out_str

        telemetry["Compound"] = compound
        telemetry["TyreLife"] = tyre_life
        telemetry["TyreAge"] = tyre_age
        telemetry["FreshTyre"] = fresh_tyre

        telemetry["TrackStatus"] = track_status
        telemetry["IsAccurate"] = is_accurate

        telemetry["OfficialPosition"] = info.get("OfficialPosition")
        telemetry["GridPosition"] = info.get("GridPosition")
        telemetry["ClassificationStatus"] = info.get("Status")
        telemetry["ClassifiedTime"] = info.get("ClassifiedTime")
        telemetry["Q1Time"] = info.get("Q1")
        telemetry["Q2Time"] = info.get("Q2")
        telemetry["Q3Time"] = info.get("Q3")

        # DistanceToDriverAhead is computed globally after concat — placeholder.
        telemetry["DistanceToDriverAhead"] = np.nan

        frames.append(telemetry)

    if not frames:
        raise RuntimeError(
            "No telemetry rows were generated for this session. "
            "Check that the session has telemetry data available."
        )

    print(f"  Concatenating {len(frames)} lap frames...", flush=True)
    frame = pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------
    # LapLengthEstimate — use median across all laps
    # ------------------------------------------------------------------
    lap_length_estimate: float | None = None
    if lap_length_samples:
        lap_length_estimate = float(np.median(lap_length_samples))
    frame["LapLengthEstimate"] = lap_length_estimate

    # ------------------------------------------------------------------
    # DistanceToDriverAhead — vectorised computation
    # ------------------------------------------------------------------
    print("  Computing DistanceToDriverAhead...", flush=True)
    frame["DistanceToDriverAhead"] = _compute_distance_to_driver_ahead(frame)

    # ------------------------------------------------------------------
    # Final sort and column ordering
    # ------------------------------------------------------------------
    frame = frame.sort_values(["Date", "Driver", "LapNumber"], na_position="last").reset_index(drop=True)

    # Ensure all required columns are present (fill with NaN if missing).
    REQUIRED_COLUMNS = [
        "Date", "SessionTime", "Year", "EventName", "Country", "Location",
        "SessionName", "SessionCode", "SessionPart", "SessionDate",
        "Driver", "DriverNumber", "Team", "BroadcastName", "FullName",
        "LapNumber", "LapTime", "LapTimeSeconds",
        "Sector1Time", "Sector2Time", "Sector3Time",
        "Sector1TimeSeconds", "Sector2TimeSeconds", "Sector3TimeSeconds",
        "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
        "IsPersonalBest", "PitInTime", "PitOutTime",
        "Compound", "TyreLife", "TyreAge", "FreshTyre",
        "TrackStatus", "IsAccurate",
        "Speed", "RPM", "nGear", "Throttle", "Brake", "DRS",
        "X", "Y", "Z", "Distance", "RelativeDistance",
        "OfficialPosition", "GridPosition", "ClassificationStatus", "ClassifiedTime",
        "Q1Time", "Q2Time", "Q3Time",
        "LapLengthEstimate",
        "DistanceToDriverAhead",
    ]
    for col in REQUIRED_COLUMNS:
        if col not in frame.columns:
            frame[col] = np.nan

    # Bring required columns to the front, then append any extras.
    extra_cols = [c for c in frame.columns if c not in REQUIRED_COLUMNS]
    frame = frame[REQUIRED_COLUMNS + extra_cols]

    return frame


# ---------------------------------------------------------------------------
# Auxiliary data builders
# ---------------------------------------------------------------------------

def build_weather_df(session, year: int, event_name: str, session_name: str) -> pd.DataFrame | None:
    """Return weather_data with session metadata columns appended."""
    try:
        wd = session.weather_data
        if wd is None or wd.empty:
            return None
        wd = wd.copy()
        wd["Year"] = year
        wd["EventName"] = event_name
        wd["SessionName"] = session_name
        return wd
    except Exception as exc:
        warnings.warn(f"[WARN] Could not load weather data: {exc}")
        return None


def build_race_control_df(session, year: int, event_name: str, session_name: str) -> pd.DataFrame | None:
    """Return race_control_messages with session metadata columns appended."""
    try:
        rcm = session.race_control_messages
        if rcm is None or rcm.empty:
            return None
        rcm = rcm.copy()
        rcm["Year"] = year
        rcm["EventName"] = event_name
        rcm["SessionName"] = session_name
        return rcm
    except Exception as exc:
        warnings.warn(f"[WARN] Could not load race-control messages: {exc}")
        return None


def build_circuit_df(session, year: int, event_name: str, session_name: str) -> pd.DataFrame | None:
    """Return circuit corner / marshal sector data."""
    try:
        circuit_info = session.get_circuit_info()
    except Exception as exc:
        warnings.warn(f"[WARN] Could not load circuit info: {exc}")
        return None

    dfs: list[pd.DataFrame] = []

    for attr, label in (
        ("corners", "corner"),
        ("marshal_sectors", "marshal_sector"),
        ("marshal_lights", "marshal_light"),
    ):
        try:
            df = getattr(circuit_info, attr, None)
            if df is not None and not df.empty:
                df = df.copy()
                df["CircuitFeatureType"] = label
                dfs.append(df)
        except Exception:
            pass

    if not dfs:
        return None

    combined = pd.concat(dfs, ignore_index=True)
    combined["Year"] = year
    combined["EventName"] = event_name
    combined["SessionName"] = session_name
    return combined


def build_lap_summary_df(session, year: int, event_name: str, session_name: str,
                          driver_filter: list[str]) -> pd.DataFrame | None:
    """Return one row per driver per lap with lap-level aggregates."""
    try:
        laps = session.laps.copy()
    except Exception as exc:
        warnings.warn(f"[WARN] Could not load laps for summary: {exc}")
        return None

    if driver_filter:
        laps = laps[laps["Driver"].isin(driver_filter)]

    if laps.empty:
        return None

    # Merge results info
    results = _build_results_lookup(session)

    lap_cols = [
        "Driver", "DriverNumber", "LapNumber", "LapTime",
        "Sector1Time", "Sector2Time", "Sector3Time",
        "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
        "Compound", "TyreLife", "TyreAge", "FreshTyre",
        "PitInTime", "PitOutTime",
        "IsPersonalBest", "IsAccurate", "TrackStatus",
        "Team", "LapStartTime",
    ]
    available = [c for c in lap_cols if c in laps.columns]
    summary = laps[available].copy()

    # Convert timedeltas to seconds
    for td_col in ("LapTime", "Sector1Time", "Sector2Time", "Sector3Time", "PitInTime", "PitOutTime"):
        if td_col in summary.columns:
            summary[f"{td_col}Seconds"] = summary[td_col].apply(_safe_td_seconds)
            summary[td_col] = summary[td_col].apply(_safe_td_string)

    # Merge results metadata
    for field in ("OfficialPosition", "GridPosition", "ClassificationStatus", "ClassifiedTime",
                  "BroadcastName", "FullName", "Q1Time", "Q2Time", "Q3Time"):
        summary[field] = summary["Driver"].map(
            lambda d, f=field: results.get(d, {}).get(f)
        )

    summary["Year"] = year
    summary["EventName"] = event_name
    summary["SessionName"] = session_name

    return summary.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    _enable_cache()

    driver_filter = [d.strip().upper() for d in args.drivers.split(",") if d.strip()]
    output_path = Path(args.output)
    aux_dir = output_path.parent

    # ------------------------------------------------------------------
    # Load session
    # ------------------------------------------------------------------
    print(f"Loading session: year={args.year}, event={args.event}, session={args.session}", flush=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = fastf1.get_session(args.year, args.event, args.session)

    print("Session found. Loading data (telemetry + weather + messages + laps)...", flush=True)

    try:
        session.load(telemetry=True, weather=True, messages=True, laps=True)
    except Exception as exc:
        # Older events may not support all flags — try with fewer.
        warnings.warn(f"[WARN] Full load failed ({exc}), retrying without messages/weather...")
        try:
            session.load(telemetry=True, weather=False, messages=False, laps=True)
        except Exception as exc2:
            print(f"[ERROR] Session load failed: {exc2}", file=sys.stderr)
            sys.exit(1)

    event_name: str = session.event["EventName"] if "EventName" in session.event.index else str(session.event)
    year: int = int(session.event.year)
    session_name: str = str(session.name)

    print(f"Session loaded: {event_name} {year} — {session_name}", flush=True)
    if driver_filter:
        print(f"Filtering to drivers: {', '.join(driver_filter)}", flush=True)

    # ------------------------------------------------------------------
    # Build primary telemetry output
    # ------------------------------------------------------------------
    print("Building telemetry rows...", flush=True)
    telemetry_df = build_telemetry(session, args.session, driver_filter)

    print(f"Writing {output_path} ({len(telemetry_df):,} rows)...", flush=True)
    telemetry_df.to_csv(output_path, index=False)
    print(f"  OK — {output_path}")

    # Summary printout
    print(f"\nSession summary:")
    print(f"  Event    : {event_name}")
    print(f"  Year     : {year}")
    print(f"  Session  : {session_name} ({args.session})")
    print(f"  Drivers  : {', '.join(sorted(telemetry_df['Driver'].unique()))}")
    print(f"  Rows     : {len(telemetry_df):,}")

    # ------------------------------------------------------------------
    # Auxiliary outputs
    # ------------------------------------------------------------------
    if args.no_aux:
        print("Skipping auxiliary files (--no-aux).", flush=True)
        return

    # Weather
    weather_path = aux_dir / "weather.csv"
    print(f"Writing weather.csv...", flush=True)
    wd = build_weather_df(session, year, event_name, session_name)
    if wd is not None:
        wd.to_csv(weather_path, index=False)
        print(f"  OK — {weather_path} ({len(wd):,} rows)")
    else:
        print("  [WARN] Weather data not available — skipping weather.csv")

    # Race-control messages
    rc_path = aux_dir / "race_control.csv"
    print(f"Writing race_control.csv...", flush=True)
    rc = build_race_control_df(session, year, event_name, session_name)
    if rc is not None:
        rc.to_csv(rc_path, index=False)
        print(f"  OK — {rc_path} ({len(rc):,} rows)")
    else:
        print("  [WARN] Race-control messages not available — skipping race_control.csv")

    # Circuit geometry
    circ_path = aux_dir / "circuit.csv"
    print(f"Writing circuit.csv...", flush=True)
    circ = build_circuit_df(session, year, event_name, session_name)
    if circ is not None:
        circ.to_csv(circ_path, index=False)
        print(f"  OK — {circ_path} ({len(circ):,} rows)")
    else:
        print("  [WARN] Circuit info not available — skipping circuit.csv")

    # Lap summary
    lap_sum_path = aux_dir / "lap_summary.csv"
    print(f"Writing lap_summary.csv...", flush=True)
    lap_sum = build_lap_summary_df(session, year, event_name, session_name, driver_filter)
    if lap_sum is not None:
        lap_sum.to_csv(lap_sum_path, index=False)
        print(f"  OK — {lap_sum_path} ({len(lap_sum):,} rows)")
    else:
        print("  [WARN] Lap summary not available — skipping lap_summary.csv")

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
