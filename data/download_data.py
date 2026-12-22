"""Download lap telemetry of all 2024 F1 races from OpenF1 and save one fixed-size array per lap.

Usage: python data/download_data.py
Output: data/laps.npz (telemetry, shape [laps, N_POINTS, channels]) and data/laps_meta.csv (one row per lap)
Data source: OpenF1 (https://openf1.org), free historical data, no account needed.
"""
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://api.openf1.org/v1"
DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw"        # per-race results, so a stopped download can resume
YEAR = 2024
N_POINTS = 100                    # every lap is resampled to this many points along the track
CHANNELS = ["speed", "throttle", "brake", "n_gear", "rpm"]
MAX_SLOWDOWN = 1.07               # laps slower than 107% of the race median are not representative


def openf1(endpoint, **params):
    """Get data from an OpenF1 endpoint as a DataFrame; wait and retry when rate limited."""
    for attempt in range(6):
        response = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=120)
        if response.status_code == 429:          # too many requests -> wait 1, 2, 4, ... seconds
            time.sleep(2 ** attempt)
            continue
        response.raise_for_status()
        return pd.DataFrame(response.json())
    raise RuntimeError(f"OpenF1 request failed after retries: {endpoint} {params}")


def lap_telemetry(car, start, duration):
    """Cut one lap out of a driver's telemetry and resample it to N_POINTS along the lap distance.
    Returns None if the lap has too few samples (gaps in the data)."""
    t = car[(car["date"] >= start) & (car["date"] < start + pd.Timedelta(seconds=duration))]
    if len(t) < N_POINTS / 2:
        return None

    # Distance driven: speed (m/s) x time between samples, summed up (trapezoid rule)
    secs = (t["date"] - start).dt.total_seconds().to_numpy()
    speed_ms = t["speed"].to_numpy() / 3.6
    distance = np.concatenate([[0], np.cumsum(np.diff(secs) * (speed_ms[1:] + speed_ms[:-1]) / 2)])
    if distance[-1] <= 0:
        return None

    # Interpolate every channel onto the same grid of relative distance (0 = start, 1 = finish)
    rel, grid = distance / distance[-1], np.linspace(0, 1, N_POINTS)
    return np.stack([np.interp(grid, rel, t[col].to_numpy(dtype=float)) for col in CHANNELS], axis=1)


def process_race(session):
    """Return (telemetry array, metadata DataFrame) for all usable laps of one race."""
    key = int(session["session_key"])
    drivers = openf1("drivers", session_key=key)[["driver_number", "team_name"]].drop_duplicates("driver_number")
    laps = openf1("laps", session_key=key)

    # Usable laps: not lap 1 (standing start), not out of the pits, and close to the race pace
    laps = laps[(laps["lap_number"] > 1) & (laps["is_pit_out_lap"] != True)].dropna(subset=["lap_duration", "date_start"])
    laps = laps[laps["lap_duration"] <= MAX_SLOWDOWN * laps["lap_duration"].median()]
    laps = laps.merge(drivers, on="driver_number")

    arrays, rows = [], []
    for driver, driver_laps in laps.groupby("driver_number"):
        car = openf1("car_data", session_key=key, driver_number=int(driver))
        if car.empty:
            continue
        car["date"] = pd.to_datetime(car["date"], format="ISO8601")
        for _, lap in driver_laps.iterrows():
            tel = lap_telemetry(car, pd.to_datetime(lap["date_start"], format="ISO8601"), lap["lap_duration"])
            if tel is not None:
                arrays.append(tel)
                rows.append({"session_key": key, "circuit": session["circuit_short_name"],
                             "driver_number": int(driver), "team": lap["team_name"],
                             "lap_number": int(lap["lap_number"]), "lap_duration": lap["lap_duration"]})
    return np.array(arrays, dtype=np.float32), pd.DataFrame(rows)


def main():
    RAW_DIR.mkdir(exist_ok=True)
    sessions = openf1("sessions", year=YEAR, session_name="Race").sort_values("date_start")

    for _, session in sessions.iterrows():
        raw_file = RAW_DIR / f"{int(session['session_key'])}.npz"
        if raw_file.exists():                      # already downloaded -> skip (resume support)
            continue
        X, meta = process_race(session)
        np.savez_compressed(raw_file, X=X, meta=meta.to_json(orient="records"))
        print(f"{session['circuit_short_name']}: {len(meta)} laps")

    # Combine all races into one array + one metadata table
    arrays, metas = [], []
    for raw_file in sorted(RAW_DIR.glob("*.npz")):
        data = np.load(raw_file)
        if len(data["X"]):
            arrays.append(data["X"])
            metas.append(pd.read_json(StringIO(str(data["meta"]))))   # JSON text -> in-memory file for pandas
    X, meta = np.concatenate(arrays), pd.concat(metas, ignore_index=True)

    np.savez_compressed(DATA_DIR / "laps.npz", X=X, channels=np.array(CHANNELS))
    meta.to_csv(DATA_DIR / "laps_meta.csv", index=False)
    print(f"Saved {len(meta)} laps from {meta['session_key'].nunique()} races: X shape {X.shape}")


if __name__ == "__main__":
    main()