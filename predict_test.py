"""Send one lap from the dataset to the service and compare the prediction with the real team.

Usage:  python predict_test.py                      (local service, last lap of the dataset)
        python predict_test.py --url https://...    (deployed service)
        python predict_test.py --lap 1234           (another lap, by row number)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:9696", help="Base URL of the service")
parser.add_argument("--lap", type=int, default=-1, help="Row number of the lap (default: last lap, a test lap)")
args = parser.parse_args()

# Pick one lap: telemetry (100 x 5) and its metadata
data = np.load(DATA_DIR / "laps.npz")
channels = [str(c) for c in data["channels"]]
lap = data["X"][args.lap]
info = pd.read_csv(DATA_DIR / "laps_meta.csv").iloc[args.lap]

# Request body: circuit + one list of 100 values per channel
payload = {"circuit": info["circuit"]}
payload.update({ch: np.round(lap[:, i], 2).tolist() for i, ch in enumerate(channels)})

# Timeout of 90 s: a sleeping free cloud service can take a while to wake up
response = requests.post(f"{args.url}/predict", json=payload, timeout=90)
response.raise_for_status()
result = response.json()

print(f"Lap: {info['circuit']}, lap {info['lap_number']}, driver #{info['driver_number']}")
print(f"Real team:      {info['team']}")
print(f"Predicted team: {result['team']} ({result['probability']:.0%})")
print("Top 3:", ", ".join(f"{t} {p:.0%}" for t, p in list(result["probabilities"].items())[:3]))
