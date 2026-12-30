# Which team is driving? F1 team identification from lap telemetry

Capstone 2 project for [DataTalks.Club ML Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp).

Given the telemetry of a single Formula 1 race lap (speed, throttle, brake, gear and RPM along the lap),
the model predicts which of the 10 teams drove it. The project compares a **classic model on hand-made
lap features** (random forest, XGBoost) with a **deep learning model on the raw telemetry** (1D-CNN).

## For reviewers

| Criterion | Where |
|---|---|
| Problem description | [Problem](#problem) |
| EDA | `notebooks/notebook.ipynb`, section 2 |
| Model training and tuning | `notebooks/notebook.ipynb`, section 4 (RF, XGBoost, 1D-CNN) |
| Training script | `train.py` |
| Reproducibility | Data is in the repo (`data/laps.npz`, `data/laps_meta.csv`), see [How to run](#how-to-run) |
| Model deployment | `predict.py` (FastAPI) |
| Dependencies | `requirements.txt` (training), `requirements-serve.txt` (service), [Setup](#1-setup) |
| Containerization | `Dockerfile`, [Docker](#5-docker) |
| Cloud deployment | Render, [Cloud](#6-cloud-deployment) |

## Problem

Every F1 team builds its own car, chooses its own gear ratios and setup, and uses one of four engine
suppliers (Mercedes, Ferrari, Honda RBPT, Renault). That leaves a "fingerprint" in the telemetry:
where a car is fast, how late it brakes, how it accelerates out of corners.

**Question:** can a model recognise the team from one lap of telemetry, and does deep learning on the
raw signal beat a classic model on summary features?

This is a 10-class classification problem. The classes are balanced (2,059–2,589 laps per team), so
**accuracy** is used as the metric; random guessing gives 10%.

## Data

- **Source:** [OpenF1 API](https://openf1.org), free historical data, no account needed.
- **Scope:** all 24 races of the 2024 season, **23,681 laps**.
- **Filtering:** laps 2+ (no standing start), no pit-out laps, lap time within 107% of the race median.
- **Processing:** car telemetry (~3.7 Hz) is converted from time to distance (trapezoid rule on speed),
  scaled to 0–1 along the lap, and resampled to **100 fixed points**. Each lap is a 100 × 5 array
  (speed, throttle, brake, gear, RPM), with every point at the same place on track for every car.

The processed data is included in the repo, so no download is needed. To rebuild it from OpenF1:

```bash
python data/download_data.py
```

## Approach

**Split:** every circuit appears once in 2024, so a split by race would test on unseen circuits, and a
random split leaks (consecutive laps are almost identical). Within each race, the first 60% of laps are
used for training, the next 20% for validation and the last 20% for testing.

**Circuit effect:** circuits differ far more than teams (Monaco vs Monza), so the circuit average
(computed on training laps only) is subtracted: per feature for the classic models, per point of the
lap for the CNN.

**Models:**

1. **Random forest and XGBoost** on 10 lap features (mean/max/min speed, % full throttle, % braking,
   number of braking zones, mean gear, mean/max RPM, relative lap time).
2. **XGBoost on raw telemetry** (all 500 values per lap), to separate the effect of the input from the model.
3. **1D-CNN** on the raw 100 × 5 telemetry: three conv blocks, global average pooling, dropout.
   The same filters slide along the lap, so a pattern like late braking is recognised in every corner.

## Results

| Model | Input | Validation | Test |
|---|---|---|---|
| Random guess | – | 0.100 | 0.100 |
| Random forest | 10 lap features | 0.489 | – |
| XGBoost | 10 lap features | 0.532 | 0.439 |
| XGBoost | raw telemetry (500 values) | 0.918 | 0.812 |
| **1D-CNN** (width 64, dropout 0.3) | raw telemetry (100 × 5) | **0.884** | **0.825** |

Key findings:

- **Pace alone is not enough:** the top 4 teams are ~1% faster than the rest, but laps overlap a lot.
- **Gear and RPM are the most important features**, reflecting the car (gear ratios, engine) rather than the driver.
- **Mistakes follow the engine supplier:** customer teams are confused with their works team
  (Aston Martin and Williams with Mercedes, Haas with Ferrari, RB with Red Bull).
- **The input matters more than the model:** on raw telemetry XGBoost jumps from 43.9% to 81.2% on test.
  Summary features throw away *where* and *how* a car gains time.
- **The 1D-CNN is the best model on test (82.5%)** and drops less from validation than XGBoost
  (−6 vs −11 points), so it generalises slightly better. It separates customer teams well
  (Haas 89%, Aston Martin 75%). XGBoost on raw telemetry is a strong, much faster alternative
  (~1.5 min vs ~12 min training on CPU).

## Project structure

```
├── data/
│   ├── download_data.py      # downloads and processes 2024 races from OpenF1
│   ├── laps.npz              # telemetry, shape (23681, 100, 5)
│   └── laps_meta.csv         # one row per lap: race, circuit, driver, team, lap number, lap time
├── notebooks/
│   └── notebook.ipynb        # EDA, feature engineering, model training and comparison
├── models/
│   ├── model.onnx            # final 1D-CNN (ONNX)
│   └── preprocessing.npz     # circuit profiles, channel scaling, team names
├── telemetry.py              # preprocessing shared by train.py and predict.py (numpy only)
├── train.py                  # trains the final CNN and exports it to ONNX
├── predict.py                # FastAPI service
├── predict_test.py           # sends a test lap to the service
├── Dockerfile
├── requirements.txt          # training (incl. PyTorch CPU)
└── requirements-serve.txt    # service only (no PyTorch)
```

## How to run

### 1. Setup

With conda:

```bash
conda create -n f1-telemetry python=3.11 -y
conda activate f1-telemetry
pip install -r requirements.txt
```

Or with venv:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
```

### 2. Notebook

Open `notebooks/notebook.ipynb` and select the `f1-telemetry` kernel. Training the CNNs takes about
15–30 minutes on CPU in total.

### 3. Train the final model

```bash
python train.py
```

Trains the 1D-CNN (width 64, dropout 0.3) and saves `models/model.onnx` and `models/preprocessing.npz`.
Takes about 10–15 minutes on CPU.

### 4. Run the service locally

```bash
uvicorn predict:app --host 0.0.0.0 --port 9696
```

Open http://localhost:9696/docs for the interactive API docs, or run:

```bash
python predict_test.py
```

**Input:** the circuit name and the lap telemetry (100 values per channel). **Output:** the predicted
team and the probability per team. `predict_test.py` sends a real lap from the dataset (`--lap` picks another one).

![API docs](images/docs.png)

![predict_test.py output](images/predict_test.png)

In this example a Williams lap is recognised correctly; the other two teams in the top 3 (Aston Martin,
Mercedes) use the same Mercedes engine.

### 5. Docker

```bash
docker build -t f1-telemetry .
docker run -p 9696:9696 f1-telemetry
python predict_test.py
```

### 6. Cloud deployment

The service runs on Render: https://mlzoomcamp-capstone2-f1-telemetry.onrender.com

Note: the free tier sleeps after inactivity, so the first request can take up to a minute.

```bash
python predict_test.py --url https://mlzoomcamp-capstone2-f1-telemetry.onrender.com
```

![Test against the cloud service](images/cloud.png)

## Limitations

- Only 2024 data: every circuit appears once, so the model has only seen each circuit in one race.
- Test laps come later in the race (less fuel, older tyres), which lowers accuracy slightly.
- The model needs a known circuit (one of the 24 races of 2024), because the circuit profile is subtracted.
- Cars change between seasons, so the model will not transfer directly to other years.

## Acknowledgements

Data from [OpenF1](https://openf1.org). This project is unofficial and not associated with Formula 1.