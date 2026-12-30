"""Train the final 1D-CNN on lap telemetry and export it to ONNX.

Usage:  python train.py   (about 10-15 minutes on CPU)
Output: models/model.onnx         the trained CNN
        models/preprocessing.npz  circuit profiles, channel scaling and team names (used by predict.py)
"""
import copy
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from telemetry import N_POINTS, clip_pedals, to_model_input

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"

# Final settings, chosen in the notebook (section 4.2)
WIDTH = 64
DROPOUT = 0.3
EPOCHS = 30
LR = 1e-3
BATCH_SIZE = 128
SEED = 42


def load_data():
    """Load the laps, clip the pedals and split every race on lap number (60% train, 20% val, 20% test)."""
    data = np.load(DATA_DIR / "laps.npz")
    channels = [str(c) for c in data["channels"]]
    X = clip_pedals(data["X"], channels)
    meta = pd.read_csv(DATA_DIR / "laps_meta.csv")

    race_frac = meta["lap_number"] / meta.groupby("session_key")["lap_number"].transform("max")
    meta["split"] = np.select([race_frac <= 0.6, race_frac <= 0.8], ["train", "val"], default="test")
    return X, channels, meta


def make_cnn(n_channels, n_teams, width=WIDTH, dropout=DROPOUT):
    """Small 1D-CNN: 3 conv layers over the lap, average over the lap, one output per team."""
    return nn.Sequential(
        nn.Conv1d(n_channels, width, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),           # 100 -> 50
        nn.Conv1d(width, 2 * width, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),            # 50 -> 25
        nn.Conv1d(2 * width, 4 * width, kernel_size=5, padding=2), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(),     # average over the whole lap
        nn.Dropout(dropout),
        nn.Linear(4 * width, n_teams),
    )


def accuracy(model, X, y):
    """Share of laps where the predicted team is correct."""
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()


def train_cnn(model, X_train, y_train, X_val, y_val):
    """Train with Adam, print train/val accuracy per epoch and keep the weights of the best epoch."""
    torch.manual_seed(SEED)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best_state = 0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss_fn(model(xb), yb).backward()
            optimizer.step()

        val_acc = accuracy(model, X_val, y_val)
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch:2d}: train {accuracy(model, X_train, y_train):.3f}, val {val_acc:.3f}")

    model.load_state_dict(best_state)
    print(f"Best val accuracy: {best_acc:.3f}")
    return model


def export_onnx(model, path, X_check):
    """Export the CNN to ONNX (one lap per request) and check that ONNX gives the same output as PyTorch."""
    model.eval()
    dummy = torch.zeros(1, X_check.shape[1], N_POINTS)        # one lap: (1, channels, points)
    torch.onnx.export(model, (dummy,), path, input_names=["telemetry"], output_names=["logits"],
                      dynamo=True, external_data=False)

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        torch_out = model(X_check).numpy()
    onnx_out = np.concatenate([session.run(None, {"telemetry": x[None]})[0] for x in X_check.numpy()])
    print(f"ONNX check: max difference {np.abs(torch_out - onnx_out).max():.2e}, "
          f"same predictions {np.mean(torch_out.argmax(1) == onnx_out.argmax(1)):.0%}")


def main():
    torch.manual_seed(SEED)
    X, channels, meta = load_data()
    train = (meta["split"] == "train").values

    # Preprocessing learned on training laps only: average lap per circuit and scale per channel
    circuits = sorted(meta["circuit"].unique())
    circuit_idx = meta["circuit"].map({c: i for i, c in enumerate(circuits)}).values
    profiles = np.stack([X[train & (circuit_idx == i)].mean(axis=0) for i in range(len(circuits))])
    channel_std = (X[train] - profiles[circuit_idx[train]]).std(axis=(0, 1))
    X_cnn = to_model_input(X, circuit_idx, profiles, channel_std)

    # Teams as numbers 0-9
    teams = sorted(meta["team"].unique())
    y = meta["team"].map({t: i for i, t in enumerate(teams)}).values

    # Torch tensors per split
    splits = {s: (meta["split"] == s).values for s in ["train", "val", "test"]}
    Xt = {s: torch.tensor(X_cnn[m]) for s, m in splits.items()}
    yt = {s: torch.tensor(y[m]) for s, m in splits.items()}
    print("Laps per split:", {s: len(v) for s, v in yt.items()})

    # Train and evaluate on the test set
    model = make_cnn(n_channels=len(channels), n_teams=len(teams))
    model = train_cnn(model, Xt["train"], yt["train"], Xt["val"], yt["val"])
    print(f"Test accuracy: {accuracy(model, Xt['test'], yt['test']):.3f}")

    # Save the model (ONNX) and everything predict.py needs to preprocess a lap
    MODEL_DIR.mkdir(exist_ok=True)
    export_onnx(model, MODEL_DIR / "model.onnx", Xt["test"][:200])
    np.savez(MODEL_DIR / "preprocessing.npz", circuits=np.array(circuits), teams=np.array(teams),
             channels=np.array(channels), profiles=profiles.astype(np.float32),
             channel_std=channel_std.astype(np.float32))
    print(f"Saved {MODEL_DIR / 'model.onnx'} and {MODEL_DIR / 'preprocessing.npz'}")


if __name__ == "__main__":
    main()