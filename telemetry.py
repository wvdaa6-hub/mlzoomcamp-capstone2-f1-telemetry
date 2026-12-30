"""Telemetry preprocessing shared by train.py and predict.py.

Uses numpy only, so the web service does not need PyTorch.
"""
import numpy as np

N_POINTS = 100                                         # points per lap (fixed distances along the lap)
CHANNELS = ["speed", "throttle", "brake", "n_gear", "rpm"]


def clip_pedals(X, channels=CHANNELS):
    """Clip throttle and brake to 0-100 (the raw data uses up to 104 for "full").

    X has shape (laps, points, channels). Returns a clipped copy.
    """
    X = X.copy()
    for ch in ["throttle", "brake"]:
        i = channels.index(ch)
        X[:, :, i] = np.clip(X[:, :, i], 0, 100)
    return X


def to_model_input(X, circuit_idx, profiles, channel_std):
    """Turn laps into CNN input: subtract the circuit profile, scale each channel.

    X:           laps, shape (laps, points, channels)
    circuit_idx: circuit number of each lap (index into profiles)
    profiles:    average lap per circuit from the training laps, shape (circuits, points, channels)
    channel_std: scale per channel, shape (channels,)
    Returns float32 of shape (laps, channels, points), the layout Conv1d expects.
    """
    X_res = (X - profiles[circuit_idx]) / channel_std
    return X_res.astype(np.float32).transpose(0, 2, 1)
