"""Sequence building for the LSTM and rest advice. No TensorFlow here, so the cloud server
and the tests can use this file without loading it."""
import json

import numpy as np

import config as C


def make_sequences(records, seq_len=C.LSTM_SEQ_LEN, horizon=C.LSTM_HORIZON):
    """records: one session's rows, oldest first, with LSTM_FEATURES columns.
    y = 1 if a drowsy record occurs within the next `horizon` records."""
    values = records[C.LSTM_FEATURES].to_numpy(dtype=np.float32)
    drowsy = records["drowsy_frac"].to_numpy() >= 0.5
    X, y = [], []
    for end in range(seq_len, len(values) - horizon + 1):
        X.append(values[end - seq_len:end])
        y.append(int(drowsy[end:end + horizon].any()))
    if not X:
        return np.empty((0, seq_len, len(C.LSTM_FEATURES)), np.float32), np.empty(0, int)
    return np.stack(X), np.array(y)


class Scaler:
    """Min-max scaling fitted on training data and saved beside the model."""

    def __init__(self, low, high):
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)

    @classmethod
    def fit(cls, X):
        flat = X.reshape(-1, X.shape[-1])
        return cls(flat.min(axis=0), flat.max(axis=0))

    def transform(self, X):
        return np.clip((X - self.low) / np.maximum(self.high - self.low, 1e-6), 0, 1).astype(np.float32)

    def save(self, path):
        path.write_text(json.dumps({"low": self.low.tolist(), "high": self.high.tolist()}))

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        return cls(data["low"], data["high"])


def advice(risk):
    """Text for the dashboard's recommendation panel."""
    if risk is None:
        return "Not enough driving history yet for a forecast."
    if risk >= C.RISK_HIGH:
        return "High fatigue risk. Stop at the next safe place and rest before continuing."
    if risk >= C.RISK_MEDIUM:
        return "Moderate fatigue risk. Plan a rest break soon."
    return "Low fatigue risk. Keep taking regular breaks on long drives."
