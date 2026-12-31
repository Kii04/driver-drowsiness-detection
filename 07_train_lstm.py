"""STEP 7: train the 2-layer LSTM that forecasts drowsiness in the next 5 minutes (proposal 3.7.4).

Two data sources:
  --source logged     real driving sessions stored by the cloud server. The valid result.
  --source benchmark  each subject's alert, low-vigilant and drowsy videos joined end to end.
                      Use this only to test the code before you have logged sessions. The joins
                      are artificial and easy to predict, so its AUC must not be reported as
                      forecasting performance.
"""
import argparse
import importlib
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

import config as C
from drowsy.forecast import Scaler, make_sequences
from drowsy.splits import group_split


def benchmark_sessions():
    """Returns [(driver, records)]. Each subject's videos are ordered alert, low, drowsy."""
    windows = pd.read_csv(C.OUT_DIR / "windows_split.csv", keep_default_na=False)
    model = joblib.load(C.MODEL_DIR / "window_svm_adaptive_plus_eye.joblib")
    windows["pred"] = model["pipeline"].decision_function(windows[model["features"]]) >= model["threshold"]
    order = {"alert": 0, "low_vigilant": 1, "drowsy": 2}
    sessions = []
    for subject, part in windows.groupby("subject"):
        pieces = []
        for _, video in sorted(part.groupby("path"), key=lambda kv: order.get(kv[1].label_name.iloc[0], 3)):
            bucket = (video.t_end // C.UPLOAD_INTERVAL_S).astype(int)
            pieces.append(video.groupby(bucket).agg(
                ear_ratio=("a_ear_mean_long", "mean"), perclos=("a_perclos", "mean"),
                blink_rate=("a_blink_rate", "mean"), blink_dur=("a_blink_dur", "mean"),
                drowsy_frac=("pred", "mean")))
        sessions.append((subject, pd.concat(pieces, ignore_index=True)))
    return sessions


def logged_sessions(db_path, drivers=None):
    with sqlite3.connect(db_path) as db:
        records = pd.read_sql_query("SELECT * FROM records ORDER BY driver, session, ts", db)
    if drivers:  # e.g. only the volunteer sessions D01, D02, D03, not the PI01 test runs
        records = records[records.driver.isin(drivers)]
    records[C.LSTM_FEATURES] = records[C.LSTM_FEATURES].fillna(0.0)  # same handling as the live forecast
    return [(driver, part) for (driver, _), part in records.groupby(["driver", "session"])]


def build_dataset(sessions):
    X, y, groups = [], [], []
    for driver, records in sessions:
        a, b = make_sequences(records)
        if len(a):
            X.append(a)
            y.append(b)
            groups += [driver] * len(a)
    if not X:
        raise SystemExit(f"No session is long enough. Each needs at least "
                         f"{(C.LSTM_SEQ_LEN + C.LSTM_HORIZON) * C.UPLOAD_INTERVAL_S / 60:.0f} minutes of records.")
    return np.concatenate(X), np.concatenate(y), np.array(groups)


def build_model(seq_len, n_features):
    tf = importlib.import_module("tensorflow")
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input((seq_len, n_features)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])
    return model, tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["logged", "benchmark"], default="logged")
    ap.add_argument("--db", default=str(C.OUT_DIR / "cloud.db"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--drivers", nargs="+", help="logged source only: drivers to use, e.g. D01 D02 D03")
    args = ap.parse_args()

    sessions = logged_sessions(args.db, args.drivers) if args.source == "logged" else benchmark_sessions()
    X, y, groups = build_dataset(sessions)
    print(f"{len(X)} sequences from {np.unique(groups).size} drivers, {y.mean():.0%} positive")
    split = group_split(groups, y)  # needs at least 3 drivers with both outcomes

    scaler = Scaler.fit(X[split == "train"])
    X = scaler.transform(X)
    model, tf = build_model(X.shape[1], X.shape[2])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(X[split == "train"], y[split == "train"], validation_data=(X[split == "val"], y[split == "val"]),
              epochs=args.epochs, batch_size=32, callbacks=[stop], verbose=2)

    prob = model.predict(X[split == "test"], verbose=0).ravel()
    results = {"source": args.source, "auc": float(roc_auc_score(y[split == "test"], prob)),
               "mae": float(mean_absolute_error(y[split == "test"], prob)),
               "target_auc": C.TARGETS["auc"], "test_sequences": int((split == "test").sum())}
    C.MODEL_DIR.mkdir(exist_ok=True)
    suffix = "" if args.source == "logged" else "_benchmark_only"
    model.save(C.MODEL_DIR / f"lstm{suffix}.keras")
    scaler.save(C.MODEL_DIR / f"lstm_scaler{suffix}.json")
    (C.OUT_DIR / f"lstm_metrics{suffix}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    if args.source == "benchmark":
        print("Reminder: joined benchmark data. Do not report this AUC as forecasting performance.")


if __name__ == "__main__":
    main()
