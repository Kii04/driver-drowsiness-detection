"""STEP 16: LSTM forecasting on the logged volunteer sessions, leave-one-driver-out.

Why not 07_train_lstm.py: with 16-minute sessions, almost every 5-minute window has at least one
drowsy record ahead of it (99% positive), so the 70/15/15 split cannot find a test set with both
classes. This script keeps the proposal's 5 minutes of history and 5-minute horizon, but counts a
window as positive only when drowsiness is sustained: at least MIN_DROWSY records (1 minute) in
the next 5 minutes. Each driver is held out in turn; the model never sees that driver in training.
Epochs are fixed in advance (no tuning on the test driver), and each fold is repeated over
several seeds and averaged.

    python 16_lstm_logged_lodo.py --db outputs/logged.db --drivers D01 D02 D03
"""
import argparse
import importlib
import json
import sqlite3

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

import config as C
from drowsy.forecast import Scaler

MIN_DROWSY = 6     # 6 records x 10 s = 1 minute of drowsy records in the horizon
EPOCHS = 20
SEEDS = (1, 2, 3, 4, 5)


BASELINE_RECORDS = 12  # first 2 minutes of each session, all inside the first history window


def sessions(db_path, drivers, norm=False):
    with sqlite3.connect(db_path) as db:
        df = pd.read_sql_query("SELECT * FROM records ORDER BY driver, session, ts", db)
    df = df[df.driver.isin(drivers)]
    df[C.LSTM_FEATURES] = df[C.LSTM_FEATURES].fillna(0.0)
    out = []
    for (d, _), p in df.groupby(["driver", "session"]):
        p = p.copy()
        if norm:
            # Per-driver normalisation: each feature minus its mean over the session's first
            # 2 minutes, so values describe change from this person's own baseline. Only past
            # records are used (every sequence starts after record 30), so nothing leaks from
            # the future. drowsy_frac is kept as it is, because it is also the label source.
            cols = [c for c in C.LSTM_FEATURES if c != "drowsy_frac"]
            p[cols] = p[cols] - p[cols].iloc[:BASELINE_RECORDS].mean()
        out.append((d, p))
    return out


def sequences(records, seq_len=C.LSTM_SEQ_LEN, horizon=C.LSTM_HORIZON):
    values = records[C.LSTM_FEATURES].to_numpy(np.float32)
    drowsy = records.drowsy_frac.to_numpy() >= 0.5
    X, y, persist, early = [], [], [], []
    for end in range(seq_len, len(values) - horizon + 1):
        X.append(values[end - seq_len:end])
        y.append(int(drowsy[end:end + horizon].sum() >= MIN_DROWSY))
        persist.append(float(drowsy[end - seq_len:end].mean()))  # baseline: recent drowsy share
        early.append(not drowsy[end - seq_len:end].any())          # no drowsiness in the history
    return X, y, persist, early


def build(sess):
    rows = {"X": [], "y": [], "p": [], "e": [], "g": []}
    for driver, part in sess:
        X, y, p, e = sequences(part)
        rows["X"] += X; rows["y"] += y; rows["p"] += p; rows["e"] += e; rows["g"] += [driver] * len(y)
    return (np.array(rows["X"]), np.array(rows["y"]), np.array(rows["p"]),
            np.array(rows["e"], bool), np.array(rows["g"]))


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else None


def main():
    global MIN_DROWSY
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(C.OUT_DIR / "logged.db"))
    ap.add_argument("--drivers", nargs="+", required=True)
    ap.add_argument("--norm", action="store_true", help="per-driver baseline normalisation")
    ap.add_argument("--min-drowsy", type=int, default=6)
    args = ap.parse_args()
    MIN_DROWSY = args.min_drowsy

    X, y, persist, early, groups = build(sessions(args.db, args.drivers, args.norm))
    print(f"{len(X)} sequences from {np.unique(groups).size} drivers, {y.mean():.0%} positive")
    tf = importlib.import_module("tensorflow")
    layers = tf.keras.layers

    folds, pooled_y, pooled_p, pooled_b, pooled_e = [], [], [], [], []
    for held in args.drivers:
        test, train = groups == held, groups != held
        scaler = Scaler.fit(X[train])
        Xtr, Xte = scaler.transform(X[train]), scaler.transform(X[test])
        probs = []
        for seed in SEEDS:
            tf.keras.utils.set_random_seed(seed)
            model = tf.keras.Sequential([
                layers.Input(Xtr.shape[1:]), layers.LSTM(64, return_sequences=True), layers.Dropout(0.2),
                layers.LSTM(32), layers.Dropout(0.2), layers.Dense(1, activation="sigmoid")])
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
            model.fit(Xtr, y[train], epochs=EPOCHS, batch_size=32, verbose=0)
            probs.append(model.predict(Xte, verbose=0).ravel())
        prob = np.mean(probs, axis=0)
        yt, bt, et = y[test], persist[test], early[test]
        fold = {"test_driver": held, "sequences": int(test.sum()), "positive_share": round(float(yt.mean()), 3),
                "auc": auc(yt, prob), "persistence_auc": auc(yt, bt),
                "early_warning_auc": auc(yt[et], prob[et]) if et.any() else None,
                "early_warning_cases": int(et.sum()), "mae": float(mean_absolute_error(yt, prob))}
        print(json.dumps(fold))
        folds.append(fold)
        pooled_y += list(yt); pooled_p += list(prob); pooled_b += list(bt); pooled_e += list(et)

    py, pp, pb, pe = map(np.array, (pooled_y, pooled_p, pooled_b, pooled_e))
    result = {"protocol": "leave-one-driver-out", "per_driver_norm": args.norm, "history_min": 5, "horizon_min": 5,
              "label": f">= {MIN_DROWSY} drowsy records (1 min) in the next 5 min",
              "epochs": EPOCHS, "seeds": len(SEEDS), "sequences": int(len(py)),
              "pooled_auc": auc(py, pp), "pooled_persistence_auc": auc(py, pb),
              "pooled_early_warning_auc": auc(py[pe], pp[pe]) if pe.any() else None,
              "pooled_early_warning_cases": int(pe.sum()),
              "pooled_mae": float(mean_absolute_error(py, pp)), "target_auc": C.TARGETS["auc"], "folds": folds}
    name = "lstm_logged_lodo" + ("_norm" if args.norm else "") + ("" if MIN_DROWSY == 6 else f"_k{MIN_DROWSY}")
    (C.OUT_DIR / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
