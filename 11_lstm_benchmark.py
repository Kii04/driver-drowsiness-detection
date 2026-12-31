"""STEP 11: train and evaluate the LSTM drowsiness-risk forecaster on UTA-RLDD (proposal 3.7.4, 3.8.3).

Why this file exists
  07_train_lstm.py --source logged needs real driving sessions from the Raspberry Pi, which do not
  exist yet. Its --source benchmark mode joins every subject's videos in the fixed order
  alert -> low vigilance -> drowsy, so the LSTM can learn "drowsy always comes last" and the AUC is
  not meaningful. This script builds benchmark sessions that can be reported honestly:

  1. Each video is turned into 10 s behaviour records, exactly like the records the edge device
     uploads (ear_ratio, perclos, blink_rate, blink_dur, drowsy_frac). drowsy_frac comes from the
     FINAL Stage 2 model (C.EDGE_VARIANT).
  2. Each subject's state videos are joined in EVERY possible order, so the order carries no
     information about what comes next.
  3. The target is the TRUE video label, not the SVM output: 1 if any record in the next
     5 minutes comes from the drowsy video.
  4. The subject split is the same 34 / 7 / 7 split used for Stage 2 (windows_split.csv). The test
     subjects are never used for training or early stopping.
  5. The LSTM is compared with a persistence baseline (mean drowsy_frac over the last 5 minutes),
     and AUC is also reported for sequences whose last 5 minutes contained no drowsy record, which
     is the true "early warning" case.

Run from the code folder (same folder as config.py):
    pip install tensorflow
    python 11_lstm_benchmark.py
Outputs: models/lstm_benchmark.keras, outputs/lstm_benchmark.json, outputs/lstm_benchmark.md
"""
import argparse
import itertools
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

import config as C

FEATURES = C.LSTM_FEATURES  # ear_ratio, perclos, blink_rate, blink_dur, drowsy_frac
STATES = ["alert", "low_vigilant", "drowsy"]


def load_records():
    """10 s records per state video, plus the true label of each record."""
    windows = pd.read_csv(C.OUT_DIR / "windows_split.csv", keep_default_na=False)
    windows = windows[windows.label_name.isin(STATES) & windows.split.isin(["train", "val", "test"])]
    variant = getattr(C, "EDGE_VARIANT", "adaptive")
    model = joblib.load(C.MODEL_DIR / f"window_svm_{variant}.joblib")
    windows["pred"] = (model["pipeline"].decision_function(windows[model["features"]])
                       >= model["threshold"]).astype(float)
    print(f"drowsy_frac from Stage 2 model: window_svm_{variant}.joblib")

    pieces = {}  # (subject, state) -> records, video parts kept in file order
    for (subject, state), part in windows.groupby(["subject", "label_name"]):
        records = []
        for _, video in sorted(part.groupby("path"), key=lambda kv: kv[0]):
            bucket = (video.t_end // C.UPLOAD_INTERVAL_S).astype(int)
            rec = video.groupby(bucket).agg(
                ear_ratio=("a_ear_mean_long", "mean"), perclos=("a_perclos", "mean"),
                blink_rate=("a_blink_rate", "mean"), blink_dur=("a_blink_dur", "mean"),
                drowsy_frac=("pred", "mean"))
            records.append(rec)
        rec = pd.concat(records, ignore_index=True)
        rec["is_drowsy"] = float(state == "drowsy")
        pieces[(subject, state)] = rec
    split = windows.groupby("subject").split.first().to_dict()
    return pieces, split


def sessions_for(subject, pieces):
    """Every ordering of the subject's state videos, joined end to end."""
    states = [s for s in STATES if (subject, s) in pieces]
    for order in itertools.permutations(states):
        yield pd.concat([pieces[(subject, s)] for s in order], ignore_index=True), order


def make_sequences(session, seq_len, horizon, stride):
    feats = session[FEATURES].to_numpy(np.float32)
    feats = np.nan_to_num(feats, nan=0.0)
    truth = session["is_drowsy"].to_numpy()
    X, y, past_drowsy = [], [], []
    for start in range(0, len(session) - seq_len - horizon + 1, stride):
        end = start + seq_len
        X.append(feats[start:end])
        y.append(float(truth[end:end + horizon].max()))
        past_drowsy.append(bool(truth[start:end].max()))
    return X, y, past_drowsy


def build(pieces, split, stride):
    data = {s: {"X": [], "y": [], "past": [], "subject": []} for s in ["train", "val", "test"]}
    for subject in sorted({k[0] for k in pieces}):
        part = split.get(subject)
        if part not in data:
            continue
        for session, _ in sessions_for(subject, pieces):
            X, y, past = make_sequences(session, C.LSTM_SEQ_LEN, C.LSTM_HORIZON, stride)
            data[part]["X"] += X
            data[part]["y"] += y
            data[part]["past"] += past
            data[part]["subject"] += [subject] * len(X)
    for part in data.values():
        part["X"] = np.array(part["X"], dtype=np.float32)
        part["y"] = np.array(part["y"], dtype=np.float32)
        part["past"] = np.array(part["past"], dtype=bool)
        part["subject"] = np.array(part["subject"])
    return data


def build_model(seq_len, n_features):
    import tensorflow as tf
    layers = tf.keras.layers
    tf.keras.utils.set_random_seed(C.SEED)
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


def safe_auc(y, score):
    return float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None


def evaluate(y, prob, baseline, past):
    early = ~past
    return {
        "sequences": int(len(y)),
        "positive_share": float(y.mean()),
        "lstm_auc": safe_auc(y, prob),
        "lstm_mae": float(mean_absolute_error(y, prob)),
        "lstm_accuracy_at_0.5": float(((prob >= 0.5) == y).mean()),
        "persistence_auc": safe_auc(y, baseline),
        "early_warning_sequences": int(early.sum()),
        "early_warning_positive_share": float(y[early].mean()) if early.any() else None,
        "lstm_auc_early_warning": safe_auc(y[early], prob[early]),
        "persistence_auc_early_warning": safe_auc(y[early], baseline[early]),
    }


def fmt(v):
    return "n/a" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--stride", type=int, default=3, help="records between sequence starts (3 = 30 s)")
    args = ap.parse_args()

    pieces, split = load_records()
    data = build(pieces, split, args.stride)
    for name, part in data.items():
        print(f"{name}: {len(part['y'])} sequences, {np.unique(part['subject']).size} subjects, "
              f"{part['y'].mean():.0%} positive")
    if min(len(p["y"]) for p in data.values()) == 0:
        raise SystemExit("A split has no sequences. Each state video needs about 10 minutes of records.")

    mean = data["train"]["X"].reshape(-1, len(FEATURES)).mean(0)
    std = data["train"]["X"].reshape(-1, len(FEATURES)).std(0) + 1e-6
    for part in data.values():
        part["Xs"] = (part["X"] - mean) / std

    model, tf = build_model(C.LSTM_SEQ_LEN, len(FEATURES))
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    history = model.fit(data["train"]["Xs"], data["train"]["y"],
                        validation_data=(data["val"]["Xs"], data["val"]["y"]),
                        epochs=args.epochs, batch_size=64, callbacks=[stop], verbose=2)

    results = {"data": "UTA-RLDD benchmark sessions, all video orders, true labels",
               "stage2_model": getattr(C, "EDGE_VARIANT", "adaptive"),
               "seq_len_minutes": C.LSTM_SEQ_LEN * C.UPLOAD_INTERVAL_S / 60,
               "horizon_minutes": C.LSTM_HORIZON * C.UPLOAD_INTERVAL_S / 60,
               "epochs_run": len(history.history["loss"]), "target_auc": C.TARGETS["auc"],
               "subjects": {k: int(np.unique(v["subject"]).size) for k, v in data.items()}}
    drowsy_col = FEATURES.index("drowsy_frac")
    for name in ["val", "test"]:
        part = data[name]
        prob = model.predict(part["Xs"], verbose=0).ravel()
        baseline = part["X"][:, :, drowsy_col].mean(1)
        results[name] = evaluate(part["y"], prob, baseline, part["past"])
        if name == "test":
            per = {}
            for s in np.unique(part["subject"]):
                m = part["subject"] == s
                per[str(s)] = {"lstm_auc": safe_auc(part["y"][m], prob[m]),
                               "lstm_mae": float(mean_absolute_error(part["y"][m], prob[m]))}
            results["test_per_subject"] = per

    C.MODEL_DIR.mkdir(exist_ok=True)
    model.save(C.MODEL_DIR / "lstm_benchmark.keras")
    # the dashboard needs the same scaling to use this model (drowsy/cloud_app.py)
    (C.MODEL_DIR / "lstm_benchmark_scaler.json").write_text(
        json.dumps({"mean": mean.tolist(), "std": std.tolist(), "features": FEATURES}))
    (C.OUT_DIR / "lstm_benchmark.json").write_text(json.dumps(results, indent=2))

    t = results["test"]
    lines = [
        "# LSTM forecasting on UTA-RLDD benchmark sessions",
        "",
        f"History {results['seq_len_minutes']:.0f} min, horizon {results['horizon_minutes']:.0f} min. "
        f"Subjects: {results['subjects']}. Epochs run: {results['epochs_run']}.",
        "",
        "| Test result | LSTM | Persistence baseline |",
        "| --- | --- | --- |",
        f"| AUC, all sequences ({t['sequences']}) | {fmt(t['lstm_auc'])} | {fmt(t['persistence_auc'])} |",
        f"| AUC, early warning only ({t['early_warning_sequences']}) | {fmt(t['lstm_auc_early_warning'])} "
        f"| {fmt(t['persistence_auc_early_warning'])} |",
        f"| MAE | {fmt(t['lstm_mae'])} | |",
        "",
        f"Target AUC: {C.TARGETS['auc']}. Positive share in test: {t['positive_share']:.1%}.",
        "",
        "| Test subject | LSTM AUC | LSTM MAE |",
        "| --- | --- | --- |",
    ] + [f"| {s} | {fmt(v['lstm_auc'])} | {fmt(v['lstm_mae'])} |" for s, v in results["test_per_subject"].items()]
    (C.OUT_DIR / "lstm_benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
