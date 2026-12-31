"""STEP 10 (stand-in data source): send the UTA-RLDD benchmark to the cloud server as if it came
from drivers' devices, so the dashboards can be built and tested before the Raspberry Pi is ready.

RASPBERRY PI: in the final system, records come from 09_edge_runtime.py running on the Pi in each
car. This script sends the same record format through the same API, marked source="replay", using the
windows from Step 4 and the model chosen in config.EDGE_VARIANT.

Each UTA-RLDD participant becomes one driver (UTA-01, UTA-02, ...) with one session made of their
alert, low-vigilance and drowsy videos in that order. Dates and times of day are SIMULATED, so do not
report time-of-day patterns from this data as findings.

  python 10_replay_benchmark.py                       all participants, to http://127.0.0.1:5000
  python 10_replay_benchmark.py --subjects 5          first 5 participants only
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

import config as C

ORDER = {"alert": 0, "low_vigilant": 1, "drowsy": 2}


def alert_states(video, model):
    """Repeat the edge alert logic on one video's windows: the SVM must agree twice in a row, or the
    eyes must have stayed closed for the whole 2 s window (the rule layer)."""
    pred = (model["pipeline"].decision_function(video[model["features"]]) >= model["threshold"])
    svm_twice = pred & np.concatenate([[False], pred[:-1]])
    rule = video["a_closed_frac"].to_numpy() >= 0.999
    return pred, svm_twice | rule


def build_records(windows, model, subjects=None, days=14, seed=C.SEED):
    """Return a list of 10 s behaviour records in the same format the device uploads."""
    rng = np.random.default_rng(seed)
    today = pd.Timestamp.now(tz=C.TIMEZONE).normalize()
    names = sorted(windows.subject.unique())[:subjects] if subjects else sorted(windows.subject.unique())
    records = []
    for name in names:
        part = windows[windows.subject == name]
        driver = name.replace("UTA-RLDD/", "UTA-").replace("/", "-")
        # simulated start time: a recent day, between 06:00 and 23:00
        start = today - pd.Timedelta(days=int(rng.integers(1, days + 1))) + pd.Timedelta(
            hours=int(rng.integers(6, 23)), minutes=int(rng.integers(0, 60)))
        pieces, offset = [], 0.0
        for _, video in sorted(part.groupby("path"), key=lambda kv: ORDER.get(kv[1].label_name.iloc[0], 3)):
            video = video.sort_values("t_end").copy()
            video["pred"], video["state"] = alert_states(video, model)
            video["clock"] = video.t_end - video.t_end.min() + offset
            offset = video.clock.max() + C.UPLOAD_INTERVAL_S
            pieces.append(video)
        series = pd.concat(pieces, ignore_index=True)
        series["rising"] = series.state & ~series.state.shift(fill_value=False)
        series["bucket"] = (series.clock // C.UPLOAD_INTERVAL_S).astype(int)
        session = f"replay-{driver}-{start:%Y%m%d}"
        for bucket, b in series.groupby("bucket"):
            baseline = float(b.baseline.iloc[0])
            records.append({
                "ts": float(start.timestamp() + bucket * C.UPLOAD_INTERVAL_S),
                "driver": driver, "session": session, "source": "replay",
                "ear": round(float(b.f_ear_mean.mean()), 4), "ear_ratio": round(float(b.a_ear_mean.mean()), 4),
                "baseline": round(baseline, 4), "threshold": round(baseline * C.ADAPTIVE_K, 4),
                "perclos": round(float(b.a_perclos.mean()), 4), "blink_rate": round(float(b.a_blink_rate.mean()), 2),
                "blink_dur": round(float(b.a_blink_dur.mean()), 3),
                "longest_closure": round(float(b.a_longest_closure.max()), 2),
                "drowsy_frac": round(float(b.state.mean()), 3), "svm_result": int(b.pred.iloc[-1]),
                "alerts": int(b.rising.sum()),
            })
    return records


def upload(records, url, api_key, batch=200):
    import requests
    for i in range(0, len(records), batch):
        reply = requests.post(url, json=records[i:i + batch], headers={"X-API-Key": api_key}, timeout=30)
        if reply.status_code != 201:
            raise SystemExit(f"Upload refused ({reply.status_code}): {reply.text[:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("DROWSY_CLOUD_URL", "http://127.0.0.1:5000/api/records"))
    ap.add_argument("--subjects", type=int, help="replay only the first N participants")
    ap.add_argument("--days", type=int, default=14, help="spread sessions over this many past days")
    ap.add_argument("--out", help="write the records to a JSON file instead of uploading")
    args = ap.parse_args()

    windows = pd.read_csv(C.OUT_DIR / "windows.csv", keep_default_na=False)
    model_file = C.MODEL_DIR / f"window_svm_{C.EDGE_VARIANT}.joblib"
    if not model_file.exists():
        raise SystemExit(f"Model not found: {model_file}. Run Step 5 first.")
    records = build_records(windows, joblib.load(model_file), args.subjects, args.days)

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(records, fh)
        print(f"Wrote {len(records)} records to {args.out}")
    else:
        key = os.environ.get("DROWSY_API_KEY")
        if not key:
            raise SystemExit("Set DROWSY_API_KEY to the same device key the server uses.")
        upload(records, args.url, key)
        print(f"Uploaded {len(records)} records to {args.url}")
    drivers = sorted({r["driver"] for r in records})
    print(f"{len(drivers)} drivers ({drivers[0]} to {drivers[-1]}), {sum(r['alerts'] for r in records)} alerts.")
    print("Note: dates and times of day are simulated. Use this data to test the dashboards only.")


if __name__ == "__main__":
    main()
