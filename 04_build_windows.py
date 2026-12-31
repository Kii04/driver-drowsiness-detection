"""STEP 4: calibrate each subject's baseline EAR, then slide windows over each video."""
import hashlib

import numpy as np
import pandas as pd

import config as C
from drowsy.ear import baseline_from_alert
from drowsy.features import build_windows

import importlib
frames_path = importlib.import_module("03_extract_video_features").frames_path


def subject_of(row):
    if row.subject:
        return f"{row.dataset}/{row.subject}"
    return f"{row.dataset}/video_{hashlib.sha1(row.path.encode()).hexdigest()[:8]}"


def session_baseline(table):
    """Fallback: the start of the video, as on the live system."""
    start = table[(table.face == 1) & (table.t <= C.CALIBRATION_SECONDS)]
    return baseline_from_alert(start.ear)


def main():
    df = pd.read_csv(C.OUT_DIR / "manifest.csv", keep_default_na=False)
    df = df[(df.media == "video") & (df.label_name != "")].copy()
    df["subject_key"] = [subject_of(r) for r in df.itertuples()]

    tables = {}
    for row in df.itertuples():
        path = frames_path(row.path)
        if path.exists():
            tables[row.path] = pd.read_csv(path)
    if not tables:
        raise SystemExit("No frame tables found. Run Step 3 first.")

    # Baseline comes from a subject's ALERT footage. Using their drowsy footage would hide
    # the very change we want to detect.
    baselines = {}
    for subject, part in df.groupby("subject_key"):
        alert = []
        for row in part.itertuples():
            table = tables.get(row.path)
            if table is None:
                continue
            valid = table[table.face == 1]
            if row.label_name == "alert":
                alert.append(valid.ear)
            elif row.label_name == "annotated":
                alert.append(valid[valid.frame_label == 0].ear)
        values = pd.concat(alert) if alert else pd.Series(dtype=float)
        if len(values) >= 10:
            baselines[subject] = baseline_from_alert(values)

    rows = []
    for row in df.itertuples():
        table = tables.get(row.path)
        if table is None:
            continue
        source = "subject_alert"
        baseline = baselines.get(row.subject_key)
        if baseline is None:
            source = "video_start"
            try:
                baseline = session_baseline(table)
            except ValueError:
                print(f"Skipped, too few valid frames: {row.path}")
                continue
        for window in build_windows(table, baseline):
            if row.label_name == "annotated":
                label = window.get("frame_label", -1)
                name = {0: "alert", 1: "drowsy"}.get(label, "")
            else:
                name = row.label_name
            if not name:
                continue
            window.pop("frame_label", None)
            window.update(path=row.path, dataset=row.dataset, subject=row.subject_key, label_name=name,
                          baseline=baseline, baseline_source=source)
            rows.append(window)

    if not rows:
        raise SystemExit(f"No windows built. Videos must be longer than {C.MIN_CONTEXT_S:.0f} s.")
    windows = pd.DataFrame(rows)
    out = C.OUT_DIR / "windows.csv"
    windows.to_csv(out, index=False)
    print(f"Wrote {out}: {len(windows)} windows from {windows.subject.nunique()} subjects")
    print(windows.groupby(["dataset", "label_name"]).size().to_string())
    print(f"Baseline EAR across subjects: {np.mean(list(baselines.values() or [np.nan])):.3f} mean")


if __name__ == "__main__":
    main()
