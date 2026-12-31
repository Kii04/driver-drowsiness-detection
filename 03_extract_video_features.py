"""STEP 3: turn every VIDEO into a per-frame table: time, EAR, face found, eye_prob.

Saved per video in outputs/frames/. Safe to stop and rerun: finished videos are skipped.
Stage 1 is applied to the eyes in each frame, which is where the image model joins the video data.
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

import config as C
from drowsy.ear import ear_from_landmarks
from drowsy.eye_state import EyeStateScorer
from drowsy.labels import read_annotation
from drowsy.landmarks import get_detector
from drowsy.preprocess import iter_video, prepare


def frames_path(video):
    return C.OUT_DIR / "frames" / (hashlib.sha1(video.encode()).hexdigest()[:16] + ".csv.gz")


def extract(video, annotation, scorer, max_seconds=None):
    cap = cv2.VideoCapture(video)
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    labels = read_annotation(annotation) if annotation else None
    detector, rows = get_detector(video=True), []
    for t, raw in iter_video(video, max_seconds=max_seconds):
        frame = prepare(raw)
        lm = detector(frame, int(t * 1000))
        row = {"t": round(t, 4), "face": 0, "ear_r": np.nan, "ear_l": np.nan, "ear": np.nan,
               "eye_prob": np.nan, "frame_label": -1}
        if lm is not None:
            right, left, mean = ear_from_landmarks(lm)
            if np.isfinite(mean):
                row.update(face=1, ear_r=right, ear_l=left, ear=mean, eye_prob=scorer.score(frame, lm))
        if labels:
            index = int(round(t * source_fps))
            if index < len(labels):
                row["frame_label"] = labels[index]
        rows.append(row)
    detector.close()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=None, help="use only the start of each video, for a trial run")
    args = ap.parse_args()

    df = pd.read_csv(C.OUT_DIR / "manifest.csv", keep_default_na=False)
    videos = df[(df.media == "video") & (df.label_name != "")]
    if videos.empty:
        raise SystemExit("No labelled videos in the manifest. Stage 2 needs video.")
    model_file = C.MODEL_DIR / "eye_state_svm.joblib"
    scorer = EyeStateScorer(joblib.load(model_file) if model_file.exists() else None)
    if scorer.model is None:
        print("No Stage 1 model found, so eye_prob stays empty.")

    (C.OUT_DIR / "frames").mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(videos.itertuples(), 1):
        out = frames_path(row.path)
        if out.exists():
            print(f"[{i}/{len(videos)}] done already: {row.path}")
            continue
        try:
            table = extract(row.path, row.annotation, scorer, args.max_seconds)
        except IOError as err:
            print(f"[{i}/{len(videos)}] SKIPPED: {err}")
            continue
        temp = out.with_name(out.name + ".tmp.csv.gz")
        table.to_csv(temp, index=False)
        Path(temp).replace(out)  # a stopped run cannot leave a half-written file marked as done
        rate = table.face.mean() if len(table) else 0
        print(f"[{i}/{len(videos)}] {len(table)} frames, face found in {rate:.0%}: {row.path}")


if __name__ == "__main__":
    main()
