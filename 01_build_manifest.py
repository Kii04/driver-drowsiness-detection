"""STEP 1: find every image and video under data/ and list it in outputs/manifest.csv.

Each folder directly under data/ is one dataset, for example data/UTA-RLDD and data/NTHU-DDD.
Open the CSV afterwards and correct any wrong label or subject by hand.

Files moved off the computer (for example to a pendrive) stay in the list if they were already
processed: videos whose features are saved in outputs/frames, and images from the previous list.
So you can free disk space, add new data, and keep everything that was already extracted.
"""
import argparse
import importlib
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C
from drowsy.labels import IMAGE_EXT, VIDEO_EXT, annotation_for, infer_label, infer_subject
from drowsy.landmarks import get_detector
from drowsy.preprocess import prepare


def scan(root):
    rows = []
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(dataset_dir.rglob("*")):
            ext = path.suffix.lower()
            if ext not in VIDEO_EXT | IMAGE_EXT:
                continue
            media = "video" if ext in VIDEO_EXT else "image"
            annotation = annotation_for(path) if media == "video" else ""
            label = infer_label(path, dataset_dir)
            rows.append({"path": str(path), "media": media, "dataset": dataset_dir.name,
                         "subject": infer_subject(path, dataset_dir),
                         "label_name": label or ("annotated" if annotation else ""),
                         "annotation": annotation, "image_mode": ""})
    return pd.DataFrame(rows)


def detect_image_mode(paths, sample=50):
    """Run Face Mesh on a sample. Mostly faces found = full-face images, otherwise eye crops."""
    random.seed(C.SEED)
    chosen = random.sample(paths, min(sample, len(paths)))
    detector, found, read = get_detector(video=False), 0, 0
    for path in chosen:
        image = cv2.imread(path)
        if image is None:
            continue
        read += 1
        found += detector(prepare(image)) is not None
    detector.close()
    rate = found / read if read else 0.0
    return ("face" if rate >= C.FACE_MODE_MIN_RATE else "eye"), rate


def keep_processed(df, previous_path):
    """Rows from the previous list whose files are gone but whose work is saved."""
    if not previous_path.exists():
        return df, 0
    frames_path = importlib.import_module("03_extract_video_features").frames_path
    old = pd.read_csv(previous_path, keep_default_na=False)
    old = old[~old.path.isin(df.path)]
    old = old[[not Path(p).exists() for p in old.path]]
    keep = old[(old.media == "image").to_numpy() | np.array([frames_path(p).exists() for p in old.path], dtype=bool)]
    return pd.concat([df, keep[df.columns]], ignore_index=True), len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.DATA_DIR))
    ap.add_argument("--forget-missing", action="store_true",
                    help="drop files that are no longer on disk, even if they were processed")
    args = ap.parse_args()
    root = Path(args.root)
    if not root.exists():
        raise SystemExit(f"Folder not found: {root}. Put your datasets there first.")
    df = scan(root)
    if df.empty:
        raise SystemExit(f"No images or videos found under {root}")

    for dataset, part in df[df.media == "image"].groupby("dataset"):
        mode, rate = detect_image_mode(part.path.tolist())
        df.loc[part.index, "image_mode"] = mode
        print(f"{dataset}: faces found in {rate:.0%} of sampled images, treating images as '{mode}'")

    C.OUT_DIR.mkdir(exist_ok=True)
    out = C.OUT_DIR / "manifest.csv"
    if not args.forget_missing:
        df, kept = keep_processed(df, out)
        if kept:
            print(f"Kept {kept} files that are no longer on disk but were already processed.")
    df["on_disk"] = ["yes" if Path(p).exists() else "no" for p in df.path]
    df.to_csv(out, index=False)

    print(f"\nWrote {out}\n")
    print(df.groupby(["dataset", "media", "label_name"]).size().to_string())
    print("\nVideos on disk vs moved away (already processed):")
    print(df[df.media == "video"].groupby(["dataset", "on_disk"]).size().to_string())
    print("\nSubject ids per dataset (check that these are real people, not file-name prefixes):")
    print(df[df.subject != ""].groupby("dataset").subject.nunique().to_string())
    for problem, mask in (("no label", df.label_name == ""), ("no subject id", df.subject == "")):
        if mask.any():
            print(f"\nWARNING: {mask.sum()} files have {problem}. Example: {df[mask].path.iloc[0]}")
    if (df.subject == "").any():
        print("Without subject ids, frames of one person can reach both train and test, which "
              "inflates accuracy. Fill the subject column if the dataset provides ids.")


if __name__ == "__main__":
    main()