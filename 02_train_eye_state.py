"""STEP 2: train Stage 1, the frame-level eye-state SVM, from IMAGES.

Handles eye-only images directly and crops the eyes out of full-face images.
If you have no images, skip this step: later steps carry on without the eye_prob feature.

Extracted features are saved in outputs/eye_features.npz, so a rerun skips the slow part.
"""
import argparse
import hashlib
import json
import os

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.svm import LinearSVC

import config as C
from drowsy.eye_state import PlattLinearSVM, augment, eye_crops, hog_vector
from drowsy.landmarks import get_detector
from drowsy.preprocess import prepare
from drowsy.splits import group_split


def assign_groups(df):
    """Use subject ids. If missing, keep runs of consecutive files together as a fallback."""
    groups = df.subject.astype(str).copy()
    missing = groups.isin(["", "nan"])
    for _, part in df.groupby("dataset"):  # one prefix such as "img" across a dataset is not a person
        named = groups[part.index]
        if named[~named.isin(["", "nan"])].nunique() < 3:
            missing[part.index] = True
    if missing.any():
        print(f"WARNING: {missing.sum()} images have no subject id. Grouping consecutive files "
              "instead. This reduces leakage but does not remove it, so state it in your thesis.")
        order = df[missing].sort_values("path").index
        blocks = np.arange(len(order)) // 500
        groups.loc[order] = [f"{df.loc[i, 'dataset']}_{df.loc[i, 'label_name']}_b{b}"
                             for i, b in zip(order, blocks)]
    return (df.dataset + "/" + groups).to_numpy()


def crops_for(path, mode, detector):
    image = cv2.imread(path)
    if image is None:
        return []
    if mode == "eye":
        return [image]
    frame = prepare(image)
    lm = detector(frame)
    return eye_crops(frame, lm) if lm is not None else []


def vectors(df, detector, n_augment=0, seed=C.SEED):
    rng = np.random.default_rng(seed)
    X, y, groups, skipped = [], [], [], 0
    for i, row in enumerate(df.itertuples(), 1):
        if i % 2000 == 0:
            print(f"  {i}/{len(df)} images done", flush=True)
        crops = crops_for(row.path, row.image_mode, detector)
        skipped += not crops
        for crop in crops:
            for version in [crop] + [augment(crop, rng) for _ in range(n_augment)]:
                X.append(hog_vector(version))
                y.append(row.y)
                groups.append(row.group)
    print(f"  {len(df)} images gave {len(X)} eye samples, {skipped} images skipped (no face or unreadable)")
    if not X:
        raise SystemExit("No usable eye samples. Check the manifest and image_mode column.")
    return np.vstack(X), np.array(y, dtype=np.int8), np.array(groups)


def extract_or_load(train, val, test, n_augment):
    """Reuse saved features if they were built from exactly these images and settings."""
    key = hashlib.sha1(json.dumps([n_augment, sorted(train.path), sorted(val.path), sorted(test.path)]).encode())
    path = C.OUT_DIR / "eye_features.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["key"]) == key.hexdigest():
                print(f"Using saved features from {path}")
                return {name: saved[name] for name in saved.files}
        print("Saved features were built from different data, extracting again.")
    detector = get_detector(video=False)
    print("Training images:")
    X_train, y_train, g_train = vectors(train, detector, n_augment=n_augment)
    print("Validation images:")
    X_val, y_val, _ = vectors(val, detector)
    print("Test images:")
    X_test, y_test, _ = vectors(test, detector)
    detector.close()
    data = dict(key=key.hexdigest(), X_train=X_train, y_train=y_train, g_train=g_train,
                X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test)
    temp = path.with_name("eye_features.tmp.npz")
    np.savez(temp, **data)
    os.replace(temp, path)  # a stopped run cannot leave a half-written file behind
    print(f"Saved features to {path}")
    return data


def search_subset(y, groups, limit, seed=C.SEED):
    """Row numbers for the grid search. Choosing C does not need every sample, and using
    fewer keeps memory and time down. The final model still trains on all samples."""
    if len(y) <= limit:
        return np.arange(len(y))
    chosen = np.random.default_rng(seed).choice(len(y), size=limit, replace=False)
    return np.sort(chosen)


def metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(), "samples": int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=20000, help="cap to keep run time manageable")
    ap.add_argument("--augment", type=int, default=1, help="extra augmented copies per training crop")
    ap.add_argument("--search-samples", type=int, default=30000, help="samples used to choose C")
    ap.add_argument("--final-samples", type=int, default=None,
                    help="limit the final model's samples if memory runs out; saved features are still reused")
    ap.add_argument("--jobs", type=int, default=1, help="parallel fits; each one uses more memory")
    args = ap.parse_args()

    df = pd.read_csv(C.OUT_DIR / "manifest.csv", keep_default_na=False)
    df = df[(df.media == "image") & df.label_name.isin(C.LABEL_VALUES)].copy()
    if df.empty:
        print("No labelled images found. Skipping Stage 1.")
        return
    df["y"] = df.label_name.map(C.LABEL_VALUES)
    df["group"] = assign_groups(df)
    df["split"] = group_split(df.group, df.y)
    print(df.groupby(["split", "label_name"]).size().to_string())

    train = df[df.split == "train"]
    train = pd.concat([g.sample(min(len(g), args.max_per_class), random_state=C.SEED)
                       for _, g in train.groupby("y")])

    data = extract_or_load(train, df[df.split == "val"], df[df.split == "test"], args.augment)
    X_train, y_train, g_train = data["X_train"], data["y_train"], data["g_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    base = dict(class_weight="balanced", dual=False, max_iter=5000, random_state=C.SEED)
    subset = search_subset(y_train, g_train, args.search_samples)
    folds = min(5, np.unique(g_train[subset]).size)
    print(f"Choosing C with {len(subset)} samples and {folds} folds...", flush=True)
    search = GridSearchCV(LinearSVC(**base), {"C": [0.01, 0.1, 1]}, scoring="f1",
                          cv=GroupKFold(folds), n_jobs=args.jobs, refit=False)
    search.fit(X_train[subset], y_train[subset], groups=g_train[subset])
    final = search_subset(y_train, g_train, args.final_samples or len(y_train))
    print(f"Best {search.best_params_}, training the final model on {len(final)} samples...", flush=True)
    svm = LinearSVC(**base, **search.best_params_).fit(X_train[final], y_train[final])
    calibrator = LogisticRegression().fit(svm.decision_function(X_val).reshape(-1, 1), y_val)
    model = PlattLinearSVM(svm, calibrator)

    results = {"best_params": search.best_params_, "val": metrics(y_val, model.predict(X_val)),
               "test": metrics(y_test, model.predict(X_test)), "training_samples": int(len(final)), "note": "frame-level result, images only"}
    C.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, C.MODEL_DIR / "eye_state_svm.joblib")
    (C.OUT_DIR / "eye_state_metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["test"], indent=2))


if __name__ == "__main__":
    main()