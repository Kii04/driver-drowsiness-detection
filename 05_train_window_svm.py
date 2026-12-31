"""STEP 5: train Stage 2, the temporal drowsiness SVM, with grid search (proposal 3.7.2).

Three variants are trained so Chapter 4 can show what each design choice adds:
  adaptive_plus_eye  the proposed system (deployed on the Raspberry Pi)
  adaptive           adaptive EAR without the image model
  fixed              fixed EAR threshold, the conventional baseline
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

import config as C
from drowsy.features import VARIANTS
from drowsy.splits import group_split


def best_threshold(scores, y):
    """Decision threshold with the best F1 on VALIDATION data, never test data."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 97)))
    results = [(f1_score(y, scores >= c, zero_division=0), -abs(c), c) for c in candidates]
    return float(max(results)[2])


def limit_rows(df, cap):
    if len(df) <= cap:
        return df
    share = cap / len(df)
    return pd.concat([g.sample(max(1, int(len(g) * share)), random_state=C.SEED)
                      for _, g in df.groupby(["subject", "y"])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small grid for a trial run")
    args = ap.parse_args()

    windows = pd.read_csv(C.OUT_DIR / "windows.csv", keep_default_na=False)
    binary = windows[windows.label_name.isin(C.LABEL_VALUES)].copy()
    binary["y"] = binary.label_name.map(C.LABEL_VALUES)
    binary["split"] = group_split(binary.subject, binary.y)

    # Split the whole table, so low-vigilant windows of a test subject stay in test.
    windows["split"] = windows.subject.map(binary.groupby("subject").split.first()).fillna("unused")
    windows["y"] = windows.label_name.map(C.LABEL_VALUES)
    windows.to_csv(C.OUT_DIR / "windows_split.csv", index=False)
    print(binary.groupby(["split", "label_name"]).size().to_string())
    print("Subjects:", binary.groupby("split").subject.nunique().to_dict())

    if binary.eye_prob.nunique() <= 1:
        print("eye_prob is constant (no Stage 1 model), so adaptive_plus_eye equals adaptive.")

    train = limit_rows(binary[binary.split == "train"], C.MAX_TRAIN_WINDOWS)
    val = binary[binary.split == "val"]
    grid = [{"svm__kernel": ["rbf"], "svm__C": [1], "svm__gamma": ["scale"]}] if args.quick else C.SVM_GRID
    folds = min(5, train.subject.nunique())

    C.MODEL_DIR.mkdir(exist_ok=True)
    for variant, columns in VARIANTS.items():
        pipe = Pipeline([("scale", MinMaxScaler()),  # fitted on training data only
                         ("svm", SVC(class_weight="balanced", cache_size=500))])
        search = GridSearchCV(pipe, grid, scoring="f1", cv=GroupKFold(folds), n_jobs=-1)
        search.fit(train[columns], train.y, groups=train.subject)
        threshold = best_threshold(search.best_estimator_.decision_function(val[columns]), val.y.to_numpy())
        joblib.dump({"pipeline": search.best_estimator_, "threshold": threshold, "features": columns,
                     "variant": variant, "best_params": search.best_params_},
                    C.MODEL_DIR / f"window_svm_{variant}.joblib")
        print(f"{variant}: {search.best_params_}, cross-validated F1 {search.best_score_:.3f}, threshold {threshold:.3f}")


if __name__ == "__main__":
    main()
