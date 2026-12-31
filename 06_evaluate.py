"""STEP 6: final evaluation on unseen TEST subjects, against the targets in Table 3.2.

Writes outputs/evaluation.json, outputs/evaluation.md and a confusion matrix image.
Run this once, after all tuning is finished. Tuning on test results invalidates them.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

import config as C
from drowsy.features import VARIANTS


def score(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
            "missed_detection_rate": fn / (fn + tp) if fn + tp else 0.0,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def predict(model, table):
    return (model["pipeline"].decision_function(table[model["features"]]) >= model["threshold"]).astype(int)


def rule_comparison(val, test):
    """Section 3.8.4: the same PERCLOS rule using adaptive vs fixed eye closure.
    The cut-off is chosen on validation subjects, then applied to test subjects."""
    out = {}
    for name, column in (("adaptive_threshold", "a_perclos"), ("fixed_threshold", "f_perclos")):
        cuts = np.unique(np.quantile(val[column], np.linspace(0, 1, 101)))
        best = max(cuts, key=lambda c: f1_score(val.y, val[column] >= c, zero_division=0))
        out[name] = {"perclos_cutoff": float(best), **score(test.y, (test[column] >= best).astype(int))}
    return out


def main():
    windows = pd.read_csv(C.OUT_DIR / "windows_split.csv", keep_default_na=False)
    binary = windows[windows.label_name.isin(C.LABEL_VALUES)].copy()
    binary["y"] = binary.label_name.map(C.LABEL_VALUES).astype(int)
    val, test = binary[binary.split == "val"], binary[binary.split == "test"]

    results = {"test_subjects": sorted(test.subject.unique()), "test_windows": len(test), "variants": {}}
    for variant in VARIANTS:
        model = joblib.load(C.MODEL_DIR / f"window_svm_{variant}.joblib")
        pred = predict(model, test)
        results["variants"][variant] = score(test.y, pred)
        if variant == C.EDGE_VARIANT:  # details for the final model chosen in config.py
            results["by_dataset"] = {d: score(p.y, predict(model, p)) for d, p in test.groupby("dataset")}
            results["by_subject"] = {s: score(p.y, predict(model, p)) for s, p in test.groupby("subject")}
            low = windows[(windows.label_name == "low_vigilant") & (windows.split == "test")]
            if len(low):
                results["low_vigilant_flagged_as_drowsy"] = float(predict(model, low).mean())
            fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=200)
            ConfusionMatrixDisplay.from_predictions(test.y, pred, display_labels=["Alert", "Drowsy"],
                                                    cmap="Blues", colorbar=False, ax=ax)
            ax.set_title(f"Stage 2 SVM ({C.EDGE_VARIANT}) on unseen test subjects", fontsize=10)
            fig.tight_layout()
            fig.savefig(C.OUT_DIR / "confusion_matrix.png")
            plt.close(fig)

    results["adaptive_validation"] = rule_comparison(val, test)
    (C.OUT_DIR / "evaluation.json").write_text(json.dumps(results, indent=2))

    results["final_model"] = C.EDGE_VARIANT
    main_result = results["variants"][C.EDGE_VARIANT]
    lines = ["# Evaluation on unseen test subjects", "",
             f"{len(results['test_subjects'])} subjects, {len(test)} windows. Final model: {C.EDGE_VARIANT}.", "",
             "| Metric | Target (Table 3.2) | Result | Met? |", "| --- | --- | --- | --- |"]
    for metric in ("accuracy", "precision", "recall", "f1"):
        value, target = main_result[metric], C.TARGETS[metric]
        lines.append(f"| {metric} | {target:.0%} | {value:.1%} | {'Yes' if value >= target else 'No'} |")
    lines += ["", "| Variant | Accuracy | Precision | Recall | F1 | False alarm rate | Missed detection rate |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    rows = dict(results["variants"], **{f"rule: {k}": v for k, v in results["adaptive_validation"].items()})
    for name, r in rows.items():
        lines.append(f"| {name} | {r['accuracy']:.1%} | {r['precision']:.1%} | {r['recall']:.1%} | {r['f1']:.1%} "
                     f"| {r['false_alarm_rate']:.1%} | {r['missed_detection_rate']:.1%} |")
    report = "\n".join(lines) + "\n"
    (C.OUT_DIR / "evaluation.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()