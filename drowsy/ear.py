"""Eye Aspect Ratio and adaptive threshold (proposal 2.4.2, 3.5.3)."""
import numpy as np

import config as C

# Face Mesh indices in EAR order: outer corner, top, top, inner corner, bottom, bottom
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]


def eye_aspect_ratio(pts):
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|). pts is 6 x 2 in pixels."""
    p1, p2, p3, p4, p5, p6 = pts
    width = np.linalg.norm(p1 - p4)
    if width < 1e-6:
        return float("nan")
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * width))


def ear_from_landmarks(lm):
    """Return (right_ear, left_ear, mean_ear)."""
    r = eye_aspect_ratio(lm[RIGHT_EYE])
    l = eye_aspect_ratio(lm[LEFT_EYE])
    return r, l, (r + l) / 2.0


def baseline_from_alert(ear_values):
    """Baseline = median of the open-eye frames. The lowest 20% are dropped first, so
    blinks during calibration do not pull the baseline down."""
    ear = np.asarray(ear_values, dtype=float)
    ear = ear[np.isfinite(ear)]
    if ear.size < 10:
        raise ValueError("Not enough valid EAR values to calibrate")
    return float(np.median(ear[ear >= np.percentile(ear, 20)]))


def adaptive_threshold(baseline, k=C.ADAPTIVE_K):
    return float(baseline * k)
