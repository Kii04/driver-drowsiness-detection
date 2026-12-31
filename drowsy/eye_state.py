"""Stage 1: HOG + linear SVM on an eye crop. Works on eye-only images, on eyes cropped from
full-face images, and on eyes cropped from video frames, which is how images feed into video."""
import cv2
import numpy as np
from skimage.feature import hog

import config as C
from drowsy.ear import LEFT_EYE, RIGHT_EYE


def _crop_eye(frame, lm, indices):
    corners = lm[[indices[0], indices[3]]]
    cx, cy = corners.mean(axis=0)
    width = np.linalg.norm(corners[0] - corners[1]) * 1.5
    if width < 4:
        return None
    half_w, half_h = width / 2, width * (C.EYE_CROP_SIZE[1] / C.EYE_CROP_SIZE[0]) / 2
    h, w = frame.shape[:2]
    x0, x1 = int(max(cx - half_w, 0)), int(min(cx + half_w, w))
    y0, y1 = int(max(cy - half_h, 0)), int(min(cy + half_h, h))
    return frame[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None


def eye_crops(frame, lm):
    """Right and left eye crops from a frame and its landmarks."""
    crops = [_crop_eye(frame, lm, RIGHT_EYE), _crop_eye(frame, lm, LEFT_EYE)]
    return [c for c in crops if c is not None]


def hog_vector(crop):
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    grey = cv2.equalizeHist(cv2.resize(grey, C.EYE_CROP_SIZE, interpolation=cv2.INTER_AREA))
    return hog(grey, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def augment(image, rng):
    """Training images only (proposal 3.5.6): flip, slight rotation, brightness, Gaussian noise."""
    out = image.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    h, w = out.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), 1.0)
    out = cv2.warpAffine(out, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = out.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.normal(0, 6, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


class PlattLinearSVM:
    """A linear SVM whose scores are turned into probabilities using separate subjects."""

    def __init__(self, svm, calibrator):
        self.svm, self.calibrator = svm, calibrator

    def predict_proba(self, X):
        return self.calibrator.predict_proba(self.svm.decision_function(X).reshape(-1, 1))

    def predict(self, X):
        return self.svm.predict(X)


class EyeStateScorer:
    """Returns P(drowsy-looking eye) for one frame, or NaN if there is no model or no eye."""

    def __init__(self, model=None):
        self.model = model

    def score_crops(self, crops):
        if self.model is None or not crops:
            return float("nan")
        X = np.vstack([hog_vector(c) for c in crops])
        return float(self.model.predict_proba(X)[:, 1].mean())

    def score(self, frame, lm):
        return self.score_crops(eye_crops(frame, lm))
