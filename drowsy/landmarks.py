"""MediaPipe Face Mesh wrapper.

Newer MediaPipe releases removed `mp.solutions`, so this supports both APIs:
  legacy  mp.solutions.face_mesh.FaceMesh           (needs no model file)
  tasks   vision.FaceLandmarker + face_landmarker.task (model downloaded in Step 0)
Both return the same array: N x 2 landmark positions in PIXELS.
"""
import importlib
import os
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


class LegacyFaceMesh:
    def __init__(self, video=True):
        import mediapipe as mp
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=not video, max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def __call__(self, bgr, timestamp_ms=None):
        h, w = bgr.shape[:2]
        res = self.mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None
        pts = res.multi_face_landmarks[0].landmark
        return np.array([(p.x * w, p.y * h) for p in pts], dtype=np.float32)

    def close(self):
        self.mesh.close()


class TasksFaceMesh:
    def __init__(self, video=True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Download face_landmarker.task to {MODEL_PATH} (README Step 0)")
        self.mp = mp
        self.video = video
        self._last_ts = -1
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), running_mode=mode, num_faces=1))

    def __call__(self, bgr, timestamp_ms=None):
        h, w = bgr.shape[:2]
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.video:
            ts = max(int(timestamp_ms or 0), self._last_ts + 1)  # must strictly increase
            self._last_ts = ts
            res = self.det.detect_for_video(image, ts)
        else:
            res = self.det.detect(image)
        if not res.face_landmarks:
            return None
        return np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float32)

    def close(self):
        self.det.close()


def get_detector(video=True):
    # Lets the automated tests run without a camera or the MediaPipe model.
    test_backend = os.environ.get("DROWSY_TEST_BACKEND")
    if test_backend:
        return importlib.import_module(test_backend).FakeFaceMesh(video=video)
    import mediapipe as mp
    return LegacyFaceMesh(video) if hasattr(mp, "solutions") else TasksFaceMesh(video)
