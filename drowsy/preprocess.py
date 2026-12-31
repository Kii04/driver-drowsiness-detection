"""Frame handling shared by image, video and live input (proposal 3.5.1)."""
import cv2
import numpy as np

import config as C

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def letterbox(frame, size=C.FRAME_SIZE):
    """Resize to 640x480 without stretching. Stretching would change EAR, because EAR
    divides a vertical distance by a horizontal one, and the source videos are not all 4:3."""
    tw, th = size
    h, w = frame.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((th, tw, 3), dtype=resized.dtype)
    x, y = (tw - nw) // 2, (th - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def enhance_if_dark(frame):
    """Histogram equalisation "when required": only on dark frames, on brightness only."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if grey.mean() >= C.DARK_FRAME_LUMA:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def prepare(frame):
    return enhance_if_dark(letterbox(frame))


def iter_video(path, target_fps=C.TARGET_FPS, max_seconds=None):
    """Yield (t_seconds, frame) at target_fps using video time, so videos with other
    frame rates, including UTA-RLDD's below 30 fps, all end up on the same time base."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 1 <= fps <= 240 else 30.0
    step, next_t, index = 1.0 / target_fps, 0.0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = index / fps
            index += 1
            if t + 1e-6 < next_t:
                continue
            next_t += step
            if max_seconds and t > max_seconds:
                break
            yield t, frame
    finally:
        cap.release()
