"""Work out label and subject from folder and file names. Results go in manifest.csv,
which you can correct by hand before training."""
import re
from pathlib import Path

import config as C

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mts", ".wmv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_from_text(text):
    """Return alert, low_vigilant, drowsy or None. Order matters: 'notdrowsy' contains 'drowsy'."""
    text = text.lower()
    for words, name in ((C.LOW_VIGILANT_WORDS, "low_vigilant"), (C.ALERT_WORDS, "alert"),
                        (C.DROWSY_WORDS, "drowsy")):
        if any(w in text for w in words):
            return name
    return None


# UTA-RLDD names: 0.mp4, 5.mov, 10.mov, and occasionally a state split into parts: 10_1.mp4, 10_2.mp4
UTA_STEM = re.compile(r"^(0|5|10)(?:[_\-]\d{1,2})?$")


def infer_label(path, root):
    path, root = Path(path), Path(root)
    m = UTA_STEM.match(path.stem)
    if m:
        return C.UTA_STEM_LABELS[m.group(1)]
    parts = path.relative_to(root).parts
    for folder in reversed(parts[:-1]):            # nearest folder wins
        name = label_from_text(folder)
        if name:
            return name
    return label_from_text(path.stem)


def infer_subject(path, root):
    """Subject id, or '' if it cannot be worked out. Needed to stop one person's frames
    appearing in both training and testing."""
    path, root = Path(path), Path(root)
    m = None if UTA_STEM.match(path.stem) else re.match(r"^(\d{1,4})[_\-]", path.stem)  # 001_glasses_mix.avi
    if m:
        return f"s{int(m.group(1)):03d}"
    for folder in reversed(path.relative_to(root).parts[:-1]):
        if label_from_text(folder) is None and re.fullmatch(r"(?:[A-Za-z]{0,3}[_\-]?)?\d{1,4}", folder):
            return folder.lower()                  # .../01/0.mp4 or .../P03/alert/x.mp4
    m = re.match(r"^([A-Za-z]{1,4})[_\-]?\d{2,}", path.stem)  # A0123.png
    return m.group(1).lower() if m else ""


def annotation_for(video):
    """NTHU-DDD keeps per-frame labels in a sibling text file ending _drowsiness.txt."""
    video = Path(video)
    for name in (f"{video.stem}_drowsiness.txt", "drowsiness.txt"):
        candidate = video.with_name(name)
        if candidate.exists():
            return str(candidate)
    matches = sorted(video.parent.glob(f"*{video.stem}*drowsiness*.txt"))
    return str(matches[0]) if matches else ""


def read_annotation(path):
    """Annotation is a string of 0s and 1s, one per original video frame."""
    text = Path(path).read_text().strip()
    return [int(c) for c in text if c in "01"]