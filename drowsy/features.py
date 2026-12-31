"""Temporal window features. Training and the Raspberry Pi both call these same functions,
so the model sees features computed identically in both places."""
import numpy as np

import config as C

BASE_NAMES = ["ear_mean", "ear_std", "ear_min", "ear_slope", "closed_frac", "perclos",
              "blink_rate", "blink_dur", "longest_closure", "ear_mean_long"]
ADAPTIVE_COLS = [f"a_{n}" for n in BASE_NAMES]
FIXED_COLS = [f"f_{n}" for n in BASE_NAMES]
VARIANTS = {
    "adaptive_plus_eye": ADAPTIVE_COLS + ["eye_prob"],  # proposed system
    "adaptive": ADAPTIVE_COLS,                          # shows what Stage 1 adds
    "fixed": FIXED_COLS,                                # shows what adaptive EAR adds
}


def closure_runs(t, closed):
    """Durations of continuous eye closures. A gap in time (lost face) ends a run."""
    runs, start, prev = [], None, None
    for ti, c in zip(t, closed):
        if start is not None and ti - prev > 0.5:
            runs.append(prev - start)
            start = None
        if c and start is None:
            start = ti
        elif not c and start is not None:
            runs.append(ti - start)
            start = None
        prev = ti
    if start is not None:
        runs.append(prev - start)
    return runs


def _features(t, ear, threshold, scale, short_s):
    closed = ear < threshold
    span = max(t[-1] - t[0], 1e-6)
    short = t >= t[-1] - short_s
    e = ear[short] / scale
    ts = t[short]
    slope = float(np.polyfit(ts - ts[0], e, 1)[0]) if e.size >= 3 and np.ptp(ts) > 0 else 0.0
    runs = closure_runs(t, closed)
    blinks = [r for r in runs if r <= C.BLINK_MAX_S]
    return [float(e.mean()), float(e.std()), float(e.min()), slope,
            float(closed[short].mean()), float(closed.mean()),
            len(blinks) * 60.0 / span,
            float(np.mean(blinks)) if blinks else 0.0,
            float(max(runs)) if runs else 0.0,
            float((ear / scale).mean())]


def window_features(t, ear, eye_prob, baseline, short_s=C.SHORT_WINDOW_S):
    """t, ear and eye_prob hold only frames where a face was found, oldest first, covering
    the last LONG_WINDOW_S. Returns a dict with adaptive (a_) and fixed (f_) features."""
    t, ear, eye_prob = map(lambda a: np.asarray(a, dtype=float), (t, ear, eye_prob))
    a = _features(t, ear, C.ADAPTIVE_K * baseline, baseline, short_s)
    f = _features(t, ear, C.FIXED_EAR_THRESHOLD, 1.0, short_s)
    out = dict(zip(ADAPTIVE_COLS, a))
    out.update(zip(FIXED_COLS, f))
    prob = eye_prob[t >= t[-1] - short_s]
    prob = prob[np.isfinite(prob)]
    out["eye_prob"] = float(prob.mean()) if prob.size else 0.0
    return out


def build_windows(df, baseline, step_s=C.WINDOW_STEP_S):
    """Slide over one video's per-frame table. Yields feature dicts with window metadata."""
    expected = C.SHORT_WINDOW_S * C.TARGET_FPS
    valid = df[df["face"] == 1]
    t_all, ear_all = valid["t"].to_numpy(), valid["ear"].to_numpy()
    prob_all = valid["eye_prob"].to_numpy()
    lab_all = valid["frame_label"].to_numpy() if "frame_label" in valid else None
    if t_all.size == 0:
        return
    end = C.MIN_CONTEXT_S
    while end <= t_all[-1] + 1e-6:
        lo, hi = np.searchsorted(t_all, [end - C.LONG_WINDOW_S, end], side="right")
        short_lo = np.searchsorted(t_all, end - C.SHORT_WINDOW_S, side="right")
        if (hi - short_lo) >= expected * (1 - C.MAX_MISSING_FRACTION) and hi - lo >= 3:
            row = window_features(t_all[lo:hi], ear_all[lo:hi], prob_all[lo:hi], baseline)
            row["t_end"] = float(end)
            if lab_all is not None:
                short_labels = lab_all[short_lo:hi]
                short_labels = short_labels[short_labels >= 0]
                row["frame_label"] = int(short_labels.mean() >= 0.5) if short_labels.size else -1
            yield row
        end += step_s
