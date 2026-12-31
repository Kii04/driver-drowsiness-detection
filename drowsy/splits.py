"""Subject-wise 70/15/15 split. A random frame-level split would put near-identical frames
of one person in both train and test, which inflates accuracy."""
import numpy as np

import config as C


def group_split(groups, labels, ratios=C.SPLIT, seed=C.SEED, tries=500):
    """Assign whole groups to train/val/test, searching for the assignment closest to the
    target sizes and class balance. Returns an array of 'train', 'val', 'test'."""
    groups, labels = np.asarray(groups), np.asarray(labels)
    uniq = np.unique(groups)
    if uniq.size < 3:
        raise ValueError(f"Need at least 3 subjects to split, found {uniq.size}")
    rng = np.random.default_rng(seed)
    overall = labels.mean()
    best, best_score = None, np.inf
    n_val = max(1, round(uniq.size * ratios[1]))
    n_test = max(1, round(uniq.size * ratios[2]))
    for _ in range(tries):
        order = rng.permutation(uniq)
        sets = {"test": set(order[:n_test]), "val": set(order[n_test:n_test + n_val]),
                "train": set(order[n_test + n_val:])}
        score = 0.0
        for name, ratio in zip(("train", "val", "test"), ratios):
            mask = np.isin(groups, list(sets[name]))
            if mask.sum() == 0 or labels[mask].min() == labels[mask].max():
                score = np.inf
                break
            score += abs(mask.mean() - ratio) + abs(labels[mask].mean() - overall)
        if score < best_score:
            best, best_score = sets, score
    if best is None:
        raise ValueError("No split gives every part both classes. Check labels and subjects.")
    out = np.empty(groups.shape, dtype=object)
    for name, members in best.items():
        out[np.isin(groups, list(members))] = name
    return out
