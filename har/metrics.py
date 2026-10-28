"""Confusion matrix and one-vs-rest metrics for decoded activity windows."""

import numpy as np

from .data import ACTIVITIES


def activity_metrics(truth, prediction, n_states=len(ACTIVITIES)):
    """Return confusion counts and per-activity metrics; undefined ratios are None."""
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.shape != prediction.shape or truth.ndim != 1 or not len(truth):
        raise ValueError("Metrics require matching nonempty vectors")
    counts = np.zeros((n_states, n_states), dtype=int)
    np.add.at(counts, (truth, prediction), 1)
    ratio = lambda a, b: float(a / b) if b else None
    rows = []
    for s in range(n_states):
        tp = int(counts[s, s])
        fn, fp = int(counts[s].sum() - tp), int(counts[:, s].sum() - tp)
        tn = int(counts.sum()) - tp - fn - fp
        rows.append({"activity": ACTIVITIES[s], "windows": tp + fn,
                     "sensitivity": ratio(tp, tp + fn),
                     "specificity": ratio(tn, tn + fp),
                     "accuracy": ratio(tp + tn, len(truth))})
    return {"confusion": counts, "per_activity": rows,
            "overall_accuracy": float(np.trace(counts) / len(truth))}
