"""Build HMM observation sequences from session files, train on one split, decode the other."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import ACTIVITIES, TARGET_HZ, load_session
from .features import WINDOW_SECONDS, ZScore, transform, window_features
from .hmm import GaussianHMM
from .metrics import activity_metrics


def build_sequences(files, split, clean_root):
    """One sequence per session file; windows are evenly spaced and labelled by their centre sample."""
    out = []
    for f in files[files.split == split].itertuples():
        _, values, labels = load_session(Path(clean_root) / f.file)
        x, starts = window_features(values, TARGET_HZ)
        centre = ((starts + WINDOW_SECONDS / 2) * TARGET_HZ).astype(int)
        out.append({"recording_id": f.recording_id, "file": f.file, "activity": f.activity,
                    "x": transform(x), "t": starts + f.start_s,
                    "y": np.array([ACTIVITIES.index(a) for a in labels[centre]])})
    return out


def sticky_prior(k, dwell_windows=10.0, strength=10.0):
    """Dirichlet pseudocounts worth `strength` windows, expecting ~dwell_windows per activity."""
    prior = np.full((k, k), strength / (dwell_windows * (k - 1)))
    np.fill_diagonal(prior, strength * (1 - 1 / dwell_windows))
    return prior


def train(sequences, max_iter=200, tolerance=1e-6, prior=None):
    """Initialize states from labels, refine with Baum-Welch, then fix state names."""
    scaler = ZScore().fit(np.vstack([s["x"] for s in sequences]))
    xs = [scaler.transform(s["x"]) for s in sequences]
    ys = [s["y"] for s in sequences]
    model = GaussianHMM.from_labels(xs, ys, n_states=len(ACTIVITIES))
    prior = sticky_prior(len(ACTIVITIES)) if prior is None else prior
    model.fit(xs, max_iter=max_iter, tolerance=tolerance, transition_prior=prior)
    if not model.converged:
        raise RuntimeError("Baum-Welch hit the iteration cap before converging")
    model.align_to_training_labels(xs, ys)
    return model, scaler


def evaluate(model, scaler, sequences):
    """Viterbi-decode each unseen sequence and score the windows."""
    truth, pred, rows = [], [], []
    for s in sequences:
        path, _ = model.decode(scaler.transform(s["x"]))
        s["pred"] = path
        truth.extend(s["y"])
        pred.extend(path)
        for t, y, p in zip(s["t"], s["y"], path):
            rows.append({"file": s["file"], "window_start_s": t,
                         "true": ACTIVITIES[y], "predicted": ACTIVITIES[p]})
    return activity_metrics(truth, pred), pd.DataFrame(rows)
