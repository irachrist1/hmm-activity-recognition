"""Load Sensor Logger exports, harmonize the sampling rate and write one labelled file per session."""

import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ACTIVITIES = ("standing", "walking", "jumping", "still")
CHANNELS = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z",
            "grav_x", "grav_y", "grav_z")
TARGET_HZ = 50
MIN_SECONDS = 5.0
MAX_SECONDS = 10.0


def load_export(folder):
    """Return time (s), a 9-channel array and the measured source rate.

    Sensor Logger on iOS writes user acceleration without gravity (m/s^2) to
    Accelerometer.csv and the raw reading including gravity (g) to
    AccelerometerUncalibrated.csv. Gyroscope is rad/s.
    """
    folder = Path(folder)
    acc = pd.read_csv(folder / "Accelerometer.csv")
    gyro = pd.read_csv(folder / "Gyroscope.csv")
    grav = pd.read_csv(folder / "AccelerometerUncalibrated.csv")
    t = acc["seconds_elapsed"].to_numpy(float)
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{folder.name}: timestamps must strictly increase")
    columns = [acc[a].to_numpy(float) for a in "xyz"]
    for frame in (gyro, grav):
        ft = frame["seconds_elapsed"].to_numpy(float)
        columns += [np.interp(t, ft, frame[a].to_numpy(float)) for a in "xyz"]
    values = np.column_stack(columns)
    if not np.isfinite(values).all():
        raise ValueError(f"{folder.name}: missing sensor values")
    t = t - t[0]
    return t, values, 1.0 / float(np.median(np.diff(t)))


def harmonize(t, values, target_hz=TARGET_HZ):
    """Put a jittery recording on an exact grid, then anti-alias resample to target_hz."""
    source_hz = 1.0 / float(np.median(np.diff(t)))
    gap = float(np.max(np.diff(t)))
    if gap > 5.0 / source_hz:
        raise ValueError(f"Gap of {gap:.3f} s; recollect instead of interpolating")
    nominal = int(round(source_hz))
    grid = np.arange(0, t[-1], 1.0 / nominal)
    regular = np.column_stack([np.interp(grid, t, v) for v in values.T])
    ratio = Fraction(target_hz, nominal).limit_denominator(1000)
    out = resample_poly(regular, ratio.numerator, ratio.denominator, axis=0, padtype="line")
    return np.arange(len(out)) / target_hz, out


def session_bounds(row, end):
    """Clean span(s) of one session: a single 5-10 s file, or two for a legacy holdout_tail."""
    stop = min(row.trim_end_s, end)
    if row.split == "holdout_tail":
        mid = (row.trim_start_s + stop) / 2
        spans = [(row.trim_start_s, min(mid, row.trim_start_s + MAX_SECONDS), "train"),
                 (max(mid, stop - MAX_SECONDS), stop, "test")]
    else:
        spans = [(row.trim_start_s, min(stop, row.trim_start_s + MAX_SECONDS), row.split)]
    for a, b, _ in spans:
        if b - a < MIN_SECONDS - 1e-9:
            raise ValueError(f"{row.recording_id}: clean span {b - a:.2f} s is under {MIN_SECONDS} s")
    return spans


def sample_labels(row, segments, grid):
    """Activity for every sample; a mixed recording takes the segment containing (or nearest) it."""
    if row.activity != "mixed":
        if row.activity not in ACTIVITIES:
            raise ValueError(f"Unknown activity {row.activity}")
        return np.full(len(grid), row.activity, dtype=object)
    spans = segments[segments.recording_id == row.recording_id].sort_values("start_s")
    if spans.empty or not spans.activity.isin(ACTIVITIES).all():
        raise ValueError(f"{row.recording_id}: mixed recording needs labelled segments")
    centres = ((spans.start_s + spans.end_s) / 2).to_numpy()
    inside = (grid[:, None] >= spans.start_s.to_numpy()) & (grid[:, None] < spans.end_s.to_numpy())
    nearest = np.abs(grid[:, None] - centres).argmin(axis=1)
    pick = np.where(inside.any(axis=1), inside.argmax(axis=1), nearest)
    return spans.activity.to_numpy()[pick]


def prepare(raw_root, manifest_path, out_root, target_hz=TARGET_HZ, segments_path=None):
    """Write one clean CSV per session (mixed sessions keep their full span) and an index."""
    raw_root, out_root = Path(raw_root), Path(out_root)
    manifest = pd.read_csv(manifest_path)
    segments = (pd.read_csv(segments_path) if segments_path and Path(segments_path).exists()
                else pd.DataFrame(columns=["recording_id", "activity", "start_s", "end_s"]))
    for old in out_root.glob("*/"):
        shutil.rmtree(old, ignore_errors=True)
    files, recordings = [], []
    for row in manifest.itertuples():
        t, values, source_hz = load_export(raw_root / row.recording_id)
        grid, sampled = harmonize(t, values, target_hz)
        labels = sample_labels(row, segments, grid)
        if row.activity == "mixed":
            spans = [(row.trim_start_s, min(row.trim_end_s, grid[-1]), row.split)]
        else:
            spans = session_bounds(row, grid[-1])
        recordings.append({"recording_id": row.recording_id, "activity": row.activity,
                           "split": row.split, "source_hz": round(source_hz, 2),
                           "target_hz": target_hz, "raw_seconds": round(float(t[-1]), 2),
                           "clean_seconds": round(sum(b - a for a, b, _ in spans), 2),
                           "files": len(spans)})
        for k, (a, b, split) in enumerate(spans):
            keep = (grid >= a) & (grid < b)
            suffix = "" if len(spans) == 1 else "_" + "ab"[k]
            path = out_root / split / row.activity / f"{row.recording_id}{suffix}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(sampled[keep], columns=CHANNELS)
            frame.insert(0, "timestamp", np.round(grid[keep], 4))
            frame["activity"] = labels[keep]
            frame.to_csv(path, index=False, float_format="%.6f")
            files.append({"file": str(path.relative_to(out_root)), "recording_id": row.recording_id,
                          "activity": row.activity, "split": split, "start_s": round(a, 3),
                          "end_s": round(b, 3), "seconds": round(b - a, 3),
                          "samples": int(keep.sum())})
    files = pd.DataFrame(files)
    files.to_csv(out_root / "files.csv", index=False)
    (out_root / "clips.csv").unlink(missing_ok=True)
    return files, pd.DataFrame(recordings)


def load_session(path):
    """Return timestamps, the 9 sensor channels and the per-sample activity labels."""
    frame = pd.read_csv(path)
    return (frame["timestamp"].to_numpy(), frame[list(CHANNELS)].to_numpy(),
            frame["activity"].to_numpy())
