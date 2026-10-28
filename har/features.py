"""Time- and frequency-domain features from sliding windows of a 50 Hz recording."""

import numpy as np

WINDOW_SECONDS = 2.0
HOP_SECONDS = 1.0
LOCOMOTION_BAND = (0.5, 3.5)
EPS = 1e-4

FEATURES = (
    "acc_std", "acc_rms", "acc_sma", "acc_axis_corr", "gyro_mean", "gyro_std",
    "tilt_deg", "vert_dom_freq", "vert_energy", "vert_loco_ratio", "vert_entropy",
    "gyro_energy",
)
# Magnitude-like features span ~4 orders of magnitude between still and jumping.
LOG_FEATURES = {"acc_std", "acc_rms", "acc_sma", "gyro_mean", "gyro_std",
                "vert_energy", "gyro_energy"}


def spectrum(signal, hz):
    """One-sided Hann-windowed power spectrum of a mean-removed signal."""
    signal = np.asarray(signal, float)
    window = np.hanning(len(signal))
    power = np.abs(np.fft.rfft((signal - signal.mean()) * window)) ** 2
    power /= hz * np.sum(window ** 2)
    power[1:-1 if len(signal) % 2 == 0 else None] *= 2
    return np.fft.rfftfreq(len(signal), 1.0 / hz), power


def spectral_features(signal, hz):
    """Dominant non-DC frequency, total energy, locomotion-band share and spectral entropy."""
    freqs, power = spectrum(signal, hz)
    df = freqs[1] - freqs[0]
    ac = power[1:]
    energy = float(ac.sum() * df)
    if energy < 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    peak = float(freqs[1 + np.argmax(ac)])
    band = (freqs >= LOCOMOTION_BAND[0]) & (freqs <= LOCOMOTION_BAND[1])
    p = ac / ac.sum()
    entropy = float(-(p * np.log(p + 1e-20)).sum() / np.log(len(p)))
    return peak, energy, float(power[band].sum() * df / energy), entropy


def _mean_abs_corr(x):
    if np.any(x.std(axis=0) < 1e-9):
        return 0.0
    c = np.corrcoef(x.T)
    return float(np.mean(np.abs(c[np.triu_indices(3, 1)])))


def window_features(values, hz, seconds=WINDOW_SECONDS, hop=HOP_SECONDS):
    """Return (n_windows, 12) raw features and window start times; tails are dropped."""
    width, step = int(round(seconds * hz)), int(round(hop * hz))
    if len(values) < width:
        raise ValueError("Recording shorter than one window")
    rows, starts = [], []
    for s in range(0, len(values) - width + 1, step):
        w = values[s:s + width]
        acc, gyro, grav = w[:, 0:3], w[:, 3:6], w[:, 6:9]
        acc_mag, gyro_mag = np.linalg.norm(acc, axis=1), np.linalg.norm(gyro, axis=1)
        g = grav.mean(axis=0)
        # |acc| is rectified and doubles the bounce frequency; projecting on gravity keeps the sign.
        vertical = acc @ (g / (np.linalg.norm(g) + 1e-12))
        tilt = float(np.degrees(np.arccos(np.clip(abs(g[2]) / (np.linalg.norm(g) + 1e-12), 0, 1))))
        a_peak, a_energy, a_loco, a_entropy = spectral_features(vertical, hz)
        _, g_energy, _, _ = spectral_features(gyro_mag, hz)
        rows.append([acc_mag.std(), np.sqrt(np.mean(acc_mag ** 2)),
                     np.abs(acc).sum(axis=1).mean(), _mean_abs_corr(acc),
                     gyro_mag.mean(), gyro_mag.std(), tilt,
                     a_peak, a_energy, a_loco, a_entropy, g_energy])
        starts.append(s / hz)
    return np.array(rows), np.array(starts)


def transform(raw):
    """Log10-compress the magnitude features so a Gaussian is a reasonable emission model."""
    out = np.array(raw, float, copy=True)
    for i, name in enumerate(FEATURES):
        if name in LOG_FEATURES:
            out[:, i] = np.log10(out[:, i] + EPS)
    return out


class ZScore:
    """Z-score scaler fitted on training windows only."""

    def fit(self, x):
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ < 1e-9] = 1.0
        return self

    def transform(self, x):
        return (x - self.mean_) / self.scale_
