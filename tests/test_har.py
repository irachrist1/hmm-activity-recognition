"""Checks against brute force and synthetic signals; no coursework data is used."""

from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace

from har.data import harmonize, prepare, session_bounds
from har.experiment import build_sequences, evaluate, sticky_prior, train
from har.features import FEATURES, spectral_features, window_features
from har.hmm import GaussianHMM
from har.metrics import activity_metrics


class HMMTests(unittest.TestCase):
    def test_forward_viterbi_and_posterior_match_every_path(self):
        model = GaussianHMM([0.6, 0.4], [[0.7, 0.3], [0.2, 0.8]],
                            [[-1], [1]], [[0.5], [0.8]])
        x = np.array([[-0.8], [0.2], [1.3]])
        b = model._emissions(x)
        paths, scores = [], []
        for path in product(range(2), repeat=3):
            value = np.log(model.initial[path[0]]) + b[0, path[0]]
            for t in range(1, 3):
                value += np.log(model.transition[path[t - 1], path[t]]) + b[t, path[t]]
            paths.append(path)
            scores.append(value)
        np.testing.assert_allclose(model.score(x), np.logaddexp.reduce(scores))
        path, score = model.decode(x)
        np.testing.assert_array_equal(path, paths[int(np.argmax(scores))])
        self.assertAlmostEqual(score, max(scores))
        _, gamma, xi = model._expectation(x)
        weights = np.exp(np.array(scores) - np.logaddexp.reduce(scores))
        expected = np.zeros_like(gamma)
        for path, w in zip(paths, weights):
            for t, state in enumerate(path):
                expected[t, state] += w
        np.testing.assert_allclose(gamma, expected)
        self.assertAlmostEqual(xi.sum(), 2)

    def test_baum_welch_is_monotone_and_respects_file_boundaries(self):
        rng = np.random.RandomState(7)
        seq = [rng.normal(c, 0.25, size=(20, 2)) for c in (-3, -3, 3, 3)]
        y = [np.full(20, i // 2) for i in range(4)]
        model = GaussianHMM.from_labels(seq, y, n_states=2).fit(seq)
        self.assertTrue(model.converged)
        self.assertTrue(np.all(np.diff(model.history) >= -1e-7))
        self.assertLess(model.transition[0, 1], 1e-6)

    def test_infinite_start_objective_is_not_convergence(self):
        rng = np.random.RandomState(5)
        seq = [rng.normal(c, 0.5, size=(30, 1)) for c in (-2, 2)]
        model = GaussianHMM([0.5, 0.5], np.eye(2), [[-1], [1]], [[1], [1]])
        model.fit(seq, transition_prior=sticky_prior(2))
        self.assertTrue(model.converged)
        self.assertTrue(np.isfinite(model.history[-1]))
        self.assertGreater(len(model.history), 2)
        before = model.history[-1]
        model.fit(seq, transition_prior=sticky_prior(2))
        self.assertLess(abs(model.history[-1] - before), 1e-4 * (1 + abs(before)))

    def test_sticky_prior_keeps_switching_possible(self):
        rng = np.random.RandomState(3)
        seq = [rng.normal(c, 0.25, size=(20, 1)) for c in (-3, 3)]
        y = [np.zeros(20, int), np.ones(20, int)]
        model = GaussianHMM.from_labels(seq, y, n_states=2)
        model.fit(seq, transition_prior=sticky_prior(2))
        self.assertTrue(model.converged)
        self.assertTrue(np.all(np.diff(model.history) >= -1e-7))
        self.assertGreater(model.transition[0, 1], 1e-3)
        stream = np.vstack([seq[0][:8], seq[1][:8]])
        np.testing.assert_array_equal(model.decode(stream)[0], [0] * 8 + [1] * 8)


class SignalTests(unittest.TestCase):
    def test_fft_finds_known_frequency(self):
        hz = 50
        signal = np.sin(2 * np.pi * 2.5 * np.arange(100) / hz)
        peak, energy, loco, entropy = spectral_features(signal, hz)
        self.assertAlmostEqual(peak, 2.5)
        self.assertAlmostEqual(energy, 0.5, places=2)
        self.assertGreater(loco, 0.9)
        self.assertLess(entropy, 0.3)

    def test_vertical_projection_keeps_bounce_frequency(self):
        hz, t = 50, np.arange(100) / 50
        values = np.zeros((100, 9))
        values[:, 2] = 5 * np.sin(2 * np.pi * 2 * t)
        values[:, 8] = -1.0
        x, starts = window_features(values, hz)
        self.assertEqual(x.shape, (1, len(FEATURES)))
        self.assertAlmostEqual(x[0, FEATURES.index("vert_dom_freq")], 2.0)
        self.assertAlmostEqual(x[0, FEATURES.index("tilt_deg")], 0.0, places=3)

    def test_constant_signal_gives_finite_features(self):
        x, starts = window_features(np.ones((250, 9)), 50)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(starts, [0, 1, 2, 3])

    def test_harmonize_removes_alias_and_hits_target_rate(self):
        t = np.cumsum(np.full(1000, 1 / 100.2))
        t -= t[0]
        low, high = np.sin(2 * np.pi * 2 * t), np.sin(2 * np.pi * 40 * t)
        grid, out = harmonize(t, np.column_stack((low, high)), 50)
        self.assertAlmostEqual(np.median(np.diff(grid)), 0.02)
        self.assertLess(np.std(out[20:-20, 1]), 0.05)
        self.assertGreater(np.std(out[20:-20, 0]), 0.65)

    def test_harmonize_rejects_large_gaps(self):
        t = np.concatenate([np.arange(100), np.arange(150, 250)]) / 100
        with self.assertRaises(ValueError):
            harmonize(t, np.zeros((200, 1)))

    def test_one_session_is_one_file_of_5_to_10_seconds(self):
        row = SimpleNamespace(recording_id="r", split="train", trim_start_s=1.0, trim_end_s=22.0)
        self.assertEqual(session_bounds(row, 30), [(1.0, 11.0, "train")])
        row.trim_end_s = 5.5
        with self.assertRaises(ValueError):
            session_bounds(row, 30)
        row = SimpleNamespace(recording_id="r", split="holdout_tail", trim_start_s=0.5, trim_end_s=13.0)
        (a1, b1, s1), (a2, b2, s2) = session_bounds(row, 30)
        self.assertEqual((s1, s2), ("train", "test"))
        self.assertLessEqual(b1, a2)
        self.assertTrue(5 <= b1 - a1 <= 10 and 5 <= b2 - a2 <= 10)


class MetricsTests(unittest.TestCase):
    def test_denominators_and_absent_class(self):
        m = activity_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(m["overall_accuracy"], 0.75)
        self.assertEqual(m["per_activity"][0]["sensitivity"], 0.5)
        self.assertEqual(m["per_activity"][0]["specificity"], 1)
        self.assertEqual(m["per_activity"][1]["specificity"], 0.5)
        self.assertIsNone(m["per_activity"][2]["sensitivity"])


class PipelineTests(unittest.TestCase):
    def write_export(self, folder, activity, seconds, rng):
        folder.mkdir(parents=True)
        t = np.arange(int(seconds * 100.2)) / 100.2
        level = {"standing": 0.1, "walking": 1.0, "jumping": 6.0, "still": 0.0}[activity]
        bounce = level * np.sin(2 * np.pi * (2 if level else 0) * t)
        acc = np.column_stack([rng.normal(0, 0.02 + level / 10, len(t)) for _ in range(2)]
                              + [bounce + rng.normal(0, 0.02, len(t))])
        gyro = rng.normal(0, 0.01 + level / 5, (len(t), 3))
        tilt = 0.0 if activity == "still" else 0.3
        grav = np.column_stack([np.zeros(len(t)), np.full(len(t), -tilt),
                                np.full(len(t), -np.sqrt(1 - tilt ** 2))])
        for name, v in (("Accelerometer", acc), ("Gyroscope", gyro),
                        ("AccelerometerUncalibrated", grav)):
            pd.DataFrame({"time": (t * 1e9).astype(int), "seconds_elapsed": t,
                          "z": v[:, 2], "y": v[:, 1], "x": v[:, 0]}).to_csv(folder / f"{name}.csv", index=False)

    def test_raw_exports_to_unseen_metrics(self):
        rng = np.random.RandomState(11)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for activity in ("standing", "walking", "jumping", "still"):
                for i, split in enumerate(("train", "test")):
                    rec = f"{activity}_{i}"
                    self.write_export(root / "raw" / rec, activity, 13, rng)
                    rows.append([rec, activity, split, 1.0, 12.0])
            pd.DataFrame(rows, columns=["recording_id", "activity", "split", "trim_start_s",
                                        "trim_end_s"]).to_csv(root / "manifest.csv", index=False)
            clips, recordings = prepare(root / "raw", root / "manifest.csv", root / "clean")
            self.assertEqual(len(clips), 8)
            self.assertFalse(set(clips[clips.split == "train"].recording_id)
                             & set(clips[clips.split == "test"].recording_id))
            self.assertTrue((recordings.source_hz.round(1) == 100.2).all())
            sample = pd.read_csv(root / "clean" / clips.file[0])
            self.assertEqual(sample.columns[0], "timestamp")
            self.assertAlmostEqual(np.median(np.diff(sample.timestamp)), 0.02)
            train_seq = build_sequences(clips, "train", root / "clean")
            for seq in train_seq:
                np.testing.assert_allclose(np.diff(seq["t"]), 1.0)
            model, scaler = train(train_seq)
            metrics, predictions = evaluate(model, scaler,
                                            build_sequences(clips, "test", root / "clean"))
            self.assertGreater(metrics["overall_accuracy"], 0.9)
            self.assertTrue(predictions.file.str.startswith("test/").all())

    def test_mixed_recording_keeps_the_switch_window(self):
        rng = np.random.RandomState(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_export(root / "raw" / "mix", "standing", 21, rng)
            jump = PipelineTests.signal("jumping", np.arange(int(21 * 100.2)) / 100.2, rng)
            acc = pd.read_csv(root / "raw" / "mix" / "Accelerometer.csv")
            late = acc.seconds_elapsed >= 10
            acc.loc[late, "z"] = jump[late.to_numpy()]
            acc.to_csv(root / "raw" / "mix" / "Accelerometer.csv", index=False)
            pd.DataFrame([["mix", "mixed", "train", 0.0, 20.0]],
                         columns=["recording_id", "activity", "split", "trim_start_s",
                                  "trim_end_s"]).to_csv(root / "manifest.csv", index=False)
            pd.DataFrame([["mix", "standing", 0.0, 10.0], ["mix", "jumping", 10.0, 20.0]],
                         columns=["recording_id", "activity", "start_s", "end_s"]).to_csv(
                             root / "segments.csv", index=False)
            files, _ = prepare(root / "raw", root / "manifest.csv", root / "clean",
                               segments_path=root / "segments.csv")
            seq = build_sequences(files, "train", root / "clean")[0]
            np.testing.assert_allclose(seq["t"], np.arange(19.0))
            self.assertIn(9.0, seq["t"])
            self.assertEqual(list(seq["y"][:9]), [0] * 9)
            self.assertEqual(list(seq["y"][9:]), [2] * 10)

    @staticmethod
    def signal(activity, t, rng):
        level = {"standing": 0.1, "walking": 1.0, "jumping": 6.0, "still": 0.0}[activity]
        return level * np.sin(2 * np.pi * (2 if level else 0) * t) + rng.normal(0, 0.02, len(t))


if __name__ == "__main__":
    unittest.main()
