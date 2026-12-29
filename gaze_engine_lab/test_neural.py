"""Synthetic-only tests for the incremental personal MLP."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import neural
from .calibration import CHECK
from .personal import TRAIN
from .test_personal import calibration_groups, features


class NeuralTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "neural.json"

    def test_round_trip_and_unseen_locations_in_both_layouts(self):
        self.assertIsNone(neural.load(self.path))
        for with_gf in (False, True):
            with self.subTest(with_gf=with_gf):
                path = self.path.with_name(f"{with_gf}.json")
                groups = calibration_groups(with_gf)
                self.assertEqual(neural.learn(path, groups, TRAIN), 1)
                model = neural.load(path)
                self.assertEqual(model.count, 1)
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(set(data), {"version", "count", "mean", "scale", "weights", "centers", "targets"})
                np.testing.assert_array_equal(data["centers"], [np.median(g, 0) for g in groups])
                for target in CHECK:
                    xy = model.predict(features(target, with_gf))
                    self.assertIsInstance(xy, np.ndarray)
                    self.assertEqual(xy.shape, (2,))
                    np.testing.assert_allclose(xy, target, atol=0.07, rtol=0)

    def test_update_starts_from_saved_network_and_replays_old_medians(self):
        groups = calibration_groups(False)
        neural.learn(self.path, groups, TRAIN)
        first = neural.load(self.path)
        shifted = [g * 1.12 + 0.015 for g in groups]
        original_train = neural._train

        def verify_update(x, y, weights):
            np.testing.assert_allclose(y + 0.5, np.tile(TRAIN, (2, 1)))
            centers = np.array([np.median(g, 0) for g in groups + shifted])
            np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-10)
            w1, b1, w2, b2 = weights
            resumed = np.clip(np.tanh(x @ w1 + b1) @ w2 + b2 + 0.5, 0, 1)
            np.testing.assert_allclose(resumed, [first.predict(c) for c in centers], atol=1e-12)
            original_train(x, y, weights)

        with patch.object(neural, "_train", side_effect=verify_update) as train:
            self.assertEqual(neural.learn(self.path, shifted, TRAIN), 2)
            train.assert_called_once()
        model = neural.load(self.path)
        self.assertEqual(model.count, 2)
        for target in CHECK:
            frame = features(target, False)
            np.testing.assert_allclose(model.predict(frame), target, atol=0.08, rtol=0)
            np.testing.assert_allclose(model.predict(frame * 1.12 + 0.015), target, atol=0.08, rtol=0)

    def test_replay_is_bounded_while_count_keeps_growing(self):
        groups = calibration_groups(False)
        limit = 2 * len(TRAIN)
        with patch.object(neural, "_REPLAY_LIMIT", limit):
            for count in range(1, 4):
                current = [g + 0.001 * count for g in groups]
                self.assertEqual(neural.learn(self.path, current, TRAIN), count)
            model = neural.load(self.path)
        self.assertEqual(model.count, 3)
        expected = [np.median(g + 0.001 * count, 0) for count in (2, 3) for g in groups]
        np.testing.assert_array_equal(model.centers, expected)

    def test_rejects_bad_inputs_and_corrupt_state(self):
        groups = calibration_groups(False)
        nonfinite = groups[0].copy()
        nonfinite[0, 0] = np.nan
        for bad_groups, targets in (
            (groups[:-1], TRAIN),
            ([groups[0][:6], *groups[1:]], TRAIN),
            ([groups[0][:, :-1], *groups[1:]], TRAIN),
            ([nonfinite, *groups[1:]], TRAIN),
            ([groups[0]] * len(TRAIN), TRAIN),
            (groups, [(1.1, 0.5), *TRAIN[1:]]),
        ):
            with self.assertRaises(ValueError):
                neural.learn(self.path, bad_groups, targets)
        self.assertFalse(self.path.exists())

        neural.learn(self.path, groups, TRAIN)
        saved = self.path.read_bytes()
        with self.assertRaises(ValueError):
            neural.learn(self.path, calibration_groups(True), TRAIN)
        self.assertEqual(self.path.read_bytes(), saved)
        model = neural.load(self.path)
        for bad in (groups[0], groups[0][0, :-1], nonfinite[0]):
            with self.assertRaises(ValueError):
                model.predict(bad)

        data = json.loads(saved)
        for invalid in ("{", json.dumps(dict(data, version=2)),
                        json.dumps(dict(data, scale=[0] * len(data["scale"]))),
                        json.dumps(dict(data, centers=[]))):
            self.path.write_text(invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                neural.load(self.path)
            with self.assertRaises(ValueError):
                neural.learn(self.path, groups, TRAIN)
            self.assertEqual(self.path.read_text(encoding="utf-8"), invalid)

    def test_failed_replace_preserves_snapshot_and_cleans_temporary_file(self):
        groups = calibration_groups(False)
        neural.learn(self.path, groups, TRAIN)
        saved = self.path.read_bytes()
        with patch.object(neural.os, "replace", side_effect=OSError("interrupted save")):
            with self.assertRaises(OSError):
                neural.learn(self.path, groups, TRAIN)
        self.assertEqual(self.path.read_bytes(), saved)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(neural.learn(self.path, groups, TRAIN), 2)


if __name__ == "__main__":
    unittest.main()
