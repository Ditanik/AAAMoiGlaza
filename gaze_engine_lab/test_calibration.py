import json
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from . import calibration, camera


class FixationTests(unittest.TestCase):
    def setUp(self):
        self.fixation = calibration.Fixation(0)
        self.geometry = np.zeros(10)

    def test_slow_camera_waits_for_settling_and_seven_distinct_frames(self):
        for timestamp in (0.125, 0.25, 0.375, 0.5):
            self.assertIsNone(self.fixation.push(timestamp, self.geometry, [-1, -1]))
        for index in range(6):
            timestamp = 0.625 + index * 0.125
            self.assertIsNone(self.fixation.push(timestamp, self.geometry, [index, 0]))
        self.assertIsNone(self.fixation.push(1.25, self.geometry, [-1, -1]))
        self.assertIsNone(self.fixation.push(1.125, self.geometry, [-1, -1]))
        captured = self.fixation.push(1.375, self.geometry, [6, 0])
        np.testing.assert_array_equal(captured, np.column_stack((np.arange(7), np.zeros(7))))

    def test_many_frames_do_not_replace_elapsed_time(self):
        for index in range(12):
            self.assertIsNone(self.fixation.push(0.625 + index / 16, self.geometry, [1, 2]))
        self.assertIsNotNone(self.fixation.push(1.375, self.geometry, [1, 2]))

    def test_losses_restart_collection_at_eight_fps(self):
        for loss in ("features", "geometry", "delivery"):
            with self.subTest(loss=loss):
                fixation = calibration.Fixation(0)
                for index in range(6):
                    self.assertIsNone(fixation.push(0.625 + index / 8, self.geometry, [-1, -1]))
                resumed = 2 if loss == "delivery" else 1.5
                if loss == "features":
                    self.assertIsNone(fixation.push(1.375, self.geometry, None))
                elif loss == "geometry":
                    self.assertIsNone(fixation.push(1.375, None, [-1, -1]))
                for index in range(6):
                    self.assertIsNone(fixation.push(resumed + index / 8, self.geometry, [1, 2]))
                captured = fixation.push(resumed + 0.75, self.geometry, [1, 2])
                np.testing.assert_array_equal(captured, np.tile([1, 2], (7, 1)))

    def test_unstable_head_is_rejected(self):
        for index in range(20):
            geometry = self.geometry + index % 2
            self.assertIsNone(self.fixation.push(0.625 + index / 8, geometry, [1, 2]))

    def test_smooth_seat_shift_retains_original_training_vectors(self):
        samples = []
        for i in range(7):
            g = self.geometry.copy()
            g[7] = .45 + i*.006
            samples.append(g)
            captured = self.fixation.push(.625+i/8,g,g)
        np.testing.assert_array_equal(captured,samples)

    def test_shift_does_not_hide_unstable_iris(self):
        for i in range(7):
            g = self.geometry.copy()
            g[7] = .45+i*.006
            g[1] = .4+i*.01
            self.assertIsNone(self.fixation.push(.625+i/8,g,g))

    def test_geometry_outlier_excludes_corresponding_features(self):
        for index in range(13):
            geometry = self.geometry + (index == 6)
            captured = self.fixation.push(0.625 + index / 16, geometry, [index, 0])
        np.testing.assert_array_equal(captured[:, 0], np.delete(np.arange(13), 6))


def binocular_features(xy):
    x, y = xy
    return np.array(
        [0.25 + 0.5 * x, 0.45 + 0.1 * y, 0.27 + 0.5 * x, 0.46 + 0.1 * y, 0, 0, 0, 0.5, 0.5, 0.3]
    )


class StaticCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.targets = calibration.GRID
        self.groups = [np.tile(binocular_features(xy), (7, 1)) for xy in self.targets]

    def test_models_predict_independent_targets_after_json_restore(self):
        for native in (False, True):
            with self.subTest(native=native):
                model = calibration.train(self.groups, self.targets, native=native)
                restored = json.loads(json.dumps(model, allow_nan=False))
                if native:
                    self.assertEqual(restored["native"]["algorithm"], "pose")
                self.assertTrue(set(self.targets).isdisjoint(calibration.CHECK))
                for xy in calibration.CHECK:
                    features = binocular_features(xy)
                    estimate = calibration.predict(restored, features)
                    np.testing.assert_allclose(
                        estimate, calibration.predict(model, features), atol=1e-12
                    )
                    np.testing.assert_allclose(estimate, xy, atol=0.04)

    def test_rejects_missing_or_short_fixations(self):
        for groups, targets in (
            (self.groups[:-1], self.targets),
            (self.groups[:-1], self.targets[:-1]),
            ([self.groups[0][:-1], *self.groups[1:]], self.targets),
        ):
            with self.subTest(groups=len(groups), targets=len(targets), frames=len(groups[0])):
                with self.assertRaisesRegex(ValueError, "Недостаточно фиксаций"):
                    calibration.train(groups, targets)

    def test_rejects_one_axis_and_nonfinite_fixations(self):
        one_axis = [np.tile([index, 2 * index], (7, 1)) for index in range(len(self.targets))]
        nonfinite = self.groups.copy()
        nonfinite[0] = np.full_like(nonfinite[0], np.nan)
        for groups in (one_axis, nonfinite):
            with self.assertRaisesRegex(ValueError, "двум осям"):
                calibration.train(groups, self.targets)

    def test_native_mappers_restore(self):
        for native, width in [("GF", 258), ({"screen": [1500, 950]}, 4)]:
            groups = [np.tile(np.resize(np.asarray(xy) * 10, width), (7, 1)) for xy in self.targets]
            with self.subTest(width=width):
                model = calibration.train(groups, self.targets, native)
                restored = json.loads(json.dumps(model))
                xy = calibration.predict(restored, groups[0][0])
                self.assertEqual(xy.shape, (2,))
                self.assertTrue(np.isfinite(xy).all())


def moving_samples():
    blocks = []
    for pass_id, (start, end) in enumerate(calibration.PATHS):
        start, end = np.array(start), np.array(end)
        block = []
        for phase in np.linspace(0.15, 0.95, 16 + 2 * pass_id):
            labels = start + (phase - np.array([0, 0.12, 0.24])[:, None] / 2) * (end - start)
            features = labels[1] + [0.012 * (-1) ** pass_id, 0.006 * (pass_id - 2)]
            block.append((features, labels))
        blocks.append(block)
    return blocks


def regression_prediction(train_x, train_y, test_x, penalty):
    """Primal ridge reference; compute normalization on this fold alone."""
    center = train_x.mean(axis=0)
    scale = np.maximum(train_x.std(axis=0), 1e-6) * np.sqrt(train_x.shape[1])
    design = (train_x - center) / scale
    offset = train_y.mean(axis=0)
    weights = np.linalg.solve(
        design.T @ design + penalty * np.eye(design.shape[1]), design.T @ (train_y - offset)
    )
    return (test_x - center) / scale @ weights + offset


class MovingCalibrationTests(unittest.TestCase):
    def test_lag_and_penalty_use_whole_held_out_passes(self):
        blocks = moving_samples()
        model = calibration.fit_paths(blocks)
        count = min(map(len, blocks))
        balanced = [
            [block[index] for index in np.linspace(0, len(block) - 1, count, dtype=int)]
            for block in blocks
        ]
        x = np.asarray([[sample[0] for sample in block] for block in balanced])
        labels = np.asarray([[sample[1] for sample in block] for block in balanced])
        choices = []
        for lag_index, lag in enumerate((0, 0.12, 0.24)):
            y = labels[:, :, lag_index]
            for penalty in (0.1, 1.0, 5.0):
                errors = []
                for held_out in range(len(blocks)):
                    train = np.arange(len(blocks)) != held_out
                    predicted = regression_prediction(
                        x[train].reshape(-1, 2), y[train].reshape(-1, 2), x[held_out], penalty
                    )
                    errors.extend(np.linalg.norm(predicted - y[held_out], axis=1))
                choices.append((np.mean(errors), lag, penalty))
        score, lag, penalty = min(choices)
        self.assertEqual(model["lag_s"], 0.12)
        self.assertEqual((model["lag_s"], model["penalty"]), (lag, penalty))
        self.assertAlmostEqual(model["cv_error"], score)
        probe = np.array([[0.4, 0.6]])
        expected = regression_prediction(
            x.reshape(-1, 2), labels[:, :, 1].reshape(-1, 2), probe, penalty
        )
        np.testing.assert_allclose(calibration.predict(model, probe[0]), expected[0])

    def test_rejects_missing_pass_short_pass_and_no_gaze_movement(self):
        blocks = moving_samples()
        for incomplete in (blocks[:-1], [blocks[0][:11], *blocks[1:]]):
            with self.assertRaisesRegex(ValueError, "Не все проходы"):
                calibration.fit_paths(incomplete)
        stationary = [[(np.zeros(2), labels) for _, labels in block] for block in blocks]
        with self.assertRaisesRegex(ValueError, "Недостаточно изменений"):
            calibration.fit_paths(stationary)


class CameraTests(unittest.TestCase):
    def test_capture_keeps_latest_frame_and_exposes_signal_loss(self):
        fake = Mock()
        frames = [np.full((2, 2, 3), index, dtype=np.uint8) for index in range(3)]
        fake.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
        capture = camera.Capture(2)
        with (
            patch.object(camera.cv2, "VideoCapture", return_value=fake) as open_camera,
            patch.object(camera, "monotonic", side_effect=[1, 1.125, 1.25, 1.375]),
        ):
            capture.run()
        backend = camera.cv2.CAP_DSHOW if sys.platform == "win32" else camera.cv2.CAP_ANY
        open_camera.assert_called_once_with(2, backend)
        fake.release.assert_called_once()
        timestamp, sequence, fps, frame = capture.take(0)
        self.assertEqual((timestamp, sequence, fps), (1.25, 3, 8))
        self.assertIs(frame, frames[-1])
        self.assertIn("Нет сигнала", capture.error)
        self.assertIsNone(capture.take(0))

    def test_capture_reports_timeout_and_open_failure(self):
        capture = camera.Capture(2)
        with self.assertRaises(TimeoutError):
            capture.take(0)
        fake = Mock()
        fake.isOpened.return_value = False
        with patch.object(camera.cv2, "VideoCapture", return_value=fake):
            capture.run()
        self.assertIn("Камера недоступна", capture.error)
        self.assertIsNone(capture.take(0))
        fake.read.assert_not_called()
        fake.release.assert_called_once()

    def test_model_cache_recovers_from_corruption_and_rejects_bad_source(self):
        with TemporaryDirectory() as directory:
            local = Path(directory) / "packaged.task"
            home = Path(directory) / "cache"
            data = b"fake face landmarker"
            local.write_bytes(data)
            with patch.multiple(
                camera, HOME=home, MODEL_PATH=local, FACE_HASH=sha256(data).hexdigest()
            ):
                cached = camera.face_model()
                self.assertEqual(cached.read_bytes(), data)
                cached.write_bytes(b"bad cache")
                self.assertEqual(camera.face_model().read_bytes(), data)
                local.unlink()
                self.assertEqual(camera.face_model(), cached)
                cached.write_bytes(b"bad cache")
                with self.assertRaises(FileNotFoundError):
                    camera.face_model()
                local.write_bytes(b"bad source")
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    camera.face_model()

    def test_analyzer_reuses_landmarks_and_clears_them_on_loss(self):
        detector = Mock()
        face = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
        for index, x in ((33, 0.2), (133, 0.4), (362, 0.6), (263, 0.8)):
            face[index].x = x
        detector.detect_for_video.side_effect = [
            SimpleNamespace(face_landmarks=[face]),
            SimpleNamespace(face_landmarks=[face]),
            SimpleNamespace(face_landmarks=[]),
        ]
        analyzer = camera.Analyzer.__new__(camera.Analyzer)
        analyzer._landmarker = camera.Landmarks(detector)
        engine = Mock()
        engine.infer.side_effect = [[[1, 2]], [1, np.nan]]
        image = np.zeros((80, 120, 3), dtype=np.uint8)

        def process(frame, timestamp, preview):
            result = analyzer._landmarker.detect_for_video(frame, timestamp)
            return SimpleNamespace(features=(1, 2) if result.face_landmarks else None)

        with patch.object(analyzer, "process", side_effect=process):
            _, eyes, features = analyzer.analyze(engine, image, 1)
            self.assertEqual(len(eyes), 2)
            self.assertTrue(all(crop.size for crop in eyes))
            np.testing.assert_array_equal(features, [1, 2])
            np.testing.assert_allclose(engine.infer.call_args.args[1][33], [24, 40])
            self.assertIsNone(analyzer.analyze(engine, image, 2)[2])
            _, eyes, features = analyzer.analyze(engine, image, 3)
            self.assertEqual(eyes, [])
            self.assertIsNone(features)
        self.assertEqual(detector.detect_for_video.call_count, 3)
        self.assertEqual(engine.infer.call_count, 2)
        analyzer.close()
        detector.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
