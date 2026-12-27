import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import community


def _project(ids, face, rotation):
    intrinsics = np.array([[640, 0, 320], [0, 640, 240], [0, 0, 1]], dtype=float)
    image_points, _ = cv2.projectPoints(
        face, cv2.Rodrigues(rotation)[0], np.array([0.0, 0.0, 600.0]), intrinsics, None
    )
    points = np.zeros((478, 2))
    points[ids] = image_points.reshape(-1, 2)
    return points


class InferenceGeometryTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def test_missing_assets_are_explicit(self):
        with patch.dict(os.environ, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GAZEMAP_MODELS_DIR"):
                community.ENGINES["gazemap"]()
            with self.assertRaisesRegex(RuntimeError, "GAZETRACK_WEIGHTS"):
                community.ENGINES["gazetrack"]()

    def test_gazetrack_refuses_wrong_checkpoint_before_loading(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.pth"
            path.write_bytes(b"not the official checkpoint")
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                community.GazetrackEngine(path)

    def test_gazetrack_frontal_pose_and_camera_gaze_conventions(self):
        cls = community.GazetrackEngine
        engine = cls.__new__(cls)
        engine._model = object()

        def fixed_prediction(patch_bgr):
            self.assertEqual(patch_bgr.shape, (224, 224, 3))
            return np.radians([9, 14])

        points = _project(
            community._GAZETRACK_IDS, community._GAZETRACK_FACE, np.diag([1.0, -1.0, -1.0])
        )
        with patch.object(engine, "_predict", side_effect=fixed_prediction):
            features = engine.infer(self.frame, points, ())
        # The normalization also compensates for the face center not lying
        # exactly on the optical axis.
        center = np.array([0.0, -2.5, 625.5])
        _, basis = community._normalized_patch(self.frame, np.eye(3), np.eye(3), center, (224, 224))
        pitch, yaw = community._gaze_angles(basis.T @ community._gaze_vector(*np.radians([9, 14])))
        np.testing.assert_allclose(features, [np.degrees(yaw), np.degrees(pitch), 0, 0], atol=1e-5)
        self.assertIsNone(engine.infer(self.frame, np.zeros_like(points), ()))
        engine.close()
        self.assertIsNone(engine.infer(self.frame, points, ()))

    def test_gazemap_unmirrors_left_yaw_before_camera_space_fusion(self):
        cls = community.GazeMapEngine
        engine = cls.__new__(cls)
        engine._models = [object()]
        engine._size = None
        engine._reset_pose()
        engine._face = np.array(
            [
                [-43, 0, 0],
                [-16, 0, -4],
                [16, 0, -4],
                [43, 0, 0],
                [-25, 55, 17],
                [25, 55, 17],
            ],
            dtype=float,
        )
        points = _project(community._GAZEMAP_IDS, engine._face, np.eye(3))

        def fixed_prediction(eyes, heads):
            self.assertEqual(np.shape(eyes), (2, 36, 60))
            self.assertEqual(eyes[0].dtype, np.uint8)
            np.testing.assert_allclose(heads[0], heads[1], atol=1e-6)
            return np.radians([[8, 15], [8, 15]])

        with patch.object(engine, "_predict", side_effect=fixed_prediction):
            features = engine.infer(self.frame, points, ())
        self.assertGreater(features[0], 0)
        self.assertAlmostEqual(features[1], 0.0, places=6)
        self.assertIsNone(engine.infer(self.frame, None, ()))
        self.assertIsNone(engine._rotation)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.features = np.random.default_rng(42).normal(size=(33, 4))
        self.targets = self.target(self.features)

    @staticmethod
    def target(x):
        return np.column_stack(
            (960 + 50 * x[:, 0] + 8 * x[:, 0] * x[:, 2], 540 + 70 * x[:, 1] + x[:, 3] ** 2)
        )

    def test_grid_generalizes_to_distinct_targets(self):
        calibrator = community.NATIVE_CALIBRATORS["gazetrack"]().fit(
            self.features, self.targets, sample_weight=np.linspace(1, 2, 33)
        )
        self.assertEqual(calibrator.n_poly_features, 14)
        self.assertLess(calibrator.feature_sample_ratio, 0.5)
        self.assertGreater(calibrator.cv_error_px, 0)
        held_out = np.array([[0.7, 0.2, 0.1, 1.0], [-1.0, 0.2, -0.5, 0.1]])
        predicted = calibrator.predict(held_out)
        np.testing.assert_allclose(predicted, self.target(held_out), atol=3)
        np.testing.assert_allclose(calibrator.predict(held_out[0]), predicted[0])

    def test_combined_accepts_chronological_pursuit(self):
        pursuit = np.random.default_rng(12).normal(size=(80, 4))
        calibrator = community.GazetrackCalibration().fit_combined(
            self.features, self.targets, pursuit, self.target(pursuit)
        )
        self.assertIn(calibrator.degree, (2, 3))
        self.assertLess(calibrator.cv_error_px, 2.0)

    def test_duplicate_grid_target_is_not_a_separate_fold(self):
        targets = self.targets.copy()
        targets[-1] = targets[0]
        with self.assertRaisesRegex(ValueError, "distinct"):
            community.GazetrackCalibration().fit(self.features, targets)


if __name__ == "__main__":
    unittest.main()
