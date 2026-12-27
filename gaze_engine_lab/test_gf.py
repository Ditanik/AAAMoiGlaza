"""GazeFollower preprocessing, SVR, download integrity and offline CPU inference."""

import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import gf_fetch
from .gf import Engine, FEATURE_COUNT, NativeCalibration, _inputs


def _sample():
    frame = np.empty((120, 200, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(200)
    frame[:, :, 1] = 16
    frame[:, :, 2] = 200
    points = np.full((478, 2), 80.0)
    points[[0, 1]] = [(40, 20), (160, 100)]
    points[[33, 133, 362, 263]] = [(55, 55), (75, 55), (125, 60), (145, 60)]
    return frame, points


class AdapterTest(unittest.TestCase):
    def test_upstream_input_layout(self):
        frame, points = _sample()
        face, left, right, rect = _inputs(frame, points)
        self.assertEqual(face.shape, (224, 224, 3))
        self.assertEqual(left.shape, (112, 112, 3))
        self.assertEqual(right.shape, (112, 112, 3))
        for patch_image in (face, left, right):
            self.assertEqual(patch_image.dtype, np.float32)
            np.testing.assert_allclose(patch_image[0, 0, :2], np.array([200, 16]) / 255)
        np.testing.assert_allclose(left[0, [0, -1], 2], np.array([45, 84]) / 255)
        np.testing.assert_allclose(right[0, [0, -1], 2], np.array([154, 115]) / 255)
        np.testing.assert_allclose(
            rect,
            [
                [
                    100 / 200,
                    100 / 120,
                    50 / 200,
                    10 / 120,
                    40 / 200,
                    30 / 120,
                    45 / 200,
                    37 / 120,
                    40 / 200,
                    30 / 120,
                    115 / 200,
                    42 / 120,
                ]
            ],
        )

    def test_invalid_landmarks_do_not_produce_inputs(self):
        frame, points = _sample()
        self.assertIsNone(_inputs(frame, None))
        self.assertIsNone(_inputs(frame, points[:40]))
        for index, value in ((33, (5, 55)), (33, (75, 55)), (33, (np.nan, 0))):
            invalid = points.copy()
            invalid[index] = value
            self.assertIsNone(_inputs(frame, invalid))

    def test_real_model_on_local_photo(self):
        try:
            gf_fetch.model_path()
        except FileNotFoundError as error:
            self.skipTest(str(error))
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
        except ImportError as error:
            self.skipTest(str(error))

        fixture = Path(__file__).resolve().parents[1] / "aaaglaza"
        if not (fixture / "test_face.jpg").is_file():
            self.skipTest("Тестовое фото не поставляется с ZIP")
        jpg = (fixture / "test_face.jpg").read_bytes()
        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        with FaceLandmarker.create_from_options(
            FaceLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_buffer=(fixture / "models" / "face_landmarker.task").read_bytes(),
                ),
            )
        ) as detector:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        self.assertTrue(result.face_landmarks)
        points = np.array([(p.x, p.y) for p in result.face_landmarks[0]]) * frame.shape[1::-1]

        engine = Engine()
        self.addCleanup(engine.close)
        actual = engine.infer(frame, points, (0,) * 10)
        self.assertIsNotNone(actual)
        self.assertEqual(actual.shape, (FEATURE_COUNT,))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(engine.infer(frame, points, (1,) * 10), actual, atol=1e-5)
        changed = engine.infer(255 - frame, points, (0,) * 10)
        self.assertIsNotNone(changed)
        self.assertGreater(float(np.linalg.norm(actual - changed)), 0.1)
        self.assertIsNone(engine.infer(frame, None, (0,) * 10))
        engine.close()
        self.assertIsNone(engine.infer(frame, points, (0,) * 10))


class CalibrationTest(unittest.TestCase):
    def test_axes_and_profile_round_trip(self):
        targets = np.array([(x, y) for x in (0.05, 0.5, 0.95) for y in (0.1, 0.5, 0.9)])
        features = np.zeros((len(targets), FEATURE_COUNT))
        features[:, 10:12] = targets * 20
        svr = NativeCalibration()
        with self.assertRaises(RuntimeError):
            svr.predict(features)
        svr.fit(features, targets)
        predicted = svr.predict(features)
        np.testing.assert_allclose(predicted, targets, atol=0.01)
        restored = NativeCalibration.loads(svr.dumps())
        np.testing.assert_allclose(restored.predict(features[0]), predicted[0], atol=1e-6)
        np.testing.assert_allclose(restored.predict(features), predicted, atol=1e-6)
        with self.assertRaises(ValueError):
            svr.fit(features, np.full_like(targets, 0.5))
        np.testing.assert_allclose(svr.predict(features), predicted)
        with self.assertRaises(ValueError):
            NativeCalibration.loads("<opencv_storage></opencv_storage>")


class FetchTest(unittest.TestCase):
    def test_rejects_bad_download_and_reuses_verified_file(self):
        payload = b"model"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "base.mnn"
            path.write_bytes(b"old")
            with patch.multiple(
                gf_fetch,
                MODEL_PATH=path,
                MODEL_SIZE=len(payload),
                MODEL_HASH=hashlib.sha256(payload).hexdigest(),
            ):
                with patch.object(gf_fetch, "urlopen", return_value=io.BytesIO(b"wrong")):
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        gf_fetch.fetch()
                self.assertEqual(path.read_bytes(), b"old")
                with patch.object(gf_fetch, "urlopen", return_value=io.BytesIO(payload)):
                    self.assertEqual(gf_fetch.fetch(), path)
                self.assertEqual(path.read_bytes(), payload)
                with patch.object(gf_fetch, "urlopen") as opener:
                    self.assertEqual(gf_fetch.fetch(), path)
                    opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
