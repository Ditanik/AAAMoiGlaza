"""Tests for the ADAS adapter; real IR smoke test runs when cached."""

import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import ov_fetch
from .ov import Engine, _adas_pose, _eye_tensor


def _sample():
    frame = np.empty((120, 200, 3), dtype=np.uint8)
    frame[:, :100] = [12, 72, 210]
    frame[:, 100:] = [190, 31, 84]
    points = np.zeros((478, 2))
    points[[33, 133, 362, 263]] = [(40, 55), (60, 55), (130, 58), (150, 58)]
    return frame, points, (0.5, 0.5, 0.5, 0.5, 0, 0, np.deg2rad(-20), 0.5, 0.5, 0.5)


def _rotation(axis, angle):
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    sine, cosine = np.sin(angle), np.cos(angle)
    matrix = np.eye(3)
    matrix[a, a] = matrix[b, b] = cosine
    matrix[b, a], matrix[a, b] = sine, -sine
    return matrix


class AdapterTest(unittest.TestCase):
    def test_pose_conventions(self):
        np.testing.assert_allclose(_adas_pose(*np.deg2rad([19, 0, 0])), [19, 0, 0])
        np.testing.assert_allclose(_adas_pose(*np.deg2rad([0, -22, 0])), [0, -22, 0])
        np.testing.assert_allclose(_adas_pose(*np.deg2rad([0, 0, 31])), [0, 0, -31])
        for angles in ([32, -18, 27], [0, 90, 27], [0, -90, -15]):
            y, p, r = np.deg2rad(angles)
            mp = _rotation("z", r) @ _rotation("y", y) @ _rotation("x", p)
            yaw, pitch, roll = np.deg2rad(_adas_pose(y, p, r))
            omz = _rotation("z", yaw) @ _rotation("y", pitch) @ _rotation("x", -roll)
            np.testing.assert_allclose(omz, mp[np.ix_([2, 0, 1], [2, 0, 1])], atol=1e-10)

    def test_wires_image_order_bgr_and_roll(self):
        class FakeRequest:
            def infer(self, inputs):
                self.inputs = inputs
                return {"gaze_vector": np.array([[3, 0, 4]])}

        engine = Engine.__new__(Engine)
        request = engine._request = FakeRequest()
        frame, points, geometry = _sample()
        actual = engine.infer(frame, points, geometry)
        for name, color in (("left_eye_image", [12, 72, 210]), ("right_eye_image", [190, 31, 84])):
            tensor = request.inputs[name]
            self.assertEqual(tensor.shape, (1, 3, 60, 60))
            self.assertEqual(tensor.dtype, np.float32)
            self.assertTrue(tensor.flags.c_contiguous)
            np.testing.assert_allclose(tensor[0, :, 30, 30], color)
        np.testing.assert_array_equal(request.inputs["head_pose_angles"], [[0, 0, 0]])
        roll = np.deg2rad(20)
        np.testing.assert_allclose(actual, [0.6 * np.cos(roll), -0.6 * np.sin(roll), 0.8])
        self.assertIsNone(engine.infer(frame, points, geometry[:-1]))
        points[33] = points[133]
        self.assertIsNone(engine.infer(frame, points, geometry))
        points[33] = np.nan
        self.assertIsNone(engine.infer(frame, points, geometry))
        engine.close()
        engine.close()
        self.assertIsNone(engine.infer(*_sample()))

    def test_eye_crop_removes_positive_clockwise_roll(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[60, 67, 1] = 255
        eye = _eye_tensor(frame, np.array([[33, 40], [67, 60]]), 30)
        y, x = np.unravel_index(eye[0, 1].argmax(), (60, 60))
        self.assertGreater(x, 40)
        self.assertAlmostEqual(y, 30, delta=1)

    def test_real_model(self):
        try:
            ov_fetch.verified_model()
        except RuntimeError as error:
            self.skipTest(str(error))
        engine = Engine()
        try:
            actual = engine.infer(*_sample())
            self.assertEqual(actual.shape, (3,))
            self.assertTrue(np.isfinite(actual).all())
            self.assertAlmostEqual(float(np.linalg.norm(actual)), 1.0, places=6)
        finally:
            engine.close()


class FetchTest(unittest.TestCase):
    def test_only_verified_payload_is_published(self):
        body = b"model"
        size = len(body)
        checksum = hashlib.sha384(body).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            with patch.object(ov_fetch, "urlopen", return_value=io.BytesIO(b"wrong")):
                with self.assertRaisesRegex(ValueError, "SHA-384"):
                    ov_fetch._install(path, size, checksum)
            self.assertFalse(path.exists())
            with patch.object(ov_fetch, "urlopen", return_value=io.BytesIO(body)):
                ov_fetch._install(path, size, checksum)
            self.assertTrue(ov_fetch._verified(path, size, checksum))


if __name__ == "__main__":
    unittest.main()
