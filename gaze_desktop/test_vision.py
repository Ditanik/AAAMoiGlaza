import math
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import vision
from .camera_controls import CameraControls


class CameraControlTests(unittest.TestCase):
    def test_driver_priority_and_manual_exposure_restore_the_original_values(self):
        class Priority:
            value = 1

            def get(self):
                return self.value

            def set(self, value):
                self.value = value
                return True

        class Exposure:
            state = (-3, 1)

            def get(self):
                return self.state

            def set(self, value, flags):
                self.state = value, flags
                return True

            def short_value(self):
                return -5

        priority, exposure = Priority(), Exposure()
        controls = CameraControls(priority, exposure, priority.get(), exposure.get())
        self.assertTrue(controls.disable_priority())
        self.assertEqual(priority.value, 0)
        self.assertTrue(controls.shorten_exposure())
        self.assertEqual(exposure.state, (-5, 2))
        self.assertTrue(controls.restore())
        self.assertEqual(priority.value, 1)
        self.assertEqual(exposure.state, (-3, 1))


class VisionTests(unittest.TestCase):
    def test_eye_coordinates_resist_roll_and_distance(self):
        points = np.array([
            (10, 10), (40, 10), (26, 13), (25, 13), (27, 13), (26, 12), (26, 14),
            (24, 4), (24, 15),
        ], dtype=float)
        theta = math.radians(24)
        rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        before = vision._eye(points, (0, 1), 2, ((7, 8),))
        after = vision._eye(points @ rot.T * 1.7 + [300, 160], (0, 1), 2, ((7, 8),))
        np.testing.assert_allclose(before[:3], after[:3], atol=1e-10)
        self.assertAlmostEqual(after[3] / before[3], 1.7)
        self.assertAlmostEqual(before[0], 16 / 30)
        self.assertAlmostEqual(before[1], 0.6)

    def test_pose_matrix_discards_uniform_scale(self):
        theta = math.radians(-18)
        matrix = np.eye(4)
        matrix[:3, :3] = 4 * np.array([
            [math.cos(theta), 0, math.sin(theta)], [0, 1, 0],
            [-math.sin(theta), 0, math.cos(theta)],
        ])
        np.testing.assert_allclose(vision._head_angles(matrix), (theta, 0, 0), atol=1e-12)

    def test_bundled_model_and_light_gate(self):
        fixture_path = vision.MODEL_PATH.parents[1] / "test_face.jpg"
        if not fixture_path.is_file():
            self.skipTest("Тестовая фотография есть в Git-репозитории, отдельно от пакета приложения.")
        fixture = cv2.imread(str(fixture_path))
        self.assertIsNotNone(fixture)
        pipeline = vision.VisionPipeline()
        try:
            observation = pipeline.process(fixture)
            self.assertIsNotNone(observation.features)
            self.assertEqual(len(observation.features), len(vision.FEATURE_NAMES))
            self.assertTrue(np.isfinite(observation.features).all())
            self.assertFalse(observation.closed)
            self.assertLessEqual(observation.frame.width(), 320)
            self.assertEqual(observation.capture_size, (fixture.shape[1], fixture.shape[0]))
            black = pipeline.process(np.zeros_like(fixture), preview=False)
            self.assertIsNone(black.features)
            self.assertIsNone(black.frame)
            self.assertEqual(black.quality, 0)
        finally:
            pipeline.close()

    def test_camera_drops_backlog_and_releases(self):
        class FastCapture:
            latest = 0
            released = False

            def open(self, index, backend):
                return True

            def set(self, key, value):
                return True

            def read(self):
                time.sleep(.002)
                self.latest += 1
                return True, np.full((16, 16, 3), self.latest % 256, dtype=np.uint8)

            def release(self):
                self.released = True

        processed = []

        class SlowPipeline:
            def process(self, frame, timestamp, preview):
                processed.append(int(frame[0, 0, 0]))
                time.sleep(.035)
                return vision.Observation(timestamp, None, 0, False, "")

            def close(self):
                pass

        capture = FastCapture()
        with patch.object(vision.cv2, "VideoCapture", return_value=capture), \
                patch.object(vision, "VisionPipeline", SlowPipeline):
            camera = vision.Camera(0)
            camera.start()
            try:
                deadline = time.monotonic() + 2
                while len(processed) < 3 and camera.isRunning() and time.monotonic() < deadline:
                    time.sleep(.006)
                self.assertGreaterEqual(len(processed), 3)
                self.assertTrue(any((b - a) % 256 > 1 for a, b in zip(processed, processed[1:])))
                self.assertIsNotNone(camera.snapshot())
            finally:
                camera.stop()
                self.assertIsNone(camera.snapshot())
                self.assertTrue(camera.wait(2000))
        self.assertTrue(capture.released)
        self.assertIsNone(camera.snapshot())
        self.assertIsNone(camera.error)

    def test_slow_capture_warns_without_throwing_away_usable_frames(self):
        class Capture:
            def open(self, index, backend):
                return True

            def set(self, key, value):
                return True

            def read(self):
                time.sleep(.13)
                return True, np.ones((16, 16, 3), dtype=np.uint8)

            def release(self):
                pass

        class Pipeline:
            def process(self, frame, timestamp, preview):
                return vision.Observation(timestamp, (0.5,) * 10, .95, False, "Глаза в кадре")

            def close(self):
                pass

        with patch.object(vision.cv2, "VideoCapture", return_value=Capture()), \
                patch.object(vision, "VisionPipeline", Pipeline):
            camera = vision.Camera(0)
            camera.start()
            try:
                deadline = time.monotonic() + 3
                observation = None
                while time.monotonic() < deadline and camera.isRunning():
                    observation = camera.snapshot()
                    if observation and observation.capture_fps is not None:
                        break
                    time.sleep(.01)
                self.assertIsNotNone(observation)
                self.assertIsNotNone(observation.capture_fps)
                self.assertGreater(observation.capture_fps, 0)
                self.assertLess(observation.capture_fps, 15)
                self.assertIsNotNone(observation.features)
                self.assertIn("мало кадров", observation.message)
            finally:
                camera.stop()
                self.assertTrue(camera.wait(2000))

    def test_camera_open_failure_reports_and_releases(self):
        class ClosedCapture:
            released = False

            def open(self, index, backend):
                return False

            def release(self):
                self.released = True

        capture = ClosedCapture()
        with patch.object(vision.cv2, "VideoCapture", return_value=capture):
            camera = vision.Camera(0)
            camera.start()
            self.assertTrue(camera.wait(2000))
        self.assertTrue(capture.released)
        self.assertIsNotNone(camera.error)
        self.assertIsNone(camera.snapshot())


if __name__ == "__main__":
    unittest.main()
