from pathlib import Path
import unittest

import cv2
import numpy as np

from . import ocular


def _sample(left_pupil=(-2.0, -0.5)):
    """Render two 25 px eyes with a smooth iris at a known subpixel location."""
    y, x = np.indices((480, 640), dtype=float)
    image = np.full(x.shape, 121.0)
    points = np.zeros((468, 2))
    for (a, b, top, bottom, cx, pupil) in (
        (33, 133, (160, 159, 158), (144, 145, 153), 280.3, left_pupil),
        (362, 263, (385, 386, 387), (380, 374, 373), 340.1, (0.0, 0.0)),
    ):
        cy = 220.4
        dx, dy = x - cx, y - cy
        opening = 3.8 * np.maximum(1 - (dx / 12.5) ** 2, 0)
        coverage = np.clip(opening - np.abs(dy) + 0.5, 0, 1)
        iris = np.exp(-0.5 * (((dx - pupil[0]) / 2.45) ** 2 + ((dy - pupil[1]) / 2.2) ** 2))
        image += coverage * (61 - 141 * iris)
        points[[a, b]] = [[cx - 12.5, cy], [cx + 12.5, cy]]
        lid_x = np.array([-6.25, 0.0, 6.25])
        lid_y = 3.8 * (1 - (lid_x / 12.5) ** 2)
        points[list(top)] = np.column_stack((cx + lid_x, cy - lid_y))
        points[list(bottom)] = np.column_stack((cx + lid_x, cy + lid_y))
    frame = np.repeat(np.rint(image).astype(np.uint8)[..., None], 3, axis=2)
    return frame, points


class OcularTests(unittest.TestCase):
    def test_subpixel_dark_region_moves_features_for_its_eye(self):
        frame, points = _sample()
        shifted_frame, _ = _sample(left_pupil=(2.0, 0.75))
        a = ocular.extract(frame, points)
        b = ocular.extract(shifted_frame, points)
        self.assertEqual(a.shape, (58,))
        self.assertEqual(ocular.FEATURE_COUNT, a.size)
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(a[24], -0.04)
        self.assertGreater(b[24], 0.04)
        self.assertGreater(min(a[26], b[26]), 0.3)
        self.assertGreater(np.linalg.norm(a[:24] - b[:24]), 0.4)
        np.testing.assert_array_equal(a[27:], b[27:])
        lower_frame, _ = _sample(left_pupil=(-2.0, 0.75))
        lower = ocular.extract(lower_frame, points)
        self.assertGreater(lower[25] - a[25], 0.006)
        fine_frame, _ = _sample(left_pupil=(-1.5, -0.5))
        fine = ocular.extract(fine_frame, points)
        self.assertGreater(fine[24] - a[24], 0.007)

    def test_alignment_and_illumination(self):
        frame, points = _sample()
        actual = ocular.extract(frame, points)
        x = np.arange(frame.shape[1], dtype=float) - 320
        relit = np.clip(np.rint(0.75 * frame + 34 + 0.8 * x[None, :, None]), 0, 255)
        relit_values = ocular.extract(relit.astype(np.uint8), points)
        np.testing.assert_allclose(actual, relit_values, atol=0.07)

        matrix = cv2.getRotationMatrix2D((320, 220), 23, 1.15)
        transformed = cv2.warpAffine(frame, matrix, frame.shape[1::-1])
        moved = points @ matrix[:, :2].T + matrix[:, 2]
        aligned = ocular.extract(transformed, moved)
        appearance = np.r_[0:24, 29:53]
        np.testing.assert_allclose(actual[appearance], aligned[appearance], atol=0.15)
        np.testing.assert_allclose(actual[[24, 25, 53, 54]], aligned[[24, 25, 53, 54]], atol=0.018)
        np.testing.assert_allclose(actual[[27, 28, 56, 57]], aligned[[27, 28, 56, 57]], atol=1e-6)

    def test_invalid_inputs_and_flat_valid_patch(self):
        frame, points = _sample()
        collapsed = points.copy()
        collapsed[133] = collapsed[33]
        bad_lid = points.copy()
        bad_lid[386] = np.nan
        closed = points.copy()
        closed[[144, 145, 153]] = closed[[160, 159, 158]]
        for invalid_frame, invalid_points in (
            (None, points),
            (frame[:, :, 0], points),
            (frame, None),
            (frame, points[:, :1]),
            (frame, points[:250]),
            (frame, collapsed),
            (frame, bad_lid),
            (frame, closed),
            (frame, points - [270, 0]),
        ):
            with self.subTest(frame_shape=getattr(invalid_frame, "shape", None)):
                self.assertIsNone(ocular.extract(invalid_frame, invalid_points))
        flat = ocular.extract(np.full_like(frame, 120), points)
        np.testing.assert_array_equal(flat[np.r_[0:27, 29:56]], 0.0)
        self.assertGreater(flat[27], 0.2)

    def test_local_face_fixture(self):
        fixture = Path(__file__).resolve().parents[1] / "aaaglaza"
        image = fixture / "test_face.jpg"
        model = fixture / "models" / "face_landmarker.task"
        if not image.is_file() or not model.is_file():
            self.skipTest("Local face fixture and model are not installed")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
        except ImportError as error:
            self.skipTest(str(error))

        frame = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model.read_bytes())
        )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with FaceLandmarker.create_from_options(options) as detector:
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        self.assertTrue(result.face_landmarks)
        points = np.array([(p.x, p.y) for p in result.face_landmarks[0]]) * frame.shape[1::-1]

        width = np.mean(
            np.linalg.norm(points[[133, 263]] - points[[33, 362]], axis=1)
        )
        scale = 25.0 / width
        center = points[[33, 133, 362, 263]].mean(axis=0)
        shift = np.array([320, 220]) - scale * center
        matrix = np.column_stack((np.eye(2) * scale, shift))
        small_frame = cv2.warpAffine(frame, matrix, (640, 480))
        small_points = points * scale + shift
        values = ocular.extract(small_frame, small_points)
        self.assertIsNotNone(values)
        self.assertEqual(values.shape, (ocular.FEATURE_COUNT,))
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_array_equal(ocular.extract(small_frame, small_points), values)
        for start in (0, 29):
            self.assertGreater(values[start:start + 24].std(), 0.05)


if __name__ == "__main__":
    unittest.main()
