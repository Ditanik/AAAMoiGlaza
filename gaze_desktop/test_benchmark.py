import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .benchmark import algorithms, fixture_performance, read_fixture_annotations, synthetic_fixture
from .models import ALGORITHMS


class BenchmarkTests(unittest.TestCase):
    def test_same_checks_and_observed_coverage_for_every_algorithm(self):
        training, checks = synthetic_fixture()
        checked = checks[:4]
        results = algorithms(iter(training), iter(checked), (1920, 1080),
                             expected_per_pose={"normal": 6, "head_shift": 6})
        self.assertEqual(tuple(results), ALGORITHMS)
        for result in results.values():
            self.assertEqual(result["training_fixations"], len(training))
            self.assertEqual(result["prediction_frames"], sum(len(point.frames) for point in checked))
            self.assertEqual(result["coverage"]["normal"], {"observed": 4, "expected": 6})
            self.assertEqual(result["coverage"]["head_shift"], {"observed": 0, "expected": 6})
            self.assertNotIn("head_shift", result["pose"])
            self.assertEqual(result["all"]["targets_xy"], [list(point.xy) for point in checked])
            self.assertGreaterEqual(result["all"]["rmse_px"], result["all"]["mean_px"] - 1e-10)
            self.assertGreaterEqual(result["mapper_ms_p95"], 0)

    def test_overlap_of_sessions_rejected(self):
        training, _ = synthetic_fixture()
        with self.assertRaisesRegex(ValueError, "Сессии"):
            algorithms(training[:8], training[8:], (1920, 1080))
        with self.assertRaisesRegex(ValueError, "Фиксации"):
            algorithms(training, training[-1:], (1920, 1080))

    def test_annotations_validate_order_and_non_overlapping_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "targets.json"
            train = {"kind": "train", "start": 2, "stop": 6, "xy": [.1, .2]}
            check = {"kind": "check", "start": 8, "stop": 12, "xy": [.6, .7]}
            for block, expected in ((check, None), (check | {"start": 4}, "пересекаются"),
                                    (check | {"xy": [.1, 2.]}, "Некорректный"),
                                    (check | {"xy": train["xy"]}, "координаты"),
                                    (check | {"start": 0, "stop": 2}, "Сначала")):
                path.write_text(json.dumps({"screen_size": [1920, 1080], "blocks": [block, train]}),
                                encoding="utf-8")
                if expected:
                    with self.assertRaisesRegex(ValueError, expected):
                        read_fixture_annotations(path)
                else:
                    self.assertEqual(read_fixture_annotations(path)[1][0][2], "train")

    def test_replay_preserves_missing_frame_and_fixation_denominators(self):
        training, checks = synthetic_fixture()
        blocks = [(6 * i, 6 * i + 6, "train", point.pose, point.xy)
                  for i, point in enumerate(training)]
        blocks.extend((54 + 6 * i, 60 + 6 * i, "check", point.pose, point.xy)
                      for i, point in enumerate(checks[:2]))
        features = [row for point in (*training, *checks[:2]) for row in point.frames[:6]]

        def replay(path, limit, on_frame):
            self.assertEqual(limit, 66)
            for index, row in enumerate(features[:65]):
                on_frame(index, SimpleNamespace(features=None if index == 60 else row,
                                                quality=.9, eye_closed=(False, False)))
            return {"source": "fixture", "frames": 65, "usable_frames": 64, "usable_ratio": 64 / 65,
                    "processing_ms_p50": 4.8, "decode_and_processing_fps": 112.3}

        with patch("gaze_desktop.replay_video.replay_video", replay):
            result = fixture_performance("local.mp4", 5, annotations=([1920, 1080], blocks))
        self.assertFalse(result["video_complete"])
        self.assertEqual(result["coverage"]["normal"], 1)
        self.assertEqual(result["frame_counts"]["normal"], {"expected": 12, "delivered": 11, "valid": 10})
        self.assertTrue(all(item["all"]["count"] == 1 for item in result["algorithms"].values()))
