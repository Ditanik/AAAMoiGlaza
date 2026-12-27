import json
import math
import unittest

if __package__:
    from .metrics import frame_error_px, summarize
else:
    from metrics import frame_error_px, summarize


class MetricsTest(unittest.TestCase):
    def test_pixel_error_percentiles_and_unclipped_prediction(self):
        screen = [800, 600]
        rows = [
            {"target": [0.5, 0.5], "pred": [0.5, 0.5]},
            {"target": [1, 0.5], "pred": [1.125, 0.5]},
            {"target": [0.5, 0], "pred": [0.5, -0.5]},
        ]
        result = summarize({"screen": screen}, rows)
        self.assertAlmostEqual(frame_error_px(rows[1], screen), 100)
        self.assertAlmostEqual(result["mean_px"], 400 / 3)
        self.assertAlmostEqual(result["median_px"], 100)
        self.assertAlmostEqual(result["p90_px"], 260)
        self.assertAlmostEqual(result["p95_px"], 280)
        self.assertAlmostEqual(result["rmse_px"], math.sqrt(100000 / 3))

    def test_physical_distance_and_angle_use_distinct_geometry(self):
        rows = [{"target": [0.75, 0.5], "pred": [1, 0.5]}]
        result = summarize({"screen": [1600, 900], "cm": [80, 45, 50]}, rows)
        expected = math.degrees(math.atan2(40, 50) - math.atan2(20, 50))
        self.assertAlmostEqual(result["mean_px"], 400)
        self.assertAlmostEqual(result["mean_cm"], 20)
        self.assertAlmostEqual(result["mean_deg"], expected)

    def test_losses_and_hit_rates(self):
        rows = [
            {"target": [1, 1], "pred": [1, 1], "hit": True},
            {"target": [1, 1], "pred": None, "hit": True},
            {"target": [0, 0], "pred": [0.25, 0], "hit": False},
            {"target": [0, 0], "pred": [float("nan"), 0], "hit": False},
        ]
        result = summarize({"screen": [800, 600], "captured": 8, "duration_s": 2}, rows)
        expected = {
            "captured": 8,
            "processed": 4,
            "predicted": 2,
            "valid": 2,
            "missing_prediction": 2,
            "skipped": 4,
            "lost": 6,
            "hit_rate": 0.25,
            "loss_rate": 0.75,
            "skip_rate": 0.5,
            "missing_prediction_rate": 0.5,
            "capture_fps": 4,
            "processing_fps": 2,
            "prediction_fps": 1,
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(result[key], value)
        bottom_right = result["per_region"]["bottom_right"]
        self.assertEqual(
            (bottom_right["frames"], bottom_right["valid"], bottom_right["hits"]), (2, 1, 1)
        )
        self.assertAlmostEqual(bottom_right["hit_rate"], 0.5)
        self.assertAlmostEqual(result["per_region"]["top_left"]["mean_px"], 200)

    def test_jitter_uses_residual_in_same_trial_and_breaks_at_loss(self):
        rows = [
            {"trial": 1, "target": [0.125, 0.5], "pred": [0.25, 0.5]},
            {"trial": 1, "target": [0.375, 0.5], "pred": [0.5, 0.5]},
            {"trial": 1, "target": [0.375, 0.5], "pred": None},
            {"trial": 1, "target": [0.375, 0.5], "pred": [0.75, 0.5]},
            {"trial": 2, "target": [0.375, 0.5], "pred": [0.25, 0.5]},
            {"trial": 2, "target": [0.375, 0.5], "pred": [0.5, 0.5]},
        ]
        result = summarize({"screen": [800, 600]}, rows)
        self.assertEqual(result["jitter_pairs"], 2)
        self.assertAlmostEqual(result["jitter_px"], 100)

    def test_resource_samples_include_processed_frames_without_prediction(self):
        rows = [
            {"latency_ms": 8, "cpu": 4, "ram": 100, "fps": 30},
            {"latency_ms": 12, "cpu": 8, "ram": 120, "fps": 40},
            {"latency_ms": -1, "cpu": float("inf"), "ram": None, "fps": None},
        ]
        result = summarize({"calibration_s": 3.5}, rows)
        self.assertAlmostEqual(result["mean_latency_ms"], 10)
        self.assertAlmostEqual(result["p95_latency_ms"], 11.8)
        self.assertAlmostEqual(result["mean_cpu"], 6)
        self.assertAlmostEqual(result["mean_ram"], 110)
        self.assertAlmostEqual(result["camera_fps"], 35)
        self.assertAlmostEqual(result["calibration_s"], 3.5)

    def test_empty_and_unknown_geometry(self):
        empty = summarize({}, [])
        self.assertEqual(empty["lost"], 0)
        for key in (
            "mean_px",
            "mean_cm",
            "mean_deg",
            "jitter_px",
            "capture_fps",
            "hit_rate",
            "loss_rate",
        ):
            self.assertIsNone(empty[key], key)
        self.assertEqual(len(empty["per_region"]), 9)
        all_skipped = summarize({"captured": 5, "duration_s": 2}, [])
        self.assertEqual(all_skipped["skipped"], 5)
        self.assertEqual(all_skipped["processing_fps"], 0)
        self.assertEqual(all_skipped["loss_rate"], 1)
        self.assertIsNone(frame_error_px({"target": [0, 0], "pred": [1, 1]}, [0, 600]))
        json.dumps(empty, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
