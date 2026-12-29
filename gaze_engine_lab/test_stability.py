"""Скачки прогноза между соседними кадрами внутри фиксации."""

import json
import math
import unittest

if __package__:
    from .metrics import fixation_jumps, frame_jump_px, summarize
else:
    from metrics import fixation_jumps, frame_jump_px, summarize


class FixationJumpTest(unittest.TestCase):
    def test_frame_jump_scales_like_error_and_keeps_unclipped_prediction(self):
        screen = [800, 600]
        previous = {"pred": [0.5, 0.5]}
        row = {"pred": [0.625, 0.5]}
        self.assertAlmostEqual(frame_jump_px(row, previous, screen), 100)
        self.assertAlmostEqual(frame_jump_px({"pred": [1.5, 0.5]}, previous, screen), 800)
        self.assertIsNone(frame_jump_px(row, previous, [0, 600]))
        self.assertIsNone(frame_jump_px(row, {"pred": None}, screen))
        self.assertIsNone(frame_jump_px({"pred": None}, previous, screen))

    def test_fixation_jumps_count_only_static_target_within_same_trial(self):
        screen = [1000, 1000]
        rows = [
            {"trial": 5, "target": [0.5, 0.5], "pred": [0.5, 0.5]},
            {"trial": 5, "target": [0.5, 0.5], "pred": [0.5, 0.5]},
            {"trial": 5, "target": [0.5, 0.5], "pred": [0.5, 0.6]},
        ]
        self.assertEqual(len(fixation_jumps(rows, screen)), 2)
        for actual, expected in zip(fixation_jumps(rows, screen), (0, 100)):
            self.assertAlmostEqual(actual, expected)
        self.assertIsNone(fixation_jumps(rows, [0, 1000]))

    def test_loss_breaks_the_chain(self):
        rows = [
            {"trial": 1, "target": [0.5, 0.5], "pred": [0.5, 0.5]},
            {"trial": 1, "target": [0.5, 0.5], "pred": [0.625, 0.5]},
            {"trial": 1, "target": [0.5, 0.5], "pred": None},
            {"trial": 1, "target": [0.5, 0.5], "pred": [0.75, 0.5]},
            {"trial": 1, "target": [0.5, 0.5], "pred": [0.875, 0.5]},
        ]
        # Scan от [0.625,0.5] к [0.75,0.5] разорван пропуском, поэтому пара не
        # считается: только (0.5,0.625) и (0.75,0.875).
        self.assertEqual(fixation_jumps(rows, [800, 600]), [100, 100])

    def test_trial_and_target_change_reset_fixation(self):
        rows = [
            {"trial": 0, "target": [0.25, 0.5], "pred": [0.25, 0.5]},
            {"trial": 0, "target": [0.25, 0.5], "pred": [0.375, 0.5]},
            {"trial": 0, "target": [0.5, 0.5], "pred": [0.375, 0.5]},
            {"trial": 0, "target": [0.5, 0.5], "pred": [0.5, 0.5]},
            {"trial": 1, "target": [0.5, 0.5], "pred": [0.5, 0.5]},
            {"trial": 1, "target": [0.5, 0.5], "pred": [0.625, 0.5]},
        ]
        # Пара r1→r2 (смена цели внутри trial) и r3→r4 (смена trial) в фиксацию
        # не входят; остальные три пары дают по 100 px.
        jumps = fixation_jumps(rows, [800, 600])
        self.assertEqual(len(jumps), 3)
        for actual, expected in zip(jumps, (100, 100, 100)):
            self.assertAlmostEqual(actual, expected)

    def test_stability_isolates_point_jumps_from_jitter(self):
        # Поворот цели на месте даёт скачок остатка, но не скачок фиксации:
        # новая метрика смотрит на само движение прогноза, jitter — на ошибку.
        rows = [
            {"trial": 0, "target": [0.25, 0.5], "pred": [0.25, 0.5]},
            {"trial": 0, "target": [0.25, 0.5], "pred": [0.5, 0.5]},
            {"trial": 0, "target": [0.75, 0.5], "pred": [0.5, 0.5]},
            {"trial": 0, "target": [0.75, 0.5], "pred": [0.75, 0.5]},
        ]
        result = summarize({"screen": [800, 600]}, rows)
        self.assertEqual(result["jump_pairs"], 2)
        self.assertAlmostEqual(result["mean_jump_px"], 200)
        # Между сменой цели остаток отличается на 400 px, поэтому средний
        # jitter больше: он смешивает движение ошибки со скачком точки.
        self.assertEqual(result["jitter_pairs"], 3)
        self.assertAlmostEqual(result["jitter_px"], 800 / 3)

    def test_summary_distribution_and_threshold(self):
        rows = [
            {"trial": 2, "target": [0.5, 0.5], "pred": [0.5, 0.5]},
            {"trial": 2, "target": [0.5, 0.5], "pred": [0.625, 0.5]},
            {"trial": 2, "target": [0.5, 0.5], "pred": [0.625, 0.5]},
            {"trial": 2, "target": [0.5, 0.5], "pred": [0.75, 0.5]},
        ]
        result = summarize({"screen": [800, 600]}, rows)
        self.assertEqual(result["jump_pairs"], 3)
        self.assertAlmostEqual(result["mean_jump_px"], 200 / 3)
        self.assertAlmostEqual(result["median_jump_px"], 100)
        self.assertAlmostEqual(result["p90_jump_px"], 100)
        self.assertAlmostEqual(result["p95_jump_px"], 100)
        self.assertAlmostEqual(result["rmse_jump_px"], math.sqrt(20000 / 3))
        self.assertAlmostEqual(result["max_jump_px"], 100)
        self.assertIsNone(result["jump_over_px"])
        self.assertIsNone(result["jump_over_rate"])

        with_threshold = summarize(
            {"screen": [800, 600], "jump_threshold_px": 50}, rows
        )
        self.assertEqual(with_threshold["jump_over_px"], 2)
        self.assertAlmostEqual(with_threshold["jump_over_rate"], 2 / 3)

    def test_empty_and_unknown_geometry(self):
        empty = summarize({}, [])
        self.assertEqual(empty["jump_pairs"], 0)
        for key in (
            "mean_jump_px",
            "median_jump_px",
            "p90_jump_px",
            "p95_jump_px",
            "rmse_jump_px",
            "max_jump_px",
            "jump_over_px",
            "jump_over_rate",
        ):
            self.assertIsNone(empty[key], key)
        json.dumps(empty, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
