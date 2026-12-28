import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import axis_report
else:
    import axis_report


def _report(meta, rows):
    return {"version": 1, "meta": meta, "rows": rows}


class AxisReportTest(unittest.TestCase):
    def test_axes_use_physical_px_and_only_valid_pairs(self):
        report = _report(
            {"scenario": "Независимая проверка", "screen": [1000, 500]},
            [
                {"target": [0.5, 0.5], "pred": [0.6, 0.4]},
                {"target": [0.5, 0.5], "pred": [0.7, 0.5]},
                {"target": [0.5, 0.5], "pred": None},
                {"target": [0.5, 0.5], "pred": [float("nan"), 0.5]},
                {"target": [0.5], "pred": [0.5, 0.5]},
            ],
        )
        result = axis_report.analyze_report(report)
        self.assertEqual(result["valid_frames"], 2)
        self.assertIsNone(result["center"])
        axis = result["axis"]
        self.assertAlmostEqual(axis["median_abs_x_px"], 150)
        self.assertAlmostEqual(axis["median_abs_y_px"], 25)
        self.assertAlmostEqual(axis["mean_x_px"], 150)
        self.assertAlmostEqual(axis["mean_y_px"], -25)
        text = axis_report.format_analysis(result, "run-test.json")
        self.assertIn("|X| медиана: 150.00 px", text)
        self.assertNotIn("От центра", text)
        self.assertNotIn("визуальные", text)

    def test_relative_trials_use_pixel_plane_and_skip_zero_vectors(self):
        report = _report(
            {"scenario": "От центра к цели", "screen": [1000, 500]},
            [
                {"trial": 0, "target": [0.9, 0.5], "pred": [0.9, 0.7]},
                {"trial": 0, "target": [0.9, 0.5], "pred": [0.9, 0.9]},
                {"trial": 0, "target": [0.9, 0.5], "pred": None},
                {"trial": 1, "target": [0.2, 0.5], "pred": [0.2, 0.5]},
                {"trial": 2, "target": [0.5, 0.5], "pred": [0.7, 0.7]},
                {"trial": 3, "target": [0.9, 0.5], "pred": [0.5, 0.5]},
            ],
        )
        result = axis_report.analyze_report(report)
        self.assertEqual(result["valid_frames"], 5)
        center = result["center"]
        self.assertEqual(center["excluded_zero"], 2)
        self.assertEqual(center["defined"], 2)
        self.assertEqual(center["below_45"], 2)
        first = center["trials"][0]
        self.assertEqual(first["frames"], 2)
        self.assertAlmostEqual(first["pred_px"][0], 400)
        self.assertAlmostEqual(first["pred_px"][1], 150)
        self.assertAlmostEqual(first["target_px"][0], 400)
        self.assertAlmostEqual(first["target_px"][1], 0)
        expected_first = math.degrees(math.atan2(150, 400))
        self.assertAlmostEqual(first["angle_deg"], expected_first)
        self.assertAlmostEqual(center["trials"][1]["angle_deg"], 0)
        self.assertTrue(center["trials"][2]["zero_vector"])
        self.assertTrue(center["trials"][3]["zero_vector"])
        self.assertIsNone(center["trials"][2]["angle_deg"])
        self.assertAlmostEqual(center["median_angle_deg"], expected_first / 2)
        self.assertAlmostEqual(center["worst_angle_deg"], expected_first)
        outcomes = {item["trial"]: item for item in center["trials"]}
        self.assertTrue(outcomes[2]["zero_vector"])
        text = axis_report.format_analysis(result, "run-relative.json")
        self.assertIn("не визуальные градусы", text)
        self.assertIn("Цель 0 (кадров 2)", text)
        self.assertIn("<45°: 2 из 2", text)
        self.assertIn("нулевых исключено: 2", text)

    def test_angle_is_pixel_plane_angle_not_normalized_and_strict_45(self):
        report = _report(
            {"scenario": "От центра к цели", "screen": [1000, 500]},
            [
                {"trial": 0, "target": [0.9, 0.5], "pred": [0.9, 0.7]},
                {"trial": 1, "target": [0.9, 0.5], "pred": [0.9, 1.3]},
            ],
        )
        center = axis_report.analyze_report(report)["center"]
        self.assertAlmostEqual(center["trials"][0]["angle_deg"], math.degrees(math.atan2(100, 400)))
        self.assertAlmostEqual(center["trials"][1]["angle_deg"], 45)
        self.assertEqual(center["below_45"], 1)
        self.assertEqual(center["defined"], 2)

    def test_missing_screen_reports_axes_unavailable(self):
        report = _report(
            {"scenario": "От центра к цели"},
            [{"trial": 0, "target": [0.9, 0.5], "pred": [0.9, 0.7]}],
        )
        result = axis_report.analyze_report(report)
        self.assertEqual(result["valid_frames"], 1)
        self.assertIsNone(result["axis"])
        self.assertIsNone(result["center"]["trials"][0]["pred_px"])
        text = axis_report.format_analysis(result, "run-noscreen.json")
        self.assertIn("нет геометрии экрана", text)
        self.assertIn("Углы: —; <45°: 0 из 0", text)

    def test_cli_folder_reads_only_run_json_and_hides_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nonrelative = {
                "meta": {"scenario": "Независимая проверка", "screen": [1000, 500]},
                "rows": [{"target": [0.5, 0.5], "pred": [0.6, 0.4]}],
            }
            relative = {
                "meta": {"scenario": "От центра к цели", "screen": [1000, 500]},
                "rows": [{"trial": 0, "target": [0.9, 0.5], "pred": [0.9, 0.7]}],
            }
            (root / "run-a.json").write_text(json.dumps(nonrelative), encoding="utf-8")
            (root / "run-b.json").write_text(json.dumps(relative), encoding="utf-8")
            (root / "run-bad.json").write_text("{broken", encoding="utf-8")
            (root / "run-cursor.json").write_text(
                json.dumps({"meta": {"unit": "attempt"}, "rows": []}), encoding="utf-8")
            (root / "profile-secret.json").write_text(
                json.dumps({"meta": {"scenario": "От центра к цели"}, "rows": []}),
                encoding="utf-8",
            )
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = axis_report.main([str(root)])
            output = stream.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("run-a.json", output)
            self.assertIn("run-b.json", output)
            self.assertIn("run-bad.json", output)
            self.assertIn("не удалось прочитать", output)
            self.assertNotIn("profile-secret.json", output)
            self.assertNotIn("run-cursor.json", output)
            self.assertNotIn(str(root), output)
            self.assertEqual(output.count("От центра (плоскость"), 1)
            self.assertIn("Сценарий: От центра к цели", output)
            self.assertIn("Сценарий: Независимая проверка", output)

    def test_cli_single_file_has_no_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "run-only.json"
            path.write_text(
                json.dumps(
                    {
                        "meta": {"scenario": "От центра к цели", "screen": [1000, 500]},
                        "rows": [{"trial": 0, "target": [0.5, 0.5], "pred": [0.7, 0.7]}],
                    }
                ),
                encoding="utf-8",
            )
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = axis_report.main([str(path)])
            output = stream.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("run-only.json", output)
            self.assertNotIn(str(root), output)
            self.assertIn("нулевой вектор", output)

    def test_replay_does_not_steer_towards_label(self):
        report = {"meta": {"scenario": axis_report.RELATIVE, "engine": axis_report.RELATIVE,
                           "screen": [1920, 1080]},
                  "rows": [dict(trial=0, t=i/10, latency_ms=35, pred=[.9, .5], target=[.1,.5])
                           for i in range(16)]}
        self.assertEqual(axis_report.replay_direction(report), [(180., True)])
        for row in report["rows"]:
            row["pred"] = None
        self.assertEqual(axis_report.replay_direction(report), [(None, False)])


if __name__ == "__main__":
    unittest.main()
