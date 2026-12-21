import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gaze_lab.algorithms import ALGORITHMS, Model
from gaze_lab.benchmark import compare, control_metrics, evaluate, load_dataset


class LabTest(unittest.TestCase):
    def test_models_split_metrics_and_legacy_import(self):
        fit = [
            {
                "id": f"{x}:{y}", "role": "fit", "target": [x, y], "key": None,
                "samples": [{"features": [x / 100, y / 100], "tracking": True}],
            }
            for x in (10, 30, 50)
            for y in (10, 30, 50)
        ]
        probe = {
            "id": "test", "role": "test", "target": [30, 30], "key": "center",
            "samples": [{"features": [0.3, 0.3], "tracking": True}],
        }
        validation = {**probe, "id": "val", "role": "val", "target": [99, 99]}
        dataset = {
            "version": 1, "id": "fixture", "kind": "synthetic", "screen": [100, 100],
            "geometry": {"center": [25, 25, 10, 10]}, "fixations": [*fit, probe, validation],
        }
        result = compare(dataset, ALGORITHMS)
        for row in result["results"]:
            with self.subTest(model=row["algorithm"]):
                self.assertEqual(row["metrics"]["fixations"], 1)
                self.assertEqual(row["metrics"]["hit_pct"], 100)
                self.assertEqual(row["metrics"]["wrong_pct"], 0)
                self.assertEqual(row["metrics"]["gap_pct"], 0)
                model = Model(row["algorithm"], dataset["screen"])
                expected = model.fit(fit).predict([0.3, 0.3])
                actual = model.fit(dataset["fixations"]).predict([0.3, 0.3])
                np.testing.assert_array_equal(actual, expected)

        with self.assertRaisesRegex(ValueError, "идентификатор"):
            compare({**dataset, "fixations": [*dataset["fixations"], probe]}, ["idw2"])

        def shifted(fixation, role):
            samples = [
                {**sample, "features": [sample["features"][0] + 0.1, sample["features"][1]]}
                for sample in fixation["samples"]
            ]
            return {**fixation, "id": role + fixation["id"], "role": role, "samples": samples}

        validation_pass = [shifted(point, "val") for point in fit[:3]]
        drift_data = {**dataset, "fixations": [*fit, *validation_pass, shifted(probe, "test")]}
        corrected = compare(drift_data, ["idw2"], drift=True)["results"][0]["metrics"]
        self.assertAlmostEqual(corrected["mean_px"], 0)

        class Fixed:
            def predict(self, features):
                return features[:2]

        metrics, _ = evaluate(
            Fixed(),
            [{**probe, "samples": [{"features": [x / 100, 0.3]} for x in (30, 40, 50)]}],
            {"center": [0.25, 0.25, 0.1, 0.1], "other": [0.35, 0.25, 0.1, 0.1]},
            1.0,
        )
        self.assertAlmostEqual(metrics["hit_pct"], 100 / 3)
        self.assertAlmostEqual(metrics["wrong_pct"], 100 / 3)
        self.assertAlmostEqual(metrics["gap_pct"], 100 / 3)

        legacy = {
            "version": 2, "screen": dataset["screen"],
            "points": [
                {"sx": point["target"][0], "sy": point["target"][1],
                 "samples": [point["samples"][0]["features"]], "role": "val"}
                for point in fit
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text(json.dumps(legacy), encoding="utf-8-sig")
            imported = load_dataset(path)
            self.assertTrue(all(point["role"] == "fit" for point in imported["fixations"]))
            self.assertIsNone(compare(imported, ["idw15"])["results"][0]["metrics"]["hit_pct"])
        self.assertEqual(control_metrics("кот", "кит", 30, 1)["cer"], 1 / 3)



    def test_offscreen_flow(self):
        import os
        from time import monotonic
        from unittest.mock import patch

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication, QMessageBox
        from gaze_lab import offline, window

        app = QApplication.instance() or QApplication([])
        self.application = app
        lab = window.LabWindow()
        self.addCleanup(lab.close)
        lab.show()
        app.processEvents()
        self.assertEqual(lab.pages.count(), 6)
        self.assertIsNone(lab.camera)

        def capture():
            for _ in range(len(lab.targets)):
                x, y = lab.fixation["target"]
                features = (x / lab.surface.width(), y / lab.surface.height(), .5, .5)
                for offset in (1, 1.1, 1.2, 1.3, 1.4, 2.1):
                    lab.capture_frame(lab.fixation_started + offset, features, "fixture")
            self.assertIsNone(lab.mode)

        with tempfile.TemporaryDirectory() as directory, (
            patch.object(offline, "DATA_DIR", Path(directory))
        ), patch.object(window, "DATA_DIR", Path(directory)), (
            patch.object(lab, "tracking_ready", return_value=True)
        ), patch.object(QMessageBox, "information", side_effect=AssertionError), (
            patch.object(QMessageBox, "warning", side_effect=AssertionError)
        ):
            lab.grid.setCurrentIndex(0)
            lab.start_calibration()
            capture()
            lab.start_typing(False)
            key = next(key for key in lab.keyboard.keys if key.key_id == "ch:а")
            point = key.mapTo(lab.surface, key.rect().center())
            width, height = lab.dataset["screen"]
            lab.model.predict = lambda _: (
                point.x() / lab.surface.width() * width,
                point.y() / lab.surface.height() * height,
            )
            now = monotonic()
            lab.type_at(now, (0, 0))
            lab.type_at(now + 3.1, (0, 0))
            self.assertEqual(lab.text, "а")
            lab.run_algorithm.setCurrentIndex(1)
            self.assertEqual(lab.model.name, "idw15")
            lab.end_run()
            lab.start_key_test()
            self.assertEqual(len(lab.targets), len(lab.keyboard.keys))
            capture()
            saved = load_dataset(Path(directory, "datasets", lab.dataset["id"] + ".json"))
            self.assertTrue(saved["complete"])
            self.assertEqual(len(saved["geometry"]), len(lab.keyboard.keys))
            lab.run_comparison()
            lab.save_comparison()
            lab.refresh_history()
            self.assertEqual(lab.history_list.count(), 3)


if __name__ == "__main__":
    unittest.main()
