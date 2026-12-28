"""Offscreen checks for attempt and frame units in local history."""

import csv
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

if __package__:
    from . import history as history_module
else:
    import history as history_module


ORIGINAL_HEADERS = [
    "Дата (UTC)",
    "Движок",
    "Протокол",
    "Маршрут",
    "Сценарий",
    "Целей с прогнозом",
    "Всего целей",
    "Выбрано верно (%)",
    "Прогнозы/с",
    "Экран (px)",
    "Средняя (px)",
    "Медиана (px)",
    "P90 (px)",
    "P95 (px)",
    "RMSE (px)",
    "Дрожание (px)",
    "Средняя (см)",
    "Средняя (°)",
    "Попадания (%)",
    "Потери (%)",
    "Пропущено",
    "Без оценки",
    "Камера (кадр/с)",
    "Обработка (кадр/с)",
    "Задержка P95 (мс)",
    "CPU (%)",
    "RAM (МиБ)",
    "GPU (МиБ)",
    "Калибровка (с)",
    "Замер (с)",
]


def make_history(root):
    with patch.object(Path, "home", return_value=Path(root)):
        widget = history_module.History()
    assert widget.directory.parts[: len(Path(root).parts)] == Path(root).parts
    return widget


def attempt_meta(**extra):
    meta = {
        "engine": "Мой взгляд · фильтр",
        "protocol": "Персональная модель",
        "route": "От центра к цели",
        "scenario": "Уточнение ×5",
        "screen": [1000, 1800],
        "unit": "attempt",
        "captured": 3,
        "duration_s": None,
        "wall_s": 12.5,
        "expected_trials": 3,
        "valid_trials": 2,
        "radius_px": 40,
        "timing": "shared_pipeline",
        "paired_run": "pair-abc",
        "calibration_s": 30.0,
    }
    meta.update(extra)
    return meta


def attempt_rows():
    return [
        {
            "trial": 0,
            "target": [0.2, 0.2],
            "pred": [0.2, 0.2],
            "hit": True,
            "t": 1.0,
            "latency_ms": 99.0,
            "cpu": 50.0,
            "ram": 200.0,
            "fps": 30.0,
        },
        {
            "trial": 1,
            "target": [0.8, 0.8],
            "pred": None,
            "hit": False,
            "t": 2.0,
        },
        {
            "trial": 2,
            "target": [0.5, 0.5],
            "pred": [0.6, 0.5],
            "hit": False,
            "t": 3.0,
        },
    ]


def frame_rows():
    return [
        {
            "t": 0.1,
            "trial": 0,
            "target": [0.2, 0.2],
            "pred": [0.2, 0.2],
            "hit": True,
            "latency_ms": 12.0,
            "cpu": 20.0,
            "ram": 100.0,
            "fps": 15.0,
            "pose": [0.0, 0.0, 0.0, 0.1, 1.0],
        },
        {
            "t": 0.2,
            "trial": 0,
            "target": [0.2, 0.2],
            "pred": None,
            "hit": False,
            "latency_ms": 14.0,
            "cpu": 21.0,
            "ram": 101.0,
            "fps": 15.0,
            "pose": [0.0, 0.0, 0.0, 0.1, 1.0],
        },
    ]


class HistoryUnitsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        self.app.processEvents()

    def test_attempt_report_separates_units_targets_and_plots(self):
        with TemporaryDirectory() as directory:
            widget = make_history(directory)
            self.addCleanup(widget.close)
            report = widget.add(attempt_meta(), attempt_rows())
            self.assertEqual(len(list(widget.directory.glob("run-*.json"))), 1)
            self.assertEqual(report["meta"]["unit"], "attempt")
            self.assertTrue(report["trials"][0]["success"])
            self.assertFalse(report["trials"][1]["success"])
            self.assertEqual(report["trials"][1]["lost"], 1)
            self.assertEqual(report["trials"][2]["attempts"], 1)

            headers = [widget.table.horizontalHeaderItem(i).text() for i in range(widget.table.columnCount())]
            self.assertIn("Единица", headers)
            self.assertIn("Попыток", headers)
            self.assertIn("Успешно целей (с потерями)", headers)
            self.assertIn("Время выполнения (с)", headers)
            for forbidden in (
                "Прогнозы/с",
                "Камера (кадр/с)",
                "Обработка (кадр/с)",
                "Задержка P95 (мс)",
                "CPU (%)",
                "RAM (МиБ)",
                "GPU (МиБ)",
                "Пропущено",
                "Замер (с)",
            ):
                self.assertNotIn(forbidden, headers)

            cells = {
                headers[column]: widget.table.item(0, column).text()
                for column in range(len(headers))
            }
            self.assertEqual(cells["Единица"], "попытки")
            self.assertEqual(cells["Попыток"], "3")
            self.assertEqual(cells["Всего целей"], "3")
            self.assertEqual(cells["Успешно целей (с потерями)"], "1")
            self.assertEqual(cells["Успешно целей (%)"], "33.33")
            self.assertEqual(cells["Успешно попыток (%)"], "33.33")
            self.assertEqual(cells["Потери попыток (%)"], "33.33")
            self.assertEqual(cells["Время выполнения (с)"], "12.50")
            self.assertEqual(cells["Радиус (px)"], "40")
            self.assertIn("совместный замер", cells["Протокол"])
            self.assertIn("общий конвейер", cells["Протокол"])

            details = widget.details.toPlainText()
            self.assertIn("Единица учёта: попытка (unit='attempt', не кадр)", details)
            self.assertIn("Попыток: 3; с прогнозом: 2; потеряно без прогноза: 1", details)
            self.assertIn("Успешно целей (с потерями): 1 / 3 (33.33 %)", details)
            self.assertIn("Цель 1: успех", details)
            self.assertIn("Цель 2: потеря", details)
            self.assertIn("Цель 3: промах", details)
            self.assertIn("Время выполнения (с): 12.50", details)
            self.assertIn("Парный протокол:", details)
            self.assertIn("shared_pipeline", details)
            self.assertIn("общий конвейер", details)
            self.assertIn("pair-abc", details)
            for absent in ("Кадров:", "кадр/с", "Задержка:", "CPU", "RAM", "Пропущено"):
                self.assertNotIn(absent, details)

            error_plot, latency_plot, map_plot = widget.plots
            self.assertEqual(error_plot.unit, "attempt")
            self.assertEqual(len(error_plot.points), 3)
            self.assertIsNone(error_plot.points[1][1])
            self.assertAlmostEqual(error_plot.points[2][1], 100.0)
            self.assertEqual(latency_plot.unit, "attempt")
            self.assertEqual(latency_plot.points, [])
            self.assertEqual(map_plot.unit, "attempt")
            self.assertEqual(len(map_plot.points), 3)
            for plot in widget.plots:
                plot.resize(320, 220)
                self.assertFalse(plot.grab().isNull())
            self.assertEqual(widget.tabs.tabText(0), "Ошибка попытки")
            self.assertEqual(widget.tabs.tabText(1), "Задержка недоступна")
            self.assertEqual(widget.tabs.tabText(2), "Карта попыток")
            self.assertEqual(widget.frames_button.text(), "CSV попыток…")

    def test_attempt_exports_use_attempt_columns_and_temp_files(self):
        with TemporaryDirectory() as directory:
            widget = make_history(directory)
            self.addCleanup(widget.close)
            widget.add(attempt_meta(), attempt_rows())
            frames_path = Path(directory) / "attempts.csv"
            comparison_path = Path(directory) / "comparison.csv"
            with patch.object(
                history_module.QFileDialog,
                "getSaveFileName",
                side_effect=[(str(frames_path), ""), (str(comparison_path), "")],
            ):
                widget._export_frames()
                self.assertIn("Экспортировано", widget.status.text())
                widget._export_comparison()
            with frames_path.open(encoding="utf-8-sig", newline="") as stream:
                frames = list(csv.reader(stream))
            self.assertEqual(frames[0][:5], ["trial", "target", "pred", "hit", "t"])
            self.assertNotIn("latency_ms", frames[0])
            self.assertNotIn("cpu", frames[0])
            self.assertNotIn("fps", frames[0])
            self.assertEqual(frames[0][-1], "computed_error_px")
            self.assertEqual(len(frames), 4)
            self.assertEqual(float(frames[1][-1]), 0.0)
            self.assertEqual(frames[2][-1], "")
            with comparison_path.open(encoding="utf-8-sig", newline="") as stream:
                comparison = list(csv.reader(stream))
            header = comparison[0]
            row = dict(zip(header, comparison[1]))
            self.assertEqual(row["Единица"], "попытки")
            self.assertEqual(row["Попыток"], "3")
            self.assertEqual(row["Успешно целей (с потерями)"], "1")
            self.assertEqual(row["Время выполнения (с)"], "12.5")
            self.assertIn("общий конвейер", row["Протокол"])
            self.assertNotIn("Прогнозы/с", header)
            self.assertNotIn("CPU (%)", header)

    def test_attempt_without_timing_still_marks_shared_pipeline(self):
        with TemporaryDirectory() as directory:
            widget = make_history(directory)
            self.addCleanup(widget.close)
            meta = attempt_meta(timing=None)
            meta.pop("timing")
            widget.add(meta, attempt_rows())
            self.assertIn("совместный замер", widget.table.item(0, 2).text())
            self.assertIn("общий конвейер", widget.table.item(0, 2).text())

    def test_legacy_frame_history_loads_and_keeps_original_columns_and_exports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            history_dir = root / ".gaze-engine-lab"
            history_dir.mkdir()
            legacy = {
                "version": 1,
                "created_at": "2026-01-01T00:00:00+00:00",
                "meta": {
                    "engine": "Общий Ridge",
                    "protocol": "Общий Ridge",
                    "route": "9 точек",
                    "scenario": "Независимая проверка",
                    "screen": [800, 600],
                    "captured": 2,
                    "duration_s": 1.0,
                },
                "rows": frame_rows(),
                "summary": {},
                "trials": [],
            }
            (history_dir / "run-legacy.json").write_text(
                json.dumps(legacy, ensure_ascii=False), encoding="utf-8"
            )
            widget = make_history(directory)
            self.addCleanup(widget.close)
            self.assertEqual(len(widget.reports), 1)
            self.assertEqual(
                [widget.table.horizontalHeaderItem(i).text() for i in range(widget.table.columnCount())],
                ORIGINAL_HEADERS,
            )
            details = widget.details.toPlainText()
            self.assertIn("Кадров: захвачено 2, обработано 2", details)
            self.assertIn("Задержка: средняя", details)
            self.assertIn("кадр/с", details)
            frames_path = root / "frames.csv"
            comparison_path = root / "comparison.csv"
            with patch.object(
                history_module.QFileDialog,
                "getSaveFileName",
                side_effect=[(str(frames_path), ""), (str(comparison_path), "")],
            ):
                widget._export_frames()
                widget._export_comparison()
            with frames_path.open(encoding="utf-8-sig", newline="") as stream:
                frames = list(csv.reader(stream))
            self.assertIn("latency_ms", frames[0])
            self.assertIn("cpu", frames[0])
            self.assertEqual(len(frames), 3)
            with comparison_path.open(encoding="utf-8-sig", newline="") as stream:
                comparison = list(csv.reader(stream))
            self.assertEqual(comparison[0], ORIGINAL_HEADERS)

    def test_head_pose_confirmation_and_relative_anchor_overhead(self):
        with TemporaryDirectory() as directory:
            widget = make_history(directory)
            self.addCleanup(widget.close)
            head_meta = {
                "engine": "Персональная модель",
                "protocol": "Персональная модель",
                "route": "9 точек",
                "scenario": "Проверка поворотов и наклонов",
                "screen": [800, 600],
                "pose_verified": False,
                "unconfirmed_turns": [2, 3],
                "wall_s": 20.0,
            }
            widget.add(head_meta, frame_rows())
            details = widget.details.toPlainText()
            self.assertIn("Поза головы: не подтверждена", details)
            self.assertIn("Не подтверждённые повороты: 2, 3", details)
            headers = [widget.table.horizontalHeaderItem(i).text() for i in range(widget.table.columnCount())]
            self.assertIn("Поза головы", headers)
            pose_column = headers.index("Поза головы")
            self.assertEqual(widget.table.item(0, pose_column).text(), "не подтверждена")

            relative_meta = {
                "engine": "Персональная модель",
                "protocol": "Персональная модель",
                "route": "9 точек",
                "scenario": "От центра к цели",
                "screen": [800, 600],
                "anchor_s": [0.5, 0.7, 0.8],
                "pose_verified": True,
                "wall_s": 10.0,
            }
            widget.add(relative_meta, frame_rows())
            details = widget.details.toPlainText()
            self.assertIn("Поза головы: подтверждена", details)
            self.assertIn(
                "Накладные расходы привязки к центру: 2.00 с; среднее 0.67 с, n=3; "
                "20.0 % времени выполнения",
                details,
            )
            headers = [widget.table.horizontalHeaderItem(i).text() for i in range(widget.table.columnCount())]
            self.assertIn("Накладные расходы привязки (с)", headers)
            self.assertIn("Доля привязки (%)", headers)
            anchor_column = headers.index("Накладные расходы привязки (с)")
            share_column = headers.index("Доля привязки (%)")
            self.assertEqual(widget.table.item(0, anchor_column).text(), "2.00")
            self.assertEqual(widget.table.item(0, share_column).text(), "20.00")

            widget.table.selectRow(1)
            self.app.processEvents()
            self.assertIn("Поза головы: не подтверждена", widget.details.toPlainText())

    def test_mixed_history_marks_attempt_cells_without_frame_metrics(self):
        with TemporaryDirectory() as directory:
            widget = make_history(directory)
            self.addCleanup(widget.close)
            widget.add(attempt_meta(), attempt_rows())
            widget.add(
                {
                    "engine": "Общий Ridge",
                    "protocol": "Общий Ridge",
                    "route": "9 точек",
                    "scenario": "Независимая проверка",
                    "screen": [800, 600],
                    "captured": 2,
                    "duration_s": 1.0,
                },
                frame_rows(),
            )
            headers = [widget.table.horizontalHeaderItem(i).text() for i in range(widget.table.columnCount())]
            self.assertIn("Единица", headers)
            self.assertIn("Прогнозы/с", headers)
            self.assertEqual(widget.table.item(0, headers.index("Единица")).text(), "кадры")
            self.assertEqual(widget.table.item(1, headers.index("Единица")).text(), "попытки")
            for forbidden in (
                "Прогнозы/с",
                "Камера (кадр/с)",
                "Обработка (кадр/с)",
                "Задержка P95 (мс)",
                "CPU (%)",
                "RAM (МиБ)",
                "GPU (МиБ)",
                "Пропущено",
            ):
                self.assertEqual(widget.table.item(1, headers.index(forbidden)).text(), "—")
            self.assertNotEqual(widget.table.item(0, headers.index("Прогнозы/с")).text(), "—")


if __name__ == "__main__":
    unittest.main()
