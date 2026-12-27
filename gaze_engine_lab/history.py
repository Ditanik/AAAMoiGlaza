"""Локальная история и сравнение прогонов лаборатории."""

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

if __package__:
    from .metrics import frame_error_px, summarize
else:
    from metrics import frame_error_px, summarize


_COLUMNS = (
    ("Дата (UTC)", "created_at"),
    ("Движок", "engine"),
    ("Протокол", "protocol"),
    ("Маршрут", "route"),
    ("Сценарий", "scenario"),
    ("Целей с прогнозом", "valid_trials"),
    ("Всего целей", "expected_trials"),
    ("Выбрано верно (%)", "selection_accuracy"),
    ("Прогнозы/с", "prediction_fps"),
    ("Экран (px)", "screen"),
    ("Средняя (px)", "mean_px"),
    ("Медиана (px)", "median_px"),
    ("P90 (px)", "p90_px"),
    ("P95 (px)", "p95_px"),
    ("RMSE (px)", "rmse_px"),
    ("Дрожание (px)", "jitter_px"),
    ("Средняя (см)", "mean_cm"),
    ("Средняя (°)", "mean_deg"),
    ("Попадания (%)", "hit_rate"),
    ("Потери (%)", "loss_rate"),
    ("Пропущено", "skipped"),
    ("Без оценки", "missing_prediction"),
    ("Камера (кадр/с)", "camera_fps"),
    ("Обработка (кадр/с)", "processing_fps"),
    ("Задержка P95 (мс)", "p95_latency_ms"),
    ("CPU (%)", "mean_cpu"),
    ("RAM (МиБ)", "mean_ram"),
    ("GPU (МиБ)", "mean_gpu_mib"),
    ("Калибровка (с)", "calibration_s"),
    ("Замер (с)", "duration_s"),
)
_PERCENTAGES = {"hit_rate", "loss_rate", "selection_accuracy"}
_REGION_NAMES = {
    "top": "Верх",
    "middle": "Середина",
    "bottom": "Низ",
    "left": "слева",
    "center": "по центру",
    "right": "справа",
}


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_value(value.tolist())
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _numeric(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, list):
        return " × ".join(map(str, value))
    return str(value)


def _column_value(report, key):
    value = report.get(key, report["summary"].get(key, report["meta"].get(key)))
    if value is not None and key in _PERCENTAGES:
        return value * 100
    return value


def _csv_value(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


class _Plot(QWidget):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.points = []
        self.screen = None
        self.setMinimumSize(320, 220)

    def load(self, report):
        self.points = []
        self.screen = None
        if report is not None:
            self.screen = report["meta"].get("screen")
            for row in report["rows"]:
                if self.mode == "latency":
                    x = row.get("t")
                    y = row.get("latency_ms")
                    if _numeric(x):
                        self.points.append((x, y if _numeric(y) and y >= 0 else None))
                else:
                    error = frame_error_px(row, self.screen)
                    if self.mode == "error":
                        x = row.get("t")
                        if _numeric(x):
                            self.points.append((x, error))
                    else:
                        target = row.get("target")
                        if (
                            isinstance(target, list)
                            and len(target) == 2
                            and all(_numeric(v) and 0 <= v <= 1 for v in target)
                        ):
                            self.points.append((*target, error))
        if self.mode != "map":
            self.points.sort(key=lambda point: point[0])
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.palette().base())
        plot = QRectF(self.rect()).adjusted(65, 26, -27, -44)
        painter.setPen(self.palette().text().color())
        if self.mode == "map" and self.points:
            self._draw_map(painter, plot)
        elif self.mode != "map" and any(y is not None for _, y in self.points):
            self._draw_series(painter, plot)
        else:
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Нет данных")

    def _draw_series(self, painter, plot):
        left, right = self.points[0][0], self.points[-1][0]
        if right == left:
            left -= 0.5
            right += 0.5
        maximum = max(y for _, y in self.points if y is not None) or 1
        label = "Ошибка, px" if self.mode == "error" else "Задержка, мс"
        text_color = self.palette().text().color()
        painter.drawText(QPointF(plot.left(), plot.top() - 9), label)
        for index in range(5):
            fraction = index / 4
            x = plot.left() + fraction * plot.width()
            y = plot.bottom() - fraction * plot.height()
            painter.setPen(self.palette().mid().color())
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(text_color)
            painter.drawText(QPointF(5, y + 4), f"{maximum * fraction:.3g}")
            painter.drawText(
                QPointF(x - 9, plot.bottom() + 17), f"{left + fraction * (right - left):.3g}"
            )
        painter.drawText(QPointF(plot.left(), plot.bottom() + 35), "Время, с")
        painter.setPen(QPen(QColor("#007dba"), 2))
        previous = None
        for t, value in self.points:
            if value is None:
                previous = None
                continue
            point = QPointF(
                plot.left() + (t - left) / (right - left) * plot.width(),
                plot.bottom() - value / maximum * plot.height(),
            )
            if previous is not None:
                painter.drawLine(previous, point)
            else:
                painter.drawPoint(point)
            previous = point

    def _draw_map(self, painter, plot):
        if (
            isinstance(self.screen, list)
            and len(self.screen) == 2
            and all(_numeric(v) and v > 0 for v in self.screen)
        ):
            ratio = self.screen[0] / self.screen[1]
            width = min(plot.width(), plot.height() * ratio)
            height = width / ratio
            plot = QRectF(
                plot.center().x() - width / 2, plot.center().y() - height / 2, width, height
            )
        errors_by_target = {}
        for x, y, error in self.points:
            errors = errors_by_target.setdefault((x, y), [])
            if error is not None:
                errors.append(error)
        means = {
            point: sum(errors) / len(errors) if errors else None
            for point, errors in errors_by_target.items()
        }
        maximum = max((value for value in means.values() if value is not None), default=None)
        painter.drawRect(plot)
        for fraction in (1 / 3, 2 / 3):
            x = plot.left() + plot.width() * fraction
            y = plot.top() + plot.height() * fraction
            painter.setPen(self.palette().mid().color())
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        for (x, y), value in means.items():
            point = QPointF(plot.left() + x * plot.width(), plot.top() + y * plot.height())
            fraction = value / maximum if value is not None and maximum else 0
            color = (
                QColor("#8a8a8a")
                if value is None
                else QColor.fromHsvF(0.58 * (1 - fraction), 0.85, 0.85)
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(point, 5, 5)
        painter.setPen(self.palette().text().color())
        legend = "Серый: нет ошибки для расчёта"
        if maximum is not None:
            legend = f"Синий → красный: 0–{maximum:.3g} px; серый: нет данных"
        painter.drawText(QPointF(12, self.height() - 10), legend)


class History(QWidget):
    """История прогонов. Вызывать add из потока интерфейса."""

    def __init__(self):
        super().__init__()
        self.directory = Path.home() / ".gaze-engine-lab"
        self.reports = []
        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels([label for label, _ in _COLUMNS])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(145)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.json_button = QPushButton("JSON прогона…")
        self.frames_button = QPushButton("CSV кадров…")
        self.comparison_button = QPushButton("CSV сравнения…")
        buttons = QHBoxLayout()
        for button in (self.json_button, self.frames_button, self.comparison_button):
            buttons.addWidget(button)
        buttons.addStretch()

        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        tabs = QTabWidget()
        self.plots = [_Plot(mode) for mode in ("error", "latency", "map")]
        for plot, label in zip(self.plots, ("Ошибка во времени", "Задержка", "Карта ошибок")):
            tabs.addTab(plot, label)
        tabs.addTab(self.details, "Сводка и зоны")

        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.table, 1)
        layout.addWidget(tabs, 2)
        layout.addWidget(self.status)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.json_button.clicked.connect(self._export_json)
        self.frames_button.clicked.connect(self._export_frames)
        self.comparison_button.clicked.connect(self._export_comparison)
        self._load()
        self._refresh()

    def _load(self):
        unreadable = 0
        try:
            paths = list(self.directory.glob("run-*.json"))
        except OSError as exc:
            self.status.setText(f"Не удалось прочитать историю: {exc}")
            return
        for path in paths:
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                if not (
                    isinstance(report, dict)
                    and isinstance(report.get("meta"), dict)
                    and isinstance(report.get("rows"), list)
                    and all(isinstance(row, dict) for row in report["rows"])
                ):
                    raise ValueError("Неверный формат отчёта")
                report["summary"] = summarize(report["meta"], report["rows"])
                self.reports.append(report)
            except (OSError, ValueError, UnicodeError):
                unreadable += 1
        self.reports.sort(key=lambda report: str(report.get("created_at", "")), reverse=True)
        if unreadable:
            self.status.setText(f"Не удалось прочитать отчётов: {unreadable}")

    def add(self, meta, rows):
        """Сохранить отчёт и выбрать его в таблице; вернуть словарь отчёта."""
        now = datetime.now(timezone.utc)
        report = {
            "version": 1,
            "created_at": now.isoformat(timespec="milliseconds"),
            "meta": _json_value(meta),
            "rows": _json_value(list(rows)),
        }
        report["summary"] = summarize(report["meta"], report["rows"])
        report["trials"] = []
        for i in range(meta.get("expected_trials", 0)):
            trial = [r for r in report["rows"] if r["trial"] == i]
            stats = summarize({"screen": meta["screen"]}, trial)
            report["trials"].append(
                {k: stats[k] for k in ("valid", "median_px", "p95_px", "hit_rate", "jitter_px")}
            )
        stem = f"run-{now:%Y%m%dT%H%M%S}-{uuid4().hex}"
        path = self.directory / f"{stem}.json"
        temporary = path.with_suffix(".tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            temporary.write_text(self._report_json(report), encoding="utf-8")
            temporary.replace(path)
            self.status.setText(f"Отчёт сохранён: {path}")
        except (OSError, ValueError, TypeError) as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            self.status.setText(f"Не удалось сохранить отчёт: {exc}")
        self.reports.insert(0, report)
        self._refresh()
        return report

    @staticmethod
    def _report_json(report):
        return json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)

    def _refresh(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.reports))
        for row, report in enumerate(self.reports):
            for col, (_, key) in enumerate(_COLUMNS):
                self.table.setItem(row, col, QTableWidgetItem(_display(_column_value(report, key))))
        self.table.resizeColumnsToContents()
        if self.reports:
            self.table.selectRow(0)
        self.table.blockSignals(False)
        self._selection_changed()

    def _selected(self):
        index = self.table.currentRow()
        return self.reports[index] if 0 <= index < len(self.reports) else None

    def _selection_changed(self):
        report = self._selected()
        self.json_button.setEnabled(report is not None)
        self.frames_button.setEnabled(report is not None)
        self.comparison_button.setEnabled(bool(self.reports))
        for plot in self.plots:
            plot.load(report)
        if report is None:
            self.details.setPlainText("В истории пока нет прогонов.")
            return
        summary = report["summary"]
        details = [f"{label}: {_display(_column_value(report, key))}" for label, key in _COLUMNS]
        details.extend(
            (
                "",
                f"Кадров: захвачено {summary['captured']}, обработано {summary['processed']}, "
                f"с оценкой {summary['predicted']}, потерь {summary['lost']}",
                f"Производительность захвата: {_display(summary['capture_fps'])} кадр/с",
                f"Задержка: средняя {_display(summary['mean_latency_ms'])} мс, "
                f"медиана {_display(summary['median_latency_ms'])} мс",
                "",
                "Зоны: кадров с оценкой / обработано; средняя ошибка; попадания",
            )
        )
        for name, region in summary["per_region"].items():
            y, x = name.split("_")
            rate = region["hit_rate"]
            percentage = "—" if rate is None else f"{100 * rate:.1f} %"
            details.append(
                f"{_REGION_NAMES[y]}, {_REGION_NAMES[x]}: {region['valid']} / {region['frames']}; "
                f"{_display(region['mean_px'])} px; {percentage}"
            )
        for i, trial in enumerate(report.get("trials", []), 1):
            details.append(
                f"Цель {i}: оценок {trial['valid']}, медиана {_display(trial['median_px'])} px, P95 {_display(trial['p95_px'])} px"
            )
        self.details.setPlainText("\n".join(details))

    def _export_json(self):
        report = self._selected()
        if report is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт отчёта", "gaze-run.json", "JSON (*.json)"
        )
        if path:
            try:
                Path(path).write_text(self._report_json(report), encoding="utf-8")
                self.status.setText(f"Экспортировано: {path}")
            except (OSError, ValueError, TypeError) as exc:
                self.status.setText(f"Ошибка экспорта: {exc}")

    def _export_frames(self):
        report = self._selected()
        if report is None:
            return
        columns = ["t", "trial", "target", "pred", "hit", "latency_ms", "cpu", "ram", "fps", "pose"]
        extras = sorted({key for row in report["rows"] for key in row} - set(columns))
        columns.extend(extras)
        name = "computed_error_px"
        while name in columns:
            name += "_"
        self._export_csv(
            "Экспорт кадров",
            "gaze-frames.csv",
            [*columns, name],
            (
                [
                    *(_csv_value(row.get(key)) for key in columns),
                    frame_error_px(row, report["meta"].get("screen")),
                ]
                for row in report["rows"]
            ),
        )

    def _export_comparison(self):
        self._export_csv(
            "Экспорт сравнения",
            "gaze-comparison.csv",
            [label for label, _ in _COLUMNS],
            (
                [_csv_value(_column_value(report, key)) for _, key in _COLUMNS]
                for report in self.reports
            ),
        )

    def _export_csv(self, title, filename, header, rows):
        path, _ = QFileDialog.getSaveFileName(self, title, filename, "CSV (*.csv)")
        if path:
            try:
                with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(rows)
                self.status.setText(f"Экспортировано: {path}")
            except OSError as exc:
                self.status.setText(f"Ошибка экспорта: {exc}")
